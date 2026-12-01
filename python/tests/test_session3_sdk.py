"""Session 3 comprehensive tests for unified config, Candidate v3, isolated verifier, OOM guard, FE primitives, and ensemble math."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from mlrescurix.config import load_config
from mlrescurix.rust_bridge import RustHarnessBridge
from mlrescurix.sdk import (
    CancelSentinel,
    CancelledError,
    FoldIsolatedPipeline,
    FoldSafeTransformer,
    IsolatedVerifier,
    OutOfFoldTargetEncoder,
    ProgressSink,
    assert_disjoint_indices,
    calibrate_probabilities,
    caruana_hill_climbing,
    compute_oof_orthogonality,
    extract_error_forensics,
    nested_cv_blend,
    optimize_binary_threshold,
    optimize_blend_weights,
    probe_max_batch_size,
    rank_average,
    read_progress_events,
    run_with_oom_backoff,
    select_device,
    train_torch_epochs,
)


@pytest.fixture(scope="session")
def compiled_harness_binary() -> Path:
    repo_root = load_config().repo_root
    res = subprocess.run(
        ["cargo", "build", "--locked", "--offline", "-p", "mlrescurix-harness"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
    return repo_root / "target" / "debug" / "mlrescurix-harness"


def test_central_config_loading_and_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config()
    assert cfg.config_path is not None
    assert cfg.config_path.name == "mlrescurix.json"
    assert cfg.orchestrator.max_parallel_directors == 3
    assert cfg.orchestrator.require_paradigm_diversity is True
    assert cfg.compute.host_ram_reserve_fraction == pytest.approx(0.30)
    assert cfg.data_sealer.default_n_folds == 5
    assert cfg.apex_and_gc.apex_top_k == 8
    assert cfg.skills_and_memory.skills_dir == "skills"
    assert cfg.privacy.redact_raw_tabular_outbound is True

    monkeypatch.setenv("MLR_MAX_PARALLEL_DIRECTORS", "5")
    monkeypatch.setenv("MLR_KAGGLE_MODE", "kaggle_prefer")
    monkeypatch.setenv("MLR_DEFAULT_N_FOLDS", "7")
    cfg_override = load_config()
    assert cfg_override.orchestrator.max_parallel_directors == 5
    assert cfg_override.compute.kaggle_mode == "kaggle_prefer"
    assert cfg_override.data_sealer.default_n_folds == 7

    # Backward compatibility when central config JSON is absent in an isolated temp repo
    (tmp_path / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
    (tmp_path / "crates" / "harness").mkdir(parents=True)
    cfg_fallback = load_config(repo_root=tmp_path)
    assert cfg_fallback.config_path is None
    assert cfg_fallback.orchestrator.max_parallel_directors == 5


def _make_sealed_binary_dataset(tmp_path: Path, binary_path: Path) -> tuple[RustHarnessBridge, dict]:
    bridge = RustHarnessBridge(
        state_dir=tmp_path / "state",
        project_id="proj_s3_verify",
        binary_path=binary_path,
    )
    bridge.init_state()

    rng = np.random.default_rng(42)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    cat = np.where(x1 > 0, "alpha", "beta")
    logits = 2.0 * x1 - 1.2 * x2
    y = (logits + rng.normal(scale=0.35, size=n) > 0).astype(int)

    df = pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "target": y})
    raw_csv = tmp_path / "binary_data.csv"
    df.to_csv(raw_csv, index=False)

    seal = bridge.seal_data(
        input_path=raw_csv,
        target_column="target",
        strategy="stratified",
        n_folds=4,
        holdout_fraction=0.2,
        seed=42,
        fail_on_leakage=True,
    )
    return bridge, seal


def test_isolated_verifier_kfold_bag_and_full_refit_with_rust_eval(
    tmp_path: Path, compiled_harness_binary: Path
) -> None:
    bridge, seal = _make_sealed_binary_dataset(tmp_path, compiled_harness_binary)
    verifier = IsolatedVerifier(bridge)

    # 1. Class-based kfold_bag candidate verifying target-stripping, thread cap, and lockbox isolation
    cand_bag = tmp_path / "cand_logreg_bag.py"
    cand_bag.write_text(
        """
import os
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from mlrescurix.sdk.candidate import BaseCandidate, CandidateMetadata, FoldFitResult

class Candidate(BaseCandidate):
    def get_metadata(self):
        return CandidateMetadata(
            candidate_id="logreg_bag_v1",
            family="linear_probe",
            modality="tabular",
            execution_mode="kfold_bag",
            description="L2 logistic baseline with isolation assertions",
            tags=["baseline", "linear"],
        )

    def fit_fold(self, ctx):
        assert not (ctx.dev_dir / "lockbox").exists()
        assert not (ctx.dev_dir / "holdout_labels.csv").exists()
        assert os.environ.get("OMP_NUM_THREADS") == str(ctx.threads)
        assert "target" not in ctx.val_features_df.columns
        X = ctx.train_df[["x1", "x2"]].to_numpy(dtype=float)
        y = ctx.train_df[ctx.target_column].to_numpy(dtype=int)
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(X, y)
        art = ctx.artifact_dir / f"coef_f{ctx.fold}.json"
        art.write_text("{}", encoding="utf-8")
        return FoldFitResult(model=clf, artifacts={"coef": art})

    def predict(self, model, features_df, ctx):
        assert "target" not in features_df.columns
        X = features_df[["x1", "x2"]].to_numpy(dtype=float)
        return model.predict_proba(X)[:, 1]
""",
        encoding="utf-8",
    )

    out_bag = tmp_path / "run_bag"
    receipt = verifier.verify(
        candidate_path=cand_bag,
        dev_dir=seal["dev_dir"],
        labels_path=seal["dev_labels_path"],
        output_dir=out_bag,
        metric="roc_auc",
        threads=2,
        ram_mb=512,
        write_kaggle_manifest=True,
    )

    assert receipt.candidate_id == "logreg_bag_v1"
    assert receipt.family == "linear_probe"
    assert receipt.execution_mode == "kfold_bag"
    assert receipt.cv_score > 0.90
    assert receipt.holdout_eval_id is None
    assert receipt.holdout_score is None
    assert receipt.latency_ms > 0
    assert receipt.peak_rss_bytes > 0
    assert len(receipt.fold_scores) == 4
    assert receipt.train_val_gap is not None
    assert receipt.oof_predictions_path.is_file()
    assert receipt.holdout_predictions_path is not None and receipt.holdout_predictions_path.is_file()
    assert (out_bag / "manifest.json").is_file()
    assert bridge.resource_status()["active_leases"] == 0

    events = read_progress_events(receipt.progress_path)
    event_types = [e["event_type"] for e in events]
    assert "stage_started" in event_types
    assert event_types.count("fold_completed") == 4
    assert "artifact_written" in event_types
    assert "verified" in event_types

    # Verify OOF-only forensics contents
    assert receipt.error_forensics["scope"] == "oof_only"
    assert receipt.error_forensics["task_type"] == "binary"
    assert "calibration_bins" in receipt.error_forensics
    assert "slice_diagnostics" in receipt.error_forensics
    assert len(receipt.error_forensics["worst_errors"]) > 0

    # 2. Function-based full_refit candidate + explicit holdout evaluation at certification
    cand_refit = tmp_path / "cand_full_refit.py"
    cand_refit.write_text(
        """
from sklearn.ensemble import RandomForestClassifier

CANDIDATE_METADATA = {
    "candidate_id": "rf_refit_v1",
    "family": "random_forest",
    "modality": "tabular",
    "execution_mode": "full_refit",
}

def fit_fold(ctx):
    X = ctx.train_df[["x1", "x2"]].to_numpy(dtype=float)
    y = ctx.train_df[ctx.target_column].to_numpy(dtype=int)
    clf = RandomForestClassifier(n_estimators=40, random_state=ctx.seed)
    clf.fit(X, y)
    return clf

def predict(model, features_df):
    assert "target" not in features_df.columns
    return model.predict_proba(features_df[["x1", "x2"]].to_numpy(dtype=float))[:, 1]
""",
        encoding="utf-8",
    )

    out_refit = tmp_path / "run_refit"
    refit_receipt = verifier.verify(
        candidate_path=cand_refit,
        dev_dir=seal["dev_dir"],
        labels_path=seal["dev_labels_path"],
        output_dir=out_refit,
        metric="roc_auc",
        evaluate_holdout=True,
        holdout_labels_path=seal["holdout_labels_path"],
    )
    assert refit_receipt.execution_mode == "full_refit"
    assert refit_receipt.cv_score > 0.85
    assert refit_receipt.holdout_eval_id is not None
    assert refit_receipt.holdout_score is not None and refit_receipt.holdout_score > 0.80
    assert bridge.resource_status()["active_leases"] == 0


def test_isolated_verifier_cooperative_cancel_releases_lease(
    tmp_path: Path, compiled_harness_binary: Path
) -> None:
    bridge, seal = _make_sealed_binary_dataset(tmp_path, compiled_harness_binary)
    verifier = IsolatedVerifier(bridge)

    cand_slow = tmp_path / "cand_slow.py"
    cand_slow.write_text(
        """
import time
from sklearn.linear_model import LogisticRegression

def fit_fold(ctx):
    for _ in range(10):
        ctx.cancel_sentinel.check("inner_loop")
        time.sleep(0.05)
    clf = LogisticRegression().fit(ctx.train_df[["x1", "x2"]], ctx.train_df[ctx.target_column])
    return clf

def predict(model, features_df):
    return model.predict_proba(features_df[["x1", "x2"]])[:, 1]
""",
        encoding="utf-8",
    )

    out_cancel = tmp_path / "run_cancel"
    sentinel = CancelSentinel(sentinel_path=out_cancel / "cancel.sentinel")

    def trigger_cancel() -> None:
        time.sleep(0.15)
        sentinel.request_cancel("user_stop_test")

    t = threading.Thread(target=trigger_cancel, daemon=True)
    t.start()
    with pytest.raises(CancelledError):
        verifier.verify(
            candidate_path=cand_slow,
            dev_dir=seal["dev_dir"],
            labels_path=seal["dev_labels_path"],
            output_dir=out_cancel,
            metric="roc_auc",
            cancel_sentinel=sentinel,
        )
    t.join(timeout=2.0)
    assert bridge.resource_status()["active_leases"] == 0


def test_error_forensics_refuses_holdout_and_handles_regression_and_multiclass(
    tmp_path: Path,
) -> None:
    holdout_lbl = tmp_path / "holdout_labels.csv"
    holdout_lbl.write_text("__mlr_row_id,target\n0,1.0\n", encoding="utf-8")
    oof = pd.DataFrame({"__mlr_row_id": [0], "prediction": [0.9]})
    with pytest.raises(PermissionError, match="refuses holdout labels"):
        extract_error_forensics(holdout_lbl, oof)

    # Regression forensics
    reg_lbl = pd.DataFrame({"__mlr_row_id": [0, 1, 2, 3], "fold": [0, 0, 1, 1], "target": [10.0, 20.0, 30.0, 40.0]})
    reg_oof = pd.DataFrame({"__mlr_row_id": [0, 1, 2, 3], "prediction": [10.5, 25.0, 29.0, 41.0]})
    reg_feat = pd.DataFrame({"__mlr_row_id": [0, 1, 2, 3], "region": ["north", "south", "north", "south"]})
    reg_f = extract_error_forensics(reg_lbl, reg_oof, dev_features=reg_feat, target_column="target")
    assert reg_f["task_type"] == "regression"
    assert reg_f["worst_residuals"][0]["__mlr_row_id"] == 1
    assert reg_f["slice_diagnostics"][0]["worst_slice"]["slice_value"] == "south"

    # Multiclass forensics
    mc_lbl = pd.DataFrame({"__mlr_row_id": [0, 1, 2], "fold": [0, 0, 1], "target": ["a", "b", "c"]})
    mc_oof = pd.DataFrame(
        {
            "__mlr_row_id": [0, 1, 2],
            "prob_a": [0.9, 0.7, 0.1],
            "prob_b": [0.05, 0.2, 0.1],
            "prob_c": [0.05, 0.1, 0.8],
        }
    )
    mc_f = extract_error_forensics(mc_lbl, mc_oof, target_column="target")
    assert mc_f["task_type"] == "multiclass"
    assert mc_f["top_confused_pairs"] == [{"true": "b", "pred": "a", "count": 1}]


def test_fold_isolation_fe_primitives_prevent_leakage() -> None:
    tr = pd.DataFrame(
        {
            "__mlr_row_id": [0, 1, 2, 3, 4, 5],
            "num": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "cat": ["A", "A", "A", "B", "B", "B"],
            "target": [1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    )
    va = pd.DataFrame(
        {
            "__mlr_row_id": [6, 7, 8],
            "num": [1000.0, 2000.0, 3000.0],
            "cat": ["A", "B", "UNSEEN_CAT"],
        }
    )
    ho = pd.DataFrame(
        {
            "__mlr_row_id": [9, 10],
            "num": [-500.0, 5000.0],
            "cat": ["B", "UNSEEN_CAT"],
        }
    )

    # Overlap check must raise
    with pytest.raises(ValueError, match="Leakage violation"):
        assert_disjoint_indices([0, 1, 2], [2, 3], context="unit")

    # Transform before fit must raise
    unfit = FoldSafeTransformer(StandardScaler(), columns=["num"])
    with pytest.raises(RuntimeError, match="before fit"):
        unfit.transform(va)

    pipe = FoldIsolatedPipeline(
        [
            ("te", OutOfFoldTargetEncoder(columns=["cat"], smoothing=2.0, inner_n_folds=3, seed=7)),
            ("scale", FoldSafeTransformer(StandardScaler(), columns=["num"])),
        ]
    )
    tr_out, va_out, ho_out = pipe.fit_transform_fold(
        tr.drop(columns=["target"]), va, ho, y=tr["target"], fold=0
    )

    # Validation extreme values [1000, 2000, 3000] must NEVER affect train scaling mean/std
    tr_mean = tr["num"].mean()
    tr_std = tr["num"].std(ddof=0)
    expected_va0 = (1000.0 - tr_mean) / tr_std
    assert va_out["num"].iloc[0] == pytest.approx(expected_va0)
    assert tr_out["num"].mean() == pytest.approx(0.0, abs=1e-6)

    # Unseen category falls back to train global prior (3/6 = 0.5)
    assert va_out.loc[va_out["cat"] == "UNSEEN_CAT", "cat_te"].iloc[0] == pytest.approx(0.5)
    assert ho_out.loc[ho_out["cat"] == "UNSEEN_CAT", "cat_te"].iloc[0] == pytest.approx(0.5)

    # Inner-OOF encoding on train should NOT equal full-train target mean (prevents target leakage)
    full_a_te = (2.0 + 2.0 * 0.5) / (3.0 + 2.0)  # 0.6
    assert va_out.loc[va_out["cat"] == "A", "cat_te"].iloc[0] == pytest.approx(full_a_te)
    assert not np.allclose(tr_out.loc[tr_out["cat"] == "A", "cat_te"].to_numpy(), full_a_te)


def test_oom_guard_backoff_probe_and_generic_torch_loop(tmp_path: Path) -> None:
    sink = ProgressSink(path=tmp_path / "oom_progress.jsonl", candidate_id="torch_test")
    device = select_device()
    assert device in ("cuda", "mps", "cpu")

    # OOM backoff simulation
    seen_bs = []

    def flaky_step(bs: int) -> str:
        seen_bs.append(bs)
        if bs > 16:
            raise RuntimeError("MPS backend out of memory")
        return f"ok_{bs}"

    res, final_bs = run_with_oom_backoff(flaky_step, initial_batch_size=64, device=device, progress=sink)
    assert res == "ok_16"
    assert final_bs == 16
    assert seen_bs == [64, 32, 16]
    oom_events = [e for e in read_progress_events(tmp_path / "oom_progress.jsonl") if e["event_type"] == "oom_backoff"]
    assert len(oom_events) == 2

    # Batch size probe
    best_bs = probe_max_batch_size(
        lambda bs: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")) if bs > 24 else True,
        start_batch_size=8,
        max_batch_size=64,
        device=device,
    )
    assert best_bs == 16

    # Generic PyTorch training loop on selected device (MPS or CPU)
    torch.manual_seed(0)
    X = torch.randn(64, 4)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1]).unsqueeze(1)
    loader = [(X[:32], y[:32]), (X[32:], y[32:])]
    model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.05)

    hist = train_torch_epochs(
        model,
        loader,
        opt,
        torch.nn.MSELoss(),
        device=device,
        epochs=6,
        grad_accum_steps=2,
        max_grad_norm=1.0,
        progress=sink,
        fold=0,
    )
    assert hist["epochs_completed"] == 6
    assert hist["train_losses"][-1] < hist["train_losses"][0]

    # Cooperative cancellation inside PyTorch loop
    sentinel = CancelSentinel()
    sentinel.request_cancel("stop_torch")
    with pytest.raises(CancelledError):
        train_torch_epochs(
            model,
            loader,
            opt,
            torch.nn.MSELoss(),
            device=device,
            epochs=3,
            cancel_sentinel=sentinel,
        )


def test_ensemble_math_nested_blending_calibration_and_orthogonality() -> None:
    rng = np.random.default_rng(123)
    n = 300
    folds = np.repeat(np.arange(5), n // 5)
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    y = ((z1 + z2 + rng.normal(scale=0.4, size=n)) > 0).astype(int)

    # Model A sees mainly z1; Model B is near-twin of A; Model C sees orthogonal z2
    p_a = 1.0 / (1.0 + np.exp(-1.5 * z1 + rng.normal(scale=0.15, size=n)))
    p_b = 1.0 / (1.0 + np.exp(-1.5 * z1 + rng.normal(scale=0.16, size=n)))
    p_c = 1.0 / (1.0 + np.exp(-1.5 * z2 + rng.normal(scale=0.15, size=n)))

    # Holdout set
    hz1 = rng.normal(size=100)
    hz2 = rng.normal(size=100)
    hp_a = 1.0 / (1.0 + np.exp(-1.5 * hz1))
    hp_b = 1.0 / (1.0 + np.exp(-1.5 * hz1))
    hp_c = 1.0 / (1.0 + np.exp(-1.5 * hz2))

    # Orthogonality checks: A & B are correlated twins; C uses orthogonal features
    ortho = compute_oof_orthogonality({"m_a": p_a, "m_b": p_b, "m_c": p_c}, y, task_type="binary")
    assert ortho["residual_pearson"]["m_a"]["m_b"] > 0.85
    assert abs(ortho["prediction_pearson"]["m_a"]["m_c"]) < 0.25
    assert ortho["residual_pearson"]["m_a"]["m_c"] < ortho["residual_pearson"]["m_a"]["m_b"]
    assert ortho["candidate_diversity"]["m_c"]["orthogonality_score"] > ortho["candidate_diversity"]["m_a"]["orthogonality_score"]

    # Regression residual orthogonality with shared signal and independent error modes
    y_reg = z1 + z2
    eps_shared = rng.normal(scale=0.5, size=n)
    eps_orth = rng.normal(scale=0.5, size=n)
    reg_a = y_reg + eps_shared
    reg_b = y_reg + eps_shared + rng.normal(scale=0.05, size=n)
    reg_c = y_reg + eps_orth
    reg_ortho = compute_oof_orthogonality({"r_a": reg_a, "r_b": reg_b, "r_c": reg_c}, y_reg, task_type="regression")
    assert reg_ortho["residual_pearson"]["r_a"]["r_b"] > 0.95
    assert abs(reg_ortho["residual_pearson"]["r_a"]["r_c"]) < 0.20
    assert reg_ortho["candidate_diversity"]["r_c"]["orthogonality_score"] > 0.80

    # Caruana, SLSQP, Nelder-Mead, Rank Average, and Nested CV Blend
    car = caruana_hill_climbing([p_a, p_b, p_c], y, "roc_auc", max_iters=30)
    slsqp = optimize_blend_weights([p_a, p_b, p_c], y, "log_loss", method="slsqp")
    nm = optimize_blend_weights([p_a, p_b, p_c], y, "log_loss", method="nelder_mead")
    ranked = rank_average([p_a, p_b, p_c], weights=[0.4, 0.1, 0.5])
    assert ranked.shape == (n,)

    nested = nested_cv_blend(
        [p_a, p_b, p_c],
        y,
        folds,
        "roc_auc",
        method="slsqp",
        holdout_list=[hp_a, hp_b, hp_c],
    )
    assert nested.nested_cv_score > max(caruana_hill_climbing([p_a], y, "roc_auc").score, caruana_hill_climbing([p_c], y, "roc_auc").score)
    assert nested.holdout_pred is not None and nested.holdout_pred.shape == (100,)
    assert np.isclose(nested.mean_weights.sum(), 1.0)
    assert np.isclose(car.weights.sum(), 1.0)
    assert np.isclose(slsqp.weights.sum(), 1.0)
    assert np.isclose(nm.weights.sum(), 1.0)

    # Leak-free probability calibration & threshold tuning
    miscalibrated = np.clip(p_a**0.3, 1e-4, 1.0 - 1e-4)
    cal = calibrate_probabilities(miscalibrated, y, method="platt", folds=folds, holdout_probs=hp_a**0.3)
    assert cal.calibrated_log_loss < cal.raw_log_loss
    assert cal.calibrated_holdout is not None and cal.calibrated_holdout.shape == (100,)

    thr = optimize_binary_threshold(nested.nested_oof, y, metric="f1", folds=folds)
    assert 0.05 <= thr.best_threshold <= 0.95
    assert thr.nested_cv_score > 0.70

    # Multiclass temperature calibration + nested blend
    mc_y = rng.integers(0, 3, size=90)
    mc_folds = np.repeat(np.arange(3), 30)
    logits = rng.normal(size=(90, 3))
    for i in range(90):
        logits[i, mc_y[i]] += 2.0
    mc_p1 = np.exp(logits * 2.5)
    mc_p1 /= mc_p1.sum(axis=1, keepdims=True)
    mc_p2 = np.exp((logits + rng.normal(scale=0.3, size=(90, 3))) * 1.5)
    mc_p2 /= mc_p2.sum(axis=1, keepdims=True)

    mc_cal = calibrate_probabilities(mc_p1, mc_y, method="temperature", folds=mc_folds)
    assert mc_cal.calibrated_log_loss <= mc_cal.raw_log_loss + 0.05
    mc_blend = nested_cv_blend([mc_p1, mc_p2], mc_y, mc_folds, "multiclass_log_loss", method="slsqp")
    assert mc_blend.nested_oof.shape == (90, 3)
