"""Session 2 Python integration tests for data sealing, authoritative evaluation, and Kaggle GPU pool."""

from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path

import pytest

from mlrescurix.config import load_config
from mlrescurix.kaggle_runner import (
    AsyncKaggleRunner,
    resolve_kaggle_input_dir,
    validate_output_url,
    write_output_manifest,
)
from mlrescurix.rust_bridge import RustHarnessBridge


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


def test_bridge_seal_data_and_authoritative_evaluation(
    tmp_path: Path, compiled_harness_binary: Path
) -> None:
    bridge = RustHarnessBridge(
        state_dir=tmp_path / "state",
        project_id="proj_s2_py",
        binary_path=compiled_harness_binary,
    )
    bridge.init_state()

    raw_csv = tmp_path / "dataset.csv"
    rows = ["entity,feat_a,feat_b,target"]
    for i in range(40):
        rows.append(f"grp_{i % 10},{i * 1.7:.3f},{i * 11 + 5},{i % 2}")
    raw_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    seal = bridge.seal_data(
        input_path=raw_csv,
        target_column="target",
        group_column="entity",
        strategy="group",
        n_folds=4,
        holdout_fraction=0.2,
        fail_on_leakage=True,
    )
    assert seal["strategy_used"] == "group"
    assert seal["leakage_audit"]["passed"] is True
    assert seal["leakage_audit"]["group_overlap_holdout_count"] == 0
    assert seal["leakage_audit"]["group_overlap_cv_count"] == 0

    holdout_feat = Path(seal["holdout_features_path"]).read_text(encoding="utf-8")
    assert "target" not in holdout_feat.splitlines()[0]

    # Build perfect OOF predictions + train predictions for gap verification
    dev_labels = Path(seal["dev_labels_path"]).read_text(encoding="utf-8").splitlines()[1:]
    oof_lines = ["__mlr_row_id,prediction"]
    for line in dev_labels:
        rid, _fold, y = line.split(",")
        prob = 0.92 if y == "1" else 0.08
        oof_lines.append(f"{rid},{prob}")
    oof_path = tmp_path / "oof.csv"
    oof_path.write_text("\n".join(oof_lines) + "\n", encoding="utf-8")

    eval_res = bridge.evaluate_predictions(
        candidate_id="cand_py_1",
        metric="roc_auc",
        labels_path=seal["dev_labels_path"],
        predictions_path=oof_path,
        train_predictions_path=oof_path,
        latency_ms=45,
        peak_rss_bytes=2_000_000,
    )
    assert eval_res["score"] == pytest.approx(1.0)
    assert eval_res["train_val_gap"] == pytest.approx(0.0)
    assert len(eval_res["fold_scores"]) == 4

    # Verify SQLite persistence
    with sqlite3.connect(tmp_path / "state" / "state.sqlite") as conn:
        cnt = conn.execute("SELECT count(*) FROM evaluations WHERE project_id='proj_s2_py'").fetchone()[0]
        assert cnt == 1

    # Custom Python metric in isolated subprocess
    metric_py = tmp_path / "custom_acc.py"
    metric_py.write_text(
        "def score(y_true, y_pred):\n"
        "    hits = sum(1 for yt, yp in zip(y_true, y_pred) if (yp >= 0.5) == (yt == 1))\n"
        "    return hits / len(y_true)\n",
        encoding="utf-8",
    )
    custom_res = bridge.evaluate_predictions(
        candidate_id="cand_py_custom",
        metric="custom",
        labels_path=seal["dev_labels_path"],
        predictions_path=oof_path,
        custom_metric_path=metric_py,
        higher_is_better=True,
    )
    assert custom_res["score"] == pytest.approx(1.0)


def test_async_kaggle_runner_manifest_and_url_guards(
    tmp_path: Path, compiled_harness_binary: Path
) -> None:
    validate_output_url("https://storage.googleapis.com/kaggle-blobs/x.csv")
    validate_output_url("https://kkb-production.kaggleusercontent.com/y.csv")
    with pytest.raises(ValueError):
        validate_output_url("https://untrusted.example.com/x.csv")

    # Kaggle 2026 nested input mount resolution
    kroot = tmp_path / "kaggle_input"
    nested = kroot / "datasets" / "ahkhan786" / "mlr-dev-abc123"
    nested.mkdir(parents=True)
    (nested / "train.csv").write_text("x,y\n1,0\n", encoding="utf-8")
    assert resolve_kaggle_input_dir("ahkhan786/mlr-dev-abc123", input_root=kroot, marker_file="train.csv") == nested

    # Manifest helper test
    out_dir = tmp_path / "out_stage"
    out_dir.mkdir()
    (out_dir / "preds.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    manifest_path = write_output_manifest(out_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "preds.csv" in manifest["files"]
    assert len(manifest["files"]["preds.csv"]) == 64

    # Full mocked AsyncKaggleRunner lifecycle
    cfg = tmp_path / ".config"
    cfg.mkdir()
    (cfg / "kaggle.json").write_text(
        json.dumps({"username": "anchor_py", "key": "k", "token": "KGAT_tok"}),
        encoding="utf-8",
    )
    (cfg / "kaggle-secondary.token").write_text("sec_py:KGAT_sec\n", encoding="utf-8")

    bridge = RustHarnessBridge(
        state_dir=tmp_path / "state",
        project_id="proj_kaggle_py",
        binary_path=compiled_harness_binary,
    )
    bridge.init_state()
    runner = AsyncKaggleRunner(bridge)
    accounts = runner.discover(config_dir=cfg, enable_secondary=True)
    assert len(accounts) == 2

    dev_dir = tmp_path / "dev"
    dev_dir.mkdir()
    (dev_dir / "train.csv").write_text("x,y\n1,0\n2,1\n", encoding="utf-8")

    mock_file = tmp_path / "kaggle_mock.json"
    mock_file.write_text(
        json.dumps(
            {
                "status_sequence": [
                    {
                        "state": "",
                        "effective_slug": "optimization-job-py-1",
                        "raw_output": 'anchor_py/optimization-job-py-1 has status "KernelWorkerStatus.QUEUED"',
                    },
                    {
                        "state": "",
                        "effective_slug": "optimization-job-py-1",
                        "raw_output": 'anchor_py/optimization-job-py-1 has status "KernelWorkerStatus.COMPLETE"',
                    },
                ],
                "output_files": {"oof.csv": "__mlr_row_id,prediction\n0,0.1\n1,0.9\n"},
                "tamper_manifest": False,
            }
        ),
        encoding="utf-8",
    )

    sync1 = runner.sync_dev_dataset(dev_dir, account_username="anchor_py", mock_path=mock_file)
    assert sync1["cached"] is False
    sync2 = runner.sync_dev_dataset(dev_dir, account_username="anchor_py", mock_path=mock_file)
    assert sync2["cached"] is True

    script = tmp_path / "gpu_train.py"
    script.write_text("print('training on gpu')\n", encoding="utf-8")
    job = runner.submit_async(
        script_path=script,
        accelerator="gpu",
        dataset_sources=[sync1["dataset_slug"]],
        job_id="py_kjob_1",
        mock_path=mock_file,
    )
    assert job["state"] == "queued"

    # First poll returns QUEUED from fixture[0]
    st_q = runner.status(job_id="py_kjob_1", mock_path=mock_file)
    assert st_q["state"] == "queued"

    # Advance mock to COMPLETE for wait_and_collect
    mock_complete = tmp_path / "kaggle_mock_complete.json"
    mock_complete.write_text(
        json.dumps(
            {
                "status_sequence": [
                    {
                        "state": "",
                        "effective_slug": "optimization-job-py-1",
                        "raw_output": 'anchor_py/optimization-job-py-1 has status "KernelWorkerStatus.COMPLETE"',
                    }
                ],
                "output_files": {"oof.csv": "__mlr_row_id,prediction\n0,0.1\n1,0.9\n"},
                "tamper_manifest": False,
            }
        ),
        encoding="utf-8",
    )

    collected = runner.wait_and_collect(
        job_id="py_kjob_1",
        dest_dir=tmp_path / "collected",
        lease_token=job["lease_token"],
        poll_interval_seconds=0.05,
        timeout_seconds=10.0,
        mock_path=mock_complete,
    )
    assert collected["state"] == "verified"
    assert (tmp_path / "collected" / "oof.csv").is_file()

    # Tampered manifest must fail collection
    mock_tamper = tmp_path / "kaggle_mock_tamper.json"
    mock_tamper.write_text(
        json.dumps(
            {
                "status_sequence": [],
                "output_files": {"oof.csv": "__mlr_row_id,prediction\n0,0.1\n1,0.9\n"},
                "tamper_manifest": True,
            }
        ),
        encoding="utf-8",
    )
    job2 = runner.submit_async(
        script_path=script,
        accelerator="gpu",
        job_id="py_kjob_2",
        mock_path=mock_tamper,
    )
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        runner.collect(
            job_id="py_kjob_2",
            dest_dir=tmp_path / "collected_bad",
            lease_token=job2["lease_token"],
            mock_path=mock_tamper,
        )
