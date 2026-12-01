"""Session 5 comprehensive tests: micro-pilot, hybrid compute router, bundle v3 packager/serve/verify, and CLI."""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from mlrescurix.agent.orchestrator import MainOrchestrator
from mlrescurix.agent.react_loop import ScriptedChatMockRouter
from mlrescurix.bundle import BUNDLE_SCHEMA_VERSION, package_bundle
from mlrescurix.bundle.packager import _render_serve_py
from mlrescurix.cli import main as cli_main
from mlrescurix.compute import HybridComputeRouter, MicroPilotReport, run_micro_pilot
from mlrescurix.config import load_config
from mlrescurix.kaggle_runner import write_output_manifest
from mlrescurix.rust_bridge import RustHarnessBridge
from mlrescurix.sdk.verifier import IsolatedVerifier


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


def _make_sealed_dataset(tmp_path: Path, binary_path: Path, project_id: str = "proj_s5") -> tuple[RustHarnessBridge, dict, Path]:
    bridge = RustHarnessBridge(
        state_dir=tmp_path / "state",
        project_id=project_id,
        binary_path=binary_path,
    )
    bridge.init_state()

    rng = np.random.default_rng(123)
    n = 140
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = ((1.8 * x1 - 1.1 * x2 + rng.normal(scale=0.3, size=n)) > 0).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    raw_csv = tmp_path / "raw_dataset.csv"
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
    return bridge, seal, raw_csv


def _write_logreg_candidate(path: Path) -> Path:
    path.write_text(
        """
from sklearn.linear_model import LogisticRegression
from mlrescurix.sdk.candidate import BaseCandidate, CandidateMetadata, FoldFitResult

class Candidate(BaseCandidate):
    def get_metadata(self):
        return CandidateMetadata(
            candidate_id="cand_s5_logreg",
            family="linear_probe",
            modality="tabular",
            execution_mode="kfold_bag",
        )

    def fit_fold(self, ctx):
        X = ctx.train_df[["x1", "x2"]].to_numpy(dtype=float)
        y = ctx.train_df[ctx.target_column].to_numpy(dtype=int)
        m = LogisticRegression(max_iter=200).fit(X, y)
        return FoldFitResult(model=m)

    def predict(self, model, features_df, ctx):
        assert ctx.target_column not in features_df.columns
        return model.predict_proba(features_df[["x1", "x2"]].to_numpy(dtype=float))[:, 1]
""",
        encoding="utf-8",
    )
    return path


def _make_tool_call_resp(call_id: str, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": f"resp_{call_id}",
        "provider": "fixture",
        "model": "deepseek-ai/deepseek-v4.1-flash-1017",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
        "finish_reason": "tool_calls",
        "truncated": False,
        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30, "cached_tokens": 0},
        "latency_ms": 2,
    }


def _make_text_resp(text: str) -> Dict[str, Any]:
    return {
        "id": "resp_text",
        "provider": "fixture",
        "model": "deepseek-ai/deepseek-v4.1-flash-1017",
        "content": text,
        "tool_calls": [],
        "finish_reason": "stop",
        "truncated": False,
        "usage": {"prompt_tokens": 15, "completion_tokens": 8, "total_tokens": 23, "cached_tokens": 0},
        "latency_ms": 2,
    }


def test_micro_pilot_fidelity_gate_and_oom_detection(
    tmp_path: Path, compiled_harness_binary: Path
) -> None:
    bridge, seal, _ = _make_sealed_dataset(tmp_path, compiled_harness_binary, "proj_s5_pilot")
    cand_ok = _write_logreg_candidate(tmp_path / "cand_ok.py")

    report = run_micro_pilot(
        cand_ok,
        seal["dev_dir"],
        output_dir=tmp_path / "pilot_ok",
        bridge=bridge,
        max_probe_rows=48,
        probe_folds=1,
    )
    assert report.passed is True
    assert report.oom_observed is False
    assert report.probe_rows <= 48
    assert report.probe_folds == 1
    assert report.peak_rss_bytes > 0
    assert report.throughput_rows_per_sec > 0
    assert report.device in ("mps", "cpu", "cuda")
    assert report.estimated_full_wall_seconds > 0

    # OOM simulation candidate
    cand_oom = tmp_path / "cand_oom.py"
    cand_oom.write_text(
        """
def get_metadata():
    return {"candidate_id": "cand_oom", "family": "dl_test", "modality": "tabular"}

def fit_fold(ctx):
    raise RuntimeError("MPS backend out of memory: allocation failed")

def predict(model, features_df, ctx):
    return [0.5] * len(features_df)
""",
        encoding="utf-8",
    )
    oom_report = run_micro_pilot(
        cand_oom,
        seal["dev_dir"],
        output_dir=tmp_path / "pilot_oom",
        bridge=bridge,
        max_probe_rows=32,
        probe_folds=1,
    )
    assert oom_report.passed is False
    assert oom_report.oom_observed is True
    assert "OOM" in oom_report.reason


def test_hybrid_compute_router_modes_mocked_kaggle_and_crash_reattach(
    tmp_path: Path, compiled_harness_binary: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Routing modes: local_only, auto (RAM/runtime/OOM -> Kaggle), kaggle_prefer
    bridge_auto, seal, _ = _make_sealed_dataset(tmp_path / "r1", compiled_harness_binary, "proj_s5_router")
    router = HybridComputeRouter(bridge_auto)
    fake_accounts = [
        {"username": "anchor_user", "is_anchor": True, "gpu_hours_remaining": 30.0},
        {"username": "worker_gpu_1", "is_anchor": False, "gpu_hours_remaining": 25.0},
    ]

    small_pilot = MicroPilotReport(
        candidate_id="c1",
        family="linear",
        modality="tabular",
        device="mps",
        probe_rows=48,
        probe_folds=1,
        total_dev_rows=100,
        total_folds=4,
        probe_wall_ms=120,
        peak_rss_bytes=120 * 1024 * 1024,
        peak_rss_mb=120.0,
        oom_observed=False,
        throughput_rows_per_sec=400.0,
        estimated_full_wall_seconds=1.5,
        estimated_full_ram_mb=150.0,
        passed=True,
        reason="ok",
    )
    d_local = router.decide(small_pilot, kaggle_accounts_override=fake_accounts)
    assert d_local.target == "local"
    assert d_local.ram_mb <= 512

    huge_pilot = MicroPilotReport(
        candidate_id="c2",
        family="transformer",
        modality="text",
        device="mps",
        probe_rows=32,
        probe_folds=1,
        total_dev_rows=10000,
        total_folds=5,
        probe_wall_ms=5000,
        peak_rss_bytes=2000 * 1024 * 1024,
        peak_rss_mb=2000.0,
        oom_observed=False,
        throughput_rows_per_sec=6.4,
        estimated_full_wall_seconds=7800.0,
        estimated_full_ram_mb=32768.0,
        passed=False,
        reason="exceeds host",
    )
    d_kaggle = router.decide(huge_pilot, kaggle_accounts_override=fake_accounts)
    assert d_kaggle.target == "kaggle"
    # Secondary compute-only account selected before anchor
    assert d_kaggle.kaggle_account == "worker_gpu_1"

    monkeypatch.setenv("MLR_KAGGLE_MODE", "local_only")
    bridge_local_only = RustHarnessBridge(
        state_dir=tmp_path / "r1" / "state",
        project_id="proj_s5_router",
        binary_path=compiled_harness_binary,
    )
    d_forced_local = HybridComputeRouter(bridge_local_only).decide(
        huge_pilot, kaggle_accounts_override=fake_accounts
    )
    assert d_forced_local.target == "local"

    monkeypatch.setenv("MLR_KAGGLE_MODE", "kaggle_prefer")
    bridge_k_pref = RustHarnessBridge(
        state_dir=tmp_path / "r1" / "state",
        project_id="proj_s5_router",
        binary_path=compiled_harness_binary,
    )
    d_k_pref = HybridComputeRouter(bridge_k_pref).decide(
        small_pilot, kaggle_accounts_override=fake_accounts
    )
    assert d_k_pref.target == "kaggle"
    monkeypatch.delenv("MLR_KAGGLE_MODE", raising=False)

    # 2. End-to-end async Kaggle dispatch + SHA-256 manifest + OOF Rust evaluation + crash reattach
    # Generate valid OOF predictions locally so the mocked Kaggle output matches dev rows
    cand_p = _write_logreg_candidate(tmp_path / "r1" / "cand_k.py")
    local_ref = IsolatedVerifier(bridge_auto).verify(
        cand_p,
        seal["dev_dir"],
        seal["dev_labels_path"],
        tmp_path / "r1" / "ref_out",
        metric="roc_auc",
        ram_mb=512,
    )

    output_files_map: Dict[str, str] = {}
    for fname in ("oof_predictions.csv", "train_predictions.csv", "holdout_predictions.csv", "worker_summary.json"):
        src_f = tmp_path / "r1" / "ref_out" / fname
        if src_f.is_file():
            output_files_map[fname] = src_f.read_text(encoding="utf-8")

    cfg_dir = tmp_path / "r1" / "kcfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "kaggle.json").write_text(
        json.dumps({"username": "anchor_mock", "key": "mock_key_123"}), encoding="utf-8"
    )
    bridge_auto.kaggle_discover(config_dir=cfg_dir, enable_secondary=True)

    mock_kaggle = tmp_path / "r1" / "mock_kaggle.json"
    mock_kaggle.write_text(
        json.dumps(
            {
                "status_sequence": [
                    {"state": "complete", "effective_slug": "", "raw_output": "KernelWorkerStatus.COMPLETE"},
                ],
                "output_files": output_files_map,
            }
        ),
        encoding="utf-8",
    )

    k_router = HybridComputeRouter(bridge_auto)
    k_receipt, k_dec = asyncio.run(
        k_router.execute_candidate(
            candidate_id="cand_k_async",
            candidate_path=cand_p,
            dev_dir=seal["dev_dir"],
            labels_path=seal["dev_labels_path"],
            output_dir=tmp_path / "r1" / "k_collected",
            metric="roc_auc",
            run_pilot=False,
            execution_target="kaggle",
            kaggle_mock_path=mock_kaggle,
            kaggle_poll_interval=0.02,
            kaggle_timeout_seconds=10.0,
        )
    )
    assert k_dec.target == "kaggle"
    assert k_receipt.cv_score == pytest.approx(local_ref.cv_score, rel=1e-6)
    assert k_receipt.metadata["compute_target"] == "kaggle"

    # 3. Crash recovery: submit a non-terminal Kaggle job, then reattach via reattach_running_jobs
    sync_info = k_router.kaggle_runner.sync_dev_dataset(seal["dev_dir"], mock_path=mock_kaggle)
    mock_running_only = tmp_path / "r1" / "mock_running.json"
    mock_running_only.write_text(
        json.dumps(
            {
                "status_sequence": [
                    {"state": "running", "effective_slug": "", "raw_output": "KernelWorkerStatus.RUNNING"}
                ],
                "output_files": output_files_map,
            }
        ),
        encoding="utf-8",
    )
    dummy_script = tmp_path / "r1" / "dummy_k.py"
    dummy_script.write_text("print('hi')\n", encoding="utf-8")
    sub = k_router.kaggle_runner.submit_async(
        dummy_script,
        dataset_sources=[sync_info["dataset_slug"]],
        job_id="job-crash-reattach-1",
        mock_path=mock_running_only,
    )
    assert sub["state"] in ("queued", "submitted", "running")

    mock_complete = tmp_path / "r1" / "mock_complete.json"
    mock_complete.write_text(
        json.dumps(
            {
                "status_sequence": [
                    {"state": "complete", "effective_slug": "", "raw_output": "KernelWorkerStatus.COMPLETE"}
                ],
                "output_files": output_files_map,
            }
        ),
        encoding="utf-8",
    )
    reattached = asyncio.run(
        k_router.reattach_running_jobs(
            dev_dir=seal["dev_dir"],
            labels_path=seal["dev_labels_path"],
            output_root=tmp_path / "r1" / "reattach_out",
            metric="roc_auc",
            poll_interval_seconds=0.02,
            timeout_seconds=10.0,
            mock_path=mock_complete,
        )
    )
    assert len(reattached) == 1
    assert reattached[0]["job_id"] == "job-crash-reattach-1"
    assert reattached[0]["status"] == "collected"
    assert reattached[0]["cv_score"] == pytest.approx(local_ref.cv_score, rel=1e-6)


def test_orchestrator_certify_and_bundle_standalone_predict_serve_and_rust_verify(
    tmp_path: Path, compiled_harness_binary: Path
) -> None:
    bridge, seal, raw_csv = _make_sealed_dataset(tmp_path, compiled_harness_binary, "proj_s5_bundle")

    # Build a synthetic test CSV (with accidental target column to verify stripping!)
    rng = np.random.default_rng(77)
    test_df = pd.DataFrame(
        {
            "__mlr_row_id": [1000 + i for i in range(12)],
            "x1": rng.normal(size=12),
            "x2": rng.normal(size=12),
            "target": [0] * 12,
        }
    )
    test_csv = tmp_path / "test_features.csv"
    test_df.to_csv(test_csv, index=False)

    cand_code = """
from sklearn.linear_model import LogisticRegression
from mlrescurix.sdk.candidate import BaseCandidate, CandidateMetadata, FoldFitResult

class Candidate(BaseCandidate):
    def get_metadata(self):
        return CandidateMetadata(
            candidate_id="cand_s5_champ",
            family="linear_probe",
            modality="tabular",
            execution_mode="kfold_bag",
        )

    def fit_fold(self, ctx):
        X = ctx.train_df[["x1", "x2"]].to_numpy(dtype=float)
        y = ctx.train_df[ctx.target_column].to_numpy(dtype=int)
        model = LogisticRegression(max_iter=200).fit(X, y)
        return FoldFitResult(model=model)

    def predict(self, model, features_df, ctx):
        assert ctx.target_column not in features_df.columns
        return model.predict_proba(features_df[["x1", "x2"]].to_numpy(dtype=float))[:, 1]
"""

    mock_search = tmp_path / "mock_search.json"
    mock_search.write_text(json.dumps({"summary_text": "Use regularized logistic probe.", "sources": []}))
    bundle_out_dir = tmp_path / "certified_bundle_v3"

    scripts = {
        "detective": [
            _make_tool_call_resp("dt1", "inspect_dataset", {"path": str(raw_csv), "target_hint": "target"}),
            _make_tool_call_resp(
                "dt2",
                "emit_dossier",
                {
                    "primary_modality": "tabular",
                    "task_type": "binary_classification",
                    "target_column": "target",
                    "summary": "Clean 2-feature binary table.",
                },
            ),
            _make_text_resp("Dossier complete."),
        ],
        "director:dir_main": [
            _make_tool_call_resp(
                "d1",
                "invoke_engineer",
                {"candidate_id": "cand_s5_champ", "task_brief": "Build LogisticRegression baseline."},
            ),
            _make_tool_call_resp("d2", "invoke_critic", {"candidate_id": "cand_s5_champ"}),
            _make_tool_call_resp(
                "d3",
                "emit_report",
                {"summary": "Verified cand_s5_champ", "best_candidate_id": "cand_s5_champ"},
            ),
            _make_text_resp("Director done."),
        ],
        "engineer:cand_s5_champ": [
            _make_tool_call_resp("e1", "write_candidate_code", {"filename": "candidate.py", "code": cand_code}),
            _make_tool_call_resp("e2", "verify_candidate", {"filename": "candidate.py", "ram_mb": 512}),
            _make_text_resp("Candidate verified."),
        ],
        "critic:cand_s5_champ": [
            _make_tool_call_resp(
                "c1",
                "submit_verdict",
                {"verdict": "accept", "leakage_risk": False, "overfitting_risk": False, "summary": "Clean CV."},
            ),
            _make_text_resp("Accepted."),
        ],
        "orchestrator": [
            _make_tool_call_resp("o1", "invoke_data_detective", {"raw_data_path": str(raw_csv), "target_hint": "target"}),
            _make_tool_call_resp(
                "o2",
                "seal_data",
                {"input_path": str(raw_csv), "target_column": "target", "metric": "roc_auc", "n_folds": 4, "holdout_fraction": 0.2},
            ),
            _make_tool_call_resp(
                "o3",
                "spawn_director",
                {
                    "director_id": "dir_main",
                    "track_name": "linear",
                    "paradigm_focus": "linear_probe",
                    "objective": "Verify baseline",
                },
            ),
            _make_tool_call_resp("o4", "await_directors", {"timeout_seconds": 30.0}),
            _make_tool_call_resp(
                "o5",
                "certify_and_bundle",
                {
                    "candidate_id": "cand_s5_champ",
                    "test_features_path": str(test_csv),
                    "bundle_dir": str(bundle_out_dir),
                },
            ),
            _make_text_resp("Certified and bundled."),
        ],
    }
    router = ScriptedChatMockRouter(tmp_path / "mock_router", scripts)

    def mock_provider(role: str, turn: int, messages: List[Dict[str, Any]], tools: Any):
        first_user = str(messages[1].get("content", "")) if len(messages) > 1 else ""
        key = role
        if role == "director":
            key = "director:dir_main"
        elif role == "engineer":
            key = "engineer:cand_s5_champ"
        elif role == "critic":
            key = "critic:cand_s5_champ"
        return router.next_mock_path(key, turn, messages, tools)

    proj_dir = tmp_path / "project"
    orch = MainOrchestrator(bridge, proj_dir, mock_path_provider=mock_provider)
    res = asyncio.run(
        orch.run(
            f"Solve {raw_csv} optimizing roc_auc and certify.",
            max_turns=12,
            search_mock_path=mock_search,
        )
    )
    assert res.stopped_reason == "stop"

    # Verify bundle structure & Rust manifest verification
    assert (bundle_out_dir / "manifest.json").is_file()
    assert (bundle_out_dir / "eval_receipt.json").is_file()
    assert (bundle_out_dir / "predict.py").is_file()
    assert (bundle_out_dir / "serve.py").is_file()
    assert (bundle_out_dir / "Dockerfile").is_file()
    assert (bundle_out_dir / "requirements.lock").is_file()
    assert (bundle_out_dir / "model_card.md").is_file()
    assert (bundle_out_dir / "submission.csv").is_file()

    manifest = json.loads((bundle_out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == BUNDLE_SCHEMA_VERSION
    assert manifest["candidate_id"] == "cand_s5_champ"
    assert "submission.csv" in manifest["files"]

    bundles_in_db = bridge.list_bundles()
    assert len(bundles_in_db) == 1
    assert bundles_in_db[0]["verified"] is True

    # Standalone predict.py execution on test_csv
    pred_out = tmp_path / "standalone_preds.csv"
    proc = subprocess.run(
        [sys.executable, str(bundle_out_dir / "predict.py"), "--input", str(test_csv), "--output", str(pred_out)],
        cwd=str(bundle_out_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout)["rows"] == 12
    sub_df = pd.read_csv(pred_out)
    assert len(sub_df) == 12
    assert sub_df["__mlr_row_id"].tolist() == test_df["__mlr_row_id"].tolist()
    assert np.all((sub_df["prediction"] >= 0.0) & (sub_df["prediction"] <= 1.0))

    # Standalone serve.py /health and /predict smoke (prevent __pycache__ in sealed bundle)
    prev_dbc = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bundle_out_dir))
    try:
        import importlib
        serve_mod = importlib.import_module("serve")
        importlib.reload(serve_mod)
        srv = serve_mod.create_server(host="127.0.0.1", port=0, bundle_dir=bundle_out_dir)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                health = json.loads(resp.read().decode("utf-8"))
                assert health["status"] == "ok"
                assert health["candidate_id"] == "cand_s5_champ"

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/predict",
                data=json.dumps({"rows": [{"x1": 1.2, "x2": -0.8, "target": 1}]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                pred_json = json.loads(resp.read().decode("utf-8"))
                assert pred_json["n_rows"] == 1
                assert 0.0 <= pred_json["predictions"][0]["prediction"] <= 1.0
        finally:
            srv.shutdown()
            srv.server_close()
    finally:
        sys.path.remove(str(bundle_out_dir))
        sys.dont_write_bytecode = prev_dbc

    # Rust verify-bundle passes before tamper and rejects after tamper
    vr = bridge.verify_bundle(bundle_out_dir)
    assert vr["verified"] is True

    (bundle_out_dir / "predict.py").write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        bridge.verify_bundle(bundle_out_dir)


def test_mlrescurix_cli_subcommands_end_to_end(
    tmp_path: Path, compiled_harness_binary: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state_dir = tmp_path / "cli_state"
    proj_dir = tmp_path / "cli_proj"
    common = [
        "--state-dir", str(state_dir),
        "--project-dir", str(proj_dir),
        "--project-id", "proj_cli_test",
        "--harness-bin", str(compiled_harness_binary),
        "--json",
    ]

    # 1. init
    assert cli_main([*common, "init"]) == 0
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["initialized"] is True
    assert init_out["resources"]["total_ram_mb"] > 0

    # 2. run --once --mock
    mock_file = tmp_path / "cli_mock.json"
    mock_file.write_text(
        json.dumps({"orchestrator": [_make_text_resp("CLI session completed cleanly.")]}),
        encoding="utf-8",
    )
    assert (
        cli_main([*common, "run", "--once", "--goal", "Analyze problem", "--mock", str(mock_file), "--max-turns", "3"])
        == 0
    )
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["stopped_reason"] == "stop"
    assert "CLI session completed" in run_out["final_text"]

    # 3. steer / pause / cancel / status / resume / gc
    bridge = RustHarnessBridge(
        state_dir=state_dir, project_id="proj_cli_test", binary_path=compiled_harness_binary
    )
    bridge.upsert_director(
        director_id="dir_cli_a",
        track_name="track_a",
        paradigm_focus="custom",
        workspace_dir=proj_dir / "tracks" / "dir_cli_a",
        status="running",
        turn_epoch=2,
    )

    assert cli_main([*common, "steer", "--director-id", "dir_cli_a", "--directive", "Focus on calibration"]) == 0
    steer_out = json.loads(capsys.readouterr().out)
    assert steer_out["enqueued"] is True
    assert steer_out["directive"]["min_epoch"] == 2

    assert cli_main([*common, "pause", "--director-id", "dir_cli_a"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "paused"

    assert cli_main([*common, "cancel", "--director-id", "dir_cli_a"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "cancelled"

    assert cli_main([*common, "status"]) == 0
    st_out = json.loads(capsys.readouterr().out)
    assert len(st_out["directors"]) == 1

    assert cli_main([*common, "resume"]) == 0
    res_out = json.loads(capsys.readouterr().out)
    assert "recovery" in res_out

    assert cli_main([*common, "gc", "--dry-run"]) == 0
    gc_out = json.loads(capsys.readouterr().out)
    assert gc_out["dry_run"] is True

    # 4. verify-bundle via CLI
    bridge_b, seal_b, _ = _make_sealed_dataset(tmp_path / "b_cli", compiled_harness_binary, "proj_cli_test")
    cand_p = _write_logreg_candidate(tmp_path / "b_cli" / "cand.py")
    bundle_dir = tmp_path / "b_cli" / "bundle_out"
    package_bundle(
        bridge_b,
        bundle_dir=bundle_dir,
        candidate_id="cand_s5_logreg",
        metric="roc_auc",
        dev_dir=seal_b["dev_dir"],
        oof_eval={"eval_id": "eval_x", "score": 0.9},
        source_path=cand_p,
        verify_with_rust=False,
    )
    assert (
        cli_main(
            [
                "--state-dir", str(tmp_path / "b_cli" / "state"),
                "--project-id", "proj_cli_test",
                "--harness-bin", str(compiled_harness_binary),
                "--json",
                "verify-bundle",
                "--bundle-dir", str(bundle_dir),
            ]
        )
        == 0
    )
    vb_out = json.loads(capsys.readouterr().out)
    assert vb_out["verified"] is True


def test_ensemble_bundle_v3_with_mixed_1d_2d_members_and_standalone_predict(
    tmp_path: Path, compiled_harness_binary: Path
) -> None:
    from mlrescurix.agent.apex import ApexCandidateInput, ApexTable
    from mlrescurix.agent.artifacts import ArtifactRegistry
    from mlrescurix.roles.ensembler import GrandmasterEnsembler

    bridge, seal, _ = _make_sealed_dataset(tmp_path, compiled_harness_binary, "proj_s5_ens")
    cand_1d = _write_logreg_candidate(tmp_path / "cand_1d.py")
    cand_2d = tmp_path / "cand_2d.py"
    cand_2d.write_text(
        """
from sklearn.ensemble import RandomForestClassifier
from mlrescurix.sdk.candidate import BaseCandidate, CandidateMetadata, FoldFitResult

class Candidate(BaseCandidate):
    def get_metadata(self):
        return CandidateMetadata(
            candidate_id="cand_s5_rf_2d",
            family="tree_ensemble",
            modality="tabular",
            execution_mode="kfold_bag",
        )

    def fit_fold(self, ctx):
        X = ctx.train_df[["x1", "x2"]].to_numpy(dtype=float)
        y = ctx.train_df[ctx.target_column].to_numpy(dtype=int)
        m = RandomForestClassifier(n_estimators=20, random_state=ctx.seed).fit(X, y)
        return FoldFitResult(model=m)

    def predict(self, model, features_df, ctx):
        return model.predict_proba(features_df[["x1", "x2"]].to_numpy(dtype=float))
""",
        encoding="utf-8",
    )

    verifier = IsolatedVerifier(bridge)
    r1 = verifier.verify(
        cand_1d, seal["dev_dir"], seal["dev_labels_path"], tmp_path / "v1", metric="roc_auc", ram_mb=512
    )
    r2 = verifier.verify(
        cand_2d, seal["dev_dir"], seal["dev_labels_path"], tmp_path / "v2", metric="roc_auc", ram_mb=512
    )

    proj_dir = tmp_path / "ens_proj"
    apex = ApexTable(bridge, proj_dir)
    apex.recompute(
        [
            ApexCandidateInput(
                candidate_id=r1.candidate_id,
                family=r1.family,
                modality=r1.modality,
                eval_id=r1.eval_id,
                cv_score=r1.cv_score,
                fold_std=float(r1.fold_std or 0.0),
                oof_path=r1.oof_predictions_path,
                source_path=cand_1d,
            ),
            ApexCandidateInput(
                candidate_id=r2.candidate_id,
                family=r2.family,
                modality=r2.modality,
                eval_id=r2.eval_id,
                cv_score=r2.cv_score,
                fold_std=float(r2.fold_std or 0.0),
                oof_path=r2.oof_predictions_path,
                source_path=cand_2d,
            ),
        ],
        labels_path=seal["dev_labels_path"],
        target_column="target",
        higher_is_better=True,
    )

    arts = ArtifactRegistry(bridge, proj_dir)
    ens = GrandmasterEnsembler(
        bridge,
        apex,
        arts,
        dev_dir=seal["dev_dir"],
        labels_path=seal["dev_labels_path"],
        metric="roc_auc",
        higher_is_better=True,
    )
    ens_res = ens.blend_deterministic(method="nested_slsqp", calibrate=False)
    h_eval = bridge.evaluate_predictions(
        candidate_id=ens_res["ensemble_id"],
        metric="roc_auc",
        labels_path=seal["holdout_labels_path"],
        predictions_path=ens_res["holdout_predictions_path"],
        split_kind="holdout",
    )

    test_df = pd.read_csv(Path(seal["dev_dir"]) / "holdout_features.csv")
    test_csv = tmp_path / "ens_test.csv"
    test_df.to_csv(test_csv, index=False)

    ens_bundle_dir = tmp_path / "ens_bundle_v3"
    pkg = package_bundle(
        bridge,
        bundle_dir=ens_bundle_dir,
        candidate_id=ens_res["ensemble_id"],
        metric="roc_auc",
        dev_dir=seal["dev_dir"],
        oof_eval=ens_res,
        holdout_eval=h_eval,
        ensemble_spec=ens_res,
        member_sources={
            r1.candidate_id: (cand_1d, r1.oof_predictions_path.parent / "artifacts", "kfold_bag"),
            r2.candidate_id: (cand_2d, r2.oof_predictions_path.parent / "artifacts", "kfold_bag"),
        },
        test_features_path=test_csv,
        verify_with_rust=True,
    )
    assert pkg["rust_verification"]["verified"] is True
    assert Path(pkg["submission_path"]).is_file()
    sub = pd.read_csv(pkg["submission_path"])
    assert len(sub) == len(test_df)
    assert "prediction" in sub.columns

