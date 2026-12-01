"""Session 4 comprehensive tests for two-tier orchestration, ReAct roles, Apex QD, checkpoints, skills, and GC."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from mlrescurix.agent import (
    ApexCandidateInput,
    ApexTable,
    ArtifactRegistry,
    CheckpointManager,
    LineageGraph,
    MainOrchestrator,
    ProjectMemoryManager,
    ScriptedChatMockRouter,
    SkillLoader,
    compact_history,
    gc_prune,
)
from mlrescurix.config import load_config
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


def _make_tool_call_resp(call_id: str, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": f"resp_{call_id}",
        "model": "deepseek-ai/deepseek-v4.1-flash-1017",
        "provider": "fixture",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
        "finish_reason": "tool_calls",
        "truncated": False,
        "usage": {"prompt_tokens": 30, "completion_tokens": 15, "total_tokens": 45, "cached_tokens": 10},
        "latency_ms": 3,
    }


def _make_multi_tool_call_resp(calls: List[tuple[str, str, Dict[str, Any]]]) -> Dict[str, Any]:
    return {
        "id": f"resp_{calls[0][0]}",
        "model": "deepseek-ai/deepseek-v4.1-flash-1017",
        "provider": "fixture",
        "content": None,
        "tool_calls": [
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            for cid, name, args in calls
        ],
        "finish_reason": "tool_calls",
        "truncated": False,
        "usage": {"prompt_tokens": 35, "completion_tokens": 20, "total_tokens": 55, "cached_tokens": 12},
        "latency_ms": 4,
    }


def _make_text_resp(text: str) -> Dict[str, Any]:
    return {
        "id": "resp_text",
        "model": "deepseek-ai/deepseek-v4.1-flash-1017",
        "provider": "fixture",
        "content": text,
        "tool_calls": [],
        "finish_reason": "stop",
        "truncated": False,
        "usage": {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32, "cached_tokens": 5},
        "latency_ms": 2,
    }


def test_checkpoints_crash_recovery_and_epoch_fenced_directives(
    tmp_path: Path, compiled_harness_binary: Path
) -> None:
    bridge = RustHarnessBridge(
        state_dir=tmp_path / "state",
        project_id="proj_s4_ckpt",
        binary_path=compiled_harness_binary,
    )
    bridge.init_state()

    proj_dir = tmp_path / "project"
    ws_dir = proj_dir / "tracks" / "dir_a"
    ws_dir.mkdir(parents=True)
    cand_file = ws_dir / "candidates" / "c1" / "candidate.py"
    cand_file.parent.mkdir(parents=True)
    cand_file.write_text("VALUE = 1\n", encoding="utf-8")

    # Acquire a lease with a dead PID and verify recover_on_resume reaps it
    dead_lease = bridge.acquire_lease(role="engineer", ram_mb=128, threads=1, pid=999997)
    assert dead_lease["lease_id"]

    # Register director + epoch-fenced directives
    bridge.upsert_director(
        director_id="dir_a",
        track_name="track_alpha",
        paradigm_focus="custom_gbdt",
        workspace_dir=ws_dir,
        status="running",
        turn_epoch=2,
        budget_json={"max_turns": 12},
    )
    bridge.enqueue_directive("dir_a", "Immediate steering", min_epoch=2, directive_id="d_now")
    bridge.enqueue_directive("dir_a", "Future epoch steering", min_epoch=4, directive_id="d_later")

    assert [d["directive_id"] for d in bridge.consume_directives("dir_a", 2)] == ["d_now"]
    assert bridge.consume_directives("dir_a", 2) == []
    assert [d["directive_id"] for d in bridge.consume_directives("dir_a", 4)] == ["d_later"]

    ckpts = CheckpointManager(bridge, proj_dir)
    saved = ckpts.save_checkpoint(
        director_id="dir_a",
        turn_epoch=2,
        candidate_id="c1",
        source_path=cand_file,
        workspace_dir=ws_dir,
        snapshot_workspace=True,
        state_json={"turn_epoch": 2, "note": "verified snapshot"},
        checkpoint_id="ckpt_e2",
    )
    assert saved["checkpoint_id"] == "ckpt_e2"
    assert saved["source_sha256"]

    # Mutate workspace file, then restore from checkpoint
    cand_file.write_text("VALUE = 999\n", encoding="utf-8")
    restored = ckpts.restore_checkpoint("ckpt_e2", target_workspace_dir=ws_dir)
    assert "VALUE = 1" in cand_file.read_text(encoding="utf-8")
    assert restored["checkpoint"]["state_json"]["note"] == "verified snapshot"

    # Simulate running Kaggle job in SQLite + crash recovery
    with sqlite3.connect(tmp_path / "state" / "state.sqlite") as conn:
        conn.execute(
            "INSERT INTO kaggle_jobs(job_id, project_id, account_username, kernel_slug, state, accelerator, lease_token, created_ms, updated_ms) "
            "VALUES('kjob_live', 'proj_s4_ckpt', 'u1', 'u1/k1', 'running', 'gpu', 'tok1', 1000, 1000)"
        )
        conn.commit()

    snap = ckpts.recover_on_resume()
    assert snap["reaped_leases"] == 1
    assert bridge.resource_status()["active_leases"] == 0
    assert len(snap["running_kaggle_jobs"]) == 1
    assert snap["running_kaggle_jobs"][0]["job_id"] == "kjob_live"
    assert snap["latest_checkpoints"]["dir_a"]["checkpoint_id"] == "ckpt_e2"


def test_skills_memory_artifacts_lineage_apex_qd_and_gc_protection(
    tmp_path: Path, compiled_harness_binary: Path
) -> None:
    cfg = load_config()
    loader = SkillLoader(cfg.repo_root / cfg.skills_and_memory.skills_dir)
    skills = loader.list_skills()
    skill_names = {s["name"] for s in skills}
    assert {
        "tabular-gbdt-fe",
        "deep-learning-training",
        "nlp-text-encoders",
        "vision-multimodal",
        "time-series-panel",
        "ensembling-calibration",
    }.issubset(skill_names)
    assert "FoldIsolatedPipeline" in loader.load_skill("tabular-gbdt-fe")
    with pytest.raises(ValueError):
        loader.load_skill("../etc/passwd")

    proj_dir = tmp_path / "proj_qd"
    proj_dir.mkdir()
    mem = ProjectMemoryManager(proj_dir / "MEMORY.md")
    mem.append("Group split prevents patient leakage", category="cv", author="director_1")
    assert "Group split prevents patient leakage" in mem.read()
    with pytest.raises(PermissionError, match="Lockbox guard"):
        mem.append("Observed holdout_score=0.99", category="leak")

    bridge = RustHarnessBridge(
        state_dir=tmp_path / "state",
        project_id="proj_s4_qd",
        binary_path=compiled_harness_binary,
    )
    bridge.init_state()

    # Artifacts registry with open-ended custom kinds + SHA-256 + INDEX.md
    reg = ArtifactRegistry(bridge, proj_dir)
    plot_file = proj_dir / "artifacts" / "resid_plot.png"
    plot_file.write_bytes(b"\x89PNG\r\n\x1a\nfakepng")
    report_file = proj_dir / "artifacts" / "custom_diagnostics.md"
    report_file.write_text("# Diagnostics\nClean calibration.\n", encoding="utf-8")
    reg.register(plot_file, kind="residual_quantile_chart", summary="Residual chart", producer="engineer_1")
    reg.register(report_file, kind="custom_md_audit", summary="Diagnostic markdown", producer="critic")
    assert all(reg.verify_checksums().values())
    index_txt = (proj_dir / "artifacts" / "INDEX.md").read_text(encoding="utf-8")
    assert "residual_quantile_chart" in index_txt
    assert "custom_md_audit" in index_txt

    # Lockbox artifact registration refused
    lock_file = proj_dir / "lockbox" / "holdout_labels.csv"
    lock_file.parent.mkdir(parents=True)
    lock_file.write_text("__mlr_row_id,target\n0,1\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="Lockbox guard"):
        reg.register(lock_file, kind="leak", summary="bad", producer="bad")

    # Lineage + Apex QD (test lower-is-better RMSE sign flip + open-ended family champions + OOF orthogonality)
    rng = np.random.default_rng(7)
    n = 60
    y = rng.normal(loc=10.0, scale=2.0, size=n)
    labels_path = proj_dir / "dev_labels.csv"
    pd.DataFrame({"__mlr_row_id": np.arange(n), "fold": np.repeat([0, 1, 2], 20), "target": y}).to_csv(
        labels_path, index=False
    )

    lineage = LineageGraph(bridge, proj_dir)
    apex = ApexTable(bridge, proj_dir, top_k=2, per_paradigm_k=1, fold_std_penalty_lambda=0.5)

    # Create 4 candidates across 3 open-ended families
    cands: List[ApexCandidateInput] = []
    specs = [
        ("c_gbdt_root", "gbdt_v1", None, y + rng.normal(scale=0.3, size=n), 0.30, 0.02, "accept"),
        ("c_gbdt_child", "gbdt_v1", "c_gbdt_root", y + rng.normal(scale=0.22, size=n), 0.22, 0.01, "accept"),
        ("c_neural_alt", "neural_residual", None, y + rng.normal(scale=0.45, size=n), 0.45, 0.02, "accept"),
        ("c_failed_heavy", "linear_ridge", None, y + rng.normal(scale=1.2, size=n), 1.20, 0.25, "reject"),
    ]
    for cid, fam, par, preds, rmse, fstd, verdict in specs:
        cdir = proj_dir / "tracks" / "t1" / "candidates" / cid
        cdir.mkdir(parents=True)
        src = cdir / "candidate.py"
        src.write_text(f"# {cid}\ndef predict(m, x): return 0\n", encoding="utf-8")
        (cdir / "model_weights.safetensors").write_bytes(b"W" * 2048)
        (cdir / "tmp").mkdir()
        (cdir / "tmp" / "scratch.bin").write_bytes(b"S" * 1024)
        oof = cdir / "oof.csv"
        pd.DataFrame({"__mlr_row_id": np.arange(n), "prediction": preds}).to_csv(oof, index=False)

        par_src = (proj_dir / "tracks" / "t1" / "candidates" / par / "candidate.py") if par else None
        lineage.record(
            candidate_id=cid,
            mutation_kind="feature_engineering" if par else "baseline",
            hypothesis_summary=f"Hyp for {cid}",
            current_source_path=src,
            parent_source_path=par_src,
            parent_candidate_id=par,
            director_id="t1",
            eval_id=f"ev_{cid}",
            cv_score=rmse,
            verdict=verdict,
        )
        cands.append(
            ApexCandidateInput(
                candidate_id=cid,
                family=fam,
                modality="tabular",
                eval_id=f"ev_{cid}",
                cv_score=rmse,
                fold_std=fstd,
                oof_path=oof,
                source_path=src,
                higher_is_better=False,
            )
        )

    # Global top-2: c_gbdt_child (0.22 + 0.5*0.01 = 0.225), c_gbdt_root (0.31)
    # Per-family champ for neural_residual: c_neural_alt (0.46)
    # Wait: c_failed_heavy is also per-family champ of linear_ridge if included!
    # To test GC pruning of non-Apex weights, add a 2nd linear_ridge candidate that loses to c_neural_alt or drop c_failed_heavy into same family
    # Actually let's add a second gbdt_v1 candidate `c_gbdt_failed` that is NOT top-2 and NOT per-family top-1!
    bad_dir = proj_dir / "tracks" / "t1" / "candidates" / "c_gbdt_failed"
    bad_dir.mkdir(parents=True)
    bad_src = bad_dir / "candidate.py"
    bad_src.write_text("# bad gbdt\n", encoding="utf-8")
    (bad_dir / "heavy_ckpt.pt").write_bytes(b"PT" * 4096)
    (bad_dir / "tmp").mkdir()
    (bad_dir / "tmp" / "dump.bin").write_bytes(b"TMP" * 1024)
    bad_oof = bad_dir / "oof.csv"
    pd.DataFrame({"__mlr_row_id": np.arange(n), "prediction": y + rng.normal(scale=2.0, size=n)}).to_csv(
        bad_oof, index=False
    )
    lineage.record(
        candidate_id="c_gbdt_failed",
        mutation_kind="ablation",
        hypothesis_summary="Over-regularized ablation",
        current_source_path=bad_src,
        parent_source_path=proj_dir / "tracks" / "t1" / "candidates" / "c_gbdt_root" / "candidate.py",
        parent_candidate_id="c_gbdt_root",
        director_id="t1",
        eval_id="ev_bad",
        cv_score=2.0,
        verdict="reject",
    )
    cands.append(
        ApexCandidateInput(
            candidate_id="c_gbdt_failed",
            family="gbdt_v1",
            modality="tabular",
            eval_id="ev_bad",
            cv_score=2.0,
            fold_std=0.4,
            oof_path=bad_oof,
            source_path=bad_src,
            higher_is_better=False,
        )
    )

    saved_apex = apex.recompute(cands[:3] + [cands[4]], labels_path=labels_path, target_column="target", higher_is_better=False)
    apex_ids = {e["candidate_id"] for e in saved_apex}
    assert apex_ids == {"c_gbdt_child", "c_gbdt_root", "c_neural_alt"}
    assert "c_gbdt_failed" not in apex_ids
    # Verify lower-is-better stability sign flip: cv_score + lambda * fold_std
    child_entry = [e for e in saved_apex if e["candidate_id"] == "c_gbdt_child"][0]
    assert child_entry["stability_score"] == pytest.approx(0.22 + 0.5 * 0.01)
    assert 0.0 <= child_entry["orthogonality_score"] <= 1.0
    assert (proj_dir / "APEX.md").is_file()
    assert (proj_dir / "LINEAGE.md").is_file()

    # Run GC: Apex champions + reports MUST remain intact; c_gbdt_failed heavy weights & tmp MUST be pruned; SQLite lineage tombstone MUST remain
    gc_rep = gc_prune(bridge, proj_dir, keep_failed_checkpoints=False)
    assert gc_rep.bytes_reclaimed > 0
    assert not (bad_dir / "heavy_ckpt.pt").exists()
    assert not (bad_dir / "tmp").exists()
    assert (proj_dir / "tracks" / "t1" / "candidates" / "c_gbdt_child" / "model_weights.safetensors").is_file()
    assert (proj_dir / "APEX.md").is_file()
    assert (proj_dir / "LINEAGE.md").is_file()
    assert (proj_dir / "artifacts" / "INDEX.md").is_file()
    assert plot_file.is_file()
    assert report_file.is_file()
    # SQLite lineage tombstone preserved!
    assert any(r["candidate_id"] == "c_gbdt_failed" and r["verdict"] == "reject" for r in lineage.list_lineage())

    # Also test history compaction keeps tool pairs intact
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "goal"},
        {"role": "assistant", "content": "step1"},
        {"role": "assistant", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "a", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "t1", "name": "a", "content": "ok"},
        {"role": "assistant", "content": "step2"},
        {"role": "assistant", "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "b", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "t2", "name": "b", "content": "ok2"},
    ]
    comp = compact_history(msgs, keep_recent=3)
    assert len(comp) < len(msgs)
    assert any("[COMPACTED_HISTORY]" in str(m.get("content", "")) for m in comp)


def test_end_to_end_two_tier_orchestration_preemption_and_critic_isolation(
    tmp_path: Path, compiled_harness_binary: Path
) -> None:
    bridge = RustHarnessBridge(
        state_dir=tmp_path / "state",
        project_id="proj_s4_e2e",
        binary_path=compiled_harness_binary,
    )
    bridge.init_state()

    # Build a synthetic binary classification dataset
    rng = np.random.default_rng(99)
    n = 100
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = ((2.2 * x1 - 1.5 * x2 + rng.normal(scale=0.35, size=n)) > 0).astype(int)
    raw_csv = tmp_path / "raw_dataset.csv"
    pd.DataFrame({"x1": x1, "x2": x2, "target": y}).to_csv(raw_csv, index=False)

    mock_search = tmp_path / "mock_search.json"
    mock_search.write_text(
        json.dumps(
            [
                {
                    "title": "Tabular GBDT + Linear Diversity",
                    "url": "https://example.org/tabular-diversity",
                    "snippet": "Combining regularized linear probes with tree ensembles improves calibration and AUC.",
                    "score": 0.95,
                }
            ]
        ),
        encoding="utf-8",
    )

    cand_logreg_code = """
from sklearn.linear_model import LogisticRegression
from mlrescurix.sdk.candidate import BaseCandidate, CandidateMetadata, FoldFitResult

class Candidate(BaseCandidate):
    def get_metadata(self):
        return CandidateMetadata(
            candidate_id="cand_linear_1",
            family="linear_probe",
            modality="tabular",
            execution_mode="kfold_bag",
        )
    def fit_fold(self, ctx):
        X = ctx.train_df[["x1", "x2"]].to_numpy(dtype=float)
        y = ctx.train_df[ctx.target_column].to_numpy(dtype=int)
        clf = LogisticRegression(C=1.0, max_iter=500).fit(X, y)
        return FoldFitResult(model=clf)
    def predict(self, model, features_df, ctx):
        return model.predict_proba(features_df[["x1", "x2"]].to_numpy(dtype=float))[:, 1]
"""

    cand_rf_code = """
from sklearn.ensemble import RandomForestClassifier
from mlrescurix.sdk.candidate import BaseCandidate, CandidateMetadata, FoldFitResult

class Candidate(BaseCandidate):
    def get_metadata(self):
        return CandidateMetadata(
            candidate_id="cand_tree_1",
            family="random_forest",
            modality="tabular",
            execution_mode="kfold_bag",
        )
    def fit_fold(self, ctx):
        X = ctx.train_df[["x1", "x2"]].to_numpy(dtype=float)
        y = ctx.train_df[ctx.target_column].to_numpy(dtype=int)
        clf = RandomForestClassifier(n_estimators=30, max_depth=4, random_state=ctx.seed + ctx.fold).fit(X, y)
        return FoldFitResult(model=clf)
    def predict(self, model, features_df, ctx):
        return model.predict_proba(features_df[["x1", "x2"]].to_numpy(dtype=float))[:, 1]
"""

    # Capture prompts sent to IndependentCritic to prove ZERO engineer/director rationale leaks!
    critic_seen_prompts: List[str] = []

    scripts: Dict[str, List[Dict[str, Any]]] = {
        "data_detective": [
            _make_tool_call_resp("dd_1", "inspect_tabular_profile", {"target_column": "target"}),
            _make_tool_call_resp(
                "dd_2",
                "write_dossier",
                {
                    "dossier": {
                        "summary": "100-row binary tabular dataset with numeric features x1, x2",
                        "modalities_detected": ["tabular"],
                        "target_column": "target",
                        "task_type": "binary",
                    },
                    "eda_markdown": "# EDA Report\nClean numeric features `x1`, `x2`.\n",
                },
            ),
            _make_text_resp("DataDossier and EDA report written."),
        ],
        "researcher": [
            _make_tool_call_resp("rs_1", "web_search", {"query": "tabular binary classification linear vs tree ensemble"}),
            _make_tool_call_resp("rs_2", "load_skill", {"name": "tabular-gbdt-fe"}),
            _make_tool_call_resp(
                "rs_3",
                "save_research_brief",
                {
                    "title": "Tabular Diversity Strategy",
                    "markdown_content": "# Strategy\nPair linear probe with tree ensemble.\n",
                },
            ),
            _make_text_resp("Research brief persisted."),
        ],
        "director:dir_linear": [
            _make_tool_call_resp(
                "d1_t1",
                "invoke_engineer",
                {
                    "candidate_id": "cand_linear_1",
                    "task_brief": "Build a leak-free LogisticRegression baseline.",
                    "mutation_kind": "baseline",
                    "hypothesis_summary": "SECRET_DIRECTOR_RATIONALE: linear boundary fits well",
                },
            ),
            _make_tool_call_resp("d1_t2", "invoke_critic", {"candidate_id": "cand_linear_1"}),
            _make_tool_call_resp(
                "d1_t3",
                "emit_report",
                {"summary": "Linear track verified cand_linear_1", "best_candidate_id": "cand_linear_1"},
            ),
            _make_text_resp("Linear track complete."),
        ],
        "director:dir_trees": [
            _make_tool_call_resp(
                "d2_t1",
                "invoke_engineer",
                {
                    "candidate_id": "cand_tree_1",
                    "task_brief": "Build a RandomForestClassifier baseline.",
                    "mutation_kind": "baseline",
                    "hypothesis_summary": "SECRET_DIRECTOR_RATIONALE: trees capture nonlinear splits",
                },
            ),
            _make_tool_call_resp("d2_t2", "invoke_critic", {"candidate_id": "cand_tree_1"}),
            _make_tool_call_resp(
                "d2_t3",
                "emit_report",
                {"summary": "Tree track verified cand_tree_1", "best_candidate_id": "cand_tree_1"},
            ),
            _make_text_resp("Tree track complete."),
        ],
        "engineer:cand_linear_1": [
            _make_tool_call_resp("e1_1", "inspect_dev_schema", {}),
            _make_tool_call_resp("e1_2", "write_candidate_code", {"filename": "candidate.py", "code": cand_logreg_code}),
            _make_tool_call_resp("e1_3", "verify_candidate", {"filename": "candidate.py"}),
            _make_text_resp("cand_linear_1 verified."),
        ],
        "engineer:cand_tree_1": [
            _make_tool_call_resp("e2_1", "inspect_dev_schema", {}),
            _make_tool_call_resp("e2_2", "write_candidate_code", {"filename": "candidate.py", "code": cand_rf_code}),
            _make_tool_call_resp("e2_3", "verify_candidate", {"filename": "candidate.py"}),
            _make_text_resp("cand_tree_1 verified."),
        ],
        "critic:cand_linear_1": [
            _make_tool_call_resp(
                "cr_1",
                "submit_verdict",
                {
                    "verdict": "accept",
                    "leakage_risk": False,
                    "overfitting_risk": False,
                    "failure_hypotheses": [],
                    "recommended_actions": ["Keep in Apex for ensembling"],
                    "summary": "Clean OOF CV and low train-val gap.",
                },
            ),
            _make_text_resp("Accepted cand_linear_1."),
        ],
        "critic:cand_tree_1": [
            _make_tool_call_resp(
                "cr_2",
                "submit_verdict",
                {
                    "verdict": "accept",
                    "leakage_risk": False,
                    "overfitting_risk": False,
                    "failure_hypotheses": [],
                    "recommended_actions": ["Blend with linear family"],
                    "summary": "Complementary tree model verified cleanly.",
                },
            ),
            _make_text_resp("Accepted cand_tree_1."),
        ],
        "ensembler": [
            _make_tool_call_resp("en_1", "inspect_apex", {}),
            _make_tool_call_resp("en_2", "analyze_orthogonality", {}),
            _make_tool_call_resp("en_3", "finalize_ensemble", {"blend_method": "auto", "apply_calibration": False}),
            _make_text_resp("Ensemble verified on OOF CV."),
        ],
        "orchestrator": [
            _make_tool_call_resp("o_1", "invoke_data_detective", {"raw_data_path": str(raw_csv), "target_hint": "target"}),
            _make_tool_call_resp("o_2", "invoke_researcher", {"topic": "binary tabular modeling diversity"}),
            _make_tool_call_resp(
                "o_3",
                "seal_data",
                {"input_path": str(raw_csv), "target_column": "target", "metric": "roc_auc", "n_folds": 4, "holdout_fraction": 0.2},
            ),
            _make_tool_call_resp("o_4", "inspect_resources", {}),
            _make_multi_tool_call_resp(
                [
                    (
                        "o_5a",
                        "spawn_director",
                        {
                            "director_id": "dir_linear",
                            "track_name": "linear_track",
                            "paradigm_focus": "linear_models",
                            "objective": "Establish strong calibrated linear baseline",
                        },
                    ),
                    (
                        "o_5b",
                        "spawn_director",
                        {
                            "director_id": "dir_trees",
                            "track_name": "tree_track",
                            "paradigm_focus": "tree_ensembles",
                            "objective": "Explore nonlinear decision tree boundaries",
                        },
                    ),
                ]
            ),
            # Steer director mid-campaign (enqueues epoch-fenced directive) & await completion
            _make_tool_call_resp(
                "o_6",
                "steer_director",
                {"director_id": "dir_linear", "directive_text": "Prioritize clean OOF calibration"},
            ),
            _make_tool_call_resp("o_7", "await_directors", {"timeout_seconds": 30.0}),
            _make_tool_call_resp("o_8", "inspect_leaderboard", {}),
            _make_tool_call_resp("o_9", "inspect_apex", {}),
            _make_tool_call_resp("o_10", "invoke_ensembler", {"method": "auto", "calibrate": False}),
            _make_tool_call_resp(
                "o_11",
                "certify_and_bundle",
                {
                    "candidate_id": "apex_ensemble_v1",
                    "holdout_predictions_path": str(tmp_path / "project" / "artifacts" / "ensemble" / "ensemble_holdout.csv"),
                },
            ),
            _make_text_resp("Campaign complete and certified."),
        ],
    }

    router = ScriptedChatMockRouter(tmp_path / "mock_router", scripts)

    def mock_provider(
        role: str,
        turn: int,
        messages: List[Dict[str, Any]],
        tools: Any,
    ) -> Path | None:
        key = role
        first_user = str(messages[1].get("content", "")) if len(messages) > 1 else ""
        if role == "director":
            key = "director:dir_linear" if "dir_linear" in first_user else "director:dir_trees"
        elif role == "engineer":
            key = "engineer:cand_linear_1" if "cand_linear_1" in first_user else "engineer:cand_tree_1"
        elif role == "critic":
            if turn == 1:
                critic_seen_prompts.append(json.dumps(messages))
            key = "critic:cand_linear_1" if "cand_linear_1" in first_user else "critic:cand_tree_1"
        return router.next_mock_path(key, turn, messages, tools)

    proj_dir = tmp_path / "project"
    orch = MainOrchestrator(bridge, proj_dir, mock_path_provider=mock_provider)
    res = asyncio.run(
        orch.run(
            f"Solve binary classification dataset at {raw_csv} optimizing roc_auc.",
            max_turns=20,
            search_mock_path=mock_search,
        )
    )

    assert res.stopped_reason == "stop"
    assert "Campaign complete" in res.final_text

    # 1. Verify Critic prompt isolation: ZERO engineer/director rationale!
    assert len(critic_seen_prompts) == 2
    for cp in critic_seen_prompts:
        assert "SECRET_DIRECTOR_RATIONALE" not in cp
        assert "data_dossier" in cp
        assert "cv_contract" in cp
        assert "error_forensics" in cp

    # 2. Verify SQLite state: OOF evaluations + holdout evaluation ONLY from certify_and_bundle
    all_evals = bridge.list_evaluations(split_kind=None)
    oof_evals = [e for e in all_evals if e["split_kind"] == "oof"]
    holdout_evals = [e for e in all_evals if e["split_kind"] == "holdout"]
    assert len(oof_evals) >= 3  # cand_linear_1, cand_tree_1, apex_ensemble_v1
    assert len(holdout_evals) == 1
    assert holdout_evals[0]["candidate_id"] == "apex_ensemble_v1"
    assert holdout_evals[0]["cv_score"] > 0.85

    # Verify critic verdicts persisted on candidate evaluations
    critic_evals = [e for e in oof_evals if e["candidate_id"] in ("cand_linear_1", "cand_tree_1")]
    assert len(critic_evals) == 2
    assert all(e["critic_status"] == "accept" for e in critic_evals)

    # 3. Verify Markdown reports & Apex/Lineage/Artifacts
    assert (proj_dir / "artifacts" / "INDEX.md").is_file()
    assert (proj_dir / "LINEAGE.md").is_file()
    assert (proj_dir / "APEX.md").is_file()
    apex_entries = orch.apex.list_entries()
    assert {e["candidate_id"] for e in apex_entries} == {"cand_linear_1", "cand_tree_1"}

    # 4. Verify interactive user preemption in await_directors
    async def test_preempt() -> None:
        async def slow_worker() -> Any:
            await asyncio.sleep(2.0)
            return "done"

        orch._director_tasks["slow_dir"] = asyncio.create_task(slow_worker())
        await orch.submit_user_message("Focus on neural track!")
        await_tool = next(
            spec for spec in orch._build_registry()._tools.values() if spec.name == "await_directors"
        )
        out = await await_tool.handler(director_ids=["slow_dir"], timeout_seconds=5.0)
        assert out["preempted_by_user"] is True
        assert out["user_message"] == "Focus on neural track!"
        orch._director_tasks["slow_dir"].cancel()
        try:
            await orch._director_tasks["slow_dir"]
        except asyncio.CancelledError:
            pass

    asyncio.run(test_preempt())
