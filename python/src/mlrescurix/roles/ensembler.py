"""GrandmasterEnsembler operating on Apex OOF predictions via `mlrescurix.sdk.ensemble_math`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..agent.apex import ApexTable
from ..agent.artifacts import ArtifactRegistry
from ..agent.react_loop import MockPathProvider, ReActResult, ToolRegistry, run_react_loop
from ..rust_bridge import RustHarnessBridge
from ..sdk.ensemble_math import (
    calibrate_probabilities,
    caruana_hill_climbing,
    compute_oof_orthogonality,
    metric_higher_is_better,
    nested_cv_blend,
    optimize_blend_weights,
    rank_average,
)

ENSEMBLER_SYSTEM_PROMPT = """You are MLRescurix's GrandmasterEnsembler.
Operate strictly on Apex OOF predictions (`dev_labels.csv` + `dev/folds.csv`) — never holdout labels!
Use `analyze_orthogonality` and `run_blend` (`nested_slsqp`, `nested_nelder_mead`, `caruana`, `rank_average`)
to discover complementary model blends, optionally apply fold-safe calibration, and verify the final ensemble
through authoritative Rust `evaluate_predictions(split_kind="oof")` via `finalize_ensemble`."""


def _load_aligned_predictions(path: Path, row_ids: Sequence[Any]) -> np.ndarray:
    df = pd.read_csv(path)
    indexed = df.set_index("__mlr_row_id").reindex(list(row_ids))
    pred_cols = [c for c in indexed.columns if c not in ("fold",)]
    arr = indexed[pred_cols].to_numpy(dtype=float)
    if arr.shape[1] == 1:
        return arr[:, 0]
    if arr.shape[1] == 2:
        return arr[:, 1]
    return arr


def _write_prediction_csv(
    path: Path,
    row_ids: Sequence[Any],
    preds: np.ndarray,
    template_path: Optional[Path] = None,
) -> Path:
    arr = np.asarray(preds, dtype=float)
    data: Dict[str, Any] = {"__mlr_row_id": list(row_ids)}
    if arr.ndim == 1:
        data["prediction"] = arr
    else:
        cols = [f"prob_{i}" for i in range(arr.shape[1])]
        if template_path is not None and template_path.is_file():
            tpl_cols = [c for c in pd.read_csv(template_path, nrows=1).columns if c not in ("__mlr_row_id", "fold")]
            if len(tpl_cols) == arr.shape[1]:
                cols = tpl_cols
        for idx, col in enumerate(cols):
            data[col] = arr[:, idx]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(path, index=False)
    return path


class GrandmasterEnsembler:
    """Combines diverse Apex OOF predictions via `ensemble_math` and verifies via Rust evaluator."""

    def __init__(
        self,
        bridge: RustHarnessBridge,
        apex: ApexTable,
        artifact_registry: ArtifactRegistry,
        *,
        dev_dir: Path | str,
        labels_path: Path | str,
        metric: str,
        higher_is_better: Optional[bool] = None,
        positive_label: Optional[str] = None,
        threshold: Optional[float] = None,
    ):
        self.bridge = bridge
        self.apex = apex
        self.artifacts = artifact_registry
        self.dev_dir = Path(dev_dir).resolve()
        self.labels_path = Path(labels_path).resolve()
        if self.labels_path.name == "holdout_labels.csv":
            raise PermissionError("Lockbox guard: GrandmasterEnsembler refuses holdout_labels.csv")
        self.metric = metric
        self.higher_is_better = (
            metric_higher_is_better(metric) if higher_is_better is None else bool(higher_is_better)
        )
        self.positive_label = positive_label
        self.threshold = threshold

    def _load_candidates_data(self, candidate_ids: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        entries = self.apex.list_entries()
        if candidate_ids:
            wanted = set(candidate_ids)
            entries = [e for e in entries if e["candidate_id"] in wanted]
        if not entries:
            raise ValueError("No Apex candidates available for ensembling")

        lbl_df = pd.read_csv(self.labels_path)
        cv_contract = json.loads((self.dev_dir / "cv_contract.json").read_text(encoding="utf-8"))
        target_col = str(cv_contract["target_column"])
        row_ids = lbl_df["__mlr_row_id"].tolist()
        folds = lbl_df["fold"].to_numpy(dtype=int) if "fold" in lbl_df.columns else np.zeros(len(row_ids), dtype=int)
        y_true = lbl_df[target_col].to_numpy()

        oof_map: Dict[str, np.ndarray] = {}
        holdout_map: Dict[str, np.ndarray] = {}
        holdout_row_ids: Optional[List[Any]] = None
        holdout_feat_path = self.dev_dir / "holdout_features.csv"
        if holdout_feat_path.is_file():
            holdout_row_ids = pd.read_csv(holdout_feat_path)["__mlr_row_id"].tolist()

        templates: Dict[str, Path] = {}
        for e in entries:
            cid = str(e["candidate_id"])
            oof_p = Path(e["oof_path"])
            if not oof_p.is_file():
                continue
            oof_map[cid] = _load_aligned_predictions(oof_p, row_ids)
            templates[cid] = oof_p
            if holdout_row_ids is not None:
                cand_holdout = oof_p.parent / "holdout_predictions.csv"
                if cand_holdout.is_file():
                    holdout_map[cid] = _load_aligned_predictions(cand_holdout, holdout_row_ids)

        if not oof_map:
            raise ValueError("No readable Apex OOF prediction files found")

        return {
            "entries": entries,
            "row_ids": row_ids,
            "folds": folds,
            "y_true": y_true,
            "oof_map": oof_map,
            "holdout_map": holdout_map,
            "holdout_row_ids": holdout_row_ids,
            "templates": templates,
        }

    def blend_deterministic(
        self,
        *,
        candidate_ids: Optional[Sequence[str]] = None,
        method: str = "auto",
        calibrate: bool = False,
        output_dir: Optional[Path | str] = None,
        ensemble_id: str = "apex_ensemble_v1",
    ) -> Dict[str, Any]:
        """Compute leak-free OOF ensemble, score with Rust evaluator, and stage holdout predictions."""
        data = self._load_candidates_data(candidate_ids)
        cids = list(data["oof_map"].keys())
        oof_list = [data["oof_map"][c] for c in cids]
        y_true = data["y_true"]
        folds = data["folds"]
        holdout_list = (
            [data["holdout_map"][c] for c in cids]
            if len(data["holdout_map"]) == len(cids)
            else None
        )

        ortho = compute_oof_orthogonality(data["oof_map"], y_true) if len(cids) >= 2 else {}

        candidates_trials: List[Dict[str, Any]] = []
        methods = (
            ["nested_slsqp", "caruana", "rank_average"]
            if method == "auto"
            else [method]
        )
        for m in methods:
            if m == "nested_slsqp":
                res = nested_cv_blend(
                    oof_list,
                    y_true,
                    folds,
                    self.metric,
                    method="slsqp",
                    higher_is_better=self.higher_is_better,
                    holdout_list=holdout_list,
                )
                candidates_trials.append(
                    {
                        "method": "nested_slsqp",
                        "weights": res.mean_weights.tolist(),
                        "oof_pred": res.nested_oof,
                        "holdout_pred": res.holdout_pred,
                        "inner_score": res.nested_cv_score,
                    }
                )
            elif m == "nested_nelder_mead":
                res = nested_cv_blend(
                    oof_list,
                    y_true,
                    folds,
                    self.metric,
                    method="nelder_mead",
                    higher_is_better=self.higher_is_better,
                    holdout_list=holdout_list,
                )
                candidates_trials.append(
                    {
                        "method": "nested_nelder_mead",
                        "weights": res.mean_weights.tolist(),
                        "oof_pred": res.nested_oof,
                        "holdout_pred": res.holdout_pred,
                        "inner_score": res.nested_cv_score,
                    }
                )
            elif m == "caruana":
                res = caruana_hill_climbing(
                    oof_list,
                    y_true,
                    self.metric,
                    higher_is_better=self.higher_is_better,
                )
                h_pred = None
                if holdout_list is not None:
                    h_pred = np.tensordot(res.weights, np.stack(holdout_list, axis=0), axes=(0, 0))
                candidates_trials.append(
                    {
                        "method": "caruana",
                        "weights": res.weights.tolist(),
                        "oof_pred": res.blended_oof,
                        "holdout_pred": h_pred,
                        "inner_score": res.score,
                    }
                )
            elif m == "rank_average":
                # Only meaningful for rank/probability 1D or multiclass
                r_oof = rank_average(oof_list)
                r_hold = rank_average(holdout_list) if holdout_list is not None else None
                from ..sdk.ensemble_math import score_predictions

                sc = score_predictions(y_true, r_oof, self.metric, higher_is_better=self.higher_is_better)
                candidates_trials.append(
                    {
                        "method": "rank_average",
                        "weights": [1.0 / len(cids)] * len(cids),
                        "oof_pred": r_oof,
                        "holdout_pred": r_hold,
                        "inner_score": sc,
                    }
                )
            else:
                res = optimize_blend_weights(
                    oof_list,
                    y_true,
                    self.metric,
                    method="slsqp",
                    higher_is_better=self.higher_is_better,
                )
                h_pred = None
                if holdout_list is not None:
                    h_pred = np.tensordot(res.weights, np.stack(holdout_list, axis=0), axes=(0, 0))
                candidates_trials.append(
                    {
                        "method": m,
                        "weights": res.weights.tolist(),
                        "oof_pred": res.blended_oof,
                        "holdout_pred": h_pred,
                        "inner_score": res.score,
                    }
                )

        best = sorted(
            candidates_trials,
            key=lambda t: float(t["inner_score"]),
            reverse=self.higher_is_better,
        )[0]

        oof_final = np.asarray(best["oof_pred"], dtype=float)
        holdout_final = best["holdout_pred"]

        calibration_info: Optional[Dict[str, Any]] = None
        if calibrate and self.metric in ("log_loss", "logloss", "bce", "multiclass_log_loss", "mlogloss"):
            cal_method = "temperature" if oof_final.ndim == 2 else "platt"
            cal = calibrate_probabilities(
                oof_final,
                y_true,
                method=cal_method,
                folds=folds,
                holdout_probs=holdout_final,
            )
            if cal.calibrated_log_loss <= cal.raw_log_loss:
                oof_final = cal.calibrated_oof
                holdout_final = cal.calibrated_holdout
                calibration_info = {
                    "applied": True,
                    "method": cal_method,
                    "raw_log_loss": cal.raw_log_loss,
                    "calibrated_log_loss": cal.calibrated_log_loss,
                }

        out_base = Path(output_dir).resolve() if output_dir else (self.artifacts.artifacts_dir / "ensemble")
        out_base.mkdir(parents=True, exist_ok=True)
        tpl = data["templates"][cids[0]]
        oof_csv = _write_prediction_csv(out_base / "ensemble_oof.csv", data["row_ids"], oof_final, tpl)
        holdout_csv: Optional[Path] = None
        if holdout_final is not None and data["holdout_row_ids"] is not None:
            holdout_csv = _write_prediction_csv(
                out_base / "ensemble_holdout.csv",
                data["holdout_row_ids"],
                np.asarray(holdout_final, dtype=float),
                tpl,
            )

        # Authoritative Rust OOF evaluation (never holdout here!)
        eval_res = self.bridge.evaluate_predictions(
            candidate_id=ensemble_id,
            metric=self.metric,
            labels_path=self.labels_path,
            predictions_path=oof_csv,
            split_kind="oof",
            positive_label=self.positive_label,
            threshold=self.threshold,
            higher_is_better=self.higher_is_better,
        )

        report_md = out_base / "ensemble_report.md"
        weights_table = "\n".join(
            f"| `{cid}` | {w:.4f} |" for cid, w in zip(cids, best["weights"])
        )
        report_md.write_text(
            "\n".join(
                [
                    f"# Grandmaster Ensemble Report (`{ensemble_id}`)",
                    "",
                    f"- Method: `{best['method']}`",
                    f"- Authoritative OOF `{eval_res['metric_name']}`: **{eval_res['score']:.6f}**",
                    f"- Fold Std: `{eval_res.get('fold_std')}`",
                    f"- Eval ID: `{eval_res['eval_id']}`",
                    "",
                    "## Member Weights",
                    "",
                    "| Candidate | Weight |",
                    "|---|---:|",
                    weights_table,
                    "",
                ]
            ),
            encoding="utf-8",
        )
        self.artifacts.register(
            report_md,
            kind="ensemble_report",
            summary=f"Ensemble ({best['method']}) OOF {eval_res['metric_name']}={eval_res['score']:.6f}",
            producer="grandmaster_ensembler",
            candidate_id=ensemble_id,
        )
        if ortho:
            ortho_path = out_base / "oof_orthogonality.json"
            ortho_path.write_text(json.dumps(ortho, indent=2), encoding="utf-8")
            self.artifacts.register(
                ortho_path,
                kind="orthogonality_matrix",
                summary="Pairwise OOF residual orthogonality across Apex ensemble members",
                producer="grandmaster_ensembler",
                candidate_id=ensemble_id,
            )

        return {
            "ensemble_id": ensemble_id,
            "method": best["method"],
            "member_ids": cids,
            "weights": dict(zip(cids, [round(float(w), 6) for w in best["weights"]])),
            "eval_id": eval_res["eval_id"],
            "metric_name": eval_res["metric_name"],
            "cv_score": float(eval_res["score"]),
            "fold_std": eval_res.get("fold_std"),
            "fold_scores": eval_res.get("fold_scores", []),
            "oof_predictions_path": str(oof_csv),
            "holdout_predictions_path": str(holdout_csv) if holdout_csv else None,
            "calibration": calibration_info,
            "orthogonality": ortho,
        }

    async def run(
        self,
        *,
        candidate_ids: Optional[Sequence[str]] = None,
        method: str = "auto",
        calibrate: bool = True,
        max_turns: int = 6,
        mock_path_provider: Optional[MockPathProvider] = None,
    ) -> Dict[str, Any]:
        """Run ReAct ensembler (falls back cleanly or executes tool-driven blend selection)."""
        final_result: Dict[str, Any] = {}
        registry = ToolRegistry()

        def inspect_apex() -> List[Dict[str, Any]]:
            return self.apex.list_entries()

        def analyze_orthogonality(selected_ids: Optional[List[str]] = None) -> Dict[str, Any]:
            data = self._load_candidates_data(selected_ids or candidate_ids)
            if len(data["oof_map"]) < 2:
                return {"note": "Need at least 2 candidates for orthogonality", "candidates": list(data["oof_map"].keys())}
            return compute_oof_orthogonality(data["oof_map"], data["y_true"])

        def finalize_ensemble(
            selected_ids: Optional[List[str]] = None,
            blend_method: str = "auto",
            apply_calibration: bool = True,
            ensemble_id: str = "apex_ensemble_v1",
        ) -> Dict[str, Any]:
            nonlocal final_result
            final_result = self.blend_deterministic(
                candidate_ids=selected_ids or candidate_ids,
                method=blend_method,
                calibrate=apply_calibration,
                ensemble_id=ensemble_id,
            )
            return {
                k: final_result[k]
                for k in ("ensemble_id", "method", "member_ids", "weights", "eval_id", "cv_score", "fold_std", "oof_predictions_path")
            }

        registry.add(
            "inspect_apex",
            "List current Apex Global Top-K and Per-Family Champion candidates.",
            {"type": "object", "properties": {}},
            inspect_apex,
        )
        registry.add(
            "analyze_orthogonality",
            "Compute OOF residual correlation and diversity scores across Apex candidates.",
            {
                "type": "object",
                "properties": {"selected_ids": {"type": "array", "items": {"type": "string"}}},
            },
            analyze_orthogonality,
        )
        registry.add(
            "finalize_ensemble",
            "Optimize OOF blend weights across selected Apex candidates and verify via authoritative Rust evaluator.",
            {
                "type": "object",
                "properties": {
                    "selected_ids": {"type": "array", "items": {"type": "string"}},
                    "blend_method": {"type": "string", "default": "auto"},
                    "apply_calibration": {"type": "boolean", "default": True},
                    "ensemble_id": {"type": "string", "default": "apex_ensemble_v1"},
                },
            },
            finalize_ensemble,
        )

        react_res: ReActResult = await run_react_loop(
            self.bridge,
            role="ensembler",
            system_prompt=ENSEMBLER_SYSTEM_PROMPT,
            user_prompt=(
                f"Build and verify the strongest OOF ensemble for metric `{self.metric}` "
                f"(candidate_ids={list(candidate_ids) if candidate_ids else 'all_apex'}, "
                f"method='{method}', calibrate={calibrate})."
            ),
            registry=registry,
            max_turns=max_turns,
            mock_path_provider=mock_path_provider,
        )

        if not final_result:
            final_result = self.blend_deterministic(
                candidate_ids=candidate_ids,
                method=method,
                calibrate=calibrate,
            )
        final_result["turns_used"] = react_res.turns_used
        final_result["final_text"] = react_res.final_text
        return final_result
