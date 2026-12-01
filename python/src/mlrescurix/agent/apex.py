"""Quality-Diversity Apex Table (`APEX.md` + `apex_entries`) with OOF orthogonality scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd

from ..rust_bridge import RustHarnessBridge
from ..sdk.ensemble_math import compute_oof_orthogonality


def compute_stability_score(
    cv_score: float,
    fold_std: float,
    higher_is_better: bool,
    fold_std_penalty_lambda: float = 0.25,
) -> float:
    """Rank score penalizing cross-fold dispersion (`score - λ*std` or `score + λ*std` for errors)."""
    std = max(0.0, float(fold_std))
    lam = max(0.0, float(fold_std_penalty_lambda))
    if higher_is_better:
        return float(cv_score) - lam * std
    return float(cv_score) + lam * std


def _load_oof_array(oof_path: Path, row_ids: Sequence[Any]) -> Optional[np.ndarray]:
    if not oof_path.is_file():
        return None
    df = pd.read_csv(oof_path)
    if "__mlr_row_id" not in df.columns:
        return None
    indexed = df.set_index("__mlr_row_id").reindex(list(row_ids))
    pred_cols = [c for c in indexed.columns if c not in ("fold",)]
    if not pred_cols:
        return None
    arr = indexed[pred_cols].to_numpy(dtype=float)
    if np.any(np.isnan(arr)):
        return None
    if arr.shape[1] == 1:
        return arr[:, 0]
    if arr.shape[1] == 2:
        return arr[:, 1]
    return arr


@dataclass
class ApexCandidateInput:
    """Normalized candidate record fed into `ApexTable.recompute`."""

    candidate_id: str
    family: str
    modality: str
    eval_id: str
    cv_score: float
    fold_std: float
    oof_path: Path | str
    source_path: Path | str
    higher_is_better: bool = True


class ApexTable:
    """Maintains Quality-Diversity Global Top-K and Per-Family Champions in SQLite + `APEX.md`."""

    def __init__(
        self,
        bridge: RustHarnessBridge,
        project_dir: Path | str,
        *,
        top_k: int = 8,
        per_paradigm_k: int = 2,
        fold_std_penalty_lambda: float = 0.25,
        apex_filename: str = "APEX.md",
    ):
        self.bridge = bridge
        self.project_dir = Path(project_dir).resolve()
        self.top_k = max(1, int(top_k))
        self.per_paradigm_k = max(1, int(per_paradigm_k))
        self.fold_std_penalty_lambda = float(fold_std_penalty_lambda)
        self.apex_path = (self.project_dir / apex_filename).resolve()

    def _assert_oof_labels_only(self, labels_path: Path) -> None:
        if labels_path.name == "holdout_labels.csv":
            raise PermissionError("Lockbox guard: ApexTable refuses holdout_labels.csv")

    def recompute(
        self,
        candidates: Sequence[ApexCandidateInput | Dict[str, Any]],
        *,
        labels_path: Path | str,
        target_column: Optional[str] = None,
        higher_is_better: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        lbl_p = Path(labels_path).resolve()
        self._assert_oof_labels_only(lbl_p)
        if not candidates:
            self.bridge.replace_apex([])
            self.render_markdown([], higher_is_better=True)
            return []

        norm: List[ApexCandidateInput] = []
        for item in candidates:
            if isinstance(item, ApexCandidateInput):
                norm.append(item)
            else:
                norm.append(
                    ApexCandidateInput(
                        candidate_id=str(item["candidate_id"]),
                        family=str(item.get("family") or "custom"),
                        modality=str(item.get("modality") or "tabular"),
                        eval_id=str(item["eval_id"]),
                        cv_score=float(item["cv_score"]),
                        fold_std=float(item.get("fold_std") or 0.0),
                        oof_path=str(item["oof_path"]),
                        source_path=str(item.get("source_path") or ""),
                        higher_is_better=bool(item.get("higher_is_better", True)),
                    )
                )

        hib = norm[0].higher_is_better if higher_is_better is None else bool(higher_is_better)
        scored: List[tuple[float, ApexCandidateInput]] = []
        for c in norm:
            st = compute_stability_score(
                c.cv_score, c.fold_std, hib, self.fold_std_penalty_lambda
            )
            scored.append((st, c))

        scored.sort(key=lambda pair: pair[0], reverse=hib)

        global_top_ids: Set[str] = {c.candidate_id for _, c in scored[: self.top_k]}
        family_buckets: Dict[str, List[tuple[float, ApexCandidateInput]]] = {}
        for st, c in scored:
            family_buckets.setdefault(c.family, []).append((st, c))

        family_champ_ids: Set[str] = set()
        for fam_list in family_buckets.values():
            for _, c in fam_list[: self.per_paradigm_k]:
                family_champ_ids.add(c.candidate_id)

        retained = [
            (st, c)
            for st, c in scored
            if c.candidate_id in global_top_ids or c.candidate_id in family_champ_ids
        ]

        # Compute OOF residual orthogonality across retained Apex models
        ortho_scores: Dict[str, float] = {c.candidate_id: 1.0 for _, c in retained}
        if lbl_p.is_file() and len(retained) >= 2:
            lbl_df = pd.read_csv(lbl_p)
            if "__mlr_row_id" in lbl_df.columns:
                tcol = target_column
                if not tcol:
                    non_meta = [c for c in lbl_df.columns if c not in ("__mlr_row_id", "fold")]
                    tcol = non_meta[0] if non_meta else None
                if tcol and tcol in lbl_df.columns:
                    row_ids = lbl_df["__mlr_row_id"].tolist()
                    y_true = lbl_df[tcol].to_numpy()
                    oof_dict: Dict[str, np.ndarray] = {}
                    base_ndim: Optional[int] = None
                    for _, c in retained:
                        arr = _load_oof_array(Path(c.oof_path), row_ids)
                        if arr is not None:
                            if base_ndim is None:
                                base_ndim = arr.ndim
                            if arr.ndim == base_ndim:
                                oof_dict[c.candidate_id] = arr
                    if len(oof_dict) >= 2:
                        try:
                            ortho = compute_oof_orthogonality(oof_dict, y_true)
                            div = ortho.get("candidate_diversity", {})
                            for cid, stats in div.items():
                                ortho_scores[cid] = float(stats.get("orthogonality_score", 1.0))
                        except Exception:
                            pass

        payload = [
            {
                "candidate_id": c.candidate_id,
                "family": c.family,
                "modality": c.modality,
                "eval_id": c.eval_id,
                "cv_score": float(c.cv_score),
                "fold_std": float(c.fold_std),
                "stability_score": float(st),
                "orthogonality_score": float(ortho_scores.get(c.candidate_id, 1.0)),
                "is_global_top": c.candidate_id in global_top_ids,
                "is_family_champion": c.candidate_id in family_champ_ids,
                "oof_path": str(c.oof_path),
                "source_path": str(c.source_path),
            }
            for st, c in retained
        ]
        saved = self.bridge.replace_apex(payload)
        self.render_markdown(saved, higher_is_better=hib)
        return saved

    def list_entries(self) -> List[Dict[str, Any]]:
        return self.bridge.list_apex()

    def protected_candidate_ids(self) -> Set[str]:
        return {str(e["candidate_id"]) for e in self.list_entries()}

    def render_markdown(
        self,
        entries: Sequence[Dict[str, Any]],
        *,
        higher_is_better: bool = True,
    ) -> Path:
        ordered = sorted(
            entries,
            key=lambda e: float(e.get("stability_score", 0.0)),
            reverse=higher_is_better,
        )
        global_rows = [e for e in ordered if e.get("is_global_top")]
        champ_rows = [e for e in ordered if e.get("is_family_champion")]

        lines = [
            "# Quality-Diversity Apex Table",
            "",
            f"- Project: `{self.bridge.project_id}`",
            f"- Stability formula: `cv_score {'-' if higher_is_better else '+'} {self.fold_std_penalty_lambda} * fold_std`",
            f"- Total Apex entries: {len(ordered)}",
            "",
            "## Global Top-K",
            "",
            "| Rank | Candidate | Family | Modality | CV Score | Fold Std | Stability | OOF Orthogonality |",
            "|---:|---|---|---|---:|---:|---:|---:|",
        ]
        for idx, r in enumerate(global_rows, start=1):
            lines.append(
                "| {idx} | `{cid}` | `{fam}` | `{mod}` | {cv:.6f} | {std:.6f} | {st:.6f} | {orth:.4f} |".format(
                    idx=idx,
                    cid=r["candidate_id"],
                    fam=r["family"],
                    mod=r["modality"],
                    cv=float(r["cv_score"]),
                    std=float(r["fold_std"]),
                    st=float(r["stability_score"]),
                    orth=float(r.get("orthogonality_score", 1.0)),
                )
            )

        lines.extend(
            [
                "",
                "## Per-Family Champions",
                "",
                "| Family | Candidate | Modality | CV Score | Fold Std | Stability | OOF Orthogonality | Global Top |",
                "|---|---|---|---:|---:|---:|---:|:---:|",
            ]
        )
        for r in champ_rows:
            lines.append(
                "| `{fam}` | `{cid}` | `{mod}` | {cv:.6f} | {std:.6f} | {st:.6f} | {orth:.4f} | {gt} |".format(
                    fam=r["family"],
                    cid=r["candidate_id"],
                    mod=r["modality"],
                    cv=float(r["cv_score"]),
                    std=float(r["fold_std"]),
                    st=float(r["stability_score"]),
                    orth=float(r.get("orthogonality_score", 1.0)),
                    gt="yes" if r.get("is_global_top") else "no",
                )
            )
        lines.append("")
        self.apex_path.parent.mkdir(parents=True, exist_ok=True)
        self.apex_path.write_text("\n".join(lines), encoding="utf-8")
        return self.apex_path
