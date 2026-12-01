"""Fresh-context DataDetective role for inspecting raw/dev data and emitting DataDossier + EDA artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from ..agent.artifacts import ArtifactRegistry
from ..agent.react_loop import MockPathProvider, ReActResult, ToolRegistry, run_react_loop
from ..rust_bridge import RustHarnessBridge

DATA_DETECTIVE_SYSTEM_PROMPT = """You are MLRescurix's DataDetective.
Your job is to inspect the dataset (never touching lockbox/ or holdout labels), detect all data modalities,
schema types, missingness patterns, target distribution, potential ID/entity/group/temporal columns,
leakage hazards, and companion asset files (images, text, audio, metadata tables).
Use your inspection tools first, then call `write_dossier` to persist the structured DataDossier and EDA markdown report."""


def _assert_no_lockbox_access(path: Path) -> None:
    parts = set(path.resolve().parts)
    if "lockbox" in parts or path.name in ("holdout_labels.csv", "dev_labels.csv", "seal_manifest.json"):
        raise PermissionError(f"DataDetective Lockbox guard refused access to '{path}'")


def build_deterministic_profile(
    data_path: Path,
    *,
    target_hint: str = "",
    max_cols: int = 80,
) -> Dict[str, Any]:
    """Safely profile tabular/directory data without touching lockbox/."""
    _assert_no_lockbox_access(data_path)
    if data_path.is_file():
        files = [data_path]
        root = data_path.parent
    elif data_path.is_dir():
        root = data_path
        files = []
        for p in sorted(data_path.rglob("*")):
            if "lockbox" in p.parts or p.name in ("holdout_labels.csv", "dev_labels.csv", "seal_manifest.json"):
                continue
            if p.is_file():
                files.append(p)
            if len(files) >= 500:
                break
    else:
        raise FileNotFoundError(f"Dataset path not found: {data_path}")

    extensions: Dict[str, int] = {}
    for f in files:
        ext = f.suffix.lower() or "<none>"
        extensions[ext] = extensions.get(ext, 0) + 1

    # Pick main train CSV/parquet if present
    tabular_candidates = [
        f
        for f in files
        if f.suffix.lower() in (".csv", ".parquet")
        and f.name not in ("folds.csv", "holdout_features.csv", "test.csv")
    ]
    if not tabular_candidates:
        tabular_candidates = [f for f in files if f.suffix.lower() in (".csv", ".parquet")]

    profile: Dict[str, Any] = {
        "root": str(root),
        "file_count": len(files),
        "extensions": extensions,
        "files_preview": [str(f.relative_to(root)) for f in files[:30]],
        "modalities_detected": [],
    }

    if any(ext in extensions for ext in (".png", ".jpg", ".jpeg", ".webp", ".tiff")):
        profile["modalities_detected"].append("vision")
    if any(ext in extensions for ext in (".wav", ".mp3", ".flac", ".ogg")):
        profile["modalities_detected"].append("audio")

    if tabular_candidates:
        main_file = sorted(
            tabular_candidates,
            key=lambda p: (0 if "train" in p.name.lower() else 1, -p.stat().st_size),
        )[0]
        df = (
            pd.read_parquet(main_file)
            if main_file.suffix.lower() == ".parquet"
            else pd.read_csv(main_file, nrows=5000)
        )
        cols = list(df.columns)[:max_cols]
        col_summaries: List[Dict[str, Any]] = []
        text_cols: List[str] = []
        time_candidates: List[str] = []
        group_candidates: List[str] = []
        id_candidates: List[str] = []

        for col in cols:
            ser = df[col]
            null_frac = float(ser.isna().mean())
            nunique = int(ser.nunique(dropna=True))
            dtype = str(ser.dtype)
            summary: Dict[str, Any] = {
                "name": str(col),
                "dtype": dtype,
                "null_frac": round(null_frac, 4),
                "nunique_sample": nunique,
            }
            low = str(col).lower()
            if col == "__mlr_row_id" or low in ("id", "row_id") or (nunique == len(df) and len(df) >= 20):
                id_candidates.append(str(col))
            if any(tok in low for tok in ("time", "date", "timestamp", "year", "month")):
                time_candidates.append(str(col))
            if any(tok in low for tok in ("group", "user", "entity", "customer", "patient", "store", "session")):
                group_candidates.append(str(col))
            if ser.dtype == object or str(ser.dtype) == "string":
                avg_len = float(ser.dropna().astype(str).str.len().mean() or 0.0)
                summary["avg_str_len"] = round(avg_len, 2)
                if avg_len >= 24.0 and nunique > 10:
                    text_cols.append(str(col))
            elif pd.api.types.is_numeric_dtype(ser):
                non_na = ser.dropna()
                if len(non_na) > 0:
                    summary["min"] = round(float(non_na.min()), 6)
                    summary["max"] = round(float(non_na.max()), 6)
                    summary["mean"] = round(float(non_na.mean()), 6)
            col_summaries.append(summary)

        if "tabular" not in profile["modalities_detected"]:
            profile["modalities_detected"].insert(0, "tabular")
        if text_cols and "text" not in profile["modalities_detected"]:
            profile["modalities_detected"].append("text")

        target_info: Dict[str, Any] = {}
        if target_hint and target_hint in df.columns:
            tser = df[target_hint]
            target_info = {
                "target_column": target_hint,
                "dtype": str(tser.dtype),
                "nunique": int(tser.nunique(dropna=True)),
                "null_count": int(tser.isna().sum()),
            }
            if pd.api.types.is_numeric_dtype(tser) and tser.nunique(dropna=True) > 15:
                target_info["task_hint"] = "regression"
            elif tser.nunique(dropna=True) == 2:
                target_info["task_hint"] = "binary"
            else:
                target_info["task_hint"] = "multiclass"

        profile.update(
            {
                "primary_table": str(main_file.name),
                "sample_rows": int(len(df)),
                "n_columns": int(len(df.columns)),
                "columns": col_summaries,
                "id_candidates": id_candidates,
                "group_candidates": group_candidates,
                "time_candidates": time_candidates,
                "text_columns": text_cols,
                "target_info": target_info,
            }
        )

    return profile


class DataDetective:
    """Fresh-context ReAct agent producing `DataDossier` + EDA artifacts without touching `lockbox/`."""

    def __init__(self, bridge: RustHarnessBridge, artifact_registry: ArtifactRegistry):
        self.bridge = bridge
        self.artifacts = artifact_registry

    async def run(
        self,
        data_path: Path | str,
        *,
        target_hint: str = "",
        max_turns: int = 8,
        mock_path_provider: Optional[MockPathProvider] = None,
    ) -> Dict[str, Any]:
        target_path = Path(data_path).resolve()
        _assert_no_lockbox_access(target_path)

        captured_dossier: Dict[str, Any] = {}
        registered_artifacts: List[Dict[str, Any]] = []

        registry = ToolRegistry()

        def inspect_directory_tree(max_entries: int = 100) -> Dict[str, Any]:
            _assert_no_lockbox_access(target_path)
            if target_path.is_file():
                return {"files": [target_path.name]}
            files = []
            for p in sorted(target_path.rglob("*")):
                if "lockbox" in p.parts or p.name in ("holdout_labels.csv", "dev_labels.csv", "seal_manifest.json"):
                    continue
                if p.is_file():
                    files.append(str(p.relative_to(target_path)))
                if len(files) >= max_entries:
                    break
            return {"root": str(target_path), "files": files}

        def inspect_tabular_profile(rel_path: str = "", target_column: str = "") -> Dict[str, Any]:
            chosen = target_path / rel_path if (rel_path and target_path.is_dir()) else target_path
            _assert_no_lockbox_access(chosen)
            return build_deterministic_profile(chosen, target_hint=target_column or target_hint)

        def write_dossier(
            dossier: Dict[str, Any],
            eda_markdown: str = "",
        ) -> Dict[str, Any]:
            captured_dossier.clear()
            captured_dossier.update(dossier)
            dossier_file = self.artifacts.artifacts_dir / "data_dossier.json"
            dossier_file.write_text(json.dumps(dossier, indent=2), encoding="utf-8")
            art_json = self.artifacts.register(
                dossier_file,
                kind="data_dossier",
                summary=str(dossier.get("summary") or "Structured dataset dossier"),
                producer="data_detective",
            )
            registered_artifacts.append(art_json)

            if eda_markdown.strip():
                eda_file = self.artifacts.artifacts_dir / "eda_report.md"
                eda_file.write_text(eda_markdown, encoding="utf-8")
                art_md = self.artifacts.register(
                    eda_file,
                    kind="eda_report",
                    summary="Exploratory data analysis report",
                    producer="data_detective",
                )
                registered_artifacts.append(art_md)
            return {"saved": True, "dossier_path": str(dossier_file)}

        registry.add(
            "inspect_directory_tree",
            "List non-lockbox files under the dataset root.",
            {
                "type": "object",
                "properties": {"max_entries": {"type": "integer", "default": 100}},
            },
            inspect_directory_tree,
        )
        registry.add(
            "inspect_tabular_profile",
            "Inspect schema, missingness, modalities, target distribution, and group/time candidates.",
            {
                "type": "object",
                "properties": {
                    "rel_path": {"type": "string", "default": ""},
                    "target_column": {"type": "string", "default": ""},
                },
            },
            inspect_tabular_profile,
        )
        registry.add(
            "write_dossier",
            "Persist structured DataDossier JSON and EDA markdown report into the artifact registry.",
            {
                "type": "object",
                "properties": {
                    "dossier": {"type": "object"},
                    "eda_markdown": {"type": "string", "default": ""},
                },
                "required": ["dossier"],
            },
            write_dossier,
        )

        user_prompt = (
            f"Inspect dataset at `{target_path}` (target_hint='{target_hint}'). "
            "Profile schema, modalities, missingness, target distribution, group/time columns, "
            "and leakage risks, then call `write_dossier`."
        )
        react_res: ReActResult = await run_react_loop(
            self.bridge,
            role="data_detective",
            system_prompt=DATA_DETECTIVE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            registry=registry,
            max_turns=max_turns,
            mock_path_provider=mock_path_provider,
        )

        if not captured_dossier:
            fallback = build_deterministic_profile(target_path, target_hint=target_hint)
            write_dossier(fallback, eda_markdown=f"# Auto EDA Fallback\n\n```json\n{json.dumps(fallback, indent=2)}\n```\n")

        return {
            "dossier": captured_dossier,
            "artifacts": registered_artifacts,
            "react": {
                "turns_used": react_res.turns_used,
                "tool_calls_executed": react_res.tool_calls_executed,
                "final_text": react_res.final_text,
            },
        }
