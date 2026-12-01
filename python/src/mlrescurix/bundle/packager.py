"""Publishable `mlrescurix.bundle.v3` packager with standalone `predict.py`, `serve.py`, and SHA-256 manifest."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import pickle
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from ..rust_bridge import RustHarnessBridge
from ..sdk.candidate import FoldContext, load_candidate
from ..sdk.telemetry import CancelSentinel, ProgressSink

BUNDLE_SCHEMA_VERSION = "mlrescurix.bundle.v3"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_safe_tree(src: Path, dst: Path) -> None:
    if src.is_symlink():
        raise PermissionError(f"Refusing symlink in bundle staging: {src}")
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.iterdir()):
        if item.is_symlink():
            raise PermissionError(f"Refusing symlink in bundle staging: {item}")
        if item.name in ("__pycache__", ".git", "lockbox", ".DS_Store"):
            continue
        if item.name in ("holdout_labels.csv", "dev_labels.csv", "seal_manifest.json"):
            continue
        target = dst / item.name
        if item.is_dir():
            _copy_safe_tree(item, target)
        elif item.is_file():
            shutil.copy2(item, target)


def _ensure_trained_artifacts(
    *,
    candidate_path: Path,
    source_artifacts_dir: Optional[Path],
    dest_artifacts_dir: Path,
    dev_dir: Path,
    execution_mode: str,
    seed: int = 42,
) -> List[str]:
    """Copy existing fold/refit artifacts or train+persist models from `dev_dir` (never `lockbox/`)."""
    dest_artifacts_dir.mkdir(parents=True, exist_ok=True)
    if source_artifacts_dir is not None and source_artifacts_dir.is_dir():
        _copy_safe_tree(source_artifacts_dir, dest_artifacts_dir)

    existing_models = sorted(
        p
        for p in dest_artifacts_dir.rglob("*")
        if p.is_file() and p.name in ("model.joblib", "model.pt", "model.pkl")
    )
    if existing_models:
        return [str(p.relative_to(dest_artifacts_dir)) for p in existing_models]

    # Train fold/refit artifacts cleanly from dev/ when pre-saved weights weren't emitted
    cv_contract = json.loads((dev_dir / "cv_contract.json").read_text(encoding="utf-8"))
    target_col = str(cv_contract["target_column"])
    train_df = pd.read_csv(dev_dir / "train.csv")
    folds_df = pd.read_csv(dev_dir / "folds.csv")
    merged = train_df.merge(
        folds_df[["__mlr_row_id", "fold"]].drop_duplicates("__mlr_row_id"),
        on="__mlr_row_id",
        how="inner",
        validate="one_to_one",
    )
    assets_dir = dev_dir / "assets"
    resolved_assets = assets_dir if assets_dir.is_dir() else None
    cand = load_candidate(candidate_path)
    unique_folds = sorted(int(f) for f in merged["fold"].unique().tolist() if int(f) >= 0)

    saved: List[str] = []
    if execution_mode == "full_refit":
        refit_dir = dest_artifacts_dir / "full_refit"
        refit_dir.mkdir(parents=True, exist_ok=True)
        full_train = merged.drop(columns=["fold"]).reset_index(drop=True)
        ctx = FoldContext(
            fold=-1,
            n_folds=max(1, len(unique_folds)),
            dev_dir=dev_dir,
            work_dir=refit_dir / "_work",
            artifact_dir=refit_dir,
            target_column=target_col,
            id_column="__mlr_row_id",
            train_df=full_train,
            assets_dir=resolved_assets,
            device="cpu",
            threads=2,
            seed=seed,
            progress=ProgressSink(),
            cancel_sentinel=CancelSentinel(),
            extra={"cv_contract": cv_contract, "full_refit": True},
        )
        ctx.work_dir.mkdir(parents=True, exist_ok=True)
        res = cand.fit_fold(ctx)
        shutil.rmtree(ctx.work_dir, ignore_errors=True)
        m_path = refit_dir / "model.joblib"
        joblib.dump(res.model, m_path)
        saved.append(str(m_path.relative_to(dest_artifacts_dir)))
    else:
        for fold in unique_folds:
            f_dir = dest_artifacts_dir / f"fold_{fold}"
            f_dir.mkdir(parents=True, exist_ok=True)
            tr_df = merged.loc[merged["fold"] != fold].drop(columns=["fold"]).reset_index(drop=True)
            va_df = merged.loc[merged["fold"] == fold].drop(columns=["fold"]).reset_index(drop=True)
            va_feat = va_df.drop(columns=[c for c in (target_col, "fold") if c in va_df.columns])
            ctx = FoldContext(
                fold=fold,
                n_folds=len(unique_folds),
                dev_dir=dev_dir,
                work_dir=f_dir / "_work",
                artifact_dir=f_dir,
                target_column=target_col,
                id_column="__mlr_row_id",
                train_df=tr_df,
                val_df=va_df,
                val_features_df=va_feat,
                assets_dir=resolved_assets,
                device="cpu",
                threads=2,
                seed=seed + fold,
                progress=ProgressSink(),
                cancel_sentinel=CancelSentinel(),
                extra={"cv_contract": cv_contract},
            )
            ctx.work_dir.mkdir(parents=True, exist_ok=True)
            res = cand.fit_fold(ctx)
            shutil.rmtree(ctx.work_dir, ignore_errors=True)
            m_path = f_dir / "model.joblib"
            joblib.dump(res.model, m_path)
            saved.append(str(m_path.relative_to(dest_artifacts_dir)))

    return saved


def _collect_requirements_lock(source_texts: Sequence[str]) -> str:
    base_pkgs = ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]
    optional_map = {
        "torch": "torch",
        "lightgbm": "lightgbm",
        "xgboost": "xgboost",
        "catboost": "catboost",
        "transformers": "transformers",
        "safetensors": "safetensors",
        "pyarrow": "pyarrow",
    }
    combined = "\n".join(source_texts)
    pkgs = list(base_pkgs)
    for mod_tok, dist_name in optional_map.items():
        if mod_tok in combined and dist_name not in pkgs:
            pkgs.append(dist_name)

    lines: List[str] = []
    for pkg in pkgs:
        try:
            ver = importlib.metadata.version(pkg)
            lines.append(f"{pkg}=={ver}")
        except importlib.metadata.PackageNotFoundError:
            continue
    if not lines:
        lines = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "joblib>=1.4"]
    return "\n".join(lines) + "\n"


def _render_predict_py() -> str:
    return '''#!/usr/bin/env python3
"""Standalone inference entrypoint for mlrescurix.bundle.v3 (CLI + importable predictor)."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import pickle
import sys
import types

sys.dont_write_bytecode = True
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd

BUNDLE_DIR = Path(__file__).resolve().parent


def _install_sdk_shims_if_needed() -> None:
    """Provide minimal Candidate v3 shims when running standalone outside the full mlrescurix repo."""
    try:
        import mlrescurix.sdk.candidate  # noqa: F401
        return
    except Exception:
        pass

    for mod_name in ("mlrescurix", "mlrescurix.sdk", "mlrescurix.sdk.candidate", "mlrescurix.sdk.telemetry"):
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)

    @dataclass
    class CandidateMetadata:
        candidate_id: str
        family: str = "custom"
        modality: str = "tabular"
        execution_mode: str = "kfold_bag"
        description: str = ""
        hyperparams: Dict[str, Any] = field(default_factory=dict)
        tags: List[str] = field(default_factory=list)

    @dataclass
    class FoldContext:
        fold: int
        n_folds: int
        dev_dir: Path
        work_dir: Path
        artifact_dir: Path
        target_column: str
        id_column: str = "__mlr_row_id"
        train_df: Optional[pd.DataFrame] = None
        val_df: Optional[pd.DataFrame] = None
        val_features_df: Optional[pd.DataFrame] = None
        assets_dir: Optional[Path] = None
        device: str = "cpu"
        threads: int = 2
        seed: int = 42
        progress: Any = None
        cancel_sentinel: Any = None
        extra: Dict[str, Any] = field(default_factory=dict)

    @dataclass
    class FoldFitResult:
        model: Any
        val_predictions: Optional[Any] = None
        train_predictions: Optional[Any] = None
        artifacts: Dict[str, Any] = field(default_factory=dict)
        extra: Dict[str, Any] = field(default_factory=dict)

    class BaseCandidate:
        def get_metadata(self) -> CandidateMetadata:
            return CandidateMetadata(candidate_id=self.__class__.__name__.lower())

    cand_mod = sys.modules["mlrescurix.sdk.candidate"]
    cand_mod.CandidateMetadata = CandidateMetadata
    cand_mod.FoldContext = FoldContext
    cand_mod.FoldFitResult = FoldFitResult
    cand_mod.BaseCandidate = BaseCandidate


def _load_candidate_module(cand_path: Path) -> Any:
    _install_sdk_shims_if_needed()
    digest = hashlib.sha256(str(cand_path.resolve()).encode("utf-8")).hexdigest()[:12]
    mod_name = f"_mlr_cand_{cand_path.stem}_{digest}"
    spec = importlib.util.spec_from_file_location(mod_name, cand_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load candidate module: {cand_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)

    if hasattr(module, "build_candidate") and callable(module.build_candidate):
        obj = module.build_candidate()
        return obj, module
    if hasattr(module, "Candidate") and inspect.isclass(module.Candidate):
        obj = module.Candidate()
        return obj, module
    for _, cls in inspect.getmembers(module, inspect.isclass):
        if hasattr(cls, "fit_fold") and hasattr(cls, "predict") and cls.__name__ != "BaseCandidate":
            return cls(), module
    return module, module


def _load_model_with_alias(model_path: Path, cand_module: Any) -> Any:
    class _CandUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if module.startswith("_mlr_cand_") and hasattr(cand_module, name):
                return getattr(cand_module, name)
            return super().find_class(module, name)

    try:
        return joblib.load(model_path)
    except Exception:
        with model_path.open("rb") as fh:
            return _CandUnpickler(fh).load()


def _predict_single_member(
    member_cfg: Dict[str, Any],
    features_df: pd.DataFrame,
    bundle_dir: Path,
    target_column: str,
    id_column: str,
    collapse_binary_2d: bool = False,
) -> np.ndarray:
    cand_path = bundle_dir / member_cfg["source_relpath"]
    art_root = bundle_dir / member_cfg["artifacts_relpath"]
    cand_obj, cand_mod = _load_candidate_module(cand_path)
    pred_fn = cand_obj.predict

    from mlrescurix.sdk.candidate import FoldContext  # resolved via shim if standalone

    model_files: List[tuple[int, Path, Path]] = []
    refit_model = art_root / "full_refit" / "model.joblib"
    if member_cfg.get("execution_mode") == "full_refit" and refit_model.is_file():
        model_files.append((-1, refit_model.parent, refit_model))
    else:
        for f_dir in sorted(art_root.glob("fold_*")):
            mp = f_dir / "model.joblib"
            if mp.is_file():
                try:
                    f_num = int(f_dir.name.split("_", 1)[1])
                except Exception:
                    f_num = 0
                model_files.append((f_num, f_dir, mp))
        if not model_files and refit_model.is_file():
            model_files.append((-1, refit_model.parent, refit_model))

    if not model_files:
        raise FileNotFoundError(f"No trained model artifacts found under {art_root}")

    sig = inspect.signature(pred_fn)
    preds: List[np.ndarray] = []
    for fold_idx, f_art_dir, mp in model_files:
        model = _load_model_with_alias(mp, cand_mod)
        ctx = FoldContext(
            fold=fold_idx,
            n_folds=len(model_files),
            dev_dir=bundle_dir / "model",
            work_dir=bundle_dir / "model",
            artifact_dir=f_art_dir,
            target_column=target_column,
            id_column=id_column,
            device="cpu",
            threads=1,
            seed=42 + max(0, fold_idx),
        )
        if len(sig.parameters) >= 3:
            raw = pred_fn(model, features_df.copy(), ctx)
        else:
            raw = pred_fn(model, features_df.copy())
        arr = np.asarray(raw, dtype=float)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        elif collapse_binary_2d and arr.ndim == 2 and arr.shape[1] == 2:
            arr = arr[:, 1]
        preds.append(arr)

    return np.mean(np.stack(preds, axis=0), axis=0)


def _rank_average_1d(arrs: Sequence[np.ndarray]) -> np.ndarray:
    ranks = []
    for a in arrs:
        s = pd.Series(np.asarray(a, dtype=float))
        ranks.append((s.rank(method="average").to_numpy() - 1.0) / max(1, len(s) - 1))
    return np.mean(np.stack(ranks, axis=0), axis=0)


class BundlePredictor:
    """Loaded `mlrescurix.bundle.v3` predictor stripping target columns and aligning row IDs."""

    def __init__(self, bundle_dir: Path | str = BUNDLE_DIR):
        self.bundle_dir = Path(bundle_dir).resolve()
        self.config = json.loads(
            (self.bundle_dir / "model" / "bundle_config.json").read_text(encoding="utf-8")
        )
        self.target_column = str(self.config.get("target_column") or "target")
        self.id_column = str(self.config.get("id_column") or "__mlr_row_id")
        self.pred_columns = list(self.config.get("prediction_columns") or ["prediction"])

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        # Preserve caller ID column if present, or synthesize deterministic __mlr_row_id
        out_id_col = self.id_column if self.id_column in work.columns else "__mlr_row_id"
        if out_id_col not in work.columns:
            work[out_id_col] = np.arange(len(work), dtype=int)
        row_ids = work[out_id_col].tolist()

        # Strip target & fold columns strictly before inference
        drop_cols = [c for c in (self.target_column, "fold") if c in work.columns]
        features = work.drop(columns=drop_cols)
        if "__mlr_row_id" not in features.columns:
            features["__mlr_row_id"] = row_ids

        mode = self.config.get("mode", "single")
        collapse_2d = len(self.pred_columns) == 1
        if mode == "ensemble":
            members = self.config["members"]
            weights = [float(w) for w in self.config["weights"]]
            method = str(self.config.get("ensemble_method") or "weighted")
            member_preds = [
                _predict_single_member(
                    m, features, self.bundle_dir, self.target_column, "__mlr_row_id", collapse_binary_2d=collapse_2d
                )
                for m in members
            ]
            if method == "rank_average" and member_preds[0].ndim == 1:
                blended = _rank_average_1d(member_preds)
            else:
                blended = np.tensordot(
                    np.asarray(weights, dtype=float),
                    np.stack(member_preds, axis=0),
                    axes=(0, 0),
                )
        else:
            blended = _predict_single_member(
                self.config["member"],
                features,
                self.bundle_dir,
                self.target_column,
                "__mlr_row_id",
                collapse_binary_2d=collapse_2d,
            )

        arr = np.asarray(blended, dtype=float)
        if arr.ndim == 1:
            col_name = self.pred_columns[0] if self.pred_columns else "prediction"
            return pd.DataFrame({out_id_col: row_ids, col_name: arr})
        cols = (
            self.pred_columns
            if len(self.pred_columns) == arr.shape[1]
            else [f"prob_{i}" for i in range(arr.shape[1])]
        )
        out = pd.DataFrame(arr, columns=cols)
        out.insert(0, out_id_col, row_ids)
        return out


def load_bundle_predictor(bundle_dir: Path | str = BUNDLE_DIR) -> BundlePredictor:
    return BundlePredictor(bundle_dir)


def predict_dataframe(df: pd.DataFrame, bundle_dir: Path | str = BUNDLE_DIR) -> pd.DataFrame:
    return BundlePredictor(bundle_dir).predict_dataframe(df)


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".parquet", ".pq"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in (".parquet", ".pq"):
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="MLRescurix bundle v3 standalone predictor")
    parser.add_argument("--input", required=True, help="Input CSV or Parquet features path")
    parser.add_argument("--output", required=True, help="Output predictions CSV or Parquet path")
    parser.add_argument("--bundle-dir", default=str(BUNDLE_DIR), help="Path to bundle directory")
    args = parser.parse_args(argv)

    df = _read_table(Path(args.input))
    preds = predict_dataframe(df, bundle_dir=Path(args.bundle_dir))
    _write_table(preds, Path(args.output))
    print(json.dumps({"rows": len(preds), "columns": list(preds.columns), "output": args.output}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _render_serve_py() -> str:
    return '''#!/usr/bin/env python3
"""Standalone HTTP inference server for mlrescurix.bundle.v3 (`/health` and `/predict`)."""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.dont_write_bytecode = True

import pandas as pd

from predict import load_bundle_predictor

BUNDLE_DIR = Path(__file__).resolve().parent


def make_handler(bundle_dir: Path = BUNDLE_DIR):
    predictor = load_bundle_predictor(bundle_dir)
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))

    class BundleHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "schema_version": manifest.get("schema_version"),
                        "bundle_id": manifest.get("bundle_id"),
                        "candidate_id": manifest.get("candidate_id"),
                    },
                )
                return
            self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/predict":
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                if isinstance(payload, list):
                    rows = payload
                elif isinstance(payload, dict):
                    rows = payload.get("rows") or payload.get("instances") or payload.get("data")
                    if rows is None and payload:
                        rows = [payload]
                else:
                    raise ValueError("Payload must be JSON object or list of row dicts")
                if not isinstance(rows, list) or not rows:
                    raise ValueError("Request must include non-empty 'rows' list")
                df = pd.DataFrame(rows)
                preds_df = predictor.predict_dataframe(df)
                self._send_json(
                    200,
                    {
                        "candidate_id": manifest.get("candidate_id"),
                        "n_rows": len(preds_df),
                        "columns": list(preds_df.columns),
                        "predictions": preds_df.to_dict(orient="records"),
                    },
                )
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

    return BundleHandler


def create_server(host: str = "127.0.0.1", port: int = 8080, bundle_dir: Path | str = BUNDLE_DIR) -> ThreadingHTTPServer:
    handler = make_handler(Path(bundle_dir).resolve())
    return ThreadingHTTPServer((host, port), handler)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="MLRescurix bundle v3 HTTP inference server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--bundle-dir", default=str(BUNDLE_DIR))
    args = parser.parse_args(argv)

    srv = create_server(host=args.host, port=args.port, bundle_dir=Path(args.bundle_dir))
    print(json.dumps({"serving": True, "host": args.host, "port": srv.server_address[1]}), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _render_dockerfile() -> str:
    return """FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir -r /app/requirements.lock
COPY . /app

EXPOSE 8080
CMD ["python", "serve.py", "--host", "0.0.0.0", "--port", "8080"]
"""


def _render_model_card(
    *,
    bundle_id: str,
    project_id: str,
    candidate_id: str,
    family: str,
    modality: str,
    metric: str,
    cv_contract: Dict[str, Any],
    oof_eval: Optional[Dict[str, Any]],
    holdout_eval: Optional[Dict[str, Any]],
    critic_summary: Optional[Dict[str, Any]],
    error_forensics: Optional[Dict[str, Any]],
    apex_entries: Sequence[Dict[str, Any]],
    lineage_entries: Sequence[Dict[str, Any]],
    ensemble_spec: Optional[Dict[str, Any]],
) -> str:
    lines = [
        f"# Model Card: `{candidate_id}`",
        "",
        f"- **Schema Version**: `{BUNDLE_SCHEMA_VERSION}`",
        f"- **Bundle ID**: `{bundle_id}`",
        f"- **Project ID**: `{project_id}`",
        f"- **Family / Architecture**: `{family}`",
        f"- **Modality**: `{modality}`",
        f"- **Target Metric**: `{metric}`",
        f"- **CV Strategy**: `{cv_contract.get('strategy', 'unknown')}` (`n_folds={cv_contract.get('n_folds')}`, `target_column={cv_contract.get('target_column')}`)",
        "",
        "## Authoritative Performance",
        "",
    ]
    if oof_eval:
        lines.extend(
            [
                f"- **OOF Score**: `{oof_eval.get('cv_score', oof_eval.get('score'))}` (Eval ID: `{oof_eval.get('eval_id')}`)",
                f"- **Train-Val Gap**: `{oof_eval.get('train_val_gap')}`",
                f"- **Latency (ms)**: `{oof_eval.get('latency_ms')}`",
                f"- **Peak RSS (bytes)**: `{oof_eval.get('peak_rss_bytes')}`",
            ]
        )
    if holdout_eval:
        lines.append(
            f"- **Certified Holdout Score**: `{holdout_eval.get('score', holdout_eval.get('cv_score'))}` (Eval ID: `{holdout_eval.get('eval_id')}`)"
        )
    if critic_summary:
        lines.extend(
            [
                "",
                "## Independent Critic Audit",
                "",
                f"- **Verdict**: `{critic_summary.get('verdict', critic_summary.get('critic_status'))}`",
                f"- **Leakage Risk**: `{critic_summary.get('leakage_risk', False)}`",
                f"- **Overfitting Risk**: `{critic_summary.get('overfitting_risk', False)}`",
                f"- **Summary**: {critic_summary.get('summary', '')}",
            ]
        )
    if ensemble_spec:
        lines.extend(["", "## Ensemble Composition", "", f"- **Method**: `{ensemble_spec.get('method')}`"])
        for cid, w in (ensemble_spec.get("weights") or {}).items():
            lines.append(f"  - `{cid}`: `{float(w):.4f}`")
    if error_forensics:
        lines.extend(
            [
                "",
                "## OOF Error Forensics Summary",
                "",
                f"- **Task Type**: `{error_forensics.get('task_type')}`",
                f"- **OOF Rows**: `{error_forensics.get('n_rows')}`",
            ]
        )
    if apex_entries:
        lines.extend(["", "## Apex Provenance", ""])
        for e in apex_entries[:8]:
            lines.append(
                f"- `{e.get('candidate_id')}` (`{e.get('family')}` / `{e.get('modality')}`): cv={e.get('cv_score')}, ortho={e.get('orthogonality_score')}"
            )
    if lineage_entries:
        lines.extend(["", "## Experiment Lineage Highlights", ""])
        for row in lineage_entries[:10]:
            lines.append(
                f"- `{row.get('candidate_id')}` <- `{row.get('parent_candidate_id') or 'root'}` ({row.get('mutation_kind')}, verdict=`{row.get('verdict')}`)"
            )
    lines.append("")
    return "\n".join(lines)


def _infer_prediction_columns(
    prediction_columns: Optional[Sequence[str]],
    oof_eval: Optional[Dict[str, Any]],
    ensemble_spec: Optional[Dict[str, Any]],
    artifacts_dir: Optional[Path | str],
) -> List[str]:
    if prediction_columns:
        return list(prediction_columns)
    candidates: List[Path] = []
    if ensemble_spec and ensemble_spec.get("oof_predictions_path"):
        candidates.append(Path(str(ensemble_spec["oof_predictions_path"])))
    if oof_eval and oof_eval.get("oof_predictions_path"):
        candidates.append(Path(str(oof_eval["oof_predictions_path"])))
    if artifacts_dir:
        candidates.append(Path(artifacts_dir).resolve().parent / "oof_predictions.csv")
    for p in candidates:
        if p.is_file():
            cols = [c for c in pd.read_csv(p, nrows=1).columns if c not in ("__mlr_row_id", "fold")]
            if cols:
                return cols
    return ["prediction"]


def package_bundle(
    bridge: RustHarnessBridge,
    *,
    bundle_dir: Path | str,
    candidate_id: str,
    metric: str,
    dev_dir: Path | str,
    oof_eval: Optional[Dict[str, Any]] = None,
    holdout_eval: Optional[Dict[str, Any]] = None,
    source_path: Optional[Path | str] = None,
    artifacts_dir: Optional[Path | str] = None,
    ensemble_spec: Optional[Dict[str, Any]] = None,
    member_sources: Optional[Dict[str, Tuple[Path | str, Optional[Path | str], str]]] = None,
    test_features_path: Optional[Path | str] = None,
    critic_summary: Optional[Dict[str, Any]] = None,
    error_forensics: Optional[Dict[str, Any]] = None,
    apex_entries: Optional[Sequence[Dict[str, Any]]] = None,
    lineage_entries: Optional[Sequence[Dict[str, Any]]] = None,
    execution_mode: str = "kfold_bag",
    family: str = "custom",
    modality: str = "tabular",
    prediction_columns: Optional[Sequence[str]] = None,
    bundle_id: Optional[str] = None,
    verify_with_rust: bool = True,
) -> Dict[str, Any]:
    """Assemble a tamper-evident, standalone `mlrescurix.bundle.v3` directory and verify it in Rust."""
    bdir = Path(bundle_dir).resolve()
    if bdir.exists():
        if bdir.is_symlink():
            raise PermissionError(f"Refusing symlink bundle_dir: {bdir}")
        shutil.rmtree(bdir)
    bdir.mkdir(parents=True, exist_ok=True)
    model_dir = bdir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    dev_p = Path(dev_dir).resolve()
    cv_contract = json.loads((dev_p / "cv_contract.json").read_text(encoding="utf-8"))
    target_col = str(cv_contract["target_column"])
    id_col = str(cv_contract.get("id_column") or "__mlr_row_id")
    shutil.copy2(dev_p / "cv_contract.json", model_dir / "cv_contract.json")

    bid = bundle_id or f"bundle-{candidate_id}-{uuid.uuid4().hex[:8]}"
    inferred_pred_cols = _infer_prediction_columns(
        prediction_columns, oof_eval, ensemble_spec, artifacts_dir
    )
    source_texts: List[str] = []

    if ensemble_spec is not None and member_sources:
        members_meta: List[Dict[str, Any]] = []
        weights_map: Dict[str, float] = dict(ensemble_spec.get("weights") or {})
        member_ids = list(ensemble_spec.get("member_ids") or weights_map.keys())
        weights_list: List[float] = []
        for cid in member_ids:
            src_p_raw, art_p_raw, m_exec = member_sources[cid]
            src_p = Path(src_p_raw).resolve()
            source_texts.append(src_p.read_text(encoding="utf-8"))
            mem_dir = model_dir / "members" / cid
            mem_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_p, mem_dir / "candidate.py")
            _ensure_trained_artifacts(
                candidate_path=src_p,
                source_artifacts_dir=Path(art_p_raw).resolve() if art_p_raw else None,
                dest_artifacts_dir=mem_dir / "artifacts",
                dev_dir=dev_p,
                execution_mode=m_exec,
            )
            members_meta.append(
                {
                    "candidate_id": cid,
                    "source_relpath": f"model/members/{cid}/candidate.py",
                    "artifacts_relpath": f"model/members/{cid}/artifacts",
                    "execution_mode": m_exec,
                }
            )
            weights_list.append(float(weights_map.get(cid, 1.0 / max(1, len(member_ids)))))
        bundle_cfg = {
            "mode": "ensemble",
            "candidate_id": candidate_id,
            "target_column": target_col,
            "id_column": id_col,
            "prediction_columns": inferred_pred_cols,
            "ensemble_method": ensemble_spec.get("method", "weighted"),
            "members": members_meta,
            "weights": weights_list,
            "calibration": ensemble_spec.get("calibration"),
        }
        family = family if family != "custom" else "ensemble"
    else:
        if source_path is None:
            raise ValueError("package_bundle requires source_path when ensemble_spec is not provided")
        src_p = Path(source_path).resolve()
        source_texts.append(src_p.read_text(encoding="utf-8"))
        shutil.copy2(src_p, model_dir / "candidate.py")
        _ensure_trained_artifacts(
            candidate_path=src_p,
            source_artifacts_dir=Path(artifacts_dir).resolve() if artifacts_dir else None,
            dest_artifacts_dir=model_dir / "artifacts",
            dev_dir=dev_p,
            execution_mode=execution_mode,
        )
        bundle_cfg = {
            "mode": "single",
            "candidate_id": candidate_id,
            "target_column": target_col,
            "id_column": id_col,
            "prediction_columns": inferred_pred_cols,
            "member": {
                "candidate_id": candidate_id,
                "source_relpath": "model/candidate.py",
                "artifacts_relpath": "model/artifacts",
                "execution_mode": execution_mode,
            },
        }

    (model_dir / "bundle_config.json").write_text(json.dumps(bundle_cfg, indent=2), encoding="utf-8")

    eval_receipt_payload = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "bundle_id": bid,
        "project_id": bridge.project_id,
        "candidate_id": candidate_id,
        "metric": metric,
        "oof_evaluation": oof_eval,
        "holdout_evaluation": holdout_eval,
        "critic_summary": critic_summary,
        "ensemble": ensemble_spec,
    }
    (bdir / "eval_receipt.json").write_text(
        json.dumps(eval_receipt_payload, indent=2, default=str), encoding="utf-8"
    )
    (bdir / "predict.py").write_text(_render_predict_py(), encoding="utf-8")
    (bdir / "serve.py").write_text(_render_serve_py(), encoding="utf-8")
    (bdir / "Dockerfile").write_text(_render_dockerfile(), encoding="utf-8")
    (bdir / "requirements.lock").write_text(
        _collect_requirements_lock(source_texts), encoding="utf-8"
    )
    (bdir / "model_card.md").write_text(
        _render_model_card(
            bundle_id=bid,
            project_id=bridge.project_id,
            candidate_id=candidate_id,
            family=family,
            modality=modality,
            metric=metric,
            cv_contract=cv_contract,
            oof_eval=oof_eval,
            holdout_eval=holdout_eval,
            critic_summary=critic_summary,
            error_forensics=error_forensics,
            apex_entries=list(apex_entries or []),
            lineage_entries=list(lineage_entries or []),
            ensemble_spec=ensemble_spec,
        ),
        encoding="utf-8",
    )

    submission_path: Optional[Path] = None
    if test_features_path is not None:
        test_p = Path(test_features_path).resolve()
        submission_path = bdir / "submission.csv"
        proc = subprocess.run(
            [
                sys.executable,
                str(bdir / "predict.py"),
                "--input",
                str(test_p),
                "--output",
                str(submission_path),
            ],
            cwd=str(bdir),
            capture_output=True,
            text=True,
            timeout=120.0,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Standalone bundle predict.py failed on test features: {proc.stderr or proc.stdout}"
            )
        sub_df = pd.read_csv(submission_path)
        for col in sub_df.columns:
            if pd.api.types.is_numeric_dtype(sub_df[col]) and not np.all(
                np.isfinite(sub_df[col].to_numpy(dtype=float))
            ):
                raise ValueError(f"submission.csv contains non-finite values in '{col}'")

    # Build tamper-evident manifest.json covering every file in bundle_dir
    file_digests: Dict[str, str] = {}
    for item in sorted(bdir.rglob("*")):
        if item.is_symlink():
            raise PermissionError(f"Refusing symlink in bundle: {item}")
        if item.is_file() and item.name != "manifest.json":
            rel = item.relative_to(bdir).as_posix()
            file_digests[rel] = _sha256_file(item)

    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "bundle_id": bid,
        "project_id": bridge.project_id,
        "candidate_id": candidate_id,
        "metric": metric,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "has_submission": submission_path is not None,
        "files": file_digests,
    }
    (bdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    rust_receipt: Optional[Dict[str, Any]] = None
    if verify_with_rust:
        rust_receipt = bridge.verify_bundle(bdir, project_id=bridge.project_id)

    return {
        "bundle_id": bid,
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "bundle_dir": str(bdir),
        "manifest_path": str(bdir / "manifest.json"),
        "submission_path": str(submission_path) if submission_path else None,
        "file_count": len(file_digests),
        "rust_verification": rust_receipt,
    }
