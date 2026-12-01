"""Universal Candidate v3 contract (fit_fold + predict, kfold_bag & full_refit)."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .telemetry import CancelSentinel, ProgressSink

VALID_EXECUTION_MODES = ("kfold_bag", "full_refit")


@dataclass
class CandidateMetadata:
    """Open-ended metadata describing an agent-authored candidate pipeline."""

    candidate_id: str
    family: str = "custom"
    modality: str = "tabular"
    execution_mode: str = "kfold_bag"
    description: str = ""
    hyperparams: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.execution_mode not in VALID_EXECUTION_MODES:
            raise ValueError(
                f"execution_mode must be one of {VALID_EXECUTION_MODES}, got '{self.execution_mode}'"
            )


@dataclass
class FoldContext:
    """Execution context passed to candidate `fit_fold` and `predict`."""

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
    progress: ProgressSink = field(default_factory=ProgressSink)
    cancel_sentinel: CancelSentinel = field(default_factory=CancelSentinel)
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FoldFitResult:
    """Return payload from `fit_fold` containing the trained model/bundle and optional metadata."""

    model: Any
    val_predictions: Optional[Any] = None
    train_predictions: Optional[Any] = None
    artifacts: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)


class BaseCandidate(ABC):
    """Optional base class for class-based Universal Candidate v3 implementations."""

    def get_metadata(self) -> CandidateMetadata:
        return CandidateMetadata(candidate_id=self.__class__.__name__.lower())

    @abstractmethod
    def fit_fold(self, ctx: FoldContext) -> Union[FoldFitResult, Any]:
        """Train a fold model (fold >= 0) or full dev refit (fold == -1) and return FoldFitResult or model."""

    @abstractmethod
    def predict(self, model: Any, features_df: pd.DataFrame, ctx: FoldContext) -> Any:
        """Predict on target-stripped `features_df`."""


@dataclass
class LoadedCandidate:
    """Normalized adapter around either a class-based or function-based candidate module."""

    source_path: Path
    metadata: CandidateMetadata
    fit_fold_fn: Callable[[FoldContext], Any]
    predict_fn: Callable[..., Any]

    def fit_fold(self, ctx: FoldContext) -> FoldFitResult:
        res = self.fit_fold_fn(ctx)
        if isinstance(res, FoldFitResult):
            return res
        if isinstance(res, dict) and "model" in res:
            return FoldFitResult(
                model=res["model"],
                val_predictions=res.get("val_predictions"),
                train_predictions=res.get("train_predictions"),
                artifacts=dict(res.get("artifacts", {})),
                extra=dict(res.get("extra", {})),
            )
        return FoldFitResult(model=res)

    def predict(self, model: Any, features_df: pd.DataFrame, ctx: FoldContext) -> Any:
        sig = inspect.signature(self.predict_fn)
        if len(sig.parameters) >= 3:
            return self.predict_fn(model, features_df, ctx)
        return self.predict_fn(model, features_df)


def _coerce_metadata(raw: Any, fallback_id: str) -> CandidateMetadata:
    if isinstance(raw, CandidateMetadata):
        return raw
    if isinstance(raw, dict):
        return CandidateMetadata(
            candidate_id=str(raw.get("candidate_id") or fallback_id),
            family=str(raw.get("family") or "custom"),
            modality=str(raw.get("modality") or "tabular"),
            execution_mode=str(raw.get("execution_mode") or "kfold_bag"),
            description=str(raw.get("description") or ""),
            hyperparams=dict(raw.get("hyperparams") or {}),
            tags=list(raw.get("tags") or []),
        )
    return CandidateMetadata(candidate_id=fallback_id)


def load_candidate(candidate_path: Path | str) -> LoadedCandidate:
    """Dynamically load a Universal Candidate v3 Python module and validate its contract."""
    path = Path(candidate_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Candidate file not found: {path}")

    path_digest = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]
    mod_name = f"_mlr_cand_{path.stem}_{path_digest}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to build import spec for candidate: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)

    fallback_id = path.stem

    # 1. Explicit class `Candidate` or `build_candidate()` factory
    cand_obj: Any = None
    if hasattr(module, "build_candidate") and callable(module.build_candidate):
        cand_obj = module.build_candidate()
    elif hasattr(module, "Candidate") and inspect.isclass(module.Candidate):
        cand_obj = module.Candidate()
    else:
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if issubclass(obj, BaseCandidate) and obj is not BaseCandidate:
                cand_obj = obj()
                break

    if cand_obj is not None:
        if not callable(getattr(cand_obj, "fit_fold", None)) or not callable(
            getattr(cand_obj, "predict", None)
        ):
            raise TypeError(f"Candidate object in {path} must implement fit_fold and predict")
        raw_meta = (
            cand_obj.get_metadata()
            if callable(getattr(cand_obj, "get_metadata", None))
            else getattr(module, "CANDIDATE_METADATA", None)
        )
        return LoadedCandidate(
            source_path=path,
            metadata=_coerce_metadata(raw_meta, fallback_id),
            fit_fold_fn=cand_obj.fit_fold,
            predict_fn=cand_obj.predict,
        )

    # 2. Module-level `fit_fold` + `predict` functions
    fit_fn = getattr(module, "fit_fold", None)
    pred_fn = getattr(module, "predict", None)
    if not callable(fit_fn) or not callable(pred_fn):
        raise TypeError(
            f"Candidate module {path} must define fit_fold and predict (functions or Candidate class)"
        )
    raw_meta = (
        module.get_metadata()
        if callable(getattr(module, "get_metadata", None))
        else getattr(module, "CANDIDATE_METADATA", None)
    )
    return LoadedCandidate(
        source_path=path,
        metadata=_coerce_metadata(raw_meta, fallback_id),
        fit_fold_fn=fit_fn,
        predict_fn=pred_fn,
    )


def format_predictions_df(
    row_ids: Sequence[Any] | np.ndarray | pd.Series,
    predictions: Any,
    *,
    id_column: str = "__mlr_row_id",
    classes: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Normalize candidate predictions into Rust evaluator-compatible DataFrame schema."""
    ids = np.asarray(row_ids)
    n_rows = len(ids)

    if isinstance(predictions, pd.DataFrame):
        df = predictions.copy().reset_index(drop=True)
        if id_column not in df.columns:
            if len(df) != n_rows:
                raise ValueError(f"Prediction length {len(df)} != expected {n_rows}")
            df.insert(0, id_column, ids)
        pred_cols = [c for c in df.columns if c not in (id_column, "fold")]
        if not pred_cols:
            raise ValueError("Predictions DataFrame has no prediction columns")
        ordered = [id_column, *pred_cols]
        return df[ordered]

    if isinstance(predictions, dict):
        df = pd.DataFrame(predictions)
        if id_column not in df.columns:
            if len(df) != n_rows:
                raise ValueError(f"Prediction length {len(df)} != expected {n_rows}")
            df.insert(0, id_column, ids)
        return df

    arr = np.asarray(predictions)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]

    if arr.ndim == 1:
        if len(arr) != n_rows:
            raise ValueError(f"Prediction length {len(arr)} != expected {n_rows}")
        return pd.DataFrame({id_column: ids, "prediction": arr})

    if arr.ndim == 2:
        if arr.shape[0] != n_rows:
            raise ValueError(f"Prediction rows {arr.shape[0]} != expected {n_rows}")
        n_cls = arr.shape[1]
        if classes is not None:
            if len(classes) != n_cls:
                raise ValueError(f"classes length {len(classes)} != prediction columns {n_cls}")
            cols = [f"prob_{c}" for c in classes]
        else:
            cols = [f"prob_{i}" for i in range(n_cls)]
        out = pd.DataFrame(arr, columns=cols)
        out.insert(0, id_column, ids)
        return out

    raise ValueError(f"Unsupported prediction array shape: {arr.shape}")


def bag_predictions(
    fold_prediction_dfs: Sequence[pd.DataFrame],
    *,
    id_column: str = "__mlr_row_id",
) -> pd.DataFrame:
    """Aggregate (bag) multiple fold prediction DataFrames aligned by `__mlr_row_id`."""
    if not fold_prediction_dfs:
        raise ValueError("fold_prediction_dfs must not be empty")
    if len(fold_prediction_dfs) == 1:
        return fold_prediction_dfs[0].sort_values(id_column).reset_index(drop=True)

    base = fold_prediction_dfs[0].sort_values(id_column).reset_index(drop=True)
    pred_cols = [c for c in base.columns if c != id_column]
    aligned = [df.set_index(id_column).loc[base[id_column], pred_cols] for df in fold_prediction_dfs]

    out = pd.DataFrame({id_column: base[id_column].values})
    for col in pred_cols:
        series_list = [df[col] for df in aligned]
        if all(pd.api.types.is_numeric_dtype(s) for s in series_list):
            stacked = np.vstack([s.to_numpy(dtype=float) for s in series_list])
            out[col] = stacked.mean(axis=0)
        else:
            # Majority vote for discrete string predictions
            stacked_str = np.vstack([s.astype(str).to_numpy() for s in series_list])
            voted = []
            for r in range(stacked_str.shape[1]):
                vals, counts = np.unique(stacked_str[:, r], return_counts=True)
                voted.append(str(vals[int(np.argmax(counts))]))
            out[col] = voted
    return out
