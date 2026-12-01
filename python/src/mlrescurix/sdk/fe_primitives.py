"""Strict fold-isolation anti-leakage utilities (generic wrappers & OOF target encoding)."""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


def assert_disjoint_indices(
    train_ids: Iterable[Any],
    val_ids: Iterable[Any],
    *,
    context: str = "",
) -> None:
    """Verify training and validation/holdout row IDs share zero overlap."""
    tr_set = set(train_ids)
    va_set = set(val_ids)
    overlap = tr_set.intersection(va_set)
    if overlap:
        where = f" ({context})" if context else ""
        sample = sorted(str(x) for x in list(overlap)[:5])
        raise ValueError(
            f"Leakage violation{where}: {len(overlap)} overlapping row IDs between train and val/holdout: {sample}"
        )


def _extract_ids(data: Any, id_column: str) -> Optional[List[Any]]:
    if isinstance(data, pd.DataFrame) and id_column in data.columns:
        return data[id_column].tolist()
    return None


class FoldSafeTransformer:
    """Wraps any sklearn-style transformer or `(fit_fn, transform_fn)` pair with strict fold isolation."""

    def __init__(
        self,
        transformer: Any = None,
        *,
        fit_fn: Optional[Callable[..., Any]] = None,
        transform_fn: Optional[Callable[..., Any]] = None,
        columns: Optional[Sequence[str]] = None,
        id_column: str = "__mlr_row_id",
        name: Optional[str] = None,
    ):
        if transformer is None and (fit_fn is None or transform_fn is None):
            raise ValueError("Provide either `transformer` or both `fit_fn` and `transform_fn`")
        self.transformer = transformer
        self._fit_fn = fit_fn
        self._transform_fn = transform_fn
        self.columns = list(columns) if columns is not None else None
        self.id_column = id_column
        self.name = name or (type(transformer).__name__ if transformer is not None else "custom_transform")
        self.is_fitted_: bool = False
        self.fitted_fold_: Optional[int] = None
        self.fitted_state_: Any = None
        self.fitted_row_ids_: Optional[set[Any]] = None

    def clone(self) -> "FoldSafeTransformer":
        return FoldSafeTransformer(
            transformer=copy.deepcopy(self.transformer) if self.transformer is not None else None,
            fit_fn=self._fit_fn,
            transform_fn=self._transform_fn,
            columns=list(self.columns) if self.columns is not None else None,
            id_column=self.id_column,
            name=self.name,
        )

    def _select_input(self, X: Any) -> Any:
        if isinstance(X, pd.DataFrame) and self.columns is not None:
            return X[self.columns]
        return X

    def fit(
        self,
        X: Any,
        y: Any = None,
        *,
        fold: Optional[int] = None,
        val_data: Any = None,
    ) -> "FoldSafeTransformer":
        train_ids = _extract_ids(X, self.id_column)
        val_ids = _extract_ids(val_data, self.id_column) if val_data is not None else None
        if train_ids is not None and val_ids is not None:
            assert_disjoint_indices(train_ids, val_ids, context=f"FoldSafeTransformer:{self.name}")

        sel = self._select_input(X)
        if self.transformer is not None:
            if y is not None:
                self.transformer.fit(sel, y)
            else:
                self.transformer.fit(sel)
            self.fitted_state_ = self.transformer
        else:
            assert self._fit_fn is not None
            self.fitted_state_ = self._fit_fn(sel, y)

        self.is_fitted_ = True
        self.fitted_fold_ = fold
        self.fitted_row_ids_ = set(train_ids) if train_ids is not None else None
        return self

    def transform(self, X: Any) -> Any:
        if not self.is_fitted_:
            raise RuntimeError(f"FoldSafeTransformer '{self.name}' transform() called before fit()")

        sel = self._select_input(X)
        if self.transformer is not None:
            out = self.transformer.transform(sel)
        else:
            assert self._transform_fn is not None
            out = self._transform_fn(self.fitted_state_, sel)

        if isinstance(X, pd.DataFrame) and self.columns is not None:
            df_out = X.copy()
            if isinstance(out, pd.DataFrame):
                for col in out.columns:
                    df_out[col] = out[col].values
            else:
                arr = np.asarray(out)
                if arr.ndim == 2 and arr.shape[1] == len(self.columns):
                    for idx, col in enumerate(self.columns):
                        df_out[col] = arr[:, idx]
                elif arr.ndim == 1 and len(self.columns) == 1:
                    df_out[self.columns[0]] = arr
                else:
                    for idx in range(arr.shape[1] if arr.ndim == 2 else 1):
                        col_name = f"{self.name}_{idx}"
                        df_out[col_name] = arr[:, idx] if arr.ndim == 2 else arr
            return df_out
        return out

    def fit_transform(
        self,
        X: Any,
        y: Any = None,
        *,
        fold: Optional[int] = None,
        val_data: Any = None,
    ) -> Any:
        self.fit(X, y, fold=fold, val_data=val_data)
        if self.transformer is not None and hasattr(self.transformer, "fit_transform") and self.columns is None:
            # Re-use transform output so behavior stays identical to fold-safe transform
            return self.transform(X)
        return self.transform(X)


class FoldIsolatedPipeline:
    """Sequential pipeline ensuring every step fits strictly on train-fold rows only."""

    def __init__(
        self,
        steps: Sequence[Tuple[str, Any]],
        *,
        id_column: str = "__mlr_row_id",
    ):
        self.id_column = id_column
        self.steps: List[Tuple[str, FoldSafeTransformer]] = []
        for name, step in steps:
            if isinstance(step, FoldSafeTransformer):
                wrapped = step
                wrapped.name = name
            elif isinstance(step, tuple) and len(step) == 2 and callable(step[0]) and callable(step[1]):
                wrapped = FoldSafeTransformer(
                    fit_fn=step[0],
                    transform_fn=step[1],
                    id_column=id_column,
                    name=name,
                )
            else:
                wrapped = FoldSafeTransformer(transformer=step, id_column=id_column, name=name)
            self.steps.append((name, wrapped))
        self.is_fitted_: bool = False
        self.fitted_fold_: Optional[int] = None

    def clone_for_fold(self) -> "FoldIsolatedPipeline":
        return FoldIsolatedPipeline(
            [(name, step.clone()) for name, step in self.steps],
            id_column=self.id_column,
        )

    def fit_fold(
        self,
        train_df: Any,
        y: Any = None,
        *,
        fold: int = 0,
        val_df: Any = None,
    ) -> "FoldIsolatedPipeline":
        train_ids = _extract_ids(train_df, self.id_column)
        val_ids = _extract_ids(val_df, self.id_column) if val_df is not None else None
        if train_ids is not None and val_ids is not None:
            assert_disjoint_indices(train_ids, val_ids, context=f"FoldIsolatedPipeline:fold_{fold}")

        cur = train_df.copy() if isinstance(train_df, pd.DataFrame) else copy.deepcopy(train_df)
        for _, step in self.steps:
            step.fit(cur, y, fold=fold, val_data=val_df)
            cur = step.transform(cur)
        self.is_fitted_ = True
        self.fitted_fold_ = fold
        return self

    def transform(self, data: Any) -> Any:
        if not self.is_fitted_:
            raise RuntimeError("FoldIsolatedPipeline.transform() called before fit_fold()")
        cur = data.copy() if isinstance(data, pd.DataFrame) else copy.deepcopy(data)
        for _, step in self.steps:
            cur = step.transform(cur)
        return cur

    def fit_transform_fold(
        self,
        train_df: Any,
        val_df: Any = None,
        holdout_df: Any = None,
        *,
        y: Any = None,
        fold: int = 0,
    ) -> Tuple[Any, Any, Any]:
        if isinstance(train_df, pd.DataFrame) and self.id_column in train_df.columns:
            tr_ids = train_df[self.id_column].tolist()
            if isinstance(val_df, pd.DataFrame) and self.id_column in val_df.columns:
                assert_disjoint_indices(tr_ids, val_df[self.id_column].tolist(), context=f"fold_{fold}_val")
            if isinstance(holdout_df, pd.DataFrame) and self.id_column in holdout_df.columns:
                assert_disjoint_indices(
                    tr_ids, holdout_df[self.id_column].tolist(), context=f"fold_{fold}_holdout"
                )

        # Support OutOfFoldTargetEncoder inner-OOF on train_df by calling fit_transform on each step
        cur_tr = train_df.copy() if isinstance(train_df, pd.DataFrame) else copy.deepcopy(train_df)
        for _, step in self.steps:
            inner = step.transformer
            if isinstance(inner, OutOfFoldTargetEncoder):
                cur_tr = inner.fit_transform(cur_tr, y)
                step.is_fitted_ = True
                step.fitted_fold_ = fold
            else:
                step.fit(cur_tr, y, fold=fold, val_data=val_df)
                cur_tr = step.transform(cur_tr)
        self.is_fitted_ = True
        self.fitted_fold_ = fold

        val_out = self.transform(val_df) if val_df is not None else None
        holdout_out = self.transform(holdout_df) if holdout_df is not None else None
        return cur_tr, val_out, holdout_out


class OutOfFoldTargetEncoder:
    """Leak-free smoothed out-of-fold target encoder using strictly training-fold rows."""

    def __init__(
        self,
        columns: Optional[Sequence[str]] = None,
        *,
        smoothing: float = 10.0,
        inner_n_folds: int = 5,
        seed: int = 42,
        suffix: str = "_te",
        drop_original: bool = False,
        id_column: str = "__mlr_row_id",
        target_column: Optional[str] = None,
    ):
        self.columns = list(columns) if columns is not None else None
        self.smoothing = max(0.0, float(smoothing))
        self.inner_n_folds = max(2, int(inner_n_folds))
        self.seed = int(seed)
        self.suffix = suffix
        self.drop_original = drop_original
        self.id_column = id_column
        self.target_column = target_column

        self.resolved_columns_: List[str] = []
        self.global_prior_: float = 0.0
        self.category_maps_: Dict[str, Dict[str, float]] = {}
        self.is_fitted_: bool = False

    def _compute_smoothed_map(self, col_ser: pd.Series, y_arr: np.ndarray, prior: float) -> Dict[str, float]:
        keys = col_ser.fillna("<NA>").astype(str)
        df_tmp = pd.DataFrame({"k": keys, "y": y_arr})
        grouped = df_tmp.groupby("k", observed=True)["y"].agg(["count", "mean"])
        counts = grouped["count"].to_numpy(dtype=float)
        means = grouped["mean"].to_numpy(dtype=float)
        smoothed = (counts * means + self.smoothing * prior) / np.maximum(counts + self.smoothing, 1e-12)
        return {str(k): float(v) for k, v in zip(grouped.index.tolist(), smoothed)}

    def _resolve_target(self, X: pd.DataFrame, y: Any) -> np.ndarray:
        if y is not None:
            arr = pd.to_numeric(pd.Series(y), errors="raise").to_numpy(dtype=float)
            if len(arr) != len(X):
                raise ValueError(f"y length {len(arr)} != X length {len(X)}")
            return arr
        if self.target_column and self.target_column in X.columns:
            return pd.to_numeric(X[self.target_column], errors="raise").to_numpy(dtype=float)
        raise ValueError("OutOfFoldTargetEncoder requires `y` (or `target_column` present in train_df)")

    def _resolve_columns(self, X: pd.DataFrame) -> List[str]:
        if self.columns is not None:
            return [c for c in self.columns if c in X.columns]
        ignore = {self.id_column, "fold"}
        if self.target_column:
            ignore.add(self.target_column)
        return [
            c
            for c in X.columns
            if c not in ignore
            and (
                pd.api.types.is_object_dtype(X[c])
                or pd.api.types.is_string_dtype(X[c])
                or isinstance(X[c].dtype, pd.CategoricalDtype)
            )
        ]

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OutOfFoldTargetEncoder":
        y_arr = self._resolve_target(X, y)
        self.resolved_columns_ = self._resolve_columns(X)
        self.global_prior_ = float(np.mean(y_arr)) if len(y_arr) else 0.0
        self.category_maps_ = {
            col: self._compute_smoothed_map(X[col], y_arr, self.global_prior_)
            for col in self.resolved_columns_
        }
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("OutOfFoldTargetEncoder.transform() called before fit()")
        out = X.copy()
        for col in self.resolved_columns_:
            mapping = self.category_maps_[col]
            keys = out[col].fillna("<NA>").astype(str)
            out[f"{col}{self.suffix}"] = keys.map(mapping).fillna(self.global_prior_).astype(float)
        if self.drop_original and self.resolved_columns_:
            out = out.drop(columns=self.resolved_columns_)
        return out

    def fit_transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        """Fit full train-fold map for val/holdout AND produce strictly inner-OOF encodings for train."""
        y_arr = self._resolve_target(X, y)
        self.fit(X, y_arr)

        out = X.copy()
        n_rows = len(out)
        if n_rows == 0 or not self.resolved_columns_:
            return out

        n_splits = min(self.inner_n_folds, n_rows)
        if n_splits < 2:
            for col in self.resolved_columns_:
                out[f"{col}{self.suffix}"] = np.full(n_rows, self.global_prior_, dtype=float)
            if self.drop_original:
                out = out.drop(columns=self.resolved_columns_)
            return out

        kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        encoded_cols: Dict[str, np.ndarray] = {
            col: np.full(n_rows, self.global_prior_, dtype=float) for col in self.resolved_columns_
        }
        for tr_idx, va_idx in kf.split(np.arange(n_rows)):
            tr_y = y_arr[tr_idx]
            inner_prior = float(np.mean(tr_y)) if len(tr_y) else self.global_prior_
            for col in self.resolved_columns_:
                inner_map = self._compute_smoothed_map(out[col].iloc[tr_idx], tr_y, inner_prior)
                va_keys = out[col].iloc[va_idx].fillna("<NA>").astype(str)
                encoded_cols[col][va_idx] = va_keys.map(inner_map).fillna(inner_prior).to_numpy(dtype=float)

        for col in self.resolved_columns_:
            out[f"{col}{self.suffix}"] = encoded_cols[col]
        if self.drop_original:
            out = out.drop(columns=self.resolved_columns_)
        return out
