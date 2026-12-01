#!/usr/bin/env python3
"""
Multi-Architecture Stacking & Blending Ensemble Classifier for Steam Hit Prediction.

Importable scikit-learn-compatible wrapper combining diverse tabular, tree, linear,
and neural architectures cleanly so backend/main.py unpickles and serves predictions
via standard .predict(X) and .predict_proba(X) calls.
"""

from typing import Dict, Any, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd


class FoldBaggedPredictor:
    """Wraps a list of cross-validation fold estimators for averaged probability inference."""

    def __init__(
        self,
        estimators: List[Any],
        feature_cols: List[str],
        mode: str = "numeric",
        cat_cols: Optional[List[str]] = None,
        cat_categories: Optional[Dict[str, List[Any]]] = None,
        scaler: Optional[Any] = None,
        scalers: Optional[List[Any]] = None,
    ):
        self.estimators = estimators
        self.feature_cols = list(feature_cols)
        self.mode = mode  # "numeric", "catboost", "xgb_cat", "mlp"
        self.cat_cols = list(cat_cols or [])
        self.cat_categories = dict(cat_categories or {})
        self.scaler = scaler
        self.scalers = list(scalers or [])

    def _prepare_matrix(self, X: pd.DataFrame) -> Any:
        sub = X[self.feature_cols].copy()
        if self.mode == "catboost":
            for c in self.cat_cols:
                if c in sub.columns:
                    sub[c] = sub[c].astype(str)
            return sub
        if self.mode == "xgb_cat":
            for c in self.cat_cols:
                if c in sub.columns:
                    cats = self.cat_categories.get(c)
                    if cats:
                        fallback = cats[-1]
                        s = sub[c].astype(str)
                        sub[c] = pd.Categorical(s.where(s.isin(cats), fallback), categories=cats)
                    else:
                        sub[c] = sub[c].astype("category")
            return sub
        arr = np.nan_to_num(sub.values.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
        return arr

    def predict_pos_proba(self, X: pd.DataFrame) -> np.ndarray:
        mat = self._prepare_matrix(X)
        preds = np.zeros(len(X), dtype=float)
        small_batch = len(X) <= 256
        for i, est in enumerate(self.estimators):
            if small_batch and getattr(est, "n_jobs", None) not in (None, 1):
                est.n_jobs = 1
            if self.mode == "mlp":
                sc = self.scalers[i] if self.scalers else self.scaler
                mat_i = sc.transform(mat) if sc is not None else mat
                preds += est.predict_proba(mat_i)[:, 1]
            else:
                preds += est.predict_proba(mat)[:, 1]
        return preds / max(len(self.estimators), 1)


class SteamHitEnsembleClassifier:
    """
    Production ensemble classifier combining out-of-fold diverse base predictors
    (`CatBoost`, `XGBoost`, `HistGradientBoosting`, `ExtraTrees`, `RandomForest`, `MLP`,
    plus precomputed OOF NLP Linear probabilities if configured) via either a meta-learner
    (`predict_proba`) or convex LogLoss-optimal weighted averaging.
    """

    def __init__(
        self,
        base_predictors: Dict[str, FoldBaggedPredictor],
        base_order: List[str],
        ensemble_mode: str = "convex_blend",
        blend_weights: Optional[Sequence[float]] = None,
        meta_estimator: Optional[Any] = None,
        meta_blend_weights: Optional[Tuple[float, float]] = None,
        threshold: float = 0.50,
        feature_cols: Optional[List[str]] = None,
        num_cols: Optional[List[str]] = None,
        cat_cols: Optional[List[str]] = None,
        feature_importances: Optional[np.ndarray] = None,
        nlp_col: Optional[str] = None,
    ):
        self.base_predictors = base_predictors
        self.base_order = list(base_order)
        self.ensemble_mode = ensemble_mode
        self.blend_weights = (
            np.asarray(blend_weights, dtype=float) if blend_weights is not None else None
        )
        self.meta_estimator = meta_estimator
        self.meta_blend_weights = meta_blend_weights
        self.threshold = float(threshold)
        self.feature_cols = list(feature_cols or [])
        self.num_cols = list(num_cols or [])
        self.cat_cols = list(cat_cols or [])
        self.nlp_col = nlp_col
        self.feature_importances_ = (
            np.asarray(feature_importances, dtype=float)
            if feature_importances is not None
            else np.zeros(len(self.feature_cols), dtype=float)
        )
        self.classes_ = np.array([0, 1], dtype=int)

    def _compute_base_matrix(self, X: pd.DataFrame) -> np.ndarray:
        cols = []
        for name in self.base_order:
            if name == "__nlp__" and self.nlp_col and self.nlp_col in X.columns:
                vals = pd.to_numeric(X[self.nlp_col], errors="coerce").fillna(0.55).values.astype(float)
                cols.append(vals)
            else:
                cols.append(self.base_predictors[name].predict_pos_proba(X))
        return np.column_stack(cols)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        base_matrix = self._compute_base_matrix(X)
        if self.ensemble_mode == "meta" and self.meta_estimator is not None:
            pos = self.meta_estimator.predict_proba(base_matrix)[:, 1]
        elif self.ensemble_mode == "hybrid" and self.meta_estimator is not None and self.blend_weights is not None:
            w_meta, w_blend = self.meta_blend_weights or (0.5, 0.5)
            pos_meta = self.meta_estimator.predict_proba(base_matrix)[:, 1]
            pos_blend = base_matrix @ self.blend_weights
            pos = w_meta * pos_meta + w_blend * pos_blend
        elif self.blend_weights is not None:
            pos = base_matrix @ self.blend_weights
        else:
            pos = base_matrix.mean(axis=1)

        pos = np.clip(pos, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - pos, pos])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        proba = self.predict_proba(X)[:, 1]
        return (proba >= self.threshold).astype(int)
