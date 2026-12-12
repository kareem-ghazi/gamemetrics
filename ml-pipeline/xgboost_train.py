#!/usr/bin/env python3
"""
Phase 2 Model Training — 3-Class Numeric XGBoost Classifier.

Trains a 3-class XGBClassifier (Hit=1, Mixed=-1, Flop=0) on selected numeric,
vibe, platform, and top-K sparse indicator features from cleaned_data/
and saves the model artifact to saved_models/ml_models/xgboost_hit_predictor.pkl.
"""

import os
import pickle
import sys
import time
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
import xgboost as xgb

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
CLEANED_DIR = os.path.join(PARENT_DIR, "cleaned_data")
MODEL_DIR = os.path.join(PARENT_DIR, "saved_models", "ml_models")
for p in [CURRENT_DIR, PARENT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from config import (
    HIT_APPROVAL_THRESHOLD,
    FLOP_APPROVAL_THRESHOLD,
    IS_HIT_TO_XGB_TARGET,
    XGB_TARGET_TO_IS_HIT,
)
from data_prep import load_prepared_data
from feature_selector import select_top_k_features


def _evaluate_multiclass(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    preds = np.argmax(probs, axis=1)
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    clipped /= clipped.sum(axis=1, keepdims=True)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, preds, average="macro", zero_division=0)),
        "f1_score": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, clipped, multi_class="ovr", average="macro")),
        "log_loss": float(log_loss(y_true, clipped, labels=[0, 1, 2])),
    }


def _sanitize_numeric_df(df: pd.DataFrame, num_cols: List[str]) -> pd.DataFrame:
    return df[num_cols].astype(float).replace([np.inf, -np.inf], 0.0).fillna(0.0)


def train_xgboost(
    data_dir: str = CLEANED_DIR,
    model_save_dir: str = MODEL_DIR,
    early_stopping_rounds: int = 40,
    n_estimators: int = 1200,
    seed: int = 42,
) -> Tuple[xgb.XGBClassifier, Dict[str, Any]]:
    """Trains the 3-class numeric XGBoost classifier on selected features and saves it to disk."""
    t_start = time.time()
    transformer_path = os.path.join(model_save_dir, "feature_transformer.pkl")
    (train_df, valid_df, test_df), transformer = load_prepared_data(
        data_dir=data_dir, transformer_path=transformer_path
    )

    cat_cols = [c for c in transformer.feature_names if isinstance(train_df[c].dtype, pd.CategoricalDtype)]
    num_cols = [c for c in transformer.feature_names if c not in cat_cols]

    y_train = train_df["is_hit"].astype(int).map(IS_HIT_TO_XGB_TARGET).values
    y_val = valid_df["is_hit"].astype(int).map(IS_HIT_TO_XGB_TARGET).values
    y_test = test_df["is_hit"].astype(int).map(IS_HIT_TO_XGB_TARGET).values

    selected_cols, sel_summary = select_top_k_features(train_df, y_train, num_cols, seed=seed)
    print(
        f"Training 3-Class XGBoost on {sel_summary['total_selected']} selected of {len(num_cols)} "
        f"numeric features ({len(train_df):,} train games)..."
    )

    X_train = _sanitize_numeric_df(train_df, selected_cols)
    X_val = _sanitize_numeric_df(valid_df, selected_cols)
    X_test = _sanitize_numeric_df(test_df, selected_cols)

    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        tree_method="hist",
        n_estimators=n_estimators,
        max_depth=8,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        reg_alpha=0.0,
        min_child_weight=2,
        random_state=seed,
        eval_metric="mlogloss",
        early_stopping_rounds=early_stopping_rounds,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    best_iter = int(getattr(model, "best_iteration", n_estimators) or n_estimators)
    train_metrics = _evaluate_multiclass(y_train, model.predict_proba(X_train))
    val_metrics = _evaluate_multiclass(y_val, model.predict_proba(X_val))
    probs_test = model.predict_proba(X_test)
    y_pred_test = np.argmax(probs_test, axis=1)
    test_metrics = _evaluate_multiclass(y_test, probs_test)

    print(
        f"Results (best_iter={best_iter}, {time.time() - t_start:.2f}s) -> "
        f"TrainAcc={train_metrics['accuracy']:.4f} | TestAcc={test_metrics['accuracy']:.4f} | "
        f"BalAcc={test_metrics['balanced_accuracy']:.4f} | MacroF1={test_metrics['f1_score']:.4f} | "
        f"ROC-AUC(OvR)={test_metrics['roc_auc']:.4f} | LogLoss={test_metrics['log_loss']:.4f}"
    )
    print(classification_report(y_test, y_pred_test, target_names=["Flop (0)", "Mixed (-1)", "Hit (1)"]))
    print(confusion_matrix(y_test, y_pred_test))

    metrics = {
        "architecture": "XGBoost (Numeric 3-Class)",
        "train_accuracy": train_metrics["accuracy"],
        "accuracy": test_metrics["accuracy"],
        "balanced_accuracy": test_metrics["balanced_accuracy"],
        "precision": test_metrics["precision"],
        "recall": test_metrics["recall"],
        "f1_score": test_metrics["f1_score"],
        "weighted_f1": test_metrics["weighted_f1"],
        "roc_auc": test_metrics["roc_auc"],
        "log_loss": test_metrics["log_loss"],
        "hit_approval_threshold": HIT_APPROVAL_THRESHOLD,
        "flop_approval_threshold": FLOP_APPROVAL_THRESHOLD,
        "best_iteration": best_iter,
        "best_val_logloss": float(val_metrics["log_loss"]),
        "active_features_count": len(selected_cols),
    }

    os.makedirs(model_save_dir, exist_ok=True)
    model_artifact_path = os.path.join(model_save_dir, "xgboost_hit_predictor.pkl")
    artifact = {
        "model": model,
        "transformer": transformer,
        "training_features": selected_cols,
        "feature_names": selected_cols,
        "class_mapping": XGB_TARGET_TO_IS_HIT,
        "metrics": metrics,
    }
    with open(model_artifact_path, "wb") as f:
        pickle.dump(artifact, f)

    print(f"Saved model artifact to: {model_artifact_path}")
    return model, metrics


if __name__ == "__main__":
    train_xgboost()
