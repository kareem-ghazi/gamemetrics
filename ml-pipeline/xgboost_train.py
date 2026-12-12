#!/usr/bin/env python3
"""
Phase 2 Model Training — Binary Hit vs. Flop Numeric XGBoost Classifier.

Drops Mixed rows (is_hit == -1) across all splits, trains a binary XGBClassifier
(Hit=1, Flop=0) with minority-Flop scale_pos_weight on selected numeric features,
and saves the artifact to saved_models/ml_models/xgboost_hit_predictor.pkl.
"""

import json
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
RESULTS_DIR = os.path.join(CURRENT_DIR, "baseline_results")
for p in [CURRENT_DIR, PARENT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from config import (
    HIT_APPROVAL_THRESHOLD,
    FLOP_APPROVAL_THRESHOLD,
)
from data_prep import load_prepared_data
from feature_selector import select_top_k_features


def _evaluate_binary(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    probs_hit = np.clip(probs[:, 1], 1e-6, 1.0 - 1e-6)
    preds = (probs_hit >= 0.5).astype(int)
    clipped = np.column_stack([1.0 - probs_hit, probs_hit])
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "always_hit_baseline": float((y_true == 1).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1_score": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs_hit)),
        "log_loss": float(log_loss(y_true, clipped, labels=[0, 1])),
    }


def _sanitize_numeric_df(df: pd.DataFrame, num_cols: List[str]) -> pd.DataFrame:
    return df[num_cols].astype(float).replace([np.inf, -np.inf], 0.0).fillna(0.0)


def train_xgboost(
    data_dir: str = CLEANED_DIR,
    model_save_dir: str = MODEL_DIR,
    results_dir: str = RESULTS_DIR,
    early_stopping_rounds: int = 50,
    n_estimators: int = 1500,
    seed: int = 42,
) -> Tuple[xgb.XGBClassifier, Dict[str, Any]]:
    """Trains the binary numeric XGBoost classifier (Hit vs. Flop) and saves it to disk."""
    t_start = time.time()
    transformer_path = os.path.join(model_save_dir, "feature_transformer.pkl")
    (train_df, valid_df, test_df), transformer = load_prepared_data(
        data_dir=data_dir, transformer_path=transformer_path
    )

    train_df = train_df[train_df["is_hit"] != -1].copy()
    valid_df = valid_df[valid_df["is_hit"] != -1].copy()
    test_df = test_df[test_df["is_hit"] != -1].copy()

    cat_cols = [c for c in transformer.feature_names if isinstance(train_df[c].dtype, pd.CategoricalDtype)]
    num_cols = [c for c in transformer.feature_names if c not in cat_cols]

    y_train = train_df["is_hit"].astype(int).values
    y_val = valid_df["is_hit"].astype(int).values
    y_test = test_df["is_hit"].astype(int).values

    selected_cols, sel_summary = select_top_k_features(train_df, y_train, num_cols, seed=seed)

    X_train = _sanitize_numeric_df(train_df, selected_cols)
    X_val = _sanitize_numeric_df(valid_df, selected_cols)
    X_test = _sanitize_numeric_df(test_df, selected_cols)

    n_flop = int((y_train == 0).sum())
    n_hit = int((y_train == 1).sum())
    scale_pos_weight = float(0.5 * (1.0 + n_flop / n_hit))

    print(
        f"Training Binary XGBoost on {sel_summary['total_selected']} selected of {len(num_cols)} numeric features "
        f"(train={len(X_train):,} [{n_hit:,} Hit / {n_flop:,} Flop], val={len(X_val):,}, test={len(X_test):,}, "
        f"scale_pos_weight={scale_pos_weight:.4f})..."
    )

    model = xgb.XGBClassifier(
        objective="binary:logistic",
        tree_method="hist",
        n_estimators=n_estimators,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.7,
        min_child_weight=10,
        reg_lambda=5.0,
        reg_alpha=0.5,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        early_stopping_rounds=early_stopping_rounds,
        random_state=seed,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    best_iter = int(getattr(model, "best_iteration", n_estimators) or n_estimators)
    duration_sec = round(time.time() - t_start, 2)
    probs_train = model.predict_proba(X_train)
    probs_val = model.predict_proba(X_val)
    probs_test = model.predict_proba(X_test)
    train_metrics = _evaluate_binary(y_train, probs_train)
    val_metrics = _evaluate_binary(y_val, probs_val)
    y_pred_test = (probs_test[:, 1] >= 0.5).astype(int)
    test_metrics = _evaluate_binary(y_test, probs_test)
    report_dict = classification_report(y_test, y_pred_test, target_names=["Flop (0)", "Hit (1)"], output_dict=True)
    cm = confusion_matrix(y_test, y_pred_test)

    print(
        f"Test Results (best_iter={best_iter}, {duration_sec:.2f}s) -> "
        f"Accuracy={test_metrics['accuracy']:.4f} | Always-Hit Baseline={test_metrics['always_hit_baseline']:.4f} | "
        f"Balanced Accuracy={test_metrics['balanced_accuracy']:.4f} | "
        f"ROC-AUC={test_metrics['roc_auc']:.4f} | LogLoss={test_metrics['log_loss']:.4f}"
    )
    print(f"Train Accuracy={train_metrics['accuracy']:.4f}")
    print(classification_report(y_test, y_pred_test, target_names=["Flop (0)", "Hit (1)"]))
    print(cm)

    metrics = {
        "architecture": "XGBoost (Numeric Binary)",
        "train_accuracy": train_metrics["accuracy"],
        "accuracy": test_metrics["accuracy"],
        "always_hit_baseline": test_metrics["always_hit_baseline"],
        "balanced_accuracy": test_metrics["balanced_accuracy"],
        "precision": test_metrics["precision"],
        "recall": test_metrics["recall"],
        "f1_score": test_metrics["f1_score"],
        "roc_auc": test_metrics["roc_auc"],
        "log_loss": test_metrics["log_loss"],
        "scale_pos_weight": scale_pos_weight,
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
        "class_mapping": {0: 0, 1: 1},
        "metrics": metrics,
    }
    with open(model_artifact_path, "wb") as f:
        pickle.dump(artifact, f)

    print(f"Saved model artifact to: {model_artifact_path}")

    sample_predictions = []
    for idx in range(min(5, len(test_df))):
        row = test_df.iloc[idx]
        gt = int(y_test[idx])
        pred = int(y_pred_test[idx])
        sample_predictions.append({
            "appid": int(row["appid"]),
            "name": str(row["name"]),
            "ground_truth": {"is_hit": gt, "label": "Hit" if gt == 1 else "Flop"},
            "predicted": {
                "is_hit": pred,
                "label": "Hit" if pred == 1 else "Flop",
                "hit_probability": round(float(probs_test[idx, 1]), 4),
            },
        })

    results_payload = {
        "model_architecture": "XGBoost (Numeric Binary)",
        "objective": "binary:logistic",
        "best_iteration": best_iter,
        "training_samples": len(X_train),
        "validation_samples": len(X_val),
        "test_samples": len(X_test),
        "active_features_count": len(selected_cols),
        "scale_pos_weight": round(scale_pos_weight, 4),
        "hit_approval_threshold": HIT_APPROVAL_THRESHOLD,
        "flop_approval_threshold": FLOP_APPROVAL_THRESHOLD,
        "training_duration_sec": duration_sec,
        "train": {k: round(v, 4) for k, v in train_metrics.items()},
        "validation": {k: round(v, 4) for k, v in val_metrics.items()},
        "test": {
            **{k: round(v, 4) for k, v in test_metrics.items()},
            "accuracy_lift_over_baseline": round(test_metrics["accuracy"] - test_metrics["always_hit_baseline"], 4),
            "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
            "classification_report": report_dict,
            "predictions": sample_predictions,
        },
    }
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "xgboost_training_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    print(f"Saved training results to: {results_path}")

    return model, metrics


if __name__ == "__main__":
    train_xgboost()
