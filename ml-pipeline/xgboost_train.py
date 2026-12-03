#!/usr/bin/env python3
"""
Phase 2 Model Training — Regularized Numeric 3-Class XGBoost Classifier.

Trains a single regularized 3-class XGBoost (`objective="multi:softprob"`, `num_class=3`)
on strictly numeric, multi-hot, and TF-IDF/SVD features across ALL games in
`cleaned_data/` (`1` = Hit >= 80%, `-1` = Mixed 60%–79%, `0` = Flop < 60%)
without Out-of-Fold target encodings or post-hoc probability confidence thresholds,
and persists the fitted XGBClassifier + feature transformer to:
    saved_models/ml_models/xgboost_hit_predictor.pkl
"""

import argparse
import fnmatch
import os
import pickle
import sys
import time
from typing import Dict, Any, List, Tuple, Optional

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
for p in [CURRENT_DIR, PARENT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from config import (
    HIT_APPROVAL_THRESHOLD,
    FLOP_APPROVAL_THRESHOLD,
    IS_HIT_TO_XGB_TARGET,
    XGB_TARGET_TO_IS_HIT,
)
from data_prep import prepare_data, load_prepared_data


def resolve_split_path(data_dir: str, split_name: str) -> str:
    """Resolves path to cleaned split CSV file across directory levels."""
    opts = [
        os.path.join(data_dir, split_name, "games.csv"),
        os.path.join(PARENT_DIR, data_dir, split_name, "games.csv"),
        os.path.join(CURRENT_DIR, "..", data_dir, split_name, "games.csv"),
    ]
    return next((os.path.abspath(o) for o in opts if os.path.exists(o)), os.path.abspath(opts[0]))


def filter_training_features(
    all_features: List[str],
    exempt_features: Optional[List[str]] = None,
) -> Tuple[List[str], List[str]]:
    """
    Filters features for training, supporting exact names and wildcard patterns (e.g. 'tag_*').
    Returns (selected_features, matched_exempt_features).
    """
    if not exempt_features:
        return list(all_features), []

    exempt_set = set()
    for pattern in exempt_features:
        p = pattern.strip()
        if not p:
            continue
        if any(c in p for c in ["*", "?", "["]):
            matched = [f for f in all_features if fnmatch.fnmatch(f, p)]
            exempt_set.update(matched)
        elif p in all_features:
            exempt_set.add(p)

    selected = [f for f in all_features if f not in exempt_set]
    matched_exempt = [f for f in all_features if f in exempt_set]
    return selected, matched_exempt


def _evaluate_multiclass(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """Computes standard 3-class classification & calibration metrics directly from softmax probabilities."""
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
    """Returns clean float DataFrame aligned to num_cols without NaN/Inf values."""
    out = df[num_cols].astype(float)
    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def train_xgboost(
    data_dir: str = "cleaned_data",
    model_save_dir: str = "saved_models/ml_models",
    early_stopping_rounds: int = 40,
    n_estimators: int = 1200,
    exempt_features: Optional[List[str]] = None,
    seed: int = 42,
) -> Tuple[xgb.XGBClassifier, Dict[str, Any]]:
    """
    Loads pre-prepared splits from cleaned_data/, trains a 3-class numeric-only
    XGBClassifier predicting Flop (0), Mixed (-1), and Hit (1) directly from target labels,
    evaluates on the holdout test split, and persists to xgboost_hit_predictor.pkl.
    """
    t_start = time.time()
    train_path = resolve_split_path(data_dir, "train")
    valid_path = resolve_split_path(data_dir, "valid")
    test_path = resolve_split_path(data_dir, "test")
    save_dir_abs = os.path.abspath(
        model_save_dir if os.path.isabs(model_save_dir) else os.path.join(PARENT_DIR, model_save_dir)
    )
    transformer_path = os.path.join(save_dir_abs, "feature_transformer.pkl")

    if not all(os.path.exists(p) for p in [train_path, valid_path, test_path, transformer_path]):
        print("Pre-prepared splits or transformer missing; running data_prep.py...")
        prepare_data(output_dir=data_dir, model_save_dir=save_dir_abs)

    print(f"Loading prepared splits from: '{os.path.dirname(os.path.dirname(train_path))}'...")
    (train_df, valid_df, test_df), transformer = load_prepared_data(
        data_dir=data_dir, transformer_path=transformer_path
    )

    print(
        f"3-Class Target Split (Hit>={HIT_APPROVAL_THRESHOLD:.0%} | Mixed {FLOP_APPROVAL_THRESHOLD:.0%}-{HIT_APPROVAL_THRESHOLD:.0%} | Flop<{FLOP_APPROVAL_THRESHOLD:.0%}): "
        f"Train {len(train_df):,} | Valid {len(valid_df):,} | Test {len(test_df):,}"
    )

    feature_cols, matched_exempt = filter_training_features(transformer.feature_names, exempt_features)
    if matched_exempt:
        print(f"Exempting {len(matched_exempt)} features from training ({len(matched_exempt)} skipped).")

    # Keep numeric-only features (multi-hot tags, TF-IDF/SVD, vibe & metadata numerics — no OOF)
    cat_cols = [c for c in feature_cols if isinstance(train_df[c].dtype, pd.CategoricalDtype)]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    print(
        f"Numeric-Only 3-Class XGBoost Features: {len(num_cols)} active "
        f"(excluded {len(cat_cols)} raw categoricals: {cat_cols})"
    )

    X_train = _sanitize_numeric_df(train_df, num_cols)
    y_train = train_df["is_hit"].astype(int).map(IS_HIT_TO_XGB_TARGET).values
    X_val = _sanitize_numeric_df(valid_df, num_cols)
    y_val = valid_df["is_hit"].astype(int).map(IS_HIT_TO_XGB_TARGET).values
    X_test = _sanitize_numeric_df(test_df, num_cols)
    y_test = test_df["is_hit"].astype(int).map(IS_HIT_TO_XGB_TARGET).values

    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        tree_method="hist",
        n_estimators=n_estimators,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=5.0,
        reg_alpha=0.5,
        min_child_weight=10,
        random_state=seed,
        eval_metric="mlogloss",
        early_stopping_rounds=early_stopping_rounds,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    best_iter = int(getattr(model, "best_iteration", n_estimators) or n_estimators)
    probs_val = model.predict_proba(X_val)
    val_metrics = _evaluate_multiclass(y_val, probs_val)
    print(
        f"Validation Results (best_iter={best_iter}) -> "
        f"Acc={val_metrics['accuracy']:.4f} | BalAcc={val_metrics['balanced_accuracy']:.4f} | "
        f"MacroF1={val_metrics['f1_score']:.4f} | ROC-AUC(OvR)={val_metrics['roc_auc']:.4f} | "
        f"LogLoss={val_metrics['log_loss']:.4f}"
    )

    probs_test = model.predict_proba(X_test)
    y_pred_test = np.argmax(probs_test, axis=1)
    test_metrics = _evaluate_multiclass(y_test, probs_test)

    n_pred_hit = int((y_pred_test == 2).sum())
    n_pred_mixed = int((y_pred_test == 1).sum())
    n_pred_flop = int((y_pred_test == 0).sum())

    print("\n================ Holdout Test Set Evaluation ================")
    print("Model Architecture: XGBoost (Numeric 3-Class)")
    print(
        f"3-Class Test -> Acc={test_metrics['accuracy']:.4f} | BalAcc={test_metrics['balanced_accuracy']:.4f} | "
        f"MacroF1={test_metrics['f1_score']:.4f} | WeightedF1={test_metrics['weighted_f1']:.4f} | "
        f"ROC-AUC(OvR)={test_metrics['roc_auc']:.4f} | LogLoss={test_metrics['log_loss']:.4f}"
    )
    print(
        f"Predicted Distribution ({len(y_test):,} test games): "
        f"Hit={n_pred_hit:,} ({n_pred_hit/len(y_test):.1%}) | "
        f"Mixed={n_pred_mixed:,} ({n_pred_mixed/len(y_test):.1%}) | "
        f"Flop={n_pred_flop:,} ({n_pred_flop/len(y_test):.1%})"
    )
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_test, target_names=["Flop (0)", "Mixed (-1)", "Hit (1)"]))
    print("Confusion Matrix (rows=true [Flop, Mixed, Hit], cols=pred):")
    print(confusion_matrix(y_test, y_pred_test))
    print(f"Elapsed training time: {time.time() - t_start:.2f}s")
    print("=============================================================\n")

    imp_series = pd.Series(model.feature_importances_, index=num_cols).sort_values(ascending=False)
    print("Top 15 Most Important Features:")
    for rank, (feat, val) in enumerate(imp_series.head(15).items(), 1):
        print(f"  {rank:2d}. {feat:<30} {val:.4f}")

    metrics = {
        "architecture": "XGBoost (Numeric 3-Class)",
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
        "active_features_count": len(num_cols),
        "exempt_features": matched_exempt,
    }

    os.makedirs(save_dir_abs, exist_ok=True)
    model_artifact_path = os.path.join(save_dir_abs, "xgboost_hit_predictor.pkl")
    artifact = {
        "model": model,
        "transformer": transformer,
        "transformer_state": transformer.to_dict(),
        "training_features": num_cols,
        "feature_names": num_cols,
        "exempt_features": matched_exempt,
        "cat_cols": [],
        "cat_categories": transformer.cat_categories,
        "class_mapping": XGB_TARGET_TO_IS_HIT,
        "metrics": metrics,
    }
    with open(model_artifact_path, "wb") as f:
        pickle.dump(artifact, f)

    print(f"\nSaved 3-class XGBoost numeric model artifact to: {model_artifact_path}")
    return model, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Regularized Numeric 3-Class XGBoost Steam Hit Classifier")
    parser.add_argument("--data-dir", default="cleaned_data", help="Directory with prepared splits")
    parser.add_argument("--model-save-dir", default="saved_models/ml_models", help="Model artifact destination")
    parser.add_argument("--early-stopping-rounds", type=int, default=40)
    parser.add_argument("--n-estimators", type=int, default=1200)
    parser.add_argument(
        "--exempt-features", nargs="*", default=None,
        help="List or space/comma-separated features to exclude from training (supports wildcards, e.g. 'tag_*')",
    )
    args = parser.parse_args()

    exempt_list = []
    if args.exempt_features:
        for item in args.exempt_features:
            for sub in item.split(","):
                if sub.strip():
                    exempt_list.append(sub.strip())

    train_xgboost(
        data_dir=args.data_dir,
        model_save_dir=args.model_save_dir,
        early_stopping_rounds=args.early_stopping_rounds,
        n_estimators=args.n_estimators,
        exempt_features=exempt_list if exempt_list else None,
    )
