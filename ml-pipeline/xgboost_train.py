#!/usr/bin/env python3
"""
Phase 2 Model Training — Regularized Numeric XGBoost Classifier.

Trains a single regularized XGBoost (`tree_method="hist"`) binary contrast classifier
on strictly numeric, multi-hot, OOF target-encoded, and TF-IDF/SVD features
(using >= 80% Hit vs < 60% Flop labels, excluding Borderline -1 rows), evaluates
binary contrast and 3-tier confidence metrics on the holdout test split, and
persists the fitted XGBClassifier + feature transformer to:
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
    CONFIDENCE_HIT_THRESHOLD,
    CONFIDENCE_FLOP_THRESHOLD,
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


def _evaluate_probs(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.50) -> Dict[str, float]:
    """Computes standard binary classification & calibration metrics at a probability cutoff."""
    preds = (probs >= threshold).astype(int)
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1_score": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, clipped)),
        "log_loss": float(log_loss(y_true, clipped)),
    }


def _evaluate_3tier_confidence(
    y_true: np.ndarray,
    probs: np.ndarray,
    hit_th: float = CONFIDENCE_HIT_THRESHOLD,
    flop_th: float = CONFIDENCE_FLOP_THRESHOLD,
) -> Dict[str, Any]:
    """Evaluates 3-tier selective confidence accuracy (deciding p >= hit_th or p <= flop_th)."""
    decided_mask = (probs >= hit_th) | (probs <= flop_th)
    borderline_count = int((~decided_mask).sum())
    if int(decided_mask.sum()) == 0:
        return {
            "accuracy": 0.0,
            "balanced_accuracy": 0.0,
            "f1_score": 0.0,
            "coverage": 0.0,
            "decided_count": 0,
            "borderline_count": borderline_count,
            "total_count": int(len(y_true)),
        }
    y_dec = y_true[decided_mask]
    p_dec = probs[decided_mask]
    preds_dec = (p_dec >= hit_th).astype(int)
    return {
        "accuracy": float(accuracy_score(y_dec, preds_dec)),
        "balanced_accuracy": float(balanced_accuracy_score(y_dec, preds_dec)),
        "f1_score": float(f1_score(y_dec, preds_dec, zero_division=0)),
        "coverage": float(decided_mask.mean()),
        "decided_count": int(decided_mask.sum()),
        "borderline_count": borderline_count,
        "total_count": int(len(y_true)),
    }


def _find_val_threshold(y_val: np.ndarray, probs_val: np.ndarray) -> float:
    """Tunes decision threshold on validation split balancing Hit & Flop accuracy."""
    best_th = 0.50
    best_score = -1.0
    for th in np.linspace(0.45, 0.55, 21):
        preds = (probs_val >= th).astype(int)
        acc = accuracy_score(y_val, preds)
        rec_pos = recall_score(y_val, preds, pos_label=1, zero_division=0)
        rec_neg = recall_score(y_val, preds, pos_label=0, zero_division=0)
        bal_acc = 0.5 * (rec_pos + rec_neg)
        score = 0.7 * acc + 0.3 * bal_acc
        if score > best_score:
            best_score = score
            best_th = float(th)
    return round(best_th, 3)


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
    Loads pre-prepared splits from cleaned_data/, trains a regularized numeric-only
    XGBClassifier on Clear Hit (1) vs Clear Flop (0) labels, evaluates binary contrast
    and 3-tier confidence performance, and persists to xgboost_hit_predictor.pkl.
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
    (train_all_df, valid_all_df, test_all_df), transformer = load_prepared_data(
        data_dir=data_dir, transformer_path=transformer_path
    )

    # Filter out Borderline (-1) gray-zone rows for clean binary contrast training & evaluation
    train_df = train_all_df[train_all_df["is_hit"].isin([0, 1])].reset_index(drop=True)
    valid_df = valid_all_df[valid_all_df["is_hit"].isin([0, 1])].reset_index(drop=True)
    test_df = test_all_df[test_all_df["is_hit"].isin([0, 1])].reset_index(drop=True)
    print(
        f"Gray-Zone Contrast Filter (Hit>={HIT_APPROVAL_THRESHOLD:.0%} vs Flop<{FLOP_APPROVAL_THRESHOLD:.0%}): "
        f"Train {len(train_df):,}/{len(train_all_df):,} | "
        f"Valid {len(valid_df):,}/{len(valid_all_df):,} | "
        f"Test {len(test_df):,}/{len(test_all_df):,}"
    )

    feature_cols, matched_exempt = filter_training_features(transformer.feature_names, exempt_features)
    if matched_exempt:
        print(f"Exempting {len(matched_exempt)} features from training ({len(matched_exempt)} skipped).")

    # Keep numeric-only features (OOF encodings, TF-IDF/SVD, multi-hot tags, vibe & metadata numerics)
    cat_cols = [c for c in feature_cols if isinstance(train_df[c].dtype, pd.CategoricalDtype)]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    print(
        f"Numeric-Only XGBoost Features: {len(num_cols)} active "
        f"(excluded {len(cat_cols)} raw categoricals: {cat_cols})"
    )

    X_train = _sanitize_numeric_df(train_df, num_cols)
    y_train = train_df["is_hit"].values.astype(int)
    X_val = _sanitize_numeric_df(valid_df, num_cols)
    y_val = valid_df["is_hit"].values.astype(int)
    X_test = _sanitize_numeric_df(test_df, num_cols)
    y_test = test_df["is_hit"].values.astype(int)

    model = xgb.XGBClassifier(
        tree_method="hist",
        n_estimators=n_estimators,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=5.0,
        reg_alpha=0.5,
        min_child_weight=10,
        random_state=seed,
        eval_metric="logloss",
        early_stopping_rounds=early_stopping_rounds,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    best_iter = int(getattr(model, "best_iteration", n_estimators) or n_estimators)
    probs_val = model.predict_proba(X_val)[:, 1]
    sel_th = _find_val_threshold(y_val, probs_val)
    val_at_tuned = _evaluate_probs(y_val, probs_val, threshold=sel_th)
    tier3_val = _evaluate_3tier_confidence(
        y_val, probs_val, hit_th=CONFIDENCE_HIT_THRESHOLD, flop_th=CONFIDENCE_FLOP_THRESHOLD
    )
    print(
        f"Validation Results (best_iter={best_iter}, tuned_th={sel_th:.3f}) -> "
        f"Contrast Acc={val_at_tuned['accuracy']:.4f} | ROC-AUC={val_at_tuned['roc_auc']:.4f} | "
        f"LogLoss={val_at_tuned['log_loss']:.4f} | "
        f"3-Tier Acc={tier3_val['accuracy']:.4f} @ {tier3_val['coverage']:.1%} cov"
    )

    # Holdout test evaluation
    p_pred_final = model.predict_proba(X_test)[:, 1]
    y_pred_final = (p_pred_final >= sel_th).astype(int)
    final_at_tuned = _evaluate_probs(y_test, p_pred_final, threshold=sel_th)
    final_at_050 = _evaluate_probs(y_test, p_pred_final, threshold=0.50)
    tier3_test = _evaluate_3tier_confidence(
        y_test, p_pred_final, hit_th=CONFIDENCE_HIT_THRESHOLD, flop_th=CONFIDENCE_FLOP_THRESHOLD
    )

    # Evaluate 3-tier routing distribution across ALL test games (including gray-zone -1)
    X_all_test = _sanitize_numeric_df(test_all_df, num_cols)
    p_all_test = model.predict_proba(X_all_test)[:, 1]
    n_route_hit = int((p_all_test >= CONFIDENCE_HIT_THRESHOLD).sum())
    n_route_flop = int((p_all_test <= CONFIDENCE_FLOP_THRESHOLD).sum())
    n_route_border = int(len(p_all_test) - n_route_hit - n_route_flop)

    print("\n================ Holdout Test Set Evaluation ================")
    print("Model Architecture: XGBoost (Numeric)")
    print(
        f"Contrast Test @ 0.50  -> Acc={final_at_050['accuracy']:.4f} | BalAcc={final_at_050['balanced_accuracy']:.4f} | "
        f"F1={final_at_050['f1_score']:.4f} | ROC-AUC={final_at_050['roc_auc']:.4f} | LogLoss={final_at_050['log_loss']:.4f}"
    )
    print(
        f"Contrast Test @ {sel_th:.3f} -> Acc={final_at_tuned['accuracy']:.4f} | BalAcc={final_at_tuned['balanced_accuracy']:.4f} | "
        f"F1={final_at_tuned['f1_score']:.4f} | ROC-AUC={final_at_tuned['roc_auc']:.4f} | LogLoss={final_at_tuned['log_loss']:.4f}"
    )
    print(
        f"3-Tier Confident Band (p>={CONFIDENCE_HIT_THRESHOLD:.2f} or p<={CONFIDENCE_FLOP_THRESHOLD:.2f}) -> "
        f"Acc={tier3_test['accuracy']:.4f} | BalAcc={tier3_test['balanced_accuracy']:.4f} | "
        f"F1={tier3_test['f1_score']:.4f} | Coverage={tier3_test['coverage']:.1%} "
        f"({tier3_test['decided_count']}/{tier3_test['total_count']})"
    )
    print(
        f"Full-Catalog Routing ({len(p_all_test):,} test games): "
        f"Hit={n_route_hit:,} ({n_route_hit/len(p_all_test):.1%}) | "
        f"Borderline={n_route_border:,} ({n_route_border/len(p_all_test):.1%}) | "
        f"Flop={n_route_flop:,} ({n_route_flop/len(p_all_test):.1%})"
    )
    print("\nClassification Report (@ tuned threshold):")
    print(classification_report(y_test, y_pred_final, target_names=["Flop (0)", "Hit (1)"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_final))
    print(f"Elapsed training time: {time.time() - t_start:.2f}s")
    print("=============================================================\n")

    imp_series = pd.Series(model.feature_importances_, index=num_cols).sort_values(ascending=False)
    print("Top 15 Most Important Features:")
    for rank, (feat, val) in enumerate(imp_series.head(15).items(), 1):
        print(f"  {rank:2d}. {feat:<30} {val:.4f}")

    metrics = {
        "architecture": "XGBoost (Numeric)",
        "accuracy": tier3_test["accuracy"],
        "balanced_accuracy": tier3_test["balanced_accuracy"],
        "contrast_accuracy": final_at_tuned["accuracy"],
        "contrast_balanced_accuracy": final_at_tuned["balanced_accuracy"],
        "precision": final_at_tuned["precision"],
        "recall": final_at_tuned["recall"],
        "f1_score": final_at_tuned["f1_score"],
        "roc_auc": final_at_tuned["roc_auc"],
        "log_loss": final_at_tuned["log_loss"],
        "accuracy_at_050": final_at_050["accuracy"],
        "f1_at_050": final_at_050["f1_score"],
        "decision_threshold": sel_th,
        "confidence_hit_threshold": CONFIDENCE_HIT_THRESHOLD,
        "confidence_flop_threshold": CONFIDENCE_FLOP_THRESHOLD,
        "hit_approval_threshold": HIT_APPROVAL_THRESHOLD,
        "flop_approval_threshold": FLOP_APPROVAL_THRESHOLD,
        "selective_coverage": tier3_test["coverage"],
        "selective_f1": tier3_test["f1_score"],
        "best_iteration": best_iter,
        "best_val_logloss": float(val_at_tuned["log_loss"]),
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
        "metrics": metrics,
    }
    with open(model_artifact_path, "wb") as f:
        pickle.dump(artifact, f)

    print(f"\nSaved XGBoost numeric model artifact to: {model_artifact_path}")
    return model, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Regularized Numeric XGBoost Steam Hit Classifier")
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
