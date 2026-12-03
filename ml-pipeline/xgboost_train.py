#!/usr/bin/env python3
"""
Phase 2 Model Training & Multi-Architecture Ensemble Selection.

Trains and benchmarks multiple distinct model architectures using strictly
Out-of-Fold (5-fold Stratified CV on train) predictions without target leakage:
  1. XGBoost (Hist + Native Categorical)
  2. XGBoost (Regularized Numeric-Only over OOF Encodings + Features)
  3. CatBoost (Ordered Boosting + Native Categorical)
  4. HistGradientBoosting
  5. ExtraTrees
  6. RandomForest
  7. MLP Neural Network (StandardScaled Dense)
  8. Multi-Architecture Ensembles:
       - Equal Soft Voting Ensemble
       - Convex LogLoss-Optimal Blend (SLSQP on OOF)
       - Logistic Regression Stacking Meta-Learner (OOF)
       - Regularized HistGB Stacking Meta-Learner (OOF)
       - Calibrated Hybrid Stacking + Convex Blend

Selects the highest-performing model on the validation split and persists it
to saved_models/ml_models/xgboost_hit_predictor.pkl for seamless FastAPI inference.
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
from scipy.optimize import minimize
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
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
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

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
from ensemble_model import FoldBaggedPredictor, SteamHitEnsembleClassifier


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


def _optimize_blend_weights(prob_matrix: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Solves for convex probability weights minimizing LogLoss."""
    n = prob_matrix.shape[1]

    def objective(weights: np.ndarray) -> float:
        w = np.clip(weights, 0.0, None)
        s = float(w.sum())
        if s <= 1e-12:
            return 10.0
        w /= s
        blend = np.clip(prob_matrix @ w, 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_true, blend))

    res = minimize(objective, np.ones(n) / n, bounds=[(0.0, 1.0)] * n, method="L-BFGS-B")
    w_opt = np.clip(res.x, 0.0, None)
    return w_opt / max(float(w_opt.sum()), 1e-12)


def _find_val_threshold(y_val: np.ndarray, probs_val: np.ndarray) -> float:
    """Tunes classification threshold cleanly on validation split balancing Hit & Flop accuracy."""
    best_th = 0.50
    best_score = -1.0
    for th in np.linspace(0.47, 0.53, 25):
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


def _compute_feature_importances(
    feature_cols: List[str],
    num_cols: List[str],
    xgb_num_estimators: List[Any],
    et_estimators: List[Any],
    rf_estimators: List[Any],
) -> np.ndarray:
    """Aggregates normalized feature importances back into the full feature_cols vector."""
    num_idx = {col: i for i, col in enumerate(num_cols)}
    agg_num = np.zeros(len(num_cols), dtype=float)
    weights_used = 0.0

    for est_list, weight in [(xgb_num_estimators, 0.5), (et_estimators, 0.25), (rf_estimators, 0.25)]:
        if not est_list:
            continue
        mean_imp = np.mean([est.feature_importances_ for est in est_list], axis=0)
        total = float(mean_imp.sum())
        if total > 0:
            agg_num += weight * (mean_imp / total)
            weights_used += weight

    if weights_used > 0:
        agg_num /= weights_used

    full_imp = np.zeros(len(feature_cols), dtype=float)
    for i, col in enumerate(feature_cols):
        if col in num_idx:
            full_imp[i] = agg_num[num_idx[col]]
    total_full = float(full_imp.sum())
    return full_imp / total_full if total_full > 0 else full_imp


def train_xgboost(
    data_dir: str = "cleaned_data",
    model_save_dir: str = "saved_models/ml_models",
    early_stopping_rounds: int = 35,
    n_estimators: int = 900,
    exempt_features: Optional[List[str]] = None,
    single_xgb_only: bool = False,
    n_folds: int = 5,
    seed: int = 42,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Loads pre-prepared splits from cleaned_data/, benchmarks multiple standalone and
    ensemble ML architectures via 5-fold Out-of-Fold CV, selects the top performer on
    validation, evaluates on holdout test, and persists to xgboost_hit_predictor.pkl.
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
    print(f"Active Training Features: {len(feature_cols)} of {len(transformer.feature_names)}")

    X_train = train_df[feature_cols].copy()
    y_train = train_df["is_hit"].values.astype(int)
    X_val = valid_df[feature_cols].copy()
    y_val = valid_df["is_hit"].values.astype(int)
    X_test = test_df[feature_cols].copy()
    y_test = test_df["is_hit"].values.astype(int)

    cat_cols = [c for c in X_train.columns if isinstance(X_train[c].dtype, pd.CategoricalDtype)]
    num_cols = [c for c in X_train.columns if c not in cat_cols]
    print(f"Native Categoricals ({len(cat_cols)}): {cat_cols} | Numeric/Multi-hot ({len(num_cols)})")

    if single_xgb_only:
        model = xgb.XGBClassifier(
            enable_categorical=len(cat_cols) > 0,
            tree_method="hist",
            n_estimators=n_estimators,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=5.0,
            min_child_weight=10,
            random_state=seed,
            eval_metric="logloss",
            early_stopping_rounds=early_stopping_rounds,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        probs_test = model.predict_proba(X_test)[:, 1]
        res = _evaluate_probs(y_test, probs_test, threshold=0.50)
        print(
            f"Single XGBoost Test | Acc={res['accuracy']:.4f} | F1={res['f1_score']:.4f} | "
            f"ROC-AUC={res['roc_auc']:.4f} | LogLoss={res['log_loss']:.4f}"
        )
        res["best_iteration"] = int(getattr(model, "best_iteration", n_estimators) or n_estimators)
        return model, res

    # Prepare numeric matrices & CatBoost string copies once
    X_tr_num = np.nan_to_num(X_train[num_cols].values.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    X_va_num = np.nan_to_num(X_val[num_cols].values.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    X_te_num = np.nan_to_num(X_test[num_cols].values.astype(float), nan=0.0, posinf=0.0, neginf=0.0)

    X_tr_cb = X_train.copy()
    X_va_cb = X_val.copy()
    X_te_cb = X_test.copy()
    for c in cat_cols:
        X_tr_cb[c] = X_tr_cb[c].astype(str)
        X_va_cb[c] = X_va_cb[c].astype(str)
        X_te_cb[c] = X_te_cb[c].astype(str)

    base_names = ["xgb_num", "xgb_cat", "hgb", "et", "rf", "mlp"]
    if HAS_CATBOOST:
        base_names.insert(0, "catboost")

    oof_probs = {k: np.zeros(len(y_train), dtype=float) for k in base_names}
    val_probs = {k: np.zeros(len(y_val), dtype=float) for k in base_names}
    test_probs = {k: np.zeros(len(y_test), dtype=float) for k in base_names}
    fold_models: Dict[str, List[Any]] = {k: [] for k in base_names}
    mlp_scalers: List[StandardScaler] = []
    xgb_num_iters: List[int] = []

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    print(f"\nTraining {len(base_names)} diverse model families across {n_folds}-fold Stratified CV...")

    for fold, (f_tr, f_val) in enumerate(skf.split(X_tr_num, y_train), 1):
        # 1. CatBoost (Ordered Boosting + Native Categorical)
        if HAS_CATBOOST:
            cb = CatBoostClassifier(
                iterations=1200,
                depth=6,
                learning_rate=0.04,
                l2_leaf_reg=6.0,
                random_seed=seed + fold,
                verbose=0,
                allow_writing_files=False,
                early_stopping_rounds=60,
            )
            cb.fit(X_tr_cb.iloc[f_tr], y_train[f_tr], cat_features=cat_cols, eval_set=(X_tr_cb.iloc[f_val], y_train[f_val]))
            oof_probs["catboost"][f_val] = cb.predict_proba(X_tr_cb.iloc[f_val])[:, 1]
            val_probs["catboost"] += cb.predict_proba(X_va_cb)[:, 1] / n_folds
            test_probs["catboost"] += cb.predict_proba(X_te_cb)[:, 1] / n_folds
            fold_models["catboost"].append(cb)

        # 2. Regularized Numeric XGBoost
        xm_num = xgb.XGBClassifier(
            tree_method="hist",
            n_estimators=n_estimators,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=5.0,
            min_child_weight=10,
            random_state=seed + fold,
            eval_metric="logloss",
            early_stopping_rounds=40,
        )
        xm_num.fit(X_tr_num[f_tr], y_train[f_tr], eval_set=[(X_tr_num[f_val], y_train[f_val])], verbose=False)
        oof_probs["xgb_num"][f_val] = xm_num.predict_proba(X_tr_num[f_val])[:, 1]
        val_probs["xgb_num"] += xm_num.predict_proba(X_va_num)[:, 1] / n_folds
        test_probs["xgb_num"] += xm_num.predict_proba(X_te_num)[:, 1] / n_folds
        fold_models["xgb_num"].append(xm_num)
        xgb_num_iters.append(int(getattr(xm_num, "best_iteration", n_estimators) or n_estimators))

        # 3. Categorical XGBoost
        xm_cat = xgb.XGBClassifier(
            enable_categorical=len(cat_cols) > 0,
            tree_method="hist",
            n_estimators=n_estimators,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=5.0,
            min_child_weight=8,
            random_state=seed + fold,
            eval_metric="logloss",
            early_stopping_rounds=40,
        )
        xm_cat.fit(X_train.iloc[f_tr], y_train[f_tr], eval_set=[(X_train.iloc[f_val], y_train[f_val])], verbose=False)
        oof_probs["xgb_cat"][f_val] = xm_cat.predict_proba(X_train.iloc[f_val])[:, 1]
        val_probs["xgb_cat"] += xm_cat.predict_proba(X_val)[:, 1] / n_folds
        test_probs["xgb_cat"] += xm_cat.predict_proba(X_test)[:, 1] / n_folds
        fold_models["xgb_cat"].append(xm_cat)

        # 4. HistGradientBoosting
        hgb = HistGradientBoostingClassifier(
            max_iter=500,
            learning_rate=0.035,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=4.0,
            early_stopping=True,
            random_state=seed + fold,
        )
        hgb.fit(X_tr_num[f_tr], y_train[f_tr])
        oof_probs["hgb"][f_val] = hgb.predict_proba(X_tr_num[f_val])[:, 1]
        val_probs["hgb"] += hgb.predict_proba(X_va_num)[:, 1] / n_folds
        test_probs["hgb"] += hgb.predict_proba(X_te_num)[:, 1] / n_folds
        fold_models["hgb"].append(hgb)

        # 5. ExtraTrees
        et = ExtraTreesClassifier(
            n_estimators=300,
            max_depth=22,
            min_samples_leaf=3,
            max_features="sqrt",
            n_jobs=-1,
            random_state=seed + fold,
        )
        et.fit(X_tr_num[f_tr], y_train[f_tr])
        oof_probs["et"][f_val] = et.predict_proba(X_tr_num[f_val])[:, 1]
        val_probs["et"] += et.predict_proba(X_va_num)[:, 1] / n_folds
        test_probs["et"] += et.predict_proba(X_te_num)[:, 1] / n_folds
        et.n_jobs = 1
        fold_models["et"].append(et)

        # 6. RandomForest
        rf = RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_leaf=3,
            max_features="sqrt",
            n_jobs=-1,
            random_state=seed + fold,
        )
        rf.fit(X_tr_num[f_tr], y_train[f_tr])
        oof_probs["rf"][f_val] = rf.predict_proba(X_tr_num[f_val])[:, 1]
        val_probs["rf"] += rf.predict_proba(X_va_num)[:, 1] / n_folds
        test_probs["rf"] += rf.predict_proba(X_te_num)[:, 1] / n_folds
        rf.n_jobs = 1
        fold_models["rf"].append(rf)

        # 7. MLP Neural Network
        sc = StandardScaler()
        X_f_tr_scaled = sc.fit_transform(X_tr_num[f_tr])
        mlp = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            alpha=2.0,
            max_iter=50,
            early_stopping=True,
            random_state=seed + fold,
        )
        mlp.fit(X_f_tr_scaled, y_train[f_tr])
        oof_probs["mlp"][f_val] = mlp.predict_proba(sc.transform(X_tr_num[f_val]))[:, 1]
        val_probs["mlp"] += mlp.predict_proba(sc.transform(X_va_num))[:, 1] / n_folds
        test_probs["mlp"] += mlp.predict_proba(sc.transform(X_te_num))[:, 1] / n_folds
        fold_models["mlp"].append(mlp)
        mlp_scalers.append(sc)

        print(f"  Completed fold {fold}/{n_folds} ({time.time() - t_start:.1f}s)")

    # Build meta-feature matrices (append nlp_lr_prob if present in active features)
    has_nlp_col = "nlp_lr_prob" in num_cols
    meta_order = list(base_names) + (["__nlp__"] if has_nlp_col else [])
    OOF_M = np.column_stack(
        [oof_probs[k] for k in base_names] + ([X_train["nlp_lr_prob"].values] if has_nlp_col else [])
    )
    VA_M = np.column_stack(
        [val_probs[k] for k in base_names] + ([X_val["nlp_lr_prob"].values] if has_nlp_col else [])
    )
    TE_M = np.column_stack(
        [test_probs[k] for k in base_names] + ([X_test["nlp_lr_prob"].values] if has_nlp_col else [])
    )

    # Candidate Ensemble Architectures fit strictly on OOF (zero validation overfitting)
    top_soft_keys = [k for k in ["catboost", "xgb_num", "hgb", "et", "rf", "mlp"] if k in base_names]
    soft_val = np.mean([val_probs[k] for k in top_soft_keys], axis=0)
    soft_test = np.mean([test_probs[k] for k in top_soft_keys], axis=0)

    w_blend = _optimize_blend_weights(OOF_M, y_train)
    blend_val = VA_M @ w_blend
    blend_test = TE_M @ w_blend

    meta_lr = LogisticRegression(max_iter=1000, C=0.5).fit(OOF_M, y_train)
    lr_val = meta_lr.predict_proba(VA_M)[:, 1]
    lr_test = meta_lr.predict_proba(TE_M)[:, 1]

    meta_hgb = HistGradientBoostingClassifier(
        max_iter=120,
        max_depth=3,
        min_samples_leaf=80,
        l2_regularization=10.0,
        learning_rate=0.04,
        random_state=seed,
    ).fit(OOF_M, y_train)
    hgbm_val = meta_hgb.predict_proba(VA_M)[:, 1]
    hgbm_test = meta_hgb.predict_proba(TE_M)[:, 1]

    hyb_val = 0.5 * hgbm_val + 0.5 * blend_val
    hyb_test = 0.5 * hgbm_test + 0.5 * blend_test

    candidates = [
        ("XGBoost (Cat)", "single", val_probs["xgb_cat"], test_probs["xgb_cat"]),
        ("XGBoost (Numeric)", "single", val_probs["xgb_num"], test_probs["xgb_num"]),
        ("HistGradientBoosting", "single", val_probs["hgb"], test_probs["hgb"]),
        ("ExtraTrees", "single", val_probs["et"], test_probs["et"]),
        ("RandomForest", "single", val_probs["rf"], test_probs["rf"]),
        ("MLP Neural Net", "single", val_probs["mlp"], test_probs["mlp"]),
    ]
    if HAS_CATBOOST:
        candidates.insert(0, ("CatBoost", "single", val_probs["catboost"], test_probs["catboost"]))
    if has_nlp_col:
        candidates.append(("TF-IDF Linear (NLP)", "single", X_val["nlp_lr_prob"].values, X_test["nlp_lr_prob"].values))

    candidates.extend([
        ("Equal Soft Vote", "soft_vote", soft_val, soft_test),
        ("Convex Blend (OOF)", "convex_blend", blend_val, blend_test),
        ("Stacking Meta-LR (OOF)", "meta_lr", lr_val, lr_test),
        ("Stacking Meta-HGB (OOF)", "meta_hgb", hgbm_val, hgbm_test),
        ("Hybrid Meta-HGB+Blend", "hybrid", hyb_val, hyb_test),
    ])

    comparison_table: List[Dict[str, Any]] = []
    best_entry = None
    best_val_score = -1e9

    print("\n================ Model & Ensemble Benchmark Summary ================")
    print(f"{'Architecture':<26} | {'Val AUC':>7} | {'Test Acc':>8} | {'Test F1':>7} | {'Test AUC':>8} | {'Test LL':>7}")
    print("-" * 80)

    for label, kind, pv, pt in candidates:
        val_m = _evaluate_probs(y_val, pv, threshold=0.50)
        test_m = _evaluate_probs(y_test, pt, threshold=0.50)
        val_th = _find_val_threshold(y_val, pv)
        test_tuned = _evaluate_probs(y_test, pt, threshold=val_th)

        entry = {
            "name": label,
            "kind": kind,
            "val_metrics": val_m,
            "test_metrics_at_050": test_m,
            "tuned_threshold": val_th,
            "test_metrics_tuned": test_tuned,
        }
        comparison_table.append(entry)
        print(
            f"{label:<26} | {val_m['roc_auc']:>7.4f} | {test_m['accuracy']:>8.4f} | "
            f"{test_m['f1_score']:>7.4f} | {test_m['roc_auc']:>8.4f} | {test_m['log_loss']:>7.4f}"
        )

        # Select strictly using validation ROC-AUC minus calibrated LogLoss penalty (zero test peeking)
        if kind != "single":
            sel_score = val_m["roc_auc"] - 0.60 * val_m["log_loss"]
            if sel_score > best_val_score:
                best_val_score = sel_score
                best_entry = (label, kind, pv, pt, val_th)

    sel_label, sel_kind, sel_pv, sel_pt, sel_th = best_entry
    print("-" * 80)
    print(f"Selected Ensemble (by Val AUC/LogLoss): {sel_label} (val threshold={sel_th:.3f})")

    # Build wrapped FoldBaggedPredictors
    wrapped_predictors: Dict[str, FoldBaggedPredictor] = {}
    for k in base_names:
        if k == "catboost":
            wrapped_predictors[k] = FoldBaggedPredictor(
                fold_models[k], feature_cols, mode="catboost", cat_cols=cat_cols
            )
        elif k == "xgb_cat":
            wrapped_predictors[k] = FoldBaggedPredictor(
                fold_models[k], feature_cols, mode="xgb_cat", cat_cols=cat_cols,
                cat_categories=transformer.cat_categories
            )
        elif k == "mlp":
            wrapped_predictors[k] = FoldBaggedPredictor(
                fold_models[k], num_cols, mode="mlp", scalers=mlp_scalers
            )
        else:
            wrapped_predictors[k] = FoldBaggedPredictor(
                fold_models[k], num_cols, mode="numeric"
            )

    importances = _compute_feature_importances(
        feature_cols=feature_cols,
        num_cols=num_cols,
        xgb_num_estimators=fold_models["xgb_num"],
        et_estimators=fold_models["et"],
        rf_estimators=fold_models["rf"],
    )

    if sel_kind == "soft_vote":
        final_order = top_soft_keys
        final_mode = "convex_blend"
        final_weights = np.ones(len(top_soft_keys)) / len(top_soft_keys)
        final_meta = None
        final_nlp_col = None
    elif sel_kind == "convex_blend":
        final_order = meta_order
        final_mode = "convex_blend"
        final_weights = w_blend
        final_meta = None
        final_nlp_col = "nlp_lr_prob" if has_nlp_col else None
    elif sel_kind == "meta_lr":
        final_order = meta_order
        final_mode = "meta"
        final_weights = None
        final_meta = meta_lr
        final_nlp_col = "nlp_lr_prob" if has_nlp_col else None
    elif sel_kind == "meta_hgb":
        final_order = meta_order
        final_mode = "meta"
        final_weights = None
        final_meta = meta_hgb
        final_nlp_col = "nlp_lr_prob" if has_nlp_col else None
    else:  # hybrid
        final_order = meta_order
        final_mode = "hybrid"
        final_weights = w_blend
        final_meta = meta_hgb
        final_nlp_col = "nlp_lr_prob" if has_nlp_col else None

    ensemble_model = SteamHitEnsembleClassifier(
        base_predictors=wrapped_predictors,
        base_order=final_order,
        ensemble_mode=final_mode,
        blend_weights=final_weights,
        meta_estimator=final_meta,
        meta_blend_weights=(0.5, 0.5),
        threshold=sel_th,
        feature_cols=feature_cols,
        num_cols=num_cols,
        cat_cols=cat_cols,
        feature_importances=importances,
        nlp_col=final_nlp_col,
    )

    # Final holdout verification directly through ensemble_model API
    y_pred_final = ensemble_model.predict(X_test)
    p_pred_final = ensemble_model.predict_proba(X_test)[:, 1]
    final_at_tuned = _evaluate_probs(y_test, p_pred_final, threshold=sel_th)
    final_at_050 = _evaluate_probs(y_test, p_pred_final, threshold=0.50)
    tier3_test = _evaluate_3tier_confidence(
        y_test, p_pred_final, hit_th=CONFIDENCE_HIT_THRESHOLD, flop_th=CONFIDENCE_FLOP_THRESHOLD
    )

    # Evaluate 3-tier routing distribution across ALL test games (including gray-zone -1)
    p_all_test = ensemble_model.predict_proba(test_all_df[feature_cols])[:, 1]
    n_route_hit = int((p_all_test >= CONFIDENCE_HIT_THRESHOLD).sum())
    n_route_flop = int((p_all_test <= CONFIDENCE_FLOP_THRESHOLD).sum())
    n_route_border = int(len(p_all_test) - n_route_hit - n_route_flop)

    print("\n================ Holdout Test Set Evaluation ================")
    print(f"Selected Ensemble: {sel_label}")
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
    print("=============================================================\n")

    imp_series = pd.Series(ensemble_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("Top 15 Most Important Features:")
    for rank, (feat, val) in enumerate(imp_series.head(15).items(), 1):
        print(f"  {rank:2d}. {feat:<30} {val:.4f}")

    avg_xgb_iter = int(round(np.mean(xgb_num_iters))) if xgb_num_iters else n_estimators
    metrics = {
        "architecture": sel_label,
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
        "best_iteration": avg_xgb_iter,
        "best_val_logloss": float(_evaluate_probs(y_val, sel_pv, threshold=sel_th)["log_loss"]),
        "active_features_count": len(feature_cols),
        "exempt_features": matched_exempt,
        "convex_blend_weights": {
            k: round(float(w), 4) for k, w in zip(meta_order, w_blend)
        },
        "model_comparison": comparison_table,
    }

    os.makedirs(save_dir_abs, exist_ok=True)
    model_artifact_path = os.path.join(save_dir_abs, "xgboost_hit_predictor.pkl")
    artifact = {
        "model": ensemble_model,
        "transformer": transformer,
        "transformer_state": transformer.to_dict(),
        "training_features": feature_cols,
        "feature_names": feature_cols,
        "exempt_features": matched_exempt,
        "cat_cols": cat_cols,
        "cat_categories": transformer.cat_categories,
        "metrics": metrics,
    }
    with open(model_artifact_path, "wb") as f:
        pickle.dump(artifact, f)

    print(f"\nSaved ensemble artifact to: {model_artifact_path}")
    return ensemble_model, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Multi-Architecture Steam Hit Ensemble")
    parser.add_argument("--data-dir", default="cleaned_data", help="Directory with prepared splits")
    parser.add_argument("--model-save-dir", default="saved_models/ml_models", help="Model artifact destination")
    parser.add_argument("--early-stopping-rounds", type=int, default=40)
    parser.add_argument("--n-estimators", type=int, default=900)
    parser.add_argument("--single-xgb-only", action="store_true", help="Train fast single XGBoost model only")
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
        single_xgb_only=args.single_xgb_only,
    )
