import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
import xgboost as xgb

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
CLEANED_DIR = os.path.join(PARENT_DIR, "cleaned_data")
MODEL_DIR = os.path.join(PARENT_DIR, "saved_models", "ml_models")
for p in [CURRENT_DIR, PARENT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from data_prep import load_prepared_data
from feature_selector import select_top_k_features
from xgboost_train import _sanitize_numeric_df

DEFAULT_THRESHOLD_GRID: List[Tuple[float, float]] = [
    (0.85, 0.50),
    (0.85, 0.55),
    (0.85, 0.60),
    (0.80, 0.50),
    (0.80, 0.55),
    (0.80, 0.60),
    (0.80, 0.65),
    (0.75, 0.55),
    (0.75, 0.60),
    (0.75, 0.65),
]


def _relabel_and_drop_mixed(df: pd.DataFrame, hit_thresh: float, flop_thresh: float) -> Tuple[pd.DataFrame, np.ndarray]:
    labels = np.where(
        df["approval_rate"] >= hit_thresh,
        1,
        np.where(df["approval_rate"] < flop_thresh, 0, -1),
    )
    keep = labels != -1
    return df.loc[keep].copy(), labels[keep].astype(int)


def find_best_thresholds(
    data_dir: str = CLEANED_DIR,
    model_save_dir: str = MODEL_DIR,
    candidates: List[Tuple[float, float]] = DEFAULT_THRESHOLD_GRID,
    min_kept_ratio: float = 0.50,
    seed: int = 42,
) -> Tuple[Tuple[float, float], List[Dict[str, float]]]:
    """Evaluates Hit/Flop approval thresholds, dropping Mixed rows during training/evaluation only."""
    transformer_path = os.path.join(model_save_dir, "feature_transformer.pkl")
    (train_df, valid_df, test_df), transformer = load_prepared_data(
        data_dir=data_dir, transformer_path=transformer_path
    )
    cat_cols = [c for c in transformer.feature_names if isinstance(train_df[c].dtype, pd.CategoricalDtype)]
    num_cols = [c for c in transformer.feature_names if c not in cat_cols]
    total_rows = len(train_df) + len(valid_df) + len(test_df)

    results: List[Dict[str, float]] = []
    for hit_t, flop_t in candidates:
        tr_sub, y_train = _relabel_and_drop_mixed(train_df, hit_t, flop_t)
        va_sub, y_val = _relabel_and_drop_mixed(valid_df, hit_t, flop_t)
        te_sub, y_test = _relabel_and_drop_mixed(test_df, hit_t, flop_t)

        kept_ratio = (len(tr_sub) + len(va_sub) + len(te_sub)) / total_rows
        if kept_ratio < min_kept_ratio:
            continue

        selected_cols, _ = select_top_k_features(tr_sub, y_train, num_cols, seed=seed)
        X_train = _sanitize_numeric_df(tr_sub, selected_cols)
        X_val = _sanitize_numeric_df(va_sub, selected_cols)
        X_test = _sanitize_numeric_df(te_sub, selected_cols)

        n_flop = int((y_train == 0).sum())
        n_hit = int((y_train == 1).sum())
        spw = float(0.5 * (1.0 + n_flop / n_hit))

        model = xgb.XGBClassifier(
            objective="binary:logistic",
            tree_method="hist",
            n_estimators=1500,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.7,
            min_child_weight=10,
            reg_lambda=5.0,
            reg_alpha=0.5,
            scale_pos_weight=spw,
            n_jobs=-1,
            eval_metric="logloss",
            early_stopping_rounds=50,
            random_state=seed,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        probs = model.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        row = {
            "hit_threshold": hit_t,
            "flop_threshold": flop_t,
            "kept_games": len(tr_sub) + len(va_sub) + len(te_sub),
            "kept_pct": round(100.0 * kept_ratio, 1),
            "accuracy": float(accuracy_score(y_test, preds)),
            "always_hit_baseline": float((y_test == 1).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, preds)),
            "roc_auc": float(roc_auc_score(y_test, probs)),
        }
        results.append(row)
        print(
            f"hit={hit_t:.2f} flop={flop_t:.2f} | kept={row['kept_games']:,} ({row['kept_pct']}%) | "
            f"acc={row['accuracy']:.4f} (base={row['always_hit_baseline']:.4f}) | "
            f"bal={row['balanced_accuracy']:.4f} | roc={row['roc_auc']:.4f}"
        )

    best = max(results, key=lambda r: r["accuracy"])
    best_pair = (best["hit_threshold"], best["flop_threshold"])
    print(f"Best Threshold Pair (accuracy={best['accuracy']:.4f}): HIT={best_pair[0]:.2f}, FLOP={best_pair[1]:.2f}")
    return best_pair, results


if __name__ == "__main__":
    find_best_thresholds()
