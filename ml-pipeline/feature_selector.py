from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
import xgboost as xgb

CORE_FEATURES = [
    "price",
    "english",
    "required_age",
    "achievements",
    "hype_score",
    "story_score",
    "nostalgia_score",
    "platform_windows",
    "platform_mac",
    "platform_linux",
]
SPARSE_PREFIXES = ("genre_", "cat_", "tag_")


def select_top_k_features(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    candidate_cols: List[str],
    min_variance: float = 0.005,
    top_k_sparse: int = 120,
    seed: int = 42,
) -> Tuple[List[str], Dict[str, int]]:
    """Prunes low-variance sparse indicators and ranks top-K tags/genres/categories by XGBoost gain."""
    core = [c for c in CORE_FEATURES if c in candidate_cols]
    sparse = sorted([c for c in candidate_cols if c.startswith(SPARSE_PREFIXES)])

    vt = VarianceThreshold(threshold=min_variance)
    vt.fit(train_df[sparse])
    variance_kept = [col for col, keep in zip(sparse, vt.get_support()) if keep]

    ranker = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        tree_method="hist",
        max_depth=6,
        learning_rate=0.06,
        n_estimators=250,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        random_state=seed,
    )
    ranker.fit(train_df[core + variance_kept], y_train, verbose=False)

    importances = pd.Series(ranker.feature_importances_, index=core + variance_kept)
    ranked_sparse = importances[variance_kept].sort_values(ascending=False).index.tolist()
    selected = core + ranked_sparse[:top_k_sparse]

    summary = {
        "core_features": len(core),
        "sparse_candidates": len(sparse),
        "after_variance_threshold": len(variance_kept),
        "selected_sparse": min(top_k_sparse, len(ranked_sparse)),
        "total_selected": len(selected),
    }
    return selected, summary


if __name__ == "__main__":
    from config import IS_HIT_TO_XGB_TARGET
    from data_prep import load_prepared_data

    (train_df, _, _), transformer = load_prepared_data()
    y_train = train_df["is_hit"].map(IS_HIT_TO_XGB_TARGET).values
    numeric_cols = [c for c in transformer.feature_names if c not in transformer.cat_cols]
    selected, summary = select_top_k_features(train_df, y_train, numeric_cols)
    print("Feature Selection Summary:", summary)
    print("Top 15 Sparse Selected:", selected[summary["core_features"] : summary["core_features"] + 15])
