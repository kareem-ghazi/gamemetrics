# ML Pipeline (`ml-pipeline/`)

The ML pipeline transforms raw Steam store attributes into strictly pre-release tabular features and trains a 3-class numeric XGBoost classifier (`Hit`, `Mixed`, `Flop`).

## Modules

- `ml-pipeline/config.py`: Constants for FX conversion (`CURRENCY_TO_USD`), review thresholds (`MIN_REVIEWS_THRESHOLD = 50`, `HIT_APPROVAL_THRESHOLD = 0.80`, `FLOP_APPROVAL_THRESHOLD = 0.60`), target mappings (`IS_HIT_TO_XGB_TARGET`, `XGB_TARGET_TO_IS_HIT`), and vocabulary limits (`TOP_N_TAGS = 250`).
- `ml-pipeline/cleaner.py`: Loads 21 attribute CSVs from `raw_data/dataset_attributes/`, strips HTML into `clean_description`, standardizes delimited tokens (`platforms`, `categories`, `genres`, `steamspy_tags`), drops rows missing `developer`/`publisher`/`name`/`genres`/`platforms`, and converts prices to USD.
- `ml-pipeline/generate_vibe_scores.py`: Leak-free pre-release vibe scorer computing `hype_score`, `story_score`, and `nostalgia_score` (`[1.0, 10.0]`) strictly from `(name, genres, clean_description)` using compiled word-boundary regexes and pitch-craft signals.
- `ml-pipeline/feature_transformer.py`: `SteamFeatureTransformer` fit strictly on the `train` split (`22,248` games), producing **408 numeric features** (`412` model columns including 4 reference categoricals):
  - **Core & Structural Signals:** `price`, `english`, `required_age`, `achievements`, `hype_score`, `story_score`, `nostalgia_score`, `vibe_sum`, `hype_x_story`, `self_published`, `desc_len`, `desc_words`, `title_len`, `n_genres`, `n_cats`, `n_tags`, `n_plats`, `log_price`, `is_free`, `log_achievements`.
  - **Multi-Hot Indicators:** `platform_*`, `genre_*`, `cat_*`, and top-250 `tag_*`.
  - **Unsupervised Text Projections:** Multi-view word/char TF-IDF + `TruncatedSVD` (`svdd_*`, `svdm_*`, 20 components each).
  - **5-Fold 3-Class OOF Target Encodings:** Smoothed posterior probabilities (`oof_*_flop`, `oof_*_mixed`, `oof_*_hit`) for `developer`, `publisher`, `steamspy_tags`, `categories`, and `genres`.
- `ml-pipeline/data_prep.py`: Filters games with `total_reviews >= 50` (**27,810 games**), assigns 3-class `is_hit` (`1` = Hit `>= 80%`, `-1` = Mixed `60%–80%`, `0` = Flop `< 60%`), scales `price` via `MinMaxScaler`, fits `SteamFeatureTransformer`, and exports sorted splits to `cleaned_data/{train,valid,test}/`.
- `ml-pipeline/xgboost_train.py`: Trains `xgb.XGBClassifier(objective="multi:softprob", num_class=3, tree_method="hist", max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0, reg_alpha=0.5, min_child_weight=10, early_stopping_rounds=40)`.

## Holdout Test Results (`2,781` games)

- **Best Iteration:** `1001` (`31.48s`)
- **Accuracy:** `64.55%` | **Balanced Accuracy:** `0.5168` | **Macro F1:** `0.5349`
- **ROC-AUC (OvR Macro):** `0.7692` | **LogLoss:** `0.7772`
- **Saved Artifacts:** `saved_models/ml_models/xgboost_hit_predictor.pkl`, `feature_transformer.pkl`, `price_scaler.pkl`.
