import re
from collections import Counter
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import MultiLabelBinarizer

from config import (
    MIN_DEV_COUNT, MIN_PUB_COUNT, MIN_GENRE_COUNT,
    MIN_CATEGORY_COUNT, TOP_N_TAGS, parse_delimited_tokens
)


class SteamFeatureTransformer:
    """
    Leak-free feature engineering pipeline for pre-release Steam hit prediction:
    - Multi-label indicators (platforms, genres, categories, top-N tags).
    - Smoothed Bayesian multi-entity target encodings (developer, publisher, tags,
      categories, genres) fit via 5-fold Out-of-Fold CV on train, then full-train lookup.
    - Multi-view word/char TF-IDF Out-of-Fold linear & Naive Bayes probabilities plus
      TruncatedSVD latent text projections on concept + store description text.
    - Structural & vibe interaction signals (no post-launch owners/playtime/review leakage).
    - Frequency-thresholded pd.Categorical encodings for native categorical tree splits.
    """

    ENG_PREFIXES = ("oof_", "nlp_", "svdd_", "svdm_")
    ENG_STATIC_COLS = [
        "vibe_sum", "hype_x_story", "self_published",
        "desc_len", "desc_words", "title_len",
        "n_genres", "n_cats", "n_tags", "n_plats",
        "log_price", "is_free", "log_achievements",
    ]

    def __init__(
        self,
        min_dev_count: int = MIN_DEV_COUNT,
        min_pub_count: int = MIN_PUB_COUNT,
        min_genre_count: int = MIN_GENRE_COUNT,
        min_category_count: int = MIN_CATEGORY_COUNT,
        top_n_tags: int = TOP_N_TAGS,
        n_svd_components: int = 20,
        n_folds: int = 5,
        random_state: int = 42,
    ):
        self.min_dev_count = min_dev_count
        self.min_pub_count = min_pub_count
        self.min_genre_count = min_genre_count
        self.min_category_count = min_category_count
        self.top_n_tags = top_n_tags
        self.n_svd_components = n_svd_components
        self.n_folds = n_folds
        self.random_state = random_state

        self.cat_cols = ["developer", "publisher", "platforms", "primary_genre"]
        self.num_cols = [
            "price", "english", "required_age", "achievements",
            "hype_score", "story_score", "nostalgia_score",
        ]

        self.cat_categories: Dict[str, List[Any]] = {}
        self.dev_counts: Dict[str, int] = {}
        self.pub_counts: Dict[str, int] = {}

        self.selected_genres: List[str] = []
        self.selected_cats: List[str] = []
        self.selected_tags: List[str] = []

        self.genre_mlb: Optional[MultiLabelBinarizer] = None
        self.cat_mlb: Optional[MultiLabelBinarizer] = None
        self.tag_mlb: Optional[MultiLabelBinarizer] = None

        self.genre_cols: List[str] = []
        self.cat_binary_cols: List[str] = []
        self.tag_binary_cols: List[str] = []
        self.engineered_cols: List[str] = []
        self.feature_names: List[str] = []

        # Supervised pre-release encoders (fit strictly on train split)
        self.global_hit_mean: float = 0.55
        self.entity_te_specs: List[Tuple[str, float, bool]] = [
            ("developer", 4.0, True),
            ("publisher", 4.0, True),
            ("tags", 12.0, True),
            ("categories", 12.0, False),
            ("genres", 15.0, False),
        ]
        self.entity_te_maps: Dict[str, Tuple[Dict[str, float], Dict[str, int]]] = {}

        self.vw_full: Optional[TfidfVectorizer] = None
        self.vc_char: Optional[TfidfVectorizer] = None
        self.vd_desc: Optional[TfidfVectorizer] = None
        self.lr_full: Optional[LogisticRegression] = None
        self.nb_full: Optional[ComplementNB] = None
        self.lr_desc: Optional[LogisticRegression] = None
        self.svd_desc: Optional[TruncatedSVD] = None
        self.svd_full: Optional[TruncatedSVD] = None

    @staticmethod
    def _clean_feature_name(prefix: str, token: str) -> str:
        """Standardizes feature column names to lowercase alphanumeric underscores."""
        cleaned = re.sub(r"[^a-z0-9]+", "_", token.strip().lower()).strip("_")
        return f"{prefix}_{cleaned}"

    @staticmethod
    def _tokenize_delimited(series: pd.Series) -> pd.Series:
        return series.apply(parse_delimited_tokens)

    @staticmethod
    def _extract_tags(series: pd.Series) -> pd.Series:
        def parse_tags(val: Any) -> List[str]:
            if not val or pd.isna(val):
                return []
            s = str(val).strip()
            if s.startswith("{") and s.endswith("}"):
                keys = re.findall(r"['\"]([^'\"]+)['\"]\s*:", s)
                if keys:
                    return [k.strip().lower() for k in keys if len(re.findall(r"[a-z0-9]", k)) >= 2]
            return parse_delimited_tokens(s)

        return series.apply(parse_tags)

    @staticmethod
    def _extract_entity_tokens(series: pd.Series, unknown_fallback: str = "unknown") -> List[List[str]]:
        out: List[List[str]] = []
        for val in series.fillna(unknown_fallback):
            toks = parse_delimited_tokens(str(val))
            out.append(toks if toks else [unknown_fallback])
        return out

    @staticmethod
    def _get_description_series(df: pd.DataFrame) -> pd.Series:
        for col in ("clean_description", "short_description", "description"):
            if col in df.columns:
                return df[col].fillna("").astype(str)
        return pd.Series([""] * len(df), index=df.index, dtype=str)

    @staticmethod
    def _build_text_views(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
        name_s = df.get("name", pd.Series([""] * len(df), index=df.index)).fillna("").astype(str)
        dev_s = df.get("developer", pd.Series(["unknown"] * len(df), index=df.index)).fillna("unknown").astype(str)
        pub_s = df.get("publisher", pd.Series(["unknown"] * len(df), index=df.index)).fillna("unknown").astype(str)
        gen_s = df.get("genres", pd.Series([""] * len(df), index=df.index)).fillna("").astype(str).str.replace(";", " ")
        cat_s = df.get("categories", pd.Series([""] * len(df), index=df.index)).fillna("").astype(str).str.replace(";", " ")
        tag_s = df.get("steamspy_tags", pd.Series([""] * len(df), index=df.index)).fillna("").astype(str).str.replace(";", " ")
        desc_s = SteamFeatureTransformer._get_description_series(df)

        studio_full = (
            name_s + " | dev " + dev_s + " | pub " + pub_s +
            " | genres " + gen_s + " | cats " + cat_s + " | tags " + tag_s + " | " + desc_s
        )
        desc_only = name_s + " | " + gen_s + " | " + desc_s
        char_id = name_s + " " + dev_s + " " + pub_s + " " + tag_s
        return studio_full, desc_only, char_id

    def _fit_and_oof_entity_te(
        self,
        tokens_list: List[List[str]],
        y: np.ndarray,
        splits: List[Tuple[np.ndarray, np.ndarray]],
        smooth: float,
    ) -> Tuple[Dict[str, float], Dict[str, int], np.ndarray, np.ndarray, np.ndarray]:
        """Computes fold-isolated OOF Bayesian target encodings plus full-train lookup map."""
        oof_mean = np.full(len(y), self.global_hit_mean, dtype=float)
        oof_max = np.full(len(y), self.global_hit_mean, dtype=float)
        oof_cnt = np.zeros(len(y), dtype=float)

        for f_tr, f_val in splits:
            s_sum: Counter = Counter()
            s_cnt: Counter = Counter()
            for idx in f_tr:
                lbl = float(y[idx])
                for tok in tokens_list[idx]:
                    s_sum[tok] += lbl
                    s_cnt[tok] += 1
            enc = {
                k: (s_sum[k] + smooth * self.global_hit_mean) / (s_cnt[k] + smooth)
                for k in s_cnt
            }
            for idx in f_val:
                toks = tokens_list[idx]
                vals = [enc.get(t, self.global_hit_mean) for t in toks]
                oof_mean[idx] = float(np.mean(vals))
                oof_max[idx] = float(np.max(vals))
                oof_cnt[idx] = float(np.max([s_cnt.get(t, 0) for t in toks]))

        full_sum: Counter = Counter()
        full_cnt: Counter = Counter()
        for toks, lbl in zip(tokens_list, y):
            lbl_f = float(lbl)
            for tok in toks:
                full_sum[tok] += lbl_f
                full_cnt[tok] += 1
        full_enc = {
            k: (full_sum[k] + smooth * self.global_hit_mean) / (full_cnt[k] + smooth)
            for k in full_cnt
        }
        return full_enc, dict(full_cnt), oof_mean, oof_max, np.log1p(oof_cnt)

    def _apply_entity_te(
        self,
        tokens_list: List[List[str]],
        enc_map: Dict[str, float],
        cnt_map: Dict[str, int],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        means = np.empty(len(tokens_list), dtype=float)
        maxes = np.empty(len(tokens_list), dtype=float)
        cnts = np.empty(len(tokens_list), dtype=float)
        for i, toks in enumerate(tokens_list):
            vals = [enc_map.get(t, self.global_hit_mean) for t in toks]
            means[i] = float(np.mean(vals))
            maxes[i] = float(np.max(vals))
            cnts[i] = float(np.max([cnt_map.get(t, 0) for t in toks]))
        return means, maxes, np.log1p(cnts)

    def _get_entity_token_map(self, df: pd.DataFrame, tag_tokens: pd.Series) -> Dict[str, List[List[str]]]:
        dev_s = df.get("developer", pd.Series(["unknown"] * len(df), index=df.index))
        pub_s = df.get("publisher", pd.Series(["unknown"] * len(df), index=df.index))
        cat_s = df.get("categories", pd.Series([""] * len(df), index=df.index))
        gen_s = df.get("genres", pd.Series([""] * len(df), index=df.index))
        return {
            "developer": self._extract_entity_tokens(dev_s),
            "publisher": self._extract_entity_tokens(pub_s),
            "tags": [t if t else ["unknown"] for t in tag_tokens],
            "categories": self._extract_entity_tokens(cat_s),
            "genres": self._extract_entity_tokens(gen_s),
        }

    def _fit_internal(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        # 1. Developer & Publisher native categorical thresholds
        dev_series = df["developer"].fillna("Unknown").astype(str).str.strip().str.lower()
        pub_series = df["publisher"].fillna("Unknown").astype(str).str.strip().str.lower()
        self.dev_counts = dict(Counter(dev_series))
        self.pub_counts = dict(Counter(pub_series))

        frequent_devs = sorted([d for d, c in self.dev_counts.items() if c >= self.min_dev_count and d != "unknown"])
        frequent_pubs = sorted([p for p, c in self.pub_counts.items() if c >= self.min_pub_count and p != "unknown"])
        self.cat_categories["developer"] = frequent_devs + ["other_developer"]
        self.cat_categories["publisher"] = frequent_pubs + ["other_publisher"]

        # 2. Platforms & Primary Genre
        plat_tokens = self._tokenize_delimited(df.get("platforms", pd.Series([""] * len(df), index=df.index)))
        plat_combos = plat_tokens.apply(lambda toks: ";".join(sorted(toks)) if toks else "unknown")
        self.cat_categories["platforms"] = sorted(plat_combos.unique().tolist()) + ["unknown"]

        genre_tokens = self._tokenize_delimited(df.get("genres", pd.Series([""] * len(df), index=df.index)))
        primary_genres = genre_tokens.apply(lambda toks: toks[0] if toks else "unknown")
        self.cat_categories["primary_genre"] = sorted(primary_genres.unique().tolist()) + ["unknown"]

        # 3. Multi-label binarizers with deduplicated normalized feature names
        def _fit_multilabel(tokens: pd.Series, prefix: str, min_count: int = 0, top_n: Optional[int] = None):
            counts = Counter([t for toks in tokens for t in toks if len(re.findall(r"[a-z0-9]", t)) >= 2])
            ordered = [t for t, _ in counts.most_common()] if top_n is not None else sorted(counts.keys())
            selected: List[str] = []
            col_names: List[str] = []
            seen_cols: set[str] = set()
            for tok in ordered:
                if counts[tok] < min_count or len(re.sub(r"[^a-z0-9]+", "", tok)) < 2:
                    continue
                col = self._clean_feature_name(prefix, tok)
                if col in seen_cols:
                    continue
                seen_cols.add(col)
                selected.append(tok)
                col_names.append(col)
                if top_n is not None and len(selected) >= top_n:
                    break
            pairs = sorted(zip(selected, col_names), key=lambda x: x[0])
            sel_sorted = [p[0] for p in pairs]
            cols_sorted = [p[1] for p in pairs]
            mlb = MultiLabelBinarizer(classes=sel_sorted)
            mlb.fit([])
            return sel_sorted, mlb, cols_sorted

        self.selected_genres, self.genre_mlb, self.genre_cols = _fit_multilabel(
            genre_tokens, "genre", min_count=self.min_genre_count
        )

        cat_tokens = self._tokenize_delimited(df.get("categories", pd.Series([""] * len(df), index=df.index)))
        self.selected_cats, self.cat_mlb, self.cat_binary_cols = _fit_multilabel(
            cat_tokens, "cat", min_count=self.min_category_count
        )

        tag_tokens = self._extract_tags(df.get("steamspy_tags", pd.Series([""] * len(df), index=df.index)))
        self.selected_tags, self.tag_mlb, self.tag_binary_cols = _fit_multilabel(
            tag_tokens, "tag", top_n=self.top_n_tags
        )

        # 4. Supervised OOF Entity Target Encodings + Multi-View NLP TF-IDF / SVD
        oof_overrides: Dict[str, np.ndarray] = {}
        self.entity_te_maps = {}
        self.engineered_cols = list(self.ENG_STATIC_COLS)

        has_targets = "is_hit" in df.columns and len(df) >= 20
        raw_y = df["is_hit"].astype(int).values if has_targets else None
        labeled_mask = np.isin(raw_y, [0, 1]) if raw_y is not None else np.zeros(0, dtype=bool)
        labeled_idx = np.where(labeled_mask)[0]
        unlabeled_idx = np.where(~labeled_mask)[0]
        if raw_y is not None and len(labeled_idx) >= 20 and len(np.unique(raw_y[labeled_idx])) >= 2:
            y_lab = raw_y[labeled_idx]
            self.global_hit_mean = float(np.mean(y_lab))
            skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
            splits_sub = list(skf.split(np.zeros(len(y_lab)), y_lab))

            token_map = self._get_entity_token_map(df, tag_tokens)
            for name, smooth, include_max_cnt in self.entity_te_specs:
                toks_all = token_map[name]
                toks_lab = [toks_all[i] for i in labeled_idx]
                enc_map, cnt_map, oof_m_lab, oof_mx_lab, oof_c_lab = self._fit_and_oof_entity_te(
                    toks_lab, y_lab, splits_sub, smooth=smooth
                )
                self.entity_te_maps[name] = (enc_map, cnt_map)

                oof_m = np.full(len(df), self.global_hit_mean, dtype=float)
                oof_mx = np.full(len(df), self.global_hit_mean, dtype=float)
                oof_c = np.zeros(len(df), dtype=float)
                oof_m[labeled_idx] = oof_m_lab
                oof_mx[labeled_idx] = oof_mx_lab
                oof_c[labeled_idx] = oof_c_lab
                if len(unlabeled_idx) > 0:
                    um, umx, uc = self._apply_entity_te([toks_all[i] for i in unlabeled_idx], enc_map, cnt_map)
                    oof_m[unlabeled_idx] = um
                    oof_mx[unlabeled_idx] = umx
                    oof_c[unlabeled_idx] = uc

                oof_overrides[f"oof_{name}_te_mean"] = np.round(oof_m, 5)
                self.engineered_cols.append(f"oof_{name}_te_mean")
                if include_max_cnt:
                    oof_overrides[f"oof_{name}_te_max"] = np.round(oof_mx, 5)
                    oof_overrides[f"oof_{name}_cnt_log"] = np.round(oof_c, 5)
                    self.engineered_cols.extend([f"oof_{name}_te_max", f"oof_{name}_cnt_log"])

            # Multi-view NLP TF-IDF + OOF Logistic/NB probabilities + SVD
            studio_full, desc_only, char_id = self._build_text_views(df)
            self.vw_full = TfidfVectorizer(max_features=45000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
            self.vc_char = TfidfVectorizer(max_features=25000, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=4)
            self.vd_desc = TfidfVectorizer(max_features=25000, ngram_range=(1, 2), sublinear_tf=True, min_df=3)

            W_tr = self.vw_full.fit_transform(studio_full)
            C_tr = self.vc_char.fit_transform(char_id)
            M_tr = hstack([W_tr, C_tr]).tocsr()
            D_tr = self.vd_desc.fit_transform(desc_only)

            M_lab = M_tr[labeled_idx]
            D_lab = D_tr[labeled_idx]
            oof_lr_lab = np.full(len(y_lab), self.global_hit_mean, dtype=float)
            oof_nb_lab = np.full(len(y_lab), self.global_hit_mean, dtype=float)
            oof_desc_lab = np.full(len(y_lab), self.global_hit_mean, dtype=float)
            for f_tr, f_val in splits_sub:
                oof_lr_lab[f_val] = LogisticRegression(max_iter=1000, C=1.2).fit(M_lab[f_tr], y_lab[f_tr]).predict_proba(M_lab[f_val])[:, 1]
                oof_nb_lab[f_val] = ComplementNB(alpha=0.8).fit(M_lab[f_tr], y_lab[f_tr]).predict_proba(M_lab[f_val])[:, 1]
                oof_desc_lab[f_val] = LogisticRegression(max_iter=1000, C=0.8).fit(D_lab[f_tr], y_lab[f_tr]).predict_proba(D_lab[f_val])[:, 1]

            self.lr_full = LogisticRegression(max_iter=1000, C=1.2).fit(M_lab, y_lab)
            self.nb_full = ComplementNB(alpha=0.8).fit(M_lab, y_lab)
            self.lr_desc = LogisticRegression(max_iter=1000, C=0.8).fit(D_lab, y_lab)

            oof_lr = np.full(len(df), self.global_hit_mean, dtype=float)
            oof_nb = np.full(len(df), self.global_hit_mean, dtype=float)
            oof_desc = np.full(len(df), self.global_hit_mean, dtype=float)
            oof_lr[labeled_idx] = oof_lr_lab
            oof_nb[labeled_idx] = oof_nb_lab
            oof_desc[labeled_idx] = oof_desc_lab
            if len(unlabeled_idx) > 0:
                oof_lr[unlabeled_idx] = self.lr_full.predict_proba(M_tr[unlabeled_idx])[:, 1]
                oof_nb[unlabeled_idx] = self.nb_full.predict_proba(M_tr[unlabeled_idx])[:, 1]
                oof_desc[unlabeled_idx] = self.lr_desc.predict_proba(D_tr[unlabeled_idx])[:, 1]

            oof_overrides["nlp_lr_prob"] = np.round(oof_lr, 5)
            oof_overrides["nlp_nb_prob"] = np.round(oof_nb, 5)
            oof_overrides["nlp_desc_prob"] = np.round(oof_desc, 5)
            self.engineered_cols.extend(["nlp_lr_prob", "nlp_nb_prob", "nlp_desc_prob"])

            n_svd_d = min(self.n_svd_components, max(1, D_tr.shape[1] - 1))
            n_svd_m = min(self.n_svd_components, max(1, M_tr.shape[1] - 1))
            self.svd_desc = TruncatedSVD(n_components=n_svd_d, random_state=self.random_state)
            self.svd_full = TruncatedSVD(n_components=n_svd_m, random_state=self.random_state)
            svd_d_mat = self.svd_desc.fit_transform(D_tr)
            svd_m_mat = self.svd_full.fit_transform(M_tr)
            for i in range(svd_d_mat.shape[1]):
                col = f"svdd_{i}"
                oof_overrides[col] = np.round(svd_d_mat[:, i], 5)
                self.engineered_cols.append(col)
            for i in range(svd_m_mat.shape[1]):
                col = f"svdm_{i}"
                oof_overrides[col] = np.round(svd_m_mat[:, i], 5)
                self.engineered_cols.append(col)

        # 5. Assemble complete feature order and prune all-zero indicators
        self.feature_names = (
            self.num_cols +
            ["platform_windows", "platform_mac", "platform_linux"] +
            self.genre_cols +
            self.cat_binary_cols +
            self.tag_binary_cols +
            self.engineered_cols +
            self.cat_cols
        )

        transformed_train = self._transform_with_overrides(df, overrides=oof_overrides if oof_overrides else None)
        all_zero_cols = [
            c for c in dict.fromkeys(transformed_train.columns)
            if c not in self.cat_cols and (transformed_train[c] == 0).all()
        ]
        if all_zero_cols:
            print(f"Pruning {len(all_zero_cols)} all-zero features from transformer: {all_zero_cols}")
            self.feature_names = [f for f in self.feature_names if f not in all_zero_cols]
            self.genre_cols = [c for c in self.genre_cols if c in self.feature_names]
            self.cat_binary_cols = [c for c in self.cat_binary_cols if c in self.feature_names]
            self.tag_binary_cols = [c for c in self.tag_binary_cols if c in self.feature_names]
            self.engineered_cols = [c for c in self.engineered_cols if c in self.feature_names]
            transformed_train = transformed_train[[c for c in self.feature_names if c in transformed_train.columns]]

        return transformed_train

    def fit(self, df: pd.DataFrame) -> "SteamFeatureTransformer":
        self._fit_internal(df)
        return self

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fits transformer and returns 5-fold Out-of-Fold transformed training features."""
        return self._fit_internal(df)

    def _transform_with_overrides(
        self,
        df: pd.DataFrame,
        overrides: Optional[Dict[str, np.ndarray]] = None,
    ) -> pd.DataFrame:
        df_copy = df.copy()
        n_rows = len(df_copy)
        feature_dict: Dict[str, Any] = {}

        # 1. Numeric base
        price = pd.to_numeric(df_copy.get("price", 0.0), errors="coerce").fillna(0.0).values.astype(float)
        english = pd.to_numeric(df_copy.get("english", 1), errors="coerce").fillna(1).values.astype(int)
        required_age = pd.to_numeric(df_copy.get("required_age", 0), errors="coerce").fillna(0).values.astype(int)
        achievements = pd.to_numeric(df_copy.get("achievements", 0), errors="coerce").fillna(0).values.astype(int)
        hype = pd.to_numeric(df_copy.get("hype_score", 5.0), errors="coerce").fillna(5.0).values.astype(float)
        story = pd.to_numeric(df_copy.get("story_score", 5.0), errors="coerce").fillna(5.0).values.astype(float)
        nostalgia = pd.to_numeric(df_copy.get("nostalgia_score", 5.0), errors="coerce").fillna(5.0).values.astype(float)

        feature_dict["price"] = price
        feature_dict["english"] = english
        feature_dict["required_age"] = required_age
        feature_dict["achievements"] = achievements
        feature_dict["hype_score"] = hype
        feature_dict["story_score"] = story
        feature_dict["nostalgia_score"] = nostalgia

        # 2. Entities & raw text
        dev_series = df_copy.get("developer", pd.Series(["Unknown"] * n_rows, index=df_copy.index)).fillna("Unknown").astype(str).str.strip().str.lower()
        pub_series = df_copy.get("publisher", pd.Series(["Unknown"] * n_rows, index=df_copy.index)).fillna("Unknown").astype(str).str.strip().str.lower()
        desc_series = self._get_description_series(df_copy)
        name_series = df_copy.get("name", pd.Series([""] * n_rows, index=df_copy.index)).fillna("").astype(str)

        # 3. Platforms
        plat_tokens = self._tokenize_delimited(df_copy.get("platforms", pd.Series([""] * n_rows, index=df_copy.index)))
        plat_win = plat_tokens.apply(lambda toks: 1 if "windows" in toks else 0).values.astype(int)
        plat_mac = plat_tokens.apply(lambda toks: 1 if "mac" in toks else 0).values.astype(int)
        plat_lin = plat_tokens.apply(lambda toks: 1 if "linux" in toks else 0).values.astype(int)
        feature_dict["platform_windows"] = plat_win
        feature_dict["platform_mac"] = plat_mac
        feature_dict["platform_linux"] = plat_lin

        # 4. Multi-hot Genres, Categories, Tags
        genre_tokens = self._tokenize_delimited(df_copy.get("genres", pd.Series([""] * n_rows, index=df_copy.index)))
        genre_set = set(self.selected_genres)
        genre_mat = self.genre_mlb.transform(genre_tokens.apply(lambda toks: [g for g in toks if g in genre_set])).astype(int)
        for i, col_name in enumerate(self.genre_cols):
            feature_dict[col_name] = genre_mat[:, i]

        cat_tokens = self._tokenize_delimited(df_copy.get("categories", pd.Series([""] * n_rows, index=df_copy.index)))
        cat_set = set(self.selected_cats)
        cat_mat = self.cat_mlb.transform(cat_tokens.apply(lambda toks: [c for c in toks if c in cat_set])).astype(int)
        for i, col_name in enumerate(self.cat_binary_cols):
            feature_dict[col_name] = cat_mat[:, i]

        tag_tokens = self._extract_tags(df_copy.get("steamspy_tags", pd.Series([""] * n_rows, index=df_copy.index)))
        tag_set = set(self.selected_tags)
        tag_mat = self.tag_mlb.transform(tag_tokens.apply(lambda toks: [t for t in toks if t in tag_set])).astype(int)
        for i, col_name in enumerate(self.tag_binary_cols):
            feature_dict[col_name] = tag_mat[:, i]

        # 5. Deterministic structural & vibe interactions
        feature_dict["vibe_sum"] = np.round(hype + story + nostalgia, 4)
        feature_dict["hype_x_story"] = np.round(hype * story, 4)
        feature_dict["self_published"] = (dev_series == pub_series).astype(int).values
        feature_dict["desc_len"] = desc_series.str.len().values.astype(int)
        feature_dict["desc_words"] = desc_series.str.split().str.len().values.astype(int)
        feature_dict["title_len"] = name_series.str.len().values.astype(int)
        feature_dict["n_genres"] = genre_tokens.apply(len).values.astype(int)
        feature_dict["n_cats"] = cat_tokens.apply(len).values.astype(int)
        feature_dict["n_tags"] = tag_tokens.apply(len).values.astype(int)
        feature_dict["n_plats"] = (plat_win + plat_mac + plat_lin).astype(int)
        feature_dict["log_price"] = np.round(np.log1p(np.clip(price, 0.0, None)), 5)
        feature_dict["is_free"] = (price <= 0.0).astype(int)
        feature_dict["log_achievements"] = np.round(np.log1p(np.clip(achievements, 0, None)), 5)

        # 6. Supervised OOF / Full-Train Encodings & Multi-View NLP Projections
        if self.entity_te_maps:
            if overrides is not None:
                for col, vals in overrides.items():
                    feature_dict[col] = vals
            else:
                token_map = self._get_entity_token_map(df_copy, tag_tokens)
                for name, _, include_max_cnt in self.entity_te_specs:
                    enc_map, cnt_map = self.entity_te_maps[name]
                    m, mx, c = self._apply_entity_te(token_map[name], enc_map, cnt_map)
                    feature_dict[f"oof_{name}_te_mean"] = np.round(m, 5)
                    if include_max_cnt:
                        feature_dict[f"oof_{name}_te_max"] = np.round(mx, 5)
                        feature_dict[f"oof_{name}_cnt_log"] = np.round(c, 5)

                if self.vw_full is not None and self.vc_char is not None and self.vd_desc is not None:
                    studio_full, desc_only, char_id = self._build_text_views(df_copy)
                    W_x = self.vw_full.transform(studio_full)
                    C_x = self.vc_char.transform(char_id)
                    M_x = hstack([W_x, C_x]).tocsr()
                    D_x = self.vd_desc.transform(desc_only)

                    if self.lr_full is not None:
                        feature_dict["nlp_lr_prob"] = np.round(self.lr_full.predict_proba(M_x)[:, 1], 5)
                    if self.nb_full is not None:
                        feature_dict["nlp_nb_prob"] = np.round(self.nb_full.predict_proba(M_x)[:, 1], 5)
                    if self.lr_desc is not None:
                        feature_dict["nlp_desc_prob"] = np.round(self.lr_desc.predict_proba(D_x)[:, 1], 5)
                    if self.svd_desc is not None:
                        svd_d_mat = self.svd_desc.transform(D_x)
                        for i in range(svd_d_mat.shape[1]):
                            feature_dict[f"svdd_{i}"] = np.round(svd_d_mat[:, i], 5)
                    if self.svd_full is not None:
                        svd_m_mat = self.svd_full.transform(M_x)
                        for i in range(svd_m_mat.shape[1]):
                            feature_dict[f"svdm_{i}"] = np.round(svd_m_mat[:, i], 5)

        # 7. Native Categoricals
        dev_cats = self.cat_categories["developer"]
        feature_dict["developer"] = pd.Categorical(
            dev_series.where(dev_series.isin(dev_cats[:-1]), other="other_developer"),
            categories=dev_cats,
        )
        pub_cats = self.cat_categories["publisher"]
        feature_dict["publisher"] = pd.Categorical(
            pub_series.where(pub_series.isin(pub_cats[:-1]), other="other_publisher"),
            categories=pub_cats,
        )
        plat_combos = plat_tokens.apply(lambda toks: ";".join(sorted(toks)) if toks else "unknown")
        plat_cats = self.cat_categories["platforms"]
        feature_dict["platforms"] = pd.Categorical(
            plat_combos.where(plat_combos.isin(plat_cats), other="unknown"),
            categories=plat_cats,
        )
        pg = genre_tokens.apply(lambda toks: toks[0] if toks else "unknown")
        pg_cats = self.cat_categories["primary_genre"]
        feature_dict["primary_genre"] = pd.Categorical(
            pg.where(pg.isin(pg_cats), other="unknown"),
            categories=pg_cats,
        )

        result_df = pd.DataFrame(feature_dict, index=df_copy.index)
        if getattr(self, "feature_names", None):
            result_df = result_df[[c for c in self.feature_names if c in result_df.columns]]
        else:
            self.feature_names = list(result_df.columns)
        return result_df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._transform_with_overrides(df, overrides=None)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes transformer configuration and metadata into a dictionary."""
        return {
            "min_dev_count": self.min_dev_count,
            "min_pub_count": self.min_pub_count,
            "min_genre_count": self.min_genre_count,
            "min_category_count": self.min_category_count,
            "top_n_tags": self.top_n_tags,
            "n_svd_components": self.n_svd_components,
            "cat_cols": self.cat_cols,
            "num_cols": self.num_cols,
            "cat_categories": self.cat_categories,
            "dev_counts": self.dev_counts,
            "pub_counts": self.pub_counts,
            "selected_genres": self.selected_genres,
            "selected_cats": self.selected_cats,
            "selected_tags": self.selected_tags,
            "genre_cols": self.genre_cols,
            "cat_binary_cols": self.cat_binary_cols,
            "tag_binary_cols": self.tag_binary_cols,
            "engineered_cols": self.engineered_cols,
            "feature_names": self.feature_names,
            "global_hit_mean": self.global_hit_mean,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SteamFeatureTransformer":
        """Reconstructs a SteamFeatureTransformer configuration from a dictionary."""
        transformer = cls(
            min_dev_count=data["min_dev_count"],
            min_pub_count=data["min_pub_count"],
            min_genre_count=data.get("min_genre_count", MIN_GENRE_COUNT),
            min_category_count=data["min_category_count"],
            top_n_tags=data["top_n_tags"],
            n_svd_components=data.get("n_svd_components", 20),
        )
        transformer.cat_cols = data["cat_cols"]
        transformer.num_cols = data["num_cols"]
        transformer.cat_categories = data["cat_categories"]
        transformer.dev_counts = data["dev_counts"]
        transformer.pub_counts = data["pub_counts"]
        transformer.selected_genres = data["selected_genres"]
        transformer.selected_cats = data["selected_cats"]
        transformer.selected_tags = data["selected_tags"]
        transformer.genre_cols = data["genre_cols"]
        transformer.cat_binary_cols = data["cat_binary_cols"]
        transformer.tag_binary_cols = data["tag_binary_cols"]
        transformer.engineered_cols = data.get("engineered_cols", [])
        transformer.feature_names = data["feature_names"]
        transformer.global_hit_mean = data.get("global_hit_mean", 0.55)

        transformer.genre_mlb = MultiLabelBinarizer(classes=transformer.selected_genres)
        transformer.genre_mlb.fit([])
        transformer.cat_mlb = MultiLabelBinarizer(classes=transformer.selected_cats)
        transformer.cat_mlb.fit([])
        transformer.tag_mlb = MultiLabelBinarizer(classes=transformer.selected_tags)
        transformer.tag_mlb.fit([])
        return transformer


# Ensure pickle identity works whether unpickled as data_prep or feature_transformer
SteamFeatureTransformer.__module__ = "data_prep"
