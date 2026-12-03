import re
from collections import Counter, defaultdict
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MultiLabelBinarizer

from config import (
    MIN_DEV_COUNT, MIN_PUB_COUNT, MIN_GENRE_COUNT,
    MIN_CATEGORY_COUNT, TOP_N_TAGS, IS_HIT_TO_XGB_TARGET,
)
from cleaner import parse_delimited_tokens


class SteamFeatureTransformer:
    """
    Pre-release feature engineering pipeline for Steam 3-class prediction:
    - Multi-label indicators (platforms, genres, categories, top-N tags).
    - 5-fold 3-class Out-of-Fold Bayesian target encodings (developer, publisher, tags, categories, genres).
    - Unsupervised multi-view word/char TF-IDF + TruncatedSVD text projections.
    - Structural & vibe interaction signals.
    """

    OOF_CLASSES = ("flop", "mixed", "hit")
    OOF_SPECS = (
        ("dev", False, 15.0),
        ("pub", False, 15.0),
        ("tags", True, 20.0),
        ("cats", True, 20.0),
        ("genres", True, 20.0),
    )
    ENG_PREFIXES = ("oof_", "svdd_", "svdm_")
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
        random_state: int = 42,
    ):
        self.min_dev_count = min_dev_count
        self.min_pub_count = min_pub_count
        self.min_genre_count = min_genre_count
        self.min_category_count = min_category_count
        self.top_n_tags = top_n_tags
        self.n_svd_components = n_svd_components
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

        self.vw_full: Optional[TfidfVectorizer] = None
        self.vc_char: Optional[TfidfVectorizer] = None
        self.vd_desc: Optional[TfidfVectorizer] = None
        self.svd_desc: Optional[TruncatedSVD] = None
        self.svd_full: Optional[TruncatedSVD] = None
        self.oof_tables: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _clean_feature_name(prefix: str, token: str) -> str:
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

    @staticmethod
    def _build_oof_table(
        items: List[Any],
        y_xgb: np.ndarray,
        priors: np.ndarray,
        multi: bool,
        smoothing: float,
    ) -> Dict[str, np.ndarray]:
        counts: Dict[str, np.ndarray] = defaultdict(lambda: np.zeros(3, dtype=float))
        for item, cls_idx in zip(items, y_xgb):
            tokens = set(item) if multi else ([item] if item else [])
            for tok in tokens:
                if tok:
                    counts[tok][cls_idx] += 1.0

        table: Dict[str, np.ndarray] = {}
        for tok, cls_counts in counts.items():
            total = cls_counts.sum()
            table[tok] = (cls_counts + smoothing * priors) / (total + smoothing)
        return table

    @staticmethod
    def _score_oof_items(
        items: List[Any],
        table: Dict[str, np.ndarray],
        priors: np.ndarray,
        multi: bool,
    ) -> np.ndarray:
        out = np.empty((len(items), 3), dtype=float)
        for i, item in enumerate(items):
            if multi:
                vecs = [table.get(tok, priors) for tok in item] if item else []
                out[i] = np.mean(vecs, axis=0) if vecs else priors
            else:
                out[i] = table.get(item, priors)
        return out

    def _fit_multiclass_oof(
        self,
        oof_inputs: Dict[str, List[Any]],
        y_xgb: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        priors = np.bincount(y_xgb, minlength=3).astype(float) / max(1, len(y_xgb))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        folds = list(skf.split(np.zeros(len(y_xgb)), y_xgb))

        self.oof_tables = {}
        overrides: Dict[str, np.ndarray] = {}
        for prefix, multi, smoothing in self.OOF_SPECS:
            items = oof_inputs[prefix]
            full_table = self._build_oof_table(items, y_xgb, priors, multi, smoothing)
            self.oof_tables[prefix] = {"table": full_table, "priors": priors, "multi": multi}

            oof_mat = np.empty((len(items), 3), dtype=float)
            for tr_idx, va_idx in folds:
                fold_table = self._build_oof_table(
                    [items[j] for j in tr_idx], y_xgb[tr_idx], priors, multi, smoothing
                )
                oof_mat[va_idx] = self._score_oof_items(
                    [items[j] for j in va_idx], fold_table, priors, multi
                )

            for cls_idx, cls_name in enumerate(self.OOF_CLASSES):
                col = f"oof_{prefix}_{cls_name}"
                overrides[col] = np.round(oof_mat[:, cls_idx], 5)
                self.engineered_cols.append(col)

        return overrides

    def _fit_internal(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        dev_series = df["developer"].fillna("Unknown").astype(str).str.strip().str.lower()
        pub_series = df["publisher"].fillna("Unknown").astype(str).str.strip().str.lower()
        self.dev_counts = dict(Counter(dev_series))
        self.pub_counts = dict(Counter(pub_series))

        frequent_devs = sorted([d for d, c in self.dev_counts.items() if c >= self.min_dev_count and d != "unknown"])
        frequent_pubs = sorted([p for p, c in self.pub_counts.items() if c >= self.min_pub_count and p != "unknown"])
        self.cat_categories["developer"] = frequent_devs + ["other_developer"]
        self.cat_categories["publisher"] = frequent_pubs + ["other_publisher"]

        plat_tokens = self._tokenize_delimited(df.get("platforms", pd.Series([""] * len(df), index=df.index)))
        plat_combos = plat_tokens.apply(lambda toks: ";".join(sorted(toks)) if toks else "unknown")
        self.cat_categories["platforms"] = sorted(plat_combos.unique().tolist()) + ["unknown"]

        genre_tokens = self._tokenize_delimited(df.get("genres", pd.Series([""] * len(df), index=df.index)))
        primary_genres = genre_tokens.apply(lambda toks: toks[0] if toks else "unknown")
        self.cat_categories["primary_genre"] = sorted(primary_genres.unique().tolist()) + ["unknown"]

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

        svd_overrides: Dict[str, np.ndarray] = {}
        self.engineered_cols = list(self.ENG_STATIC_COLS)

        if "is_hit" in df.columns and len(df) >= 20:
            y_xgb = df["is_hit"].astype(int).map(IS_HIT_TO_XGB_TARGET).values
            oof_inputs = {
                "dev": dev_series.tolist(),
                "pub": pub_series.tolist(),
                "tags": tag_tokens.tolist(),
                "cats": cat_tokens.tolist(),
                "genres": genre_tokens.tolist(),
            }
            svd_overrides.update(self._fit_multiclass_oof(oof_inputs, y_xgb))

        if len(df) >= 20:
            studio_full, desc_only, char_id = self._build_text_views(df)
            self.vw_full = TfidfVectorizer(max_features=45000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
            self.vc_char = TfidfVectorizer(max_features=25000, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=4)
            self.vd_desc = TfidfVectorizer(max_features=25000, ngram_range=(1, 2), sublinear_tf=True, min_df=3)

            W_tr = self.vw_full.fit_transform(studio_full)
            C_tr = self.vc_char.fit_transform(char_id)
            M_tr = hstack([W_tr, C_tr]).tocsr()
            D_tr = self.vd_desc.fit_transform(desc_only)

            n_svd_d = min(self.n_svd_components, max(1, D_tr.shape[1] - 1))
            n_svd_m = min(self.n_svd_components, max(1, M_tr.shape[1] - 1))
            self.svd_desc = TruncatedSVD(n_components=n_svd_d, random_state=self.random_state)
            self.svd_full = TruncatedSVD(n_components=n_svd_m, random_state=self.random_state)
            svd_d_mat = self.svd_desc.fit_transform(D_tr)
            svd_m_mat = self.svd_full.fit_transform(M_tr)
            for i in range(svd_d_mat.shape[1]):
                col = f"svdd_{i}"
                svd_overrides[col] = np.round(svd_d_mat[:, i], 5)
                self.engineered_cols.append(col)
            for i in range(svd_m_mat.shape[1]):
                col = f"svdm_{i}"
                svd_overrides[col] = np.round(svd_m_mat[:, i], 5)
                self.engineered_cols.append(col)

        self.feature_names = (
            self.num_cols +
            ["platform_windows", "platform_mac", "platform_linux"] +
            self.genre_cols +
            self.cat_binary_cols +
            self.tag_binary_cols +
            self.engineered_cols +
            self.cat_cols
        )

        transformed_train = self._transform_with_overrides(df, overrides=svd_overrides if svd_overrides else None)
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
        return self._fit_internal(df)

    def _transform_with_overrides(
        self,
        df: pd.DataFrame,
        overrides: Optional[Dict[str, np.ndarray]] = None,
    ) -> pd.DataFrame:
        df_copy = df.copy()
        n_rows = len(df_copy)
        feature_dict: Dict[str, Any] = {}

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

        dev_series = df_copy.get("developer", pd.Series(["Unknown"] * n_rows, index=df_copy.index)).fillna("Unknown").astype(str).str.strip().str.lower()
        pub_series = df_copy.get("publisher", pd.Series(["Unknown"] * n_rows, index=df_copy.index)).fillna("Unknown").astype(str).str.strip().str.lower()
        desc_series = self._get_description_series(df_copy)
        name_series = df_copy.get("name", pd.Series([""] * n_rows, index=df_copy.index)).fillna("").astype(str)

        plat_tokens = self._tokenize_delimited(df_copy.get("platforms", pd.Series([""] * n_rows, index=df_copy.index)))
        plat_win = plat_tokens.apply(lambda toks: 1 if "windows" in toks else 0).values.astype(int)
        plat_mac = plat_tokens.apply(lambda toks: 1 if "mac" in toks else 0).values.astype(int)
        plat_lin = plat_tokens.apply(lambda toks: 1 if "linux" in toks else 0).values.astype(int)
        feature_dict["platform_windows"] = plat_win
        feature_dict["platform_mac"] = plat_mac
        feature_dict["platform_linux"] = plat_lin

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

        if overrides is not None:
            for col, vals in overrides.items():
                feature_dict[col] = vals
        else:
            if self.oof_tables:
                oof_inputs = {
                    "dev": dev_series.tolist(),
                    "pub": pub_series.tolist(),
                    "tags": tag_tokens.tolist(),
                    "cats": cat_tokens.tolist(),
                    "genres": genre_tokens.tolist(),
                }
                for prefix, spec in self.oof_tables.items():
                    mat = self._score_oof_items(
                        oof_inputs[prefix], spec["table"], spec["priors"], spec["multi"]
                    )
                    for cls_idx, cls_name in enumerate(self.OOF_CLASSES):
                        feature_dict[f"oof_{prefix}_{cls_name}"] = np.round(mat[:, cls_idx], 5)

            if self.vw_full is not None and self.vc_char is not None and self.vd_desc is not None:
                studio_full, desc_only, char_id = self._build_text_views(df_copy)
                W_x = self.vw_full.transform(studio_full)
                C_x = self.vc_char.transform(char_id)
                M_x = hstack([W_x, C_x]).tocsr()
                D_x = self.vd_desc.transform(desc_only)

                if self.svd_desc is not None:
                    svd_d_mat = self.svd_desc.transform(D_x)
                    for i in range(svd_d_mat.shape[1]):
                        feature_dict[f"svdd_{i}"] = np.round(svd_d_mat[:, i], 5)
                if self.svd_full is not None:
                    svd_m_mat = self.svd_full.transform(M_x)
                    for i in range(svd_m_mat.shape[1]):
                        feature_dict[f"svdm_{i}"] = np.round(svd_m_mat[:, i], 5)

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
