import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

from cleaner import parse_delimited_tokens
from config import (
    INVALID_TOKENS,
    MIN_CATEGORY_COUNT,
    MIN_DEV_COUNT,
    MIN_GENRE_COUNT,
    MIN_PUB_COUNT,
    TOP_N_TAGS,
)


class SteamFeatureTransformer:
    """Transforms core attributes, vibes, platforms, and multi-label metadata into model features."""

    def __init__(
        self,
        min_dev_count: int = MIN_DEV_COUNT,
        min_pub_count: int = MIN_PUB_COUNT,
        min_genre_count: int = MIN_GENRE_COUNT,
        min_category_count: int = MIN_CATEGORY_COUNT,
        top_n_tags: int = TOP_N_TAGS,
    ):
        self.min_dev_count = min_dev_count
        self.min_pub_count = min_pub_count
        self.min_genre_count = min_genre_count
        self.min_category_count = min_category_count
        self.top_n_tags = top_n_tags

        self.cat_cols = ["developer", "publisher", "platforms", "primary_genre"]
        self.num_cols = [
            "price",
            "english",
            "required_age",
            "achievements",
            "hype_score",
            "story_score",
            "nostalgia_score",
        ]
        self.platform_cols = ["platform_windows", "platform_mac", "platform_linux"]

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
        self.feature_names: List[str] = []

    @staticmethod
    def _clean_col_name(prefix: str, token: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "_", token.lower()).strip("_")
        return f"{prefix}_{slug}" if slug else f"{prefix}_other"

    @staticmethod
    def _extract_tags(series: pd.Series) -> pd.Series:
        def parse_tags(val: Any) -> List[str]:
            if not val or pd.isna(val):
                return []
            s = str(val).strip()
            if s.startswith("{") and s.endswith("}"):
                keys = re.findall(r"['\"]([^'\"]+)['\"]\s*:", s)
                if keys:
                    return [k.strip().lower() for k in keys if k.strip()]
            return parse_delimited_tokens(s)

        return series.apply(parse_tags)

    @staticmethod
    def _normalize_nominal(series: pd.Series) -> pd.Series:
        s = series.fillna("unknown").astype(str).str.strip().str.lower()
        return s.where(~s.isin(INVALID_TOKENS), "unknown")

    @staticmethod
    def _derive_primary_genre(df: pd.DataFrame) -> pd.Series:
        if "primary_genre" in df.columns:
            raw = df["primary_genre"].fillna("").astype(str).str.strip().str.lower()
        else:
            raw = pd.Series("", index=df.index, dtype=str)

        genres_tokens = parse_delimited_tokens
        if "genres" in df.columns:
            fallback = df["genres"].apply(lambda v: (genres_tokens(v) or ["unknown"])[0])
        else:
            fallback = pd.Series("unknown", index=df.index, dtype=str)

        valid = raw.ne("") & ~raw.isin(INVALID_TOKENS)
        return raw.where(valid, fallback)

    def _fit_nominal_groups(self, df: pd.DataFrame) -> None:
        self.cat_categories = {}
        dev_s = self._normalize_nominal(df["developer"])
        pub_s = self._normalize_nominal(df["publisher"])
        plat_s = self._normalize_nominal(df["platforms"])
        pg_s = self._derive_primary_genre(df)

        dev_vc = dev_s.value_counts()
        pub_vc = pub_s.value_counts()
        self.dev_counts = dev_vc.to_dict()
        self.pub_counts = pub_vc.to_dict()

        dev_freq = set(dev_vc[dev_vc >= self.min_dev_count].index)
        pub_freq = set(pub_vc[pub_vc >= self.min_pub_count].index)

        dev_mapped = dev_s.where(dev_s.isin(dev_freq), "other_developer")
        pub_mapped = pub_s.where(pub_s.isin(pub_freq), "other_publisher")

        for col, series in [
            ("developer", dev_mapped),
            ("publisher", pub_mapped),
            ("platforms", plat_s),
            ("primary_genre", pg_s),
        ]:
            cats = sorted(series.unique().tolist())
            if col == "developer" and "other_developer" not in cats:
                cats.append("other_developer")
            elif col == "publisher" and "other_publisher" not in cats:
                cats.append("other_publisher")
            elif col in ("platforms", "primary_genre") and "unknown" not in cats:
                cats.append("unknown")
            self.cat_categories[col] = sorted(cats)

    def _fit_multilabel_group(
        self,
        token_series: pd.Series,
        prefix: str,
        min_count: int = 1,
        top_n: Optional[int] = None,
    ) -> Tuple[List[str], MultiLabelBinarizer, List[str]]:
        counts = Counter(tok for tokens in token_series for tok in tokens)
        if top_n is not None:
            candidates = [tok for tok, _ in counts.most_common(top_n)]
        else:
            candidates = sorted([tok for tok, cnt in counts.items() if cnt >= min_count])

        selected, col_names, seen_cols = [], [], set()
        for tok in candidates:
            col = self._clean_col_name(prefix, tok)
            if col not in seen_cols:
                seen_cols.add(col)
                selected.append(tok)
                col_names.append(col)

        mlb = MultiLabelBinarizer(classes=selected)
        mlb.fit([selected] if selected else [[]])
        return selected, mlb, col_names

    def fit(self, df: pd.DataFrame, y: Optional[pd.Series] = None):
        """Fits categorical vocabularies and multi-label binarizers on the training split."""
        self._fit_nominal_groups(df)

        genres_tokens = df["genres"].apply(parse_delimited_tokens)
        cats_tokens = df["categories"].apply(parse_delimited_tokens)
        tags_tokens = self._extract_tags(df["steamspy_tags"])

        self.selected_genres, self.genre_mlb, self.genre_cols = self._fit_multilabel_group(
            genres_tokens, "genre", min_count=self.min_genre_count
        )
        self.selected_cats, self.cat_mlb, self.cat_binary_cols = self._fit_multilabel_group(
            cats_tokens, "cat", min_count=self.min_category_count
        )
        self.selected_tags, self.tag_mlb, self.tag_binary_cols = self._fit_multilabel_group(
            tags_tokens, "tag", top_n=self.top_n_tags
        )

        self.feature_names = (
            self.num_cols
            + self.platform_cols
            + self.genre_cols
            + self.cat_binary_cols
            + self.tag_binary_cols
            + self.cat_cols
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transforms raw attribute rows into the aligned numeric and categorical feature matrix."""
        out: Dict[str, Any] = {}

        for col in self.num_cols:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0) if col in df.columns else 0.0
            out[col] = np.asarray(vals, dtype=float)

        plat_raw = self._normalize_nominal(df["platforms"]) if "platforms" in df.columns else pd.Series("windows", index=df.index)
        for p_name in ("windows", "mac", "linux"):
            out[f"platform_{p_name}"] = plat_raw.str.contains(p_name, regex=False).astype(int).values

        multilabel_specs = [
            (df["genres"].apply(parse_delimited_tokens) if "genres" in df.columns else pd.Series([[]] * len(df), index=df.index), self.selected_genres, self.genre_mlb, self.genre_cols),
            (df["categories"].apply(parse_delimited_tokens) if "categories" in df.columns else pd.Series([[]] * len(df), index=df.index), self.selected_cats, self.cat_mlb, self.cat_binary_cols),
            (self._extract_tags(df["steamspy_tags"]) if "steamspy_tags" in df.columns else pd.Series([[]] * len(df), index=df.index), self.selected_tags, self.tag_mlb, self.tag_binary_cols),
        ]
        for tokens_series, selected, mlb, col_names in multilabel_specs:
            allowed = set(selected)
            filtered = tokens_series.apply(lambda ts: [t for t in ts if t in allowed])
            mat = mlb.transform(filtered) if mlb is not None and col_names else np.empty((len(df), 0), dtype=int)
            for idx, col in enumerate(col_names):
                out[col] = mat[:, idx].astype(int)

        dev_s = self._normalize_nominal(df["developer"]) if "developer" in df.columns else pd.Series("unknown", index=df.index)
        pub_s = self._normalize_nominal(df["publisher"]) if "publisher" in df.columns else pd.Series("unknown", index=df.index)
        pg_s = self._derive_primary_genre(df)

        nominal_inputs = {
            "developer": dev_s.where(dev_s.isin(self.cat_categories["developer"]), "other_developer"),
            "publisher": pub_s.where(pub_s.isin(self.cat_categories["publisher"]), "other_publisher"),
            "platforms": plat_raw.where(plat_raw.isin(self.cat_categories["platforms"]), "unknown"),
            "primary_genre": pg_s.where(pg_s.isin(self.cat_categories["primary_genre"]), "unknown"),
        }
        for col, series in nominal_inputs.items():
            out[col] = pd.Categorical(series, categories=self.cat_categories[col])

        return pd.DataFrame(out, index=df.index)[self.feature_names]

    def fit_transform(self, df: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        self.fit(df, y=y)
        return self.transform(df)
