from typing import Dict

# FX exchange rates to convert non-USD prices to USD
CURRENCY_TO_USD: Dict[str, float] = {
    'USD': 1.0,
    'EUR': 1.08,
    'GBP': 1.28,
    'CAD': 0.73,
    'AUD': 0.65,
    'PLN': 0.25,
    'BRL': 0.18,
    'RUB': 0.011,
    'JPY': 0.0065,
    'CNY': 0.14,
    'INR': 0.012,
    'PHP': 0.017,
    'VND': 0.00004,
    'IDR': 0.000063,
    'AED': 0.27,
    'HKD': 0.13,
    'KRW': 0.00072,
    'THB': 0.028,
    'NOK': 0.092,
    'MYR': 0.22,
    'TWD': 0.031,
    'SGD': 0.75,
    'ZAR': 0.055,
    'ILS': 0.27,
    'MXN': 0.051,
    'CLP': 0.0011,
}

# Core modeling & filtering thresholds
MIN_DEV_COUNT: int = 3
MIN_PUB_COUNT: int = 3
MIN_GENRE_COUNT: int = 20
MIN_CATEGORY_COUNT: int = 30
TOP_N_TAGS: int = 250
MIN_REVIEWS_THRESHOLD: int = 50

#   approval_rate >= HIT_APPROVAL_THRESHOLD  -> 1 (Hit)
#   approval_rate <  FLOP_APPROVAL_THRESHOLD -> 0 (Flop)
#   in between                               -> -1 (Mixed, dropped during XGBoost training)
HIT_APPROVAL_THRESHOLD: float = 0.80
FLOP_APPROVAL_THRESHOLD: float = 0.50

IS_HIT_LABELS: Dict[int, str] = {1: "Hit", -1: "Mixed", 0: "Flop"}

INVALID_TOKENS = {"", "nan", "unknown", "none", "null", "[]", "['']"}

