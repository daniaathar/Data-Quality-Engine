"""
Profiling module — pure description, no quality judgments.
Both bugs found via real data are fixed here:
  1. is_numeric_like no longer misreads datetime columns as numeric
     (pd.to_numeric silently converts dates to nanosecond-epoch ints).
  2. is_date_like no longer misreads large numeric IDs as dates
     (pd.to_datetime silently converts large ints to near-1970 timestamps).
"""

import re

import pandas as pd

PII_PATTERNS = [
    re.compile(r"^\+?\d{10,13}$"),                 # phone-like
    re.compile(r"^\d{5}-\d{7}-\d$"),                # CNIC-like
    re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$"),      # email
]

# Identifier-like: alphanumeric codes such as "SO-178", "PP-008702",
# "SON-2001DELHK0000003" — a letter prefix followed by digits, with
# optional internal hyphens/letters. These must be checked BEFORE the
# numeric/CNIC checks, otherwise "SO-178" either fails numeric parsing
# silently or gets misread as a CNIC just because it contains a hyphen.
ID_PATTERN = re.compile(r"^[A-Za-z]{1,8}-?\d[A-Za-z0-9-]*$")


def _clean_str(series: pd.Series) -> pd.Series:
    """astype(str) on a float64 column turns whole numbers like 1748850556
    into "1748850556.0", which silently breaks every digit-only regex
    (phone, CNIC, identifier). Format whole-number floats as plain ints
    before any string matching.
    """
    def fmt(v):
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return str(v)
    return series.apply(fmt)


def _is_numeric_like(series: pd.Series, threshold: float = 0.9) -> bool:
    non_null = series.dropna()
    if len(non_null) == 0:
        return False
    if pd.api.types.is_datetime64_any_dtype(non_null):
        return False
    converted = pd.to_numeric(non_null, errors="coerce")
    return bool(converted.notna().mean() >= threshold)


def _is_date_like(series: pd.Series, threshold: float = 0.9) -> bool:
    non_null = series.dropna()
    if len(non_null) == 0:
        return False
    if pd.api.types.is_numeric_dtype(non_null):
        return False
    converted = pd.to_datetime(non_null, errors="coerce", format="mixed", dayfirst=True)
    return bool(converted.notna().mean() >= threshold)


def _is_pii_like(series: pd.Series, threshold: float = 0.3) -> bool:
    non_null = series.dropna()
    if len(non_null) == 0:
        return False
    cleaned = _clean_str(non_null)
    matches = cleaned.apply(lambda v: any(p.match(v.strip()) for p in PII_PATTERNS))
    return bool(matches.mean() >= threshold)


def _is_identifier_like(series: pd.Series, threshold: float = 0.9) -> bool:
    """Alphanumeric codes (order numbers, SKUs, refs) — letter prefix + digits,
    e.g. 'SO-178'. Requires a strong pattern match AND cardinality that's high
    relative to row count. Identifiers needn't be fully unique (an order
    number repeats once per line item), but low-cardinality columns (status
    codes, currency codes) are excluded since those aren't identifiers.
    """
    non_null = series.dropna()
    if len(non_null) == 0:
        return False
    cleaned = _clean_str(non_null).str.strip()
    match_ratio = cleaned.apply(lambda v: bool(ID_PATTERN.match(v))).mean()
    uniqueness_ratio = cleaned.nunique() / len(cleaned)
    return bool(match_ratio >= threshold and uniqueness_ratio >= 0.05)


def profile_column(series: pd.Series) -> dict:
    n = len(series)
    missing_count = int(series.isna().sum())

    date_like = _is_date_like(series)

    # If it's a date, don't check PII
    pii_like = False if date_like else _is_pii_like(series)

    # If it's PII, don't check identifier
    identifier_like = False if (date_like or pii_like) else _is_identifier_like(series)

    # If it's PII or an identifier, don't classify it as numeric
    numeric_like = False if (pii_like or identifier_like) else _is_numeric_like(series)

    if date_like:
        col_type = "date"
    elif pii_like:
        col_type = "pii"
    elif identifier_like:
        col_type = "identifier"
    elif numeric_like:
        col_type = "numeric"
    else:
        col_type = "text"

    result = {
        "missing_count": missing_count,
        "missing_pct": round((missing_count / n) * 100, 2) if n else 0.0,
        "cardinality": int(series.nunique(dropna=True)),
        "type": col_type,
        "is_numeric_like": numeric_like,
        "is_date_like": date_like,
        "is_pii_like": pii_like,
        "is_identifier_like": identifier_like,
    }

    if numeric_like:
        numeric = pd.to_numeric(series, errors="coerce")
        result["stats"] = {
            "min": float(numeric.min()) if numeric.notna().any() else None,
            "max": float(numeric.max()) if numeric.notna().any() else None,
            "mean": float(numeric.mean()) if numeric.notna().any() else None,
            "std": float(numeric.std()) if numeric.notna().any() else None,
        }

    return result


def profile_dataset(df: pd.DataFrame) -> dict:
    return {
        "n_rows": len(df),
        "n_columns": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1_000_000, 3),
        "columns": {col: profile_column(df[col]) for col in df.columns},
    }