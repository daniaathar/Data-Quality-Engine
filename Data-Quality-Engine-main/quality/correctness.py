"""
Correctness quality dimension.

Checks whether values follow expected formats.
"""

import re

import pandas as pd

EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PHONE = re.compile(r"^\+?\d{10,13}$")
CNIC = re.compile(r"^\d{5}-\d{7}-\d$")
# Letter-prefixed codes like "SO-178", "PP-008702" — must be checked before
# CNIC, since CNIC's trigger condition ("contains a hyphen") also fires on
# identifier columns and previously misclassified them as bad CNICs.
IDENTIFIER = re.compile(r"^[A-Za-z]{1,8}-?\d[A-Za-z0-9-]*$")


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


def _valid_ratio(mask):
    if len(mask) == 0:
        return 100.0
    return round(mask.mean() * 100, 2)


def column_correctness(series: pd.Series) -> dict:
    non_null = series.dropna()

    if len(non_null) == 0:
        return {"correctness_score": 100.0}

    text = _clean_str(non_null)

    # Email
    if text.str.contains("@").mean() > 0.5:
        score = _valid_ratio(text.str.match(EMAIL))
        return {"type": "email", "correctness_score": score}

    # Phone
    if text.str.fullmatch(r"\+?\d+").mean() > 0.5:
        score = _valid_ratio(text.str.match(PHONE))
        return {"type": "phone", "correctness_score": score}

    # Identifier (e.g. "SO-178", "PP-008702") — check before CNIC so that
    # letter-prefixed codes don't get swept into the CNIC bucket just for
    # containing a hyphen. Requires both a strong pattern match and high
    # uniqueness, since IDs are (near-)unique per row.
    if text.str.contains("-").mean() > 0.5:
        id_match_ratio = text.apply(lambda v: bool(IDENTIFIER.match(v))).mean()
        uniqueness_ratio = text.nunique() / len(text)
        if id_match_ratio >= 0.9 and uniqueness_ratio >= 0.05:
            return {"type": "identifier", "correctness_score": round(id_match_ratio * 100, 2)}

    # CNIC
    if text.str.contains("-").mean() > 0.5:
        score = _valid_ratio(text.str.match(CNIC))
        return {"type": "cnic", "correctness_score": score}

    # Date
    converted = pd.to_datetime(
        non_null,
        errors="coerce",
        format="mixed",
        dayfirst=True,
    )

    if converted.notna().mean() >= 0.9:
        score = round(converted.notna().mean() * 100, 2)
        return {"type": "date", "correctness_score": score}

    # Numeric
    converted = pd.to_numeric(non_null, errors="coerce")

    if converted.notna().mean() >= 0.9:
        score = round(converted.notna().mean() * 100, 2)
        return {"type": "numeric", "correctness_score": score}

    return {
        "type": "text",
        "correctness_score": 100.0,
    }


def dataset_correctness(df: pd.DataFrame) -> dict:
    columns = {}

    for col in df.columns:
        columns[col] = column_correctness(df[col])

    overall = round(
        sum(v["correctness_score"] for v in columns.values())
        / len(columns),
        2,
    )

    return {
        "overall_score": overall,
        "columns": columns,
    }