"""
Completeness quality dimension.

Measures how much of the expected data is present.
"""

import pandas as pd


def column_completeness(series: pd.Series) -> dict:
    total = len(series)
    missing = int(series.isna().sum())

    score = (
        round(((total - missing) / total) * 100, 2)
        if total
        else 0.0
    )

    return {
        "missing": missing,
        "completeness_score": score,
    }


def dataset_completeness(df: pd.DataFrame) -> dict:
    columns = {}

    for col in df.columns:
        columns[col] = column_completeness(df[col])

    overall = round(
        sum(v["completeness_score"] for v in columns.values())
        / len(columns),
        2,
    )

    return {
        "overall_score": overall,
        "columns": columns,
    }