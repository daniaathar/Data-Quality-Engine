"""
Reliability quality dimension.

Measures trustworthiness of the dataset.
"""

import pandas as pd


def dataset_reliability(df: pd.DataFrame) -> dict:
    total = len(df)

    duplicates = int(df.duplicated().sum())

    duplicate_rate = (
        (duplicates / total) * 100
        if total
        else 0.0
    )

    score = round(100 - duplicate_rate, 2)

    return {
        "duplicate_rows": duplicates,
        "duplicate_rate": round(duplicate_rate, 2),
        "reliability_score": score,
    }