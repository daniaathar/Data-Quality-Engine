"""
Outlier quality dimension.

Two complementary methods:
  - IQR: univariate, per-column. Cheap, interpretable bounds. Misses
    outliers that only look wrong in combination with another column.
  - KNN: multivariate. Flags rows whose average distance to their k
    nearest neighbors (in standardized numeric space) is unusually
    large — catches a row that looks fine on every column alone but
    is a weird combination (e.g. huge quantity + near-zero price).

Only columns the profiler classified as type == "numeric" are used.
Identifiers, dates stored as numbers, and status/flag codes are
numeric-dtype but not "quantities" — running IQR/KNN on them produces
meaningless flags (e.g. the newest order ID showing up as an outlier).
"""

import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def iqr_outliers(series: pd.Series, k: float = 1.5) -> dict:
    numeric = pd.to_numeric(series, errors="coerce").dropna()

    if len(numeric) < 4:
        return {
            "method": "iqr",
            "outlier_count": 0,
            "outlier_pct": 0.0,
            "lower_bound": None,
            "upper_bound": None,
            "outlier_index": [],
        }

    q1, q3 = numeric.quantile(0.25), numeric.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - k * iqr, q3 + k * iqr

    mask = (numeric < lower) | (numeric > upper)

    return {
        "method": "iqr",
        "outlier_count": int(mask.sum()),
        "outlier_pct": round(mask.mean() * 100, 2),
        "lower_bound": float(lower),
        "upper_bound": float(upper),
        "outlier_index": numeric[mask].index.tolist(),
    }


def knn_outliers(
    df: pd.DataFrame,
    numeric_cols: list,
    k: int = 5,
    contamination: float = 0.05,
) -> dict:
    if len(numeric_cols) < 2:
        return {
            "method": "knn",
            "outlier_count": 0,
            "outlier_pct": 0.0,
            "outlier_index": [],
            "note": "Needs at least 2 numeric columns for a meaningful distance metric",
        }

    data = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    data = data.dropna()  # KNN needs complete rows across all chosen columns

    if len(data) < k + 1:
        return {
            "method": "knn",
            "outlier_count": 0,
            "outlier_pct": 0.0,
            "outlier_index": [],
            "note": "Not enough complete rows to run KNN",
        }

    scaled = StandardScaler().fit_transform(data)

    # +1 because a point's nearest neighbor is always itself (distance 0)
    nn = NearestNeighbors(n_neighbors=k + 1)
    nn.fit(scaled)
    distances, _ = nn.kneighbors(scaled)
    avg_dist = distances[:, 1:].mean(axis=1)

    scores = pd.Series(avg_dist, index=data.index)
    threshold = scores.quantile(1 - contamination)
    mask = scores > threshold

    return {
        "method": "knn",
        "k": k,
        "contamination": contamination,
        "columns_used": numeric_cols,
        "outlier_count": int(mask.sum()),
        "outlier_pct": round(mask.mean() * 100, 2),
        "threshold_distance": float(threshold),
        "outlier_index": scores[mask].index.tolist(),
    }


def dataset_outliers(
    df: pd.DataFrame,
    profile: dict,
    knn_k: int = 5,
    knn_contamination: float = 0.05,
) -> dict:
    """
    profile: output of profiling.profiler.profile_dataset(df) — used to
    pick genuinely-numeric columns (excludes identifiers, flags, dates
    stored as numbers, etc.) instead of guessing dtypes from scratch.
    """
    numeric_cols = [
        col for col, stats in profile["columns"].items()
        if stats.get("type") == "numeric"
    ]

    iqr_results = {col: iqr_outliers(df[col]) for col in numeric_cols}
    knn_result = knn_outliers(df, numeric_cols, k=knn_k, contamination=knn_contamination)

    return {
        "numeric_columns_used": numeric_cols,
        "iqr": iqr_results,
        "knn": knn_result,
    }
