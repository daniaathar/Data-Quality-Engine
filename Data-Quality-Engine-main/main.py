"""
Runs ingestion + profiling on every Excel file in raw/, automatically.
No filenames are hardcoded anywhere in this pipeline.
"""

from pathlib import Path

from ingestion.excel_reader import load_all_excel_files
from profiling.profiler import profile_dataset
from quality.completeness import dataset_completeness
from quality.correctness import dataset_correctness
from quality.reliability import dataset_reliability
from quality.outliers import dataset_outliers

RAW_DIR = Path(__file__).resolve().parent / "raw"



def print_profile(profile: dict):
    """Pretty-print one dataset profile."""

    print(f"Rows           : {profile['n_rows']}")
    print(f"Columns        : {profile['n_columns']}")
    print(f"Duplicate Rows : {profile['duplicate_rows']}")
    print(f"Memory Usage   : {profile['memory_usage_mb']} MB\n")

    print("=" * 120)
    print(
        f"{'Column':<30}"
        f"{'Type':>12}"
        f"{'Missing':>10}"
        f"{'Missing %':>12}"
        f"{'Cardinality':>14}"
        f"{'Numeric':>10}"
        f"{'Date':>8}"
        f"{'PII':>8}"
    )
    print("=" * 120)

    for col, stats in profile["columns"].items():
        print(
            f"{col:<30}"
            f"{stats.get('type', '-'):>12}"
            f"{stats['missing_count']:>10}"
            f"{stats['missing_pct']:>12.2f}"
            f"{stats['cardinality']:>14}"
            f"{str(stats['is_numeric_like']):>10}"
            f"{str(stats['is_date_like']):>8}"
            f"{str(stats['is_pii_like']):>8}"
        )

        if "stats" in stats:
            s = stats["stats"]

            min_val = f"{s['min']:.2f}" if s["min"] is not None else "-"
            max_val = f"{s['max']:.2f}" if s["max"] is not None else "-"
            mean_val = f"{s['mean']:.2f}" if s["mean"] is not None else "-"
            std_val = f"{s['std']:.2f}" if s["std"] is not None else "-"

            print(
                f"{'':30}"
                f"Min={min_val:<15}"
                f"Max={max_val:<15}"
                f"Mean={mean_val:<15}"
                f"Std={std_val}"
            )

    print("=" * 120)


def main():
    load_results = load_all_excel_files(RAW_DIR)

    succeeded = {
        k: v for k, v in load_results.items()
        if v["status"] == "success"
    }

    failed = {
        k: v for k, v in load_results.items()
        if v["status"] == "failed"
    }

    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)
    print(f"Successful Files : {len(succeeded)}")
    print(f"Failed Files     : {len(failed)}")

    if failed:
        print("\nFailures:")
        for name, res in failed.items():
            print(f"  - {name}: {res['error']}")

    profiles = {}

    for filename, result in succeeded.items():
        df = result["df"]

        # Profiling
        profile = profile_dataset(df)
        profiles[filename] = profile

        # Data Quality Metrics
        completeness = dataset_completeness(df)
        correctness = dataset_correctness(df)
        reliability = dataset_reliability(df)
        outliers = dataset_outliers(df, profile)

        print("\n" + "#" * 120)
        print(f"DATASET: {filename}")
        print("#" * 120)

        # Print profiling report
        print_profile(profile)

        print("\nDATA QUALITY SUMMARY")
        print("-" * 50)
        print(f"Completeness : {completeness['overall_score']}%  (Data present)")
        print(f"Correctness  : {correctness['overall_score']}%  (Valid format)")
        print(f"Reliability  : {reliability['reliability_score']}%  (Duplicate-based)")

        print("\nOUTLIERS (IQR, per column)")
        print("-" * 50)
        for col, res in outliers["iqr"].items():
            if res["outlier_count"] > 0:
                print(f"  {col:<25} {res['outlier_count']:>6} outliers ({res['outlier_pct']}%)"
                      f"  bounds=[{res['lower_bound']:.2f}, {res['upper_bound']:.2f}]")

        knn = outliers["knn"]
        print("\nOUTLIERS (KNN, multivariate)")
        print("-" * 50)
        if "note" in knn:
            print(f"  Skipped: {knn['note']}")
        else:
            print(f"  columns used : {knn['columns_used']}")
            print(f"  k            : {knn['k']}")
            print(f"  flagged      : {knn['outlier_count']} rows ({knn['outlier_pct']}%)")


    return load_results, profiles


if __name__ == "__main__":
    main()