"""
Ingestion module — discovers and loads every Excel file in raw/,
automatically detecting each file's true header row.
"""

import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def detect_header_row(file_path: Path, max_rows: int = 20) -> int | None:
    """
    Scan the first `max_rows` rows and return the index of the row most
    likely to be the true header (highest non-empty + text-cell count).
    Returns None if no reasonable header row is found.
    """
    raw = pd.read_excel(file_path, header=None, nrows=max_rows)
    if raw.empty:
        return None

    scores = []
    for idx in range(len(raw)):
        row = raw.iloc[idx]
        non_empty_count = row.notna().sum()
        text_count = sum(isinstance(v, str) for v in row if pd.notna(v))
        scores.append(non_empty_count + text_count)

    if not scores or max(scores) == 0:
        return None
    return scores.index(max(scores))


def preview_header_detection(file_path: Path, max_header_rows: int = 20, preview_rows: int = 10):
    """
    For human-in-the-loop confirmation: detect the likely header row and
    return it alongside a raw (un-headered) preview of the first N rows,
    so a person can visually confirm before any typed loading happens.

    Returns (header_row, preview_df). header_row may be None if nothing
    looked header-like — in that case the person must supply one.
    """
    header_row = detect_header_row(file_path, max_rows=max_header_rows)
    preview_df = pd.read_excel(file_path, header=None, nrows=preview_rows)
    return header_row, preview_df


def load_with_confirmed_header(file_path: Path, header_row: int) -> pd.DataFrame:
    """
    Load a file using a specific header row — either the auto-detected
    row a human confirmed, or a row number a human typed in by hand.
    Same blank-row cleanup as load_single_excel, so both paths converge
    on the same shape of DataFrame before profiling/quality checks run.
    """
    df = pd.read_excel(file_path, header=header_row)
    df = df.dropna(axis=0, how="all")
    return df


def load_single_excel(file_path: Path, max_header_rows: int = 20) -> dict:
    """
    Load one Excel file with automatic header detection and blank-row
    cleanup. Never raises — always returns a result dict, so one bad
    file can't crash a batch run.
    """
    result = {"file": file_path.name, "status": "failed", "df": None,
              "header_row": None, "error": None}

    if not file_path.exists():
        result["error"] = "File not found"
        return result
    if file_path.stat().st_size == 0:
        result["error"] = "File is empty (0 bytes)"
        return result

    try:
        header_row = detect_header_row(file_path, max_rows=max_header_rows)
    except Exception as e:
        result["error"] = f"Could not scan for header row: {e}"
        return result

    if header_row is None:
        result["error"] = "Could not detect a header row"
        return result
    result["header_row"] = header_row

    try:
        df = pd.read_excel(file_path, header=header_row)
    except Exception as e:
        result["error"] = f"Failed to read file: {e}"
        return result

    # drop fully-blank rows — real Excel exports often have spacer rows
    df = df.dropna(axis=0, how="all")

    if df.empty:
        result["error"] = "DataFrame is empty after cleanup"
        return result

    result["df"] = df
    result["status"] = "success"
    return result


def load_all_excel_files(raw_dir: Path, max_header_rows: int = 20) -> dict:
    """
    Load every .xlsx file in raw_dir. Returns {filename: result_dict}.
    This is the automated entry point — no filenames are hardcoded.
    """
    excel_files = sorted(raw_dir.glob("*.xlsx"))
    if not excel_files:
        logger.warning(f"No .xlsx files found in {raw_dir.resolve()}")
        return {}

    results = {}
    for file_path in excel_files:
        if file_path.name.startswith("~$"):  # Excel lock/temp file
            continue
        logger.info(f"Processing: {file_path.name}")
        result = load_single_excel(file_path, max_header_rows=max_header_rows)
        results[file_path.name] = result

        if result["status"] == "success":
            logger.info(f"  -> OK. header_row={result['header_row']}, shape={result['df'].shape}")
        else:
            logger.error(f"  -> FAILED: {result['error']}")

    return results