"""
===============================================================================
SARGAWATCH STEP 94
MARIDA TRAIN + VALIDATION ERROR DIAGNOSIS
===============================================================================

PURPOSE
-------
Diagnose model behavior using ONLY MARIDA TRAIN and VALIDATION results.

SCIENTIFIC SAFETY MODE
----------------------
- Read-only diagnostic analysis
- Existing labels preserved
- No labels created
- No labels modified
- No environmental values created
- No synthetic values
- No imputation
- No interpolation
- No spatial averaging
- No temporal interpolation
- No TEST threshold tuning
- No TEST-based model selection
- No retraining
- No parameter optimization
- Official MARIDA TEST is NOT used

STEP 87 AUTHORITY
-----------------
The probability threshold is read ONLY from:

    step87_marida/step87_sargassum_learning_results.json
        -> probability_calibration
        -> threshold

The optional Step 87 summary is used only as a consistency check.

STEP 94 INPUT
-------------
Preferred source:
    step87_marida/step87_patch_level_results.csv

If that file is unavailable, the script searches the Step 87 directory
for a suitable patch-level CSV.

IMPORTANT
---------
This step diagnoses TRAIN/VALIDATION behavior. It does not select a new
threshold and does not change the Step 87 threshold.

===============================================================================
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd


# =============================================================================
# PATHS
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed_data"

STEP87_DIR = PROCESSED_DIR / "step87_marida"
STEP94_DIR = PROCESSED_DIR / "step94_marida"

STEP87_RESULTS_PATH = (
    STEP87_DIR / "step87_sargassum_learning_results.json"
)

STEP87_SUMMARY_PATH = (
    STEP87_DIR / "step87_learning_summary.json"
)

STEP87_PATCH_CSV_PATH = (
    STEP87_DIR / "step87_patch_level_results.csv"
)

OUTPUT_SUMMARY_JSON = (
    STEP94_DIR / "step94_marida_train_validation_error_diagnosis.json"
)

OUTPUT_PATCH_CSV = (
    STEP94_DIR / "step94_train_validation_patch_diagnosis.csv"
)

OUTPUT_SPLIT_CSV = (
    STEP94_DIR / "step94_error_by_split.csv"
)

OUTPUT_PROBABILITY_CSV = (
    STEP94_DIR / "step94_error_by_probability_range.csv"
)

OUTPUT_FLAGS_CSV = (
    STEP94_DIR / "step94_train_validation_diagnostic_flags.csv"
)

OUTPUT_AUDIT_JSON = (
    STEP94_DIR / "step94_audit.json"
)


# =============================================================================
# CONSTANTS
# =============================================================================

ALLOWED_SPLITS = {"train", "validation", "val"}
TEST_SPLITS = {"test", "testing"}

EPS = 1e-12

PROBABILITY_BINS = [
    (-math.inf, 0.02, "< 0.020"),
    (0.02, 0.03, "[0.020, 0.030)"),
    (0.03, 0.07, "[0.030, 0.070)"),
    (0.07, 0.12, "[0.070, 0.120)"),
    (0.12, math.inf, ">= 0.120"),
]


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def print_section(number: int, title: str) -> None:
    print("\n" + "-" * 78)
    print(f"{number}. {title}")
    print("-" * 78)


def ensure_output_dir() -> None:
    STEP94_DIR.mkdir(parents=True, exist_ok=True)


def fail(message: str) -> None:
    raise RuntimeError(message)


def normalize_split(value: Any) -> str:
    if value is None:
        return ""

    text = str(value).strip().lower()

    aliases = {
        "val": "validation",
        "valid": "validation",
        "validation": "validation",
        "train": "train",
        "training": "train",
        "test": "test",
        "testing": "test",
    }

    return aliases.get(text, text)


def as_bool(value: Any) -> Optional[bool]:
    if pd.isna(value):
        return None

    if isinstance(value, bool):
        return value

    text = str(value).strip().lower()

    if text in {"true", "1", "yes", "y", "positive"}:
        return True

    if text in {"false", "0", "no", "n", "negative"}:
        return False

    return None


def numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce")


def find_column(
    df: pd.DataFrame,
    candidates: list[str],
) -> Optional[str]:
    lower_map = {str(c).strip().lower(): c for c in df.columns}

    for candidate in candidates:
        key = candidate.strip().lower()
        if key in lower_map:
            return lower_map[key]

    return None


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        fail(f"Required JSON file not found:\n  {path}")

    try:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception as exc:
        fail(f"Could not read JSON file:\n  {path}\nError: {exc}")

    if not isinstance(obj, dict):
        fail(f"Expected JSON object at:\n  {path}")

    return obj


def discover_patch_csv() -> Path:
    if STEP87_PATCH_CSV_PATH.exists():
        return STEP87_PATCH_CSV_PATH

    candidates = sorted(
        STEP87_DIR.glob("*.csv"),
        key=lambda p: p.name.lower(),
    )

    preferred = []
    for path in candidates:
        name = path.name.lower()

        if "patch" in name and (
            "result" in name
            or "learning" in name
            or "sargassum" in name
        ):
            preferred.append(path)

    if preferred:
        return preferred[0]

    if candidates:
        # Do not blindly use an arbitrary CSV. Check its columns.
        for path in candidates:
            try:
                sample = pd.read_csv(path, nrows=5)
            except Exception:
                continue

            split_col = find_column(
                sample,
                ["split", "dataset_split", "set"],
            )

            prob_col = find_column(
                sample,
                [
                    "max_sargassum_probability",
                    "max_probability",
                    "sargassum_probability",
                ],
            )

            actual_col = find_column(
                sample,
                [
                    "actual_sargassum_present",
                    "actual_sargassum_present_parsed",
                    "actual_present",
                ],
            )

            if split_col and prob_col and actual_col:
                return path

    fail(
        "Could not locate a suitable STEP 87 patch-level CSV.\n\n"
        f"Expected:\n  {STEP87_PATCH_CSV_PATH}\n\n"
        f"STEP 87 directory:\n  {STEP87_DIR}"
    )


def get_authoritative_threshold(
    results: dict[str, Any],
    summary: Optional[dict[str, Any]],
) -> tuple[float, str]:
    """
    Read ONLY the authoritative Step 87 threshold.

    Primary authority:
        results["probability_calibration"]["threshold"]

    Optional cross-check:
        summary["probability_threshold"]

    No recursive threshold search is performed.
    """

    calibration = results.get("probability_calibration")

    if not isinstance(calibration, dict):
        fail(
            "STEP 87 results do not contain the required "
            "'probability_calibration' object."
        )

    if "threshold" not in calibration:
        fail(
            "STEP 87 results do not contain the authoritative "
            "'probability_calibration.threshold'."
        )

    raw = calibration["threshold"]

    try:
        threshold = float(raw)
    except Exception:
        fail(
            "STEP 87 probability_calibration.threshold is not numeric: "
            f"{raw!r}"
        )

    if not math.isfinite(threshold):
        fail(
            "STEP 87 probability_calibration.threshold is not finite."
        )

    if threshold < 0.0 or threshold > 1.0:
        fail(
            "STEP 87 probability threshold is outside [0, 1]: "
            f"{threshold}"
        )

    if summary is not None:
        summary_raw = summary.get("probability_threshold")

        if summary_raw is not None:
            try:
                summary_threshold = float(summary_raw)
            except Exception:
                fail(
                    "STEP 87 summary probability_threshold is not numeric."
                )

            if not math.isclose(
                threshold,
                summary_threshold,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                fail(
                    "STEP 87 results threshold does not match STEP 87 "
                    "summary threshold.\n"
                    f"Results threshold : {threshold:.12f}\n"
                    f"Summary threshold : {summary_threshold:.12f}"
                )

            print("PASS: STEP 87 results threshold matches STEP 87 summary.")

    return threshold, "STEP87_RESULTS.probability_calibration.threshold"


def infer_columns(df: pd.DataFrame) -> dict[str, Optional[str]]:
    return {
        "split": find_column(
            df,
            ["split", "dataset_split", "set", "dataset"],
        ),

        "patch_id": find_column(
            df,
            ["patch_id", "patch", "id"],
        ),

        "manifest_index": find_column(
            df,
            ["manifest_index", "manifest_idx", "index"],
        ),

        "actual": find_column(
            df,
            [
                "actual_sargassum_present",
                "actual_sargassum_present_parsed",
                "actual_present",
                "sargassum_present_actual",
            ],
        ),

        "predicted_threshold": find_column(
            df,
            [
                "predicted_sargassum_present_probability_threshold",
                "predicted_sargassum_present_probability_threshold_parsed",
                "predicted_sargassum_present_threshold",
                "predicted_sargassum_threshold",
            ],
        ),

        "predicted_hard": find_column(
            df,
            [
                "predicted_sargassum_present_hard_argmax",
                "predicted_sargassum_present_hard_argmax_parsed",
                "predicted_sargassum_hard",
            ],
        ),

        "max_probability": find_column(
            df,
            [
                "max_sargassum_probability",
                "max_probability",
                "sargassum_max_probability",
            ],
        ),

        "mean_probability": find_column(
            df,
            [
                "mean_sargassum_probability",
                "mean_probability",
                "sargassum_mean_probability",
            ],
        ),

        "probability_margin": find_column(
            df,
            [
                "probability_margin",
                "sargassum_probability_margin",
                "mean_probability_margin",
            ],
        ),
    }


def require_columns(
    columns: dict[str, Optional[str]],
    required: list[str],
) -> None:
    missing = [
        name for name in required
        if columns.get(name) is None
    ]

    if missing:
        fail(
            "STEP 87 patch-level CSV is missing required information:\n"
            + "\n".join(f"  - {name}" for name in missing)
            + "\n\n"
            f"Available columns:\n  {list(columns.values())}"
        )


def parse_actual_labels(
    df: pd.DataFrame,
    actual_col: str,
) -> pd.Series:
    raw = df[actual_col]

    parsed = raw.map(as_bool)

    if parsed.notna().all():
        return parsed.astype(bool)

    numeric = pd.to_numeric(raw, errors="coerce")

    numeric_bool = numeric.map(
        lambda x: True if x > 0 else False if x == 0 else np.nan
    )

    combined = parsed.copy()

    missing = combined.isna()
    combined.loc[missing] = numeric_bool.loc[missing]

    if combined.isna().any():
        bad = raw[combined.isna()].head(10).tolist()
        fail(
            "Could not parse all actual Sargassum labels.\n"
            f"Unrecognized examples: {bad}"
        )

    return combined.astype(bool)


def parse_predicted_labels(
    df: pd.DataFrame,
    predicted_col: str,
) -> pd.Series:
    raw = df[predicted_col]

    parsed = raw.map(as_bool)

    if parsed.notna().all():
        return parsed.astype(bool)

    numeric = pd.to_numeric(raw, errors="coerce")

    numeric_bool = numeric.map(
        lambda x: True if x > 0 else False if x == 0 else np.nan
    )

    combined = parsed.copy()

    missing = combined.isna()
    combined.loc[missing] = numeric_bool.loc[missing]

    if combined.isna().any():
        bad = raw[combined.isna()].head(10).tolist()
        fail(
            "Could not parse all threshold prediction labels.\n"
            f"Unrecognized examples: {bad}"
        )

    return combined.astype(bool)


def calculate_confusion(
    actual: pd.Series,
    predicted: pd.Series,
) -> dict[str, int]:
    tp = int(((actual == True) & (predicted == True)).sum())
    tn = int(((actual == False) & (predicted == False)).sum())
    fp = int(((actual == False) & (predicted == True)).sum())
    fn = int(((actual == True) & (predicted == False)).sum())

    return {
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


def safe_div(
    numerator: float,
    denominator: float,
) -> Optional[float]:
    if denominator == 0:
        return None

    return float(numerator / denominator)


def metrics_from_confusion(
    cm: dict[str, int],
) -> dict[str, Optional[float]]:
    tp = cm["true_positive"]
    tn = cm["true_negative"]
    fp = cm["false_positive"]
    fn = cm["false_negative"]

    total = tp + tn + fp + fn

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    accuracy = safe_div(tp + tn, total)

    if precision is None or recall is None or precision + recall == 0:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "error_rate": safe_div(fp + fn, total),
        "false_positive_rate": safe_div(fp, fp + tn),
        "false_negative_rate": safe_div(fn, fn + tp),
        "predicted_positive_rate": safe_div(tp + fp, total),
        "predicted_negative_rate": safe_div(tn + fn, total),
    }


def probability_range(
    value: float,
) -> str:
    for low, high, label in PROBABILITY_BINS:
        if low <= value < high:
            return label

    return "UNCLASSIFIED"


def distribution_stats(
    values: pd.Series,
) -> dict[str, Optional[float]]:
    clean = pd.to_numeric(values, errors="coerce").dropna()

    if clean.empty:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
        }

    return {
        "count": int(clean.size),
        "mean": float(clean.mean()),
        "median": float(clean.median()),
        "std": float(clean.std(ddof=1)) if clean.size > 1 else 0.0,
        "min": float(clean.min()),
        "max": float(clean.max()),
    }


def group_distribution(
    df: pd.DataFrame,
    probability_col: str,
    actual: pd.Series,
) -> dict[str, Any]:
    result: dict[str, Any] = {}

    values = pd.to_numeric(df[probability_col], errors="coerce")

    result["all"] = distribution_stats(values)

    result["actual_sargassum"] = distribution_stats(
        values[actual]
    )

    result["actual_non_sargassum"] = distribution_stats(
        values[~actual]
    )

    positive_mean = result["actual_sargassum"]["mean"]
    negative_mean = result["actual_non_sargassum"]["mean"]

    if positive_mean is not None and negative_mean is not None:
        result["mean_separation"] = float(
            positive_mean - negative_mean
        )
        result["absolute_mean_separation"] = float(
            abs(positive_mean - negative_mean)
        )
    else:
        result["mean_separation"] = None
        result["absolute_mean_separation"] = None

    return result


def probability_range_summary(
    df: pd.DataFrame,
    actual_col_internal: str,
    predicted_col_internal: str,
    probability_col_internal: str,
    threshold: float,
) -> pd.DataFrame:

    work = df.copy()

    work["__probability_range"] = work[
        probability_col_internal
    ].map(probability_range)

    rows = []

    ordered_labels = [x[2] for x in PROBABILITY_BINS]

    for label in ordered_labels:
        subset = work[
            work["__probability_range"] == label
        ]

        if subset.empty:
            continue

        actual = subset[actual_col_internal].astype(bool)
        predicted = subset[predicted_col_internal].astype(bool)

        cm = calculate_confusion(actual, predicted)
        metrics = metrics_from_confusion(cm)

        probs = pd.to_numeric(
            subset[probability_col_internal],
            errors="coerce",
        ).dropna()

        rows.append(
            {
                "probability_range": label,
                "total_patches": int(len(subset)),
                **cm,
                "errors": cm["false_positive"] + cm["false_negative"],
                **metrics,
                "mean_max_sargassum_probability": (
                    float(probs.mean())
                    if not probs.empty else None
                ),
                "median_max_sargassum_probability": (
                    float(probs.median())
                    if not probs.empty else None
                ),
                "threshold": float(threshold),
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    print_header(
        "SARGAWATCH STEP 94\n"
        "MARIDA TRAIN + VALIDATION ERROR DIAGNOSIS"
    )

    print("\nSCIENTIFIC SAFETY MODE\n")
    print("  Read-only diagnostic analysis")
    print("  Existing labels preserved")
    print("  No labels created")
    print("  No labels modified")
    print("  No environmental values created")
    print("  No synthetic values")
    print("  No imputation")
    print("  No interpolation")
    print("  No spatial averaging")
    print("  No temporal interpolation")
    print("  No TEST threshold tuning")
    print("  No TEST-based model selection")
    print("  No retraining")
    print("  No parameter optimization")
    print("  Official MARIDA TEST is NOT used")

    ensure_output_dir()

    # -------------------------------------------------------------------------
    # 1. CHECK STEP 87
    # -------------------------------------------------------------------------
    print_section(
        1,
        "CHECKING STEP 87 AUTHORITATIVE RESULTS",
    )

    if not STEP87_RESULTS_PATH.exists():
        fail(
            "STEP 87 authoritative results file not found:\n"
            f"  {STEP87_RESULTS_PATH}"
        )

    print("PASS: STEP87_RESULTS")
    print(f"  {STEP87_RESULTS_PATH}")

    step87_results = load_json(STEP87_RESULTS_PATH)

    step87_summary = None

    if STEP87_SUMMARY_PATH.exists():
        print("PASS: STEP87_SUMMARY")
        print(f"  {STEP87_SUMMARY_PATH}")
        step87_summary = load_json(STEP87_SUMMARY_PATH)
    else:
        print("WARNING: STEP87 summary file not found.")
        print("Threshold will be verified from authoritative results only.")

    # -------------------------------------------------------------------------
    # 2. VERIFY AUTHORITATIVE THRESHOLD
    # -------------------------------------------------------------------------
    print_section(
        2,
        "VERIFYING STEP 87 TRAIN-ONLY THRESHOLD",
    )

    threshold, threshold_source = get_authoritative_threshold(
        step87_results,
        step87_summary,
    )

    print(
        f"STEP 87 probability threshold : {threshold:.6f}"
    )
    print("PASS: STEP 87 TRAIN-ONLY threshold verified.")
    print(f"Threshold source               : {threshold_source}")

    # -------------------------------------------------------------------------
    # 3. LOAD STEP 87 PATCH RESULTS
    # -------------------------------------------------------------------------
    print_section(
        3,
        "LOADING STEP 87 PATCH-LEVEL RESULTS",
    )

    patch_csv = discover_patch_csv()

    print("STEP 87 patch source:")
    print(f"  {patch_csv}")

    try:
        df = pd.read_csv(patch_csv)
    except Exception as exc:
        fail(
            "Could not read STEP 87 patch-level CSV.\n"
            f"File: {patch_csv}\n"
            f"Error: {exc}"
        )

    if df.empty:
        fail("STEP 87 patch-level CSV is empty.")

    print(f"PASS: STEP 87 patch rows loaded: {len(df)}")

    # -------------------------------------------------------------------------
    # 4. INFER REQUIRED COLUMNS
    # -------------------------------------------------------------------------
    print_section(
        4,
        "VALIDATING TRAIN/VALIDATION INPUT COLUMNS",
    )

    columns = infer_columns(df)

    print("Detected columns:")
    for key, value in columns.items():
        print(f"  {key:24s}: {value}")

    require_columns(
        columns,
        [
            "split",
            "actual",
            "predicted_threshold",
            "max_probability",
        ],
    )

    split_col = columns["split"]
    actual_col = columns["actual"]
    predicted_col = columns["predicted_threshold"]
    probability_col = columns["max_probability"]

    assert split_col is not None
    assert actual_col is not None
    assert predicted_col is not None
    assert probability_col is not None

    # -------------------------------------------------------------------------
    # 5. EXCLUDE TEST STRICTLY
    # -------------------------------------------------------------------------
    print_section(
        5,
        "ENFORCING TRAIN/VALIDATION-ONLY ANALYSIS",
    )

    df["__normalized_split"] = df[split_col].map(normalize_split)

    test_rows = df[
        df["__normalized_split"].isin(TEST_SPLITS)
    ].copy()

    if not test_rows.empty:
        print(
            "WARNING: STEP 87 patch CSV contains TEST rows."
        )
        print(
            f"TEST rows detected : {len(test_rows)}"
        )
        print(
            "Those rows are excluded from all STEP 94 calculations."
        )

    work = df[
        df["__normalized_split"].isin(
            {"train", "validation"}
        )
    ].copy()

    if work.empty:
        fail(
            "No TRAIN or VALIDATION rows were found in STEP 87 "
            "patch-level results."
        )

    print(
        f"TRAIN + VALIDATION rows retained : {len(work)}"
    )

    print(
        "PASS: Official TEST rows are excluded from Step 94."
    )

    # -------------------------------------------------------------------------
    # 6. PARSE LABELS AND PREDICTIONS
    # -------------------------------------------------------------------------
    print_section(
        6,
        "PARSING EXISTING LABELS AND STEP 87 THRESHOLD PREDICTIONS",
    )

    work["actual_sargassum"] = parse_actual_labels(
        work,
        actual_col,
    )

    work["predicted_threshold"] = parse_predicted_labels(
        work,
        predicted_col,
    )

    work["max_probability"] = pd.to_numeric(
        work[probability_col],
        errors="coerce",
    )

    if work["max_probability"].isna().any():
        fail(
            "Missing/non-numeric max Sargassum probability values "
            "were found in TRAIN/VALIDATION rows."
        )

    if (
        (work["max_probability"] < 0).any()
        or (work["max_probability"] > 1).any()
    ):
        fail(
            "Sargassum probability values outside [0, 1] were found."
        )

    print("PASS: Existing labels parsed.")
    print("PASS: Existing Step 87 threshold predictions parsed.")
    print("PASS: Probability values validated.")

    # -------------------------------------------------------------------------
    # 7. VERIFY PREDICTIONS AGAINST IMMUTABLE STEP 87 THRESHOLD
    # -------------------------------------------------------------------------
    print_section(
        7,
        "VALIDATING STEP 87 THRESHOLD PREDICTIONS",
    )

    expected_prediction = (
        work["max_probability"] >= threshold
    )

    mismatches = int(
        (
            work["predicted_threshold"].astype(bool)
            != expected_prediction.astype(bool)
        ).sum()
    )

    print(
        f"Authoritative STEP 87 threshold : {threshold:.6f}"
    )
    print(
        f"TRAIN/VALIDATION rows checked    : {len(work)}"
    )
    print(
        f"Threshold prediction mismatches  : {mismatches}"
    )

    if mismatches != 0:
        fail(
            "STEP 87 threshold predictions do not match the "
            "authoritative STEP 87 threshold.\n"
            f"Mismatches: {mismatches}"
        )

    print(
        "PASS: STEP 87 TRAIN/VALIDATION threshold predictions "
        "match the immutable threshold."
    )

    # -------------------------------------------------------------------------
    # 8. CONFUSION MATRIX BY SPLIT
    # -------------------------------------------------------------------------
    print_section(
        8,
        "BUILDING TRAIN/VALIDATION CONFUSION MATRICES",
    )

    split_rows = []

    for split_name in ["train", "validation"]:
        subset = work[
            work["__normalized_split"] == split_name
        ].copy()

        if subset.empty:
            continue

        actual = subset["actual_sargassum"].astype(bool)
        predicted = subset["predicted_threshold"].astype(bool)

        cm = calculate_confusion(actual, predicted)
        metrics = metrics_from_confusion(cm)

        split_rows.append(
            {
                "split": split_name,
                "total_patches": int(len(subset)),
                **cm,
                "errors": (
                    cm["false_positive"]
                    + cm["false_negative"]
                ),
                **metrics,
            }
        )

    split_summary = pd.DataFrame(split_rows)

    if split_summary.empty:
        fail("Could not build TRAIN/VALIDATION split summary.")

    print(split_summary.to_string(index=False))

    # -------------------------------------------------------------------------
    # 9. PROBABILITY DISTRIBUTION
    # -------------------------------------------------------------------------
    print_section(
        9,
        "ANALYZING SARGASSUM PROBABILITY SEPARATION",
    )

    distribution = group_distribution(
        work,
        "max_probability",
        work["actual_sargassum"],
    )

    print("ALL TRAIN/VALIDATION:")
    print(
        f"  Count  : {distribution['all']['count']}"
    )
    print(
        f"  Mean   : {distribution['all']['mean']}"
    )
    print(
        f"  Median : {distribution['all']['median']}"
    )
    print(
        f"  Min    : {distribution['all']['min']}"
    )
    print(
        f"  Max    : {distribution['all']['max']}"
    )

    print("\nACTUAL SARGASSUM:")
    print(
        f"  Count  : {distribution['actual_sargassum']['count']}"
    )
    print(
        f"  Mean   : {distribution['actual_sargassum']['mean']}"
    )
    print(
        f"  Median : {distribution['actual_sargassum']['median']}"
    )

    print("\nACTUAL NON-SARGASSUM:")
    print(
        f"  Count  : {distribution['actual_non_sargassum']['count']}"
    )
    print(
        f"  Mean   : {distribution['actual_non_sargassum']['mean']}"
    )
    print(
        f"  Median : {distribution['actual_non_sargassum']['median']}"
    )

    print(
        "\nMean probability separation : "
        f"{distribution['mean_separation']}"
    )

    # -------------------------------------------------------------------------
    # 10. THRESHOLD PROXIMITY
    # -------------------------------------------------------------------------
    print_section(
        10,
        "DESCRIPTIVE THRESHOLD-PROXIMITY ANALYSIS",
    )

    work["probability_distance_from_threshold"] = (
        work["max_probability"] - threshold
    )

    work["absolute_probability_distance_from_threshold"] = (
        work["max_probability"] - threshold
    ).abs()

    within_005 = int(
        (
            work[
                "absolute_probability_distance_from_threshold"
            ] <= 0.05
        ).sum()
    )

    within_010 = int(
        (
            work[
                "absolute_probability_distance_from_threshold"
            ] <= 0.10
        ).sum()
    )

    above_threshold = int(
        (
            work["max_probability"] >= threshold
        ).sum()
    )

    predicted_positive_rate = safe_div(
        above_threshold,
        len(work),
    )

    print(
        f"Patches within ±0.05 of threshold : "
        f"{within_005}/{len(work)}"
    )

    print(
        f"Patches within ±0.10 of threshold : "
        f"{within_010}/{len(work)}"
    )

    print(
        f"Predicted positive patches         : "
        f"{above_threshold}/{len(work)}"
    )

    print(
        f"Predicted positive rate            : "
        f"{predicted_positive_rate}"
    )

    # -------------------------------------------------------------------------
    # 11. PROBABILITY RANGE ERROR SUMMARY
    # -------------------------------------------------------------------------
    print_section(
        11,
        "ERROR SUMMARY BY PROBABILITY RANGE",
    )

    probability_summary = probability_range_summary(
        work,
        "actual_sargassum",
        "predicted_threshold",
        "max_probability",
        threshold,
    )

    if probability_summary.empty:
        print("WARNING: No probability-range rows were generated.")
    else:
        print(
            probability_summary.to_string(index=False)
        )

    # -------------------------------------------------------------------------
    # 12. PATCH-LEVEL DIAGNOSIS
    # -------------------------------------------------------------------------
    print_section(
        12,
        "BUILDING PATCH-LEVEL TRAIN/VALIDATION DIAGNOSIS",
    )

    work["error_type"] = np.select(
        [
            (
                work["actual_sargassum"]
                & work["predicted_threshold"]
            ),
            (
                ~work["actual_sargassum"]
                & ~work["predicted_threshold"]
            ),
            (
                ~work["actual_sargassum"]
                & work["predicted_threshold"]
            ),
            (
                work["actual_sargassum"]
                & ~work["predicted_threshold"]
            ),
        ],
        [
            "TRUE_POSITIVE",
            "TRUE_NEGATIVE",
            "FALSE_POSITIVE",
            "FALSE_NEGATIVE",
        ],
        default="UNKNOWN",
    )

    error_counts = (
        work["error_type"]
        .value_counts()
        .to_dict()
    )

    print(
        f"TRUE_POSITIVE  : {error_counts.get('TRUE_POSITIVE', 0)}"
    )
    print(
        f"TRUE_NEGATIVE  : {error_counts.get('TRUE_NEGATIVE', 0)}"
    )
    print(
        f"FALSE_POSITIVE : {error_counts.get('FALSE_POSITIVE', 0)}"
    )
    print(
        f"FALSE_NEGATIVE : {error_counts.get('FALSE_NEGATIVE', 0)}"
    )
    print(
        f"UNKNOWN        : {error_counts.get('UNKNOWN', 0)}"
    )

    # -------------------------------------------------------------------------
    # 13. DIAGNOSTIC FLAGS
    # -------------------------------------------------------------------------
    print_section(
        13,
        "BUILDING TRAIN/VALIDATION DIAGNOSTIC FLAGS",
    )

    total = len(work)
    tp = error_counts.get("TRUE_POSITIVE", 0)
    tn = error_counts.get("TRUE_NEGATIVE", 0)
    fp = error_counts.get("FALSE_POSITIVE", 0)
    fn = error_counts.get("FALSE_NEGATIVE", 0)

    actual_positive = tp + fn
    actual_negative = tn + fp

    false_positive_rate = safe_div(
        fp,
        actual_negative,
    )

    false_negative_rate = safe_div(
        fn,
        actual_positive,
    )

    if (
        distribution["actual_sargassum"]["mean"] is not None
        and distribution["actual_non_sargassum"]["mean"] is not None
    ):
        separation = abs(
            distribution["actual_sargassum"]["mean"]
            - distribution["actual_non_sargassum"]["mean"]
        )
    else:
        separation = None

    flags = []

    # Positive prediction dominance
    predicted_positive = tp + fp
    positive_rate = safe_div(predicted_positive, total)

    if positive_rate is not None and positive_rate >= 0.90:
        flags.append(
            {
                "flag": "TRAIN_VALIDATION_POSITIVE_PREDICTION_DOMINANCE",
                "severity": "HIGH",
                "value": positive_rate,
                "denominator": total,
                "interpretation": (
                    "At least 90% of TRAIN/VALIDATION patches are "
                    "predicted positive under the immutable STEP 87 "
                    "threshold."
                ),
            }
        )
    elif positive_rate is not None and positive_rate >= 0.75:
        flags.append(
            {
                "flag": "TRAIN_VALIDATION_POSITIVE_PREDICTION_ELEVATION",
                "severity": "MEDIUM",
                "value": positive_rate,
                "denominator": total,
                "interpretation": (
                    "A high proportion of TRAIN/VALIDATION patches "
                    "are predicted positive under the immutable "
                    "STEP 87 threshold."
                ),
            }
        )
    else:
        flags.append(
            {
                "flag": "TRAIN_VALIDATION_POSITIVE_PREDICTION_DOMINANCE",
                "severity": "PASS",
                "value": positive_rate,
                "denominator": total,
                "interpretation": (
                    "Positive prediction rate is not descriptively "
                    "dominant under the immutable STEP 87 threshold."
                ),
            }
        )

    # False positives
    if false_positive_rate is not None and false_positive_rate >= 0.90:
        fp_severity = "HIGH"
    elif false_positive_rate is not None and false_positive_rate >= 0.50:
        fp_severity = "MEDIUM"
    else:
        fp_severity = "PASS"

    flags.append(
        {
            "flag": "FALSE_POSITIVE_RATE",
            "severity": fp_severity,
            "value": false_positive_rate,
            "denominator": actual_negative,
            "interpretation": (
                "Descriptive false-positive rate among actual "
                "non-Sargassum TRAIN/VALIDATION patches."
            ),
        }
    )

    # False negatives
    if false_negative_rate is None:
        fn_severity = "UNAVAILABLE"
    elif false_negative_rate == 0:
        fn_severity = "PASS"
    elif false_negative_rate >= 0.50:
        fn_severity = "HIGH"
    else:
        fn_severity = "MEDIUM"

    flags.append(
        {
            "flag": "FALSE_NEGATIVE_RATE",
            "severity": fn_severity,
            "value": false_negative_rate,
            "denominator": actual_positive,
            "interpretation": (
                "Descriptive false-negative rate among actual "
                "Sargassum TRAIN/VALIDATION patches."
            ),
        }
    )

    # Probability separation
    if separation is None:
        separation_severity = "UNAVAILABLE"
    elif separation < 0.01:
        separation_severity = "HIGH"
    elif separation < 0.03:
        separation_severity = "MEDIUM"
    else:
        separation_severity = "INFO"

    flags.append(
        {
            "flag": "PROBABILITY_MEAN_SEPARATION",
            "severity": separation_severity,
            "value": separation,
            "denominator": total,
            "interpretation": (
                "Absolute difference between mean maximum "
                "Sargassum probability for actual positive and "
                "actual negative TRAIN/VALIDATION patches. "
                "This is descriptive and does not establish cause."
            ),
        }
    )

    # Near threshold
    near_005_rate = safe_div(within_005, total)

    flags.append(
        {
            "flag": "PATCHES_WITHIN_0_05_OF_THRESHOLD",
            "severity": "INFO",
            "value": within_005,
            "denominator": total,
            "interpretation": (
                "Descriptive count of TRAIN/VALIDATION patches "
                "whose maximum Sargassum probability lies within "
                "±0.05 of the immutable STEP 87 threshold "
                f"{threshold:.3f}."
            ),
        }
    )

    flags.append(
        {
            "flag": "PATCHES_WITHIN_0_10_OF_THRESHOLD",
            "severity": "INFO",
            "value": within_010,
            "denominator": total,
            "interpretation": (
                "Descriptive count of TRAIN/VALIDATION patches "
                "whose maximum Sargassum probability lies within "
                "±0.10 of the immutable STEP 87 threshold "
                f"{threshold:.3f}."
            ),
        }
    )

    flags_df = pd.DataFrame(flags)

    print(flags_df.to_string(index=False))

    # -------------------------------------------------------------------------
    # 14. TRAIN VS VALIDATION CONSISTENCY
    # -------------------------------------------------------------------------
    print_section(
        14,
        "CHECKING TRAIN VS VALIDATION DIAGNOSTIC CONSISTENCY",
    )

    train_stats = distribution_stats(
        work.loc[
            work["__normalized_split"] == "train",
            "max_probability",
        ]
    )

    validation_stats = distribution_stats(
        work.loc[
            work["__normalized_split"] == "validation",
            "max_probability",
        ]
    )

    train_positive = int(
        (
            work[
                work["__normalized_split"] == "train"
            ]["predicted_threshold"]
        ).sum()
    )

    validation_positive = int(
        (
            work[
                work["__normalized_split"] == "validation"
            ]["predicted_threshold"]
        ).sum()
    )

    print("TRAIN:")
    print(
        f"  rows              : "
        f"{int((work['__normalized_split'] == 'train').sum())}"
    )
    print(
        f"  predicted positive: {train_positive}"
    )
    print(
        f"  probability mean  : {train_stats['mean']}"
    )

    print("\nVALIDATION:")
    print(
        f"  rows              : "
        f"{int((work['__normalized_split'] == 'validation').sum())}"
    )
    print(
        f"  predicted positive: {validation_positive}"
    )
    print(
        f"  probability mean  : {validation_stats['mean']}"
    )

    # -------------------------------------------------------------------------
    # 15. SCIENTIFIC INTERPRETATION
    # -------------------------------------------------------------------------
    print_section(
        15,
        "SCIENTIFIC INTERPRETATION",
    )

    cm_total = calculate_confusion(
        work["actual_sargassum"],
        work["predicted_threshold"],
    )

    metrics_total = metrics_from_confusion(cm_total)

    print(
        "Step 94 describes TRAIN/VALIDATION behavior only."
    )

    print(
        "It does NOT tune the threshold."
    )

    print(
        "It does NOT retrain the model."
    )

    print(
        "It does NOT use official TEST observations."
    )

    print(
        "It does NOT create or modify labels."
    )

    print(
        "It does NOT establish causal explanations."
    )

    if fp > 0 and fn == 0:
        print(
            "\nObserved pattern:"
        )
        print(
            "  TRAIN/VALIDATION errors are dominated by false positives,"
        )
        print(
            "  while no false negatives are observed in the analyzed rows."
        )

    if separation is not None and separation < 0.01:
        print(
            "\nDescriptive probability finding:"
        )
        print(
            "  Positive and negative patches have weak mean-probability"
        )
        print(
            "  separation in the TRAIN/VALIDATION diagnostic data."
        )

    print(
        "\nNo correction is selected by Step 94."
    )
    print(
        "Any correction must be developed in a separate TRAIN/"
        "VALIDATION-only step."
    )

    # -------------------------------------------------------------------------
    # 16. SAVE OUTPUTS
    # -------------------------------------------------------------------------
    print_section(
        16,
        "SAVING STEP 94 DIAGNOSTIC OUTPUTS",
    )

    # Patch-level output: preserve original fields and append diagnostics.
    output_columns = []

    preferred_columns = [
        split_col,
        columns.get("patch_id"),
        columns.get("manifest_index"),
        actual_col,
        predicted_col,
        probability_col,
        columns.get("mean_probability"),
        columns.get("probability_margin"),
        "__normalized_split",
        "actual_sargassum",
        "predicted_threshold",
        "max_probability",
        "probability_distance_from_threshold",
        "absolute_probability_distance_from_threshold",
        "error_type",
    ]

    for col in preferred_columns:
        if col is not None and col in work.columns and col not in output_columns:
            output_columns.append(col)

    patch_output = work[output_columns].copy()

    # Rename only diagnostic helper fields where useful.
    patch_output = patch_output.rename(
        columns={
            "__normalized_split": "normalized_split",
            "actual_sargassum": "actual_sargassum_parsed",
            "predicted_threshold": "predicted_threshold_parsed",
        }
    )

    patch_output.to_csv(
        OUTPUT_PATCH_CSV,
        index=False,
    )

    print("PASS: PATCH DIAGNOSIS")
    print(f"  {OUTPUT_PATCH_CSV}")

    split_summary.to_csv(
        OUTPUT_SPLIT_CSV,
        index=False,
    )

    print("PASS: SPLIT SUMMARY")
    print(f"  {OUTPUT_SPLIT_CSV}")

    probability_summary.to_csv(
        OUTPUT_PROBABILITY_CSV,
        index=False,
    )

    print("PASS: PROBABILITY SUMMARY")
    print(f"  {OUTPUT_PROBABILITY_CSV}")

    flags_df.to_csv(
        OUTPUT_FLAGS_CSV,
        index=False,
    )

    print("PASS: DIAGNOSTIC FLAGS")
    print(f"  {OUTPUT_FLAGS_CSV}")

    # -------------------------------------------------------------------------
    # 17. FINAL JSON
    # -------------------------------------------------------------------------
    split_records = (
        split_summary
        .replace({np.nan: None})
        .to_dict(orient="records")
    )

    probability_records = (
        probability_summary
        .replace({np.nan: None})
        .to_dict(orient="records")
    )

    flag_records = (
        flags_df
        .replace({np.nan: None})
        .to_dict(orient="records")
    )

    final_summary = {
        "step": 94,
        "name": "MARIDA TRAIN + VALIDATION ERROR DIAGNOSIS",
        "scientific_safety_mode": True,

        "official_test_used": False,
        "test_threshold_tuning": False,
        "retraining": False,
        "model_selection_using_test": False,
        "label_creation": False,
        "label_modification": False,
        "environmental_value_creation": False,
        "synthetic_values": False,
        "imputation": False,
        "interpolation": False,
        "spatial_averaging": False,
        "temporal_interpolation": False,

        "step87": {
            "results_path": str(STEP87_RESULTS_PATH),
            "summary_path": (
                str(STEP87_SUMMARY_PATH)
                if STEP87_SUMMARY_PATH.exists()
                else None
            ),
            "patch_csv_path": str(patch_csv),
            "authoritative_threshold": threshold,
            "threshold_source": threshold_source,
        },

        "input": {
            "rows_loaded": int(len(df)),
            "train_validation_rows_analyzed": int(len(work)),
            "test_rows_excluded": int(len(test_rows)),
            "columns": {
                key: value
                for key, value in columns.items()
            },
        },

        "overall_confusion": cm_total,
        "overall_metrics": metrics_total,

        "error_counts": {
            key: int(value)
            for key, value in error_counts.items()
        },

        "probability_distribution": distribution,

        "threshold_proximity": {
            "within_plus_minus_0_05": within_005,
            "within_plus_minus_0_10": within_010,
            "predicted_positive_count": above_threshold,
            "predicted_positive_rate": predicted_positive_rate,
        },

        "train_validation_consistency": {
            "train": train_stats,
            "validation": validation_stats,
            "train_predicted_positive": train_positive,
            "validation_predicted_positive": validation_positive,
        },

        "split_summary": split_records,
        "probability_range_summary": probability_records,
        "diagnostic_flags": flag_records,

        "scientific_interpretation": [
            "TRAIN and VALIDATION only.",
            "Official MARIDA TEST rows were excluded.",
            "The STEP 87 probability threshold was treated as immutable.",
            "No threshold tuning was performed.",
            "No retraining was performed.",
            "No labels were created or modified.",
            "Observed error patterns are descriptive and do not establish causality.",
            "Any model correction must be developed separately using TRAIN/VALIDATION data only.",
        ],

        "outputs": {
            "patch_diagnosis": str(OUTPUT_PATCH_CSV),
            "split_summary": str(OUTPUT_SPLIT_CSV),
            "probability_summary": str(OUTPUT_PROBABILITY_CSV),
            "diagnostic_flags": str(OUTPUT_FLAGS_CSV),
            "summary_json": str(OUTPUT_SUMMARY_JSON),
            "audit_json": str(OUTPUT_AUDIT_JSON),
        },
    }

    with OUTPUT_SUMMARY_JSON.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            final_summary,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("PASS: FINAL SUMMARY JSON")
    print(f"  {OUTPUT_SUMMARY_JSON}")

    # -------------------------------------------------------------------------
    # 18. AUDIT
    # -------------------------------------------------------------------------
    audit = {
        "step": 94,
        "audit_type": "TRAIN_VALIDATION_DIAGNOSTIC",
        "read_only": True,

        "input_files": {
            "step87_results": str(STEP87_RESULTS_PATH),
            "step87_summary": (
                str(STEP87_SUMMARY_PATH)
                if STEP87_SUMMARY_PATH.exists()
                else None
            ),
            "step87_patch_results": str(patch_csv),
        },

        "authoritative_threshold": {
            "value": threshold,
            "source": threshold_source,
            "test_tuning": False,
        },

        "scope": {
            "included_splits": sorted(
                set(work["__normalized_split"].unique())
            ),
            "excluded_test_rows": int(len(test_rows)),
        },

        "validation": {
            "threshold_prediction_mismatches": mismatches,
            "probability_values_valid": True,
            "labels_parsed": True,
        },

        "operations_forbidden": [
            "synthetic values",
            "synthetic labels",
            "imputation",
            "interpolation",
            "spatial averaging",
            "temporal interpolation",
            "test threshold tuning",
            "retraining",
            "test-based model selection",
        ],

        "conclusion": (
            "Step 94 is a read-only TRAIN/VALIDATION diagnostic. "
            "It does not select a model correction or alter any source data."
        ),
    }

    with OUTPUT_AUDIT_JSON.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            audit,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("PASS: AUDIT JSON")
    print(f"  {OUTPUT_AUDIT_JSON}")

    # -------------------------------------------------------------------------
    # COMPLETE
    # -------------------------------------------------------------------------
    print_header("STEP 94 COMPLETE")

    print(
        f"\nTRAIN + VALIDATION rows analyzed : {len(work)}"
    )
    print(
        f"TEST rows excluded               : {len(test_rows)}"
    )
    print(
        f"True positives                   : "
        f"{cm_total['true_positive']}"
    )
    print(
        f"True negatives                   : "
        f"{cm_total['true_negative']}"
    )
    print(
        f"False positives                  : "
        f"{cm_total['false_positive']}"
    )
    print(
        f"False negatives                  : "
        f"{cm_total['false_negative']}"
    )
    print(
        f"Immutable STEP 87 threshold      : "
        f"{threshold:.6f}"
    )

    print("\nSCIENTIFIC INTERPRETATION")
    print(
        "  Step 94 diagnoses model behavior using TRAIN/VALIDATION only."
    )
    print(
        "  It does not change the STEP 87 threshold."
    )
    print(
        "  It does not retrain the model."
    )
    print(
        "  It does not use official TEST data."
    )
    print(
        "  It does not create or modify labels."
    )
    print(
        "  Any model correction must be developed separately "
        "using TRAIN/VALIDATION data only."
    )


if __name__ == "__main__":
    main()
