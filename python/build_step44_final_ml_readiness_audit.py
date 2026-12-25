"""
======================================================================
SARGAWATCH STEP 44
FINAL ML READINESS AUDIT
======================================================================

PURPOSE
-------
Perform the FINAL scientific audit before machine-learning training.

STEP 44 DOES NOT:
    - create labels
    - create negative labels
    - modify Step 28
    - modify Step 39
    - modify Step 40
    - modify Step 42.3
    - modify Step 43 datasets
    - impute missing environmental values
    - interpolate environmental values
    - use nearest-neighbour filling
    - convert missing values to zero
    - create synthetic values
    - create random negatives
    - train a model

STEP 44 CHECKS
--------------
1. Positive-label integrity.
2. Verified negative-label integrity.
3. Environmental feature completeness.
4. Infinite / invalid feature values.
5. Duplicate records.
6. Coordinate integrity.
7. Label balance.
8. Complete positive records.
9. Complete negative records.
10. Candidate ML dataset integrity.
11. Final ML readiness decision.

IMPORTANT
---------
ML is approved ONLY when BOTH classes have complete real
environmental feature vectors:

    class 1 + chlorophyll + sst + current_speed + Kd_490

and

    class 0 + chlorophyll + sst + current_speed + Kd_490

No missing value is filled by this step.

INPUTS
------
processed_data/
    step39_historical_environmental_spatial_alignment.csv
    step42_3_verified_gbif_negative_labels.csv
    step43_negative_environmental_feature_recovery.csv
    step43_1_negative_targeted_source_recovery.csv
    step43_3_alternative_negative_source_recovery.csv

OUTPUTS
-------
processed_data/
    step44_final_ml_readiness_audit.csv
    step44_ml_candidate_dataset.csv
    step44_ml_readiness_report.csv
    step44_ml_readiness_status.json

======================================================================
"""

from pathlib import Path
from datetime import datetime, timezone
import json
import sys

import numpy as np
import pandas as pd


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed_data"

STEP39_FILE = (
    PROCESSED_DIR
    / "step39_historical_environmental_spatial_alignment.csv"
)

STEP42_3_FILE = (
    PROCESSED_DIR
    / "step42_3_verified_gbif_negative_labels.csv"
)

STEP43_FILE = (
    PROCESSED_DIR
    / "step43_negative_environmental_feature_recovery.csv"
)

STEP43_1_FILE = (
    PROCESSED_DIR
    / "step43_1_negative_targeted_source_recovery.csv"
)

STEP43_3_FILE = (
    PROCESSED_DIR
    / "step43_3_alternative_negative_source_recovery.csv"
)

AUDIT_FILE = (
    PROCESSED_DIR
    / "step44_final_ml_readiness_audit.csv"
)

CANDIDATE_FILE = (
    PROCESSED_DIR
    / "step44_ml_candidate_dataset.csv"
)

REPORT_FILE = (
    PROCESSED_DIR
    / "step44_ml_readiness_report.csv"
)

STATUS_FILE = (
    PROCESSED_DIR
    / "step44_ml_readiness_status.json"
)


# ======================================================================
# SCIENTIFIC CONFIGURATION
# ======================================================================

EXPECTED_POSITIVE_COUNT = 75
EXPECTED_NEGATIVE_COUNT = 2

FEATURES = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
]

LABEL_COLUMN_CANDIDATES = [
    "sargassum_label",
    "label",
    "class",
]

LATITUDE_CANDIDATES = [
    "latitude",
    "decimalLatitude",
    "_latitude",
    "lat",
]

LONGITUDE_CANDIDATES = [
    "longitude",
    "decimalLongitude",
    "_longitude",
    "lon",
]

NEGATIVE_ID_CANDIDATES = [
    "negative_id",
    "gbifID",
    "gbif_id",
    "key",
    "id",
    "identifier",
]

MIN_COMPLETE_PER_CLASS = 1


# ======================================================================
# HELPERS
# ======================================================================

def banner(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def line():
    print("-" * 70)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def normalize_name(value):
    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def find_column(df, candidates):
    mapping = {
        normalize_name(column): column
        for column in df.columns
    }

    for candidate in candidates:
        key = normalize_name(candidate)

        if key in mapping:
            return mapping[key]

    return None


def safe_numeric_series(series):
    return pd.to_numeric(
        series,
        errors="coerce",
    )


def safe_float(value):
    try:
        result = float(value)

        if not np.isfinite(result):
            return np.nan

        return result

    except (TypeError, ValueError):
        return np.nan


def file_exists(path):
    return path.exists() and path.is_file()


def count_finite(series):
    numeric = safe_numeric_series(series)

    array = numeric.to_numpy(
        dtype=float,
        na_value=np.nan,
    )

    return int(
        np.isfinite(array).sum()
    )


def count_infinite(series):
    numeric = safe_numeric_series(series)

    array = numeric.to_numpy(
        dtype=float,
        na_value=np.nan,
    )

    return int(
        np.isinf(array).sum()
    )


# ======================================================================
# LOAD STEP 39 POSITIVE DATA
# ======================================================================

def load_positive_dataset():

    banner(
        "1. LOADING STEP 39 POSITIVE DATA"
    )

    if not file_exists(STEP39_FILE):
        raise FileNotFoundError(
            f"Step 39 file not found:\n{STEP39_FILE}"
        )

    df = pd.read_csv(
        STEP39_FILE,
        low_memory=False,
    )

    print(
        f"Rows       : {len(df)}"
    )

    print(
        f"Columns    : {len(df.columns)}"
    )

    label_col = find_column(
        df,
        LABEL_COLUMN_CANDIDATES,
    )

    if label_col is None:
        raise ValueError(
            "Could not find label column in Step 39."
        )

    labels = safe_numeric_series(
        df[label_col]
    )

    positive_count = int(
        (labels == 1).sum()
    )

    negative_count = int(
        (labels == 0).sum()
    )

    invalid_count = int(
        (~labels.isin([0, 1])).sum()
    )

    print(
        f"Label column: {label_col}"
    )

    print(
        f"Positive labels: {positive_count}"
    )

    print(
        f"Negative labels: {negative_count}"
    )

    print(
        f"Invalid labels : {invalid_count}"
    )

    return df, label_col


# ======================================================================
# LOAD VERIFIED NEGATIVES
# ======================================================================

def load_verified_negatives():

    banner(
        "2. LOADING VERIFIED NEGATIVE LABELS"
    )

    if not file_exists(STEP42_3_FILE):
        raise FileNotFoundError(
            f"Step 42.3 file not found:\n{STEP42_3_FILE}"
        )

    df = pd.read_csv(
        STEP42_3_FILE,
        low_memory=False,
    )

    print(
        f"Verified negative rows: {len(df)}"
    )

    label_col = find_column(
        df,
        LABEL_COLUMN_CANDIDATES,
    )

    if label_col is None:
        raise ValueError(
            "Could not find label column in Step 42.3."
        )

    labels = safe_numeric_series(
        df[label_col]
    )

    negative_count = int(
        (labels == 0).sum()
    )

    invalid_count = int(
        (~labels.isin([0, 1])).sum()
    )

    print(
        f"Label column: {label_col}"
    )

    print(
        f"Class-0 labels: {negative_count}"
    )

    print(
        f"Invalid labels: {invalid_count}"
    )

    if invalid_count != 0:
        raise ValueError(
            "Step 42.3 contains invalid labels."
        )

    if negative_count == 0:
        raise ValueError(
            "No verified class-0 records found."
        )

    return df, label_col


# ======================================================================
# LOAD NEGATIVE RECOVERY CHAIN
# ======================================================================

def load_negative_recovery_chain():

    banner(
        "3. CHECKING NEGATIVE ENVIRONMENTAL RECOVERY CHAIN"
    )

    candidates = [
        STEP43_3_FILE,
        STEP43_1_FILE,
        STEP43_FILE,
    ]

    for path in candidates:

        if file_exists(path):

            print(
                "Latest negative recovery candidate:"
            )

            print(
                f"  {path}"
            )

            df = pd.read_csv(
                path,
                low_memory=False,
            )

            print(
                f"Rows: {len(df)}"
            )

            return {
                "path": path,
                "data": df,
            }

    print(
        "[WARNING] No negative recovery file found."
    )

    return None


# ======================================================================
# NORMALIZE LABELS
# ======================================================================

def normalize_label_data(
    df,
    label_col,
):

    working = df.copy()

    working["sargassum_label"] = (
        safe_numeric_series(
            working[label_col]
        )
    )

    return working


# ======================================================================
# MERGE NEGATIVE ENVIRONMENTAL VALUES
# ======================================================================

def merge_negative_environmental_values(
    negatives,
    recovery_data,
):

    working = negatives.copy()

    for feature in FEATURES:

        if feature not in working.columns:
            working[feature] = np.nan

    if recovery_data is None:
        return working

    recovery = recovery_data["data"].copy()

    negative_id_col = find_column(
        working,
        NEGATIVE_ID_CANDIDATES,
    )

    recovery_id_col = find_column(
        recovery,
        NEGATIVE_ID_CANDIDATES,
    )

    if (
        negative_id_col is None
        or recovery_id_col is None
    ):
        print(
            "[WARNING] Negative identifier could not be "
            "matched between recovery datasets."
        )

        return working

    working["_audit_id"] = (
        working[negative_id_col]
        .astype(str)
        .str.strip()
    )

    recovery["_audit_id"] = (
        recovery[recovery_id_col]
        .astype(str)
        .str.strip()
    )

    recovery = recovery.drop_duplicates(
        "_audit_id"
    ).set_index(
        "_audit_id"
    )

    imported_count = 0

    for feature in FEATURES:

        if feature not in recovery.columns:
            continue

        for index in working.index:

            key = working.at[
                index,
                "_audit_id",
            ]

            if key not in recovery.index:
                continue

            existing_value = safe_float(
                working.at[
                    index,
                    feature,
                ]
            )

            recovery_value = safe_float(
                recovery.loc[
                    key,
                    feature,
                ]
            )

            if (
                pd.isna(existing_value)
                and pd.notna(recovery_value)
            ):

                working.at[
                    index,
                    feature,
                ] = recovery_value

                imported_count += 1

    print(
        f"Real negative environmental values imported: "
        f"{imported_count}"
    )

    return working


# ======================================================================
# FEATURE AUDIT
# ======================================================================

def audit_features(
    df,
    dataset_name,
):

    rows = []

    print()
    print(
        f"FEATURE AUDIT: {dataset_name}"
    )
    line()

    for feature in FEATURES:

        if feature not in df.columns:

            available = 0
            missing = len(df)
            infinite = 0

        else:

            numeric = safe_numeric_series(
                df[feature]
            )

            array = numeric.to_numpy(
                dtype=float,
                na_value=np.nan,
            )

            finite_mask = np.isfinite(
                array
            )

            available = int(
                finite_mask.sum()
            )

            missing = int(
                np.isnan(array).sum()
            )

            infinite = int(
                np.isinf(array).sum()
            )

        print(
            f"{feature:<18}"
            f"available={available:3d} "
            f"missing={missing:3d} "
            f"infinite={infinite}"
        )

        rows.append(
            {
                "dataset": dataset_name,
                "feature": feature,
                "available": available,
                "missing": missing,
                "infinite": infinite,
            }
        )

    return rows


# ======================================================================
# COMPLETE FEATURE MASK
# ======================================================================

def complete_feature_mask(df):

    if df.empty:
        return pd.Series(
            False,
            index=df.index,
            dtype=bool,
        )

    masks = []

    for feature in FEATURES:

        if feature not in df.columns:

            masks.append(
                pd.Series(
                    False,
                    index=df.index,
                    dtype=bool,
                )
            )

            continue

        numeric = safe_numeric_series(
            df[feature]
        )

        array = numeric.to_numpy(
            dtype=float,
            na_value=np.nan,
        )

        masks.append(
            pd.Series(
                np.isfinite(array),
                index=df.index,
            )
        )

    result = masks[0].copy()

    for mask in masks[1:]:
        result = result & mask

    return result


# ======================================================================
# COORDINATE AUDIT
# ======================================================================

def coordinate_audit(
    df,
    dataset_name,
):

    print()
    print(
        f"COORDINATE AUDIT: {dataset_name}"
    )
    line()

    lat_col = find_column(
        df,
        LATITUDE_CANDIDATES,
    )

    lon_col = find_column(
        df,
        LONGITUDE_CANDIDATES,
    )

    if lat_col is None or lon_col is None:

        print(
            "[FAIL] Latitude/longitude columns missing."
        )

        return {
            "dataset": dataset_name,
            "valid_coordinates": 0,
            "invalid_coordinates": len(df),
            "status": "FAIL",
        }

    lat = safe_numeric_series(
        df[lat_col]
    )

    lon = safe_numeric_series(
        df[lon_col]
    )

    valid = (
        lat.notna()
        &
        lon.notna()
        &
        lat.between(-90, 90)
        &
        lon.between(-180, 180)
    )

    valid_count = int(
        valid.sum()
    )

    invalid_count = int(
        (~valid).sum()
    )

    print(
        f"Latitude column : {lat_col}"
    )

    print(
        f"Longitude column: {lon_col}"
    )

    print(
        f"Valid coordinates: {valid_count}"
    )

    print(
        f"Invalid coordinates: {invalid_count}"
    )

    return {
        "dataset": dataset_name,
        "latitude_column": lat_col,
        "longitude_column": lon_col,
        "valid_coordinates": valid_count,
        "invalid_coordinates": invalid_count,
        "status": (
            "PASS"
            if invalid_count == 0
            else "FAIL"
        ),
    }


# ======================================================================
# DUPLICATE AUDIT
# ======================================================================

def duplicate_audit(
    df,
    dataset_name,
):

    print()
    print(
        f"DUPLICATE AUDIT: {dataset_name}"
    )
    line()

    lat_col = find_column(
        df,
        LATITUDE_CANDIDATES,
    )

    lon_col = find_column(
        df,
        LONGITUDE_CANDIDATES,
    )

    subset = []

    if lat_col is not None:
        subset.append(lat_col)

    if lon_col is not None:
        subset.append(lon_col)

    subset.append(
        "sargassum_label"
    )

    if len(subset) == 1:

        duplicate_count = 0

    else:

        duplicate_count = int(
            df.duplicated(
                subset=subset
            ).sum()
        )

    print(
        f"Potential duplicate rows: "
        f"{duplicate_count}"
    )

    return {
        "dataset": dataset_name,
        "duplicate_rows": duplicate_count,
    }


# ======================================================================
# LABEL AUDIT
# ======================================================================

def label_audit(
    positive_df,
    negative_df,
):

    banner(
        "4. LABEL INTEGRITY AUDIT"
    )

    pos_labels = safe_numeric_series(
        positive_df[
            "sargassum_label"
        ]
    )

    neg_labels = safe_numeric_series(
        negative_df[
            "sargassum_label"
        ]
    )

    positive_class_1 = int(
        (pos_labels == 1).sum()
    )

    positive_class_0 = int(
        (pos_labels == 0).sum()
    )

    negative_class_1 = int(
        (neg_labels == 1).sum()
    )

    negative_class_0 = int(
        (neg_labels == 0).sum()
    )

    positive_invalid = int(
        (~pos_labels.isin([0, 1])).sum()
    )

    negative_invalid = int(
        (~neg_labels.isin([0, 1])).sum()
    )

    print(
        f"Positive dataset class-1: "
        f"{positive_class_1}"
    )

    print(
        f"Positive dataset class-0: "
        f"{positive_class_0}"
    )

    print(
        f"Negative dataset class-0: "
        f"{negative_class_0}"
    )

    print(
        f"Negative dataset class-1: "
        f"{negative_class_1}"
    )

    print(
        f"Invalid positive labels: "
        f"{positive_invalid}"
    )

    print(
        f"Invalid negative labels: "
        f"{negative_invalid}"
    )

    passed = (
        positive_class_1 > 0
        and
        positive_class_0 == 0
        and
        negative_class_0 > 0
        and
        negative_class_1 == 0
        and
        positive_invalid == 0
        and
        negative_invalid == 0
    )

    if passed:

        print(
            "[PASS] Both classes are represented "
            "with valid labels."
        )

    else:

        print(
            "[FAIL] Label integrity failed."
        )

    return {
        "positive_class_1": positive_class_1,
        "positive_class_0": positive_class_0,
        "negative_class_1": negative_class_1,
        "negative_class_0": negative_class_0,
        "positive_invalid": positive_invalid,
        "negative_invalid": negative_invalid,
        "passed": passed,
    }


# ======================================================================
# ENVIRONMENTAL READINESS
# ======================================================================

def environmental_readiness(
    positive_df,
    negative_df,
):

    banner(
        "5. ENVIRONMENTAL COMPLETENESS AUDIT"
    )

    positive_mask = complete_feature_mask(
        positive_df
    )

    negative_mask = complete_feature_mask(
        negative_df
    )

    positive_complete = int(
        positive_mask.sum()
    )

    negative_complete = int(
        negative_mask.sum()
    )

    positive_incomplete = (
        len(positive_df)
        -
        positive_complete
    )

    negative_incomplete = (
        len(negative_df)
        -
        negative_complete
    )

    print(
        f"Positive records with all four features: "
        f"{positive_complete}/{len(positive_df)}"
    )

    print(
        f"Positive records incomplete: "
        f"{positive_incomplete}"
    )

    print(
        f"Negative records with all four features: "
        f"{negative_complete}/{len(negative_df)}"
    )

    print(
        f"Negative records incomplete: "
        f"{negative_incomplete}"
    )

    if positive_complete > 0:

        print(
            "[PASS] Complete positive observations exist."
        )

    else:

        print(
            "[FAIL] No complete positive observations."
        )

    if negative_complete > 0:

        print(
            "[PASS] Complete negative observations exist."
        )

    else:

        print(
            "[FAIL] No complete negative observations."
        )

    return {
        "positive_complete": positive_complete,
        "negative_complete": negative_complete,
        "positive_incomplete": positive_incomplete,
        "negative_incomplete": negative_incomplete,
        "positive_mask": positive_mask,
        "negative_mask": negative_mask,
    }


# ======================================================================
# FEATURE VALUE VALIDATION
# ======================================================================

def feature_value_audit(
    positive_df,
    negative_df,
):

    banner(
        "6. FEATURE VALUE VALIDATION"
    )

    rows = []

    for feature in FEATURES:

        # --------------------------------------------------------------
        # Positive values
        # --------------------------------------------------------------

        if feature in positive_df.columns:

            pos_numeric = pd.to_numeric(
                positive_df[feature],
                errors="coerce",
            )

        else:

            pos_numeric = pd.Series(
                np.nan,
                index=positive_df.index,
                dtype=float,
            )

        # --------------------------------------------------------------
        # Negative values
        # --------------------------------------------------------------

        if feature in negative_df.columns:

            neg_numeric = pd.to_numeric(
                negative_df[feature],
                errors="coerce",
            )

        else:

            neg_numeric = pd.Series(
                np.nan,
                index=negative_df.index,
                dtype=float,
            )

        # --------------------------------------------------------------
        # NumPy arrays
        # --------------------------------------------------------------

        pos_array = pos_numeric.to_numpy(
            dtype=float,
            na_value=np.nan,
        )

        neg_array = neg_numeric.to_numpy(
            dtype=float,
            na_value=np.nan,
        )

        # --------------------------------------------------------------
        # Masks
        # --------------------------------------------------------------

        pos_nan = np.isnan(
            pos_array
        )

        neg_nan = np.isnan(
            neg_array
        )

        pos_inf = np.isinf(
            pos_array
        )

        neg_inf = np.isinf(
            neg_array
        )

        pos_finite = np.isfinite(
            pos_array
        )

        neg_finite = np.isfinite(
            neg_array
        )

        # --------------------------------------------------------------
        # Counts
        # --------------------------------------------------------------

        positive_finite_count = int(
            pos_finite.sum()
        )

        negative_finite_count = int(
            neg_finite.sum()
        )

        positive_missing_count = int(
            pos_nan.sum()
        )

        negative_missing_count = int(
            neg_nan.sum()
        )

        positive_infinite_count = int(
            pos_inf.sum()
        )

        negative_infinite_count = int(
            neg_inf.sum()
        )

        # Non-NaN and non-finite = invalid.
        positive_invalid_count = int(
            (
                (~pos_nan)
                &
                (~pos_finite)
            ).sum()
        )

        negative_invalid_count = int(
            (
                (~neg_nan)
                &
                (~neg_finite)
            ).sum()
        )

        print(
            f"{feature:<18}"
            f"positive_finite="
            f"{positive_finite_count:3d} "
            f"negative_finite="
            f"{negative_finite_count:3d} "
            f"positive_missing="
            f"{positive_missing_count:3d} "
            f"negative_missing="
            f"{negative_missing_count:3d} "
            f"positive_inf="
            f"{positive_infinite_count} "
            f"negative_inf="
            f"{negative_infinite_count}"
        )

        rows.append(
            {
                "feature": feature,
                "positive_finite": positive_finite_count,
                "negative_finite": negative_finite_count,
                "positive_missing": positive_missing_count,
                "negative_missing": negative_missing_count,
                "positive_infinite": positive_infinite_count,
                "negative_infinite": negative_infinite_count,
                "positive_invalid": positive_invalid_count,
                "negative_invalid": negative_invalid_count,
            }
        )

    return rows


# ======================================================================
# BUILD COMPLETE CANDIDATE DATASET
# ======================================================================

def build_candidate_dataset(
    positive_df,
    negative_df,
    positive_mask,
    negative_mask,
):

    positive_complete = (
        positive_df.loc[
            positive_mask
        ].copy()
    )

    negative_complete = (
        negative_df.loc[
            negative_mask
        ].copy()
    )

    candidate_columns = [
        "sargassum_label",
        *FEATURES,
    ]

    frames = []

    if not positive_complete.empty:

        frames.append(
            positive_complete[
                candidate_columns
            ].copy()
        )

    if not negative_complete.empty:

        frames.append(
            negative_complete[
                candidate_columns
            ].copy()
        )

    if not frames:

        return pd.DataFrame(
            columns=candidate_columns
        )

    candidate = pd.concat(
        frames,
        ignore_index=True,
    )

    candidate = candidate[
        candidate_columns
    ]

    return candidate


# ======================================================================
# CANDIDATE DATASET SANITY
# ======================================================================

def leakage_audit(
    candidate,
):

    banner(
        "7. ML CANDIDATE DATASET SANITY AUDIT"
    )

    if candidate.empty:

        print(
            "[INFO] Candidate dataset is empty."
        )

        return {
            "candidate_rows": 0,
            "class_1_rows": 0,
            "class_0_rows": 0,
            "duplicate_rows": 0,
            "feature_columns_present": False,
            "labels_valid": False,
            "all_values_finite": False,
        }

    duplicate_rows = int(
        candidate.duplicated().sum()
    )

    feature_columns_present = all(
        feature in candidate.columns
        for feature in FEATURES
    )

    labels = safe_numeric_series(
        candidate[
            "sargassum_label"
        ]
    )

    labels_valid = bool(
        labels.isin([0, 1]).all()
    )

    all_values_finite = True

    for feature in FEATURES:

        values = pd.to_numeric(
            candidate[feature],
            errors="coerce",
        )

        array = values.to_numpy(
            dtype=float,
            na_value=np.nan,
        )

        if not np.isfinite(
            array
        ).all():

            all_values_finite = False
            break

    class_1_rows = int(
        (labels == 1).sum()
    )

    class_0_rows = int(
        (labels == 0).sum()
    )

    print(
        f"Candidate rows: "
        f"{len(candidate)}"
    )

    print(
        f"Class-1 candidate rows: "
        f"{class_1_rows}"
    )

    print(
        f"Class-0 candidate rows: "
        f"{class_0_rows}"
    )

    print(
        f"Duplicate complete rows: "
        f"{duplicate_rows}"
    )

    print(
        "Required feature columns present: "
        f"{feature_columns_present}"
    )

    print(
        "Labels valid: "
        f"{labels_valid}"
    )

    print(
        "All candidate feature values finite: "
        f"{all_values_finite}"
    )

    return {
        "candidate_rows": len(candidate),
        "class_1_rows": class_1_rows,
        "class_0_rows": class_0_rows,
        "duplicate_rows": duplicate_rows,
        "feature_columns_present": feature_columns_present,
        "labels_valid": labels_valid,
        "all_values_finite": all_values_finite,
    }


# ======================================================================
# FINAL ML DECISION
# ======================================================================

def make_final_decision(
    label_result,
    environmental_result,
    candidate_result,
):

    reasons = []

    labels_ok = bool(
        label_result["passed"]
    )

    positive_ok = (
        environmental_result[
            "positive_complete"
        ]
        >=
        MIN_COMPLETE_PER_CLASS
    )

    negative_ok = (
        environmental_result[
            "negative_complete"
        ]
        >=
        MIN_COMPLETE_PER_CLASS
    )

    candidate_structure_ok = (
        candidate_result[
            "feature_columns_present"
        ]
        and
        candidate_result[
            "labels_valid"
        ]
        and
        candidate_result[
            "all_values_finite"
        ]
        and
        candidate_result[
            "class_1_rows"
        ] >= MIN_COMPLETE_PER_CLASS
        and
        candidate_result[
            "class_0_rows"
        ] >= MIN_COMPLETE_PER_CLASS
    )

    if not labels_ok:
        reasons.append(
            "Label integrity failed."
        )

    if not positive_ok:
        reasons.append(
            "There are not enough complete positive records."
        )

    if not negative_ok:
        reasons.append(
            "There are not enough complete verified negative records."
        )

    if not candidate_structure_ok:
        reasons.append(
            "Final candidate dataset failed structural or "
            "finite-value validation."
        )

    approved = (
        labels_ok
        and positive_ok
        and negative_ok
        and candidate_structure_ok
    )

    if approved:

        decision = "APPROVED"

        reason = (
            "Both classes have complete real environmental "
            "feature vectors and the candidate dataset passed "
            "the Step 44 integrity audit."
        )

    else:

        decision = "BLOCKED"

        reason = " ".join(
            reasons
        )

    return (
        decision,
        reason,
        {
            "labels_ok": labels_ok,
            "positive_complete_ok": positive_ok,
            "negative_complete_ok": negative_ok,
            "candidate_structure_ok":
                candidate_structure_ok,
            "reasons": reasons,
        },
    )


# ======================================================================
# SAVE OUTPUTS
# ======================================================================

def save_outputs(
    audit_rows,
    candidate,
    report_rows,
    status,
):

    banner(
        "8. SAVING STEP 44 OUTPUTS"
    )

    pd.DataFrame(
        audit_rows
    ).to_csv(
        AUDIT_FILE,
        index=False,
    )

    print(
        f"[SAVED] {AUDIT_FILE}"
    )

    candidate.to_csv(
        CANDIDATE_FILE,
        index=False,
    )

    print(
        f"[SAVED] {CANDIDATE_FILE}"
    )

    pd.DataFrame(
        report_rows
    ).to_csv(
        REPORT_FILE,
        index=False,
    )

    print(
        f"[SAVED] {REPORT_FILE}"
    )

    with open(
        STATUS_FILE,
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            status,
            handle,
            indent=2,
            default=str,
        )

    print(
        f"[SAVED] {STATUS_FILE}"
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 44\n"
        "FINAL ML READINESS AUDIT"
    )

    print(
        """
SCIENTIFIC SAFETY MODE

  Existing labels preserved
  No new labels
  No synthetic negatives
  No imputation
  No interpolation
  No nearest-neighbour filling
  No missing -> zero
  No threshold labels
  No random negatives
  No model-generated labels

  ML TRAINING IS NOT PERFORMED IN STEP 44
"""
    )

    # ==================================================================
    # 1. POSITIVE DATA
    # ==================================================================

    (
        positive_raw,
        positive_label_col,
    ) = load_positive_dataset()

    positive_df = normalize_label_data(
        positive_raw,
        positive_label_col,
    )

    # ==================================================================
    # 2. VERIFIED NEGATIVES
    # ==================================================================

    (
        negative_raw,
        negative_label_col,
    ) = load_verified_negatives()

    negative_df = normalize_label_data(
        negative_raw,
        negative_label_col,
    )

    # ==================================================================
    # 3. NEGATIVE RECOVERY
    # ==================================================================

    recovery_data = (
        load_negative_recovery_chain()
    )

    negative_df = (
        merge_negative_environmental_values(
            negative_df,
            recovery_data,
        )
    )

    # Ensure all features exist.
    for feature in FEATURES:

        if feature not in negative_df.columns:
            negative_df[feature] = np.nan

    # ==================================================================
    # 4. LABEL AUDIT
    # ==================================================================

    label_result = label_audit(
        positive_df,
        negative_df,
    )

    # ==================================================================
    # FEATURE AUDITS
    # ==================================================================

    audit_rows = []

    audit_rows.extend(
        audit_features(
            positive_df,
            "positive_step39",
        )
    )

    audit_rows.extend(
        audit_features(
            negative_df,
            "negative_recovery",
        )
    )

    # ==================================================================
    # COORDINATE AUDIT
    # ==================================================================

    positive_coordinate = coordinate_audit(
        positive_df,
        "positive_step39",
    )

    negative_coordinate = coordinate_audit(
        negative_df,
        "negative_recovery",
    )

    # ==================================================================
    # DUPLICATE AUDIT
    # ==================================================================

    positive_duplicates = duplicate_audit(
        positive_df,
        "positive_step39",
    )

    negative_duplicates = duplicate_audit(
        negative_df,
        "negative_recovery",
    )

    # ==================================================================
    # ENVIRONMENTAL COMPLETENESS
    # ==================================================================

    environmental_result = (
        environmental_readiness(
            positive_df,
            negative_df,
        )
    )

    # ==================================================================
    # FEATURE VALUE VALIDATION
    # ==================================================================

    value_rows = feature_value_audit(
        positive_df,
        negative_df,
    )

    audit_rows.extend(
        value_rows
    )

    # ==================================================================
    # BUILD CANDIDATE DATASET
    # ==================================================================

    candidate = build_candidate_dataset(
        positive_df,
        negative_df,
        environmental_result[
            "positive_mask"
        ],
        environmental_result[
            "negative_mask"
        ],
    )

    # ==================================================================
    # CANDIDATE SANITY
    # ==================================================================

    candidate_result = leakage_audit(
        candidate
    )

    # ==================================================================
    # FINAL DECISION
    # ==================================================================

    (
        decision,
        reason,
        decision_details,
    ) = make_final_decision(
        label_result,
        environmental_result,
        candidate_result,
    )

    # ==================================================================
    # REPORT
    # ==================================================================

    report_rows = [

        {
            "check":
                "label_integrity",

            "status":
                (
                    "PASS"
                    if label_result["passed"]
                    else "FAIL"
                ),

            "details":
                (
                    "Both classes have valid labels."
                    if label_result["passed"]
                    else
                    "Label integrity failed."
                ),
        },

        {
            "check":
                "positive_environmental_completeness",

            "status":
                (
                    "PASS"
                    if environmental_result[
                        "positive_complete"
                    ] >= MIN_COMPLETE_PER_CLASS
                    else "FAIL"
                ),

            "details":
                (
                    f"{environmental_result['positive_complete']}/"
                    f"{len(positive_df)} positive records "
                    "have all four environmental features."
                ),
        },

        {
            "check":
                "negative_environmental_completeness",

            "status":
                (
                    "PASS"
                    if environmental_result[
                        "negative_complete"
                    ] >= MIN_COMPLETE_PER_CLASS
                    else "FAIL"
                ),

            "details":
                (
                    f"{environmental_result['negative_complete']}/"
                    f"{len(negative_df)} verified negative records "
                    "have all four environmental features."
                ),
        },

        {
            "check":
                "positive_coordinate_integrity",

            "status":
                positive_coordinate[
                    "status"
                ],

            "details":
                (
                    f"Valid coordinates: "
                    f"{positive_coordinate['valid_coordinates']}"
                ),
        },

        {
            "check":
                "negative_coordinate_integrity",

            "status":
                negative_coordinate[
                    "status"
                ],

            "details":
                (
                    f"Valid coordinates: "
                    f"{negative_coordinate['valid_coordinates']}"
                ),
        },

        {
            "check":
                "positive_duplicate_check",

            "status":
                (
                    "PASS"
                    if positive_duplicates[
                        "duplicate_rows"
                    ] == 0
                    else "WARNING"
                ),

            "details":
                (
                    f"Potential duplicates: "
                    f"{positive_duplicates['duplicate_rows']}"
                ),
        },

        {
            "check":
                "negative_duplicate_check",

            "status":
                (
                    "PASS"
                    if negative_duplicates[
                        "duplicate_rows"
                    ] == 0
                    else "WARNING"
                ),

            "details":
                (
                    f"Potential duplicates: "
                    f"{negative_duplicates['duplicate_rows']}"
                ),
        },

        {
            "check":
                "candidate_dataset",

            "status":
                (
                    "PASS"
                    if candidate_result[
                        "candidate_rows"
                    ] > 0
                    else "FAIL"
                ),

            "details":
                (
                    f"Candidate rows: "
                    f"{candidate_result['candidate_rows']}"
                ),
        },

        {
            "check":
                "final_ml_readiness",

            "status":
                decision,

            "details":
                reason,
        },
    ]

    # ==================================================================
    # STATUS
    # ==================================================================

    status = {

        "step": 44,

        "step_name":
            "FINAL ML READINESS AUDIT",

        "timestamp_utc":
            utc_now(),

        "positive_records":
            int(len(positive_df)),

        "verified_negative_records":
            int(len(negative_df)),

        "positive_complete_records":
            int(
                environmental_result[
                    "positive_complete"
                ]
            ),

        "negative_complete_records":
            int(
                environmental_result[
                    "negative_complete"
                ]
            ),

        "candidate_rows":
            int(
                len(candidate)
            ),

        "candidate_class_1_rows":
            int(
                candidate_result[
                    "class_1_rows"
                ]
            ),

        "candidate_class_0_rows":
            int(
                candidate_result[
                    "class_0_rows"
                ]
            ),

        "decision":
            decision,

        "decision_reason":
            reason,

        "decision_details":
            decision_details,

        "scientific_safety":
            {
                "labels_created":
                    False,

                "negative_labels_created":
                    False,

                "synthetic_values":
                    False,

                "random_values":
                    False,

                "imputation":
                    False,

                "interpolation":
                    False,

                "nearest_neighbour_filling":
                    False,

                "missing_to_zero":
                    False,

                "threshold_negatives":
                    False,

                "distance_expanded":
                    False,

                "step28_modified":
                    False,

                "step39_modified":
                    False,

                "step40_modified":
                    False,

                "step42_3_modified":
                    False,

                "step43_modified":
                    False,

                "ml_training_performed":
                    False,
            },

        "inputs":
            {
                "step39":
                    str(STEP39_FILE),

                "step42_3":
                    str(STEP42_3_FILE),

                "step43":
                    str(STEP43_FILE),

                "step43_1":
                    str(STEP43_1_FILE),

                "step43_3":
                    str(STEP43_3_FILE),
            },

        "outputs":
            {
                "audit":
                    str(AUDIT_FILE),

                "candidate":
                    str(CANDIDATE_FILE),

                "report":
                    str(REPORT_FILE),

                "status":
                    str(STATUS_FILE),
            },
    }

    # ==================================================================
    # SAVE
    # ==================================================================

    save_outputs(
        audit_rows,
        candidate,
        report_rows,
        status,
    )

    # ==================================================================
    # FINAL STATUS
    # ==================================================================

    banner(
        "STEP 44 FINAL SCIENTIFIC STATUS"
    )

    print(
        f"Positive records              : "
        f"{len(positive_df)}"
    )

    print(
        f"Verified negative records     : "
        f"{len(negative_df)}"
    )

    print(
        f"Complete positive 4-features : "
        f"{environmental_result['positive_complete']}"
    )

    print(
        f"Complete negative 4-features : "
        f"{environmental_result['negative_complete']}"
    )

    print(
        f"Complete ML candidate rows   : "
        f"{len(candidate)}"
    )

    print(
        f"Candidate class-1 rows       : "
        f"{candidate_result['class_1_rows']}"
    )

    print(
        f"Candidate class-0 rows       : "
        f"{candidate_result['class_0_rows']}"
    )

    print()
    print(
        f"FINAL ML READINESS            : "
        f"{decision}"
    )

    print()
    print(
        "Scientific safety:"
    )

    print(
        "  Labels created              : NO"
    )

    print(
        "  Negative labels created     : NO"
    )

    print(
        "  Synthetic values            : NO"
    )

    print(
        "  Imputation                  : NO"
    )

    print(
        "  Interpolation               : NO"
    )

    print(
        "  Missing -> zero             : NO"
    )

    print(
        "  Random negatives            : NO"
    )

    print(
        "  Distance expanded           : NO"
    )

    print(
        "  ML training performed       : NO"
    )

    if decision == "APPROVED":

        print()
        print(
            "RESULT: ML DATASET PASSED STEP 44."
        )

        print(
            "Both classes have complete real "
            "four-feature records."
        )

        print()
        print(
            "NEXT STEP:"
        )

        print(
            "Build the dedicated training/evaluation "
            "script using step44_ml_candidate_dataset.csv."
        )

    else:

        print()
        print(
            "RESULT: ML TRAINING REMAINS BLOCKED."
        )

        print(
            "Reason:"
        )

        print(
            reason
        )

        print()
        print(
            "Do NOT solve the blocker by:"
        )

        print(
            "  - inventing environmental values"
        )

        print(
            "  - treating missing values as negatives"
        )

        print(
            "  - increasing the 15 km scientific rule"
        )

        print(
            "  - generating random negatives"
        )

        print(
            "  - training on incomplete rows"
        )

    print()
    print("=" * 70)
    print(
        "STEP 44 COMPLETE"
    )
    print("=" * 70)

    return 0


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    try:

        sys.exit(
            main()
        )

    except KeyboardInterrupt:

        print()
        print(
            "[STOPPED] Step 44 interrupted."
        )

        sys.exit(1)

    except Exception as exc:

        print()
        print(
            "[ERROR] Step 44 failed:"
        )

        print(
            str(exc)
        )

        sys.exit(1)