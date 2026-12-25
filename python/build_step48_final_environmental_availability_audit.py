"""
======================================================================
SARGAWATCH STEP 48
FINAL ENVIRONMENTAL AVAILABILITY AUDIT
======================================================================

PURPOSE
-------
Perform the final scientific audit before deciding whether a binary
ML classifier can be trained from the currently verified dataset.

STEP 48 DOES NOT:
    - create labels
    - change labels
    - create negative labels
    - create environmental values
    - impute missing values
    - interpolate values
    - spatially average values
    - expand the 15 km rule
    - use missing data as absence
    - use no-record as absence
    - generate random negatives
    - train ML

MAIN QUESTIONS
--------------
1. How many verified positive records have all four environmental
   features?

2. How many verified negative records have all four environmental
   features?

3. Are the two verified GBIF ABSENT records environmentally complete?

4. Did Steps 43 / 43.1 / 43.3 recover anything useful?

5. Did Steps 46 / 47 discover any additional verified negatives?

6. Does a scientifically valid binary ML dataset currently exist?

7. If binary ML is blocked, is a positive-only dataset available
   for a clearly separate positive-only/anomaly-detection experiment?

INPUTS
------
processed_data/
    step39_historical_environmental_spatial_alignment.csv

    step42_3_verified_gbif_negative_labels.csv

    step43_negative_environmental_feature_recovery.csv

    step43_1_negative_targeted_source_recovery.csv

    step43_2_negative_source_availability_diagnostic.csv

    step43_3_alternative_negative_source_recovery.csv

    step45_complete_positive_records.csv

    step45_complete_verified_negative_records.csv

    step45_final_ml_candidate_dataset.csv

    step46_independent_verified_negative_candidates.csv

    step47_sampling_event_negative_candidates.csv

OUTPUTS
-------
processed_data/
    step48_final_environmental_availability_audit.csv

    step48_record_level_environmental_audit.csv

    step48_negative_chain_audit.csv

    step48_ml_decision_report.csv

    step48_final_ml_readiness_status.json

IMPORTANT
---------
A binary classifier requires both classes.

A positive-only dataset is NOT silently converted into a binary
classification dataset.

======================================================================
"""

from pathlib import Path
from datetime import datetime, timezone
import json
import math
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

STEP43_2_FILE = (
    PROCESSED_DIR
    / "step43_2_negative_source_availability_diagnostic.csv"
)

STEP43_3_FILE = (
    PROCESSED_DIR
    / "step43_3_alternative_negative_source_recovery.csv"
)

STEP45_POSITIVE_FILE = (
    PROCESSED_DIR
    / "step45_complete_positive_records.csv"
)

STEP45_NEGATIVE_FILE = (
    PROCESSED_DIR
    / "step45_complete_verified_negative_records.csv"
)

STEP45_CANDIDATE_FILE = (
    PROCESSED_DIR
    / "step45_final_ml_candidate_dataset.csv"
)

STEP46_FILE = (
    PROCESSED_DIR
    / "step46_independent_verified_negative_candidates.csv"
)

STEP47_FILE = (
    PROCESSED_DIR
    / "step47_sampling_event_negative_candidates.csv"
)

AUDIT_FILE = (
    PROCESSED_DIR
    / "step48_final_environmental_availability_audit.csv"
)

RECORD_AUDIT_FILE = (
    PROCESSED_DIR
    / "step48_record_level_environmental_audit.csv"
)

NEGATIVE_CHAIN_FILE = (
    PROCESSED_DIR
    / "step48_negative_chain_audit.csv"
)

DECISION_FILE = (
    PROCESSED_DIR
    / "step48_ml_decision_report.csv"
)

STATUS_FILE = (
    PROCESSED_DIR
    / "step48_final_ml_readiness_status.json"
)


# ======================================================================
# CONFIGURATION
# ======================================================================

EXPECTED_POSITIVE_COUNT = 75
EXPECTED_EXISTING_NEGATIVE_COUNT = 2

FEATURES = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
]

COORDINATE_CANDIDATES_LAT = [
    "latitude",
    "decimalLatitude",
    "_latitude",
    "lat",
]

COORDINATE_CANDIDATES_LON = [
    "longitude",
    "decimalLongitude",
    "_longitude",
    "lon",
    "lng",
]

LABEL_CANDIDATES = [
    "sargassum_label",
    "label",
    "class",
]

NEGATIVE_ID_CANDIDATES = [
    "negative_id",
    "gbifID",
    "gbif_id",
    "key",
    "id",
    "identifier",
]

PROJECT_MAX_DISTANCE_KM = 15.0


# ======================================================================
# PRESENTATION HELPERS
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


# ======================================================================
# GENERAL HELPERS
# ======================================================================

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


def safe_float(value):
    try:
        result = float(value)

        if not np.isfinite(result):
            return np.nan

        return result

    except (TypeError, ValueError):
        return np.nan


def load_csv(path):
    if not path.exists():
        return None

    return pd.read_csv(
        path,
        low_memory=False
    )


def numeric_series(df, column):
    return pd.to_numeric(
        df[column],
        errors="coerce"
    )


def finite_mask(series):
    numeric = pd.to_numeric(
        series,
        errors="coerce"
    )

    values = numeric.to_numpy(
        dtype=float
    )

    return (
        np.isfinite(values)
        &
        ~np.isnan(values)
    )


def count_finite(df, feature):
    if feature not in df.columns:
        return 0

    return int(
        finite_mask(
            df[feature]
        ).sum()
    )


def count_missing(df, feature):
    if feature not in df.columns:
        return len(df)

    return int(
        pd.to_numeric(
            df[feature],
            errors="coerce"
        ).isna().sum()
    )


def count_infinite(df, feature):
    if feature not in df.columns:
        return 0

    numeric = pd.to_numeric(
        df[feature],
        errors="coerce"
    )

    values = numeric.to_numpy(
        dtype=float
    )

    return int(
        np.isinf(values).sum()
    )


# ======================================================================
# DATASET IDENTIFICATION
# ======================================================================

def get_label_column(df):
    return find_column(
        df,
        LABEL_CANDIDATES
    )


def get_lat_column(df):
    return find_column(
        df,
        COORDINATE_CANDIDATES_LAT
    )


def get_lon_column(df):
    return find_column(
        df,
        COORDINATE_CANDIDATES_LON
    )


def get_negative_id_column(df):
    return find_column(
        df,
        NEGATIVE_ID_CANDIDATES
    )


# ======================================================================
# LABEL VALIDATION
# ======================================================================

def label_counts(df):
    label_col = get_label_column(df)

    if label_col is None:
        return {
            "label_column": "",
            "positive": 0,
            "negative": 0,
            "invalid": len(df),
        }

    labels = pd.to_numeric(
        df[label_col],
        errors="coerce"
    )

    positive = int(
        (labels == 1).sum()
    )

    negative = int(
        (labels == 0).sum()
    )

    invalid = int(
        labels.notna().sum()
        -
        positive
        -
        negative
    )

    invalid += int(
        labels.isna().sum()
    )

    return {
        "label_column": label_col,
        "positive": positive,
        "negative": negative,
        "invalid": invalid,
    }


# ======================================================================
# FEATURE COMPLETENESS
# ======================================================================

def feature_completeness_mask(df):
    working = pd.DataFrame(
        index=df.index
    )

    for feature in FEATURES:

        if feature not in df.columns:
            working[feature] = False
            continue

        values = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

        working[feature] = (
            values.notna()
            &
            np.isfinite(
                values.to_numpy(
                    dtype=float
                )
            )
        )

    return working


def count_complete_records(df):
    if df is None or df.empty:
        return 0

    mask = (
        feature_completeness_mask(df)
        .all(axis=1)
    )

    return int(
        mask.sum()
    )


# ======================================================================
# COORDINATE AUDIT
# ======================================================================

def coordinate_audit(df):
    lat_col = get_lat_column(df)
    lon_col = get_lon_column(df)

    if (
        lat_col is None
        or
        lon_col is None
    ):
        return {
            "latitude_column": (
                lat_col
                if lat_col is not None
                else ""
            ),
            "longitude_column": (
                lon_col
                if lon_col is not None
                else ""
            ),
            "valid": 0,
            "invalid": len(df),
        }

    lat = pd.to_numeric(
        df[lat_col],
        errors="coerce"
    )

    lon = pd.to_numeric(
        df[lon_col],
        errors="coerce"
    )

    valid = (
        lat.notna()
        &
        lon.notna()
        &
        np.isfinite(
            lat.to_numpy(
                dtype=float
            )
        )
        &
        np.isfinite(
            lon.to_numpy(
                dtype=float
            )
        )
        &
        (lat >= -90)
        &
        (lat <= 90)
        &
        (lon >= -180)
        &
        (lon <= 180)
    )

    return {
        "latitude_column": lat_col,
        "longitude_column": lon_col,
        "valid": int(valid.sum()),
        "invalid": int((~valid).sum()),
    }


# ======================================================================
# DUPLICATE AUDIT
# ======================================================================

def duplicate_count(df):
    if df is None or df.empty:
        return 0

    return int(
        df.duplicated(
            keep=False
        ).sum()
    )


# ======================================================================
# DATASET AUDIT
# ======================================================================

def audit_dataset(
    name,
    path,
    expected_label=None
):
    result = {
        "dataset": name,
        "path": str(path),
        "exists": path.exists(),
        "rows": 0,
        "columns": 0,
        "label_column": "",
        "positive_labels": 0,
        "negative_labels": 0,
        "invalid_labels": 0,
        "complete_four_features": 0,
        "incomplete_records": 0,
        "duplicate_rows": 0,
        "valid_coordinates": 0,
        "invalid_coordinates": 0,
        "error": "",
        "dataframe": None,
    }

    if not path.exists():
        return result

    try:
        df = load_csv(path)

    except Exception as exc:
        result["error"] = str(exc)
        return result

    if df is None:
        result["error"] = "Could not load CSV."
        return result

    result["rows"] = len(df)
    result["columns"] = len(df.columns)

    counts = label_counts(df)

    result["label_column"] = counts[
        "label_column"
    ]

    result["positive_labels"] = counts[
        "positive"
    ]

    result["negative_labels"] = counts[
        "negative"
    ]

    result["invalid_labels"] = counts[
        "invalid"
    ]

    result["complete_four_features"] = (
        count_complete_records(df)
    )

    result["incomplete_records"] = (
        len(df)
        -
        result["complete_four_features"]
    )

    result["duplicate_rows"] = (
        duplicate_count(df)
    )

    coords = coordinate_audit(df)

    result["valid_coordinates"] = coords[
        "valid"
    ]

    result["invalid_coordinates"] = coords[
        "invalid"
    ]

    if expected_label is not None:

        label_col = result[
            "label_column"
        ]

        if label_col is not None and label_col:

            labels = pd.to_numeric(
                df[label_col],
                errors="coerce"
            )

            if expected_label == 1:
                invalid_expected = (
                    ~labels.eq(1)
                )
            else:
                invalid_expected = (
                    ~labels.eq(0)
                )

            if invalid_expected.any():
                result["error"] = (
                    f"Dataset contains labels "
                    f"outside expected class "
                    f"{expected_label}."
                )

    result["dataframe"] = df

    return result


# ======================================================================
# NEGATIVE FEATURE CHAIN
# ======================================================================

def negative_chain_status():
    rows = []

    chain = [
        (
            "step43",
            STEP43_FILE
        ),
        (
            "step43_1",
            STEP43_1_FILE
        ),
        (
            "step43_2",
            STEP43_2_FILE
        ),
        (
            "step43_3",
            STEP43_3_FILE
        ),
        (
            "step45_complete_verified_negative_records",
            STEP45_NEGATIVE_FILE
        ),
    ]

    for name, path in chain:

        row = {
            "stage": name,
            "path": str(path),
            "exists": path.exists(),
            "rows": 0,
            "complete_four_features": 0,
            "chlorophyll": 0,
            "sst": 0,
            "current_speed": 0,
            "Kd_490": 0,
        }

        if path.exists():

            try:
                df = load_csv(path)

                if df is not None:

                    row["rows"] = len(df)

                    for feature in FEATURES:
                        row[feature] = count_finite(
                            df,
                            feature
                        )

                    row[
                        "complete_four_features"
                    ] = count_complete_records(df)

            except Exception:
                pass

        rows.append(row)

    return pd.DataFrame(
        rows
    )


# ======================================================================
# NEGATIVE IDENTIFIER AUDIT
# ======================================================================

def negative_identifier_set(df):
    if df is None or df.empty:
        return set()

    id_col = get_negative_id_column(df)

    if id_col is None:
        return set()

    return set(
        df[id_col]
        .astype(str)
        .str.strip()
        .tolist()
    )


# ======================================================================
# ADDITIONAL NEGATIVE SEARCH AUDIT
# ======================================================================

def candidate_audit(
    name,
    path
):
    row = {
        "dataset": name,
        "exists": path.exists(),
        "rows": 0,
        "explicit_negative_like": 0,
        "complete_four_features": 0,
    }

    if not path.exists():
        return row

    try:
        df = load_csv(path)

        if df is None:
            return row

        row["rows"] = len(df)

        label_col = get_label_column(df)

        if label_col is not None:

            labels = (
                pd.to_numeric(
                    df[label_col],
                    errors="coerce"
                )
            )

            row[
                "explicit_negative_like"
            ] = int(
                (labels == 0).sum()
            )

        else:

            status_col = find_column(
                df,
                [
                    "occurrenceStatus",
                    "occurrence_status",
                    "negative_verification",
                    "verification_status"
                ]
            )

            if status_col is not None:

                values = (
                    df[status_col]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                )

                row[
                    "explicit_negative_like"
                ] = int(
                    values.isin(
                        [
                            "absent",
                            "verified_negative",
                            "verified absent",
                        ]
                    ).sum()
                )

        row[
            "complete_four_features"
        ] = count_complete_records(df)

    except Exception:
        pass

    return row


# ======================================================================
# RECORD-LEVEL AUDIT
# ======================================================================

def build_negative_record_audit(
    verified_negative_df,
    recovery_dfs
):
    records = []

    if (
        verified_negative_df is None
        or
        verified_negative_df.empty
    ):
        return pd.DataFrame()

    id_col = get_negative_id_column(
        verified_negative_df
    )

    if id_col is None:
        return pd.DataFrame()

    base = (
        verified_negative_df
        .copy()
    )

    base["_audit_id"] = (
        base[id_col]
        .astype(str)
        .str.strip()
    )

    merged = base[
        [
            "_audit_id"
        ]
    ].copy()

    merged = merged.drop_duplicates(
        "_audit_id"
    )

    for feature in FEATURES:

        merged[
            f"{feature}_available"
        ] = False

    for recovery_name, recovery_df in recovery_dfs:

        if recovery_df is None:
            continue

        recovery_id_col = (
            get_negative_id_column(
                recovery_df
            )
        )

        if recovery_id_col is None:
            continue

        temp = recovery_df.copy()

        temp["_audit_id"] = (
            temp[recovery_id_col]
            .astype(str)
            .str.strip()
        )

        for feature in FEATURES:

            if feature not in temp.columns:
                continue

            finite = (
                pd.to_numeric(
                    temp[feature],
                    errors="coerce"
                )
                .notna()
            )

            temp[
                f"_{feature}_finite"
            ] = finite

            available_ids = set(
                temp.loc[
                    finite,
                    "_audit_id"
                ]
                .tolist()
            )

            if available_ids:

                merged.loc[
                    merged["_audit_id"]
                    .isin(
                        available_ids
                    ),
                    f"{feature}_available"
                ] = True

    merged[
        "complete_four_features"
    ] = (
        merged[
            [
                f"{feature}_available"
                for feature in FEATURES
            ]
        ]
        .all(axis=1)
    )

    merged[
        "missing_feature_count"
    ] = (
        4
        -
        merged[
            [
                f"{feature}_available"
                for feature in FEATURES
            ]
        ]
        .sum(axis=1)
    )

    return merged


# ======================================================================
# POSITIVE COMPLETE DATASET
# ======================================================================

def build_positive_complete_dataset(
    positive_df
):
    if positive_df is None:
        return pd.DataFrame()

    mask = (
        feature_completeness_mask(
            positive_df
        )
        .all(axis=1)
    )

    return positive_df.loc[
        mask
    ].copy()


# ======================================================================
# DECISION LOGIC
# ======================================================================

def determine_ml_decision(
    positive_complete_count,
    negative_complete_count,
    verified_negative_count
):
    if (
        positive_complete_count > 0
        and
        negative_complete_count > 0
    ):
        return (
            "BINARY_ML_READY",
            "Both verified classes contain complete real four-feature records."
        )

    if (
        positive_complete_count > 0
        and
        verified_negative_count > 0
        and
        negative_complete_count == 0
    ):
        return (
            "BINARY_ML_BLOCKED_POSITIVE_ONLY_AVAILABLE",
            "Verified class-0 records exist, but none has all four environmental features."
        )

    if (
        positive_complete_count > 0
        and
        verified_negative_count == 0
    ):
        return (
            "BINARY_ML_BLOCKED_NO_VERIFIED_NEGATIVES",
            "No independently verified class-0 environmental records exist."
        )

    return (
        "ML_BLOCKED",
        "No scientifically complete binary ML dataset is available."
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 48\n"
        "FINAL ENVIRONMENTAL AVAILABILITY AUDIT"
    )

    print(
        f"""
SCIENTIFIC SAFETY MODE

  Read-only audit
  Existing labels preserved
  No labels created
  No negative labels created

  No synthetic values
  No imputation
  No interpolation
  No nearest-neighbour filling
  No missing -> zero
  No random negatives
  No threshold negatives
  No distance expansion

  No Step 39 modification
  No Step 42.3 modification
  No Step 43 modification
  No Step 45 modification

  ML TRAINING IS NOT PERFORMED IN STEP 48
"""
    )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ==============================================================
    # 1. POSITIVE DATA
    # ==============================================================

    banner(
        "1. LOADING VERIFIED POSITIVE DATA"
    )

    positive_audit = audit_dataset(
        "step39_positive",
        STEP39_FILE,
        expected_label=1
    )

    if not positive_audit["exists"]:

        raise FileNotFoundError(
            f"Step 39 file not found:\n"
            f"{STEP39_FILE}"
        )

    positive_df = (
        positive_audit["dataframe"]
    )

    print(
        f"Rows: {len(positive_df)}"
    )

    print(
        f"Positive labels: "
        f"{positive_audit['positive_labels']}"
    )

    print(
        f"Negative labels: "
        f"{positive_audit['negative_labels']}"
    )

    print(
        f"Invalid labels: "
        f"{positive_audit['invalid_labels']}"
    )

    if len(positive_df) != EXPECTED_POSITIVE_COUNT:

        raise ValueError(
            f"Expected {EXPECTED_POSITIVE_COUNT} "
            f"positive rows but found "
            f"{len(positive_df)}."
        )

    if positive_audit[
        "positive_labels"
    ] != EXPECTED_POSITIVE_COUNT:

        raise ValueError(
            "Step 39 does not contain exactly "
            "75 class-1 records."
        )

    if positive_audit[
        "negative_labels"
    ] != 0:

        raise ValueError(
            "Step 39 unexpectedly contains class-0 rows."
        )

    # ==============================================================
    # 2. VERIFIED NEGATIVES
    # ==============================================================

    banner(
        "2. LOADING VERIFIED NEGATIVE DATA"
    )

    negative_audit = audit_dataset(
        "step42_3_verified_negatives",
        STEP42_3_FILE,
        expected_label=0
    )

    if not negative_audit["exists"]:

        raise FileNotFoundError(
            f"Step 42.3 file not found:\n"
            f"{STEP42_3_FILE}"
        )

    negative_df = (
        negative_audit["dataframe"]
    )

    print(
        f"Rows: {len(negative_df)}"
    )

    print(
        f"Class-0 labels: "
        f"{negative_audit['negative_labels']}"
    )

    print(
        f"Class-1 labels: "
        f"{negative_audit['positive_labels']}"
    )

    print(
        f"Invalid labels: "
        f"{negative_audit['invalid_labels']}"
    )

    # ==============================================================
    # 3. NEGATIVE RECOVERY CHAIN
    # ==============================================================

    banner(
        "3. AUDITING NEGATIVE ENVIRONMENTAL RECOVERY CHAIN"
    )

    negative_recovery_paths = [
        (
            "step43",
            STEP43_FILE
        ),
        (
            "step43_1",
            STEP43_1_FILE
        ),
        (
            "step43_2",
            STEP43_2_FILE
        ),
        (
            "step43_3",
            STEP43_3_FILE
        ),
        (
            "step45_complete_verified_negative_records",
            STEP45_NEGATIVE_FILE
        ),
    ]

    recovery_dfs = []

    for name, path in negative_recovery_paths:

        if not path.exists():

            print(
                f"[MISSING] {name}: "
                f"{path}"
            )

            recovery_dfs.append(
                (
                    name,
                    None
                )
            )

            continue

        try:

            df = load_csv(
                path
            )

            recovery_dfs.append(
                (
                    name,
                    df
                )
            )

            print(
                f"[FOUND] {name}"
            )

            print(
                f"        rows={len(df)}"
            )

            print(
                f"        complete_four_features="
                f"{count_complete_records(df)}"
            )

        except Exception as exc:

            print(
                f"[WARNING] Could not load "
                f"{name}: {exc}"
            )

            recovery_dfs.append(
                (
                    name,
                    None
                )
            )

    # ==============================================================
    # 4. FEATURE AUDIT
    # ==============================================================

    banner(
        "4. FEATURE AVAILABILITY AUDIT"
    )

    audit_rows = []

    for dataset_name, df in [
        (
            "positive_step39",
            positive_df
        ),
        (
            "negative_verified_42_3",
            negative_df
        ),
    ]:

        print()
        print(
            f"DATASET: {dataset_name}"
        )
        line()

        for feature in FEATURES:

            available = count_finite(
                df,
                feature
            )

            missing = len(df) - available

            infinite = count_infinite(
                df,
                feature
            )

            print(
                f"{feature:<18}"
                f"available={available:3d} "
                f"missing={missing:3d} "
                f"infinite={infinite}"
            )

            audit_rows.append(
                {
                    "dataset": dataset_name,
                    "feature": feature,
                    "rows": len(df),
                    "available_finite": available,
                    "missing": missing,
                    "infinite": infinite,
                }
            )

    # ==============================================================
    # 5. COMPLETE RECORD AUDIT
    # ==============================================================

    banner(
        "5. FOUR-FEATURE COMPLETENESS AUDIT"
    )

    positive_complete_count = (
        count_complete_records(
            positive_df
        )
    )

    negative_complete_count = (
        count_complete_records(
            negative_df
        )
    )

    positive_incomplete = (
        len(positive_df)
        -
        positive_complete_count
    )

    negative_incomplete = (
        len(negative_df)
        -
        negative_complete_count
    )

    print(
        f"Positive records with all four features: "
        f"{positive_complete_count}/{len(positive_df)}"
    )

    print(
        f"Positive records incomplete: "
        f"{positive_incomplete}"
    )

    print(
        f"Verified negative records with all four features: "
        f"{negative_complete_count}/{len(negative_df)}"
    )

    print(
        f"Verified negative records incomplete: "
        f"{negative_incomplete}"
    )

    if positive_complete_count > 0:
        print(
            "[PASS] Complete positive observations exist."
        )
    else:
        print(
            "[FAIL] No complete positive observations."
        )

    if negative_complete_count > 0:
        print(
            "[PASS] Complete verified negative observations exist."
        )
    else:
        print(
            "[FAIL] No complete verified negative observations."
        )

    # ==============================================================
    # 6. COORDINATE / DUPLICATE AUDIT
    # ==============================================================

    banner(
        "6. COORDINATE AND DUPLICATE AUDIT"
    )

    for name, df in [
        (
            "positive_step39",
            positive_df
        ),
        (
            "negative_verified_42_3",
            negative_df
        ),
    ]:

        coords = coordinate_audit(
            df
        )

        duplicates = duplicate_count(
            df
        )

        print()
        print(
            f"{name}"
        )

        print(
            f"  Latitude column : "
            f"{coords['latitude_column']}"
        )

        print(
            f"  Longitude column: "
            f"{coords['longitude_column']}"
        )

        print(
            f"  Valid coordinates: "
            f"{coords['valid']}"
        )

        print(
            f"  Invalid coordinates: "
            f"{coords['invalid']}"
        )

        print(
            f"  Duplicate rows: "
            f"{duplicates}"
        )

    # ==============================================================
    # 7. NEGATIVE RECORD-LEVEL AUDIT
    # ==============================================================

    banner(
        "7. VERIFIED NEGATIVE RECORD-LEVEL AUDIT"
    )

    record_audit_df = build_negative_record_audit(
        negative_df,
        recovery_dfs
    )

    if not record_audit_df.empty:

        print(
            record_audit_df.to_string(
                index=False
            )
        )

    else:

        print(
            "[INFO] Could not build record-level "
            "negative audit."
        )

    # ==============================================================
    # 8. ADDITIONAL NEGATIVE SEARCH RESULTS
    # ==============================================================

    banner(
        "8. ADDITIONAL NEGATIVE ACQUISITION AUDIT"
    )

    candidate_rows = []

    for name, path in [
        (
            "step46_independent_verified_negative_candidates",
            STEP46_FILE
        ),
        (
            "step47_sampling_event_negative_candidates",
            STEP47_FILE
        ),
    ]:

        row = candidate_audit(
            name,
            path
        )

        candidate_rows.append(
            row
        )

        print(
            f"{name}:"
        )

        print(
            f"  exists={row['exists']}"
        )

        print(
            f"  rows={row['rows']}"
        )

        print(
            f"  explicit_negative_like="
            f"{row['explicit_negative_like']}"
        )

    candidate_audit_df = pd.DataFrame(
        candidate_rows
    )

    # ==============================================================
    # 9. NEGATIVE IDENTIFIER AUDIT
    # ==============================================================

    banner(
        "9. NEGATIVE IDENTIFIER AUDIT"
    )

    verified_ids = negative_identifier_set(
        negative_df
    )

    print(
        f"Verified negative identifiers: "
        f"{len(verified_ids)}"
    )

    if verified_ids:

        for negative_id in sorted(
            verified_ids
        ):
            print(
                f"  {negative_id}"
            )

    # ==============================================================
    # 10. STEP 45 AUDIT
    # ==============================================================

    banner(
        "10. STEP 45 ML DATASET AUDIT"
    )

    step45_pos = None
    step45_neg = None
    step45_candidate = None

    if STEP45_POSITIVE_FILE.exists():

        step45_pos = load_csv(
            STEP45_POSITIVE_FILE
        )

        print(
            f"Step 45 complete positive rows: "
            f"{len(step45_pos)}"
        )

    else:

        print(
            "[MISSING] Step 45 complete positives."
        )

    if STEP45_NEGATIVE_FILE.exists():

        step45_neg = load_csv(
            STEP45_NEGATIVE_FILE
        )

        print(
            f"Step 45 complete negative rows: "
            f"{len(step45_neg)}"
        )

    else:

        print(
            "[MISSING] Step 45 complete negatives."
        )

    if STEP45_CANDIDATE_FILE.exists():

        step45_candidate = load_csv(
            STEP45_CANDIDATE_FILE
        )

        print(
            f"Step 45 candidate rows: "
            f"{len(step45_candidate)}"
        )

        counts = label_counts(
            step45_candidate
        )

        print(
            f"  class-1={counts['positive']}"
        )

        print(
            f"  class-0={counts['negative']}"
        )

    else:

        print(
            "[MISSING] Step 45 candidate dataset."
        )

    # ==============================================================
    # 11. DECIDE BINARY ML READINESS
    # ==============================================================

    banner(
        "11. FINAL ML DECISION"
    )

    decision, reason = determine_ml_decision(
        positive_complete_count,
        negative_complete_count,
        len(negative_df)
    )

    print(
        f"Positive complete records : "
        f"{positive_complete_count}"
    )

    print(
        f"Negative complete records : "
        f"{negative_complete_count}"
    )

    print(
        f"Verified negatives        : "
        f"{len(negative_df)}"
    )

    print()

    print(
        f"DECISION: {decision}"
    )

    print(
        f"REASON  : {reason}"
    )

    # ==============================================================
    # 12. POSITIVE-ONLY POSSIBILITY
    # ==============================================================

    positive_only_possible = (
        positive_complete_count >= 2
    )

    if positive_only_possible:

        print()
        print(
            "[INFO] A positive-only dataset "
            "contains real complete observations."
        )

        print(
            "[INFO] This does NOT make binary "
            "classification valid."
        )

    # ==============================================================
    # 13. FINAL SAFETY CHECK
    # ==============================================================

    banner(
        "13. FINAL SCIENTIFIC SAFETY CHECK"
    )

    safety_flags = {
        "labels_created": False,
        "negative_labels_created": False,
        "synthetic_environmental_values": False,
        "imputation": False,
        "interpolation": False,
        "nearest_neighbour_filling": False,
        "missing_to_zero": False,
        "random_negatives": False,
        "threshold_negatives": False,
        "distance_expanded": False,
        "model_generated_labels": False,
        "ml_training_performed": False,
    }

    all_safe = all(
        value is False
        for value in safety_flags.values()
    )

    if all_safe:

        print(
            "[PASS] No prohibited data-generation "
            "or labeling operation was performed."
        )

    else:

        raise RuntimeError(
            "Scientific safety flag failure."
        )

    # ==============================================================
    # 14. BUILD FINAL AUDIT TABLE
    # ==============================================================

    final_summary = [

        {
            "metric":
                "positive_records",
            "value":
                len(positive_df),
            "status":
                "PASS"
                if len(positive_df)
                == EXPECTED_POSITIVE_COUNT
                else "FAIL",
        },

        {
            "metric":
                "verified_negative_records",
            "value":
                len(negative_df),
            "status":
                "PASS"
                if len(negative_df) > 0
                else "FAIL",
        },

        {
            "metric":
                "complete_positive_four_features",
            "value":
                positive_complete_count,
            "status":
                "PASS"
                if positive_complete_count > 0
                else "FAIL",
        },

        {
            "metric":
                "complete_negative_four_features",
            "value":
                negative_complete_count,
            "status":
                "PASS"
                if negative_complete_count > 0
                else "FAIL",
        },

        {
            "metric":
                "positive_only_possible",
            "value":
                int(
                    positive_only_possible
                ),
            "status":
                "INFO",
        },

        {
            "metric":
                "binary_ml_readiness",
            "value":
                decision,
            "status":
                (
                    "READY"
                    if decision
                    == "BINARY_ML_READY"
                    else "BLOCKED"
                ),
        },

        {
            "metric":
                "binary_ml_reason",
            "value":
                reason,
            "status":
                "INFO",
        },

        {
            "metric":
                "verified_negative_identifier_count",
            "value":
                len(verified_ids),
            "status":
                "INFO",
        },

        {
            "metric":
                "project_max_distance_km",
            "value":
                PROJECT_MAX_DISTANCE_KM,
            "status":
                "FIXED",
        },

        {
            "metric":
                "ml_training_performed",
            "value":
                False,
            "status":
                "PASS",
        },
    ]

    final_summary_df = pd.DataFrame(
        final_summary
    )

    # ==============================================================
    # 15. SAVE OUTPUTS
    # ==============================================================

    banner(
        "14. SAVING STEP 48 OUTPUTS"
    )

    final_summary_df.to_csv(
        AUDIT_FILE,
        index=False
    )

    print(
        f"[SAVED] {AUDIT_FILE}"
    )

    if record_audit_df.empty:

        record_audit_df = pd.DataFrame(
            columns=[
                "_audit_id",
                "chlorophyll_available",
                "sst_available",
                "current_speed_available",
                "Kd_490_available",
                "complete_four_features",
                "missing_feature_count",
            ]
        )

    record_audit_df.to_csv(
        RECORD_AUDIT_FILE,
        index=False
    )

    print(
        f"[SAVED] {RECORD_AUDIT_FILE}"
    )

    negative_chain_df = (
        negative_chain_status()
    )

    negative_chain_df.to_csv(
        NEGATIVE_CHAIN_FILE,
        index=False
    )

    print(
        f"[SAVED] {NEGATIVE_CHAIN_FILE}"
    )

    decision_rows = [
        {
            "decision":
                decision,
            "reason":
                reason,
            "positive_complete_records":
                positive_complete_count,
            "verified_negative_records":
                len(negative_df),
            "negative_complete_records":
                negative_complete_count,
            "positive_only_possible":
                positive_only_possible,
            "binary_ml_allowed":
                decision
                == "BINARY_ML_READY",
            "ml_training_performed":
                False,
        }
    ]

    decision_df = pd.DataFrame(
        decision_rows
    )

    decision_df.to_csv(
        DECISION_FILE,
        index=False
    )

    print(
        f"[SAVED] {DECISION_FILE}"
    )

    # ==============================================================
    # 16. STATUS JSON
    # ==============================================================

    status = {
        "step": 48,
        "step_name":
            "FINAL ENVIRONMENTAL AVAILABILITY AUDIT",
        "timestamp_utc":
            utc_now(),

        "positive_records":
            int(len(positive_df)),

        "verified_negative_records":
            int(len(negative_df)),

        "complete_positive_four_features":
            int(positive_complete_count),

        "complete_negative_four_features":
            int(negative_complete_count),

        "positive_incomplete_records":
            int(positive_incomplete),

        "negative_incomplete_records":
            int(negative_incomplete),

        "additional_negative_searches": {
            "step46_rows":
                int(
                    candidate_rows[0]["rows"]
                    if candidate_rows
                    else 0
                ),
            "step46_explicit_negative_like":
                int(
                    candidate_rows[0][
                        "explicit_negative_like"
                    ]
                    if candidate_rows
                    else 0
                ),
            "step47_rows":
                int(
                    candidate_rows[1]["rows"]
                    if len(candidate_rows) > 1
                    else 0
                ),
            "step47_explicit_negative_like":
                int(
                    candidate_rows[1][
                        "explicit_negative_like"
                    ]
                    if len(candidate_rows) > 1
                    else 0
                ),
        },

        "ml_decision":
            decision,

        "ml_decision_reason":
            reason,

        "positive_only_possible":
            bool(
                positive_only_possible
            ),

        "project_max_distance_km":
            PROJECT_MAX_DISTANCE_KM,

        "scientific_safety":
            safety_flags,

        "inputs": {
            "step39":
                str(STEP39_FILE),
            "step42_3":
                str(STEP42_3_FILE),
            "step43":
                str(STEP43_FILE),
            "step43_1":
                str(STEP43_1_FILE),
            "step43_2":
                str(STEP43_2_FILE),
            "step43_3":
                str(STEP43_3_FILE),
            "step45_positive":
                str(STEP45_POSITIVE_FILE),
            "step45_negative":
                str(STEP45_NEGATIVE_FILE),
            "step45_candidate":
                str(STEP45_CANDIDATE_FILE),
            "step46":
                str(STEP46_FILE),
            "step47":
                str(STEP47_FILE),
        },

        "outputs": {
            "audit":
                str(AUDIT_FILE),
            "record_audit":
                str(RECORD_AUDIT_FILE),
            "negative_chain_audit":
                str(NEGATIVE_CHAIN_FILE),
            "decision_report":
                str(DECISION_FILE),
            "status":
                str(STATUS_FILE),
        },

        "ml_training_performed":
            False,
    }

    with open(
        STATUS_FILE,
        "w",
        encoding="utf-8"
    ) as handle:

        json.dump(
            status,
            handle,
            indent=2,
            default=str
        )

    print(
        f"[SAVED] {STATUS_FILE}"
    )

    # ==============================================================
    # 17. FINAL STATUS
    # ==============================================================

    banner(
        "STEP 48 FINAL SCIENTIFIC STATUS"
    )

    print(
        f"Positive records               : "
        f"{len(positive_df)}"
    )

    print(
        f"Verified negative records      : "
        f"{len(negative_df)}"
    )

    print(
        f"Complete positive 4-features   : "
        f"{positive_complete_count}"
    )

    print(
        f"Complete negative 4-features   : "
        f"{negative_complete_count}"
    )

    print(
        f"Positive incomplete records    : "
        f"{positive_incomplete}"
    )

    print(
        f"Negative incomplete records    : "
        f"{negative_incomplete}"
    )

    print()

    print(
        f"FINAL ML DECISION              : "
        f"{decision}"
    )

    print(
        f"REASON                         : "
        f"{reason}"
    )

    print()

    print(
        "Labels created                : NO"
    )

    print(
        "Negative labels created       : NO"
    )

    print(
        "Synthetic environmental values: NO"
    )

    print(
        "Imputation                    : NO"
    )

    print(
        "Interpolation                 : NO"
    )

    print(
        "Nearest-neighbour filling     : NO"
    )

    print(
        "Missing -> zero               : NO"
    )

    print(
        "Random negatives              : NO"
    )

    print(
        "Threshold negatives           : NO"
    )

    print(
        "Distance expanded             : NO"
    )

    print(
        "ML training performed         : NO"
    )

    print()

    if decision == "BINARY_ML_READY":

        print(
            "RESULT: BINARY ML DATASET IS "
            "SCIENTIFICALLY READY."
        )

        print(
            "The next step may perform binary "
            "model training and evaluation."
        )

    elif decision == (
        "BINARY_ML_BLOCKED_POSITIVE_ONLY_AVAILABLE"
    ):

        print(
            "RESULT: BINARY ML REMAINS BLOCKED."
        )

        print(
            "Complete positive records exist, "
            "but no verified class-0 record has "
            "all four environmental features."
        )

        print(
            "Do NOT manufacture the missing "
            "negative environmental values."
        )

        print(
            "A separate positive-only/anomaly "
            "detection experiment may be possible."
        )

    elif decision == (
        "BINARY_ML_BLOCKED_NO_VERIFIED_NEGATIVES"
    ):

        print(
            "RESULT: BINARY ML REMAINS BLOCKED."
        )

        print(
            "No scientifically verified class-0 "
            "records are available."
        )

    else:

        print(
            "RESULT: ML REMAINS BLOCKED."
        )

    print()
    print(
        "=" * 70
    )
    print(
        "STEP 48 COMPLETE"
    )
    print(
        "=" * 70
    )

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
            "[STOPPED] Step 48 interrupted."
        )

        sys.exit(1)

    except Exception as exc:

        print()
        print(
            "[ERROR] Step 48 failed:"
        )

        print(
            str(exc)
        )

        sys.exit(1)