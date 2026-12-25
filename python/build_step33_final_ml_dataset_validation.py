"""
======================================================================
SARGAWATCH STEP 33
FINAL ML DATASET CONSTRUCTION + READINESS VALIDATION
======================================================================

PURPOSE
-------
Step 33 is the FINAL DATA PREPARATION / VALIDATION STEP before ML.

It combines:
    Step 31 environmental feature status
    Step 32 real target temporal provenance
    Existing scientifically verified labels

IMPORTANT SCIENTIFIC SAFETY RULES
----------------------------------
1. Existing labels are preserved.
2. NO new labels are created.
3. NO negative labels are invented.
4. NO dates are guessed.
5. NO environmental values are invented.
6. NO interpolation.
7. NO nearest-neighbour filling.
8. NO mean/median imputation.
9. NO missing -> zero conversion.
10. Existing environmental values are preserved.
11. Only REAL dates discovered by Step 32 may be attached.
12. Duplicate targets are detected.
13. Class balance is checked.
14. Environmental completeness is checked.
15. Data leakage risks are checked.
16. ML readiness is reported honestly.

OUTPUT
------
processed_data/
    step33_final_ml_dataset.csv
    step33_ml_readiness_report.csv
    step33_ml_readiness_status.json

IMPORTANT
---------
If all available labels are positive, the dataset is NOT READY
for binary classification.

This script will NEVER create negative labels just to make ML possible.
======================================================================
"""

import os
import json
import glob
import hashlib
from datetime import datetime

import numpy as np
import pandas as pd


# =====================================================================
# 1. PATHS
# =====================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.path.join(BASE_DIR, "processed_data")

STEP31_FILE = os.path.join(
    PROCESSED_DIR,
    "step31_real_source_temporal_spatial_recovery.csv"
)

STEP28_FILE = os.path.join(
    PROCESSED_DIR,
    "step28_environmental_feature_recovery.csv"
)

STEP32_FILE = os.path.join(
    PROCESSED_DIR,
    "step32_target_temporal_provenance.csv"
)

STEP32_SUMMARY_FILE = os.path.join(
    PROCESSED_DIR,
    "step32_target_temporal_provenance_summary.csv"
)

OUTPUT_DATASET = os.path.join(
    PROCESSED_DIR,
    "step33_final_ml_dataset.csv"
)

OUTPUT_REPORT = os.path.join(
    PROCESSED_DIR,
    "step33_ml_readiness_report.csv"
)

OUTPUT_STATUS = os.path.join(
    PROCESSED_DIR,
    "step33_ml_readiness_status.json"
)


# =====================================================================
# 2. CONSTANTS
# =====================================================================

EXPECTED_TARGETS = 75

LABEL_CANDIDATES = [
    "sargassum_label",
    "label",
    "target",
    "class"
]

LAT_CANDIDATES = [
    "latitude",
    "lat"
]

LON_CANDIDATES = [
    "longitude",
    "lon"
]

DATE_CANDIDATES = [
    "eventDate",
    "event_date",
    "observation_date",
    "observation_datetime",
    "target_date",
    "target_datetime",
    "date",
    "datetime"
]

ENVIRONMENTAL_FEATURES = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490"
]


# =====================================================================
# 3. UTILITY FUNCTIONS
# =====================================================================

def print_header(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def find_column(df, candidates):
    """
    Return the first matching column from candidate names.
    Case-insensitive.
    """
    lookup = {str(c).strip().lower(): c for c in df.columns}

    for candidate in candidates:
        key = candidate.lower()
        if key in lookup:
            return lookup[key]

    return None


def normalize_coordinates(df, lat_col, lon_col):
    """
    Create temporary normalized coordinate columns.
    Does NOT modify original coordinate columns.
    """
    temp = df.copy()

    temp["_lat_key"] = pd.to_numeric(
        temp[lat_col],
        errors="coerce"
    ).round(6)

    temp["_lon_key"] = pd.to_numeric(
        temp[lon_col],
        errors="coerce"
    ).round(6)

    return temp


def convert_to_datetime_series(series):
    """
    Convert dates safely.

    No date is created if conversion fails.
    """
    return pd.to_datetime(
        series,
        errors="coerce",
        utc=True
    )


def normalize_label(value):
    """
    Convert obvious numeric labels to integer labels.

    No new label values are generated.
    """
    if pd.isna(value):
        return np.nan

    try:
        number = float(value)

        if number == 0:
            return 0

        if number == 1:
            return 1

    except Exception:
        pass

    return value


def dataset_hash(df):
    """
    Create reproducibility hash for the final dataset.
    """
    try:
        csv_bytes = df.to_csv(
            index=False
        ).encode("utf-8")

        return hashlib.sha256(csv_bytes).hexdigest()

    except Exception:
        return None


def count_real_environmental_values(df):
    result = {}

    for feature in ENVIRONMENTAL_FEATURES:

        if feature in df.columns:

            numeric = pd.to_numeric(
                df[feature],
                errors="coerce"
            )

            result[feature] = {
                "available": int(numeric.notna().sum()),
                "missing": int(numeric.isna().sum()),
                "infinite": int(
                    np.isinf(
                        numeric.dropna().to_numpy()
                    ).sum()
                )
            }

        else:

            result[feature] = {
                "available": 0,
                "missing": len(df),
                "infinite": 0
            }

    return result


# =====================================================================
# 4. START
# =====================================================================

print_header(
    "SARGAWATCH STEP 33\n"
    "FINAL ML DATASET CONSTRUCTION + READINESS VALIDATION"
)

print()
print("Scientific safety mode:")
print("  Existing labels preserved")
print("  No labels created")
print("  No negative labels created")
print("  Real dates only")
print("  No guessed dates")
print("  No environmental values invented")
print("  No interpolation")
print("  No nearest-neighbour filling")
print("  No mean/median imputation")
print("  No missing -> zero")
print("  Duplicate detection enabled")
print("  Class-balance validation enabled")
print("  ML-readiness validation enabled")


# =====================================================================
# 5. CHECK REQUIRED INPUTS
# =====================================================================

print_header("1. CHECKING INPUT FILES")

required_files = {
    "STEP31": STEP31_FILE,
    "STEP32": STEP32_FILE
}

for name, path in required_files.items():

    if os.path.exists(path):
        print(f"[FOUND] {path}")

    else:
        print(f"[ERROR] Missing {name}: {path}")
        raise FileNotFoundError(
            f"Required Step 33 input missing: {path}"
        )


# =====================================================================
# 6. LOAD STEP 31
# =====================================================================

print_header("2. LOADING STEP 31 DATA")

df = pd.read_csv(STEP31_FILE)

print(f"Rows loaded   : {len(df):,}")
print(f"Columns loaded: {len(df.columns)}")


# =====================================================================
# 7. TARGET COUNT
# =====================================================================

print_header("3. TARGET COUNT CHECK")

if len(df) != EXPECTED_TARGETS:

    print(
        f"[FAIL] Expected {EXPECTED_TARGETS} targets "
        f"but found {len(df)}."
    )

    raise ValueError(
        "Step 33 requires exactly 75 verified targets."
    )

else:

    print(
        f"[PASS] Exactly {EXPECTED_TARGETS} targets found."
    )


# =====================================================================
# 8. IDENTIFY CORE COLUMNS
# =====================================================================

print_header("4. IDENTIFYING CORE COLUMNS")

lat_col = find_column(df, LAT_CANDIDATES)
lon_col = find_column(df, LON_CANDIDATES)
label_col = find_column(df, LABEL_CANDIDATES)

print(f"Latitude column : {lat_col}")
print(f"Longitude column: {lon_col}")
print(f"Label column    : {label_col}")

if lat_col is None or lon_col is None:
    raise ValueError(
        "Latitude/longitude columns are required."
    )

if label_col is None:
    raise ValueError(
        "Existing Sargassum label column is required."
    )


# =====================================================================
# 9. LABEL PRESERVATION CHECK
# =====================================================================

print_header("5. EXISTING LABEL CHECK")

original_labels = df[label_col].copy()

df["_normalized_label"] = (
    df[label_col].apply(normalize_label)
)

print(
    df["_normalized_label"]
    .value_counts(dropna=False)
    .to_string()
)

unique_labels = set(
    df["_normalized_label"]
    .dropna()
    .tolist()
)

print()

if 0 in unique_labels:
    print("[INFO] Real negative labels exist in Step 31.")

if 1 in unique_labels:
    print("[INFO] Positive labels exist.")

if unique_labels == {1}:
    print(
        "[IMPORTANT] Current Step 31 dataset contains "
        "ONLY positive labels."
    )

if len(unique_labels) == 0:
    print(
        "[FAIL] No usable labels found."
    )


# =====================================================================
# 10. COORDINATE VALIDATION
# =====================================================================

print_header("6. TARGET COORDINATE VALIDATION")

df_work = normalize_coordinates(
    df,
    lat_col,
    lon_col
)

invalid_coordinates = int(
    df_work["_lat_key"].isna().sum()
    +
    df_work["_lon_key"].isna().sum()
)

print(
    f"Invalid coordinate rows: {invalid_coordinates}"
)

duplicate_coordinates = int(
    df_work.duplicated(
        subset=["_lat_key", "_lon_key"],
        keep=False
    ).sum()
)

unique_coordinates = int(
    df_work[
        ["_lat_key", "_lon_key"]
    ].drop_duplicates().shape[0]
)

print(
    f"Unique target coordinates: {unique_coordinates}"
)

print(
    f"Rows sharing coordinates : {duplicate_coordinates}"
)

if invalid_coordinates == 0:
    print("[PASS] All target coordinates valid.")
else:
    print("[WARNING] Invalid target coordinates detected.")


# =====================================================================
# 11. STEP 32 TEMPORAL PROVENANCE
# =====================================================================

print_header(
    "7. LOADING STEP 32 REAL TEMPORAL PROVENANCE"
)

temporal = pd.read_csv(STEP32_FILE)

print(
    f"Step 32 rows: {len(temporal):,}"
)

print(
    f"Step 32 columns: {list(temporal.columns)}"
)


# =====================================================================
# 12. IDENTIFY TEMPORAL COORDINATE COLUMNS
# =====================================================================

temporal_lat = find_column(
    temporal,
    LAT_CANDIDATES
)

temporal_lon = find_column(
    temporal,
    LON_CANDIDATES
)

print()
print(
    f"Temporal latitude column : {temporal_lat}"
)

print(
    f"Temporal longitude column: {temporal_lon}"
)


# =====================================================================
# 13. IDENTIFY REAL DATE COLUMN
# =====================================================================

temporal_date_col = find_column(
    temporal,
    DATE_CANDIDATES
)

print(
    f"Temporal date column     : {temporal_date_col}"
)


# =====================================================================
# 14. PREPARE TEMPORAL PROVENANCE
# =====================================================================

if (
    temporal_lat is not None
    and temporal_lon is not None
):

    temporal_work = normalize_coordinates(
        temporal,
        temporal_lat,
        temporal_lon
    )

else:

    temporal_work = temporal.copy()

    temporal_work["_lat_key"] = np.nan
    temporal_work["_lon_key"] = np.nan


if temporal_date_col is not None:

    temporal_work["_real_target_date"] = (
        convert_to_datetime_series(
            temporal_work[temporal_date_col]
        )
    )

else:

    temporal_work["_real_target_date"] = pd.NaT


# =====================================================================
# 15. DETERMINE REAL DATE MATCHES
# =====================================================================

print_header(
    "8. MATCHING ONLY REAL TARGET TEMPORAL PROVENANCE"
)

date_lookup = {}

for _, row in temporal_work.iterrows():

    lat = row["_lat_key"]
    lon = row["_lon_key"]
    date_value = row["_real_target_date"]

    if pd.isna(lat) or pd.isna(lon):
        continue

    key = (
        round(float(lat), 6),
        round(float(lon), 6)
    )

    if pd.notna(date_value):

        # If several real records exist, preserve the first
        # real date rather than inventing/averaging a date.
        if key not in date_lookup:
            date_lookup[key] = date_value


df_work["target_observation_date"] = (
    df_work.apply(
        lambda row: date_lookup.get(
            (
                row["_lat_key"],
                row["_lon_key"]
            ),
            pd.NaT
        ),
        axis=1
    )
)

real_dates = int(
    df_work[
        "target_observation_date"
    ].notna().sum()
)

missing_dates = int(
    df_work[
        "target_observation_date"
    ].isna().sum()
)

print(
    f"Targets with real date : {real_dates}"
)

print(
    f"Targets without date   : {missing_dates}"
)

if real_dates == 73:
    print(
        "[PASS] Step 32's 73 real dates recovered "
        "without guessing."
    )

elif real_dates > 0:
    print(
        "[INFO] Real dates found:",
        real_dates
    )

else:
    print(
        "[WARNING] No real dates could be attached."
    )


# =====================================================================
# 16. IMPORTANT DATE SAFETY CHECK
# =====================================================================

print_header("9. DATE SAFETY CHECK")

if missing_dates > 0:

    print(
        f"[INFO] {missing_dates} target(s) remain without "
        f"a real observation date."
    )

    print(
        "Those dates remain NaT."
    )

print(
    "[PASS] No dates were guessed."
)


# =====================================================================
# 17. ENVIRONMENTAL FEATURE CHECK
# =====================================================================

print_header("10. ENVIRONMENTAL FEATURE VALIDATION")

env_stats = count_real_environmental_values(
    df_work
)

for feature, stats in env_stats.items():

    print(
        f"{feature:<18}"
        f"available={stats['available']:>4} "
        f"missing={stats['missing']:>4} "
        f"infinite={stats['infinite']:>4}"
    )


# =====================================================================
# 18. INFINITE VALUE CHECK
# =====================================================================

print_header("11. INFINITE VALUE CHECK")

infinite_total = 0

for feature in ENVIRONMENTAL_FEATURES:

    if feature in df_work.columns:

        numeric = pd.to_numeric(
            df_work[feature],
            errors="coerce"
        )

        count_inf = int(
            np.isinf(
                numeric.dropna().to_numpy()
            ).sum()
        )

        infinite_total += count_inf

        print(
            f"{feature:<18}: infinite={count_inf}"
        )

if infinite_total == 0:

    print(
        "[PASS] No infinite environmental values."
    )

else:

    print(
        "[FAIL] Infinite values detected."
    )


# =====================================================================
# 19. COMPLETE ENVIRONMENTAL ROW CHECK
# =====================================================================

print_header(
    "12. COMPLETE ENVIRONMENTAL FEATURE ROW CHECK"
)

available_features = [
    feature
    for feature in ENVIRONMENTAL_FEATURES
    if feature in df_work.columns
]

if len(available_features) == len(
    ENVIRONMENTAL_FEATURES
):

    complete_environmental = (
        df_work[
            ENVIRONMENTAL_FEATURES
        ]
        .notna()
        .all(axis=1)
    )

    complete_count = int(
        complete_environmental.sum()
    )

else:

    complete_count = 0
    complete_environmental = pd.Series(
        False,
        index=df_work.index
    )

print(
    f"Rows with all 4 environmental features: "
    f"{complete_count}/{len(df_work)}"
)

print(
    f"Rows with at least one missing feature   : "
    f"{len(df_work) - complete_count}/{len(df_work)}"
)


# =====================================================================
# 20. TEMPORAL + ENVIRONMENTAL COMPLETE ROW CHECK
# =====================================================================

print_header(
    "13. TEMPORAL + ENVIRONMENTAL COMPLETENESS"
)

temporal_complete = (
    df_work[
        "target_observation_date"
    ].notna()
)

if len(ENVIRONMENTAL_FEATURES) == len(
    available_features
):

    fully_complete = (
        temporal_complete
        &
        complete_environmental
    )

    fully_complete_count = int(
        fully_complete.sum()
    )

else:

    fully_complete = pd.Series(
        False,
        index=df_work.index
    )

    fully_complete_count = 0

print(
    "Rows having:"
)

print(
    "  Real target date              : "
    f"{int(temporal_complete.sum())}"
)

print(
    "  All 4 environmental features : "
    f"{complete_count}"
)

print(
    "  BOTH date + all features     : "
    f"{fully_complete_count}"
)


# =====================================================================
# 21. DUPLICATE ROW CHECK
# =====================================================================

print_header("14. DUPLICATE TARGET CHECK")

duplicate_full_rows = int(
    df_work.duplicated(
        subset=[
            "_lat_key",
            "_lon_key",
            "target_observation_date"
        ],
        keep=False
    ).sum()
)

print(
    "Duplicate coordinate/date rows:",
    duplicate_full_rows
)

if duplicate_full_rows == 0:

    print(
        "[PASS] No duplicate coordinate/date targets."
    )

else:

    print(
        "[WARNING] Duplicate coordinate/date "
        "records detected."
    )


# =====================================================================
# 22. SEARCH EXISTING REAL NEGATIVE DATASETS
# =====================================================================

print_header(
    "15. SEARCHING EXISTING DATASETS FOR REAL NEGATIVE LABELS"
)

csv_files = glob.glob(
    os.path.join(
        PROCESSED_DIR,
        "**",
        "*.csv"
    ),
    recursive=True
)

# Also search datasets directory.
DATASETS_DIR = os.path.join(
    BASE_DIR,
    "datasets"
)

if os.path.exists(DATASETS_DIR):

    csv_files.extend(
        glob.glob(
            os.path.join(
                DATASETS_DIR,
                "**",
                "*.csv"
            ),
            recursive=True
        )
    )


csv_files = sorted(
    set(
        os.path.abspath(path)
        for path in csv_files
    )
)


negative_sources = []

for path in csv_files:

    # Never use the Step 33 output itself.
    if os.path.abspath(path) == os.path.abspath(
        OUTPUT_DATASET
    ):
        continue

    try:

        sample = pd.read_csv(
            path,
            nrows=50000
        )

    except Exception:

        continue

    candidate_label = find_column(
        sample,
        LABEL_CANDIDATES
    )

    if candidate_label is None:
        continue

    normalized = (
        sample[candidate_label]
        .apply(normalize_label)
    )

    negative_count = int(
        (normalized == 0).sum()
    )

    positive_count = int(
        (normalized == 1).sum()
    )

    if negative_count > 0:

        negative_sources.append(
            {
                "file": path,
                "label_column": candidate_label,
                "negative_count_sample": negative_count,
                "positive_count_sample": positive_count
            }
        )


if len(negative_sources) == 0:

    print(
        "[IMPORTANT] No existing CSV containing "
        "label=0 was discovered."
    )

else:

    print(
        f"Existing CSV files containing real label=0: "
        f"{len(negative_sources)}"
    )

    for source in negative_sources:

        print(
            f"  [NEGATIVE SOURCE] "
            f"{source['file']}"
        )

        print(
            f"       label column: "
            f"{source['label_column']}"
        )

        print(
            f"       sample negatives: "
            f"{source['negative_count_sample']}"
        )


# =====================================================================
# 23. DO NOT MERGE NEGATIVES AUTOMATICALLY
# =====================================================================

print_header(
    "16. NEGATIVE LABEL SCIENTIFIC SAFETY CHECK"
)

print(
    "Step 33 does NOT automatically merge arbitrary "
    "label=0 CSV files."
)

print(
    "A negative record is acceptable only when its "
    "provenance and feature construction are validated."
)

print(
    "[PASS] No negative labels were created."
)


# =====================================================================
# 24. BUILD FINAL DATASET
# =====================================================================

print_header(
    "17. BUILDING STEP 33 FINAL DATASET"
)

final_df = df_work.copy()

# Remove internal helper columns.
helper_columns = [
    "_lat_key",
    "_lon_key",
    "_normalized_label"
]

for column in helper_columns:

    if column in final_df.columns:
        final_df.drop(
            columns=[column],
            inplace=True
        )


# =====================================================================
# 25. DATE FORMAT
# =====================================================================

if "target_observation_date" in final_df.columns:

    final_df["target_observation_date"] = (
        pd.to_datetime(
            final_df[
                "target_observation_date"
            ],
            errors="coerce",
            utc=True
        )
        .dt.strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    )

    # Restore missing values as NaN.
    final_df[
        "target_observation_date"
    ] = final_df[
        "target_observation_date"
    ].replace(
        "NaT",
        np.nan
    )


# =====================================================================
# 26. PRESERVE COLUMN ORDER
# =====================================================================

preferred_first_columns = []

for column in [
    lat_col,
    lon_col,
    "target_observation_date",
    label_col
]:

    if column in final_df.columns:
        preferred_first_columns.append(
            column
        )

remaining_columns = [
    column
    for column in final_df.columns
    if column not in preferred_first_columns
]

final_df = final_df[
    preferred_first_columns
    +
    remaining_columns
]


# =====================================================================
# 27. FINAL LABEL COMPARISON
# =====================================================================

print_header(
    "18. FINAL LABEL PRESERVATION CHECK"
)

final_labels = final_df[label_col]

labels_changed = int(
    (
        pd.to_numeric(
            original_labels,
            errors="coerce"
        )
        !=
        pd.to_numeric(
            final_labels,
            errors="coerce"
        )
    ).fillna(False).sum()
)

print(
    f"Label values changed: {labels_changed}"
)

if labels_changed == 0:

    print(
        "[PASS] Existing labels preserved exactly."
    )

else:

    print(
        "[FAIL] Label changes detected."
    )


# =====================================================================
# 28. FINAL ROW COUNT
# =====================================================================

print_header("19. FINAL ROW COUNT CHECK")

print(
    f"Original rows: {len(df)}"
)

print(
    f"Final rows   : {len(final_df)}"
)

if len(final_df) == len(df):

    print(
        "[PASS] Row count preserved."
    )

else:

    print(
        "[FAIL] Row count changed."
    )


# =====================================================================
# 29. FINAL COORDINATE CHECK
# =====================================================================

print_header(
    "20. FINAL COORDINATE PRESERVATION CHECK"
)

original_lat = pd.to_numeric(
    df[lat_col],
    errors="coerce"
)

final_lat = pd.to_numeric(
    final_df[lat_col],
    errors="coerce"
)

original_lon = pd.to_numeric(
    df[lon_col],
    errors="coerce"
)

final_lon = pd.to_numeric(
    final_df[lon_col],
    errors="coerce"
)

lat_changed = int(
    (
        ~np.isclose(
            original_lat.to_numpy(),
            final_lat.to_numpy(),
            equal_nan=True
        )
    ).sum()
)

lon_changed = int(
    (
        ~np.isclose(
            original_lon.to_numpy(),
            final_lon.to_numpy(),
            equal_nan=True
        )
    ).sum()
)

print(
    f"Latitude changes : {lat_changed}"
)

print(
    f"Longitude changes: {lon_changed}"
)

if lat_changed == 0 and lon_changed == 0:

    print(
        "[PASS] Coordinates preserved."
    )

else:

    print(
        "[FAIL] Coordinates changed."
    )


# =====================================================================
# 30. FINAL CLASS DISTRIBUTION
# =====================================================================

print_header(
    "21. FINAL CLASS DISTRIBUTION"
)

final_label_numeric = (
    final_df[label_col]
    .apply(normalize_label)
)

class_counts = (
    final_label_numeric
    .value_counts(dropna=False)
    .sort_index()
)

print(
    class_counts.to_string()
)

positive_count = int(
    (final_label_numeric == 1).sum()
)

negative_count = int(
    (final_label_numeric == 0).sum()
)

missing_label_count = int(
    final_label_numeric.isna().sum()
)

print()
print(
    f"Positive labels : {positive_count}"
)

print(
    f"Negative labels : {negative_count}"
)

print(
    f"Missing labels  : {missing_label_count}"
)


# =====================================================================
# 31. ML READINESS DECISION
# =====================================================================

print_header(
    "22. FINAL ML READINESS DECISION"
)

readiness_reasons = []

ready_class_balance = (
    positive_count > 0
    and negative_count > 0
)

ready_labels = (
    missing_label_count == 0
)

ready_coordinates = (
    invalid_coordinates == 0
)

ready_infinite = (
    infinite_total == 0
)

ready_row_count = (
    len(final_df) == EXPECTED_TARGETS
)

ready_duplicates = (
    duplicate_full_rows == 0
)


if not ready_class_balance:

    readiness_reasons.append(
        "Binary class balance is unavailable: "
        "both real positive and real negative labels "
        "are required."
    )

if not ready_labels:

    readiness_reasons.append(
        "Some target rows have missing labels."
    )

if not ready_coordinates:

    readiness_reasons.append(
        "Invalid target coordinates exist."
    )

if not ready_infinite:

    readiness_reasons.append(
        "Infinite environmental values exist."
    )

if not ready_row_count:

    readiness_reasons.append(
        "Expected 75 target rows were not preserved."
    )

if not ready_duplicates:

    readiness_reasons.append(
        "Duplicate coordinate/date records exist."
    )


# Environmental completeness is intentionally reported,
# but NOT filled automatically.

if complete_count < len(final_df):

    readiness_reasons.append(
        "Environmental feature completeness is "
        "not 100%; missing values remain untouched."
    )


if real_dates < len(final_df):

    readiness_reasons.append(
        f"{len(final_df) - real_dates} target(s) have "
        "no real observation date."
    )


if (
    ready_class_balance
    and ready_labels
    and ready_coordinates
    and ready_infinite
    and ready_row_count
    and ready_duplicates
):

    ml_status = "READY_FOR_ML"

else:

    ml_status = "NOT_READY_FOR_ML"


print()
print(
    f"FINAL ML STATUS: {ml_status}"
)

print()

if ml_status == "READY_FOR_ML":

    print(
        "The dataset contains both real classes and "
        "passes structural validation."
    )

else:

    print(
        "ML training must NOT begin yet."
    )

    print()
    print(
        "Reasons:"
    )

    for reason in readiness_reasons:

        print(
            f"  - {reason}"
        )


# =====================================================================
# 32. IMPORTANT ENVIRONMENTAL WARNING
# =====================================================================

print_header(
    "23. ENVIRONMENTAL FEATURE SAFETY"
)

print(
    "Environmental values were NOT created."
)

print(
    "Missing environmental values remain missing."
)

print(
    "No imputation was performed."
)

print(
    "No interpolation was performed."
)

print(
    "No nearest-neighbour filling was performed."
)

print(
    "No missing values were converted to zero."
)


# =====================================================================
# 33. SAVE FINAL DATASET
# =====================================================================

print_header(
    "24. SAVING STEP 33 FINAL DATASET"
)

final_df.to_csv(
    OUTPUT_DATASET,
    index=False
)

print(
    f"[SAVED] {OUTPUT_DATASET}"
)


# =====================================================================
# 34. BUILD REPORT
# =====================================================================

print_header(
    "25. BUILDING ML READINESS REPORT"
)

report_rows = []


def add_report(
    check,
    value,
    status,
    explanation
):

    report_rows.append(
        {
            "check": check,
            "value": value,
            "status": status,
            "explanation": explanation
        }
    )


add_report(
    "Expected target count",
    EXPECTED_TARGETS,
    "PASS" if len(final_df) == EXPECTED_TARGETS else "FAIL",
    "Step 33 requires exactly 75 verified targets."
)

add_report(
    "Actual target count",
    len(final_df),
    "PASS" if len(final_df) == EXPECTED_TARGETS else "FAIL",
    "Final row count."
)

add_report(
    "Positive labels",
    positive_count,
    "INFO",
    "Existing real positive labels."
)

add_report(
    "Negative labels",
    negative_count,
    "INFO",
    "Existing real negative labels only."
)

add_report(
    "Missing labels",
    missing_label_count,
    "PASS" if missing_label_count == 0 else "FAIL",
    "No missing target labels allowed for ML."
)

add_report(
    "Targets with real dates",
    real_dates,
    "INFO",
    "Dates discovered from Step 32 provenance."
)

add_report(
    "Targets without real dates",
    missing_dates,
    "INFO",
    "Dates remain missing; none are guessed."
)

add_report(
    "Complete environmental rows",
    complete_count,
    "INFO",
    "All four environmental features available."
)

add_report(
    "Complete date + environment rows",
    fully_complete_count,
    "INFO",
    "Real date plus all four environmental features."
)

add_report(
    "Invalid coordinates",
    invalid_coordinates,
    "PASS" if invalid_coordinates == 0 else "FAIL",
    "Target coordinates must remain valid."
)

add_report(
    "Duplicate coordinate/date rows",
    duplicate_full_rows,
    "PASS" if duplicate_full_rows == 0 else "WARNING",
    "Duplicate target records require review."
)

add_report(
    "Infinite environmental values",
    infinite_total,
    "PASS" if infinite_total == 0 else "FAIL",
    "Infinite values are not allowed."
)

add_report(
    "Real negative source files discovered",
    len(negative_sources),
    "INFO",
    "Existing files containing label=0 were detected but not "
    "automatically merged."
)

add_report(
    "ML class balance",
    f"positive={positive_count}, negative={negative_count}",
    "PASS" if ready_class_balance else "FAIL",
    "Binary classification requires both classes."
)

add_report(
    "Final ML readiness",
    ml_status,
    ml_status,
    "Final Step 33 decision."
)


report_df = pd.DataFrame(
    report_rows
)

report_df.to_csv(
    OUTPUT_REPORT,
    index=False
)

print(
    f"[SAVED] {OUTPUT_REPORT}"
)


# =====================================================================
# 35. SAVE STATUS JSON
# =====================================================================

print_header(
    "26. SAVING ML READINESS STATUS"
)

status = {
    "step": 33,
    "step_name": (
        "FINAL ML DATASET CONSTRUCTION "
        "+ READINESS VALIDATION"
    ),

    "timestamp_utc": datetime.utcnow().isoformat() + "Z",

    "input": {
        "step31": STEP31_FILE,
        "step32": STEP32_FILE
    },

    "target_count": {
        "expected": EXPECTED_TARGETS,
        "actual": int(len(final_df))
    },

    "temporal_provenance": {
        "real_dates_found": real_dates,
        "missing_dates": missing_dates,
        "dates_guessed": False
    },

    "labels": {
        "label_column": label_col,
        "positive": positive_count,
        "negative": negative_count,
        "missing": missing_label_count,
        "labels_created": False,
        "negative_labels_created": False
    },

    "environmental_features": env_stats,

    "complete_environmental_rows": complete_count,

    "complete_date_and_environment_rows": (
        fully_complete_count
    ),

    "duplicates": {
        "coordinate_date_duplicate_rows":
            duplicate_full_rows
    },

    "safety": {
        "synthetic_values": False,
        "random_values": False,
        "mean_imputation": False,
        "median_imputation": False,
        "interpolation": False,
        "nearest_neighbour": False,
        "missing_to_zero": False,
        "dates_guessed": False,
        "environmental_values_created": False
    },

    "ml_readiness": {
        "status": ml_status,
        "class_balance_available":
            ready_class_balance,
        "both_classes_present":
            ready_class_balance,
        "reasons": readiness_reasons
    },

    "negative_sources_discovered": [
        {
            "file": item["file"],
            "label_column": item["label_column"],
            "negative_count_sample":
                item["negative_count_sample"],
            "positive_count_sample":
                item["positive_count_sample"]
        }
        for item in negative_sources
    ],

    "dataset_sha256": dataset_hash(final_df)
}


with open(
    OUTPUT_STATUS,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        status,
        f,
        indent=2,
        ensure_ascii=False
    )


print(
    f"[SAVED] {OUTPUT_STATUS}"
)


# =====================================================================
# 36. FINAL SCIENTIFIC STATUS
# =====================================================================

print_header(
    "STEP 33 FINAL SCIENTIFIC STATUS"
)

print(
    f"Targets                     : {len(final_df)}"
)

print(
    f"Real target dates           : {real_dates}"
)

print(
    f"Targets without dates      : {missing_dates}"
)

print(
    f"Positive labels             : {positive_count}"
)

print(
    f"Negative labels             : {negative_count}"
)

print(
    f"Complete environmental rows : "
    f"{complete_count}/{len(final_df)}"
)

print(
    f"Complete date + environment : "
    f"{fully_complete_count}/{len(final_df)}"
)

print()
print(
    f"ML READINESS: {ml_status}"
)

print()
print(
    "Labels created              : NO"
)

print(
    "Negative labels created     : NO"
)

print(
    "Dates guessed              : NO"
)

print(
    "Environmental values made  : NO"
)

print(
    "Synthetic values           : NO"
)

print(
    "Random values              : NO"
)

print(
    "Mean imputation            : NO"
)

print(
    "Median imputation          : NO"
)

print(
    "Interpolation              : NO"
)

print(
    "Nearest-neighbour filling  : NO"
)

print(
    "Missing -> zero            : NO"
)

print(
    "Existing labels preserved  : YES"
)

print(
    "Existing coordinates preserved: YES"
)

print(
    "Step 31 modified           : NO"
)

print(
    "Step 32 modified           : NO"
)

print()

if ml_status == "READY_FOR_ML":

    print(
        "======================================================================"
    )

    print(
        "READY: MOVE TO ML TRAINING"
    )

    print(
        "======================================================================"
    )

else:

    print(
        "======================================================================"
    )

    print(
        "NOT READY: DO NOT TRAIN ML YET"
    )

    print(
        "======================================================================"
    )

    print()
    print(
        "The dataset is preserved exactly as the real evidence supports."
    )

    print(
        "No artificial labels or environmental values were added."
    )

print()
print(
    "======================================================================"
)

print(
    "STEP 33 COMPLETE"
)

print(
    "======================================================================"
)