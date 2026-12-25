"""
======================================================================
SARGAWATCH STEP 27
VALIDATE ENVIRONMENTAL FEATURES
======================================================================

PURPOSE
-------
Validate the environmental features associated with the verified
Sargassum target dataset before ML training.

STEP 23 STATUS
--------------
Step 23 currently contains:

    Verified positive labels = 75
    Verified negative labels = 0

STEP 25 STATUS
--------------
Step 25 found explicit GBIF absence records, but:

    Matched target negatives = 0

STEP 26 STATUS
--------------
Step 26 found explicit independent survey absence records, but:

    Matched target negatives = 0

Therefore Step 27 MUST NOT create or infer negative labels.

INPUT
-----
processed_data/
    step23_verified_sargassum/
        step23_verified_sargassum_labels.csv

FEATURES
--------
- chlorophyll
- sst
- current_speed
- Kd_490
- latitude
- longitude

LABEL
-----
sargassum_label

OUTPUT
------
processed_data/
    step27_validated_environmental_features.csv

    step27_environmental_validation_status.json

VALIDATION CHECKS
-----------------
1. Expected number of rows
2. Required columns
3. Duplicate target IDs
4. Duplicate coordinates
5. Numeric conversion
6. Missing environmental values
7. Infinite values
8. Invalid environmental values
9. Environmental feature ranges
10. Latitude/longitude validity
11. Missing labels
12. Label values
13. Label distribution
14. Number of positive labels
15. Number of negative labels
16. Feature completeness
17. Feature completeness by label
18. Binary ML readiness
19. Scientific safety checks

SCIENTIFIC SAFETY RULES
-----------------------
1. This step DOES NOT create labels.
2. This step DOES NOT infer absence.
3. No-record is NOT interpreted as absence.
4. Presence is NOT interpreted as absence.
5. Environmental thresholds are NOT used to create labels.
6. Random labels are NOT created.
7. Synthetic labels are NOT created.
8. Step 23 is NOT modified.
9. Step 25 is NOT modified.
10. Step 26 is NOT modified.
11. Binary ML training is allowed only when both label classes
    are actually present.
12. Complete environmental features alone are NOT sufficient
    for binary ML training.

IMPORTANT
---------
A dataset containing 75 positives and 0 negatives is scientifically
valid as a verified-positive dataset, but it is NOT a valid binary
classification training dataset.

Step 27 only validates and reports this condition.

======================================================================
"""

from pathlib import Path
import json

import pandas as pd
import numpy as np


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "processed_data"
    / "step23_verified_sargassum"
    / "step23_verified_sargassum_labels.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "step27_validated_environmental_features.csv"
)

STATUS_FILE = (
    OUTPUT_DIR
    / "step27_environmental_validation_status.json"
)


# ======================================================================
# CONFIGURATION
# ======================================================================

EXPECTED_ROWS = 75

FEATURE_COLUMNS = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
]

LOCATION_COLUMNS = [
    "latitude",
    "longitude",
]

LABEL_COLUMN = "sargassum_label"

REQUIRED_COLUMNS = (
    ["target_id"]
    + LOCATION_COLUMNS
    + FEATURE_COLUMNS
    + [LABEL_COLUMN]
)


# ======================================================================
# SCIENTIFIC RANGE CONFIGURATION
# ======================================================================

# These ranges are used ONLY for detecting obviously invalid
# environmental values.
#
# They DO NOT create Sargassum labels.
# They DO NOT classify bloom / no-bloom.
# They DO NOT modify sargassum_label.

FEATURE_VALIDATION_RANGES = {

    "chlorophyll": {
        "min": 0.0,
        "max": 1000.0,
    },

    "sst": {
        "min": -5.0,
        "max": 45.0,
    },

    "current_speed": {
        "min": 0.0,
        "max": 10.0,
    },

    "Kd_490": {
        "min": 0.0,
        "max": 10.0,
    },

}


# ======================================================================
# HEADER
# ======================================================================

print("=" * 70)
print("SARGAWATCH STEP 27")
print("VALIDATE ENVIRONMENTAL FEATURES")
print("=" * 70)

print()
print("Scientific purpose:")
print(
    "Validate existing environmental features without creating labels."
)

print()
print("Input:")
print(INPUT_FILE)


# ======================================================================
# LOAD DATA
# ======================================================================

if not INPUT_FILE.exists():

    raise FileNotFoundError(
        "\nERROR: Input file not found:\n"
        + str(INPUT_FILE)
    )


df = pd.read_csv(
    INPUT_FILE
)


print()
print(
    "Rows loaded: "
    + str(len(df))
)

print(
    "Columns loaded: "
    + str(len(df.columns))
)


# ======================================================================
# STATUS VARIABLES
# ======================================================================

validation_errors = []

validation_warnings = []

validation_passed = True


# ======================================================================
# 1. ROW COUNT
# ======================================================================

print()
print("1. ROW COUNT")
print("-" * 70)


if len(df) != EXPECTED_ROWS:

    message = (
        "Expected "
        + str(EXPECTED_ROWS)
        + " rows, found "
        + str(len(df))
        + "."
    )

    print("FAIL: " + message)

    validation_errors.append(message)

    validation_passed = False

else:

    print(
        "PASS: Exactly "
        + str(EXPECTED_ROWS)
        + " targets found."
    )


# ======================================================================
# 2. REQUIRED COLUMNS
# ======================================================================

print()
print("2. REQUIRED COLUMNS")
print("-" * 70)


missing_columns = [
    col
    for col in REQUIRED_COLUMNS
    if col not in df.columns
]


if missing_columns:

    message = (
        "Missing required columns: "
        + str(missing_columns)
    )

    print("FAIL: " + message)

    validation_errors.append(message)

    validation_passed = False

else:

    print(
        "PASS: All required columns exist."
    )


# Stop here if required structure is missing.
# Continuing would create misleading validation results.

if missing_columns:

    raise ValueError(
        "\nStep 27 cannot continue because required columns are missing."
    )


# ======================================================================
# 3. TARGET ID CHECK
# ======================================================================

print()
print("3. TARGET ID CHECK")
print("-" * 70)


duplicate_ids = int(
    df["target_id"]
    .duplicated()
    .sum()
)


missing_target_ids = int(
    df["target_id"]
    .isna()
    .sum()
)


print(
    "Duplicate target IDs: "
    + str(duplicate_ids)
)

print(
    "Missing target IDs: "
    + str(missing_target_ids)
)


if duplicate_ids != 0:

    message = (
        "Duplicate target IDs found: "
        + str(duplicate_ids)
    )

    validation_errors.append(message)

    validation_passed = False

else:

    print(
        "PASS: Target IDs are unique."
    )


if missing_target_ids != 0:

    message = (
        "Missing target IDs found: "
        + str(missing_target_ids)
    )

    validation_errors.append(message)

    validation_passed = False

else:

    print(
        "PASS: No target IDs are missing."
    )


# ======================================================================
# 4. NUMERIC CONVERSION
# ======================================================================

print()
print("4. NUMERIC FEATURE VALIDATION")
print("-" * 70)


numeric_columns = (
    LOCATION_COLUMNS
    + FEATURE_COLUMNS
    + [LABEL_COLUMN]
)


for col in numeric_columns:

    before_non_numeric = (
        df[col].notna()
        & pd.to_numeric(
            df[col],
            errors="coerce"
        ).isna()
    ).sum()

    if before_non_numeric > 0:

        print(
            "WARNING: "
            + col
            + " contains "
            + str(int(before_non_numeric))
            + " non-numeric values."
        )

        validation_warnings.append(
            col
            + " contains non-numeric values."
        )

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )


print(
    "PASS: Numeric conversion completed."
)


# ======================================================================
# 5. MISSING ENVIRONMENTAL VALUES
# ======================================================================

print()
print("5. MISSING ENVIRONMENTAL VALUES")
print("-" * 70)


missing_feature_counts = {}


for col in FEATURE_COLUMNS:

    available = int(
        df[col]
        .notna()
        .sum()
    )

    missing = int(
        df[col]
        .isna()
        .sum()
    )

    missing_feature_counts[col] = missing

    print(
        f"{col:20s} "
        f"available={available:3d} "
        f"missing={missing:3d}"
    )


# ======================================================================
# 6. LOCATION MISSING VALUES
# ======================================================================

print()
print("6. MISSING LOCATION VALUES")
print("-" * 70)


for col in LOCATION_COLUMNS:

    missing = int(
        df[col]
        .isna()
        .sum()
    )

    print(
        f"{col:20s} "
        f"missing={missing:3d}"
    )


# ======================================================================
# 7. COMPLETE FEATURE TARGETS
# ======================================================================

print()
print("7. COMPLETE FEATURE TARGETS")
print("-" * 70)


df[
    "all_environmental_features_available"
] = (
    df[
        FEATURE_COLUMNS
    ]
    .notna()
    .all(axis=1)
    .astype(int)
)


complete_count = int(
    df[
        "all_environmental_features_available"
    ].sum()
)


incomplete_count = (
    len(df)
    - complete_count
)


print(
    "All 4 environmental features: "
    + str(complete_count)
    + "/"
    + str(len(df))
)


print(
    "Missing at least one feature: "
    + str(incomplete_count)
    + "/"
    + str(len(df))
)


# ======================================================================
# 8. INFINITE VALUE CHECK
# ======================================================================

print()
print("8. INFINITE VALUE CHECK")
print("-" * 70)


invalid_inf_counts = {}


for col in (
    LOCATION_COLUMNS
    + FEATURE_COLUMNS
):

    numeric_series = pd.to_numeric(
        df[col],
        errors="coerce"
    )

    invalid = int(
        np.isinf(
            numeric_series
        )
        .sum()
    )

    invalid_inf_counts[col] = invalid

    print(
        f"{col:20s} "
        f"infinite={invalid}"
    )


total_inf = sum(
    invalid_inf_counts.values()
)


if total_inf == 0:

    print(
        "PASS: No infinite values found."
    )

else:

    message = (
        "Infinite numeric values found: "
        + str(total_inf)
    )

    print(
        "FAIL: "
        + message
    )

    validation_errors.append(message)

    validation_passed = False


# ======================================================================
# 9. ENVIRONMENTAL FEATURE RANGE CHECK
# ======================================================================

print()
print("9. ENVIRONMENTAL FEATURE RANGE CHECK")
print("-" * 70)


range_invalid_counts = {}


for col in FEATURE_COLUMNS:

    series = df[col].dropna()

    if len(series) == 0:

        print(
            f"{col:20s} NO REAL VALUES"
        )

        range_invalid_counts[col] = len(df)

        continue


    min_value = float(
        series.min()
    )

    max_value = float(
        series.max()
    )

    mean_value = float(
        series.mean()
    )


    configured_min = (
        FEATURE_VALIDATION_RANGES[col]["min"]
    )

    configured_max = (
        FEATURE_VALIDATION_RANGES[col]["max"]
    )


    invalid_range = int(
        (
            (series < configured_min)
            |
            (series > configured_max)
        )
        .sum()
    )


    range_invalid_counts[col] = (
        invalid_range
    )


    print(
        f"{col:20s} "
        f"min={min_value:.6f} "
        f"max={max_value:.6f} "
        f"mean={mean_value:.6f} "
        f"invalid_range={invalid_range}"
    )


total_range_invalid = sum(
    range_invalid_counts.values()
)


if total_range_invalid == 0:

    print(
        "PASS: No obviously invalid environmental ranges detected."
    )

else:

    message = (
        "Environmental values outside configured "
        "validation ranges: "
        + str(total_range_invalid)
    )

    print(
        "WARNING: "
        + message
    )

    validation_warnings.append(
        message
    )


# ======================================================================
# 10. LOCATION CHECK
# ======================================================================

print()
print("10. LOCATION CHECK")
print("-" * 70)


invalid_latitude = int(
    (
        (
            df["latitude"] < -90
        )
        |
        (
            df["latitude"] > 90
        )
    )
    .fillna(False)
    .sum()
)


invalid_longitude = int(
    (
        (
            df["longitude"] < -180
        )
        |
        (
            df["longitude"] > 180
        )
    )
    .fillna(False)
    .sum()
)


missing_latitude = int(
    df["latitude"]
    .isna()
    .sum()
)


missing_longitude = int(
    df["longitude"]
    .isna()
    .sum()
)


print(
    "Invalid latitude:  "
    + str(invalid_latitude)
)

print(
    "Invalid longitude: "
    + str(invalid_longitude)
)

print(
    "Missing latitude:   "
    + str(missing_latitude)
)

print(
    "Missing longitude:  "
    + str(missing_longitude)
)


if (
    invalid_latitude == 0
    and invalid_longitude == 0
    and missing_latitude == 0
    and missing_longitude == 0
):

    print(
        "PASS: Latitude and longitude are valid."
    )

else:

    message = (
        "Invalid or missing geographic coordinates detected."
    )

    validation_errors.append(message)

    validation_passed = False


# ======================================================================
# 11. DUPLICATE COORDINATE CHECK
# ======================================================================

print()
print("11. DUPLICATE COORDINATE CHECK")
print("-" * 70)


duplicate_coordinates = int(
    df[
        [
            "latitude",
            "longitude",
        ]
    ]
    .duplicated()
    .sum()
)


print(
    "Duplicate coordinate rows: "
    + str(duplicate_coordinates)
)


if duplicate_coordinates == 0:

    print(
        "PASS: No duplicate target coordinates."
    )

else:

    print(
        "WARNING: Duplicate target coordinates detected."
    )

    validation_warnings.append(
        "Duplicate target coordinates detected."
    )


# ======================================================================
# 12. LABEL CHECK
# ======================================================================

print()
print("12. SARGASSUM LABEL CHECK")
print("-" * 70)


label_counts = (
    df[
        LABEL_COLUMN
    ]
    .value_counts(
        dropna=False
    )
    .sort_index()
)


print(
    label_counts.to_string()
)


missing_labels = int(
    df[
        LABEL_COLUMN
    ]
    .isna()
    .sum()
)


if missing_labels == 0:

    print(
        "PASS: No missing labels."
    )

else:

    message = (
        "Missing labels: "
        + str(missing_labels)
    )

    print(
        "FAIL: "
        + message
    )

    validation_errors.append(message)

    validation_passed = False


# ======================================================================
# 13. LABEL VALUE VALIDATION
# ======================================================================

print()
print("13. LABEL VALUE VALIDATION")
print("-" * 70)


non_binary_labels = (
    df[
        LABEL_COLUMN
    ]
    .dropna()
    .loc[
        ~df[
            LABEL_COLUMN
        ]
        .dropna()
        .isin([0, 1])
    ]
)


non_binary_count = int(
    len(non_binary_labels)
)


print(
    "Non-binary labels: "
    + str(non_binary_count)
)


if non_binary_count == 0:

    print(
        "PASS: All existing labels are binary 0/1."
    )

else:

    message = (
        "Non-binary Sargassum labels found: "
        + str(non_binary_count)
    )

    print(
        "FAIL: "
        + message
    )

    validation_errors.append(message)

    validation_passed = False


# ======================================================================
# 14. LABEL DISTRIBUTION
# ======================================================================

print()
print("14. LABEL DISTRIBUTION")
print("-" * 70)


positive_count = int(
    (
        df[
            LABEL_COLUMN
        ] == 1
    )
    .sum()
)


negative_count = int(
    (
        df[
            LABEL_COLUMN
        ] == 0
    )
    .sum()
)


print(
    "Positive labels (1): "
    + str(positive_count)
)


print(
    "Negative labels (0): "
    + str(negative_count)
)


print(
    "Total labeled targets: "
    + str(
        positive_count
        + negative_count
    )
)


# ======================================================================
# 15. LABEL CLASS CHECK
# ======================================================================

print()
print("15. LABEL CLASS CHECK")
print("-" * 70)


valid_labels = sorted(
    df[
        LABEL_COLUMN
    ]
    .dropna()
    .unique()
    .tolist()
)


print(
    "Unique labels: "
    + str(valid_labels)
)


has_positive_class = (
    positive_count > 0
)


has_negative_class = (
    negative_count > 0
)


has_multiple_classes = (
    has_positive_class
    and has_negative_class
)


if has_multiple_classes:

    print(
        "PASS: Both positive and negative classes exist."
    )

else:

    print(
        "NOT READY: Both binary classes are NOT present."
    )


# ======================================================================
# 16. FEATURE COMPLETENESS BY LABEL
# ======================================================================

print()
print("16. FEATURE COMPLETENESS BY LABEL")
print("-" * 70)


summary = (
    df
    .groupby(
        LABEL_COLUMN,
        dropna=False
    )[
        "all_environmental_features_available"
    ]
    .agg(
        [
            "count",
            "sum",
            "mean",
        ]
    )
)


print(
    summary
)


# ======================================================================
# 17. COMPLETE FEATURES BY CLASS
# ======================================================================

print()
print("17. COMPLETE FEATURES BY CLASS")
print("-" * 70)


positive_complete = int(
    df.loc[
        df[LABEL_COLUMN] == 1,
        "all_environmental_features_available"
    ]
    .sum()
)


negative_complete = int(
    df.loc[
        df[LABEL_COLUMN] == 0,
        "all_environmental_features_available"
    ]
    .sum()
)


print(
    "Positive targets with all features: "
    + str(positive_complete)
    + "/"
    + str(positive_count)
)


print(
    "Negative targets with all features: "
    + str(negative_complete)
    + "/"
    + str(negative_count)
)


# ======================================================================
# 18. COMPLETE ML ROWS
# ======================================================================

print()
print("18. COMPLETE ML ROW CHECK")
print("-" * 70)


df[
    "ml_complete_row"
] = (
    df[
        FEATURE_COLUMNS
        + [LABEL_COLUMN]
    ]
    .notna()
    .all(axis=1)
    .astype(int)
)


complete_ml_rows = int(
    df[
        "ml_complete_row"
    ]
    .sum()
)


print(
    "Rows with all features + label: "
    + str(complete_ml_rows)
    + "/"
    + str(len(df))
)


# ======================================================================
# 19. BINARY ML READINESS
# ======================================================================

print()
print("19. BINARY ML READINESS")
print("-" * 70)


has_complete_features = (
    complete_count > 0
)


both_classes_have_complete_features = (
    positive_complete > 0
    and negative_complete > 0
)


binary_ml_ready = (
    has_multiple_classes
    and both_classes_have_complete_features
    and complete_ml_rows > 0
)


print(
    "Positive class available: "
    + str(has_positive_class)
)


print(
    "Negative class available: "
    + str(has_negative_class)
)


print(
    "Both classes available: "
    + str(has_multiple_classes)
)


print(
    "Complete environmental features: "
    + str(has_complete_features)
)


print(
    "Both classes have complete features: "
    + str(
        both_classes_have_complete_features
    )
)


if binary_ml_ready:

    print()
    print(
        "PASS: Binary ML dataset requirements are satisfied."
    )

else:

    print()
    print(
        "NOT READY: Binary ML training must NOT proceed."
    )


# ======================================================================
# 20. SCIENTIFIC SAFETY CHECK
# ======================================================================

print()
print("20. SCIENTIFIC SAFETY CHECK")
print("-" * 70)


print(
    "Labels created in Step 27: NO"
)


print(
    "Absence inferred from no-record: NO"
)


print(
    "Presence converted to absence: NO"
)


print(
    "Environmental threshold used for labels: NO"
)


print(
    "Random labels created: NO"
)


print(
    "Synthetic labels created: NO"
)


print(
    "Step 23 modified: NO"
)


print(
    "Step 25 modified: NO"
)


print(
    "Step 26 modified: NO"
)


print(
    "ML model trained: NO"
)


# ======================================================================
# 21. SAVE VALIDATED DATASET
# ======================================================================

print()
print("21. SAVING VALIDATED DATASET")
print("-" * 70)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


df.to_csv(
    OUTPUT_FILE,
    index=False
)


print(
    "Validated dataset saved:"
)


print(
    OUTPUT_FILE
)


# ======================================================================
# 22. BUILD STATUS JSON
# ======================================================================

print()
print("22. SAVING VALIDATION STATUS")
print("-" * 70)


status = {

    "step": 27,

    "step_name":
        "validate_environmental_features",

    "input_file":
        str(INPUT_FILE),

    "output_file":
        str(OUTPUT_FILE),

    "expected_rows":
        int(EXPECTED_ROWS),

    "rows_loaded":
        int(len(df)),

    "required_columns_present":
        len(missing_columns) == 0,

    "missing_columns":
        missing_columns,

    "duplicate_target_ids":
        int(duplicate_ids),

    "missing_target_ids":
        int(missing_target_ids),

    "duplicate_coordinates":
        int(duplicate_coordinates),

    "missing_environmental_values":
        {
            key: int(value)
            for key, value
            in missing_feature_counts.items()
        },

    "infinite_values":
        {
            key: int(value)
            for key, value
            in invalid_inf_counts.items()
        },

    "environmental_range_invalid_values":
        {
            key: int(value)
            for key, value
            in range_invalid_counts.items()
        },

    "invalid_latitude":
        int(invalid_latitude),

    "invalid_longitude":
        int(invalid_longitude),

    "missing_latitude":
        int(missing_latitude),

    "missing_longitude":
        int(missing_longitude),

    "positive_labels":
        int(positive_count),

    "negative_labels":
        int(negative_count),

    "missing_labels":
        int(missing_labels),

    "unique_labels":
        valid_labels,

    "complete_environmental_feature_targets":
        int(complete_count),

    "incomplete_environmental_feature_targets":
        int(incomplete_count),

    "positive_targets_with_complete_features":
        int(positive_complete),

    "negative_targets_with_complete_features":
        int(negative_complete),

    "complete_ml_rows":
        int(complete_ml_rows),

    "both_binary_classes_available":
        bool(has_multiple_classes),

    "binary_ml_ready":
        bool(binary_ml_ready),

    "labels_created":
        False,

    "absence_inferred":
        False,

    "presence_converted_to_absence":
        False,

    "environmental_threshold_labels_created":
        False,

    "random_labels_created":
        False,

    "synthetic_labels_created":
        False,

    "step23_modified":
        False,

    "step25_modified":
        False,

    "step26_modified":
        False,

    "ml_model_trained":
        False,

    "validation_errors":
        validation_errors,

    "validation_warnings":
        validation_warnings,
}


# ======================================================================
# FINAL RESULT
# ======================================================================

if (
    validation_passed
    and binary_ml_ready
):

    final_result = (
        "STEP27_VALIDATION_PASS_BINARY_ML_READY"
    )

elif (
    validation_passed
    and not binary_ml_ready
):

    final_result = (
        "STEP27_VALIDATION_PASS_BINARY_ML_NOT_READY"
    )

else:

    final_result = (
        "STEP27_VALIDATION_COMPLETED_WITH_ERRORS"
    )


status[
    "result"
] = final_result


with open(
    STATUS_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        status,
        f,
        indent=2
    )


print(
    "Status saved:"
)


print(
    STATUS_FILE
)


# ======================================================================
# FINAL REPORT
# ======================================================================

print()
print("=" * 70)
print("SARGAWATCH STEP 27 FINAL STATUS")
print("=" * 70)


print()
print(
    "Targets: "
    + str(len(df))
)


print(
    "Positive labels: "
    + str(positive_count)
)


print(
    "Negative labels: "
    + str(negative_count)
)


print(
    "Complete environmental targets: "
    + str(complete_count)
)


print(
    "Complete ML rows: "
    + str(complete_ml_rows)
)


print(
    "Both binary classes available: "
    + str(has_multiple_classes)
)


print(
    "Binary ML ready: "
    + str(binary_ml_ready)
)


print()
print(
    "Labels created by Step 27: NO"
)


print(
    "Artificial negatives created: NO"
)


print(
    "Synthetic labels created: NO"
)


print(
    "Step 23 modified: NO"
)


print(
    "Step 25 modified: NO"
)


print(
    "Step 26 modified: NO"
)


print(
    "ML training performed: NO"
)


print()
print(
    "RESULT: "
    + final_result
)


# ======================================================================
# EXPLANATION OF CURRENT STATUS
# ======================================================================

if (
    positive_count == 75
    and negative_count == 0
):

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "Step 23 currently contains 75 verified positives"
    )

    print(
        "and 0 verified negatives."
    )

    print(
        "Environmental feature validation can proceed,"
    )

    print(
        "but binary classification training cannot."
    )

    print(
        "No negative labels will be manufactured."
    )


elif not has_multiple_classes:

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "Only one Sargassum label class is currently available."
    )

    print(
        "Binary ML training must wait for scientifically"
    )

    print(
        "verified negative examples."
    )


elif not both_classes_have_complete_features:

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "Both classes exist, but complete environmental"
    )

    print(
        "features are not available for both classes."
    )

    print(
        "Binary ML training should not proceed yet."
    )


else:

    print()
    print(
        "Binary ML prerequisites are satisfied."
    )

    print(
        "Step 28 may perform model training."
    )


print()
print("=" * 70)
print("STEP 27 COMPLETE")
print("=" * 70)