"""
======================================================================
SARGAWATCH STEP 35
FINAL REAL ML DATASET PREPARATION
======================================================================

PURPOSE
-------
Create the final scientifically valid ML-training dataset from the
real positive and real negative records produced by Step 34.

THIS IS THE FINAL GATE BEFORE ML TRAINING.

If this step reports:

    READY_FOR_ML

then Step 36 can train the ML model.

If this step reports:

    NOT_READY_FOR_ML

ML training MUST NOT begin.

SCIENTIFIC SAFETY RULES
-----------------------
1. Use only real observations from Step 34.
2. Existing labels are preserved.
3. No labels are created.
4. No random negative samples.
5. No synthetic environmental values.
6. No missing -> zero conversion.
7. No mean imputation.
8. No median imputation.
9. No interpolation.
10. No nearest-neighbour environmental filling.
11. No guessed dates.
12. No threshold-based label creation.
13. Remove exact duplicate records.
14. Require all four environmental ML features.
15. Both classes must be present.
16. Same coordinate cannot simultaneously represent both labels.
17. Original Step 34 dataset is NEVER modified.
18. Only a new Step 35 dataset is created.
19. ML readiness is determined entirely from real data.
20. Do not train the model in this step.

REQUIRED FEATURES
-----------------
    chlorophyll
    sst
    current_speed
    Kd_490

LABEL
-----
    sargassum_label

EXPECTED LABELS
---------------
    0 = verified negative
    1 = verified positive

OUTPUTS
-------
processed_data/
    step35_final_real_ml_dataset.csv
    step35_ml_readiness_report.csv
    step35_ml_readiness_status.json

NEXT STEP
---------
If READY_FOR_ML:

    STEP 36 = ML TRAINING

If NOT_READY_FOR_ML:

    DO NOT TRAIN.
"""

from pathlib import Path
from datetime import datetime, timezone
import json
import sys

import numpy as np
import pandas as pd


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"

INPUT_FILE = (
    PROCESSED_DIR /
    "step34_real_ml_training_dataset.csv"
)

OUTPUT_DATASET = (
    PROCESSED_DIR /
    "step35_final_real_ml_dataset.csv"
)

OUTPUT_REPORT = (
    PROCESSED_DIR /
    "step35_ml_readiness_report.csv"
)

OUTPUT_STATUS = (
    PROCESSED_DIR /
    "step35_ml_readiness_status.json"
)


# Required environmental variables
FEATURE_COLUMNS = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
]

LABEL_COLUMN = "sargassum_label"

LAT_COLUMN = "latitude"
LON_COLUMN = "longitude"


# Minimum number of complete real observations required
# per class before ML training is allowed.
#
# This is intentionally conservative.
MIN_SAMPLES_PER_CLASS = 10


# ======================================================================
# PRINT HELPERS
# ======================================================================

def header(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def section(number, title):
    print()
    print("=" * 70)
    print(f"{number}. {title}")
    print("=" * 70)


def fail(message):
    print()
    print("[ERROR]")
    print(message)
    print()
    sys.exit(1)


# ======================================================================
# START
# ======================================================================

header("SARGAWATCH STEP 35")
print("FINAL REAL ML DATASET PREPARATION")
print()
print("Scientific safety mode:")
print("  Real observations only")
print("  Existing labels preserved")
print("  No labels created")
print("  No random negatives")
print("  No synthetic environmental values")
print("  No missing -> zero")
print("  No mean/median imputation")
print("  No interpolation")
print("  No nearest-neighbour filling")
print("  No guessed dates")
print("  Duplicate removal enabled")
print("  Complete-feature filtering enabled")
print("  Class-balance validation enabled")
print("  Coordinate-label conflict validation enabled")
print("  NO MODEL TRAINING IN STEP 35")


# ======================================================================
# 1. INPUT CHECK
# ======================================================================

section(1, "CHECKING STEP 34 INPUT")

if not INPUT_FILE.exists():
    fail(
        f"Step 34 dataset was not found:\n"
        f"{INPUT_FILE}"
    )

print(f"[FOUND] {INPUT_FILE}")


# ======================================================================
# 2. LOAD STEP 34 DATA
# ======================================================================

section(2, "LOADING STEP 34 REAL ML DATASET")

try:
    df = pd.read_csv(INPUT_FILE)
except Exception as exc:
    fail(f"Could not read Step 34 dataset:\n{exc}")

print(f"Rows loaded   : {len(df):,}")
print(f"Columns loaded: {len(df.columns)}")


if df.empty:
    fail("Step 34 dataset is empty.")


# ======================================================================
# 3. COLUMN CHECK
# ======================================================================

section(3, "REQUIRED COLUMN VALIDATION")

required_columns = [
    LAT_COLUMN,
    LON_COLUMN,
    LABEL_COLUMN,
] + FEATURE_COLUMNS

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    fail(
        "Required columns are missing:\n"
        + "\n".join(f"  - {x}" for x in missing_columns)
    )

print("[PASS] All required columns are present.")

print()
print("Required environmental features:")
for feature in FEATURE_COLUMNS:
    print(f"  - {feature}")


# ======================================================================
# 4. PRESERVE ORIGINAL DATA FOR SAFETY CHECKS
# ======================================================================

section(4, "CREATING ORIGINAL DATA SAFETY SNAPSHOT")

original_rows = len(df)

original_lat = df[LAT_COLUMN].copy()
original_lon = df[LON_COLUMN].copy()
original_label = df[LABEL_COLUMN].copy()

print(f"Original Step 34 rows: {original_rows:,}")
print("[PASS] Original data snapshot created.")


# ======================================================================
# 5. LABEL VALIDATION
# ======================================================================

section(5, "VALIDATING REAL LABELS")

# Convert labels numerically only for validation.
# We do NOT create labels.
numeric_labels = pd.to_numeric(
    df[LABEL_COLUMN],
    errors="coerce"
)

invalid_label_mask = (
    numeric_labels.isna()
    | ~numeric_labels.isin([0, 1])
)

invalid_label_count = int(invalid_label_mask.sum())

print(f"Invalid/unrecognized labels: {invalid_label_count}")

if invalid_label_count > 0:
    print("[FAIL] Invalid labels detected.")
    print("These rows will NOT be converted into another class.")

    # Remove invalid labels rather than inventing a label.
    df = df.loc[~invalid_label_mask].copy()

else:
    print("[PASS] All labels are valid 0/1 labels.")


# Make the representation numeric without changing the class.
df[LABEL_COLUMN] = numeric_labels.loc[df.index].astype(int)


print()
print("Real label distribution before cleaning:")
print(df[LABEL_COLUMN].value_counts().sort_index())


# ======================================================================
# 6. COORDINATE VALIDATION
# ======================================================================

section(6, "COORDINATE VALIDATION")

df[LAT_COLUMN] = pd.to_numeric(
    df[LAT_COLUMN],
    errors="coerce"
)

df[LON_COLUMN] = pd.to_numeric(
    df[LON_COLUMN],
    errors="coerce"
)

invalid_coordinate_mask = (
    df[LAT_COLUMN].isna()
    | df[LON_COLUMN].isna()
    | ~np.isfinite(df[LAT_COLUMN])
    | ~np.isfinite(df[LON_COLUMN])
)

invalid_coordinate_count = int(
    invalid_coordinate_mask.sum()
)

print(
    f"Invalid coordinate rows: "
    f"{invalid_coordinate_count}"
)

if invalid_coordinate_count > 0:
    print(
        "[WARNING] Invalid-coordinate rows will be excluded "
        "because they cannot be reliably identified spatially."
    )

    df = df.loc[
        ~invalid_coordinate_mask
    ].copy()

else:
    print("[PASS] All coordinates are valid.")


# ======================================================================
# 7. ENVIRONMENTAL NUMERIC VALIDATION
# ======================================================================

section(7, "ENVIRONMENTAL FEATURE NUMERIC VALIDATION")

for feature in FEATURE_COLUMNS:

    df[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )

    infinite_count = int(
        np.isinf(
            df[feature].to_numpy(
                dtype=float,
                na_value=np.nan
            )
        ).sum()
    )

    if infinite_count > 0:
        print(
            f"{feature:<18} infinite={infinite_count}"
        )

        # Infinite values are invalid observations.
        # They are converted to NaN ONLY as a validity marker.
        # They are NOT replaced by any value.
        df.loc[
            np.isinf(df[feature]),
            feature
        ] = np.nan

    else:
        print(
            f"{feature:<18} infinite=0"
        )

print()
print(
    "[PASS] Environmental values were not "
    "created or imputed."
)


# ======================================================================
# 8. ENVIRONMENTAL COMPLETENESS BEFORE CLEANING
# ======================================================================

section(8, "CHECKING ENVIRONMENTAL FEATURE COMPLETENESS")

complete_feature_mask = df[
    FEATURE_COLUMNS
].notna().all(axis=1)

complete_before = int(
    complete_feature_mask.sum()
)

missing_before = len(df) - complete_before

print(
    f"Rows with all four real environmental features: "
    f"{complete_before:,}"
)

print(
    f"Rows with at least one missing feature: "
    f"{missing_before:,}"
)

print()
print("Feature availability:")

for feature in FEATURE_COLUMNS:

    available = int(
        df[feature].notna().sum()
    )

    missing = len(df) - available

    print(
        f"{feature:<18}"
        f"available={available:>6,} "
        f"missing={missing:>6,}"
    )


# ======================================================================
# 9. REMOVE INCOMPLETE ENVIRONMENTAL ROWS
# ======================================================================

section(9, "KEEPING ONLY COMPLETE REAL FEATURE ROWS")

print(
    "Only rows containing ALL four real environmental "
    "features will be eligible for ML."
)

print()
print("NO values will be filled.")

print("NO imputation.")
print("NO interpolation.")
print("NO nearest-neighbour recovery.")
print("NO missing -> zero.")

before_feature_filter = len(df)

df_complete = df.loc[
    complete_feature_mask
].copy()

after_feature_filter = len(df_complete)

removed_incomplete = (
    before_feature_filter
    - after_feature_filter
)

print()
print(
    f"Rows before feature filter: "
    f"{before_feature_filter:,}"
)

print(
    f"Rows after feature filter : "
    f"{after_feature_filter:,}"
)

print(
    f"Rows removed because of missing features: "
    f"{removed_incomplete:,}"
)


# ======================================================================
# 10. EXACT DUPLICATE REMOVAL
# ======================================================================

section(10, "REMOVING EXACT DUPLICATE RECORDS")

duplicate_subset = [
    LAT_COLUMN,
    LON_COLUMN,
    LABEL_COLUMN,
] + FEATURE_COLUMNS

duplicate_mask = df_complete.duplicated(
    subset=duplicate_subset,
    keep="first"
)

duplicate_count = int(
    duplicate_mask.sum()
)

print(
    f"Exact duplicate rows detected: "
    f"{duplicate_count:,}"
)

if duplicate_count > 0:

    df_complete = df_complete.loc[
        ~duplicate_mask
    ].copy()

    print(
        f"Duplicates removed: "
        f"{duplicate_count:,}"
    )

else:
    print("[PASS] No exact duplicates found.")


# ======================================================================
# 11. COORDINATE + LABEL DUPLICATE CHECK
# ======================================================================

section(11, "CHECKING COORDINATE/LABEL DUPLICATES")

coordinate_label_duplicates = (
    df_complete.duplicated(
        subset=[
            LAT_COLUMN,
            LON_COLUMN,
            LABEL_COLUMN,
        ],
        keep=False
    )
)

coordinate_label_duplicate_count = int(
    coordinate_label_duplicates.sum()
)

print(
    "Rows participating in duplicate "
    "coordinate/label groups: "
    f"{coordinate_label_duplicate_count:,}"
)

if coordinate_label_duplicate_count > 0:

    print(
        "[INFO] Multiple records at the same coordinate "
        "with the same label remain."
    )

    print(
        "These are not automatically removed because "
        "they may represent distinct real observations."
    )

    print(
        "Exact duplicate feature records were already removed."
    )

else:

    print(
        "[PASS] No duplicate coordinate/label groups."
    )


# ======================================================================
# 12. CROSS-LABEL COORDINATE CONFLICT CHECK
# ======================================================================

section(12, "CHECKING POSITIVE/NEGATIVE COORDINATE CONFLICTS")

coordinate_label_counts = (
    df_complete
    .groupby(
        [LAT_COLUMN, LON_COLUMN]
    )[LABEL_COLUMN]
    .nunique()
)

conflicting_coordinates = (
    coordinate_label_counts[
        coordinate_label_counts > 1
    ]
)

conflict_coordinate_count = len(
    conflicting_coordinates
)

if conflict_coordinate_count > 0:

    print(
        f"[FAIL] Coordinates containing BOTH labels: "
        f"{conflict_coordinate_count:,}"
    )

    print()
    print(
        "The same coordinate cannot safely represent "
        "both classes in this final spatial ML dataset."
    )

    print()
    print(
        "Those conflicting coordinates will be excluded "
        "from the Step 35 training dataset."
    )

    conflict_index = (
        df_complete.set_index(
            [LAT_COLUMN, LON_COLUMN]
        ).index.isin(
            conflicting_coordinates.index
        )
    )

    before_conflict_filter = len(
        df_complete
    )

    df_complete = df_complete.loc[
        ~conflict_index
    ].copy()

    removed_conflicts = (
        before_conflict_filter
        - len(df_complete)
    )

    print(
        f"Conflicting rows removed: "
        f"{removed_conflicts:,}"
    )

else:

    print(
        "[PASS] No positive/negative coordinate conflicts."
    )


# ======================================================================
# 13. FINAL FEATURE VALIDATION
# ======================================================================

section(13, "FINAL ENVIRONMENTAL FEATURE VALIDATION")

if len(df_complete) > 0:

    final_missing = (
        df_complete[
            FEATURE_COLUMNS
        ].isna().sum()
    )

    for feature in FEATURE_COLUMNS:

        print(
            f"{feature:<18}"
            f"missing={int(final_missing[feature]):>6}"
        )

else:

    print(
        "[WARNING] No rows remain after real-data filtering."
    )


final_complete_rows = len(df_complete)

if final_complete_rows > 0:

    any_missing_final = (
        df_complete[
            FEATURE_COLUMNS
        ].isna().any(axis=1)
    )

    final_incomplete_rows = int(
        any_missing_final.sum()
    )

else:

    final_incomplete_rows = 0


if final_incomplete_rows == 0:

    print()
    print(
        "[PASS] Every retained training row contains "
        "all four real environmental features."
    )

else:

    print()
    print(
        "[FAIL] Missing environmental values remain."
    )


# ======================================================================
# 14. FINAL LABEL DISTRIBUTION
# ======================================================================

section(14, "FINAL CLASS DISTRIBUTION")

if len(df_complete) > 0:

    label_counts = (
        df_complete[LABEL_COLUMN]
        .value_counts()
        .sort_index()
    )

else:

    label_counts = pd.Series(
        dtype="int64"
    )


positive_count = int(
    label_counts.get(1, 0)
)

negative_count = int(
    label_counts.get(0, 0)
)

print(
    f"Positive labels (1): {positive_count:,}"
)

print(
    f"Negative labels (0): {negative_count:,}"
)

print(
    f"Total final rows   : {len(df_complete):,}"
)


# ======================================================================
# 15. CLASS BALANCE GATE
# ======================================================================

section(15, "CLASS BALANCE GATE")

print(
    "Minimum required real samples per class: "
    f"{MIN_SAMPLES_PER_CLASS}"
)

positive_ok = (
    positive_count >= MIN_SAMPLES_PER_CLASS
)

negative_ok = (
    negative_count >= MIN_SAMPLES_PER_CLASS
)

if positive_ok and negative_ok:

    print(
        "[PASS] Both classes have enough real "
        "complete-feature observations."
    )

else:

    print("[FAIL] Class balance is insufficient.")

    if not positive_ok:
        print(
            f"  Positive class: {positive_count} "
            f"< {MIN_SAMPLES_PER_CLASS}"
        )

    if not negative_ok:
        print(
            f"  Negative class: {negative_count} "
            f"< {MIN_SAMPLES_PER_CLASS}"
        )


# ======================================================================
# 16. FINAL DUPLICATE VALIDATION
# ======================================================================

section(16, "FINAL DUPLICATE VALIDATION")

final_exact_duplicates = int(
    df_complete.duplicated(
        subset=duplicate_subset,
        keep=False
    ).sum()
)

print(
    f"Final exact duplicate rows: "
    f"{final_exact_duplicates:,}"
)

if final_exact_duplicates == 0:

    print("[PASS] No exact duplicate training records.")

else:

    print(
        "[FAIL] Exact duplicate training records remain."
    )


# ======================================================================
# 17. FINAL COORDINATE CONFLICT VALIDATION
# ======================================================================

section(17, "FINAL COORDINATE CONFLICT VALIDATION")

if len(df_complete) > 0:

    final_coordinate_label_counts = (
        df_complete
        .groupby(
            [LAT_COLUMN, LON_COLUMN]
        )[LABEL_COLUMN]
        .nunique()
    )

    final_conflict_count = int(
        (
            final_coordinate_label_counts > 1
        ).sum()
    )

else:

    final_conflict_count = 0


print(
    f"Final conflicting coordinates: "
    f"{final_conflict_count}"
)

if final_conflict_count == 0:

    print(
        "[PASS] No coordinate contains both labels."
    )

else:

    print(
        "[FAIL] Coordinate-label conflicts remain."
    )


# ======================================================================
# 18. REAL DATE INFORMATION
# ======================================================================

section(18, "REAL DATE INFORMATION CHECK")

date_candidates = [
    "eventDate",
    "observation_date",
    "observation_datetime",
    "date",
    "datetime",
    "timestamp",
    "year",
    "date_time",
]

existing_date_columns = [
    col
    for col in date_candidates
    if col in df_complete.columns
]

if existing_date_columns:

    print(
        "Existing temporal columns found:"
    )

    for col in existing_date_columns:

        print(
            f"  - {col}"
        )

else:

    print(
        "No date column is required for the core "
        "feature-only ML dataset."
    )

    print(
        "No dates will be created or guessed."
    )


# ======================================================================
# 19. FINAL DATA TYPE CHECK
# ======================================================================

section(19, "FINAL NUMERIC DATA VALIDATION")

numeric_validation_pass = True

for feature in FEATURE_COLUMNS:

    if len(df_complete) == 0:
        continue

    values = pd.to_numeric(
        df_complete[feature],
        errors="coerce"
    )

    invalid_numeric = (
        values.isna().sum()
        + np.isinf(values).sum()
    )

    print(
        f"{feature:<18}"
        f"invalid={int(invalid_numeric)}"
    )

    if invalid_numeric != 0:
        numeric_validation_pass = False


if numeric_validation_pass:

    print(
        "[PASS] All retained environmental features "
        "are finite numeric observations."
    )

else:

    print(
        "[FAIL] Invalid environmental values remain."
    )


# ======================================================================
# 20. FINAL ML READINESS DECISION
# ======================================================================

section(20, "FINAL ML READINESS DECISION")

readiness_reasons = []

if len(df_complete) == 0:
    readiness_reasons.append(
        "No complete real environmental rows remain."
    )

if final_incomplete_rows > 0:
    readiness_reasons.append(
        "Missing environmental features remain."
    )

if positive_count < MIN_SAMPLES_PER_CLASS:
    readiness_reasons.append(
        "Insufficient real positive training samples."
    )

if negative_count < MIN_SAMPLES_PER_CLASS:
    readiness_reasons.append(
        "Insufficient real negative training samples."
    )

if final_exact_duplicates != 0:
    readiness_reasons.append(
        "Exact duplicate training records remain."
    )

if final_conflict_count != 0:
    readiness_reasons.append(
        "Coordinate-label conflicts remain."
    )

if not numeric_validation_pass:
    readiness_reasons.append(
        "Invalid environmental numeric values remain."
    )


if len(readiness_reasons) == 0:

    ml_status = "READY_FOR_ML"

else:

    ml_status = "NOT_READY_FOR_ML"


print()
print(
    f"FINAL ML STATUS: {ml_status}"
)

if ml_status == "READY_FOR_ML":

    print()
    print(
        "ALL SCIENTIFIC ML GATES PASSED."
    )

    print()
    print(
        "The final dataset contains:"
    )

    print(
        f"  Positive real samples : {positive_count}"
    )

    print(
        f"  Negative real samples : {negative_count}"
    )

    print(
        f"  Total training rows   : {len(df_complete)}"
    )

    print()
    print(
        "NEXT STEP:"
    )

    print(
        "  STEP 36 = ML TRAINING"
    )

    print()
    print(
        "Do NOT train using Step 34."
    )

    print(
        "Train ONLY using:"
    )

    print(
        f"  {OUTPUT_DATASET}"
    )

else:

    print()
    print(
        "ML TRAINING MUST NOT BEGIN."
    )

    print()
    print(
        "Reasons:"
    )

    for reason in readiness_reasons:

        print(
            f"  - {reason}"
        )


# ======================================================================
# 21. FINAL SAFETY CHECKS
# ======================================================================

section(21, "FINAL SCIENTIFIC SAFETY CHECKS")

# ----------------------------------------------------------------------
# Label preservation for retained rows
# ----------------------------------------------------------------------

if len(df_complete) > 0:

    retained_labels = set(
        df_complete[LABEL_COLUMN]
        .dropna()
        .unique()
        .tolist()
    )

else:

    retained_labels = set()


invalid_final_labels = (
    retained_labels - {0, 1}
)

if invalid_final_labels:

    print(
        "[FAIL] Invalid final label values detected:"
    )

    print(
        invalid_final_labels
    )

    ml_status = "NOT_READY_FOR_ML"

else:

    print(
        "[PASS] Final labels are strictly 0/1."
    )


# ----------------------------------------------------------------------
# No missing feature safety check
# ----------------------------------------------------------------------

if len(df_complete) > 0:

    missing_feature_values = int(
        df_complete[
            FEATURE_COLUMNS
        ].isna().sum().sum()
    )

else:

    missing_feature_values = 0


if missing_feature_values == 0:

    print(
        "[PASS] No missing environmental values "
        "exist in retained training rows."
    )

else:

    print(
        "[FAIL] Missing environmental values remain."
    )

    ml_status = "NOT_READY_FOR_ML"


# ----------------------------------------------------------------------
# No infinite values
# ----------------------------------------------------------------------

if len(df_complete) > 0:

    infinite_values = int(
        np.isinf(
            df_complete[
                FEATURE_COLUMNS
            ].to_numpy(
                dtype=float
            )
        ).sum()
    )

else:

    infinite_values = 0


if infinite_values == 0:

    print(
        "[PASS] No infinite environmental values."
    )

else:

    print(
        "[FAIL] Infinite environmental values detected."
    )

    ml_status = "NOT_READY_FOR_ML"


# ======================================================================
# 22. FINAL DATASET ORDER
# ======================================================================

section(22, "FINAL DATASET STRUCTURE")

# Put the most important columns first.
preferred_columns = [
    LAT_COLUMN,
    LON_COLUMN,
] + FEATURE_COLUMNS + [
    LABEL_COLUMN
]

remaining_columns = [
    col
    for col in df_complete.columns
    if col not in preferred_columns
]

final_columns = (
    preferred_columns
    + remaining_columns
)

df_final = df_complete[
    final_columns
].copy()

print(
    "Final columns:"
)

for col in df_final.columns:

    print(
        f"  - {col}"
    )


# ======================================================================
# 23. SAVE FINAL DATASET
# ======================================================================

section(23, "SAVING STEP 35 FINAL ML DATASET")

try:

    df_final.to_csv(
        OUTPUT_DATASET,
        index=False
    )

except Exception as exc:

    fail(
        f"Could not save final dataset:\n{exc}"
    )

print(
    f"[SAVED] {OUTPUT_DATASET}"
)

print(
    f"Rows saved: {len(df_final):,}"
)


# ======================================================================
# 24. BUILD READINESS REPORT
# ======================================================================

section(24, "BUILDING ML READINESS REPORT")

report_rows = [

    {
        "check": "input_rows_step34",
        "value": original_rows,
        "status": "INFO",
    },

    {
        "check": "rows_after_feature_filter",
        "value": len(df_complete),
        "status": "INFO",
    },

    {
        "check": "positive_samples",
        "value": positive_count,
        "status": (
            "PASS"
            if positive_ok
            else "FAIL"
        ),
    },

    {
        "check": "negative_samples",
        "value": negative_count,
        "status": (
            "PASS"
            if negative_ok
            else "FAIL"
        ),
    },

    {
        "check": "complete_environmental_rows",
        "value": final_complete_rows,
        "status": (
            "PASS"
            if final_incomplete_rows == 0
            and final_complete_rows > 0
            else "FAIL"
        ),
    },

    {
        "check": "missing_environmental_values",
        "value": missing_feature_values,
        "status": (
            "PASS"
            if missing_feature_values == 0
            else "FAIL"
        ),
    },

    {
        "check": "infinite_environmental_values",
        "value": infinite_values,
        "status": (
            "PASS"
            if infinite_values == 0
            else "FAIL"
        ),
    },

    {
        "check": "exact_duplicate_rows",
        "value": final_exact_duplicates,
        "status": (
            "PASS"
            if final_exact_duplicates == 0
            else "FAIL"
        ),
    },

    {
        "check": "coordinate_label_conflicts",
        "value": final_conflict_count,
        "status": (
            "PASS"
            if final_conflict_count == 0
            else "FAIL"
        ),
    },

    {
        "check": "minimum_samples_per_class",
        "value": MIN_SAMPLES_PER_CLASS,
        "status": "INFO",
    },

    {
        "check": "ml_status",
        "value": ml_status,
        "status": ml_status,
    },

]

report_df = pd.DataFrame(report_rows)

try:

    report_df.to_csv(
        OUTPUT_REPORT,
        index=False
    )

except Exception as exc:

    fail(
        f"Could not save readiness report:\n{exc}"
    )

print(
    f"[SAVED] {OUTPUT_REPORT}"
)


# ======================================================================
# 25. SAVE STATUS JSON
# ======================================================================

section(25, "SAVING ML READINESS STATUS")

timestamp = datetime.now(
    timezone.utc
).isoformat()

status_data = {

    "step": 35,

    "step_name":
        "FINAL REAL ML DATASET PREPARATION",

    "timestamp_utc":
        timestamp,

    "input_file":
        str(INPUT_FILE),

    "output_dataset":
        str(OUTPUT_DATASET),

    "output_report":
        str(OUTPUT_REPORT),

    "scientific_safety": {

        "real_observations_only": True,

        "existing_labels_preserved": True,

        "labels_created": False,

        "negative_labels_created": False,

        "random_negatives": False,

        "synthetic_environmental_values": False,

        "missing_to_zero": False,

        "mean_imputation": False,

        "median_imputation": False,

        "interpolation": False,

        "nearest_neighbour_filling": False,

        "guessed_dates": False,

        "threshold_label_creation": False,

    },

    "statistics": {

        "step34_rows": int(original_rows),

        "final_rows": int(len(df_final)),

        "positive_labels": int(positive_count),

        "negative_labels": int(negative_count),

        "complete_environmental_rows":
            int(final_complete_rows),

        "missing_environmental_values":
            int(missing_feature_values),

        "infinite_environmental_values":
            int(infinite_values),

        "exact_duplicate_rows":
            int(final_exact_duplicates),

        "coordinate_label_conflicts":
            int(final_conflict_count),

    },

    "required_features":
        FEATURE_COLUMNS,

    "minimum_samples_per_class":
        MIN_SAMPLES_PER_CLASS,

    "ml_status":
        ml_status,

    "readiness_reasons":
        readiness_reasons,

    "next_step":
        (
            "STEP 36 ML TRAINING"
            if ml_status == "READY_FOR_ML"
            else "DO NOT TRAIN ML"
        ),
}


try:

    with open(
        OUTPUT_STATUS,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            status_data,
            f,
            indent=2
        )

except Exception as exc:

    fail(
        f"Could not save status JSON:\n{exc}"
    )

print(
    f"[SAVED] {OUTPUT_STATUS}"
)


# ======================================================================
# 26. FINAL SUMMARY
# ======================================================================

header("STEP 35 FINAL SCIENTIFIC STATUS")

print(
    f"Step 34 input rows             : {original_rows}"
)

print(
    f"Final real training rows       : {len(df_final)}"
)

print(
    f"Positive labels                : {positive_count}"
)

print(
    f"Negative labels                : {negative_count}"
)

print(
    f"Complete environmental rows    : {final_complete_rows}"
)

print(
    f"Missing environmental values   : {missing_feature_values}"
)

print(
    f"Exact duplicate rows           : {final_exact_duplicates}"
)

print(
    f"Coordinate-label conflicts     : {final_conflict_count}"
)

print()
print(
    f"ML READINESS: {ml_status}"
)

print()
print(
    "Labels created                 : NO"
)

print(
    "Random negatives               : NO"
)

print(
    "Synthetic values               : NO"
)

print(
    "Mean imputation                : NO"
)

print(
    "Median imputation              : NO"
)

print(
    "Interpolation                  : NO"
)

print(
    "Nearest-neighbour filling      : NO"
)

print(
    "Missing -> zero                : NO"
)

print(
    "Dates guessed                  : NO"
)

print(
    "Existing labels preserved      : YES"
)

print(
    "Original Step 34 modified      : NO"
)


# ======================================================================
# NEXT STEP
# ======================================================================

print()

if ml_status == "READY_FOR_ML":

    print("=" * 70)
    print("READY FOR ML")
    print("=" * 70)

    print()
    print(
        "STEP 35 has passed all scientific gates."
    )

    print()
    print(
        "NEXT:"
    )

    print(
        "  STEP 36 = ML MODEL TRAINING"
    )

    print()
    print(
        "Use ONLY:"
    )

    print(
        f"  {OUTPUT_DATASET}"
    )

    print()
    print(
        "Do NOT use Step 34 directly for training."
    )

else:

    print("=" * 70)
    print("NOT READY FOR ML")
    print("=" * 70)

    print()
    print(
        "ML TRAINING MUST NOT BEGIN."
    )

    print()
    print(
        "The real dataset does not currently satisfy "
        "all training requirements."
    )

    print()
    print(
        "No artificial data will be created to force "
        "the model to train."
    )

print()
print("=" * 70)
print("STEP 35 COMPLETE")
print("=" * 70)