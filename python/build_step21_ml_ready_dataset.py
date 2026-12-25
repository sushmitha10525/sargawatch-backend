"""
======================================================================
SARGAWATCH STEP 21
REAL ENVIRONMENTAL FEATURE DATASET VALIDATION
======================================================================

PURPOSE
-------
Validate and prepare the Step 20 real environmental feature dataset.

IMPORTANT SCIENTIFIC RULES
--------------------------
1. Existing verified targets are preserved.
2. No labels are created.
3. No negative labels are created.
4. No artificial negatives are created.
5. No synthetic environmental values.
6. No zero filling.
7. No mean/median imputation.
8. No interpolation.
9. No spatial averaging.
10. Missing environmental observations remain missing.
11. This step does NOT perform ML training.
12. This step does NOT claim supervised ML readiness unless a
    verified target/label exists.
13. Real environmental observations only.
14. Existing Step 20 values are not modified.

======================================================================
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime, timezone


# ======================================================================
# HEADER
# ======================================================================

print("=" * 70)
print("SARGAWATCH STEP 21")
print("REAL ENVIRONMENTAL FEATURE DATASET VALIDATION")
print("=" * 70)

print()
print("SCIENTIFIC SAFETY MODE")
print("=" * 70)
print("Existing verified targets preserved: YES")
print("New labels created: NO")
print("Negative labels created: NO")
print("Synthetic environmental values: NO")
print("Zero filling: NO")
print("Mean/median imputation: NO")
print("Interpolation: NO")
print("Spatial averaging: NO")
print("Missing values preserved: YES")
print("ML training: NO")
print("=" * 70)


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "processed_data",
    "step20_real_feature_dataset.csv"
)

INPUT_STATUS_FILE = os.path.join(
    BASE_DIR,
    "processed_data",
    "step20_real_feature_dataset_status.json"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "processed_data",
    "step21_validated_real_feature_dataset.csv"
)

STATUS_FILE = os.path.join(
    BASE_DIR,
    "processed_data",
    "step21_validated_real_feature_dataset_status.json"
)

EXPECTED_ROWS = 75


# ======================================================================
# EXPECTED REAL ENVIRONMENTAL FEATURES
# ======================================================================

ENVIRONMENTAL_FEATURES = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
]


# ======================================================================
# 1. CHECK STEP 20 DATASET
# ======================================================================

print("\n1. CHECKING STEP 20 DATASET")
print("=" * 70)

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"""
Step 20 dataset not found:

{INPUT_FILE}

Run Step 20 first.
"""
    )

print("PASS: Step 20 dataset found.")
print(INPUT_FILE)


# ======================================================================
# 2. CHECK STEP 20 STATUS
# ======================================================================

print("\n2. CHECKING STEP 20 STATUS")
print("=" * 70)

step20_status_available = os.path.exists(INPUT_STATUS_FILE)

if step20_status_available:

    print("Step 20 status file found:")
    print(INPUT_STATUS_FILE)

    with open(
        INPUT_STATUS_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        step20_status = json.load(f)

    print(
        "Step 20 status:",
        step20_status.get("status", "UNKNOWN")
    )

else:

    print(
        "WARNING: Step 20 status file not found."
    )

    step20_status = {}


# ======================================================================
# 3. LOAD STEP 20 DATA
# ======================================================================

print("\n3. LOADING STEP 20 DATA")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(f"Rows loaded: {len(df)}")
print(f"Columns loaded: {len(df.columns)}")


# ======================================================================
# 4. BASIC DATA VALIDATION
# ======================================================================

print("\n4. BASIC DATA VALIDATION")
print("=" * 70)

errors = []
warnings = []


# ----------------------------------------------------------------------
# ROW COUNT
# ----------------------------------------------------------------------

if len(df) != EXPECTED_ROWS:

    errors.append(
        f"Expected {EXPECTED_ROWS} rows but found {len(df)}"
    )

    print(
        f"FAIL: Expected {EXPECTED_ROWS} rows, found {len(df)}"
    )

else:

    print(
        f"PASS: Exactly {EXPECTED_ROWS} target rows found."
    )


# ----------------------------------------------------------------------
# TARGET ID
# ----------------------------------------------------------------------

if "target_id" not in df.columns:

    errors.append(
        "Required column 'target_id' is missing."
    )

    print(
        "FAIL: target_id column missing."
    )

else:

    duplicate_count = int(
        df["target_id"].duplicated().sum()
    )

    print(
        f"Duplicate target IDs: {duplicate_count}"
    )

    if duplicate_count > 0:

        errors.append(
            f"Duplicate target IDs found: {duplicate_count}"
        )

    else:

        print(
            "PASS: Target IDs are unique."
        )


# ======================================================================
# 5. REQUIRED COLUMNS
# ======================================================================

print("\n5. CHECKING REQUIRED COLUMNS")
print("=" * 70)

required_columns = [
    "target_id",
    "latitude",
    "longitude",

    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",

    "chlorophyll_available",
    "sst_available",
    "current_available",
    "Kd_490_available",

    "real_feature_count",
    "real_feature_completeness",

    "chlorophyll_status",
    "sst_status",
    "current_status",
    "turbidity_status",

    "step18_overall_status",

    "synthetic_data_created",
    "synthetic_data_created_step18",
]


missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]


if missing_columns:

    print("FAIL: Required columns missing:")

    for column in missing_columns:
        print(" -", column)

    errors.append(
        "Missing required columns: "
        + ", ".join(missing_columns)
    )

else:

    print(
        "PASS: All required Step 21 columns exist."
    )


# ======================================================================
# 6. COORDINATE VALIDATION
# ======================================================================

print("\n6. VALIDATING COORDINATES")
print("=" * 70)

for column in ["latitude", "longitude"]:

    if column not in df.columns:
        continue

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# Latitude

if "latitude" in df.columns:

    missing_latitude = int(
        df["latitude"].isna().sum()
    )

    invalid_latitude = int(
        (
            df["latitude"].notna()
            &
            (
                (df["latitude"] < -90)
                |
                (df["latitude"] > 90)
            )
        ).sum()
    )

    print(
        f"Missing latitude: {missing_latitude}"
    )

    print(
        f"Invalid latitude: {invalid_latitude}"
    )

    if missing_latitude > 0:
        errors.append(
            "Missing latitude values detected."
        )

    if invalid_latitude > 0:
        errors.append(
            "Invalid latitude values detected."
        )


# Longitude

if "longitude" in df.columns:

    missing_longitude = int(
        df["longitude"].isna().sum()
    )

    invalid_longitude = int(
        (
            df["longitude"].notna()
            &
            (
                (df["longitude"] < -180)
                |
                (df["longitude"] > 180)
            )
        ).sum()
    )

    print(
        f"Missing longitude: {missing_longitude}"
    )

    print(
        f"Invalid longitude: {invalid_longitude}"
    )

    if missing_longitude > 0:
        errors.append(
            "Missing longitude values detected."
        )

    if invalid_longitude > 0:
        errors.append(
            "Invalid longitude values detected."
        )


if (
    "latitude" in df.columns
    and "longitude" in df.columns
    and
    df["latitude"].notna().all()
    and
    df["longitude"].notna().all()
    and
    (
        (df["latitude"] >= -90)
        &
        (df["latitude"] <= 90)
    ).all()
    and
    (
        (df["longitude"] >= -180)
        &
        (df["longitude"] <= 180)
    ).all()
):

    print(
        "PASS: Coordinates are valid."
    )


# ======================================================================
# 7. CONVERT ENVIRONMENTAL FEATURES TO NUMERIC
# ======================================================================

print("\n7. CONVERTING ENVIRONMENTAL FEATURES")
print("=" * 70)

for feature in ENVIRONMENTAL_FEATURES:

    if feature not in df.columns:
        continue

    df[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )

    print(
        f"Converted: {feature}"
    )


# ======================================================================
# 8. VALIDATE REAL ENVIRONMENTAL VALUES
# ======================================================================

print("\n8. VALIDATING REAL ENVIRONMENTAL VALUES")
print("=" * 70)

feature_validation = {}


for feature in ENVIRONMENTAL_FEATURES:

    if feature not in df.columns:
        continue

    values = df[feature]

    available_mask = values.notna()

    finite_mask = (
        np.isfinite(values)
    )

    invalid_finite = (
        available_mask
        &
        (~finite_mask)
    )


    # --------------------------------------------------------------
    # PHYSICAL RULES
    # --------------------------------------------------------------

    if feature == "chlorophyll":

        invalid_physical = (
            available_mask
            &
            (values < 0)
        )

    elif feature == "sst":

        # SST can physically be below 0 °C.
        # Therefore do NOT reject negative SST values merely
        # because they are negative.
        invalid_physical = pd.Series(
            False,
            index=df.index
        )

    elif feature == "current_speed":

        current_speed_upper_reasonable = 10.0

        invalid_physical = (
            available_mask
            &
            (
                (values < 0)
                |
                (values > current_speed_upper_reasonable)
            )
        )

    elif feature == "Kd_490":

        invalid_physical = (
            available_mask
            &
            (values <= 0)
        )

    else:

        invalid_physical = pd.Series(
            False,
            index=df.index
        )


    invalid_mask = (
        invalid_finite
        |
        invalid_physical
    )


    available_count = int(
        available_mask.sum()
    )

    missing_count = int(
        values.isna().sum()
    )

    invalid_count = int(
        invalid_mask.sum()
    )


    feature_validation[feature] = {
        "available": available_count,
        "missing": missing_count,
        "invalid": invalid_count,
    }


    print(
        f"{feature}: "
        f"available={available_count}, "
        f"missing={missing_count}, "
        f"invalid={invalid_count}"
    )


    if invalid_count > 0:

        errors.append(
            f"Invalid {feature} values detected: "
            f"{invalid_count}"
        )


# ======================================================================
# 9. ENVIRONMENTAL AVAILABILITY FLAG VALIDATION
# ======================================================================

print("\n9. VALIDATING AVAILABILITY FLAGS")
print("=" * 70)

availability_mapping = {
    "chlorophyll": "chlorophyll_available",
    "sst": "sst_available",
    "current_speed": "current_available",
    "Kd_490": "Kd_490_available",
}


for feature, flag in availability_mapping.items():

    if feature not in df.columns:
        continue

    if flag not in df.columns:

        errors.append(
            f"Missing availability flag: {flag}"
        )

        continue


    expected_flag = (
        df[feature].notna().astype(int)
    )


    actual_flag = pd.to_numeric(
        df[flag],
        errors="coerce"
    )


    invalid_flag_values = int(
        (
            actual_flag.notna()
            &
            (~actual_flag.isin([0, 1]))
        ).sum()
    )


    mismatch_count = int(
        (
            actual_flag
            != expected_flag
        ).sum()
    )


    print(
        f"{flag}: "
        f"available={int(expected_flag.sum())}/{len(df)}"
    )

    print(
        f"  Invalid flag values: "
        f"{invalid_flag_values}"
    )

    print(
        f"  Flag/value mismatches: "
        f"{mismatch_count}"
    )


    if invalid_flag_values > 0:

        errors.append(
            f"Invalid values in {flag}"
        )


    if mismatch_count > 0:

        errors.append(
            f"{flag} does not match actual "
            f"{feature} availability."
        )


# ======================================================================
# 10. FEATURE COMPLETENESS VALIDATION
# ======================================================================

print("\n10. VALIDATING FEATURE COMPLETENESS")
print("=" * 70)

availability_columns = [
    "chlorophyll_available",
    "sst_available",
    "current_available",
    "Kd_490_available",
]


if all(
    column in df.columns
    for column in availability_columns
):

    calculated_count = (
        df[availability_columns]
        .astype(int)
        .sum(axis=1)
    )

    calculated_completeness = (
        calculated_count / 4.0
    )


    if "real_feature_count" in df.columns:

        stored_count = pd.to_numeric(
            df["real_feature_count"],
            errors="coerce"
        )

        count_mismatch = int(
            (
                stored_count
                != calculated_count
            ).sum()
        )

        print(
            f"real_feature_count mismatches: "
            f"{count_mismatch}"
        )

        if count_mismatch > 0:

            errors.append(
                "real_feature_count does not match "
                "environmental availability flags."
            )


    if "real_feature_completeness" in df.columns:

        stored_completeness = pd.to_numeric(
            df["real_feature_completeness"],
            errors="coerce"
        )

        completeness_mismatch = int(
            (
                ~np.isclose(
                    stored_completeness,
                    calculated_completeness,
                    equal_nan=False
                )
            ).sum()
        )

        print(
            "real_feature_completeness mismatches:",
            completeness_mismatch
        )

        if completeness_mismatch > 0:

            errors.append(
                "real_feature_completeness does not match "
                "environmental availability flags."
            )


    print(
        "Feature completeness range:",
        f"{calculated_completeness.min():.2f}",
        "to",
        f"{calculated_completeness.max():.2f}"
    )

else:

    errors.append(
        "One or more environmental availability "
        "columns are missing."
    )


# ======================================================================
# 11. SYNTHETIC DATA SAFETY CHECK
# ======================================================================

print("\n11. SYNTHETIC DATA SAFETY CHECK")
print("=" * 70)

synthetic_columns = [
    column
    for column in df.columns
    if "synthetic" in column.lower()
]


synthetic_found = False
synthetic_counts = {}


for column in synthetic_columns:

    values = (
        df[column]
        .astype(str)
        .str.strip()
        .str.lower()
    )


    synthetic_count = int(
        values.isin(
            [
                "yes",
                "true",
                "1",
                "synthetic"
            ]
        ).sum()
    )


    synthetic_counts[column] = synthetic_count


    print(
        f"{column}: "
        f"{synthetic_count} synthetic records"
    )


    if synthetic_count > 0:

        synthetic_found = True


if synthetic_found:

    errors.append(
        "Synthetic data detected."
    )

    print(
        "FAIL: Synthetic data detected."
    )

else:

    print(
        "PASS: No synthetic data detected."
    )


# ======================================================================
# 12. MISSING-DATA SAFETY CHECK
# ======================================================================

print("\n12. MISSING-DATA SAFETY")
print("=" * 70)

print(
    "Missing environmental observations are preserved."
)

print(
    "No zero filling performed."
)

print(
    "No mean/median imputation performed."
)

print(
    "No interpolation performed."
)

print(
    "No spatial averaging performed."
)

print(
    "No synthetic environmental values generated."
)


# ======================================================================
# 13. FEATURE COVERAGE SUMMARY
# ======================================================================

print("\n13. REAL ENVIRONMENTAL COVERAGE")
print("=" * 70)

coverage = {}


for feature in ENVIRONMENTAL_FEATURES:

    if feature not in df.columns:
        continue

    available = int(
        df[feature].notna().sum()
    )

    missing = int(
        df[feature].isna().sum()
    )

    coverage[feature] = {
        "available": available,
        "missing": missing,
        "total": len(df)
    }


    print(
        f"{feature}: "
        f"{available}/{len(df)} available, "
        f"{missing}/{len(df)} missing"
    )


# ======================================================================
# 14. CHECK LABEL STATUS
# ======================================================================

print("\n14. LABEL / TARGET STATUS")
print("=" * 70)

label_candidates = [
    "label",
    "target",
    "class",
    "bloom_label",
    "sargassum_label",
    "prediction_target",
]


existing_label_columns = [
    column
    for column in label_candidates
    if column in df.columns
]


if existing_label_columns:

    print(
        "Existing label-like columns found:"
    )

    for column in existing_label_columns:
        print(" -", column)

else:

    print(
        "No verified ML target/label column exists."
    )

    print(
        "This is EXPECTED at Step 21."
    )

    print(
        "Step 21 does NOT create a label."
    )


# ======================================================================
# 15. CHECK VERIFIED POSITIVE TARGET COUNT
# ======================================================================

print("\n15. VERIFIED TARGET STATUS")
print("=" * 70)

print(
    f"Verified target rows carried forward: {len(df)}"
)

print(
    "Step 21 does not create or modify target labels."
)


# ======================================================================
# 16. FINAL COLUMN ORDER
# ======================================================================

print("\n16. CREATING FINAL VALIDATED DATASET")
print("=" * 70)

preferred_columns = [

    # Identification
    "target_id",
    "obis_id",

    # Coordinates
    "latitude",
    "longitude",

    # Metadata
    "priority",
    "coverage_category",
    "satellite_requirement",

    # Environmental features
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",

    # Availability
    "chlorophyll_available",
    "sst_available",
    "current_available",
    "Kd_490_available",

    # Completeness
    "real_feature_count",
    "real_feature_completeness",

    # Spatial quality
    "chlorophyll_distance_km",
    "sst_distance_km",
    "current_distance_km",
    "turbidity_distance_km",

    # Status
    "chlorophyll_status",
    "sst_status",
    "current_status",
    "turbidity_status",
    "step18_overall_status",

    # Safety
    "synthetic_data_created",
    "synthetic_data_created_step18",

    # Timestamp
    "extracted_at_step18",
]


final_columns = [
    column
    for column in preferred_columns
    if column in df.columns
]


df_final = df[final_columns].copy()


print(
    f"Final rows: {len(df_final)}"
)

print(
    f"Final columns: {len(df_final.columns)}"
)

print("\nFinal columns:")

for column in df_final.columns:
    print(" -", column)


# ======================================================================
# 17. FINAL STRUCTURAL VALIDATION
# ======================================================================

print("\n17. FINAL STRUCTURAL VALIDATION")
print("=" * 70)

if len(df_final) != EXPECTED_ROWS:

    errors.append(
        f"Final dataset has {len(df_final)} rows; "
        f"expected {EXPECTED_ROWS}."
    )


if "target_id" in df_final.columns:

    duplicate_final = int(
        df_final["target_id"]
        .duplicated()
        .sum()
    )

    print(
        f"Final duplicate target IDs: "
        f"{duplicate_final}"
    )

    if duplicate_final > 0:

        errors.append(
            "Duplicate target IDs in final dataset."
        )


# ======================================================================
# 18. FINAL DECISION
# ======================================================================

print("\n18. FINAL STEP 21 DECISION")
print("=" * 70)

validation_passed = (
    len(errors) == 0
)


if validation_passed:

    print(
        "STEP 21 VALIDATION: PASSED"
    )

    print(
        "Real environmental feature dataset is valid."
    )

    print(
        "No artificial labels were created."
    )

else:

    print(
        "STEP 21 VALIDATION: FAILED"
    )

    print("\nErrors:")

    for error in errors:
        print(
            " -",
            error
        )


# ======================================================================
# 19. STATUS REPORT
# ======================================================================

status = {

    "step": 21,

    "step_name":
        "REAL_ENVIRONMENTAL_FEATURE_DATASET_VALIDATION",

    "status":
        "PASSED"
        if validation_passed
        else "FAILED",

    "input_file":
        INPUT_FILE,

    "output_file":
        OUTPUT_FILE,

    "total_targets":
        int(len(df_final)),

    "total_columns":
        int(len(df_final.columns)),

    "environmental_features":
        ENVIRONMENTAL_FEATURES,

    "feature_validation":
        feature_validation,

    "coverage":
        coverage,

    "real_data_only":
        True,

    "synthetic_data_found":
        synthetic_found,

    "synthetic_counts":
        synthetic_counts,

    "missing_values_preserved":
        True,

    "zero_filling_used":
        False,

    "imputation_used":
        False,

    "interpolation_used":
        False,

    "spatial_averaging_used":
        False,

    "synthetic_values_generated":
        False,

    "labels_created":
        False,

    "negative_labels_created":
        False,

    "ml_training_performed":
        False,

    "verified_target_rows":
        int(len(df_final)),

    "existing_label_columns":
        existing_label_columns,

    "supervised_ml_target_available":
        bool(
            len(existing_label_columns) > 0
        ),

    "errors":
        errors,

    "warnings":
        warnings,

    "step20_status_file_available":
        step20_status_available,

    "validation_passed":
        validation_passed,

    "validated_at":
        datetime.now(
            timezone.utc
        ).isoformat(),
}


# ======================================================================
# 20. SAVE ONLY AFTER VALIDATION
# ======================================================================

print("\n20. SAVING STEP 21 OUTPUT")
print("=" * 70)

if not validation_passed:

    print(
        "OUTPUT DATASET NOT SAVED BECAUSE "
        "VALIDATION FAILED."
    )

else:

    df_final.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        "Saved:"
    )

    print(
        OUTPUT_FILE
    )


# ======================================================================
# 21. SAVE STATUS
# ======================================================================

print("\n21. SAVING STEP 21 STATUS")
print("=" * 70)

with open(
    STATUS_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        status,
        f,
        indent=4
    )


print(
    "Saved:"
)

print(
    STATUS_FILE
)


# ======================================================================
# FINAL SUMMARY
# ======================================================================

print("\n" + "=" * 70)
print("SARGAWATCH STEP 21 COMPLETE")
print("=" * 70)

print(
    f"Verified target rows: {len(df_final)}"
)

for feature in ENVIRONMENTAL_FEATURES:

    if feature in feature_validation:

        print(
            f"{feature}: "
            f"{feature_validation[feature]['available']}/"
            f"{len(df_final)} available"
        )


print(
    "Synthetic data created: NO"
)

print(
    "Labels created: NO"
)

print(
    "Negative labels created: NO"
)

print(
    "ML training performed: NO"
)

print(
    "Missing values preserved: YES"
)

print(
    "Validation passed:",
    validation_passed
)

print("\nStatus file:")
print(STATUS_FILE)

if validation_passed:

    print("\nOutput file:")
    print(OUTPUT_FILE)

print("=" * 70)


if validation_passed:

    print(
        "SARGAWATCH_RESULT="
        "STEP21_VALIDATED_REAL_FEATURE_DATASET_COMPLETE"
    )

else:

    print(
        "SARGAWATCH_RESULT="
        "STEP21_VALIDATED_REAL_FEATURE_DATASET_FAILED"
    )

    raise RuntimeError(
        "STEP 21 FAILED VALIDATION. "
        "Review the errors above before continuing."
    )