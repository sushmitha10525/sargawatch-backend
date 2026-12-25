import os
import json
import pandas as pd
import numpy as np
from datetime import datetime, timezone


# ======================================================================
# SARGAWATCH STEP 19
# STEP 18 REAL DATA VALIDATION
# ======================================================================

print("=" * 70)
print("SARGAWATCH STEP 19")
print("STEP 18 REAL DATA VALIDATION")
print("=" * 70)


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "processed_data",
    "step18_currents_turbidity_values.csv"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "processed_data",
    "step19_real_data_validation.json"
)


# ======================================================================
# 1. CHECK STEP 18 OUTPUT
# ======================================================================

print("\n1. CHECKING STEP 18 OUTPUT")
print("=" * 70)

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Step 18 output not found:\n{INPUT_FILE}"
    )

print("Step 18 output found.")
print(INPUT_FILE)


# ======================================================================
# 2. LOAD STEP 18 DATA
# ======================================================================

print("\n2. LOADING STEP 18 DATA")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(f"Rows: {len(df)}")

print("Columns:")
print(list(df.columns))


# ======================================================================
# VALIDATION OBJECT
# ======================================================================

validation = {
    "step": 19,
    "input_file": INPUT_FILE,
    "total_rows": int(len(df)),
    "expected_rows": 75,
    "row_count_valid": bool(len(df) == 75)
}


# ======================================================================
# 3. BASIC DATA VALIDATION
# ======================================================================

print("\n3. BASIC DATA VALIDATION")
print("=" * 70)

print("Expected rows: 75")
print(f"Actual rows:   {len(df)}")

if len(df) == 75:
    print("PASS: All 75 targets are present.")
else:
    print("FAIL: Row count is not 75.")


# ======================================================================
# 4. TARGET ID VALIDATION
# ======================================================================

print("\n4. CHECKING TARGET IDS")
print("=" * 70)

if "target_id" not in df.columns:

    print("FAIL: target_id column is missing.")

    validation["target_ids_unique"] = False
    validation["duplicate_target_ids"] = None

else:

    duplicate_targets = int(
        df["target_id"].duplicated().sum()
    )

    validation["duplicate_target_ids"] = duplicate_targets

    validation["target_ids_unique"] = bool(
        duplicate_targets == 0
    )

    print(
        f"Duplicate target IDs: "
        f"{duplicate_targets}"
    )

    if duplicate_targets == 0:
        print("PASS: Target IDs are unique.")
    else:
        print("FAIL: Duplicate target IDs found.")


# ======================================================================
# 5. COORDINATE VALIDATION
# ======================================================================

print("\n5. CHECKING COORDINATES")
print("=" * 70)

coordinate_results = {}

for col in ["latitude", "longitude"]:

    if col not in df.columns:

        print(f"WARNING: {col} column missing.")

        coordinate_results[col] = {
            "missing": len(df),
            "valid": False
        }

        continue

    numeric = pd.to_numeric(
        df[col],
        errors="coerce"
    )

    missing = int(
        numeric.isna().sum()
    )

    print(
        f"{col}: "
        f"min={numeric.min()}, "
        f"max={numeric.max()}, "
        f"missing={missing}"
    )

    coordinate_results[col] = {
        "missing": missing,
        "min": float(numeric.min())
        if numeric.notna().any()
        else None,
        "max": float(numeric.max())
        if numeric.notna().any()
        else None
    }

validation["coordinates"] = coordinate_results


# ======================================================================
# 6. REAL CURRENT VALIDATION
# ======================================================================

print("\n6. VALIDATING REAL CURRENT DATA")
print("=" * 70)

# IMPORTANT:
# Step 18 created current_speed_step18.
# We MUST validate this column.

current_col = "current_speed_step18"

current_status_col = "current_status_step18"

current_distance_col = "current_distance_km_step18"


if current_col not in df.columns:

    print(
        f"FAIL: Required column missing: "
        f"{current_col}"
    )

    validation["real_current_values"] = 0
    validation["invalid_current_values"] = len(df)
    validation["current_column_found"] = False

else:

    validation["current_column_found"] = True

    current = pd.to_numeric(
        df[current_col],
        errors="coerce"
    )

    # Only non-null values represent actual extracted
    # current observations.
    real_current_count = int(
        current.notna().sum()
    )

    # Invalid means:
    # - negative
    # - infinite
    #
    # NaN is NOT counted as an invalid real observation,
    # because 13 targets legitimately have no real current
    # within the accepted radius.

    invalid_current_mask = (
        current.notna()
        &
        (
            (current < 0)
            |
            (~np.isfinite(current))
        )
    )

    invalid_current = int(
        invalid_current_mask.sum()
    )

    missing_current = int(
        current.isna().sum()
    )

    validation["real_current_values"] = (
        real_current_count
    )

    validation["missing_current_values"] = (
        missing_current
    )

    validation["invalid_current_values"] = (
        invalid_current
    )

    print(
        f"Real current values: "
        f"{real_current_count}"
    )

    print(
        f"Missing current values: "
        f"{missing_current}"
    )

    print(
        f"Invalid current values: "
        f"{invalid_current}"
    )

    if real_current_count > 0:

        valid_current = current[
            current.notna()
        ]

        print(
            f"Current minimum: "
            f"{valid_current.min():.6f}"
        )

        print(
            f"Current maximum: "
            f"{valid_current.max():.6f}"
        )

    if invalid_current == 0:

        print(
            "PASS: All available real "
            "current values are valid."
        )

    else:

        print(
            "FAIL: Invalid current values found."
        )


# ======================================================================
# CURRENT STATUS VALIDATION
# ======================================================================

if current_status_col in df.columns:

    print("\nCurrent status:")
    print(
        df[current_status_col]
        .value_counts(dropna=False)
    )

    current_status_counts = (
        df[current_status_col]
        .value_counts(dropna=False)
        .to_dict()
    )

    validation["current_status_counts"] = {
        str(k): int(v)
        for k, v in current_status_counts.items()
    }


# ======================================================================
# CURRENT DISTANCE VALIDATION
# ======================================================================

if current_distance_col in df.columns:

    distance = pd.to_numeric(
        df[current_distance_col],
        errors="coerce"
    )

    # Only actual distances should be validated.
    invalid_distance_mask = (
        distance.notna()
        &
        (
            (distance < 0)
            |
            (distance > 15)
            |
            (~np.isfinite(distance))
        )
    )

    invalid_distance = int(
        invalid_distance_mask.sum()
    )

    validation[
        "current_distance_over_15km"
    ] = invalid_distance

    validation[
        "current_distance_min_km"
    ] = (
        float(distance.min())
        if distance.notna().any()
        else None
    )

    validation[
        "current_distance_max_km"
    ] = (
        float(distance.max())
        if distance.notna().any()
        else None
    )

    print(
        f"Current matches beyond 15 km: "
        f"{invalid_distance}"
    )

    if invalid_distance == 0:

        print(
            "PASS: All current matches "
            "are within 15 km."
        )

    else:

        print(
            "FAIL: Current match beyond "
            "15 km detected."
        )


# ======================================================================
# 7. REAL MODIS KD490 VALIDATION
# ======================================================================

print("\n7. VALIDATING REAL MODIS KD490 DATA")
print("=" * 70)

# IMPORTANT:
# Step 18 created Kd_490_step18.
# We MUST validate this column.

kd_col = "Kd_490_step18"

kd_status_col = "turbidity_status_step18"

kd_distance_col = "turbidity_distance_km_step18"


if kd_col not in df.columns:

    print(
        f"FAIL: Required column missing: "
        f"{kd_col}"
    )

    validation["real_kd490_values"] = 0
    validation["missing_kd490_values"] = len(df)
    validation["invalid_kd490_values"] = len(df)
    validation["kd490_column_found"] = False

else:

    validation["kd490_column_found"] = True

    kd = pd.to_numeric(
        df[kd_col],
        errors="coerce"
    )

    # Only non-null values are actual MODIS observations.
    real_kd_count = int(
        kd.notna().sum()
    )

    missing_kd = int(
        kd.isna().sum()
    )

    # Kd_490 must be positive and finite.
    invalid_kd_mask = (
        kd.notna()
        &
        (
            (kd <= 0)
            |
            (~np.isfinite(kd))
        )
    )

    invalid_kd = int(
        invalid_kd_mask.sum()
    )

    validation["real_kd490_values"] = (
        real_kd_count
    )

    validation["missing_kd490_values"] = (
        missing_kd
    )

    validation["invalid_kd490_values"] = (
        invalid_kd
    )

    print(
        f"Real Kd_490 values: "
        f"{real_kd_count}"
    )

    print(
        f"Missing Kd_490 values: "
        f"{missing_kd}"
    )

    print(
        f"Invalid Kd_490 values: "
        f"{invalid_kd}"
    )

    if real_kd_count > 0:

        valid_kd = kd[
            kd.notna()
        ]

        print(
            f"Kd_490 minimum: "
            f"{valid_kd.min():.6f}"
        )

        print(
            f"Kd_490 maximum: "
            f"{valid_kd.max():.6f}"
        )

    if invalid_kd == 0:

        print(
            "PASS: All available real "
            "Kd_490 values are valid."
        )

    else:

        print(
            "FAIL: Invalid Kd_490 values found."
        )


# ======================================================================
# TURBIDITY STATUS VALIDATION
# ======================================================================

if kd_status_col in df.columns:

    print("\nTurbidity status:")

    print(
        df[kd_status_col]
        .value_counts(dropna=False)
    )

    kd_status_counts = (
        df[kd_status_col]
        .value_counts(dropna=False)
        .to_dict()
    )

    validation["turbidity_status_counts"] = {
        str(k): int(v)
        for k, v in kd_status_counts.items()
    }


# ======================================================================
# KD490 DISTANCE VALIDATION
# ======================================================================

if kd_distance_col in df.columns:

    kd_distance = pd.to_numeric(
        df[kd_distance_col],
        errors="coerce"
    )

    invalid_kd_distance_mask = (
        kd_distance.notna()
        &
        (
            (kd_distance < 0)
            |
            (kd_distance > 15)
            |
            (~np.isfinite(kd_distance))
        )
    )

    invalid_kd_distance = int(
        invalid_kd_distance_mask.sum()
    )

    validation[
        "kd490_distance_over_15km"
    ] = invalid_kd_distance

    validation[
        "kd490_distance_min_km"
    ] = (
        float(kd_distance.min())
        if kd_distance.notna().any()
        else None
    )

    validation[
        "kd490_distance_max_km"
    ] = (
        float(kd_distance.max())
        if kd_distance.notna().any()
        else None
    )

    print(
        f"Kd_490 matches beyond 15 km: "
        f"{invalid_kd_distance}"
    )

    if invalid_kd_distance == 0:

        print(
            "PASS: All Kd_490 matches "
            "are within 15 km."
        )

    else:

        print(
            "FAIL: Kd_490 match beyond "
            "15 km detected."
        )


# ======================================================================
# 8. SYNTHETIC DATA SAFETY CHECK
# ======================================================================

print("\n8. SYNTHETIC DATA SAFETY CHECK")
print("=" * 70)

synthetic_columns = [
    col
    for col in df.columns
    if "synthetic" in col.lower()
]

synthetic_found = False

synthetic_counts = {}

for col in synthetic_columns:

    values = (
        df[col]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    count = int(
        values.isin(
            [
                "yes",
                "true",
                "1",
                "synthetic"
            ]
        ).sum()
    )

    synthetic_counts[col] = count

    print(
        f"{col}: "
        f"{count} synthetic records"
    )

    if count > 0:

        synthetic_found = True


validation[
    "synthetic_data_found"
] = synthetic_found

validation[
    "synthetic_data_counts"
] = synthetic_counts


if synthetic_found:

    print(
        "FAIL: Synthetic data detected."
    )

else:

    print(
        "PASS: No synthetic data detected."
    )


# ======================================================================
# 9. OVERALL STEP 18 STATUS
# ======================================================================

print("\n9. OVERALL STATUS VALIDATION")
print("=" * 70)

if "step18_overall_status" in df.columns:

    status_counts = (
        df["step18_overall_status"]
        .value_counts(dropna=False)
        .to_dict()
    )

    validation[
        "step18_overall_status"
    ] = {
        str(k): int(v)
        for k, v in status_counts.items()
    }

    print(
        df["step18_overall_status"]
        .value_counts(dropna=False)
    )


# ======================================================================
# 10. FINAL STEP 19 DECISION
# ======================================================================

print("\n10. FINAL STEP 19 DECISION")
print("=" * 70)

errors = []


# --------------------------------------------------------------
# Row count
# --------------------------------------------------------------

if len(df) != 75:

    errors.append(
        "Incorrect row count"
    )


# --------------------------------------------------------------
# Target IDs
# --------------------------------------------------------------

if "target_id" not in df.columns:

    errors.append(
        "target_id column missing"
    )

else:

    if df["target_id"].duplicated().sum() > 0:

        errors.append(
            "Duplicate target IDs"
        )


# --------------------------------------------------------------
# Synthetic data
# --------------------------------------------------------------

if synthetic_found:

    errors.append(
        "Synthetic data detected"
    )


# --------------------------------------------------------------
# Current validation
# --------------------------------------------------------------

if current_col not in df.columns:

    errors.append(
        "current_speed_step18 column missing"
    )

else:

    current = pd.to_numeric(
        df[current_col],
        errors="coerce"
    )

    invalid_current_mask = (
        current.notna()
        &
        (
            (current < 0)
            |
            (~np.isfinite(current))
        )
    )

    invalid_current = int(
        invalid_current_mask.sum()
    )

    if invalid_current > 0:

        errors.append(
            "Invalid current values"
        )


# --------------------------------------------------------------
# Current distance validation
# --------------------------------------------------------------

if current_distance_col in df.columns:

    distance = pd.to_numeric(
        df[current_distance_col],
        errors="coerce"
    )

    invalid_distance_mask = (
        distance.notna()
        &
        (
            (distance < 0)
            |
            (distance > 15)
            |
            (~np.isfinite(distance))
        )
    )

    if int(
        invalid_distance_mask.sum()
    ) > 0:

        errors.append(
            "Current distance exceeds 15 km"
        )


# --------------------------------------------------------------
# Kd490 validation
# --------------------------------------------------------------

if kd_col not in df.columns:

    errors.append(
        "Kd_490_step18 column missing"
    )

else:

    kd = pd.to_numeric(
        df[kd_col],
        errors="coerce"
    )

    invalid_kd_mask = (
        kd.notna()
        &
        (
            (kd <= 0)
            |
            (~np.isfinite(kd))
        )
    )

    invalid_kd = int(
        invalid_kd_mask.sum()
    )

    if invalid_kd > 0:

        errors.append(
            "Invalid Kd_490 values"
        )


# --------------------------------------------------------------
# Kd490 distance validation
# --------------------------------------------------------------

if kd_distance_col in df.columns:

    kd_distance = pd.to_numeric(
        df[kd_distance_col],
        errors="coerce"
    )

    invalid_kd_distance_mask = (
        kd_distance.notna()
        &
        (
            (kd_distance < 0)
            |
            (kd_distance > 15)
            |
            (~np.isfinite(kd_distance))
        )
    )

    if int(
        invalid_kd_distance_mask.sum()
    ) > 0:

        errors.append(
            "Kd_490 distance exceeds 15 km"
        )


# ======================================================================
# SAVE VALIDATION RESULT
# ======================================================================

validation["errors"] = errors

validation["validation_passed"] = (
    len(errors) == 0
)

# Timezone-aware UTC timestamp.
validation["validated_at"] = (
    datetime.now(timezone.utc)
    .isoformat()
)


# ======================================================================
# FINAL RESULT
# ======================================================================

if errors:

    print(
        "STEP 19 VALIDATION: FAILED"
    )

    for error in errors:

        print(
            " -",
            error
        )

else:

    print(
        "STEP 19 VALIDATION: PASSED"
    )

    print(
        "All available real data passed validation."
    )


# ======================================================================
# 11. SAVE STEP 19 REPORT
# ======================================================================

print("\n11. SAVING STEP 19 REPORT")
print("=" * 70)

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        validation,
        f,
        indent=4
    )

print("Saved:")
print(OUTPUT_FILE)


# ======================================================================
# FINAL
# ======================================================================

print("=" * 70)
print("SARGAWATCH STEP 19 COMPLETE")
print("=" * 70)

if errors:

    print(
        "SARGAWATCH_RESULT="
        "STEP19_VALIDATION_FAILED"
    )

else:

    print(
        "SARGAWATCH_RESULT="
        "STEP19_REAL_DATA_VALIDATION_PASSED"
    )