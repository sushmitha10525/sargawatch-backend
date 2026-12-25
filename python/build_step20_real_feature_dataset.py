import os
import json
import pandas as pd
import numpy as np
from datetime import datetime, timezone


# ==========================================================
# SARGAWATCH STEP 20
# FINAL REAL-DATA FEATURE DATASET
# ==========================================================

print("=" * 70)
print("SARGAWATCH STEP 20")
print("FINAL REAL-DATA FEATURE DATASET")
print("=" * 70)


# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

STEP18_FILE = os.path.join(
    BASE_DIR,
    "processed_data",
    "step18_currents_turbidity_values.csv"
)

STEP19_FILE = os.path.join(
    BASE_DIR,
    "processed_data",
    "step19_real_data_validation.json"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "processed_data",
    "step20_real_feature_dataset.csv"
)

STATUS_FILE = os.path.join(
    BASE_DIR,
    "processed_data",
    "step20_real_feature_dataset_status.json"
)


# ==========================================================
# 1. CHECK STEP 18
# ==========================================================

print("\n1. CHECKING STEP 18 OUTPUT")
print("=" * 70)

if not os.path.exists(STEP18_FILE):
    raise FileNotFoundError(
        f"Step 18 output not found:\n{STEP18_FILE}"
    )

print("Step 18 output found:")
print(STEP18_FILE)


# ==========================================================
# 2. CHECK STEP 19
# ==========================================================

print("\n2. CHECKING STEP 19 VALIDATION")
print("=" * 70)

if not os.path.exists(STEP19_FILE):
    raise FileNotFoundError(
        f"Step 19 validation report not found:\n{STEP19_FILE}"
    )

print("Step 19 validation report found:")
print(STEP19_FILE)

with open(
    STEP19_FILE,
    "r",
    encoding="utf-8"
) as f:
    validation = json.load(f)

validation_passed = bool(
    validation.get("validation_passed", False)
)

print(
    f"Step 19 validation_passed: "
    f"{validation_passed}"
)

if not validation_passed:
    raise RuntimeError(
        "STEP 20 STOPPED: Step 19 validation did not pass."
    )

print("PASS: Step 19 validation passed.")


# ==========================================================
# 3. LOAD STEP 18 DATA
# ==========================================================

print("\n3. LOADING STEP 18 DATA")
print("=" * 70)

df = pd.read_csv(STEP18_FILE)

print(f"Rows loaded: {len(df)}")

print("\nAvailable columns:")
print(list(df.columns))


# ==========================================================
# 4. BASIC VALIDATION
# ==========================================================

print("\n4. BASIC DATA VALIDATION")
print("=" * 70)

if len(df) != 75:
    raise ValueError(
        f"Expected 75 targets, but found {len(df)}."
    )

print("PASS: Exactly 75 target rows found.")


if "target_id" not in df.columns:
    raise ValueError(
        "Required column 'target_id' is missing."
    )

duplicate_targets = int(
    df["target_id"].duplicated().sum()
)

if duplicate_targets != 0:
    raise ValueError(
        f"Duplicate target IDs found: {duplicate_targets}"
    )

print("PASS: Target IDs are unique.")


# ==========================================================
# 5. SELECT REAL-DATA FEATURES
# ==========================================================

print("\n5. SELECTING REAL-DATA FEATURES")
print("=" * 70)

required_columns = [
    "target_id",
    "obis_id",
    "latitude",
    "longitude",
    "priority",
    "coverage_category",
    "satellite_requirement",

    # Chlorophyll
    "chlorophyll",
    "chlorophyll_distance_km",
    "chlorophyll_status",

    # SST
    "sst",
    "sst_distance_km",
    "sst_status",

    # Current
    "current_speed_step18",
    "current_distance_km_step18",
    "current_status_step18",

    # Turbidity / Kd_490
    "Kd_490_step18",
    "turbidity_distance_km_step18",
    "turbidity_status_step18",

    # Overall
    "step18_overall_status",

    # Safety
    "synthetic_data_created",
    "synthetic_data_created_step18",

    "extracted_at_step18"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        "Required columns are missing:\n"
        + "\n".join(missing_columns)
    )

features = df[required_columns].copy()

print(
    f"Selected feature columns: "
    f"{len(required_columns)}"
)


# ==========================================================
# 6. RENAME FEATURES FOR FINAL DATASET
# ==========================================================

print("\n6. STANDARDIZING FEATURE NAMES")
print("=" * 70)

features = features.rename(
    columns={
        "current_speed_step18": "current_speed",
        "current_distance_km_step18": "current_distance_km",
        "current_status_step18": "current_status",

        "Kd_490_step18": "Kd_490",
        "turbidity_distance_km_step18":
            "turbidity_distance_km",
        "turbidity_status_step18":
            "turbidity_status"
    }
)

print("Current feature:")
print("  current_speed")

print("Turbidity feature:")
print("  Kd_490")


# ==========================================================
# 7. CONVERT NUMERIC FEATURES
# ==========================================================

print("\n7. CONVERTING NUMERIC FEATURES")
print("=" * 70)

numeric_columns = [
    "latitude",
    "longitude",
    "priority",
    "chlorophyll",
    "chlorophyll_distance_km",
    "sst",
    "sst_distance_km",
    "current_speed",
    "current_distance_km",
    "Kd_490",
    "turbidity_distance_km"
]

for col in numeric_columns:

    features[col] = pd.to_numeric(
        features[col],
        errors="coerce"
    )

print("Numeric conversion complete.")


# ==========================================================
# 8. REAL-DATA VALIDATION
# ==========================================================

print("\n8. VALIDATING REAL ENVIRONMENTAL VALUES")
print("=" * 70)


# ----------------------------------------------------------
# CURRENT
# ----------------------------------------------------------

current = features["current_speed"]

valid_current = (
    current.notna()
    & np.isfinite(current)
    & (current >= 0)
)

invalid_current = int(
    (
        current.notna()
        & ~valid_current
    ).sum()
)

real_current = int(
    valid_current.sum()
)

missing_current = int(
    current.isna().sum()
)

print(f"Real current values: {real_current}")
print(f"Missing current values: {missing_current}")
print(f"Invalid current values: {invalid_current}")

if invalid_current > 0:
    raise ValueError(
        "Invalid current values detected."
    )

print("PASS: Current values are valid.")


# ----------------------------------------------------------
# KD490
# ----------------------------------------------------------

kd = features["Kd_490"]

valid_kd = (
    kd.notna()
    & np.isfinite(kd)
    & (kd > 0)
)

invalid_kd = int(
    (
        kd.notna()
        & ~valid_kd
    ).sum()
)

real_kd = int(
    valid_kd.sum()
)

missing_kd = int(
    kd.isna().sum()
)

print(f"Real Kd_490 values: {real_kd}")
print(f"Missing Kd_490 values: {missing_kd}")
print(f"Invalid Kd_490 values: {invalid_kd}")

if invalid_kd > 0:
    raise ValueError(
        "Invalid Kd_490 values detected."
    )

print("PASS: Kd_490 values are valid.")


# ==========================================================
# 9. CHECK DISTANCES
# ==========================================================

print("\n9. VALIDATING SPATIAL DISTANCES")
print("=" * 70)


# Current distance

current_distance = features[
    "current_distance_km"
]

invalid_current_distance = (
    current_distance.notna()
    & (
        (current_distance < 0)
        | (current_distance > 15)
    )
)

current_distance_errors = int(
    invalid_current_distance.sum()
)

print(
    "Current distances beyond 15 km:",
    current_distance_errors
)

if current_distance_errors > 0:
    raise ValueError(
        "Current observation beyond 15 km detected."
    )


# Turbidity distance

turbidity_distance = features[
    "turbidity_distance_km"
]

invalid_turbidity_distance = (
    turbidity_distance.notna()
    & (
        (turbidity_distance < 0)
        | (turbidity_distance > 15)
    )
)

turbidity_distance_errors = int(
    invalid_turbidity_distance.sum()
)

print(
    "Kd_490 distances beyond 15 km:",
    turbidity_distance_errors
)

if turbidity_distance_errors > 0:
    raise ValueError(
        "Kd_490 observation beyond 15 km detected."
    )

print("PASS: All available spatial matches are within 15 km.")


# ==========================================================
# 10. SYNTHETIC DATA SAFETY CHECK
# ==========================================================

print("\n10. SYNTHETIC DATA SAFETY CHECK")
print("=" * 70)

synthetic_columns = [
    "synthetic_data_created",
    "synthetic_data_created_step18"
]

synthetic_found = False

for col in synthetic_columns:

    values = (
        features[col]
        .astype(str)
        .str.lower()
        .str.strip()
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

    print(
        f"{col}: "
        f"{synthetic_count} synthetic records"
    )

    if synthetic_count > 0:
        synthetic_found = True


if synthetic_found:
    raise ValueError(
        "Synthetic data detected in Step 20."
    )

print("PASS: No synthetic data detected.")


# ==========================================================
# 11. CHECK REAL-DATA COVERAGE
# ==========================================================

print("\n11. REAL-DATA COVERAGE")
print("=" * 70)

print(
    f"Chlorophyll available: "
    f"{features['chlorophyll'].notna().sum()}/75"
)

print(
    f"SST available: "
    f"{features['sst'].notna().sum()}/75"
)

print(
    f"Current available: "
    f"{features['current_speed'].notna().sum()}/75"
)

print(
    f"Kd_490 available: "
    f"{features['Kd_490'].notna().sum()}/75"
)


# ==========================================================
# 12. CREATE AVAILABILITY FLAGS
# ==========================================================

print("\n12. CREATING REAL-DATA AVAILABILITY FLAGS")
print("=" * 70)

features["chlorophyll_available"] = (
    features["chlorophyll"].notna()
)

features["sst_available"] = (
    features["sst"].notna()
)

features["current_available"] = (
    features["current_speed"].notna()
)

features["Kd_490_available"] = (
    features["Kd_490"].notna()
)


# ==========================================================
# 13. CREATE FEATURE COMPLETENESS
# ==========================================================

print("\n13. CREATING FEATURE COMPLETENESS")
print("=" * 70)

availability_columns = [
    "chlorophyll_available",
    "sst_available",
    "current_available",
    "Kd_490_available"
]

features["real_feature_count"] = (
    features[availability_columns]
    .sum(axis=1)
    .astype(int)
)

features["real_feature_completeness"] = (
    features["real_feature_count"] / 4.0
)

print(
    "Feature completeness range:",
    f"{features['real_feature_completeness'].min():.2f}",
    "to",
    f"{features['real_feature_completeness'].max():.2f}"
)


# ==========================================================
# 14. REORDER FINAL COLUMNS
# ==========================================================

print("\n14. CREATING FINAL COLUMN ORDER")
print("=" * 70)

final_columns = [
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

    # Spatial distances
    "chlorophyll_distance_km",
    "sst_distance_km",
    "current_distance_km",
    "turbidity_distance_km",

    # Availability
    "chlorophyll_available",
    "sst_available",
    "current_available",
    "Kd_490_available",

    # Completeness
    "real_feature_count",
    "real_feature_completeness",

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
    "extracted_at_step18"
]

features = features[final_columns]


# ==========================================================
# 15. FINAL DATASET VALIDATION
# ==========================================================

print("\n15. FINAL DATASET VALIDATION")
print("=" * 70)

print(
    f"Final rows: {len(features)}"
)

print(
    f"Final columns: {len(features.columns)}"
)

if len(features) != 75:
    raise ValueError(
        "Final dataset does not contain 75 targets."
    )

if features["target_id"].duplicated().any():
    raise ValueError(
        "Duplicate target IDs in final dataset."
    )

if features["latitude"].isna().any():
    raise ValueError(
        "Missing latitude values detected."
    )

if features["longitude"].isna().any():
    raise ValueError(
        "Missing longitude values detected."
    )

print("PASS: Final dataset structure is valid.")


# ==========================================================
# 16. DISPLAY STATUS SUMMARY
# ==========================================================

print("\n16. FINAL STATUS SUMMARY")
print("=" * 70)

if "step18_overall_status" in features.columns:

    print(
        features[
            "step18_overall_status"
        ].value_counts()
    )


# ==========================================================
# 17. SAVE FINAL DATASET
# ==========================================================

print("\n17. SAVING STEP 20 DATASET")
print("=" * 70)

features.to_csv(
    OUTPUT_FILE,
    index=False
)

print("Saved:")
print(OUTPUT_FILE)


# ==========================================================
# 18. CREATE STEP 20 STATUS REPORT
# ==========================================================

print("\n18. CREATING STEP 20 STATUS")
print("=" * 70)

status = {
    "step": 20,
    "status": "PASSED",

    "input": {
        "step18_file": STEP18_FILE,
        "step19_validation_file": STEP19_FILE
    },

    "output": {
        "feature_dataset": OUTPUT_FILE,
        "status_file": STATUS_FILE
    },

    "rows": int(len(features)),
    "columns": int(len(features.columns)),

    "real_data": {
        "chlorophyll": int(
            features["chlorophyll"].notna().sum()
        ),
        "sst": int(
            features["sst"].notna().sum()
        ),
        "current_speed": int(
            features["current_speed"].notna().sum()
        ),
        "Kd_490": int(
            features["Kd_490"].notna().sum()
        )
    },

    "missing_data": {
        "chlorophyll": int(
            features["chlorophyll"].isna().sum()
        ),
        "sst": int(
            features["sst"].isna().sum()
        ),
        "current_speed": int(
            features["current_speed"].isna().sum()
        ),
        "Kd_490": int(
            features["Kd_490"].isna().sum()
        )
    },

    "synthetic_data": {
        "created": False,
        "synthetic_rows": 0
    },

    "spatial_validation": {
        "maximum_distance_km": 15.0,
        "current_distance_errors": current_distance_errors,
        "Kd_490_distance_errors": turbidity_distance_errors
    },

    "step19_validation_passed": True,

    "created_at": datetime.now(
        timezone.utc
    ).isoformat()
}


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


print("Saved:")
print(STATUS_FILE)


# ==========================================================
# 19. FINAL RESULT
# ==========================================================

print("\n" + "=" * 70)
print("SARGAWATCH STEP 20 COMPLETE")
print("=" * 70)

print(
    f"Total targets: {len(features)}"
)

print(
    f"Real chlorophyll: "
    f"{features['chlorophyll'].notna().sum()}"
)

print(
    f"Real SST: "
    f"{features['sst'].notna().sum()}"
)

print(
    f"Real current: "
    f"{features['current_speed'].notna().sum()}"
)

print(
    f"Real Kd_490: "
    f"{features['Kd_490'].notna().sum()}"
)

print("Synthetic data created: NO")

print("\nOutput:")
print(OUTPUT_FILE)

print("\nStatus:")
print(STATUS_FILE)

print("=" * 70)

print(
    "SARGAWATCH_RESULT="
    "STEP20_REAL_FEATURE_DATASET_COMPLETE"
)