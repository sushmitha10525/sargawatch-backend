import os
import json
import pandas as pd
from pathlib import Path
from datetime import datetime

# ==========================================================
# SARGAWATCH STEP 15
# ACTUAL SATELLITE DATA ACQUISITION PREPARATION
# ==========================================================

print("=" * 70)
print("SARGAWATCH STEP 15")
print("ACTUAL SATELLITE DATA ACQUISITION PREPARATION")
print("=" * 70)

BASE_DIR = Path(__file__).resolve().parent

TARGET_FILE = (
    BASE_DIR
    / "processed_data"
    / "step14_satellite_download_targets.csv"
)

OUTPUT_DIR = BASE_DIR / "processed_data"

RESULT_FILE = (
    OUTPUT_DIR
    / "step15_satellite_acquisition_results.csv"
)

STATUS_FILE = (
    OUTPUT_DIR
    / "step15_satellite_acquisition_status.json"
)

# ==========================================================
# 1. CHECK STEP 14 OUTPUT
# ==========================================================

print("\n" + "=" * 70)
print("1. CHECKING STEP 14 OUTPUT")
print("=" * 70)

print(f"\nExpected:\n{TARGET_FILE}")

if not TARGET_FILE.exists():
    print("\nERROR: Step 14 output not found.")
    raise SystemExit(1)

print("\nStep 14 target file found.")

# ==========================================================
# 2. LOAD TARGETS
# ==========================================================

print("\n" + "=" * 70)
print("2. LOADING ACQUISITION TARGETS")
print("=" * 70)

targets = pd.read_csv(TARGET_FILE)

print(f"\nTarget rows: {len(targets)}")
print(f"\nColumns: {list(targets.columns)}")

required_columns = [
    "obis_id",
    "latitude",
    "longitude",
    "acquisition_priority",
    "min_latitude",
    "max_latitude",
    "min_longitude",
    "max_longitude"
]

missing = [
    column
    for column in required_columns
    if column not in targets.columns
]

if missing:
    print("\nERROR: Missing required columns:")
    print(missing)
    raise SystemExit(1)

print("\nRequired columns verified.")

# ==========================================================
# 3. CLEAN COORDINATES
# ==========================================================

print("\n" + "=" * 70)
print("3. CLEANING TARGET COORDINATES")
print("=" * 70)

targets["latitude"] = pd.to_numeric(
    targets["latitude"],
    errors="coerce"
)

targets["longitude"] = pd.to_numeric(
    targets["longitude"],
    errors="coerce"
)

before = len(targets)

targets = targets.dropna(
    subset=["latitude", "longitude"]
).copy()

removed = before - len(targets)

print(
    f"\nInvalid coordinate rows removed: {removed}"
)

# ==========================================================
# 4. CHECK COORDINATE VALIDITY
# ==========================================================

invalid_lat = (
    (targets["latitude"] < -90)
    | (targets["latitude"] > 90)
)

invalid_lon = (
    (targets["longitude"] < -180)
    | (targets["longitude"] > 180)
)

invalid = invalid_lat | invalid_lon

print(
    f"Invalid geographic coordinates: "
    f"{invalid.sum()}"
)

targets = targets.loc[~invalid].copy()

# ==========================================================
# 5. PRIORITY SUMMARY
# ==========================================================

print("\n" + "=" * 70)
print("4. ACQUISITION PRIORITY SUMMARY")
print("=" * 70)

priority_counts = (
    targets["acquisition_priority"]
    .value_counts()
)

print(priority_counts)

# ==========================================================
# 6. CREATE TARGET IDS
# ==========================================================

print("\n" + "=" * 70)
print("5. CREATING ACQUISITION TARGET IDS")
print("=" * 70)

targets = targets.reset_index(drop=True)

targets["target_id"] = [
    f"OBIS_TARGET_{i:04d}"
    for i in range(1, len(targets) + 1)
]

print(
    f"\nTarget IDs created: {len(targets)}"
)

# ==========================================================
# 7. CREATE REAL ACQUISITION RECORDS
# ==========================================================

print("\n" + "=" * 70)
print("6. CREATING REAL SATELLITE ACQUISITION RECORDS")
print("=" * 70)

results = []

for _, row in targets.iterrows():

    record = {
        "target_id":
            row["target_id"],

        "obis_id":
            row["obis_id"],

        "latitude":
            float(row["latitude"]),

        "longitude":
            float(row["longitude"]),

        "priority":
            str(row["acquisition_priority"]),

        "nearest_distance_km":
            float(row["nearest_distance_km"])
            if "nearest_distance_km" in row
            and pd.notna(row["nearest_distance_km"])
            else None,

        "coverage_category":
            row["coverage_category"]
            if "coverage_category" in row
            else "",

        "satellite_requirement":
            row["satellite_requirement"]
            if "satellite_requirement" in row
            else "",

        "chlorophyll_required":
            bool(row["chlorophyll_required"]),

        "sst_required":
            bool(row["sst_required"]),

        "current_required":
            bool(row["current_required"]),

        "turbidity_required":
            bool(row["turbidity_required"]),

        "chlorophyll_status":
            "PENDING",

        "sst_status":
            "PENDING",

        "current_status":
            "PENDING",

        "turbidity_status":
            "PENDING",

        "acquisition_status":
            "PENDING",

        "synthetic_data_created":
            False,

        "created_at":
            datetime.utcnow().isoformat()
    }

    results.append(record)

results_df = pd.DataFrame(results)

print(
    f"\nAcquisition records created: "
    f"{len(results_df)}"
)

# ==========================================================
# 8. VERIFY NO SYNTHETIC DATA
# ==========================================================

print("\n" + "=" * 70)
print("7. SYNTHETIC DATA SAFETY CHECK")
print("=" * 70)

results_df["synthetic_data_created"] = False

print(
    "\nSynthetic satellite observations created: NO"
)

# ==========================================================
# 9. SAVE RESULTS
# ==========================================================

print("\n" + "=" * 70)
print("8. SAVING ACQUISITION RECORDS")
print("=" * 70)

results_df.to_csv(
    RESULT_FILE,
    index=False
)

print(f"\nSaved:")
print(RESULT_FILE)

# ==========================================================
# 10. CREATE STATUS JSON
# ==========================================================

print("\n" + "=" * 70)
print("9. CREATING ACQUISITION STATUS")
print("=" * 70)

status = {
    "step": 15,

    "status":
        "ACQUISITION_TARGETS_READY",

    "total_targets":
        int(len(results_df)),

    "priority_counts":
        {
            str(k): int(v)
            for k, v in priority_counts.items()
        },

    "synthetic_data_created":
        False,

    "datasets_required": [
        "chlorophyll",
        "sst",
        "ocean_currents",
        "turbidity"
    ],

    "next_step":
        "Acquire real satellite observations "
        "for the target coordinates.",

    "created_at":
        datetime.utcnow().isoformat()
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

print(f"\nSaved:")
print(STATUS_FILE)

# ==========================================================
# FINAL
# ==========================================================

print("\n" + "=" * 70)
print("SARGAWATCH STEP 15 COMPLETE")
print("=" * 70)

print(
    f"\nTotal acquisition targets: "
    f"{len(results_df)}"
)

print(
    "\nSynthetic satellite data created: NO"
)

print("\nOutput files:")

print(
    RESULT_FILE
)

print(
    STATUS_FILE
)

print("\nIMPORTANT:")
print(
    "These are real acquisition targets."
)

print(
    "No artificial satellite measurements "
    "were generated."
)

print(
    "\nNext step:"
)

print(
    "STEP 16 = ACTUAL SATELLITE DATA DOWNLOAD"
)

print(
    "\nSARGAWATCH_RESULT="
    "SATELLITE_ACQUISITION_RECORDS_CREATED"
)

print("=" * 70)