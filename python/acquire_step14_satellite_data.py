import os
import sys
import json
import pandas as pd


# ==========================================================
# SARGAWATCH STEP 14
# SATELLITE ACQUISITION TARGET PREPARATION
# ==========================================================

print("=" * 70)
print("SARGAWATCH STEP 14")
print("PREPARING ACTUAL SATELLITE DATA ACQUISITION")
print("=" * 70)


# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "processed_data"
)

INPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "step13_satellite_acquisition_targets.csv"
)

OUTPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "step14_satellite_download_targets.csv"
)

SUMMARY_FILE = os.path.join(
    PROCESSED_DIR,
    "step14_acquisition_summary.csv"
)

STATUS_FILE = os.path.join(
    PROCESSED_DIR,
    "step14_acquisition_status.json"
)


# ==========================================================
# 1. CHECK INPUT
# ==========================================================

print()
print("=" * 70)
print("1. CHECKING STEP 13 OUTPUT")
print("=" * 70)

print()
print("Expected:")
print(INPUT_FILE)

if not os.path.isfile(INPUT_FILE):

    print()
    print("ERROR: Step 13 file not found.")
    print()
    print(
        "SARGAWATCH_RESULT=STEP13_TARGETS_MISSING"
    )

    sys.exit(1)

print()
print("Step 13 target file found.")


# ==========================================================
# 2. LOAD FILE
# ==========================================================

print()
print("=" * 70)
print("2. LOADING SATELLITE ACQUISITION TARGETS")
print("=" * 70)

targets = pd.read_csv(
    INPUT_FILE
)

print()
print(
    "Total target rows:",
    f"{len(targets):,}"
)

print()
print(
    "Columns:",
    list(targets.columns)
)


# ==========================================================
# 3. VERIFY ACTUAL COLUMN NAMES
# ==========================================================

required_columns = [
    "obis_id",
    "latitude",
    "longitude",
    "acquisition_priority"
]

missing = [
    column
    for column in required_columns
    if column not in targets.columns
]

if missing:

    print()
    print("=" * 70)
    print("STEP 14 STOPPED")
    print("=" * 70)

    print()
    print(
        "Missing required columns:",
        missing
    )

    print()
    print(
        "Actual columns found:"
    )

    print(
        list(targets.columns)
    )

    print()
    print(
        "SARGAWATCH_RESULT=TARGET_COLUMNS_MISSING"
    )

    sys.exit(1)


print()
print(
    "Required columns verified."
)


# ==========================================================
# 4. CLEAN DATA
# ==========================================================

print()
print("=" * 70)
print("4. CLEANING ACQUISITION TARGETS")
print("=" * 70)

targets["latitude"] = pd.to_numeric(
    targets["latitude"],
    errors="coerce"
)

targets["longitude"] = pd.to_numeric(
    targets["longitude"],
    errors="coerce"
)

targets["acquisition_priority"] = (
    targets["acquisition_priority"]
    .astype(str)
    .str.upper()
    .str.strip()
)

before = len(targets)

targets = targets.dropna(
    subset=[
        "latitude",
        "longitude"
    ]
).copy()

print(
    "Invalid coordinate rows removed:",
    before - len(targets)
)


# ==========================================================
# 5. PRIORITY SUMMARY
# ==========================================================

print()
print("=" * 70)
print("5. ACQUISITION PRIORITY SUMMARY")
print("=" * 70)

priority_counts = (
    targets[
        "acquisition_priority"
    ]
    .value_counts()
)

print()
print(priority_counts)


high = int(
    (
        targets[
            "acquisition_priority"
        ] == "HIGH"
    ).sum()
)

medium = int(
    (
        targets[
            "acquisition_priority"
        ] == "MEDIUM"
    ).sum()
)

low = int(
    (
        targets[
            "acquisition_priority"
        ] == "LOW"
    ).sum()
)


# ==========================================================
# 6. SELECT HIGH + MEDIUM
# ==========================================================

print()
print("=" * 70)
print("6. SELECTING ACTUAL ACQUISITION TARGETS")
print("=" * 70)

acquisition_targets = targets[
    targets[
        "acquisition_priority"
    ].isin([
        "HIGH",
        "MEDIUM"
    ])
].copy()


print()
print(
    "HIGH targets:",
    high
)

print(
    "MEDIUM targets:",
    medium
)

print(
    "LOW targets:",
    low
)

print()
print(
    "Selected for acquisition:",
    len(acquisition_targets)
)


# ==========================================================
# 7. CREATE DOWNLOAD TARGET FILE
# ==========================================================

print()
print("=" * 70)
print("7. CREATING SATELLITE DOWNLOAD TARGETS")
print("=" * 70)

download_targets = acquisition_targets[
    [
        "obis_id",
        "latitude",
        "longitude",
        "acquisition_priority",
        "nearest_distance_km",
        "inside_satellite_bounds",
        "coverage_category",
        "satellite_requirement",
        "chlorophyll_required",
        "sst_required",
        "current_required",
        "turbidity_required",
        "min_latitude",
        "max_latitude",
        "min_longitude",
        "max_longitude"
    ]
].copy()


download_targets[
    "acquisition_status"
] = "PENDING"


download_targets[
    "synthetic_data"
] = False


download_targets.to_csv(
    OUTPUT_FILE,
    index=False
)


print()
print("Saved:")
print(OUTPUT_FILE)


# ==========================================================
# 8. CREATE SUMMARY
# ==========================================================

print()
print("=" * 70)
print("8. CREATING ACQUISITION SUMMARY")
print("=" * 70)

summary = pd.DataFrame({

    "priority": [
        "HIGH",
        "MEDIUM",
        "LOW"
    ],

    "target_count": [
        high,
        medium,
        low
    ],

    "status": [
        "READY_FOR_ACTUAL_ACQUISITION",
        "READY_FOR_ACTUAL_ACQUISITION",
        "LOW_PRIORITY"
    ]

})


summary.to_csv(
    SUMMARY_FILE,
    index=False
)


print()
print("Saved:")
print(SUMMARY_FILE)


# ==========================================================
# 9. STATUS JSON
# ==========================================================

status = {

    "step": 14,

    "total_obis_targets": int(
        len(targets)
    ),

    "high_priority": high,

    "medium_priority": medium,

    "low_priority": low,

    "selected_for_acquisition": int(
        len(acquisition_targets)
    ),

    "datasets": [
        "chlorophyll",
        "sst",
        "currents",
        "turbidity"
    ],

    "synthetic_data_created": False,

    "status": "READY_FOR_ACTUAL_ACQUISITION"

}


with open(
    STATUS_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        status,
        file,
        indent=4
    )


print()
print("Saved:")
print(STATUS_FILE)


# ==========================================================
# FINAL
# ==========================================================

print()
print("=" * 70)
print("SARGAWATCH STEP 14 COMPLETE")
print("=" * 70)

print()
print(
    "Total OBIS targets:",
    len(targets)
)

print(
    "HIGH:",
    high
)

print(
    "MEDIUM:",
    medium
)

print(
    "LOW:",
    low
)

print(
    "Selected for acquisition:",
    len(acquisition_targets)
)

print()
print(
    "Synthetic satellite data created: NO"
)

print()
print(
    "SARGAWATCH_RESULT="
    "SATELLITE_ACQUISITION_PREPARED"
)

print("=" * 70)