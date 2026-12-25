import os
import sys
import json
import pandas as pd
import numpy as np


# ==========================================================
# SARGAWATCH STEP 14
# PREPARING ACTUAL SATELLITE DATA ACQUISITION
# ==========================================================

print("=" * 70)
print("SARGAWATCH STEP 14")
print("PREPARING ACTUAL SATELLITE DATA ACQUISITION")
print("=" * 70)


# ==========================================================
# PATH CONFIGURATION
# ==========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "processed_data"
)

TARGET_FILE = os.path.join(
    PROCESSED_DIR,
    "step13_satellite_acquisition_targets.csv"
)

OUTPUT_TARGET_FILE = os.path.join(
    PROCESSED_DIR,
    "step14_satellite_download_targets.csv"
)

OUTPUT_SUMMARY_FILE = os.path.join(
    PROCESSED_DIR,
    "step14_acquisition_summary.csv"
)

OUTPUT_STATUS_FILE = os.path.join(
    PROCESSED_DIR,
    "step14_acquisition_status.json"
)


# ==========================================================
# SETTINGS
# ==========================================================

PRIORITIES_TO_ACQUIRE = [
    "HIGH",
    "MEDIUM"
]

SEARCH_RADIUS_KM = 15.0


# ==========================================================
# ERROR HANDLER
# ==========================================================

def stop_pipeline(code, message):

    print()
    print("=" * 70)
    print("STEP 14 STOPPED")
    print("=" * 70)

    print()
    print(message)

    print()
    print(
        f"SARGAWATCH_RESULT={code}"
    )

    sys.exit(1)


# ==========================================================
# CREATE DIRECTORY
# ==========================================================

os.makedirs(
    PROCESSED_DIR,
    exist_ok=True
)


# ==========================================================
# 1. CHECK STEP 13 OUTPUT
# ==========================================================

print()
print("=" * 70)
print("1. CHECKING STEP 13 OUTPUT")
print("=" * 70)

print()
print("Expected:")
print(TARGET_FILE)

if not os.path.isfile(
    TARGET_FILE
):

    stop_pipeline(
        "STEP13_TARGETS_MISSING",
        "Step 13 acquisition target file was not found."
    )

print()
print("Step 13 target file found.")


# ==========================================================
# 2. LOAD TARGETS
# ==========================================================

print()
print("=" * 70)
print("2. LOADING SATELLITE ACQUISITION TARGETS")
print("=" * 70)

targets = pd.read_csv(
    TARGET_FILE
)

print()
print(
    "Total target rows:",
    f"{len(targets):,}"
)

print(
    "Columns:",
    list(targets.columns)
)


# ==========================================================
# 3. CHECK REQUIRED COLUMNS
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

    stop_pipeline(
        "TARGET_COLUMNS_MISSING",
        "Missing required columns: "
        + str(missing)
    )


# ==========================================================
# 4. CLEAN TARGET COORDINATES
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

before = len(
    targets
)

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
# 5. CLEAN PRIORITY
# ==========================================================

targets["acquisition_priority"] = (
    targets["acquisition_priority"]
    .astype(str)
    .str.upper()
    .str.strip()
)


# ==========================================================
# 6. SELECT HIGH + MEDIUM TARGETS
# ==========================================================

print()
print("=" * 70)
print("6. SELECTING ACQUISITION PRIORITIES")
print("=" * 70)

acquisition_targets = targets[
    targets[
        "acquisition_priority"
    ].isin(
        PRIORITIES_TO_ACQUIRE
    )
].copy()


print()
print(
    "HIGH + MEDIUM targets:",
    f"{len(acquisition_targets):,}"
)

print()
print("Priority distribution:")

print(
    acquisition_targets[
        "acquisition_priority"
    ].value_counts()
)


# ==========================================================
# 7. CREATE DATASET-SPECIFIC TARGETS
# ==========================================================

print()
print("=" * 70)
print("7. CREATING DATASET-SPECIFIC TARGETS")
print("=" * 70)

rows = []


for _, row in acquisition_targets.iterrows():

    obis_id = int(
        row["obis_id"]
    )

    latitude = float(
        row["latitude"]
    )

    longitude = float(
        row["longitude"]
    )

    priority = row[
        "acquisition_priority"
    ]

    rows.append({

        "obis_id": obis_id,

        "latitude": latitude,

        "longitude": longitude,

        "acquisition_priority": priority,

        "search_radius_km": SEARCH_RADIUS_KM,

        "chlorophyll_required": True,

        "sst_required": True,

        "current_required": True,

        "turbidity_required": True,

        "status": "PENDING"

    })


download_targets = pd.DataFrame(
    rows
)


# ==========================================================
# 8. REMOVE DUPLICATES
# ==========================================================

download_targets = (
    download_targets
    .drop_duplicates(
        subset=[
            "obis_id",
            "latitude",
            "longitude"
        ]
    )
    .reset_index(
        drop=True
    )
)


# ==========================================================
# 9. SAVE DOWNLOAD TARGETS
# ==========================================================

print()
print("=" * 70)
print("9. SAVING SATELLITE DOWNLOAD TARGETS")
print("=" * 70)

download_targets.to_csv(
    OUTPUT_TARGET_FILE,
    index=False
)

print()
print("Saved:")
print(
    OUTPUT_TARGET_FILE
)


# ==========================================================
# 10. CREATE SUMMARY
# ==========================================================

print()
print("=" * 70)
print("10. CREATING ACQUISITION SUMMARY")
print("=" * 70)

summary_rows = []


for priority in [
    "HIGH",
    "MEDIUM",
    "LOW"
]:

    count = int(
        (
            targets[
                "acquisition_priority"
            ]
            == priority
        ).sum()
    )

    summary_rows.append({

        "acquisition_priority": priority,

        "target_count": count,

        "satellite_datasets": (
            "chlorophyll, SST, currents, turbidity"
        ),

        "search_radius_km": (
            SEARCH_RADIUS_KM
        ),

        "status": (
            "READY_FOR_ACTUAL_ACQUISITION"
        )

    })


summary = pd.DataFrame(
    summary_rows
)


summary.to_csv(
    OUTPUT_SUMMARY_FILE,
    index=False
)


print()
print("Saved:")
print(
    OUTPUT_SUMMARY_FILE
)


# ==========================================================
# 11. CREATE STATUS JSON
# ==========================================================

high_count = int(
    (
        targets[
            "acquisition_priority"
        ]
        == "HIGH"
    ).sum()
)

medium_count = int(
    (
        targets[
            "acquisition_priority"
        ]
        == "MEDIUM"
    ).sum()
)

low_count = int(
    (
        targets[
            "acquisition_priority"
        ]
        == "LOW"
    ).sum()
)


status = {

    "step": 14,

    "step_name": (
        "ACTUAL_SATELLITE_ACQUISITION_PREPARATION"
    ),

    "total_step13_targets": int(
        len(targets)
    ),

    "high_priority_targets": high_count,

    "medium_priority_targets": medium_count,

    "low_priority_targets": low_count,

    "selected_for_acquisition": int(
        len(download_targets)
    ),

    "datasets_required": [

        "chlorophyll",

        "sst",

        "currents",

        "turbidity"

    ],

    "search_radius_km": (
        SEARCH_RADIUS_KM
    ),

    "synthetic_data_created": False,

    "status": (
        "READY_FOR_ACTUAL_ACQUISITION"
    )
}


with open(
    OUTPUT_STATUS_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        status,
        f,
        indent=4
    )


print()
print("Saved:")
print(
    OUTPUT_STATUS_FILE
)


# ==========================================================
# FINAL
# ==========================================================

print()
print("=" * 70)
print("SARGAWATCH STEP 14 COMPLETE")
print("=" * 70)

print()
print(
    "Total Step 13 targets:",
    f"{len(targets):,}"
)

print(
    "HIGH priority:",
    f"{high_count:,}"
)

print(
    "MEDIUM priority:",
    f"{medium_count:,}"
)

print(
    "LOW priority:",
    f"{low_count:,}"
)

print()
print(
    "Selected for actual acquisition:",
    f"{len(download_targets):,}"
)

print()
print("Required datasets:")
print(" - Chlorophyll")
print(" - SST")
print(" - Ocean currents")
print(" - Turbidity")

print()
print(
    "Synthetic observations created: NO"
)

print()
print(
    "SARGAWATCH_RESULT="
    "SATELLITE_ACQUISITION_PREPARED"
)

print("=" * 70)