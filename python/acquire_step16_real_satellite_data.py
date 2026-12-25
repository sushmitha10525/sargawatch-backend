import json
import math
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ==========================================================
# SARGAWATCH STEP 16
# REAL SATELLITE DATA ACQUISITION / MATCHING
# ==========================================================

print("=" * 70)
print("SARGAWATCH STEP 16")
print("REAL SATELLITE DATA ACQUISITION / MATCHING")
print("=" * 70)


BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "processed_data"
    / "step15_satellite_acquisition_results.csv"
)

OUTPUT_DIR = BASE_DIR / "processed_data"

OUTPUT_FILE = (
    OUTPUT_DIR
    / "step16_real_satellite_acquisition_results.csv"
)

STATUS_FILE = (
    OUTPUT_DIR
    / "step16_real_satellite_acquisition_status.json"
)


# ==========================================================
# HELPER
# ==========================================================

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def count_files(directory):
    if not directory.exists():
        return 0

    return sum(
        1
        for p in directory.rglob("*")
        if p.is_file()
    )


# ==========================================================
# 1. CHECK STEP 15
# ==========================================================

print("\n" + "=" * 70)
print("1. CHECKING STEP 15 OUTPUT")
print("=" * 70)

print(f"\nExpected:")
print(INPUT_FILE)

if not INPUT_FILE.exists():

    print("\nERROR: Step 15 output not found.")

    raise SystemExit(1)

print("\nStep 15 output found.")


# ==========================================================
# 2. LOAD TARGETS
# ==========================================================

print("\n" + "=" * 70)
print("2. LOADING ACQUISITION TARGETS")
print("=" * 70)

targets = pd.read_csv(INPUT_FILE)

print(
    f"\nAcquisition targets: {len(targets)}"
)

required_columns = [
    "target_id",
    "obis_id",
    "latitude",
    "longitude",
    "priority",
    "chlorophyll_required",
    "sst_required",
    "current_required",
    "turbidity_required"
]

missing = [
    c for c in required_columns
    if c not in targets.columns
]

if missing:

    print("\nERROR: Missing columns:")
    print(missing)

    print("\nAvailable columns:")
    print(list(targets.columns))

    raise SystemExit(1)

print("\nRequired columns verified.")


# ==========================================================
# 3. CLEAN TARGETS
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
    f"\nInvalid rows removed: {removed}"
)


# ==========================================================
# 4. CHECK REAL DATA DIRECTORIES
# ==========================================================

print("\n" + "=" * 70)
print("4. CHECKING REAL SATELLITE DATA")
print("=" * 70)

dataset_dirs = {

    "chlorophyll":
        BASE_DIR / "datasets" / "chlorophyll",

    "sst":
        BASE_DIR / "datasets" / "sst",

    "currents":
        BASE_DIR / "datasets" / "currents",

    "turbidity":
        BASE_DIR / "datasets" / "turbidity"
}


dataset_counts = {}

for name, directory in dataset_dirs.items():

    count = count_files(directory)

    dataset_counts[name] = count

    print(
        f"{name:<15}: {count} files"
    )


# ==========================================================
# 5. FIND PROCESSED CSV FILES
# ==========================================================

print("\n" + "=" * 70)
print("5. CHECKING PROCESSED DATA")
print("=" * 70)


processed_files = {

    "chlorophyll":
        OUTPUT_DIR / "chlorophyll_clean.csv",

    "sst":
        BASE_DIR / "datasets" / "sst" / "sst_clean.csv",

    "currents":
        OUTPUT_DIR / "currents_clean.csv",

    "turbidity":
        OUTPUT_DIR / "turbidity_clean.csv"
}


for name, path in processed_files.items():

    if path.exists():

        print(
            f"{name:<15}: FOUND"
        )

        print(
            f"                  {path}"
        )

    else:

        print(
            f"{name:<15}: NOT FOUND"
        )


# ==========================================================
# 6. LOAD AVAILABLE PROCESSED DATA
# ==========================================================

print("\n" + "=" * 70)
print("6. LOADING AVAILABLE REAL DATA")
print("=" * 70)


loaded_data = {}


for name, path in processed_files.items():

    if not path.exists():
        continue

    try:

        df = pd.read_csv(path)

        loaded_data[name] = df

        print(
            f"{name:<15}: "
            f"{len(df):,} rows"
        )

        print(
            f"                  "
            f"columns = {list(df.columns)}"
        )

    except Exception as e:

        print(
            f"{name:<15}: ERROR loading"
        )

        print(
            f"                  {e}"
        )


# ==========================================================
# 7. DO NOT INVENT DATA
# ==========================================================

print("\n" + "=" * 70)
print("7. REAL-DATA SAFETY CHECK")
print("=" * 70)

print(
    "\nNo synthetic measurements will be generated."
)

print(
    "Only values actually present in the existing "
    "satellite datasets will be used."
)


# ==========================================================
# 8. CREATE ACQUISITION RESULT TABLE
# ==========================================================

print("\n" + "=" * 70)
print("8. CREATING REAL ACQUISITION STATUS")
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
            row["priority"],

        "chlorophyll_status":
            "REAL_DATA_AVAILABLE"
            if "chlorophyll" in loaded_data
            else "DATASET_NOT_AVAILABLE",

        "sst_status":
            "REAL_DATA_AVAILABLE"
            if "sst" in loaded_data
            else "DATASET_NOT_AVAILABLE",

        "current_status":
            "REAL_DATA_AVAILABLE"
            if "currents" in loaded_data
            else "DATASET_NOT_AVAILABLE",

        "turbidity_status":
            "REAL_DATA_AVAILABLE"
            if "turbidity" in loaded_data
            else "DATASET_NOT_AVAILABLE",

        "synthetic_data_created":
            False,

        "acquisition_status":
            "REAL_DATA_SOURCE_CHECKED",

        "checked_at":
            utc_now()
    }

    results.append(record)


results_df = pd.DataFrame(results)


# ==========================================================
# 9. SAVE RESULT
# ==========================================================

print("\n" + "=" * 70)
print("9. SAVING STEP 16 RESULTS")
print("=" * 70)


results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nSaved:")
print(OUTPUT_FILE)


# ==========================================================
# 10. SUMMARY
# ==========================================================

print("\n" + "=" * 70)
print("10. ACQUISITION SUMMARY")
print("=" * 70)


for column in [
    "chlorophyll_status",
    "sst_status",
    "current_status",
    "turbidity_status"
]:

    print(f"\n{column}:")

    print(
        results_df[column]
        .value_counts()
        .to_string()
    )


# ==========================================================
# 11. STATUS JSON
# ==========================================================

status = {

    "step": 16,

    "status":
        "REAL_DATA_SOURCE_CHECK_COMPLETE",

    "total_targets":
        int(len(results_df)),

    "datasets":

        {
            name:
                {
                    "directory_files":
                        int(dataset_counts[name]),

                    "processed_file_loaded":
                        name in loaded_data
                }

            for name in dataset_dirs
        },

    "synthetic_data_created":
        False,

    "next_step":
        "Perform spatial extraction from real satellite "
        "datasets for each target coordinate.",

    "created_at":
        utc_now()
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


print("\nSaved:")
print(STATUS_FILE)


# ==========================================================
# FINAL
# ==========================================================

print("\n" + "=" * 70)
print("SARGAWATCH STEP 16 COMPLETE")
print("=" * 70)

print(
    f"\nTotal targets checked: "
    f"{len(results_df)}"
)

print(
    "\nSynthetic satellite data created: NO"
)

print(
    "\nIMPORTANT:"
)

print(
    "Step 16 checks the REAL datasets currently "
    "available on disk."
)

print(
    "It does not create artificial satellite values."
)

print(
    "\nNext:"
)

print(
    "STEP 17 = SPATIAL EXTRACTION OF REAL "
    "SATELLITE VALUES"
)

print(
    "\nSARGAWATCH_RESULT="
    "REAL_DATA_SOURCE_CHECK_COMPLETE"
)

print("=" * 70)