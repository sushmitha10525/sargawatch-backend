import os
import sys
import json
import time
import pandas as pd
import numpy as np


# ==========================================================
# SARGAWATCH STEP 13
# ACQUIRE SATELLITE DATA FOR UNMATCHED OBIS LOCATIONS
# ==========================================================

print("=" * 70)
print("SARGAWATCH STEP 13")
print("ACQUIRING SATELLITE DATA FOR UNMATCHED OBIS LOCATIONS")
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

DATASET_DIR = os.path.join(
    BASE_DIR,
    "datasets"
)

COVERAGE_PLAN_FILE = os.path.join(
    PROCESSED_DIR,
    "obis_satellite_coverage_plan.csv"
)

REFERENCE_FILE = os.path.join(
    PROCESSED_DIR,
    "sargassum_reference_labels.csv"
)

OUTPUT_PLAN_FILE = os.path.join(
    PROCESSED_DIR,
    "step13_satellite_acquisition_targets.csv"
)

OUTPUT_STATUS_FILE = os.path.join(
    PROCESSED_DIR,
    "step13_acquisition_status.json"
)

OUTPUT_SUMMARY_FILE = os.path.join(
    PROCESSED_DIR,
    "step13_acquisition_summary.csv"
)


# ==========================================================
# SETTINGS
# ==========================================================

MATCH_RADIUS_KM = 15.0

# Existing SARGAWATCH satellite datasets
SATELLITE_DATASET_DIRS = [
    os.path.join(DATASET_DIR, "chlorophyll"),
    os.path.join(DATASET_DIR, "sst"),
    os.path.join(DATASET_DIR, "currents"),
    os.path.join(DATASET_DIR, "turbidity"),
]


# ==========================================================
# ERROR HANDLER
# ==========================================================

def stop_pipeline(
    result_code,
    message
):

    print()
    print("=" * 70)
    print("STEP 13 STOPPED")
    print("=" * 70)

    print()
    print(message)

    print()
    print(
        f"SARGAWATCH_RESULT={result_code}"
    )

    sys.exit(1)


# ==========================================================
# 1. CHECK COVERAGE PLAN
# ==========================================================

print()
print("=" * 70)
print("1. CHECKING COVERAGE PLAN")
print("=" * 70)

print()
print("Expected:")
print(COVERAGE_PLAN_FILE)

if not os.path.isfile(
    COVERAGE_PLAN_FILE
):

    stop_pipeline(
        "COVERAGE_PLAN_MISSING",
        "Step 12 coverage plan was not found."
    )

print()
print("Coverage plan found.")


# ==========================================================
# 2. LOAD COVERAGE PLAN
# ==========================================================

print()
print("=" * 70)
print("2. LOADING COVERAGE PLAN")
print("=" * 70)

plan = pd.read_csv(
    COVERAGE_PLAN_FILE
)

print()
print(
    "Coverage plan rows:",
    f"{len(plan):,}"
)

print(
    "Columns:",
    list(plan.columns)
)


# ==========================================================
# 3. CHECK REQUIRED COLUMNS
# ==========================================================

required_columns = [
    "obis_id",
    "latitude",
    "longitude",
    "nearest_distance_km",
    "inside_satellite_bounds",
    "coverage_category",
    "satellite_requirement"
]

missing_columns = [
    column
    for column in required_columns
    if column not in plan.columns
]

if missing_columns:

    stop_pipeline(
        "COVERAGE_PLAN_COLUMNS_MISSING",
        "Missing columns: "
        + str(missing_columns)
    )


# ==========================================================
# 4. CLEAN COORDINATES
# ==========================================================

print()
print("=" * 70)
print("4. CLEANING ACQUISITION TARGETS")
print("=" * 70)

for column in [
    "latitude",
    "longitude",
    "nearest_distance_km"
]:

    plan[column] = pd.to_numeric(
        plan[column],
        errors="coerce"
    )

before = len(plan)

plan = plan.dropna(
    subset=[
        "latitude",
        "longitude"
    ]
).copy()

print()
print(
    "Invalid coordinate rows removed:",
    before - len(plan)
)


# ==========================================================
# 5. SELECT UNMATCHED OBIS POINTS
# ==========================================================

print()
print("=" * 70)
print("5. SELECTING UNMATCHED OBIS POINTS")
print("=" * 70)

unmatched = plan[
    plan["nearest_distance_km"]
    > MATCH_RADIUS_KM
].copy()

print()
print(
    "Total OBIS points:",
    len(plan)
)

print(
    "Already matched:",
    len(plan) - len(unmatched)
)

print(
    "Additional acquisition targets:",
    len(unmatched)
)


# ==========================================================
# 6. CREATE SATELLITE ACQUISITION TARGETS
# ==========================================================

print()
print("=" * 70)
print("6. CREATING SATELLITE ACQUISITION TARGETS")
print("=" * 70)

targets = unmatched[
    [
        "obis_id",
        "latitude",
        "longitude",
        "nearest_distance_km",
        "inside_satellite_bounds",
        "coverage_category",
        "satellite_requirement"
    ]
].copy()

targets["target_id"] = np.arange(
    1,
    len(targets) + 1
)

targets["target_status"] = "PENDING"

targets["chlorophyll_required"] = True
targets["sst_required"] = True
targets["current_required"] = True
targets["turbidity_required"] = True

targets["match_radius_km"] = MATCH_RADIUS_KM


# ==========================================================
# 7. CLASSIFY ACQUISITION PRIORITY
# ==========================================================

def priority(row):

    distance = row[
        "nearest_distance_km"
    ]

    if distance <= 100:
        return "HIGH"

    if distance <= 500:
        return "MEDIUM"

    return "LOW"


targets[
    "acquisition_priority"
] = targets.apply(
    priority,
    axis=1
)


# ==========================================================
# 8. CREATE LOCATION WINDOWS
# ==========================================================

print()
print("=" * 70)
print("8. CREATING SATELLITE SEARCH WINDOWS")
print("=" * 70)

# Approximately 0.5 degree search window.
# This is a planning window only.
# It does NOT create artificial satellite data.

WINDOW_DEGREES = 0.5

targets[
    "min_latitude"
] = targets["latitude"] - WINDOW_DEGREES

targets[
    "max_latitude"
] = targets["latitude"] + WINDOW_DEGREES

targets[
    "min_longitude"
] = targets["longitude"] - WINDOW_DEGREES

targets[
    "max_longitude"
] = targets["longitude"] + WINDOW_DEGREES


# ==========================================================
# 9. CHECK EXISTING LOCAL SATELLITE DATA
# ==========================================================

print()
print("=" * 70)
print("9. CHECKING EXISTING SATELLITE DATA")
print("=" * 70)


def count_files(directory):

    if not os.path.isdir(directory):
        return 0

    count = 0

    for root, dirs, files in os.walk(
        directory
    ):

        for filename in files:

            count += 1

    return count


dataset_counts = {}

for directory in SATELLITE_DATASET_DIRS:

    count = count_files(
        directory
    )

    dataset_counts[
        os.path.basename(directory)
    ] = count

    print(
        f"{os.path.basename(directory):15s}: "
        f"{count:,} files"
    )


# ==========================================================
# 10. MARK ACQUISITION STATUS
# ==========================================================

print()
print("=" * 70)
print("10. ACQUISITION STATUS")
print("=" * 70)

targets[
    "existing_local_data_detected"
] = False

targets[
    "acquisition_status"
] = "REQUIRES_SATELLITE_ACQUISITION"

targets[
    "notes"
] = (
    "Target requires satellite observation acquisition "
    "and processing. No artificial data generated."
)


# ==========================================================
# 11. SAVE TARGET FILE
# ==========================================================

print()
print("=" * 70)
print("11. SAVING ACQUISITION TARGETS")
print("=" * 70)

targets = targets.sort_values(
    [
        "acquisition_priority",
        "nearest_distance_km"
    ],
    ascending=[
        True,
        True
    ]
)

targets.to_csv(
    OUTPUT_PLAN_FILE,
    index=False
)

print()
print("Saved:")
print(OUTPUT_PLAN_FILE)


# ==========================================================
# 12. CREATE SUMMARY
# ==========================================================

print()
print("=" * 70)
print("12. CREATING ACQUISITION SUMMARY")
print("=" * 70)

summary_rows = []

for priority_name in [
    "HIGH",
    "MEDIUM",
    "LOW"
]:

    subset = targets[
        targets[
            "acquisition_priority"
        ]
        == priority_name
    ]

    summary_rows.append(
        {
            "priority": priority_name,
            "target_count": len(subset),
            "minimum_distance_km":
                subset[
                    "nearest_distance_km"
                ].min()
                if len(subset)
                else np.nan,
            "maximum_distance_km":
                subset[
                    "nearest_distance_km"
                ].max()
                if len(subset)
                else np.nan
        }
    )


summary = pd.DataFrame(
    summary_rows
)

summary.to_csv(
    OUTPUT_SUMMARY_FILE,
    index=False
)

print()
print(summary.to_string(
    index=False
))

print()
print("Saved:")
print(OUTPUT_SUMMARY_FILE)


# ==========================================================
# 13. SAVE JSON STATUS
# ==========================================================

status = {
    "step": 13,
    "status": "ACQUISITION_TARGETS_CREATED",
    "total_obis_points": int(len(plan)),
    "already_matched_points": int(
        len(plan) - len(unmatched)
    ),
    "additional_targets": int(
        len(unmatched)
    ),
    "match_radius_km": MATCH_RADIUS_KM,
    "high_priority_targets": int(
        (
            targets[
                "acquisition_priority"
            ]
            == "HIGH"
        ).sum()
    ),
    "medium_priority_targets": int(
        (
            targets[
                "acquisition_priority"
            ]
            == "MEDIUM"
        ).sum()
    ),
    "low_priority_targets": int(
        (
            targets[
                "acquisition_priority"
            ]
            == "LOW"
        ).sum()
    ),
    "satellite_data_generated": False,
    "artificial_data_generated": False,
    "message":
        "Acquisition targets created. "
        "Actual satellite observations must be acquired "
        "before rebuilding ML features."
}

with open(
    OUTPUT_STATUS_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        status,
        file,
        indent=4
    )


# ==========================================================
# 14. FINAL SUMMARY
# ==========================================================

print()
print("=" * 70)
print("SARGAWATCH STEP 13 COMPLETE")
print("=" * 70)

print()
print(
    "Total OBIS points:",
    len(plan)
)

print(
    "Already matched:",
    len(plan) - len(unmatched)
)

print(
    "Additional satellite targets:",
    len(unmatched)
)

print()
print(
    "HIGH priority:",
    int(
        (
            targets[
                "acquisition_priority"
            ]
            == "HIGH"
        ).sum()
    )
)

print(
    "MEDIUM priority:",
    int(
        (
            targets[
                "acquisition_priority"
            ]
            == "MEDIUM"
        ).sum()
    )
)

print(
    "LOW priority:",
    int(
        (
            targets[
                "acquisition_priority"
            ]
            == "LOW"
        ).sum()
    )
)

print()
print("Output files:")

print(
    OUTPUT_PLAN_FILE
)

print(
    OUTPUT_SUMMARY_FILE
)

print(
    OUTPUT_STATUS_FILE
)

print()
print(
    "IMPORTANT:"
)

print(
    "No artificial satellite observations were generated."
)

print(
    "Actual satellite data acquisition is required "
    "for the unmatched OBIS locations."
)

print()
print(
    "SARGAWATCH_RESULT=SATELLITE_ACQUISITION_TARGETS_CREATED"
)

print("=" * 70)