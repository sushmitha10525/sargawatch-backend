import os
import json
import math
import pandas as pd
import numpy as np
from datetime import datetime, timezone

# ============================================================
# SARGAWATCH STEP 17
# SPATIAL EXTRACTION OF REAL SATELLITE VALUES
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.path.join(BASE_DIR, "processed_data")
SST_DIR = os.path.join(BASE_DIR, "datasets", "sst")

STEP16_FILE = os.path.join(
    PROCESSED_DIR,
    "step16_real_satellite_acquisition_results.csv"
)

STEP15_FILE = os.path.join(
    PROCESSED_DIR,
    "step15_satellite_acquisition_results.csv"
)

CHL_FILE = os.path.join(
    PROCESSED_DIR,
    "chlorophyll_clean.csv"
)

SST_FILE = os.path.join(
    SST_DIR,
    "sst_clean.csv"
)

OUTPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "step17_real_satellite_values.csv"
)

STATUS_FILE = os.path.join(
    PROCESSED_DIR,
    "step17_real_satellite_extraction_status.json"
)

MATCH_RADIUS_KM = 15.0


# ============================================================
# HELPERS
# ============================================================

def banner(text):
    print("=" * 70)
    print(text)
    print("=" * 70)


def haversine_km(lat1, lon1, lat2, lon2):
    """
    Great-circle distance between two geographic coordinates.
    """
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2.0) ** 2
    )

    a = np.clip(a, 0, 1)

    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def nearest_value(target_lat, target_lon, data_lat, data_lon, values):
    """
    Find nearest real satellite observation.
    Returns:
        value,
        distance_km
    """

    distances = haversine_km(
        target_lat,
        target_lon,
        data_lat,
        data_lon
    )

    idx = np.nanargmin(distances)

    distance = float(distances[idx])
    value = values.iloc[idx]

    if pd.isna(value):
        return np.nan, distance

    return float(value), distance


def clean_coordinates(df):
    df = df.copy()

    df["latitude"] = pd.to_numeric(
        df["latitude"],
        errors="coerce"
    )

    df["longitude"] = pd.to_numeric(
        df["longitude"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["latitude", "longitude"]
    )

    df = df[
        (df["latitude"] >= -90)
        & (df["latitude"] <= 90)
        & (df["longitude"] >= -180)
        & (df["longitude"] <= 180)
    ]

    return df


# ============================================================
# START
# ============================================================

banner("SARGAWATCH STEP 17")
print("SPATIAL EXTRACTION OF REAL SATELLITE VALUES")
print("=" * 70)


# ============================================================
# 1. CHECK INPUT FILES
# ============================================================

print()
banner("1. CHECKING INPUT FILES")

files = {
    "Step 16 results": STEP16_FILE,
    "Step 15 results": STEP15_FILE,
    "Chlorophyll": CHL_FILE,
    "SST": SST_FILE
}

for name, path in files.items():

    print()
    print(f"{name}:")
    print(path)

    if os.path.exists(path):
        print("FOUND")
    else:
        print("NOT FOUND")

        if name in [
            "Step 16 results",
            "Step 15 results",
            "Chlorophyll",
            "SST"
        ]:
            print()
            print("ERROR: Required file missing.")
            print("SARGAWATCH_RESULT=INPUT_FILE_MISSING")
            raise SystemExit(1)


# ============================================================
# 2. LOAD STEP 16
# ============================================================

print()
banner("2. LOADING STEP 16 ACQUISITION RESULTS")

step16 = pd.read_csv(STEP16_FILE)

print(f"Step 16 rows: {len(step16):,}")
print("Columns:")
print(list(step16.columns))


# ============================================================
# 3. LOAD STEP 15
# ============================================================

print()
banner("3. LOADING STEP 15 ACQUISITION METADATA")

step15 = pd.read_csv(STEP15_FILE)

print(f"Step 15 rows: {len(step15):,}")
print("Columns:")
print(list(step15.columns))


# ============================================================
# 4. CHECK REQUIRED COLUMNS
# ============================================================

print()
banner("4. CHECKING REQUIRED COLUMNS")

step16_required = [
    "target_id",
    "obis_id",
    "latitude",
    "longitude"
]

step15_required = [
    "target_id",
    "nearest_distance_km",
    "coverage_category",
    "satellite_requirement",
    "priority"
]

missing_step16 = [
    c for c in step16_required
    if c not in step16.columns
]

missing_step15 = [
    c for c in step15_required
    if c not in step15.columns
]

if missing_step16:
    print()
    print("ERROR: Step 16 missing:")
    print(missing_step16)

    print()
    print("SARGAWATCH_RESULT=STEP16_COLUMNS_MISSING")
    raise SystemExit(1)

if missing_step15:
    print()
    print("ERROR: Step 15 missing:")
    print(missing_step15)

    print()
    print("SARGAWATCH_RESULT=STEP15_COLUMNS_MISSING")
    raise SystemExit(1)

print("Required columns verified.")


# ============================================================
# 5. MERGE STEP 16 + STEP 15
# ============================================================

print()
banner("5. MERGING STEP 16 WITH STEP 15 METADATA")

# Remove duplicate metadata columns before merge
metadata_columns = [
    "target_id",
    "nearest_distance_km",
    "coverage_category",
    "satellite_requirement",
    "priority"
]

step15_metadata = step15[
    metadata_columns
].drop_duplicates(
    subset=["target_id"]
)

results = step16.merge(
    step15_metadata,
    on="target_id",
    how="left"
)

print(f"Merged rows: {len(results):,}")


# ============================================================
# 6. VERIFY MERGE
# ============================================================

print()
banner("6. VERIFYING MERGED TARGETS")

missing_metadata = results[
    results["nearest_distance_km"].isna()
]

print(
    "Targets missing distance metadata:",
    len(missing_metadata)
)

print(
    "Targets missing coverage category:",
    results["coverage_category"].isna().sum()
)

if len(missing_metadata) > 0:

    print()
    print(
        "WARNING: Some Step 15 metadata could not be matched."
    )

    print(
        missing_metadata[
            ["target_id", "obis_id"]
        ].head(20).to_string(index=False)
    )


# ============================================================
# 7. CLEAN TARGET COORDINATES
# ============================================================

print()
banner("7. CLEANING TARGET COORDINATES")

before = len(results)

results = clean_coordinates(results)

after = len(results)

print(
    f"Invalid coordinate rows removed: {before - after}"
)


# ============================================================
# 8. LOAD CHLOROPHYLL
# ============================================================

print()
banner("8. LOADING REAL CHLOROPHYLL DATA")

chlorophyll = pd.read_csv(CHL_FILE)

print(
    f"Chlorophyll rows: {len(chlorophyll):,}"
)

print(
    "Columns:",
    list(chlorophyll.columns)
)

required_chl = [
    "latitude",
    "longitude",
    "chlorophyll"
]

missing = [
    c for c in required_chl
    if c not in chlorophyll.columns
]

if missing:

    print()
    print("ERROR: Chlorophyll missing:")
    print(missing)

    print(
        "SARGAWATCH_RESULT=CHLOROPHYLL_COLUMNS_MISSING"
    )

    raise SystemExit(1)

chlorophyll = clean_coordinates(chlorophyll)

chlorophyll = chlorophyll.dropna(
    subset=["chlorophyll"]
)

print(
    f"Valid chlorophyll points: {len(chlorophyll):,}"
)


# ============================================================
# 9. LOAD SST
# ============================================================

print()
banner("9. LOADING REAL SST DATA")

sst = pd.read_csv(SST_FILE)

print(
    f"SST rows: {len(sst):,}"
)

print(
    "Columns:",
    list(sst.columns)
)

required_sst = [
    "latitude",
    "longitude",
    "sst"
]

missing = [
    c for c in required_sst
    if c not in sst.columns
]

if missing:

    print()
    print("ERROR: SST missing:")
    print(missing)

    print(
        "SARGAWATCH_RESULT=SST_COLUMNS_MISSING"
    )

    raise SystemExit(1)

sst = clean_coordinates(sst)

sst = sst.dropna(
    subset=["sst"]
)

print(
    f"Valid SST points: {len(sst):,}"
)


# ============================================================
# 10. PREPARE ARRAYS
# ============================================================

print()
banner("10. PREPARING SPATIAL SEARCH DATA")

chl_lat = chlorophyll["latitude"].to_numpy()
chl_lon = chlorophyll["longitude"].to_numpy()
chl_values = chlorophyll["chlorophyll"]

sst_lat = sst["latitude"].to_numpy()
sst_lon = sst["longitude"].to_numpy()
sst_values = sst["sst"]

print(
    f"Chlorophyll spatial points: {len(chlorophyll):,}"
)

print(
    f"SST spatial points: {len(sst):,}"
)


# ============================================================
# 11. SPATIAL EXTRACTION
# ============================================================

print()
banner("11. EXTRACTING REAL SATELLITE VALUES")

print(
    f"Maximum accepted spatial distance: "
    f"{MATCH_RADIUS_KM:.2f} km"
)

extracted_rows = []

total = len(results)

for counter, (_, row) in enumerate(
    results.iterrows(),
    start=1
):

    target_id = row["target_id"]
    obis_id = row["obis_id"]

    target_lat = float(row["latitude"])
    target_lon = float(row["longitude"])

    # --------------------------------------------------------
    # Chlorophyll
    # --------------------------------------------------------

    chl_value, chl_distance = nearest_value(
        target_lat,
        target_lon,
        chl_lat,
        chl_lon,
        chl_values
    )

    if (
        not np.isnan(chl_value)
        and chl_distance <= MATCH_RADIUS_KM
    ):
        chl_status = "REAL_VALUE_EXTRACTED"
    else:
        chl_value = np.nan
        chl_status = "NO_REAL_VALUE_WITHIN_RADIUS"

    # --------------------------------------------------------
    # SST
    # --------------------------------------------------------

    sst_value, sst_distance = nearest_value(
        target_lat,
        target_lon,
        sst_lat,
        sst_lon,
        sst_values
    )

    if (
        not np.isnan(sst_value)
        and sst_distance <= MATCH_RADIUS_KM
    ):
        sst_status = "REAL_VALUE_EXTRACTED"
    else:
        sst_value = np.nan
        sst_status = "NO_REAL_VALUE_WITHIN_RADIUS"

    # --------------------------------------------------------
    # Currents
    # --------------------------------------------------------

    current_value = np.nan

    current_status = (
        "DATASET_NOT_AVAILABLE"
    )

    current_distance = np.nan

    # --------------------------------------------------------
    # Turbidity
    # --------------------------------------------------------

    turbidity_value = np.nan

    turbidity_status = (
        "DATASET_NOT_AVAILABLE"
    )

    turbidity_distance = np.nan

    # --------------------------------------------------------
    # Overall status
    # --------------------------------------------------------

    if (
        chl_status == "REAL_VALUE_EXTRACTED"
        and sst_status == "REAL_VALUE_EXTRACTED"
    ):
        overall_status = (
            "PARTIAL_REAL_DATA_EXTRACTED"
        )
    elif (
        chl_status == "REAL_VALUE_EXTRACTED"
        or sst_status == "REAL_VALUE_EXTRACTED"
    ):
        overall_status = (
            "PARTIAL_REAL_DATA_EXTRACTED"
        )
    else:
        overall_status = (
            "NO_REQUIRED_REAL_DATA_EXTRACTED"
        )

    extracted_rows.append({

        "target_id": target_id,

        "obis_id": obis_id,

        "latitude": target_lat,

        "longitude": target_lon,

        "priority": row.get(
            "priority",
            "UNKNOWN"
        ),

        "nearest_distance_km": row.get(
            "nearest_distance_km",
            np.nan
        ),

        "coverage_category": row.get(
            "coverage_category",
            "UNKNOWN"
        ),

        "satellite_requirement": row.get(
            "satellite_requirement",
            "UNKNOWN"
        ),

        # Real extracted measurements
        "chlorophyll": chl_value,

        "chlorophyll_distance_km":
            chl_distance,

        "chlorophyll_status":
            chl_status,

        "sst": sst_value,

        "sst_distance_km":
            sst_distance,

        "sst_status":
            sst_status,

        # Current
        "current_speed":
            current_value,

        "current_distance_km":
            current_distance,

        "current_status":
            current_status,

        # Turbidity
        "Kd_490":
            turbidity_value,

        "turbidity_distance_km":
            turbidity_distance,

        "turbidity_status":
            turbidity_status,

        "overall_status":
            overall_status,

        "synthetic_data_created":
            False,

        "extracted_at":
            datetime.now(
                timezone.utc
            ).isoformat()
    })

    if counter % 10 == 0 or counter == total:

        print(
            f"Processed {counter}/{total}"
        )


# ============================================================
# 12. CREATE DATAFRAME
# ============================================================

print()
banner("12. CREATING STEP 17 DATASET")

output = pd.DataFrame(
    extracted_rows
)

print(
    f"Output rows: {len(output):,}"
)

print(
    "Output columns:"
)

print(
    list(output.columns)
)


# ============================================================
# 13. REAL-DATA SAFETY CHECK
# ============================================================

print()
banner("13. REAL-DATA SAFETY VALIDATION")

synthetic_count = int(
    output[
        "synthetic_data_created"
    ].sum()
)

print(
    f"Synthetic rows: {synthetic_count}"
)

if synthetic_count != 0:

    print()
    print(
        "ERROR: Synthetic data detected!"
    )

    print(
        "SARGAWATCH_RESULT=SYNTHETIC_DATA_DETECTED"
    )

    raise SystemExit(1)

print(
    "Synthetic satellite observations: NO"
)

print(
    "Only real values from existing datasets "
    "were extracted."
)


# ============================================================
# 14. EXTRACTION SUMMARY
# ============================================================

print()
banner("14. EXTRACTION SUMMARY")

print()
print("CHLOROPHYLL STATUS")

print(
    output[
        "chlorophyll_status"
    ].value_counts()
)


print()
print("SST STATUS")

print(
    output[
        "sst_status"
    ].value_counts()
)


print()
print("CURRENT STATUS")

print(
    output[
        "current_status"
    ].value_counts()
)


print()
print("TURBIDITY STATUS")

print(
    output[
        "turbidity_status"
    ].value_counts()
)


print()
print("OVERALL STATUS")

print(
    output[
        "overall_status"
    ].value_counts()
)


# ============================================================
# 15. DISTANCE SUMMARY
# ============================================================

print()
banner("15. SPATIAL DISTANCE SUMMARY")

print()

print(
    "Chlorophyll distance:"
)

print(
    output[
        "chlorophyll_distance_km"
    ].describe()
)


print()

print(
    "SST distance:"
)

print(
    output[
        "sst_distance_km"
    ].describe()
)


# ============================================================
# 16. SAVE OUTPUT
# ============================================================

print()
banner("16. SAVING STEP 17 RESULTS")

output.to_csv(
    OUTPUT_FILE,
    index=False
)

print()
print("Saved:")
print(OUTPUT_FILE)


# ============================================================
# 17. SAVE STATUS JSON
# ============================================================

print()
banner("17. SAVING STEP 17 STATUS")

status = {

    "step": 17,

    "status":
        "REAL_SATELLITE_VALUES_EXTRACTED",

    "total_targets":
        int(len(output)),

    "synthetic_data_created":
        False,

    "datasets": {

        "chlorophyll": {

            "status_counts":
                output[
                    "chlorophyll_status"
                ].value_counts().to_dict(),

            "real_values":
                int(
                    (
                        output[
                            "chlorophyll_status"
                        ]
                        == "REAL_VALUE_EXTRACTED"
                    ).sum()
                )
        },

        "sst": {

            "status_counts":
                output[
                    "sst_status"
                ].value_counts().to_dict(),

            "real_values":
                int(
                    (
                        output[
                            "sst_status"
                        ]
                        == "REAL_VALUE_EXTRACTED"
                    ).sum()
                )
        },

        "currents": {

            "status":
                "DATASET_NOT_AVAILABLE"
        },

        "turbidity": {

            "status":
                "DATASET_NOT_AVAILABLE"
        }
    },

    "output_file":
        OUTPUT_FILE,

    "next_step":
        "Acquire/process real ocean-current and turbidity data, then create verified training features.",

    "created_at":
        datetime.now(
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


print()
print("Saved:")
print(STATUS_FILE)


# ============================================================
# COMPLETE
# ============================================================

print()
banner("SARGAWATCH STEP 17 COMPLETE")

print(
    f"Total targets processed: {len(output)}"
)

print(
    "Synthetic satellite data created: NO"
)

print()
print(
    "Real chlorophyll and SST values "
    "were spatially extracted where available."
)

print()
print(
    "Ocean currents: NOT AVAILABLE"
)

print(
    "Turbidity: NOT AVAILABLE"
)

print()
print("Output:")
print(OUTPUT_FILE)

print()
print("Status:")
print(STATUS_FILE)

print()
print(
    "SARGAWATCH_RESULT=REAL_SATELLITE_VALUES_EXTRACTED"
)

print("=" * 70)