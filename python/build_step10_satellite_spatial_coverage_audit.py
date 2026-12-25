"""
======================================================================
SARGAWATCH STEP 10
SATELLITE ENVIRONMENTAL SPATIAL COVERAGE AUDIT
======================================================================

PURPOSE
-------
Determine the REAL spatial coverage of every environmental dataset
before rebuilding the combined SARGAWATCH feature dataset.

SCIENTIFIC SAFETY
-----------------
1. Read-only.
2. No labels created.
3. No interpolation.
4. No imputation.
5. No synthetic coordinates.
6. No spatial extrapolation.
7. No modification of source data.

TARGET INDIAN OCEAN REGION
--------------------------
Longitude: 40E to 120E
Latitude : -40N to 30N

======================================================================
"""

import os
import sys
import pandas as pd


# ==========================================================
# HEADER
# ==========================================================

print("=" * 70)
print("SARGAWATCH STEP 10")
print("SATELLITE ENVIRONMENTAL SPATIAL COVERAGE AUDIT")
print("=" * 70)

print()
print("SCIENTIFIC SAFETY MODE")
print()
print("  READ-ONLY")
print("  NO LABEL CREATION")
print("  NO INTERPOLATION")
print("  NO IMPUTATION")
print("  NO SYNTHETIC VALUES")
print("  NO SPATIAL EXTRAPOLATION")
print()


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


# ==========================================================
# TARGET REGION
# ==========================================================

TARGET_MIN_LAT = -40.0
TARGET_MAX_LAT = 30.0

TARGET_MIN_LON = 40.0
TARGET_MAX_LON = 120.0


# ==========================================================
# DATASETS
# ==========================================================

DATASETS = {

    "chlorophyll_clean":
        os.path.join(
            PROCESSED_DIR,
            "chlorophyll_clean.csv"
        ),

    "grid_chlorophyll":
        os.path.join(
            PROCESSED_DIR,
            "sargawatch_grid_chlorophyll.csv"
        ),

    "grid_sst":
        os.path.join(
            PROCESSED_DIR,
            "sargawatch_grid_sst.csv"
        ),

    "grid_currents":
        os.path.join(
            PROCESSED_DIR,
            "sargawatch_grid_currents.csv"
        ),

    "grid_turbidity":
        os.path.join(
            PROCESSED_DIR,
            "sargawatch_grid_turbidity.csv"
        ),

    "combined_features":
        os.path.join(
            PROCESSED_DIR,
            "sargawatch_features_combined.csv"
        ),
}


# ==========================================================
# FIND COORDINATE COLUMNS
# ==========================================================

def find_coordinate_columns(df):

    latitude_candidates = [
        "latitude",
        "lat",
        "Latitude",
        "LATITUDE"
    ]

    longitude_candidates = [
        "longitude",
        "lon",
        "Longitude",
        "LONGITUDE"
    ]

    lat_column = None
    lon_column = None

    for column in latitude_candidates:
        if column in df.columns:
            lat_column = column
            break

    for column in longitude_candidates:
        if column in df.columns:
            lon_column = column
            break

    return lat_column, lon_column


# ==========================================================
# AUDIT FUNCTION
# ==========================================================

def audit_dataset(name, filepath):

    print()
    print("=" * 70)
    print(name.upper())
    print("=" * 70)

    print()
    print("File:")
    print(filepath)

    if not os.path.isfile(filepath):

        print("STATUS: FILE NOT FOUND")

        return {
            "dataset": name,
            "status": "FILE_NOT_FOUND"
        }

    print("STATUS: FOUND")

    try:

        df = pd.read_csv(filepath)

    except Exception as exc:

        print()
        print("ERROR READING FILE:")
        print(exc)

        return {
            "dataset": name,
            "status": "READ_ERROR"
        }

    print()
    print("Rows:", f"{len(df):,}")

    lat_column, lon_column = find_coordinate_columns(df)

    if lat_column is None or lon_column is None:

        print()
        print("ERROR:")
        print("Latitude/longitude columns not found.")

        print()
        print("Available columns:")
        print(list(df.columns))

        return {
            "dataset": name,
            "status": "COORDINATE_COLUMNS_NOT_FOUND"
        }

    print()
    print("Latitude column :", lat_column)
    print("Longitude column:", lon_column)

    lat = pd.to_numeric(
        df[lat_column],
        errors="coerce"
    )

    lon = pd.to_numeric(
        df[lon_column],
        errors="coerce"
    )

    valid = (
        lat.notna()
        &
        lon.notna()
    )

    lat = lat[valid]
    lon = lon[valid]

    if len(lat) == 0:

        print()
        print("No valid coordinates.")

        return {
            "dataset": name,
            "status": "NO_VALID_COORDINATES"
        }

    min_lat = float(lat.min())
    max_lat = float(lat.max())

    min_lon = float(lon.min())
    max_lon = float(lon.max())

    inside_region = (
        (lat >= TARGET_MIN_LAT)
        &
        (lat <= TARGET_MAX_LAT)
        &
        (lon >= TARGET_MIN_LON)
        &
        (lon <= TARGET_MAX_LON)
    )

    inside_count = int(
        inside_region.sum()
    )

    print()
    print("REAL SPATIAL COVERAGE")
    print()
    print(
        f"Latitude : {min_lat:.6f} to {max_lat:.6f}"
    )
    print(
        f"Longitude: {min_lon:.6f} to {max_lon:.6f}"
    )

    print()
    print("Target region:")
    print(
        f"Latitude : {TARGET_MIN_LAT} to {TARGET_MAX_LAT}"
    )
    print(
        f"Longitude: {TARGET_MIN_LON} to {TARGET_MAX_LON}"
    )

    print()
    print(
        "Points inside target region:",
        f"{inside_count:,}"
    )

    missing_north = max(
        0.0,
        TARGET_MAX_LAT - max_lat
    )

    missing_south = max(
        0.0,
        min_lat - TARGET_MIN_LAT
    )

    missing_east = max(
        0.0,
        TARGET_MAX_LON - max_lon
    )

    missing_west = max(
        0.0,
        min_lon - TARGET_MIN_LON
    )

    print()
    print("Coverage gaps:")
    print(
        f"North gap: {missing_north:.6f} degrees"
    )
    print(
        f"South gap: {missing_south:.6f} degrees"
    )
    print(
        f"East gap : {missing_east:.6f} degrees"
    )
    print(
        f"West gap : {missing_west:.6f} degrees"
    )

    complete = (
        min_lat <= TARGET_MIN_LAT
        and max_lat >= TARGET_MAX_LAT
        and min_lon <= TARGET_MIN_LON
        and max_lon >= TARGET_MAX_LON
    )

    print()

    if complete:

        print("COVERAGE STATUS: COMPLETE")

        status = "COMPLETE"

    else:

        print("COVERAGE STATUS: INCOMPLETE")

        status = "INCOMPLETE"

    return {
        "dataset": name,
        "status": status,
        "rows": len(df),
        "valid_coordinates": len(lat),
        "min_latitude": min_lat,
        "max_latitude": max_lat,
        "min_longitude": min_lon,
        "max_longitude": max_lon,
        "north_gap_degrees": missing_north,
        "south_gap_degrees": missing_south,
        "east_gap_degrees": missing_east,
        "west_gap_degrees": missing_west,
        "points_inside_target_region": inside_count
    }


# ==========================================================
# RUN AUDIT
# ==========================================================

results = []

for name, filepath in DATASETS.items():

    result = audit_dataset(
        name,
        filepath
    )

    results.append(result)


# ==========================================================
# SAVE AUDIT
# ==========================================================

OUTPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "step10_satellite_spatial_coverage_audit.csv"
)

audit_df = pd.DataFrame(
    results
)

audit_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ==========================================================
# FINAL SUMMARY
# ==========================================================

print()
print("=" * 70)
print("STEP 10 SUMMARY")
print("=" * 70)

print()

for result in results:

    print(
        f"{result['dataset']:25s} : "
        f"{result['status']}"
    )

print()
print("Saved:")
print(OUTPUT_FILE)

print()
print("=" * 70)
print("STEP 10 COMPLETE")
print("=" * 70)

print()
print(
    "SARGAWATCH_RESULT="
    "SATELLITE_SPATIAL_COVERAGE_AUDIT_COMPLETE"
)

print("=" * 70)