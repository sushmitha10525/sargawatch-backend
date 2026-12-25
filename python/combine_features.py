"""
======================================================================
SARGAWATCH - COMBINING ML FEATURES
======================================================================

PURPOSE
-------
Combine the actual processed SARGAWATCH datasets into one ML feature
dataset.

BASE DATASET
------------
Chlorophyll is used as the BASE GRID.

FEATURES
--------
1. Chlorophyll
2. Chlorophyll normalized
3. SST
4. Kd_490 turbidity
5. Ocean current speed

INPUT FILES
-----------
processed_data/chlorophyll_clean.csv

processed_data/sargawatch_grid_sst.csv

processed_data/sargawatch_grid_currents.csv

processed_data/sargawatch_grid_turbidity.csv

OUTPUT
------
processed_data/sargawatch_features_combined.csv

IMPORTANT
---------
All SST/current/turbidity datasets have already been converted into
0.1 degree grids.

Therefore this script uses those CSV grids directly.

A maximum nearest-neighbour tolerance of 0.15 degree is used.

NO artificial values are created for missing observations.

======================================================================
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


# ======================================================================
# START
# ======================================================================

print("=" * 70)
print("SARGAWATCH - COMBINING ML FEATURES")
print("=" * 70)


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "processed_data"
)


# ----------------------------------------------------------------------
# CHLOROPHYLL
# ----------------------------------------------------------------------

CHL_FILE = os.path.join(
    PROCESSED_DIR,
    "chlorophyll_clean.csv"
)


# ----------------------------------------------------------------------
# SST GRID
# ----------------------------------------------------------------------

SST_FILE = os.path.join(
    PROCESSED_DIR,
    "sargawatch_grid_sst.csv"
)


# ----------------------------------------------------------------------
# CURRENT GRID
# ----------------------------------------------------------------------

CURRENT_FILE = os.path.join(
    PROCESSED_DIR,
    "sargawatch_grid_currents.csv"
)


# ----------------------------------------------------------------------
# TURBIDITY GRID
# ----------------------------------------------------------------------

TURB_FILE = os.path.join(
    PROCESSED_DIR,
    "sargawatch_grid_turbidity.csv"
)


# ----------------------------------------------------------------------
# OUTPUT
# ----------------------------------------------------------------------

OUTPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "sargawatch_features_combined.csv"
)


# ----------------------------------------------------------------------
# OPTIONAL REFERENCE LABEL FILE
# ----------------------------------------------------------------------

REFERENCE_FILE = os.path.join(
    PROCESSED_DIR,
    "sargassum_reference_labels.csv"
)


# ======================================================================
# MATCHING CONFIGURATION
# ======================================================================

# All three processed datasets are 0.1 degree grids.
#
# 0.15 degree allows a small amount of floating-point/grid mismatch
# without allowing completely unrelated nearby observations.

SST_TOLERANCE = 0.15

CURRENT_TOLERANCE = 0.15

TURBIDITY_TOLERANCE = 0.15


# ======================================================================
# EXPECTED SARGAWATCH REGION
# ======================================================================

REGION_MIN_LAT = -30.0
REGION_MAX_LAT = 30.0

REGION_MIN_LON = 40.0
REGION_MAX_LON = 120.0


# ======================================================================
# ERROR HANDLER
# ======================================================================

def stop_pipeline(code, message):

    print()
    print("=" * 70)
    print("SARGAWATCH COMBINE FAILED")
    print("=" * 70)

    print()
    print("ERROR:")
    print(message)

    print()
    print(f"SARGAWATCH_RESULT={code}")

    print("=" * 70)

    sys.exit(1)


# ======================================================================
# PRINT RANGE
# ======================================================================

def print_range(
    name,
    lat,
    lon
):

    lat = np.asarray(
        lat,
        dtype=float
    ).reshape(-1)

    lon = np.asarray(
        lon,
        dtype=float
    ).reshape(-1)

    valid = (
        np.isfinite(lat)
        &
        np.isfinite(lon)
    )

    if not np.any(valid):

        print(
            f"{name}: no valid coordinates"
        )

        return

    print()

    print(
        f"{name} RANGE"
    )

    print(
        f"Latitude : "
        f"{np.nanmin(lat[valid]):.6f} "
        f"to "
        f"{np.nanmax(lat[valid]):.6f}"
    )

    print(
        f"Longitude: "
        f"{np.nanmin(lon[valid]):.6f} "
        f"to "
        f"{np.nanmax(lon[valid]):.6f}"
    )


# ======================================================================
# FIND COLUMN
# ======================================================================

def find_column(
    dataframe,
    candidates
):

    for column in candidates:

        if column in dataframe.columns:

            return column

    return None


# ======================================================================
# NORMALIZE LONGITUDE
# ======================================================================

def normalize_longitude(
    longitude
):

    longitude = np.asarray(
        longitude,
        dtype=float
    )

    # Convert 0-360 longitude into -180 to 180
    longitude = np.where(
        longitude > 180.0,
        longitude - 360.0,
        longitude
    )

    return longitude


# ======================================================================
# PREPARE DATAFRAME
# ======================================================================

def prepare_dataframe(
    dataframe,
    name
):

    dataframe = dataframe.copy()

    # --------------------------------------------------------------
    # FIND LATITUDE
    # --------------------------------------------------------------

    lat_column = find_column(
        dataframe,
        [
            "latitude",
            "lat"
        ]
    )

    # --------------------------------------------------------------
    # FIND LONGITUDE
    # --------------------------------------------------------------

    lon_column = find_column(
        dataframe,
        [
            "longitude",
            "lon"
        ]
    )

    if lat_column is None:

        stop_pipeline(
            f"{name.upper()}_LATITUDE_MISSING",
            f"{name} dataset does not contain latitude."
        )

    if lon_column is None:

        stop_pipeline(
            f"{name.upper()}_LONGITUDE_MISSING",
            f"{name} dataset does not contain longitude."
        )

    # --------------------------------------------------------------
    # STANDARDIZE NAMES
    # --------------------------------------------------------------

    if lat_column != "latitude":

        dataframe.rename(
            columns={
                lat_column: "latitude"
            },
            inplace=True
        )

    if lon_column != "longitude":

        dataframe.rename(
            columns={
                lon_column: "longitude"
            },
            inplace=True
        )

    # --------------------------------------------------------------
    # NUMERIC CONVERSION
    # --------------------------------------------------------------

    dataframe["latitude"] = pd.to_numeric(
        dataframe["latitude"],
        errors="coerce"
    )

    dataframe["longitude"] = pd.to_numeric(
        dataframe["longitude"],
        errors="coerce"
    )

    # --------------------------------------------------------------
    # NORMALIZE LONGITUDE
    # --------------------------------------------------------------

    dataframe["longitude"] = normalize_longitude(
        dataframe["longitude"].to_numpy()
    )

    # --------------------------------------------------------------
    # REMOVE INVALID COORDINATES
    # --------------------------------------------------------------

    dataframe = dataframe.dropna(
        subset=[
            "latitude",
            "longitude"
        ]
    ).copy()

    # --------------------------------------------------------------
    # REMOVE DUPLICATE COORDINATES
    # --------------------------------------------------------------

    dataframe = dataframe.drop_duplicates(
        subset=[
            "latitude",
            "longitude"
        ]
    ).reset_index(
        drop=True
    )

    return dataframe


# ======================================================================
# FIND VALUE COLUMN
# ======================================================================

def find_feature_value_column(
    dataframe,
    feature_name
):

    candidates = []

    if feature_name == "sst":

        candidates = [
            "sst",
            "SST",
            "sea_surface_temperature"
        ]

    elif feature_name == "current_speed":

        candidates = [
            "current_speed",
            "speed",
            "current"
        ]

    elif feature_name == "Kd_490":

        candidates = [
            "Kd_490",
            "kd_490",
            "turbidity",
            "turbidity_kd490"
        ]

    column = find_column(
        dataframe,
        candidates
    )

    return column


# ======================================================================
# NEAREST NEIGHBOUR MATCH
# ======================================================================

def nearest_match(
    base_lat,
    base_lon,
    source_lat,
    source_lon,
    source_values,
    tolerance,
    feature_name
):

    print()
    print(
        f"MATCHING {feature_name}"
    )

    print("-" * 70)

    # ------------------------------------------------------------------
    # CONVERT TO NUMPY
    # ------------------------------------------------------------------

    base_lat = np.asarray(
        base_lat,
        dtype=float
    ).reshape(-1)

    base_lon = np.asarray(
        base_lon,
        dtype=float
    ).reshape(-1)

    source_lat = np.asarray(
        source_lat,
        dtype=float
    ).reshape(-1)

    source_lon = np.asarray(
        source_lon,
        dtype=float
    ).reshape(-1)

    source_values = np.asarray(
        source_values,
        dtype=float
    ).reshape(-1)

    # ------------------------------------------------------------------
    # NORMALIZE LONGITUDE
    # ------------------------------------------------------------------

    base_lon = normalize_longitude(
        base_lon
    )

    source_lon = normalize_longitude(
        source_lon
    )

    # ------------------------------------------------------------------
    # VALID SOURCE POINTS
    # ------------------------------------------------------------------

    valid_source = (
        np.isfinite(source_lat)
        &
        np.isfinite(source_lon)
        &
        np.isfinite(source_values)
    )

    source_lat = source_lat[
        valid_source
    ]

    source_lon = source_lon[
        valid_source
    ]

    source_values = source_values[
        valid_source
    ]

    print(
        f"{feature_name} valid source points: "
        f"{len(source_values):,}"
    )

    # ------------------------------------------------------------------
    # NO SOURCE DATA
    # ------------------------------------------------------------------

    if len(source_values) == 0:

        return (
            np.full(
                len(base_lat),
                np.nan
            ),
            np.full(
                len(base_lat),
                np.nan
            )
        )

    # ------------------------------------------------------------------
    # VALID BASE POINTS
    # ------------------------------------------------------------------

    valid_base = (
        np.isfinite(base_lat)
        &
        np.isfinite(base_lon)
    )

    matched = np.full(
        len(base_lat),
        np.nan
    )

    distances = np.full(
        len(base_lat),
        np.nan
    )

    if not np.any(valid_base):

        return matched, distances

    # ------------------------------------------------------------------
    # SOURCE POINTS
    # ------------------------------------------------------------------

    source_points = np.column_stack(
        (
            source_lat,
            source_lon
        )
    )

    # ------------------------------------------------------------------
    # BASE POINTS
    # ------------------------------------------------------------------

    base_points = np.column_stack(
        (
            base_lat[valid_base],
            base_lon[valid_base]
        )
    )

    # ------------------------------------------------------------------
    # KD TREE
    # ------------------------------------------------------------------

    tree = cKDTree(
        source_points
    )

    # ------------------------------------------------------------------
    # QUERY
    # ------------------------------------------------------------------

    distance, index = tree.query(
        base_points,
        k=1
    )

    # ------------------------------------------------------------------
    # APPLY TOLERANCE
    # ------------------------------------------------------------------

    accepted = (
        distance <= tolerance
    )

    base_indices = np.where(
        valid_base
    )[0]

    accepted_indices = (
        base_indices[accepted]
    )

    matched[
        accepted_indices
    ] = source_values[
        index[accepted]
    ]

    distances[
        accepted_indices
    ] = distance[
        accepted
    ]

    # ------------------------------------------------------------------
    # STATISTICS
    # ------------------------------------------------------------------

    match_count = int(
        np.sum(
            np.isfinite(
                matched
            )
        )
    )

    unmatched_count = (
        len(base_lat)
        -
        match_count
    )

    match_percentage = (
        match_count
        /
        len(base_lat)
        *
        100.0
        if len(base_lat) > 0
        else 0.0
    )

    print(
        f"{feature_name} matches: "
        f"{match_count:,} / "
        f"{len(base_lat):,}"
    )

    print(
        f"{feature_name} match percentage: "
        f"{match_percentage:.2f}%"
    )

    print(
        f"{feature_name} unmatched: "
        f"{unmatched_count:,}"
    )

    # ------------------------------------------------------------------
    # DISTANCE STATISTICS
    # ------------------------------------------------------------------

    finite_distances = distances[
        np.isfinite(distances)
    ]

    if len(finite_distances) > 0:

        print(
            f"{feature_name} minimum distance: "
            f"{np.min(finite_distances):.6f}°"
        )

        print(
            f"{feature_name} maximum accepted distance: "
            f"{np.max(finite_distances):.6f}°"
        )

        print(
            f"{feature_name} mean accepted distance: "
            f"{np.mean(finite_distances):.6f}°"
        )

    return matched, distances


# ======================================================================
# 1. CHECK INPUT FILES
# ======================================================================

print()
print("1. CHECKING INPUT FILES")
print("-" * 70)


required_files = [

    CHL_FILE,

    SST_FILE,

    CURRENT_FILE,

    TURB_FILE
]


missing_files = []


for file_path in required_files:

    if os.path.isfile(file_path):

        print(
            f"FOUND: {file_path}"
        )

    else:

        print(
            f"MISSING: {file_path}"
        )

        missing_files.append(
            file_path
        )


if missing_files:

    stop_pipeline(
        "COMBINE_INPUT_MISSING",
        "\n".join(
            [
                f"Missing: {file_path}"
                for file_path in missing_files
            ]
        )
    )


# ======================================================================
# 2. LOAD CHLOROPHYLL
# ======================================================================

print()
print("2. LOADING CHLOROPHYLL")
print("-" * 70)


try:

    chl = pd.read_csv(
        CHL_FILE
    )

except Exception as error:

    stop_pipeline(
        "CHLOROPHYLL_READ_FAILED",
        str(error)
    )


print(
    f"Original chlorophyll rows: "
    f"{len(chl):,}"
)


print(
    f"Chlorophyll columns: "
    f"{list(chl.columns)}"
)


# ----------------------------------------------------------------------
# REQUIRED CHLOROPHYLL COLUMNS
# ----------------------------------------------------------------------

required_chl_columns = [

    "latitude",

    "longitude",

    "chlorophyll",

    "chlorophyll_normalized"
]


missing_chl = [

    column

    for column in required_chl_columns

    if column not in chl.columns
]


if missing_chl:

    stop_pipeline(
        "CHL_COLUMNS_MISSING",
        f"Missing chlorophyll columns: {missing_chl}"
    )


# ----------------------------------------------------------------------
# NUMERIC CONVERSION
# ----------------------------------------------------------------------

for column in required_chl_columns:

    chl[column] = pd.to_numeric(
        chl[column],
        errors="coerce"
    )


# ----------------------------------------------------------------------
# NORMALIZE LONGITUDE
# ----------------------------------------------------------------------

chl["longitude"] = normalize_longitude(
    chl["longitude"].to_numpy()
)


# ----------------------------------------------------------------------
# REMOVE INVALID COORDINATES
# ----------------------------------------------------------------------

before_chl_clean = len(
    chl
)


chl = chl.dropna(
    subset=[
        "latitude",
        "longitude"
    ]
).copy()


print(
    f"Removed invalid chlorophyll coordinates: "
    f"{before_chl_clean - len(chl):,}"
)


if len(chl) == 0:

    stop_pipeline(
        "NO_CHLOROPHYLL_POINTS",
        "No valid chlorophyll coordinates remain."
    )


# ----------------------------------------------------------------------
# REMOVE DUPLICATES
# ----------------------------------------------------------------------

before_duplicates = len(
    chl
)


chl = chl.drop_duplicates(
    subset=[
        "latitude",
        "longitude"
    ]
).reset_index(
    drop=True
)


print(
    f"Removed duplicate coordinates: "
    f"{before_duplicates - len(chl):,}"
)


# ----------------------------------------------------------------------
# CHLOROPHYLL RANGE
# ----------------------------------------------------------------------

print_range(
    "CHLOROPHYLL",
    chl["latitude"].to_numpy(),
    chl["longitude"].to_numpy()
)


# ======================================================================
# CHLOROPHYLL BASE GRID
# ======================================================================

print()
print("=" * 70)
print("CHLOROPHYLL COVERAGE USED AS BASE GRID")
print("=" * 70)


chl_min_lat = float(
    chl["latitude"].min()
)

chl_max_lat = float(
    chl["latitude"].max()
)

chl_min_lon = float(
    chl["longitude"].min()
)

chl_max_lon = float(
    chl["longitude"].max()
)


print(
    f"Latitude : "
    f"{chl_min_lat:.6f} "
    f"to "
    f"{chl_max_lat:.6f}"
)


print(
    f"Longitude: "
    f"{chl_min_lon:.6f} "
    f"to "
    f"{chl_max_lon:.6f}"
)


print()
print(
    "The actual chlorophyll coverage is used."
)


print(
    "No artificial latitude/longitude grid is created."
)


# ======================================================================
# BASE COORDINATES
# ======================================================================

base_lat = chl[
    "latitude"
].to_numpy(
    dtype=float
)


base_lon = chl[
    "longitude"
].to_numpy(
    dtype=float
)


# ======================================================================
# 3. LOAD SST GRID
# ======================================================================

print()
print("3. LOADING SST GRID")
print("-" * 70)


try:

    sst = pd.read_csv(
        SST_FILE
    )

except Exception as error:

    stop_pipeline(
        "SST_READ_FAILED",
        str(error)
    )


print(
    f"SST rows: "
    f"{len(sst):,}"
)


print(
    f"SST columns: "
    f"{list(sst.columns)}"
)


sst = prepare_dataframe(
    sst,
    "SST"
)


sst_value_column = find_feature_value_column(
    sst,
    "sst"
)


if sst_value_column is None:

    stop_pipeline(
        "SST_VALUE_MISSING",
        "Could not identify SST value column."
    )


sst[sst_value_column] = pd.to_numeric(
    sst[sst_value_column],
    errors="coerce"
)


print(
    f"SST value column: "
    f"{sst_value_column}"
)


print_range(
    "SST GRID",
    sst["latitude"].to_numpy(),
    sst["longitude"].to_numpy()
)


# ======================================================================
# MATCH SST
# ======================================================================

chl["sst"], chl["sst_distance"] = nearest_match(

    base_lat,

    base_lon,

    sst["latitude"].to_numpy(),

    sst["longitude"].to_numpy(),

    sst[sst_value_column].to_numpy(),

    SST_TOLERANCE,

    "SST"
)


# ======================================================================
# 4. LOAD TURBIDITY GRID
# ======================================================================

print()
print("4. LOADING TURBIDITY GRID")
print("-" * 70)


try:

    turb = pd.read_csv(
        TURB_FILE
    )

except Exception as error:

    stop_pipeline(
        "TURBIDITY_READ_FAILED",
        str(error)
    )


print(
    f"Turbidity rows: "
    f"{len(turb):,}"
)


print(
    f"Turbidity columns: "
    f"{list(turb.columns)}"
)


turb = prepare_dataframe(
    turb,
    "TURBIDITY"
)


turb_value_column = find_feature_value_column(
    turb,
    "Kd_490"
)


if turb_value_column is None:

    stop_pipeline(
        "TURBIDITY_VALUE_MISSING",
        "Could not identify Kd_490 column."
    )


turb[turb_value_column] = pd.to_numeric(
    turb[turb_value_column],
    errors="coerce"
)


print(
    f"Kd_490 value column: "
    f"{turb_value_column}"
)


print_range(
    "TURBIDITY GRID",
    turb["latitude"].to_numpy(),
    turb["longitude"].to_numpy()
)


# ======================================================================
# MATCH TURBIDITY
# ======================================================================

chl["Kd_490"], chl["turbidity_distance"] = nearest_match(

    base_lat,

    base_lon,

    turb["latitude"].to_numpy(),

    turb["longitude"].to_numpy(),

    turb[turb_value_column].to_numpy(),

    TURBIDITY_TOLERANCE,

    "Kd_490"
)


# ======================================================================
# 5. LOAD CURRENT GRID
# ======================================================================

print()
print("5. LOADING OCEAN CURRENT GRID")
print("-" * 70)


try:

    current = pd.read_csv(
        CURRENT_FILE
    )

except Exception as error:

    stop_pipeline(
        "CURRENT_READ_FAILED",
        str(error)
    )


print(
    f"Current rows: "
    f"{len(current):,}"
)


print(
    f"Current columns: "
    f"{list(current.columns)}"
)


current = prepare_dataframe(
    current,
    "CURRENT"
)


current_value_column = find_feature_value_column(
    current,
    "current_speed"
)


if current_value_column is None:

    stop_pipeline(
        "CURRENT_SPEED_MISSING",
        "Could not identify current_speed column."
    )


current[current_value_column] = pd.to_numeric(
    current[current_value_column],
    errors="coerce"
)


print(
    f"Current speed column: "
    f"{current_value_column}"
)


print_range(
    "CURRENT GRID",
    current["latitude"].to_numpy(),
    current["longitude"].to_numpy()
)


# ======================================================================
# MATCH CURRENT SPEED
# ======================================================================

chl["current_speed"], chl["current_distance"] = nearest_match(

    base_lat,

    base_lon,

    current["latitude"].to_numpy(),

    current["longitude"].to_numpy(),

    current[current_value_column].to_numpy(),

    CURRENT_TOLERANCE,

    "CURRENT SPEED"
)


# ======================================================================
# 6. FEATURE MATCHING QUALITY
# ======================================================================

print()
print("=" * 70)
print("6. FEATURE MATCHING QUALITY")
print("=" * 70)


total_rows = len(
    chl
)


feature_match_columns = [

    "sst",

    "Kd_490",

    "current_speed"
]


for column in feature_match_columns:

    matched = int(
        chl[column].notna().sum()
    )

    percentage = (

        matched
        /
        total_rows
        *
        100.0

        if total_rows > 0

        else 0.0
    )

    print(
        f"{column:20s}: "
        f"{matched:,}/{total_rows:,} "
        f"({percentage:.2f}%)"
    )


# ======================================================================
# DISTANCE QUALITY
# ======================================================================

print()
print("MATCH DISTANCE QUALITY")
print("-" * 70)


distance_columns = [

    "sst_distance",

    "turbidity_distance",

    "current_distance"
]


for column in distance_columns:

    if column not in chl.columns:

        continue

    valid_distance = chl[
        column
    ].dropna()

    if len(valid_distance) == 0:

        print(
            f"{column}: no matches"
        )

        continue

    print(
        f"{column}:"
    )

    print(
        f"  Mean   : "
        f"{valid_distance.mean():.6f}°"
    )

    print(
        f"  Median : "
        f"{valid_distance.median():.6f}°"
    )

    print(
        f"  Maximum: "
        f"{valid_distance.max():.6f}°"
    )


# ======================================================================
# 7. CLEAN FINAL DATA
# ======================================================================

print()
print("7. CLEANING COMBINED DATA")
print("-" * 70)


feature_columns = [

    "latitude",

    "longitude",

    "chlorophyll",

    "chlorophyll_normalized",

    "Kd_490",

    "sst",

    "current_speed"
]


# ----------------------------------------------------------------------
# NUMERIC CONVERSION
# ----------------------------------------------------------------------

for column in feature_columns:

    chl[column] = pd.to_numeric(
        chl[column],
        errors="coerce"
    )


# ----------------------------------------------------------------------
# REMOVE INFINITY
# ----------------------------------------------------------------------

chl = chl.replace(
    [
        np.inf,
        -np.inf
    ],
    np.nan
)


# ----------------------------------------------------------------------
# CHECK BEFORE CLEANING
# ----------------------------------------------------------------------

before_clean = len(
    chl
)


# ----------------------------------------------------------------------
# MISSING VALUE REPORT
# ----------------------------------------------------------------------

print()
print(
    "Missing values before final cleaning:"
)


for column in feature_columns:

    missing_count = int(
        chl[column].isna().sum()
    )

    missing_percentage = (

        missing_count
        /
        len(chl)
        *
        100.0

        if len(chl) > 0

        else 0.0
    )

    print(
        f"{column:25s}: "
        f"{missing_count:,} "
        f"({missing_percentage:.2f}%)"
    )


# ----------------------------------------------------------------------
# REMOVE INCOMPLETE ROWS
# ----------------------------------------------------------------------

chl = chl.dropna(
    subset=feature_columns
).copy()


after_clean = len(
    chl
)


print()
print(
    f"Rows before removing missing values: "
    f"{before_clean:,}"
)


print(
    f"Rows after removing missing values: "
    f"{after_clean:,}"
)


print(
    f"Rows removed: "
    f"{before_clean - after_clean:,}"
)


# ======================================================================
# NO COMPLETE DATA
# ======================================================================

if after_clean == 0:

    stop_pipeline(
        "NO_COMPLETE_FEATURE_ROWS",
        "No rows contain all required ML features."
    )


# ======================================================================
# 8. FINAL DATASET
# ======================================================================

print()
print("8. CREATING FINAL ML DATASET")
print("-" * 70)


final_df = chl[
    feature_columns
].copy()


# ----------------------------------------------------------------------
# SORT BY COORDINATES
# ----------------------------------------------------------------------

final_df = final_df.sort_values(
    by=[
        "latitude",
        "longitude"
    ]
).reset_index(
    drop=True
)


# ----------------------------------------------------------------------
# FINAL DUPLICATE CHECK
# ----------------------------------------------------------------------

before_final_duplicates = len(
    final_df
)


final_df = final_df.drop_duplicates(
    subset=[
        "latitude",
        "longitude"
    ]
).reset_index(
    drop=True
)


print(
    f"Final duplicate coordinates removed: "
    f"{before_final_duplicates - len(final_df):,}"
)


# ======================================================================
# 9. SAVE DATASET
# ======================================================================

print()
print("9. SAVING COMBINED FEATURE DATASET")
print("-" * 70)


try:

    final_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

except Exception as error:

    stop_pipeline(
        "COMBINE_OUTPUT_FAILED",
        str(error)
    )


print()
print(
    f"Saved:"
)

print(
    os.path.abspath(
        OUTPUT_FILE
    )
)


# ======================================================================
# 10. FINAL STATISTICS
# ======================================================================

print()
print("=" * 70)
print("10. FINAL DATASET STATISTICS")
print("=" * 70)


print()
print(
    f"Rows: "
    f"{len(final_df):,}"
)


print(
    f"Columns: "
    f"{list(final_df.columns)}"
)


# ----------------------------------------------------------------------
# COVERAGE
# ----------------------------------------------------------------------

print()
print("FINAL COVERAGE")
print("-" * 70)


print(
    f"Latitude : "
    f"{final_df['latitude'].min():.6f} "
    f"to "
    f"{final_df['latitude'].max():.6f}"
)


print(
    f"Longitude: "
    f"{final_df['longitude'].min():.6f} "
    f"to "
    f"{final_df['longitude'].max():.6f}"
)


# ======================================================================
# FEATURE STATISTICS
# ======================================================================

print()
print("FEATURE STATISTICS")
print("-" * 70)


for column in feature_columns:

    print()

    print(
        f"{column}:"
    )

    print(
        f"  Minimum : "
        f"{final_df[column].min():.6f}"
    )

    print(
        f"  Maximum : "
        f"{final_df[column].max():.6f}"
    )

    print(
        f"  Mean    : "
        f"{final_df[column].mean():.6f}"
    )

    print(
        f"  Median  : "
        f"{final_df[column].median():.6f}"
    )


# ======================================================================
# MISSING VALUE FINAL CHECK
# ======================================================================

print()
print("FINAL MISSING VALUE CHECK")
print("-" * 70)


missing_final = final_df[
    feature_columns
].isna().sum()


print(
    missing_final
)


if int(
    missing_final.sum()
) != 0:

    stop_pipeline(
        "FINAL_DATASET_HAS_MISSING_VALUES",
        "Final ML dataset contains missing values."
    )


# ======================================================================
# FIRST 5 ROWS
# ======================================================================

print()
print("FIRST 5 ROWS")
print("-" * 70)


print(
    final_df.head().to_string(
        index=False
    )
)


# ======================================================================
# 11. SARGASSUM REFERENCE COVERAGE CHECK
# ======================================================================

print()
print("=" * 70)
print("11. SARGASSUM REFERENCE LABEL COVERAGE CHECK")
print("=" * 70)


if os.path.isfile(
    REFERENCE_FILE
):

    try:

        reference = pd.read_csv(
            REFERENCE_FILE
        )

        print(
            f"Reference columns: "
            f"{list(reference.columns)}"
        )


        if (
            "latitude" in reference.columns
            and
            "longitude" in reference.columns
        ):

            ref_lat = pd.to_numeric(
                reference["latitude"],
                errors="coerce"
            )

            ref_lon = pd.to_numeric(
                reference["longitude"],
                errors="coerce"
            )


            ref_lon = normalize_longitude(
                ref_lon.to_numpy()
            )


            valid_ref = (
                ref_lat.notna()
                &
                np.isfinite(ref_lon)
            )


            ref_lat = ref_lat[
                valid_ref
            ].to_numpy()


            ref_lon = ref_lon[
                valid_ref
            ]


            print()
            print(
                f"Reference points available: "
                f"{len(ref_lat):,}"
            )


            # ----------------------------------------------------------
            # COVERAGE TEST
            # ----------------------------------------------------------

            inside = (

                (ref_lat >= final_df["latitude"].min())

                &

                (ref_lat <= final_df["latitude"].max())

                &

                (ref_lon >= final_df["longitude"].min())

                &

                (ref_lon <= final_df["longitude"].max())

            )


            inside_count = int(
                np.sum(
                    inside
                )
            )


            print(
                f"Reference points inside current "
                f"feature coverage: "
                f"{inside_count:,}"
            )


            outside_count = (

                len(ref_lat)
                -
                inside_count

            )


            print(
                f"Reference points outside current "
                f"feature coverage: "
                f"{outside_count:,}"
            )


            if inside_count == 0:

                print()
                print(
                    "WARNING:"
                )

                print(
                    "No reference Sargassum point lies "
                    "inside the final feature coverage."
                )

                print()
                print(
                    "This is a spatial coverage problem."
                )

                print(
                    "create_labels.py will not be able "
                    "to generate positive labels from "
                    "those reference points."
                )

            else:

                print()
                print(
                    "Reference coverage is spatially "
                    "compatible with the feature dataset."
                )


        else:

            print()
            print(
                "WARNING:"
            )

            print(
                "Reference file does not contain "
                "latitude/longitude columns."
            )


    except Exception as error:

        print()
        print(
            "Could not perform reference coverage check:"
        )

        print(
            error
        )


else:

    print()
    print(
        "Reference label file not found:"
    )

    print(
        REFERENCE_FILE
    )

    print()
    print(
        "Skipping reference coverage check."
    )


# ======================================================================
# 12. DATASET QUALITY SUMMARY
# ======================================================================

print()
print("=" * 70)
print("12. SARGAWATCH DATASET QUALITY SUMMARY")
print("=" * 70)


print()
print(
    "Base dataset:"
)

print(
    "  Chlorophyll"
)


print()
print(
    "Additional features:"
)

print(
    "  SST"
)

print(
    "  Kd_490 turbidity"
)

print(
    "  Ocean current speed"
)


print()
print(
    "Grid matching tolerance:"
)

print(
    f"  SST        : {SST_TOLERANCE}°"
)

print(
    f"  Currents   : {CURRENT_TOLERANCE}°"
)

print(
    f"  Turbidity  : {TURBIDITY_TOLERANCE}°"
)


print()
print(
    "Missing values:"
)

print(
    "  NONE"
)


print()
print(
    "Artificial zero filling:"
)

print(
    "  NOT USED"
)


print()
print(
    "Final ML rows:"
)

print(
    f"  {len(final_df):,}"
)


# ======================================================================
# SUCCESS
# ======================================================================

print()
print("=" * 70)
print("SARGAWATCH FEATURE COMBINATION COMPLETE")
print("=" * 70)


print()
print(
    "Output:"
)


print(
    os.path.abspath(
        OUTPUT_FILE
    )
)


print()
print(
    "SARGAWATCH_RESULT=COMBINE_COMPLETE"
)


print("=" * 70)