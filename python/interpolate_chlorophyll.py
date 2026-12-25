import os
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


# ======================================================================
# SARGAWATCH
# REAL CHLOROPHYLL GRID RECOVERY
# ======================================================================
#
# PURPOSE
# -------
# Recover chlorophyll values on the EXISTING common grid using
# REAL chlorophyll observations only.
#
# SCIENTIFIC SAFETY
# -----------------
# - No synthetic observations
# - No random values
# - No mean/median imputation for missing grid cells
# - No missing-to-zero conversion
# - No labels created
# - No labels modified
# - No threshold labels
# - No distant observations used
#
# RECOVERY METHOD
# ---------------
# A common-grid point receives a chlorophyll value ONLY when the
# nearest REAL chlorophyll observation is within NEAREST_MAX_DISTANCE.
#
# Unresolved grid cells remain NaN.
#
# ======================================================================


print("=" * 70)
print("SARGAWATCH - REAL CHLOROPHYLL GRID RECOVERY")
print("=" * 70)


# ======================================================================
# 1. BASE DIRECTORY
# ======================================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "processed_data"
)


# ======================================================================
# 2. FILES
# ======================================================================

GRID_FILE = os.path.join(
    PROCESSED_DIR,
    "sargawatch_common_grid.csv"
)

CHL_FILE = os.path.join(
    PROCESSED_DIR,
    "chlorophyll_clean.csv"
)

OUTPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "sargawatch_grid_chlorophyll.csv"
)


# ======================================================================
# 3. SETTINGS
# ======================================================================

# Maximum allowed distance between a common-grid point and the
# nearest REAL chlorophyll observation.
#
# This is approximately expressed in latitude/longitude degrees.
#
# 0.15 degrees is approximately 16.7 km in the north/south
# direction.
#
# IMPORTANT:
# We intentionally keep this conservative.
#
NEAREST_MAX_DISTANCE = 0.15


# ======================================================================
# 4. CHECK INPUT FILES
# ======================================================================

print()
print("=" * 70)
print("1. CHECKING INPUT FILES")
print("=" * 70)

print()
print("Common grid:")
print(GRID_FILE)


if not os.path.exists(GRID_FILE):

    print()
    print("ERROR: Common grid not found.")

    print()
    print("Expected:")
    print(GRID_FILE)

    print()
    print("SARGAWATCH_RESULT=COMMON_GRID_NOT_FOUND")

    sys.exit(1)


print()
print("PASS: Common grid found.")

print()
print("Chlorophyll:")
print(CHL_FILE)


if not os.path.exists(CHL_FILE):

    print()
    print("ERROR: Chlorophyll dataset not found.")

    print()
    print("Expected:")
    print(CHL_FILE)

    print()
    print("SARGAWATCH_RESULT=CHLOROPHYLL_DATA_NOT_FOUND")

    sys.exit(1)


print()
print("PASS: Chlorophyll dataset found.")


# ======================================================================
# 5. LOAD COMMON GRID
# ======================================================================

print()
print("=" * 70)
print("2. LOADING COMMON GRID")
print("=" * 70)


grid = pd.read_csv(
    GRID_FILE
)


required_grid_columns = [
    "latitude",
    "longitude"
]


missing_grid_columns = [
    c
    for c in required_grid_columns
    if c not in grid.columns
]


if missing_grid_columns:

    raise ValueError(
        "Common grid is missing columns: "
        + str(missing_grid_columns)
    )


# ----------------------------------------------------------------------
# Convert coordinates to numeric
# ----------------------------------------------------------------------

grid["latitude"] = pd.to_numeric(
    grid["latitude"],
    errors="coerce"
)

grid["longitude"] = pd.to_numeric(
    grid["longitude"],
    errors="coerce"
)


# ----------------------------------------------------------------------
# Remove invalid coordinates only
# ----------------------------------------------------------------------

grid = grid.dropna(
    subset=[
        "latitude",
        "longitude"
    ]
).copy()


# ----------------------------------------------------------------------
# Remove duplicate grid coordinates
# ----------------------------------------------------------------------

grid = grid.drop_duplicates(
    subset=[
        "latitude",
        "longitude"
    ]
).reset_index(
    drop=True
)


print()
print(
    f"Common grid points: "
    f"{len(grid):,}"
)

print(
    f"Grid latitude : "
    f"{grid['latitude'].min()} "
    f"to "
    f"{grid['latitude'].max()}"
)

print(
    f"Grid longitude: "
    f"{grid['longitude'].min()} "
    f"to "
    f"{grid['longitude'].max()}"
)


if len(grid) == 0:

    raise ValueError(
        "Common grid contains no valid coordinates."
    )


# ======================================================================
# 6. LOAD REAL CHLOROPHYLL OBSERVATIONS
# ======================================================================

print()
print("=" * 70)
print("3. LOADING REAL CHLOROPHYLL OBSERVATIONS")
print("=" * 70)


chl = pd.read_csv(
    CHL_FILE
)


print()
print(
    f"Chlorophyll rows loaded: "
    f"{len(chl):,}"
)


print()
print("Columns:")
print(
    list(chl.columns)
)


# ======================================================================
# 7. IDENTIFY CHLOROPHYLL COLUMNS
# ======================================================================

lat_candidates = [
    "latitude",
    "lat",
    "Latitude",
    "LATITUDE"
]

lon_candidates = [
    "longitude",
    "lon",
    "Longitude",
    "LONGITUDE"
]

chl_candidates = [
    "chlorophyll",
    "chlor_a",
    "chlor_a_mean",
    "chl",
    "chlorophyll_a"
]


lat_col = next(
    (
        c
        for c in lat_candidates
        if c in chl.columns
    ),
    None
)


lon_col = next(
    (
        c
        for c in lon_candidates
        if c in chl.columns
    ),
    None
)


chl_col = next(
    (
        c
        for c in chl_candidates
        if c in chl.columns
    ),
    None
)


if lat_col is None:

    raise ValueError(
        "Latitude column not found in chlorophyll dataset."
    )


if lon_col is None:

    raise ValueError(
        "Longitude column not found in chlorophyll dataset."
    )


if chl_col is None:

    raise ValueError(
        "Chlorophyll value column not found in chlorophyll dataset."
    )


print()
print("Detected columns:")

print(
    "Latitude   :",
    lat_col
)

print(
    "Longitude  :",
    lon_col
)

print(
    "Chlorophyll:",
    chl_col
)


# ======================================================================
# 8. CLEAN REAL CHLOROPHYLL OBSERVATIONS
# ======================================================================

print()
print("=" * 70)
print("4. CLEANING REAL CHLOROPHYLL OBSERVATIONS")
print("=" * 70)


chl = chl[
    [
        lat_col,
        lon_col,
        chl_col
    ]
].copy()


chl.columns = [
    "latitude",
    "longitude",
    "chlorophyll"
]


# ----------------------------------------------------------------------
# Numeric conversion
# ----------------------------------------------------------------------

chl["latitude"] = pd.to_numeric(
    chl["latitude"],
    errors="coerce"
)

chl["longitude"] = pd.to_numeric(
    chl["longitude"],
    errors="coerce"
)

chl["chlorophyll"] = pd.to_numeric(
    chl["chlorophyll"],
    errors="coerce"
)


# ----------------------------------------------------------------------
# Remove infinity
# ----------------------------------------------------------------------

chl = chl.replace(
    [np.inf, -np.inf],
    np.nan
)


# ----------------------------------------------------------------------
# Remove observations without real coordinates/value
# ----------------------------------------------------------------------

chl = chl.dropna(
    subset=[
        "latitude",
        "longitude",
        "chlorophyll"
    ]
).copy()


print()
print(
    f"Valid real observations: "
    f"{len(chl):,}"
)


if len(chl) == 0:

    raise ValueError(
        "No valid real chlorophyll observations available."
    )


# ======================================================================
# 9. LIMIT OBSERVATIONS TO COMMON-GRID REGION
# ======================================================================

print()
print("=" * 70)
print("5. MATCHING CHLOROPHYLL TO COMMON-GRID REGION")
print("=" * 70)


grid_lat_min = grid["latitude"].min()
grid_lat_max = grid["latitude"].max()

grid_lon_min = grid["longitude"].min()
grid_lon_max = grid["longitude"].max()


inside_grid_region = (
    (chl["latitude"] >= grid_lat_min)
    &
    (chl["latitude"] <= grid_lat_max)
    &
    (chl["longitude"] >= grid_lon_min)
    &
    (chl["longitude"] <= grid_lon_max)
)


chl = chl.loc[
    inside_grid_region
].copy()


print()
print(
    "Real observations inside common-grid bounds:",
    f"{len(chl):,}"
)


print()
print(
    f"Chlorophyll latitude: "
    f"{chl['latitude'].min()} "
    f"to "
    f"{chl['latitude'].max()}"
)


print(
    f"Chlorophyll longitude: "
    f"{chl['longitude'].min()} "
    f"to "
    f"{chl['longitude'].max()}"
)


if len(chl) == 0:

    raise ValueError(
        "No real chlorophyll observations overlap "
        "the common-grid region."
    )


# ======================================================================
# 10. REMOVE DUPLICATE REAL COORDINATES
# ======================================================================

print()
print("=" * 70)
print("6. PREPARING REAL OBSERVATION POINTS")
print("=" * 70)


before_duplicates = len(chl)


# If multiple records have exactly the same coordinate,
# they are collapsed to one observed value.
#
# This does NOT fill missing spatial locations.
# It only removes exact coordinate duplication.

chl = (
    chl
    .groupby(
        [
            "latitude",
            "longitude"
        ],
        as_index=False
    )["chlorophyll"]
    .mean()
)


print()
print(
    f"Real observations before coordinate grouping: "
    f"{before_duplicates:,}"
)


print(
    f"Unique real coordinates: "
    f"{len(chl):,}"
)


if len(chl) == 0:

    raise ValueError(
        "No unique real chlorophyll coordinates available."
    )


# ======================================================================
# 11. PREPARE SOURCE AND TARGET POINTS
# ======================================================================

source_points = chl[
    [
        "latitude",
        "longitude"
    ]
].to_numpy(
    dtype=float
)


source_values = chl[
    "chlorophyll"
].to_numpy(
    dtype=float
)


target_points = grid[
    [
        "latitude",
        "longitude"
    ]
].to_numpy(
    dtype=float
)


# ======================================================================
# 12. BUILD REAL OBSERVATION KD TREE
# ======================================================================

print()
print("=" * 70)
print("7. BUILDING REAL OBSERVATION SPATIAL INDEX")
print("=" * 70)


tree = cKDTree(
    source_points
)


# ======================================================================
# 13. CHECK REAL SPATIAL COVERAGE
# ======================================================================

print()
print("=" * 70)
print("8. CHECKING REAL SPATIAL COVERAGE")
print("=" * 70)


nearest_distances, nearest_indices = tree.query(
    target_points,
    k=1
)


print()
print(
    f"Nearest distance <= 0.05° : "
    f"{(nearest_distances <= 0.05).sum():,}"
)


print(
    f"Nearest distance <= 0.10° : "
    f"{(nearest_distances <= 0.10).sum():,}"
)


print(
    f"Nearest distance <= 0.15° : "
    f"{(nearest_distances <= 0.15).sum():,}"
)


print(
    f"Nearest distance <= 0.20° : "
    f"{(nearest_distances <= 0.20).sum():,}"
)


print(
    f"Nearest distance <= 0.30° : "
    f"{(nearest_distances <= 0.30).sum():,}"
)


print(
    f"Maximum nearest distance: "
    f"{nearest_distances.max():.6f}°"
)


# ======================================================================
# 14. CREATE OUTPUT GRID
# ======================================================================

print()
print("=" * 70)
print("9. RECOVERING CHLOROPHYLL ON COMMON GRID")
print("=" * 70)


output = grid.copy()


# ----------------------------------------------------------------------
# Numeric environmental column
# ----------------------------------------------------------------------

output["chlorophyll"] = np.nan


# ----------------------------------------------------------------------
# IMPORTANT FIX:
#
# This is a TEXT column.
#
# Using np.nan alone causes pandas to create float64 dtype.
# Later assigning "REAL_NEAREST_OBSERVATION" then produces:
#
# TypeError:
# Invalid value 'REAL_NEAREST_OBSERVATION' for dtype 'float64'
#
# Therefore explicitly create this column as object dtype.
# ----------------------------------------------------------------------

output["chlorophyll_recovery_method"] = pd.Series(
    pd.NA,
    index=output.index,
    dtype="object"
)


# ----------------------------------------------------------------------
# Numeric audit column
# ----------------------------------------------------------------------

output["chlorophyll_source_distance_deg"] = np.nan


# ======================================================================
# 15. VALID REAL SPATIAL MATCHES
# ======================================================================

valid_nearest = (
    nearest_distances
    <= NEAREST_MAX_DISTANCE
)


print()
print(
    "Grid points within allowed real-observation distance:",
    f"{valid_nearest.sum():,}"
)


print(
    "Grid points still unresolved:",
    f"{(~valid_nearest).sum():,}"
)


# ======================================================================
# 16. ASSIGN REAL NEAREST OBSERVATIONS
# ======================================================================

valid_target_indices = np.where(
    valid_nearest
)[0]


valid_source_indices = nearest_indices[
    valid_nearest
]


if len(valid_target_indices) > 0:

    # --------------------------------------------------------------
    # REAL chlorophyll values
    # --------------------------------------------------------------

    output.loc[
        valid_target_indices,
        "chlorophyll"
    ] = source_values[
        valid_source_indices
    ]


    # --------------------------------------------------------------
    # REAL recovery method
    # --------------------------------------------------------------

    output.loc[
        valid_target_indices,
        "chlorophyll_recovery_method"
    ] = "REAL_NEAREST_OBSERVATION"


    # --------------------------------------------------------------
    # Spatial distance audit
    # --------------------------------------------------------------

    output.loc[
        valid_target_indices,
        "chlorophyll_source_distance_deg"
    ] = nearest_distances[
        valid_nearest
    ]


# ======================================================================
# 17. REPORT RECOVERY
# ======================================================================

valid_count = output[
    "chlorophyll"
].notna().sum()


missing_count = output[
    "chlorophyll"
].isna().sum()


print()
print(
    f"Real chlorophyll recovered: "
    f"{valid_count:,}"
)


print(
    f"Chlorophyll unresolved: "
    f"{missing_count:,}"
)


# ======================================================================
# 18. VERIFY RECOVERY METHOD
# ======================================================================

print()
print("=" * 70)
print("10. VERIFYING RECOVERY METHODS")
print("=" * 70)


method_counts = (
    output[
        "chlorophyll_recovery_method"
    ]
    .value_counts(
        dropna=False
    )
)


print()
print(
    method_counts.to_string()
)


# ======================================================================
# 19. VERIFY NO DISTANT VALUES WERE ASSIGNED
# ======================================================================

recovered_distances = output.loc[
    output["chlorophyll"].notna(),
    "chlorophyll_source_distance_deg"
]


if len(recovered_distances) > 0:

    maximum_recovered_distance = (
        recovered_distances.max()
    )


    print()
    print(
        "Maximum distance used for recovered values:",
        f"{maximum_recovered_distance:.6f}°"
    )


    if (
        maximum_recovered_distance
        > NEAREST_MAX_DISTANCE
    ):

        raise RuntimeError(
            "SCIENTIFIC SAFETY FAILURE: "
            "A recovered value exceeds the permitted "
            "nearest-observation distance."
        )


# ======================================================================
# 20. CHLOROPHYLL NORMALIZATION
# ======================================================================

print()
print("=" * 70)
print("11. CALCULATING CHLOROPHYLL NORMALIZATION")
print("=" * 70)


output[
    "chlorophyll_normalized"
] = np.nan


valid_chl = output[
    "chlorophyll"
].notna()


if valid_chl.any():

    chl_min = output.loc[
        valid_chl,
        "chlorophyll"
    ].min()


    chl_max = output.loc[
        valid_chl,
        "chlorophyll"
    ].max()


    print()
    print(
        f"Real chlorophyll minimum: "
        f"{chl_min}"
    )


    print(
        f"Real chlorophyll maximum: "
        f"{chl_max}"
    )


    if chl_max > chl_min:

        output.loc[
            valid_chl,
            "chlorophyll_normalized"
        ] = (
            output.loc[
                valid_chl,
                "chlorophyll"
            ] - chl_min
        ) / (
            chl_max - chl_min
        )


# ======================================================================
# 21. SAVE OUTPUT
# ======================================================================

print()
print("=" * 70)
print("12. SAVING REAL CHLOROPHYLL GRID")
print("=" * 70)


os.makedirs(
    PROCESSED_DIR,
    exist_ok=True
)


output.to_csv(
    OUTPUT_FILE,
    index=False
)


print()
print("Saved:")


print(
    os.path.abspath(
        OUTPUT_FILE
    )
)


# ======================================================================
# 22. FINAL STATISTICS
# ======================================================================

valid_count = output[
    "chlorophyll"
].notna().sum()


missing_count = output[
    "chlorophyll"
].isna().sum()


coverage_percentage = (
    100.0
    * valid_count
    / len(output)
)


print()
print("=" * 70)
print("13. FINAL CHLOROPHYLL COVERAGE")
print("=" * 70)


print()
print(
    f"Total common-grid points : "
    f"{len(output):,}"
)


print(
    f"Real chlorophyll values  : "
    f"{valid_count:,}"
)


print(
    f"Unresolved chlorophyll   : "
    f"{missing_count:,}"
)


print(
    f"Coverage percentage      : "
    f"{coverage_percentage:.2f}%"
)


# ======================================================================
# 23. FINAL SAFETY CHECKS
# ======================================================================

print()
print("=" * 70)
print("14. SCIENTIFIC SAFETY CHECK")
print("=" * 70)


# ----------------------------------------------------------------------
# Check that every recovered value has a real source distance
# ----------------------------------------------------------------------

recovered_without_distance = (
    output["chlorophyll"].notna()
    &
    output["chlorophyll_source_distance_deg"].isna()
).sum()


# ----------------------------------------------------------------------
# Check that every recovered value has a recovery method
# ----------------------------------------------------------------------

recovered_without_method = (
    output["chlorophyll"].notna()
    &
    output["chlorophyll_recovery_method"].isna()
).sum()


# ----------------------------------------------------------------------
# Check unresolved cells remain missing
# ----------------------------------------------------------------------

unresolved_with_value = (
    output["chlorophyll"].isna()
    &
    output["chlorophyll_recovery_method"].notna()
).sum()


print()
print(
    "Synthetic values created : NO"
)


print(
    "Random values created    : NO"
)


print(
    "Mean/median imputation   : NO"
)


print(
    "Missing-to-zero          : NO"
)


print(
    "Threshold labels         : NO"
)


print(
    "Labels modified          : NO"
)


print(
    "Only real chlorophyll observations used: YES"
)


print()
print(
    "Recovered values without source distance:",
    recovered_without_distance
)


print(
    "Recovered values without recovery method:",
    recovered_without_method
)


print(
    "Unresolved cells incorrectly marked recovered:",
    unresolved_with_value
)


# ----------------------------------------------------------------------
# Safety failure checks
# ----------------------------------------------------------------------

if recovered_without_distance != 0:

    raise RuntimeError(
        "SCIENTIFIC SAFETY FAILURE: "
        "Recovered chlorophyll value has no source distance."
    )


if recovered_without_method != 0:

    raise RuntimeError(
        "SCIENTIFIC SAFETY FAILURE: "
        "Recovered chlorophyll value has no recovery method."
    )


if unresolved_with_value != 0:

    raise RuntimeError(
        "SCIENTIFIC SAFETY FAILURE: "
        "An unresolved grid cell has a recovery method."
    )


# ======================================================================
# 24. FINAL
# ======================================================================

print()
print("=" * 70)
print("SARGAWATCH CHLOROPHYLL GRID RECOVERY COMPLETE")
print("=" * 70)


print()
print("Output:")


print(
    os.path.abspath(
        OUTPUT_FILE
    )
)


print()
print(
    "SARGAWATCH_RESULT="
    "REAL_CHLOROPHYLL_GRID_RECOVERY_COMPLETE"
)


print("=" * 70)