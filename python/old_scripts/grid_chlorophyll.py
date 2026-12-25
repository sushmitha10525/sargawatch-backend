import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

print("==============================================")
print("SARGAWATCH - CHLOROPHYLL TO COMMON GRID")
print("==============================================")

# ==========================================================
# FILES
# ==========================================================

GRID_FILE = (
    "processed_data/"
    "sargawatch_common_grid.csv"
)

CHL_FILE = (
    "processed_data/"
    "chlorophyll_clean.csv"
)

OUTPUT_FILE = (
    "processed_data/"
    "sargawatch_grid_chlorophyll.csv"
)

# ==========================================================
# MATCHING SETTINGS
# ==========================================================

MAX_DISTANCE = 0.10

# ==========================================================
# CHECK FILES
# ==========================================================

print("\nChecking input files...")

if not os.path.exists(GRID_FILE):
    raise FileNotFoundError(
        f"Common grid not found: {GRID_FILE}"
    )

if not os.path.exists(CHL_FILE):
    raise FileNotFoundError(
        f"Chlorophyll file not found: {CHL_FILE}"
    )

print(f"✅ {GRID_FILE}")
print(f"✅ {CHL_FILE}")

# ==========================================================
# LOAD COMMON GRID
# ==========================================================

print("\n==============================================")
print("LOADING COMMON GRID")
print("==============================================")

grid_df = pd.read_csv(GRID_FILE)

print(
    f"Grid points: {len(grid_df):,}"
)

print(
    f"Latitude: "
    f"{grid_df['latitude'].min()} "
    f"to "
    f"{grid_df['latitude'].max()}"
)

print(
    f"Longitude: "
    f"{grid_df['longitude'].min()} "
    f"to "
    f"{grid_df['longitude'].max()}"
)

# ==========================================================
# LOAD CHLOROPHYLL
# ==========================================================

print("\n==============================================")
print("LOADING CHLOROPHYLL")
print("==============================================")

chl_df = pd.read_csv(CHL_FILE)

print("Columns:")
print(list(chl_df.columns))

required_columns = [
    "latitude",
    "longitude",
    "chlorophyll"
]

for column in required_columns:

    if column not in chl_df.columns:
        raise ValueError(
            f"Missing column: {column}"
        )

chl_df = chl_df[
    required_columns
].copy()

# ==========================================================
# CLEAN DATA
# ==========================================================

for column in required_columns:

    chl_df[column] = pd.to_numeric(
        chl_df[column],
        errors="coerce"
    )

chl_df = chl_df.replace(
    [np.inf, -np.inf],
    np.nan
)

chl_df = chl_df.dropna(
    subset=required_columns
)

print(
    f"Valid chlorophyll points: "
    f"{len(chl_df):,}"
)

print(
    f"Latitude: "
    f"{chl_df['latitude'].min()} "
    f"to "
    f"{chl_df['latitude'].max()}"
)

print(
    f"Longitude: "
    f"{chl_df['longitude'].min()} "
    f"to "
    f"{chl_df['longitude'].max()}"
)

# ==========================================================
# BUILD SPATIAL TREE
# ==========================================================

print("\n==============================================")
print("BUILDING CHLOROPHYLL SPATIAL INDEX")
print("==============================================")

chl_points = np.column_stack(
    [
        chl_df["latitude"].values,
        chl_df["longitude"].values
    ]
)

grid_points = np.column_stack(
    [
        grid_df["latitude"].values,
        grid_df["longitude"].values
    ]
)

tree = cKDTree(chl_points)

print("✅ Spatial index created")

# ==========================================================
# MATCH CHLOROPHYLL
# ==========================================================

print("\n==============================================")
print("MATCHING CHLOROPHYLL TO COMMON GRID")
print("==============================================")

distances, indices = tree.query(
    grid_points,
    k=1
)

valid_matches = (
    distances <= MAX_DISTANCE
)

print(
    f"Maximum allowed distance: "
    f"{MAX_DISTANCE} degree"
)

print(
    f"Matched grid points: "
    f"{valid_matches.sum():,}"
)

print(
    f"Unmatched grid points: "
    f"{(~valid_matches).sum():,}"
)

if valid_matches.any():

    print(
        f"Nearest distance: "
        f"{distances[valid_matches].min()}"
    )

    print(
        f"Maximum accepted distance: "
        f"{distances[valid_matches].max()}"
    )

# ==========================================================
# CREATE RESULT
# ==========================================================

print("\n==============================================")
print("CREATING CHLOROPHYLL GRID")
print("==============================================")

result_df = grid_df.copy()

result_df["chlorophyll"] = np.nan

result_df.loc[
    valid_matches,
    "chlorophyll"
] = chl_df.iloc[
    indices[valid_matches]
]["chlorophyll"].values

# ==========================================================
# NORMALIZE CHLOROPHYLL
# ==========================================================

print("\nCalculating chlorophyll normalization...")

valid_chl = (
    result_df["chlorophyll"].notna()
)

result_df["chlorophyll_normalized"] = np.nan

if valid_chl.any():

    chl_min = result_df.loc[
        valid_chl,
        "chlorophyll"
    ].min()

    chl_max = result_df.loc[
        valid_chl,
        "chlorophyll"
    ].max()

    if chl_max > chl_min:

        result_df.loc[
            valid_chl,
            "chlorophyll_normalized"
        ] = (
            result_df.loc[
                valid_chl,
                "chlorophyll"
            ] - chl_min
        ) / (
            chl_max - chl_min
        )

    else:

        result_df.loc[
            valid_chl,
            "chlorophyll_normalized"
        ] = 0.0

# ==========================================================
# SAVE
# ==========================================================

print("\n==============================================")
print("SAVING CHLOROPHYLL GRID")
print("==============================================")

result_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    f"\n✅ Chlorophyll grid saved:"
)

print(
    os.path.abspath(OUTPUT_FILE)
)

print(
    f"\nTotal grid points: "
    f"{len(result_df):,}"
)

print(
    f"Valid chlorophyll: "
    f"{result_df['chlorophyll'].notna().sum():,}"
)

print(
    f"Missing chlorophyll: "
    f"{result_df['chlorophyll'].isna().sum():,}"
)

print("\nFirst 5 rows:")

print(
    result_df.head()
)

# ==========================================================
# COMPLETE
# ==========================================================

print("\n==============================================")
print("✅ CHLOROPHYLL GRID COMPLETE")
print("==============================================")

print(
    "\nSARGAWATCH_RESULT="
    "CHLOROPHYLL_GRID_COMPLETE"
)