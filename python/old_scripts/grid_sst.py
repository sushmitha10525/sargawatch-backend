import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

print("==============================================")
print("SARGAWATCH - SST TO COMMON GRID")
print("==============================================")

GRID_FILE = (
    "processed_data/"
    "sargawatch_common_grid.csv"
)

SST_FILE = (
    "datasets/sst/"
    "sst_clean.csv"
)

OUTPUT_FILE = (
    "processed_data/"
    "sargawatch_grid_sst.csv"
)

MAX_DISTANCE = 0.10

# ----------------------------------------------------------
# CHECK FILES
# ----------------------------------------------------------

print("\nChecking files...")

if not os.path.exists(GRID_FILE):
    raise FileNotFoundError(GRID_FILE)

if not os.path.exists(SST_FILE):
    raise FileNotFoundError(SST_FILE)

print(f"✅ {GRID_FILE}")
print(f"✅ {SST_FILE}")

# ----------------------------------------------------------
# LOAD GRID
# ----------------------------------------------------------

grid_df = pd.read_csv(GRID_FILE)

print(
    f"\nGrid points: {len(grid_df):,}"
)

# ----------------------------------------------------------
# LOAD SST
# ----------------------------------------------------------

print("\nLoading SST...")

sst_df = pd.read_csv(SST_FILE)

print("Columns:")
print(list(sst_df.columns))

required = [
    "latitude",
    "longitude",
    "sst"
]

for column in required:

    if column not in sst_df.columns:
        raise ValueError(
            f"Missing SST column: {column}"
        )

sst_df = sst_df[required].copy()

for column in required:

    sst_df[column] = pd.to_numeric(
        sst_df[column],
        errors="coerce"
    )

sst_df = sst_df.replace(
    [np.inf, -np.inf],
    np.nan
)

sst_df = sst_df.dropna(
    subset=required
)

print(
    f"Valid SST points: {len(sst_df):,}"
)

# ----------------------------------------------------------
# SPATIAL TREE
# ----------------------------------------------------------

source_points = np.column_stack(
    [
        sst_df["latitude"].values,
        sst_df["longitude"].values
    ]
)

grid_points = np.column_stack(
    [
        grid_df["latitude"].values,
        grid_df["longitude"].values
    ]
)

tree = cKDTree(source_points)

print("\nMatching SST...")

distances, indices = tree.query(
    grid_points,
    k=1
)

valid_matches = (
    distances <= MAX_DISTANCE
)

print(
    f"Matched grid points: "
    f"{valid_matches.sum():,}"
)

print(
    f"Unmatched grid points: "
    f"{(~valid_matches).sum():,}"
)

# ----------------------------------------------------------
# CREATE OUTPUT
# ----------------------------------------------------------

result = grid_df.copy()

result["sst"] = np.nan

result.loc[
    valid_matches,
    "sst"
] = sst_df.iloc[
    indices[valid_matches]
]["sst"].values

# ----------------------------------------------------------
# SAVE
# ----------------------------------------------------------

result.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n==============================================")
print("SST GRID SAVED")
print("==============================================")

print(
    os.path.abspath(OUTPUT_FILE)
)

print(
    f"Total grid points: {len(result):,}"
)

print(
    f"Valid SST: "
    f"{result['sst'].notna().sum():,}"
)

print(
    f"Missing SST: "
    f"{result['sst'].isna().sum():,}"
)

print("\n==============================================")
print("✅ STEP 4 COMPLETE")
print("==============================================")