import os
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

print("==============================================")
print("SARGAWATCH - TURBIDITY TO COMMON GRID")
print("==============================================")

GRID_FILE = "processed_data/sargawatch_common_grid.csv"

TURB_FILE = (
    "processed_data/"
    "indian_ocean_turbidity_processed.nc"
)

OUTPUT_FILE = (
    "processed_data/"
    "sargawatch_grid_turbidity.csv"
)

MAX_DISTANCE = 0.10

# ----------------------------------------------------------
# CHECK FILES
# ----------------------------------------------------------

print("\nChecking files...")

if not os.path.exists(GRID_FILE):
    raise FileNotFoundError(GRID_FILE)

if not os.path.exists(TURB_FILE):
    raise FileNotFoundError(TURB_FILE)

print(f"✅ {GRID_FILE}")
print(f"✅ {TURB_FILE}")

# ----------------------------------------------------------
# LOAD GRID
# ----------------------------------------------------------

print("\nLoading common grid...")

grid_df = pd.read_csv(GRID_FILE)

print(
    f"Grid points: {len(grid_df):,}"
)

# ----------------------------------------------------------
# LOAD TURBIDITY
# ----------------------------------------------------------

print("\nLoading turbidity dataset...")

ds = xr.open_dataset(TURB_FILE)

kd = ds["Kd_490"].values
lat = ds["latitude"].values
lon = ds["longitude"].values

print(f"Kd_490 shape: {kd.shape}")

# Flatten
kd_flat = kd.ravel()
lat_flat = lat.ravel()
lon_flat = lon.ravel()

valid = (
    np.isfinite(kd_flat)
    & np.isfinite(lat_flat)
    & np.isfinite(lon_flat)
)

kd_flat = kd_flat[valid]
lat_flat = lat_flat[valid]
lon_flat = lon_flat[valid]

print(
    f"Valid Kd_490 points: {len(kd_flat):,}"
)

# ----------------------------------------------------------
# BUILD TREE
# ----------------------------------------------------------

source_points = np.column_stack(
    [lat_flat, lon_flat]
)

grid_points = np.column_stack(
    [
        grid_df["latitude"].values,
        grid_df["longitude"].values
    ]
)

tree = cKDTree(source_points)

print("\nMatching turbidity...")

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

result["Kd_490"] = np.nan

result.loc[
    valid_matches,
    "Kd_490"
] = kd_flat[
    indices[valid_matches]
]

# ----------------------------------------------------------
# SAVE
# ----------------------------------------------------------

result.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n==============================================")
print("TURBIDITY GRID SAVED")
print("==============================================")

print(
    os.path.abspath(OUTPUT_FILE)
)

print(
    f"Total grid points: {len(result):,}"
)

print(
    f"Valid Kd_490: "
    f"{result['Kd_490'].notna().sum():,}"
)

print(
    f"Missing Kd_490: "
    f"{result['Kd_490'].isna().sum():,}"
)

ds.close()

print("\n==============================================")
print("✅ STEP 3 COMPLETE")
print("==============================================")