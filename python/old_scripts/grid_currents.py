import os
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

print("==============================================")
print("SARGAWATCH - CURRENT TO COMMON GRID")
print("==============================================")

GRID_FILE = (
    "processed_data/"
    "sargawatch_common_grid.csv"
)

CURRENT_FILE = (
    "processed_data/"
    "indian_ocean_currents_processed.nc"
)

OUTPUT_FILE = (
    "processed_data/"
    "sargawatch_grid_currents.csv"
)

MAX_DISTANCE = 0.10

# ----------------------------------------------------------
# CHECK FILES
# ----------------------------------------------------------

if not os.path.exists(GRID_FILE):
    raise FileNotFoundError(GRID_FILE)

if not os.path.exists(CURRENT_FILE):
    raise FileNotFoundError(CURRENT_FILE)

print(f"✅ {GRID_FILE}")
print(f"✅ {CURRENT_FILE}")

# ----------------------------------------------------------
# LOAD GRID
# ----------------------------------------------------------

grid_df = pd.read_csv(GRID_FILE)

print(
    f"\nGrid points: {len(grid_df):,}"
)

# ----------------------------------------------------------
# LOAD CURRENT DATA
# ----------------------------------------------------------

print("\nLoading ocean currents...")

ds = xr.open_dataset(CURRENT_FILE)

print(ds)

if "current_speed" not in ds:
    raise ValueError(
        "current_speed not found"
    )

speed = ds["current_speed"]

# Handle extra dimensions
while speed.ndim > 2:
    speed = speed.isel(
        {
            speed.dims[0]: 0
        }
    )

speed_values = speed.values

lat_values = ds["latitude"].values
lon_values = ds["longitude"].values

lon_grid, lat_grid = np.meshgrid(
    lon_values,
    lat_values
)

speed_flat = speed_values.ravel()
lat_flat = lat_grid.ravel()
lon_flat = lon_grid.ravel()

valid = (
    np.isfinite(speed_flat)
    & np.isfinite(lat_flat)
    & np.isfinite(lon_flat)
)

speed_flat = speed_flat[valid]
lat_flat = lat_flat[valid]
lon_flat = lon_flat[valid]

print(
    f"Valid current points: "
    f"{len(speed_flat):,}"
)

# ----------------------------------------------------------
# MATCH
# ----------------------------------------------------------

source_points = np.column_stack(
    [
        lat_flat,
        lon_flat
    ]
)

grid_points = np.column_stack(
    [
        grid_df["latitude"].values,
        grid_df["longitude"].values
    ]
)

tree = cKDTree(source_points)

print("\nMatching ocean currents...")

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
# OUTPUT
# ----------------------------------------------------------

result = grid_df.copy()

result["current_speed"] = np.nan

result.loc[
    valid_matches,
    "current_speed"
] = speed_flat[
    indices[valid_matches]
]

result.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n==============================================")
print("CURRENT GRID SAVED")
print("==============================================")

print(
    os.path.abspath(OUTPUT_FILE)
)

print(
    f"Total grid points: {len(result):,}"
)

print(
    f"Valid current speed: "
    f"{result['current_speed'].notna().sum():,}"
)

print(
    f"Missing current speed: "
    f"{result['current_speed'].isna().sum():,}"
)

ds.close()

print("\n==============================================")
print("✅ STEP 5 COMPLETE")
print("==============================================")