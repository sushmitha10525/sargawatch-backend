import os
import numpy as np
import pandas as pd

print("==============================================")
print("SARGAWATCH - CREATE OVERLAP COMMON GRID")
print("==============================================")

# ==========================================================
# USABLE SPATIAL OVERLAP
# ==========================================================
# This region is covered by the chlorophyll + turbidity data.

LAT_MIN = 11.95
LAT_MAX = 15.37

LON_MIN = 50.45
LON_MAX = 54.17

# ==========================================================
# COMMON GRID RESOLUTION
# ==========================================================
# 0.1 degree gives a better balance between:
# - spatial accuracy
# - feature overlap
# - number of ML training points

RESOLUTION = 0.10

OUTPUT_DIR = "processed_data"

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "sargawatch_common_grid.csv"
)

# ==========================================================
# CREATE OUTPUT DIRECTORY
# ==========================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

# ==========================================================
# CREATE LATITUDE / LONGITUDE GRID
# ==========================================================

print("\nCreating common grid...")

latitudes = np.arange(
    LAT_MIN,
    LAT_MAX + (RESOLUTION / 2),
    RESOLUTION
)

longitudes = np.arange(
    LON_MIN,
    LON_MAX + (RESOLUTION / 2),
    RESOLUTION
)

# Prevent floating-point values such as:
# 54.10000000000001

latitudes = np.round(
    latitudes,
    2
)

longitudes = np.round(
    longitudes,
    2
)

# ==========================================================
# CREATE 2D GRID
# ==========================================================

lon_grid, lat_grid = np.meshgrid(
    longitudes,
    latitudes
)

grid = pd.DataFrame({
    "latitude": lat_grid.ravel(),
    "longitude": lon_grid.ravel()
})

# ==========================================================
# REMOVE DUPLICATES
# ==========================================================

grid = grid.drop_duplicates(
    subset=["latitude", "longitude"]
).reset_index(
    drop=True
)

# ==========================================================
# SAVE GRID
# ==========================================================

grid.to_csv(
    OUTPUT_FILE,
    index=False
)

# ==========================================================
# DISPLAY RESULTS
# ==========================================================

print("\n==============================================")
print("COMMON GRID CREATED")
print("==============================================")

print(
    f"Latitude range : "
    f"{grid['latitude'].min()} "
    f"to "
    f"{grid['latitude'].max()}"
)

print(
    f"Longitude range: "
    f"{grid['longitude'].min()} "
    f"to "
    f"{grid['longitude'].max()}"
)

print(
    f"Resolution     : "
    f"{RESOLUTION} degree"
)

print(
    f"Grid points    : "
    f"{len(grid):,}"
)

print("\nSaved:")
print(
    os.path.abspath(OUTPUT_FILE)
)

print("\nFirst 10 rows:")
print(
    grid.head(10)
)

print("\n==============================================")
print("GRID VALIDATION")
print("==============================================")

print(
    f"Latitude values : "
    f"{len(latitudes)}"
)

print(
    f"Longitude values: "
    f"{len(longitudes)}"
)

expected_points = (
    len(latitudes) *
    len(longitudes)
)

print(
    f"Expected points : "
    f"{expected_points:,}"
)

print(
    f"Actual points   : "
    f"{len(grid):,}"
)

if len(grid) == expected_points:

    print(
        "✅ Grid point count is correct"
    )

else:

    print(
        "⚠️ Grid point count differs "
        "from expected count"
    )

print("\n==============================================")
print("STEP 2A — COMMON GRID COMPLETE")
print("==============================================")

print(
    "\nSARGAWATCH_RESULT="
    "COMMON_GRID_COMPLETE"
)