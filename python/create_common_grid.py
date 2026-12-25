import os
import numpy as np
import pandas as pd

print("==============================================")
print("SARGAWATCH - CREATE INDIAN OCEAN COMMON GRID")
print("==============================================")

# ==========================================================
# SARGAWATCH ML COMMON COVERAGE
# ==========================================================
#
# Common coverage shared by the main ocean datasets:
#
# Latitude  : -30 to 30
# Longitude : 40 to 120
#
# Chlorophyll processing itself can cover a larger region,
# but the ML feature grid must stay inside the coverage
# available for the other ocean variables.
# ==========================================================

LAT_MIN = -30.0
LAT_MAX = 30.0

LON_MIN = 40.0
LON_MAX = 120.0

# ==========================================================
# GRID RESOLUTION
# ==========================================================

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
# CREATE LATITUDE / LONGITUDE VALUES
# ==========================================================

print("\nCreating common grid...")

latitudes = np.arange(
    LAT_MIN,
    LAT_MAX + RESOLUTION / 2,
    RESOLUTION
)

longitudes = np.arange(
    LON_MIN,
    LON_MAX + RESOLUTION / 2,
    RESOLUTION
)

# Avoid floating-point precision problems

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
    subset=[
        "latitude",
        "longitude"
    ]
).reset_index(
    drop=True
)

# ==========================================================
# SAVE
# ==========================================================

grid.to_csv(
    OUTPUT_FILE,
    index=False
)

# ==========================================================
# VALIDATION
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
    f"Latitude points: "
    f"{len(latitudes):,}"
)

print(
    f"Longitude points: "
    f"{len(longitudes):,}"
)

expected_points = (
    len(latitudes) *
    len(longitudes)
)

print(
    f"Expected points: "
    f"{expected_points:,}"
)

print(
    f"Actual points  : "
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

print("\nSaved:")
print(
    os.path.abspath(OUTPUT_FILE)
)

print("\nFirst 10 rows:")
print(
    grid.head(10).to_string(index=False)
)

print("\nLast 10 rows:")
print(
    grid.tail(10).to_string(index=False)
)

print("\n==============================================")
print("STEP 2A — COMMON GRID COMPLETE")
print("==============================================")

print(
    "\nSARGAWATCH_RESULT="
    "COMMON_GRID_COMPLETE"
)