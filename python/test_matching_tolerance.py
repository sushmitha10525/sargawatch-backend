import os
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

print("==============================================")
print("SARGAWATCH - TEST MATCHING TOLERANCES")
print("==============================================")

# ==========================================================
# FILES
# ==========================================================

CHL_FILE = "processed_data/chlorophyll_clean.csv"

TURB_FILE = (
    "processed_data/"
    "indian_ocean_turbidity_processed.nc"
)

SST_FILE = "datasets/sst/sst_clean.csv"

CURRENT_FILE = (
    "processed_data/"
    "indian_ocean_currents_processed.nc"
)

# ==========================================================
# TOLERANCES TO TEST
# ==========================================================

TOLERANCES = [
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.50
]

# ==========================================================
# LOAD CHLOROPHYLL
# ==========================================================

print("\n==============================================")
print("LOADING CHLOROPHYLL")
print("==============================================")

chl = pd.read_csv(CHL_FILE)

chl = chl.dropna(
    subset=[
        "latitude",
        "longitude",
        "chlorophyll"
    ]
).copy()

print(
    f"Valid chlorophyll points: "
    f"{len(chl):,}"
)

# ==========================================================
# LOAD TURBIDITY
# ==========================================================

print("\n==============================================")
print("LOADING TURBIDITY")
print("==============================================")

turb_ds = xr.open_dataset(TURB_FILE)

turb_kd = turb_ds["Kd_490"].values
turb_lat = turb_ds["latitude"].values
turb_lon = turb_ds["longitude"].values

valid_turb = np.isfinite(turb_kd)

turb_lat = turb_lat[valid_turb]
turb_lon = turb_lon[valid_turb]
turb_kd = turb_kd[valid_turb]

print(
    f"Valid turbidity points: "
    f"{len(turb_kd):,}"
)

# ==========================================================
# LOAD SST
# ==========================================================

print("\n==============================================")
print("LOADING SST")
print("==============================================")

sst = pd.read_csv(SST_FILE)

sst = sst.dropna(
    subset=[
        "latitude",
        "longitude",
        "sst"
    ]
).copy()

print(
    f"Valid SST points: "
    f"{len(sst):,}"
)

# ==========================================================
# LOAD CURRENTS
# ==========================================================

print("\n==============================================")
print("LOADING OCEAN CURRENTS")
print("==============================================")

current_ds = xr.open_dataset(CURRENT_FILE)

current_speed = current_ds[
    "current_speed"
].values

current_lat = current_ds[
    "latitude"
].values

current_lon = current_ds[
    "longitude"
].values

# Handle possible 2D arrays
if current_speed.ndim == 2:

    current_lat_grid, current_lon_grid = np.meshgrid(
        current_lat,
        current_lon,
        indexing="ij"
    )

    current_lat = current_lat_grid
    current_lon = current_lon_grid

valid_current = np.isfinite(
    current_speed
)

current_lat = current_lat[
    valid_current
]

current_lon = current_lon[
    valid_current
]

current_speed = current_speed[
    valid_current
]

print(
    f"Valid current points: "
    f"{len(current_speed):,}"
)

# ==========================================================
# BUILD SPATIAL TREES
# ==========================================================

print("\n==============================================")
print("BUILDING SPATIAL INDEXES")
print("==============================================")

chl_coords = np.column_stack(
    (
        chl["latitude"].values,
        chl["longitude"].values
    )
)

turb_coords = np.column_stack(
    (
        turb_lat,
        turb_lon
    )
)

sst_coords = np.column_stack(
    (
        sst["latitude"].values,
        sst["longitude"].values
    )
)

current_coords = np.column_stack(
    (
        current_lat,
        current_lon
    )
)

chl_tree = cKDTree(chl_coords)
turb_tree = cKDTree(turb_coords)
sst_tree = cKDTree(sst_coords)
current_tree = cKDTree(current_coords)

print("✅ Spatial indexes created")

# ==========================================================
# TEST TOLERANCES
# ==========================================================

print("\n==============================================")
print("TESTING MATCHING TOLERANCES")
print("==============================================")

results = []

base_coords = turb_coords

print(
    f"\nBase points: "
    f"{len(base_coords):,}"
)

for tolerance in TOLERANCES:

    print("\n----------------------------------------------")
    print(
        f"Testing tolerance: "
        f"{tolerance:.2f} degree"
    )
    print("----------------------------------------------")

    # ------------------------------------------------------
    # CHLOROPHYLL
    # ------------------------------------------------------

    chl_dist, chl_idx = chl_tree.query(
        base_coords
    )

    chl_match = (
        chl_dist <= tolerance
    )

    chl_count = int(
        chl_match.sum()
    )

    # ------------------------------------------------------
    # SST
    # ------------------------------------------------------

    sst_dist, sst_idx = sst_tree.query(
        base_coords
    )

    sst_match = (
        sst_dist <= tolerance
    )

    sst_count = int(
        sst_match.sum()
    )

    # ------------------------------------------------------
    # CURRENT
    # ------------------------------------------------------

    current_dist, current_idx = current_tree.query(
        base_coords
    )

    current_match = (
        current_dist <= tolerance
    )

    current_count = int(
        current_match.sum()
    )

    # ------------------------------------------------------
    # ALL THREE
    # ------------------------------------------------------

    complete = (
        chl_match
        & sst_match
        & current_match
    )

    complete_count = int(
        complete.sum()
    )

    # ------------------------------------------------------
    # PRINT RESULTS
    # ------------------------------------------------------

    print(
        f"Chlorophyll matches : "
        f"{chl_count:,}"
    )

    print(
        f"SST matches         : "
        f"{sst_count:,}"
    )

    print(
        f"Current matches     : "
        f"{current_count:,}"
    )

    print(
        f"ALL FEATURES        : "
        f"{complete_count:,}"
    )

    results.append(
        {
            "tolerance_degree": tolerance,
            "chlorophyll_matches": chl_count,
            "sst_matches": sst_count,
            "current_matches": current_count,
            "complete_points": complete_count
        }
    )

# ==========================================================
# RESULTS TABLE
# ==========================================================

results_df = pd.DataFrame(
    results
)

print("\n==============================================")
print("TOLERANCE COMPARISON")
print("==============================================")

print(
    results_df.to_string(
        index=False
    )
)

# ==========================================================
# SAVE RESULTS
# ==========================================================

output_file = (
    "processed_data/"
    "matching_tolerance_results.csv"
)

results_df.to_csv(
    output_file,
    index=False
)

print("\n==============================================")
print("RESULTS SAVED")
print("==============================================")

print(
    os.path.abspath(output_file)
)

# ==========================================================
# CLOSE DATASETS
# ==========================================================

turb_ds.close()
current_ds.close()

print("\n==============================================")
print("TOLERANCE TEST COMPLETE")
print("==============================================")

print(
    "\nSARGAWATCH_RESULT="
    "TOLERANCE_TEST_COMPLETE"
)