import os
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree
from scipy.interpolate import griddata

print("==============================================")
print("SARGAWATCH - BUILD FINAL ML DATASET")
print("==============================================")

# ==========================================================
# FILES
# ==========================================================

CHL_FILE = (
    "processed_data/"
    "chlorophyll_clean.csv"
)

TURB_FILE = (
    "processed_data/"
    "indian_ocean_turbidity_processed.nc"
)

SST_FILE = (
    "datasets/sst/"
    "sst_clean.csv"
)

CURRENT_FILE = (
    "processed_data/"
    "indian_ocean_currents_processed.nc"
)

OUTPUT_FILE = (
    "processed_data/"
    "sargawatch_features_combined.csv"
)

# ==========================================================
# SETTINGS
# ==========================================================

# Maximum distance for interpolation/filling.
# This is in degrees.
MAX_DISTANCE = 0.20

# ==========================================================
# CHECK FILES
# ==========================================================

print("\n==============================================")
print("CHECKING INPUT FILES")
print("==============================================")

files = [
    CHL_FILE,
    TURB_FILE,
    SST_FILE,
    CURRENT_FILE
]

for file_path in files:

    if not os.path.exists(file_path):

        print("\n❌ Missing file:")
        print(file_path)

        raise SystemExit(1)

    print("✅", file_path)

# ==========================================================
# LOAD CHLOROPHYLL
# ==========================================================

print("\n==============================================")
print("LOADING CHLOROPHYLL")
print("==============================================")

chl = pd.read_csv(CHL_FILE)

required = [
    "latitude",
    "longitude",
    "chlorophyll"
]

for column in required:

    if column not in chl.columns:

        print(
            f"❌ Missing chlorophyll column: "
            f"{column}"
        )

        raise SystemExit(1)

# Convert numeric
for column in required:

    chl[column] = pd.to_numeric(
        chl[column],
        errors="coerce"
    )

# Remove invalid
chl = chl.dropna(
    subset=required
).copy()

# Chlorophyll must be positive
chl = chl[
    chl["chlorophyll"] > 0
].copy()

chl = chl.reset_index(drop=True)

print(
    f"Valid chlorophyll points: "
    f"{len(chl):,}"
)

print(
    f"Latitude : "
    f"{chl['latitude'].min()} to "
    f"{chl['latitude'].max()}"
)

print(
    f"Longitude: "
    f"{chl['longitude'].min()} to "
    f"{chl['longitude'].max()}"
)

# ==========================================================
# REMOVE DUPLICATE CHLOROPHYLL LOCATIONS
# ==========================================================

chl = chl.drop_duplicates(
    subset=[
        "latitude",
        "longitude"
    ]
).reset_index(drop=True)

print(
    f"Unique chlorophyll locations: "
    f"{len(chl):,}"
)

# ==========================================================
# CREATE BASE DATASET
# ==========================================================

final = chl[
    [
        "latitude",
        "longitude",
        "chlorophyll"
    ]
].copy()

# ==========================================================
# CHLOROPHYLL NORMALIZATION
# ==========================================================

print("\nCalculating chlorophyll normalization...")

chl_min = final["chlorophyll"].min()
chl_max = final["chlorophyll"].max()

if chl_max > chl_min:

    final[
        "chlorophyll_normalized"
    ] = (
        final["chlorophyll"] - chl_min
    ) / (
        chl_max - chl_min
    )

else:

    final[
        "chlorophyll_normalized"
    ] = 0.0

# ==========================================================
# FUNCTION: INTERPOLATE DATASET
# ==========================================================

def interpolate_to_chlorophyll_grid(
    source_lat,
    source_lon,
    source_values,
    target_lat,
    target_lon,
    feature_name
):

    print("\n----------------------------------------------")
    print(
        f"Interpolating {feature_name}..."
    )
    print("----------------------------------------------")

    source_lat = np.asarray(
        source_lat,
        dtype=float
    )

    source_lon = np.asarray(
        source_lon,
        dtype=float
    )

    source_values = np.asarray(
        source_values,
        dtype=float
    )

    target_lat = np.asarray(
        target_lat,
        dtype=float
    )

    target_lon = np.asarray(
        target_lon,
        dtype=float
    )

    # Remove invalid source points
    valid = (
        np.isfinite(source_lat) &
        np.isfinite(source_lon) &
        np.isfinite(source_values)
    )

    source_lat = source_lat[valid]
    source_lon = source_lon[valid]
    source_values = source_values[valid]

    print(
        f"Valid source points: "
        f"{len(source_values):,}"
    )

    # ------------------------------------------------------
    # Build source coordinates
    # ------------------------------------------------------

    source_points = np.column_stack(
        (
            source_lat,
            source_lon
        )
    )

    target_points = np.column_stack(
        (
            target_lat,
            target_lon
        )
    )

    # ------------------------------------------------------
    # Remove duplicate source locations
    # ------------------------------------------------------

    source_df = pd.DataFrame(
        {
            "latitude": source_lat,
            "longitude": source_lon,
            "value": source_values
        }
    )

    source_df = source_df.groupby(
        [
            "latitude",
            "longitude"
        ],
        as_index=False
    )["value"].mean()

    source_points = source_df[
        [
            "latitude",
            "longitude"
        ]
    ].values

    source_values = source_df[
        "value"
    ].values

    print(
        f"Unique source points: "
        f"{len(source_values):,}"
    )

    # ------------------------------------------------------
    # LINEAR INTERPOLATION
    # ------------------------------------------------------

    print(
        "Performing linear interpolation..."
    )

    interpolated = griddata(
        source_points,
        source_values,
        target_points,
        method="linear"
    )

    linear_valid = np.isfinite(
        interpolated
    )

    print(
        f"Linear matches: "
        f"{linear_valid.sum():,}"
    )

    # ------------------------------------------------------
    # NEAREST FALLBACK
    # ------------------------------------------------------

    missing = ~linear_valid

    if missing.any():

        print(
            "Checking nearest-neighbour fallback..."
        )

        tree = cKDTree(
            source_points
        )

        distances, indexes = tree.query(
            target_points[missing],
            k=1
        )

        acceptable = (
            distances <= MAX_DISTANCE
        )

        missing_positions = np.where(
            missing
        )[0]

        accepted_positions = (
            missing_positions[acceptable]
        )

        interpolated[
            accepted_positions
        ] = source_values[
            indexes[acceptable]
        ]

        print(
            f"Nearest fallback candidates: "
            f"{len(distances):,}"
        )

        print(
            f"Accepted fallback points: "
            f"{acceptable.sum():,}"
        )

        print(
            f"Rejected distant points: "
            f"{(~acceptable).sum():,}"
        )

    # ------------------------------------------------------
    # FINAL VALID COUNT
    # ------------------------------------------------------

    valid_final = np.isfinite(
        interpolated
    )

    print(
        f"Final valid {feature_name}: "
        f"{valid_final.sum():,}"
    )

    print(
        f"Missing {feature_name}: "
        f"{(~valid_final).sum():,}"
    )

    return interpolated


# ==========================================================
# LOAD TURBIDITY
# ==========================================================

print("\n==============================================")
print("LOADING TURBIDITY")
print("==============================================")

turb_ds = xr.open_dataset(
    TURB_FILE
)

print(turb_ds)

turb = turb_ds["Kd_490"].values
turb_lat = turb_ds["latitude"].values
turb_lon = turb_ds["longitude"].values

turb = np.asarray(
    turb,
    dtype=float
)

turb_lat = np.asarray(
    turb_lat,
    dtype=float
)

turb_lon = np.asarray(
    turb_lon,
    dtype=float
)

# Flatten
turb_values = turb.ravel()
turb_lat_values = turb_lat.ravel()
turb_lon_values = turb_lon.ravel()

valid_turb = (
    np.isfinite(turb_values) &
    np.isfinite(turb_lat_values) &
    np.isfinite(turb_lon_values) &
    (turb_values > 0)
)

turb_values = turb_values[
    valid_turb
]

turb_lat_values = turb_lat_values[
    valid_turb
]

turb_lon_values = turb_lon_values[
    valid_turb
]

print(
    f"Valid turbidity points: "
    f"{len(turb_values):,}"
)

# ==========================================================
# INTERPOLATE TURBIDITY
# ==========================================================

final[
    "Kd_490"
] = interpolate_to_chlorophyll_grid(
    turb_lat_values,
    turb_lon_values,
    turb_values,
    final["latitude"].values,
    final["longitude"].values,
    "Kd_490"
)

turb_ds.close()

# ==========================================================
# LOAD SST
# ==========================================================

print("\n==============================================")
print("LOADING SST")
print("==============================================")

sst = pd.read_csv(
    SST_FILE
)

print("Columns:")
print(list(sst.columns))

sst_required = [
    "latitude",
    "longitude",
    "sst"
]

for column in sst_required:

    if column not in sst.columns:

        print(
            f"❌ Missing SST column: "
            f"{column}"
        )

        raise SystemExit(1)

for column in sst_required:

    sst[column] = pd.to_numeric(
        sst[column],
        errors="coerce"
    )

sst = sst.dropna(
    subset=sst_required
).copy()

print(
    f"Valid SST points: "
    f"{len(sst):,}"
)

# ==========================================================
# INTERPOLATE SST
# ==========================================================

final[
    "sst"
] = interpolate_to_chlorophyll_grid(
    sst["latitude"].values,
    sst["longitude"].values,
    sst["sst"].values,
    final["latitude"].values,
    final["longitude"].values,
    "SST"
)

# ==========================================================
# LOAD CURRENTS
# ==========================================================

print("\n==============================================")
print("LOADING OCEAN CURRENTS")
print("==============================================")

current_ds = xr.open_dataset(
    CURRENT_FILE
)

print(current_ds)

current = current_ds[
    "current_speed"
].values

current_lat = current_ds[
    "latitude"
].values

current_lon = current_ds[
    "longitude"
].values

# Convert
current = np.asarray(
    current,
    dtype=float
)

current_lat = np.asarray(
    current_lat,
    dtype=float
)

current_lon = np.asarray(
    current_lon,
    dtype=float
)

# ----------------------------------------------------------
# Handle 1D coordinate grid
# ----------------------------------------------------------

if current.ndim == 2:

    lat_grid, lon_grid = np.meshgrid(
        current_lat,
        current_lon,
        indexing="ij"
    )

    current_lat_values = lat_grid.ravel()
    current_lon_values = lon_grid.ravel()

    current_values = current.ravel()

else:

    current_lat_values = current_lat.ravel()
    current_lon_values = current_lon.ravel()
    current_values = current.ravel()

valid_current = (
    np.isfinite(current_values) &
    np.isfinite(current_lat_values) &
    np.isfinite(current_lon_values)
)

current_values = current_values[
    valid_current
]

current_lat_values = current_lat_values[
    valid_current
]

current_lon_values = current_lon_values[
    valid_current
]

print(
    f"Valid current points: "
    f"{len(current_values):,}"
)

# ==========================================================
# INTERPOLATE CURRENT SPEED
# ==========================================================

final[
    "current_speed"
] = interpolate_to_chlorophyll_grid(
    current_lat_values,
    current_lon_values,
    current_values,
    final["latitude"].values,
    final["longitude"].values,
    "current_speed"
)

current_ds.close()

# ==========================================================
# CHECK FEATURE AVAILABILITY
# ==========================================================

print("\n==============================================")
print("FEATURE AVAILABILITY")
print("==============================================")

features = [
    "chlorophyll",
    "chlorophyll_normalized",
    "Kd_490",
    "sst",
    "current_speed"
]

for feature in features:

    print(
        f"{feature}: "
        f"{final[feature].notna().sum():,} / "
        f"{len(final):,}"
    )

# ==========================================================
# REMOVE INCOMPLETE ROWS
# ==========================================================

print("\n==============================================")
print("CREATING COMPLETE ML DATASET")
print("==============================================")

before = len(final)

complete = final.dropna(
    subset=features
).copy()

complete = complete.drop_duplicates(
    subset=[
        "latitude",
        "longitude"
    ]
).reset_index(drop=True)

print(
    f"Rows before filtering: "
    f"{before:,}"
)

print(
    f"Complete ML rows: "
    f"{len(complete):,}"
)

print(
    f"Rows removed: "
    f"{before - len(complete):,}"
)

# ==========================================================
# VALIDATE VALUES
# ==========================================================

print("\n==============================================")
print("FINAL DATA VALIDATION")
print("==============================================")

if len(complete) > 0:

    print(
        "✅ All required features "
        "are available."
    )

    print(
        f"Latitude range: "
        f"{complete['latitude'].min():.6f} "
        f"to "
        f"{complete['latitude'].max():.6f}"
    )

    print(
        f"Longitude range: "
        f"{complete['longitude'].min():.6f} "
        f"to "
        f"{complete['longitude'].max():.6f}"
    )

    print("\nFeature statistics:")

    print(
        complete[
            features
        ].describe()
    )

else:

    print(
        "❌ No complete ML rows found."
    )

    print(
        "Do NOT train the model yet."
    )

# ==========================================================
# SAVE FINAL DATASET
# ==========================================================

print("\n==============================================")
print("SAVING FINAL ML DATASET")
print("==============================================")

os.makedirs(
    "processed_data",
    exist_ok=True
)

complete.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n✅ Final dataset saved:")

print(
    os.path.abspath(
        OUTPUT_FILE
    )
)

print(
    f"File size: "
    f"{os.path.getsize(OUTPUT_FILE):,} bytes"
)

print(
    f"Rows: "
    f"{len(complete):,}"
)

print(
    f"Columns: "
    f"{len(complete.columns)}"
)

print("\nColumns:")

for column in complete.columns:

    print(
        f"- {column}"
    )

print("\nFirst 10 rows:")

print(
    complete.head(10)
)

# ==========================================================
# FINAL STATUS
# ==========================================================

print("\n==============================================")

if len(complete) >= 100:

    print(
        "✅ FEATURE DATASET READY"
    )

    result = (
        "FEATURE_DATASET_READY"
    )

elif len(complete) > 0:

    print(
        "⚠️ FEATURE DATASET TOO SMALL"
    )

    result = (
        "FEATURE_DATASET_TOO_SMALL"
    )

else:

    print(
        "❌ FEATURE DATASET EMPTY"
    )

    result = (
        "FEATURE_DATASET_EMPTY"
    )

print("==============================================")

print(
    "\nSARGAWATCH_RESULT="
    + result
)