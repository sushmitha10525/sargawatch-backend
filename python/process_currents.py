
# ==========================================================
# SARGAWATCH OCEAN CURRENT PROCESSING - STEP 8
# ==========================================================
#
# Source:
#   Copernicus Marine / CMEMS current NetCDF
#
# Variables:
#   uo = eastward sea-water velocity (m/s)
#   vo = northward sea-water velocity (m/s)
#
# Derived variables:
#   current_speed
#   current_direction
#
# SCIENTIFIC SAFETY MODE
# ----------------------
# Real observations only.
#
# NO:
#   synthetic values
#   imputation
#   interpolation
#   temporal interpolation
#   spatial interpolation
#   spatial averaging
#   resampling
#   fabricated observations
#   fabricated dates
#   coordinate modification
#   label modification
#
# IMPORTANT:
#   The original Copernicus spatial grid is retained exactly.
#
# ==========================================================

import os
import numpy as np
import pandas as pd
import xarray as xr


print("=" * 70)
print("SARGAWATCH OCEAN CURRENT PROCESSING - STEP 8")
print("=" * 70)

print("\nSCIENTIFIC SAFETY MODE")
print("-" * 70)
print("Real Copernicus current observations only")
print("No synthetic values")
print("No imputation")
print("No interpolation")
print("No temporal interpolation")
print("No spatial interpolation")
print("No spatial averaging")
print("No resampling")
print("No fabricated observations")
print("No fabricated dates")
print("No coordinate modification")
print("No label modification")


# ==========================================================
# CONFIGURATION
# ==========================================================

INPUT_FILE = os.path.join(
    "datasets",
    "currents",
    "indian_ocean_currents_latest.nc"
)

OUTPUT_FOLDER = "processed_data"

OUTPUT_NC = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_currents_processed.nc"
)

OUTPUT_CSV = os.path.join(
    OUTPUT_FOLDER,
    "sargawatch_grid_currents.csv"
)


# ==========================================================
# SARGAWATCH REGION
# ==========================================================

LAT_MIN = -30.0
LAT_MAX = 30.0

LON_MIN = 40.0
LON_MAX = 120.0


# ==========================================================
# CREATE OUTPUT FOLDER
# ==========================================================

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# ==========================================================
# CHECK INPUT FILE
# ==========================================================

print("\n1. CHECKING INPUT CURRENT DATA")
print("-" * 70)

if not os.path.exists(INPUT_FILE):

    print("ERROR: Input current data file not found:")
    print(os.path.abspath(INPUT_FILE))

    raise SystemExit(1)

print("PASS: Input file exists.")

print(
    "Input:",
    os.path.abspath(INPUT_FILE)
)

print(
    "File size:",
    f"{os.path.getsize(INPUT_FILE):,}",
    "bytes"
)


# ==========================================================
# OPEN DATASET
# ==========================================================

print("\n2. OPENING COPERNICUS DATASET")
print("-" * 70)

try:

    ds = xr.open_dataset(
        INPUT_FILE
    )

except Exception as error:

    print(f"ERROR: Unable to open current data file: {error}")
    print(error)

    raise SystemExit(1)

print("PASS: Dataset opened.")


# ==========================================================
# PRINT STRUCTURE
# ==========================================================

print("\nDimensions:")
print(dict(ds.sizes))

print("\nData variables:")
print(list(ds.data_vars))

print("\nCoordinates:")
print(list(ds.coords))


# ==========================================================
# REQUIRED VARIABLES
# ==========================================================

print("\n3. CHECKING REQUIRED VARIABLES")
print("-" * 70)

if "uo" not in ds.data_vars:

    print("âŒ Required variable 'uo' not found.")

    ds.close()

    raise SystemExit(1)


if "vo" not in ds.data_vars:

    print("âŒ Required variable 'vo' not found.")

    ds.close()

    raise SystemExit(1)


print("PASS: uo found.")
print("PASS: vo found.")


# ==========================================================
# DETECT COORDINATES
# ==========================================================

if "latitude" in ds.coords:

    lat_name = "latitude"

elif "lat" in ds.coords:

    lat_name = "lat"

else:

    print("âŒ Latitude coordinate not found.")

    ds.close()

    raise SystemExit(1)


if "longitude" in ds.coords:

    lon_name = "longitude"

elif "lon" in ds.coords:

    lon_name = "lon"

else:

    print("âŒ Longitude coordinate not found.")

    ds.close()

    raise SystemExit(1)


print(
    "\nLatitude coordinate:",
    lat_name
)

print(
    "Longitude coordinate:",
    lon_name
)


# ==========================================================
# SOURCE COVERAGE
# ==========================================================

print("\n4. CHECKING SOURCE COVERAGE")
print("-" * 70)

source_lat_min = float(
    ds[lat_name].min()
)

source_lat_max = float(
    ds[lat_name].max()
)

source_lon_min = float(
    ds[lon_name].min()
)

source_lon_max = float(
    ds[lon_name].max()
)

print(
    "Source latitude:",
    source_lat_min,
    "â†’",
    source_lat_max
)

print(
    "Source longitude:",
    source_lon_min,
    "â†’",
    source_lon_max
)


# ==========================================================
# VERIFY REQUESTED REGION IS AVAILABLE
# ==========================================================

if source_lat_min > LAT_MIN or source_lat_max < LAT_MAX:

    print(
        "âŒ Source latitude coverage does not fully cover",
        "the SARGAWATCH region."
    )

    ds.close()

    raise SystemExit(1)


if source_lon_min > LON_MIN or source_lon_max < LON_MAX:

    print(
        "âŒ Source longitude coverage does not fully cover",
        "the SARGAWATCH region."
    )

    ds.close()

    raise SystemExit(1)


print("PASS: Source covers complete SARGAWATCH region.")


# ==========================================================
# VERIFY COORDINATE VALUES
# ==========================================================

print("\n5. CHECKING COORDINATES")
print("-" * 70)

lat_values = np.asarray(
    ds[lat_name].values
)

lon_values = np.asarray(
    ds[lon_name].values
)

if len(np.unique(lat_values)) != len(lat_values):

    print("âŒ Duplicate latitude coordinates found.")

    ds.close()

    raise SystemExit(1)


if len(np.unique(lon_values)) != len(lon_values):

    print("âŒ Duplicate longitude coordinates found.")

    ds.close()

    raise SystemExit(1)


print("PASS: Latitude coordinates are unique.")
print("PASS: Longitude coordinates are unique.")


# ==========================================================
# SELECT UO / VO
# ==========================================================

uo = ds["uo"]
vo = ds["vo"]


# ==========================================================
# SELECT SURFACE DEPTH
# ==========================================================

print("\n6. CHECKING DEPTH")
print("-" * 70)

if "depth" in uo.dims:

    depth_values = np.asarray(
        ds["depth"].values
    )

    print(
        "Available depth values:",
        depth_values
    )

    # Select the actual nearest surface depth.
    surface_depth_index = int(
        np.argmin(
            np.abs(
                depth_values - 0.49402499198913574
            )
        )
    )

    selected_depth = float(
        depth_values[surface_depth_index]
    )

    uo = uo.isel(
        depth=surface_depth_index
    )

    vo = vo.isel(
        depth=surface_depth_index
    )

    print(
        "Selected actual surface depth:",
        selected_depth,
        "m"
    )

else:

    selected_depth = None

    print(
        "No depth dimension present."
    )


# ==========================================================
# SELECT ACTUAL OBSERVATION TIME
# ==========================================================

print("\n7. CHECKING OBSERVATION TIME")
print("-" * 70)

if "time" in uo.dims:

    time_values = uo["time"].values

    print(
        "Available observation times:",
        time_values
    )

    # This file is expected to contain the actual
    # Copernicus observation requested by the downloader.
    #
    # We select the last EXISTING observation only.
    # No date is created or modified.

    uo = uo.isel(
        time=-1
    )

    vo = vo.isel(
        time=-1
    )

    selected_time = pd.Timestamp(
        uo["time"].values
    )

else:

    selected_time = None

    print(
        "No time dimension present."
    )


print(
    "Selected observation time:",
    selected_time
)


# ==========================================================
# SELECT SARGAWATCH REGION
# ==========================================================

print("\n8. SELECTING SARGAWATCH REGION")
print("-" * 70)

# IMPORTANT:
# This is ONLY a coordinate subset.
#
# It does NOT interpolate.
# It does NOT resample.
# It does NOT average.
# It does NOT modify coordinates.

uo_region = uo.sel(
    {
        lat_name: slice(
            LAT_MIN,
            LAT_MAX
        ),
        lon_name: slice(
            LON_MIN,
            LON_MAX
        )
    }
)

vo_region = vo.sel(
    {
        lat_name: slice(
            LAT_MIN,
            LAT_MAX
        ),
        lon_name: slice(
            LON_MIN,
            LON_MAX
        )
    }
)


if uo_region.size == 0:

    print(
        "âŒ No current observations inside",
        "SARGAWATCH region."
    )

    ds.close()

    raise SystemExit(1)


print("PASS: SARGAWATCH region contains data.")

print(
    "Regional dimensions:",
    dict(uo_region.sizes)
)


# ==========================================================
# VERIFY ORIGINAL GRID
# ==========================================================

print("\n9. VERIFYING ORIGINAL COPERNICUS GRID")
print("-" * 70)

regional_latitudes = np.asarray(
    uo_region[lat_name].values
)

regional_longitudes = np.asarray(
    uo_region[lon_name].values
)

print(
    "Latitude points:",
    len(regional_latitudes)
)

print(
    "Longitude points:",
    len(regional_longitudes)
)

if len(regional_latitudes) > 1:

    lat_spacing = np.diff(
        regional_latitudes
    )

    print(
        "Latitude spacing range:",
        float(np.min(lat_spacing)),
        "â†’",
        float(np.max(lat_spacing))
    )

if len(regional_longitudes) > 1:

    lon_spacing = np.diff(
        regional_longitudes
    )

    print(
        "Longitude spacing range:",
        float(np.min(lon_spacing)),
        "â†’",
        float(np.max(lon_spacing))
    )


print(
    "\nIMPORTANT:"
)

print(
    "Original Copernicus coordinates retained."
)

print(
    "No 0.10-degree artificial grid created."
)

print(
    "No interpolation performed."
)

print(
    "No resampling performed."
)


# ==========================================================
# LOAD REAL OBSERVATIONS
# ==========================================================

print("\n10. LOADING REAL CURRENT OBSERVATIONS")
print("-" * 70)

uo_region = uo_region.load()
vo_region = vo_region.load()

print("PASS: Real uo observations loaded.")
print("PASS: Real vo observations loaded.")


# ==========================================================
# CONVERT TO NUMPY
# ==========================================================

uo_values = np.asarray(
    uo_region.values,
    dtype=float
)

vo_values = np.asarray(
    vo_region.values,
    dtype=float
)


# ==========================================================
# FINITE VALUE CHECK
# ==========================================================

uo_finite = np.isfinite(
    uo_values
)

vo_finite = np.isfinite(
    vo_values
)

print("\n11. REAL VALUE AUDIT")
print("-" * 70)

print(
    "uo total cells:",
    uo_values.size
)

print(
    "uo finite values:",
    int(np.sum(uo_finite))
)

print(
    "uo missing/non-finite:",
    int(np.sum(~uo_finite))
)

print(
    "vo total cells:",
    vo_values.size
)

print(
    "vo finite values:",
    int(np.sum(vo_finite))
)

print(
    "vo missing/non-finite:",
    int(np.sum(~vo_finite))
)


# ==========================================================
# CALCULATE CURRENT SPEED
# ==========================================================

print("\n12. CALCULATING CURRENT SPEED")
print("-" * 70)

# Mathematical derivation from the original
# real uo and vo observations.
#
# No environmental value is fabricated.

current_speed = np.sqrt(
    uo_values ** 2
    +
    vo_values ** 2
)

print(
    "PASS: Current speed calculated."
)


# ==========================================================
# CALCULATE CURRENT DIRECTION
# ==========================================================

print("\n13. CALCULATING CURRENT DIRECTION")
print("-" * 70)

# Direction is mathematically derived from uo/vo.
# Convention:
#   0Â°   = east
#   90Â°  = north
#   180Â° = west
#   270Â° = south

current_direction = (
    np.degrees(
        np.arctan2(
            vo_values,
            uo_values
        )
    )
    + 360.0
) % 360.0

print(
    "PASS: Current direction calculated."
)


# ==========================================================
# SPEED STATISTICS
# ==========================================================

valid_speed = current_speed[
    np.isfinite(current_speed)
]

if len(valid_speed) == 0:

    print(
        "âŒ No valid current-speed observations."
    )

    ds.close()

    raise SystemExit(1)


print("\n14. CURRENT SPEED STATISTICS")
print("-" * 70)

print(
    "Minimum:",
    float(np.min(valid_speed)),
    "m/s"
)

print(
    "Maximum:",
    float(np.max(valid_speed)),
    "m/s"
)

print(
    "Mean:",
    float(np.mean(valid_speed)),
    "m/s"
)

print(
    "Valid speed observations:",
    len(valid_speed)
)


# ==========================================================
# CREATE PROCESSED DATASET
# ==========================================================

print("\n15. CREATING PROCESSED NETCDF")
print("-" * 70)

processed = xr.Dataset(
    {
        "uo": uo_region,
        "vo": vo_region,
        "current_speed": (
            uo_region.dims,
            current_speed
        ),
        "current_direction": (
            uo_region.dims,
            current_direction
        )
    }
)


# ==========================================================
# REQUIRED PROVENANCE AND SCIENTIFIC SAFETY METADATA
# ==========================================================

processed.attrs["source_dataset_id"] = "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m"
processed.attrs["source_file"] = "indian_ocean_currents_latest.nc"
processed.attrs["source_variable"] = "uo, vo"

processed.attrs["interpolation_used"] = "no"
processed.attrs["imputation_used"] = "no"
processed.attrs["spatial_averaging_used"] = "no"
processed.attrs["resampling_used"] = "no"
processed.attrs["synthetic_data_used"] = "no"
processed.attrs["coordinate_modification"] = "no"
processed.attrs["label_modification"] = "no"

if selected_time is not None:
    processed["source_time"] = xr.DataArray(selected_time)
    processed["source_time"].attrs["source"] = "actual Copernicus observation time"
    processed["source_time"].attrs["provenance"] = "Copied from input time coordinate; no date fabricated or modified."


# ==========================================================
# ADD PROVENANCE
# ==========================================================

processed.attrs[
    "source"
] = "Copernicus Marine"

processed.attrs[
    "dataset"
] = "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m"

processed.attrs[
    "scientific_safety"
] = (
    "Real observations only; "
    "no interpolation, imputation, "
    "resampling, averaging, or "
    "synthetic values."
)

processed.attrs[
    "spatial_processing"
] = (
    "Coordinate subset only; "
    "original Copernicus grid retained."
)

processed.attrs[
    "region"
] = (
    "40E-120E, 30S-30N"
)

processed.attrs[
    "derived_variables"
] = (
    "current_speed and current_direction "
    "mathematically derived from uo and vo."
)


# ==========================================================
# SAVE PROCESSED NETCDF
# ==========================================================

processed.to_netcdf(
    OUTPUT_NC,
    mode="w"
)

print(
    "PASS: Processed NetCDF saved:"
)

print(
    os.path.abspath(
        OUTPUT_NC
    )
)


# ==========================================================
# CREATE CSV FROM ORIGINAL GRID
# ==========================================================

print("\n16. CREATING CURRENT OBSERVATION CSV")
print("-" * 70)

lat_grid, lon_grid = np.meshgrid(
    regional_latitudes,
    regional_longitudes,
    indexing="ij"
)

current_grid_df = pd.DataFrame(
    {
        "latitude": lat_grid.ravel(),
        "longitude": lon_grid.ravel(),
        "uo": uo_values.ravel(),
        "vo": vo_values.ravel(),
        "current_speed": current_speed.ravel(),
        "current_direction": current_direction.ravel()
    }
)


# ==========================================================
# REMOVE ONLY INVALID DERIVED ROWS
# ==========================================================

before_rows = len(
    current_grid_df
)

current_grid_df = current_grid_df[
    np.isfinite(
        current_grid_df["uo"]
    )
    &
    np.isfinite(
        current_grid_df["vo"]
    )
].reset_index(
    drop=True
)

after_rows = len(
    current_grid_df
)

print(
    "Rows before removing missing uo/vo:",
    before_rows
)

print(
    "Rows retained:",
    after_rows
)

print(
    "Rows excluded because original uo/vo",
    "were non-finite:",
    before_rows - after_rows
)


# ==========================================================
# SAVE CSV
# ==========================================================

current_grid_df.to_csv(
    OUTPUT_CSV,
    index=False
)

print(
    "\nPASS: Current observation CSV saved:"
)

print(
    os.path.abspath(
        OUTPUT_CSV
    )
)


# ==========================================================
# FINAL COVERAGE
# ==========================================================

print("\n17. FINAL CURRENT COVERAGE")
print("-" * 70)

print(
    "Latitude:",
    current_grid_df["latitude"].min(),
    "â†’",
    current_grid_df["latitude"].max()
)

print(
    "Longitude:",
    current_grid_df["longitude"].min(),
    "â†’",
    current_grid_df["longitude"].max()
)

print(
    "Valid observations:",
    len(current_grid_df)
)


# ==========================================================
# FINAL SCIENTIFIC SAFETY AUDIT
# ==========================================================

print("\n18. SCIENTIFIC SAFETY AUDIT")
print("=" * 70)

print(
    "Real Copernicus values       : YES"
)

print(
    "Synthetic values             : NO"
)

print(
    "Imputation                   : NO"
)

print(
    "Interpolation                : NO"
)

print(
    "Temporal interpolation       : NO"
)

print(
    "Spatial interpolation        : NO"
)

print(
    "Spatial averaging            : NO"
)

print(
    "Resampling                   : NO"
)

print(
    "Fabricated observations      : NO"
)

print(
    "Fabricated dates             : NO"
)

print(
    "Coordinate modification      : NO"
)

print(
    "Label modification           : NO"
)

print(
    "Original spatial grid        : RETAINED"
)

print(
    "Derived speed                : uo/vo mathematical calculation"
)

print(
    "Derived direction            : uo/vo mathematical calculation"
)


# ==========================================================
# VERIFY OUTPUT FILES
# ==========================================================

print("\n19. OUTPUT FILE VERIFICATION")
print("-" * 70)

if not os.path.exists(OUTPUT_NC):

    print("âŒ Processed NetCDF missing.")

    processed.close()
    ds.close()

    raise SystemExit(1)


if not os.path.exists(OUTPUT_CSV):

    print("âŒ Processed CSV missing.")

    processed.close()
    ds.close()

    raise SystemExit(1)


print(
    "PASS:",
    OUTPUT_NC
)

print(
    "PASS:",
    OUTPUT_CSV
)


# ==========================================================
# CLOSE DATASETS
# ==========================================================

processed.close()
ds.close()


# ==========================================================
# FINAL
# ==========================================================

print("\n" + "=" * 70)
print("SARGAWATCH OCEAN CURRENT PROCESSING COMPLETE")
print("=" * 70)

print(
    "\nObservation date:",
    selected_time
)

print(
    "Surface depth:",
    selected_depth
)

print(
    "Region:",
    f"{LAT_MIN} â†’ {LAT_MAX} latitude"
)

print(
    "       ",
    f"{LON_MIN} â†’ {LON_MAX} longitude"
)

print(
    "\nOriginal Copernicus grid retained: YES"
)

print(
    "Interpolation performed: NO"
)

print(
    "Resampling performed: NO"
)

print(
    "Synthetic values created: NO"
)

print(
    "\nSARGAWATCH_RESULT=CURRENT_PROCESSING_COMPLETE"
)

print("=" * 70)
