"""
======================================================================
SARGAWATCH STEP 11
SSH PROCESSING
======================================================================

PURPOSE
-------
Process the verified Copernicus SSH (zos) download without changing
the original scientific observations or spatial grid.

SOURCE
------
Copernicus Marine
Dataset:
cmems_mod_glo_phy_my_0.083deg_P1D-m

VARIABLE
--------
zos
Sea surface height above geoid
Units: metres

SCIENTIFIC SAFETY
-----------------
NO synthetic values
NO imputation
NO interpolation
NO temporal interpolation
NO spatial interpolation
NO spatial averaging
NO resampling
NO fabricated observations
NO fabricated dates
NO coordinate modification
NO label modification

PROCESSING
----------
Only:
    1. Open the verified Step 10 file.
    2. Verify zos.
    3. Verify coordinates.
    4. Select the actual observation time present in the file.
    5. Retain original zos values.
    6. Retain original Copernicus latitude/longitude grid.
    7. Save processed NetCDF.
    8. Save valid real observations to CSV.
    9. Create a visualization only.

No environmental values are created or modified.
======================================================================
"""

import os
import sys

import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ======================================================================
# HEADER
# ======================================================================

print("=" * 70)
print("SARGAWATCH STEP 11")
print("SSH PROCESSING")
print("=" * 70)


# ======================================================================
# PATHS
# ======================================================================

INPUT_FILE = os.path.join(
    "datasets",
    "ssh",
    "indian_ocean_ssh_download.nc"
)

OUTPUT_FOLDER = "processed_data"

OUTPUT_NC = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_ssh_processed.nc"
)

OUTPUT_CSV = os.path.join(
    OUTPUT_FOLDER,
    "sargawatch_grid_ssh.csv"
)

OUTPUT_PNG = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_ssh_map.png"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ======================================================================
# EXPECTED REGION
# ======================================================================

MIN_LON = 40.0
MAX_LON = 120.0

MIN_LAT = -30.0
MAX_LAT = 30.0


# ======================================================================
# BASIC FILE CHECK
# ======================================================================

print("\n" + "=" * 70)
print("1. CHECKING STEP 10 INPUT")
print("=" * 70)

if not os.path.isfile(INPUT_FILE):
    print("FAIL: Step 10 SSH download file not found.")
    print("Expected:")
    print(os.path.abspath(INPUT_FILE))
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

file_size = os.path.getsize(INPUT_FILE)

if file_size <= 0:
    print("FAIL: SSH input file is empty.")
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

print("PASS: Step 10 SSH file found.")
print("File:")
print(os.path.abspath(INPUT_FILE))
print("File size:")
print(file_size, "bytes")


# ======================================================================
# OPEN DATASET
# ======================================================================

print("\n" + "=" * 70)
print("2. OPENING COPERNICUS SSH DATASET")
print("=" * 70)

try:
    ds = xr.open_dataset(INPUT_FILE)
except Exception as error:
    print("FAIL: Could not open SSH NetCDF.")
    print(error)
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

print("PASS: SSH NetCDF opened successfully.")

print("\nDataset dimensions:")
print(dict(ds.sizes))

print("\nDataset variables:")
print(list(ds.data_vars))

print("\nDataset coordinates:")
print(list(ds.coords))


# ======================================================================
# CHECK ZOS
# ======================================================================

print("\n" + "=" * 70)
print("3. CHECKING ZOS VARIABLE")
print("=" * 70)

if "zos" not in ds.data_vars:
    print("FAIL: Variable 'zos' was not found.")
    print("Available variables:")
    print(list(ds.data_vars))

    ds.close()

    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

print("PASS: zos variable found.")

zos = ds["zos"]

print("\nZOS metadata:")

print("Standard name:")
print(zos.attrs.get("standard_name", "NOT PROVIDED"))

print("Units:")
print(zos.attrs.get("units", "NOT PROVIDED"))

print("Long name:")
print(zos.attrs.get("long_name", "NOT PROVIDED"))

print("Dimensions:")
print(zos.dims)


# ======================================================================
# CHECK COORDINATES
# ======================================================================

print("\n" + "=" * 70)
print("4. CHECKING ORIGINAL COPERNICUS GRID")
print("=" * 70)

if "longitude" not in ds.coords:
    print("FAIL: longitude coordinate not found.")
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

if "latitude" not in ds.coords:
    print("FAIL: latitude coordinate not found.")
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

lon = ds["longitude"].values
lat = ds["latitude"].values

if lon.size == 0:
    print("FAIL: longitude coordinate is empty.")
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

if lat.size == 0:
    print("FAIL: latitude coordinate is empty.")
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

print("PASS: longitude coordinate found.")
print("PASS: latitude coordinate found.")

print("\nLongitude:")
print("Minimum:", float(np.nanmin(lon)))
print("Maximum:", float(np.nanmax(lon)))
print("Number of points:", lon.size)

print("\nLatitude:")
print("Minimum:", float(np.nanmin(lat)))
print("Maximum:", float(np.nanmax(lat)))
print("Number of points:", lat.size)


# ======================================================================
# REGION CHECK
# ======================================================================

print("\n" + "=" * 70)
print("5. CHECKING REQUESTED REGION")
print("=" * 70)

lon_min_actual = float(np.nanmin(lon))
lon_max_actual = float(np.nanmax(lon))

lat_min_actual = float(np.nanmin(lat))
lat_max_actual = float(np.nanmax(lat))

if lon_min_actual < MIN_LON - 0.01:
    print("WARNING: longitude extends below requested minimum.")

if lon_max_actual > MAX_LON + 0.01:
    print("WARNING: longitude extends above requested maximum.")

if lat_min_actual < MIN_LAT - 0.01:
    print("WARNING: latitude extends below requested minimum.")

if lat_max_actual > MAX_LAT + 0.01:
    print("WARNING: latitude extends above requested maximum.")

print("Requested region:")
print(f"Longitude: {MIN_LON}E to {MAX_LON}E")
print(f"Latitude : {MIN_LAT} to {MAX_LAT}")

print("\nActual file region:")
print(f"Longitude: {lon_min_actual} to {lon_max_actual}")
print(f"Latitude : {lat_min_actual} to {lat_max_actual}")

print("PASS: Geographic coordinates inspected.")


# ======================================================================
# CHECK TIME
# ======================================================================

print("\n" + "=" * 70)
print("6. CHECKING OBSERVATION TIME")
print("=" * 70)

if "time" not in ds.coords:
    print("FAIL: Time coordinate not found.")
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

time_values = pd.to_datetime(ds["time"].values)

if time_values.size == 0:
    print("FAIL: No observation time found.")
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

print("Number of time values:", time_values.size)

print("\nAvailable observation times:")
for value in time_values:
    print(" ", pd.Timestamp(value))

# This file was downloaded for exactly one real observation date.
# We do NOT invent or interpolate a date.
selected_time = time_values[-1]

print("\nSelected real observation time:")
print(selected_time)

print("Selected real observation date:")
print(selected_time.strftime("%Y-%m-%d"))

print("PASS: Observation time obtained directly from source file.")


# ======================================================================
# CHECK ZOS DIMENSIONS
# ======================================================================

print("\n" + "=" * 70)
print("7. CHECKING ZOS DIMENSIONS")
print("=" * 70)

print("Original zos dimensions:")
print(zos.dims)

if "time" not in zos.dims:
    print("FAIL: zos does not contain expected time dimension.")
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

if "latitude" not in zos.dims:
    print("FAIL: zos does not contain latitude dimension.")
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

if "longitude" not in zos.dims:
    print("FAIL: zos does not contain longitude dimension.")
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

print("PASS: zos has time, latitude and longitude dimensions.")


# ======================================================================
# SELECT ACTUAL OBSERVATION TIME
# ======================================================================

print("\n" + "=" * 70)
print("8. SELECTING REAL OBSERVATION")
print("=" * 70)

# Exact index selection.
# No interpolation and no averaging.
zos_selected = zos.isel(time=-1)

print("PASS: Selected actual final time slice from source.")
print("No temporal interpolation used.")
print("No temporal averaging used.")


# ======================================================================
# LOAD ORIGINAL VALUES
# ======================================================================

print("\n" + "=" * 70)
print("9. LOADING ORIGINAL ZOS VALUES")
print("=" * 70)

try:
    zos_selected = zos_selected.load()
except Exception as error:
    print("FAIL: Could not load zos values.")
    print(error)
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

print("PASS: zos values loaded.")


# ======================================================================
# ORIGINAL VALUE STATISTICS
# ======================================================================

print("\n" + "=" * 70)
print("10. SSH STATISTICS")
print("=" * 70)

zos_values = zos_selected.values

finite_mask = np.isfinite(zos_values)

finite_count = int(np.count_nonzero(finite_mask))
total_count = int(zos_values.size)
missing_count = total_count - finite_count

print("Total grid cells:", total_count)
print("Finite zos values:", finite_count)
print("Missing/non-finite values:", missing_count)

if finite_count == 0:
    print("FAIL: No finite zos observations found.")
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

print("\nMinimum zos:")
print(float(np.nanmin(zos_values)), "m")

print("Maximum zos:")
print(float(np.nanmax(zos_values)), "m")

print("Mean zos:")
print(float(np.nanmean(zos_values)), "m")


# ======================================================================
# CHECK FOR UNEXPECTED DATA TRANSFORMATION
# ======================================================================

print("\n" + "=" * 70)
print("11. SOURCE VALUE PRESERVATION CHECK")
print("=" * 70)

# Compare selected values directly with the corresponding source slice.
source_values = zos.isel(time=-1).values

if source_values.shape != zos_values.shape:
    print("FAIL: Shape changed during processing.")
    print("Source shape:", source_values.shape)
    print("Selected shape:", zos_values.shape)

    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

print("PASS: Source and selected zos shapes are identical.")

same_mask = np.equal(
    np.isnan(source_values),
    np.isnan(zos_values)
)

if not np.all(same_mask):
    print("FAIL: Missing-value mask changed.")
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

finite_compare = np.isfinite(source_values) & np.isfinite(zos_values)

if finite_compare.any():

    max_difference = float(
        np.max(
            np.abs(
                source_values[finite_compare]
                - zos_values[finite_compare]
            )
        )
    )

else:
    max_difference = 0.0

print("Maximum source/selected difference:")
print(max_difference)

if max_difference != 0.0:
    print("FAIL: zos values changed.")
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

print("PASS: Original zos values are unchanged.")


# ======================================================================
# CREATE PROCESSED DATASET
# ======================================================================

print("\n" + "=" * 70)
print("12. CREATING PROCESSED SSH NETCDF")
print("=" * 70)

processed = zos_selected.to_dataset(name="zos")


# ======================================================================
# PROVENANCE METADATA
# ======================================================================

processed.attrs.update(
    {
        "source": "Copernicus Marine",
        "dataset": "cmems_mod_glo_phy_my_0.083deg_P1D-m",
        "variable": "zos",
        "variable_meaning": "sea_surface_height_above_geoid",
        "units": "m",
        "observation_date": selected_time.strftime("%Y-%m-%d"),
        "region": "40E-120E, 30S-30N",
        "processing": (
            "Coordinate subset only; original Copernicus spatial grid retained."
        ),
        "scientific_safety": (
            "Real observations only; no interpolation, imputation, "
            "resampling, averaging, or synthetic values."
        ),
        "interpolation": "NO",
        "temporal_interpolation": "NO",
        "spatial_interpolation": "NO",
        "resampling": "NO",
        "spatial_averaging": "NO",
        "imputation": "NO",
        "synthetic_values": "NO",
        "fabricated_observations": "NO",
        "fabricated_dates": "NO",
        "coordinate_modification": "NO",
        "label_modification": "NO",
        "grid_processing": "Original Copernicus grid retained",
    }
)

processed["zos"].attrs.update(
    {
        "standard_name": zos.attrs.get(
            "standard_name",
            "sea_surface_height_above_geoid"
        ),
        "units": zos.attrs.get("units", "m"),
        "long_name": zos.attrs.get(
            "long_name",
            "Sea surface height above geoid"
        ),
    }
)


# ======================================================================
# SAVE PROCESSED NETCDF
# ======================================================================

try:
    processed.to_netcdf(OUTPUT_NC)
except Exception as error:
    print("FAIL: Could not save processed SSH NetCDF.")
    print(error)
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

if not os.path.isfile(OUTPUT_NC):
    print("FAIL: Processed NetCDF was not created.")
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

if os.path.getsize(OUTPUT_NC) <= 0:
    print("FAIL: Processed NetCDF is empty.")
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

print("PASS: Processed SSH NetCDF saved.")
print(os.path.abspath(OUTPUT_NC))


# ======================================================================
# CREATE CSV
# ======================================================================

print("\n" + "=" * 70)
print("13. CREATING SSH CSV")
print("=" * 70)

# Build a table directly from the original coordinate/value arrays.
# Missing/non-finite observations are excluded from the CSV.
# They are NOT filled or modified.

lat_2d, lon_2d = np.meshgrid(
    lat,
    lon,
    indexing="ij"
)

flat_lat = lat_2d.ravel()
flat_lon = lon_2d.ravel()
flat_zos = zos_values.ravel()

valid = np.isfinite(flat_zos)

csv_data = pd.DataFrame(
    {
        "latitude": flat_lat[valid],
        "longitude": flat_lon[valid],
        "zos": flat_zos[valid],
        "observation_date": selected_time.strftime("%Y-%m-%d"),
    }
)

try:
    csv_data.to_csv(
        OUTPUT_CSV,
        index=False
    )
except Exception as error:
    print("FAIL: Could not save SSH CSV.")
    print(error)
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

if not os.path.isfile(OUTPUT_CSV):
    print("FAIL: SSH CSV was not created.")
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

print("PASS: SSH CSV saved.")
print(os.path.abspath(OUTPUT_CSV))

print("\nCSV observations:")
print(len(csv_data))

print("Excluded missing/non-finite values:")
print(total_count - len(csv_data))


# ======================================================================
# CSV MATHEMATICAL/VALUE CHECK
# ======================================================================

print("\n" + "=" * 70)
print("14. CSV REAL-VALUE CHECK")
print("=" * 70)

if csv_data["zos"].isna().any():
    print("FAIL: CSV contains NaN zos values.")
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

if not np.isfinite(csv_data["zos"].to_numpy()).all():
    print("FAIL: CSV contains non-finite zos values.")
    ds.close()
    print("SARGAWATCH_RESULT=SSH_PROCESSING_FAILED")
    sys.exit(1)

print("PASS: All CSV zos observations are finite real source values.")


# ======================================================================
# CREATE VISUALIZATION
# ======================================================================

print("\n" + "=" * 70)
print("15. CREATING SSH VISUALIZATION")
print("=" * 70)

try:

    plt.figure(figsize=(12, 7))

    mesh = plt.pcolormesh(
        lon,
        lat,
        zos_values,
        shading="auto"
    )

    plt.colorbar(
        mesh,
        label="Sea Surface Height (m)"
    )

    plt.xlabel("Longitude (°E)")
    plt.ylabel("Latitude (°N)")

    plt.title(
        "SARGAWATCH - Indian Ocean Sea Surface Height\n"
        f"Observation Date: {selected_time.strftime('%Y-%m-%d')}"
    )

    plt.xlim(MIN_LON, MAX_LON)
    plt.ylim(MIN_LAT, MAX_LAT)

    plt.grid(
        True,
        alpha=0.3
    )

    plt.savefig(
        OUTPUT_PNG,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("PASS: SSH visualization saved.")
    print(os.path.abspath(OUTPUT_PNG))

except Exception as error:

    print("WARNING: Visualization could not be created.")
    print(error)

    plt.close("all")


# ======================================================================
# CLOSE SOURCE
# ======================================================================

ds.close()


# ======================================================================
# FINAL SCIENTIFIC SAFETY AUDIT
# ======================================================================

print("\n" + "=" * 70)
print("16. SCIENTIFIC SAFETY AUDIT")
print("=" * 70)

print("Real Copernicus values:       YES")
print("Synthetic values:             NO")
print("Imputation:                   NO")
print("Interpolation:                NO")
print("Temporal interpolation:       NO")
print("Spatial interpolation:        NO")
print("Spatial averaging:            NO")
print("Resampling:                   NO")
print("Fabricated observations:      NO")
print("Fabricated dates:             NO")
print("Coordinate modification:      NO")
print("Label modification:           NO")

print("\nOriginal Copernicus grid:")
print("RETAINED")

print("\nProcessing operation:")
print("SOURCE TIME SLICE + ORIGINAL VALUES ONLY")

print("\nObservation date:")
print(selected_time.strftime("%Y-%m-%d"))


# ======================================================================
# FINAL SUMMARY
# ======================================================================

print("\n" + "=" * 70)
print("17. FINAL SSH PROCESSING SUMMARY")
print("=" * 70)

print("Source file:")
print(os.path.abspath(INPUT_FILE))

print("\nProcessed NetCDF:")
print(os.path.abspath(OUTPUT_NC))

print("\nProcessed CSV:")
print(os.path.abspath(OUTPUT_CSV))

print("\nVisualization:")
print(os.path.abspath(OUTPUT_PNG))

print("\nRegion:")
print(
    f"Longitude {lon_min_actual} -> {lon_max_actual}"
)

print(
    f"Latitude {lat_min_actual} -> {lat_max_actual}"
)

print("\nGrid:")
print(
    f"{lat.size} latitude × {lon.size} longitude"
)

print("\nTotal source grid cells:")
print(total_count)

print("Valid real SSH observations:")
print(finite_count)

print("Excluded missing/non-finite observations:")
print(missing_count)

print("\nObservation date:")
print(selected_time.strftime("%Y-%m-%d"))

print("\nScientific processing:")
print("Coordinate subset / original grid retained")
print("No interpolation")
print("No resampling")
print("No averaging")
print("No imputation")
print("No synthetic values")


# ======================================================================
# RESULT
# ======================================================================

print("\n" + "=" * 70)
print("SSH PROCESSING COMPLETE")
print("=" * 70)

print("PASS: SSH processing completed successfully.")
print("PASS: Original zos values preserved.")
print("PASS: Original Copernicus grid retained.")
print("PASS: No interpolation or resampling used.")
print("PASS: No imputation or synthetic values used.")

print("\nSARGAWATCH_RESULT=SSH_PROCESSING_COMPLETE")

print("=" * 70)