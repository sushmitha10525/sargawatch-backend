"""
======================================================================
SARGAWATCH STEP 14
SALINITY PROCESSING
======================================================================

PURPOSE
-------
Process the VERIFIED REAL Copernicus Marine salinity dataset.

INPUT
-----
datasets/salinity/indian_ocean_salinity.nc

VARIABLE
--------
so = Sea Water Salinity

OUTPUT
------
processed_data/indian_ocean_salinity_processed.nc
processed_data/sargawatch_grid_salinity.csv
processed_data/indian_ocean_salinity_map.png

REGION
------
Longitude: 40E to 120E
Latitude : -30N to 30N

SCIENTIFIC SAFETY
-----------------
NO synthetic values
NO imputation
NO interpolation
NO temporal interpolation
NO spatial averaging
NO resampling
NO coordinate modification
NO fabricated dates
NO fabricated values

IMPORTANT
---------
The downloaded file already contains:

    time      = 1
    depth     = 1
    latitude  = 721
    longitude = 961

Therefore this processing step does NOT search for a nearby depth
or time. It simply reads the single REAL observation already present
in the verified downloaded file.

Missing values remain missing.
======================================================================
"""

import os
import sys
import traceback

import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ======================================================================
# CONFIGURATION
# ======================================================================

INPUT_FILE = os.path.join(
    "datasets",
    "salinity",
    "indian_ocean_salinity.nc"
)

OUTPUT_FOLDER = "processed_data"

OUTPUT_NC = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_salinity_processed.nc"
)

OUTPUT_CSV = os.path.join(
    OUTPUT_FOLDER,
    "sargawatch_grid_salinity.csv"
)

OUTPUT_PNG = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_salinity_map.png"
)

VARIABLE = "so"

MIN_LONGITUDE = 40.0
MAX_LONGITUDE = 120.0

MIN_LATITUDE = -30.0
MAX_LATITUDE = 30.0


# ======================================================================
# HEADER
# ======================================================================

print("=" * 70)
print("SARGAWATCH STEP 14")
print("SALINITY PROCESSING")
print("=" * 70)

print()
print("Input:")
print(INPUT_FILE)

print()
print("Variable:")
print(VARIABLE)

print()
print("Region:")
print(
    f"Longitude: {MIN_LONGITUDE}E to {MAX_LONGITUDE}E"
)

print(
    f"Latitude : {MIN_LATITUDE} to {MAX_LATITUDE}"
)


# ======================================================================
# FAILURE FUNCTION
# ======================================================================

def fail(message):

    print()
    print("=" * 70)
    print("SALINITY PROCESSING FAILED")
    print("=" * 70)

    print()
    print(message)

    print()
    print("SARGAWATCH_RESULT=SALINITY_PROCESSING_FAILED")

    sys.exit(1)


# ======================================================================
# CREATE OUTPUT DIRECTORY
# ======================================================================

try:

    os.makedirs(
        OUTPUT_FOLDER,
        exist_ok=True
    )

except Exception as exc:

    fail(
        "Could not create processed_data directory.\n"
        f"Error: {exc}"
    )


# ======================================================================
# STEP 1
# CHECK INPUT FILE
# ======================================================================

print()
print("=" * 70)
print("1. CHECKING VERIFIED SALINITY FILE")
print("=" * 70)

if not os.path.exists(INPUT_FILE):

    fail(
        "Verified salinity input file was not found:\n"
        f"{INPUT_FILE}"
    )


file_size = os.path.getsize(
    INPUT_FILE
)

print()
print("Salinity file found:")
print(INPUT_FILE)

print()
print("File size:")
print(
    f"{file_size:,} bytes"
)

if file_size <= 0:

    fail(
        "Salinity input file is empty."
    )

print()
print(
    "PASS: Input file exists and is non-empty."
)


# ======================================================================
# STEP 2
# OPEN DATASET
# ======================================================================

print()
print("=" * 70)
print("2. OPENING SALINITY DATASET")
print("=" * 70)

ds = None

try:

    ds = xr.open_dataset(
        INPUT_FILE,
        engine="netcdf4"
    )

except Exception as exc:

    print()
    print("NetCDF open error:")
    print(exc)

    print()
    print("Traceback:")
    traceback.print_exc()

    fail(
        "Could not open the verified salinity NetCDF."
    )


print()
print(
    "PASS: Salinity dataset opened successfully."
)


# ======================================================================
# STEP 3
# VERIFY VARIABLES
# ======================================================================

print()
print("=" * 70)
print("3. VERIFYING VARIABLES")
print("=" * 70)

print()
print("Available data variables:")

for name in ds.data_vars:

    print(
        f"  {name}"
    )


if VARIABLE not in ds.data_vars:

    ds.close()

    fail(
        f"Required salinity variable '{VARIABLE}' "
        "was not found."
    )


print()
print(
    f"PASS: '{VARIABLE}' = Sea Water Salinity found."
)


# ======================================================================
# STEP 4
# FIND COORDINATES
# ======================================================================

print()
print("=" * 70)
print("4. IDENTIFYING COORDINATES")
print("=" * 70)


def find_coordinate(dataset, names):

    for name in names:

        if name in dataset.coords:

            return name

        if name in dataset.variables:

            return name

    return None


time_name = find_coordinate(
    ds,
    ["time"]
)

depth_name = find_coordinate(
    ds,
    [
        "depth",
        "deptht",
        "depthu",
        "depthv",
        "lev"
    ]
)

lat_name = find_coordinate(
    ds,
    [
        "latitude",
        "lat"
    ]
)

lon_name = find_coordinate(
    ds,
    [
        "longitude",
        "lon"
    ]
)


print()
print("Time coordinate:")
print(time_name)

print()
print("Depth coordinate:")
print(depth_name)

print()
print("Latitude coordinate:")
print(lat_name)

print()
print("Longitude coordinate:")
print(lon_name)


if time_name is None:

    ds.close()

    fail(
        "Time coordinate was not found."
    )


if depth_name is None:

    ds.close()

    fail(
        "Depth coordinate was not found."
    )


if lat_name is None:

    ds.close()

    fail(
        "Latitude coordinate was not found."
    )


if lon_name is None:

    ds.close()

    fail(
        "Longitude coordinate was not found."
    )


print()
print(
    "PASS: Required coordinates found."
)


# ======================================================================
# STEP 5
# VERIFY DATASET DIMENSIONS
# ======================================================================

print()
print("=" * 70)
print("5. VERIFYING DATASET DIMENSIONS")
print("=" * 70)

print()
print("Dataset dimensions:")

for name, size in ds.sizes.items():

    print(
        f"  {name}: {size}"
    )


expected_dimensions = {
    "time": 1,
    "depth": 1,
    "latitude": 721,
    "longitude": 961
}


for dimension, expected_size in expected_dimensions.items():

    if dimension not in ds.sizes:

        ds.close()

        fail(
            f"Expected dimension '{dimension}' "
            "was not found."
        )

    actual_size = ds.sizes[
        dimension
    ]

    if actual_size != expected_size:

        ds.close()

        fail(
            f"Dimension '{dimension}' has unexpected size.\n"
            f"Expected: {expected_size}\n"
            f"Actual:   {actual_size}"
        )


print()
print(
    "PASS: Dataset dimensions are exactly:"
)

print(
    "time=1, depth=1, latitude=721, longitude=961"
)


# ======================================================================
# STEP 6
# READ REAL TIME
# ======================================================================

print()
print("=" * 70)
print("6. READING REAL OBSERVATION TIME")
print("=" * 70)

time_values = np.asarray(
    ds[time_name].values
).flatten()


if len(time_values) != 1:

    ds.close()

    fail(
        "Expected exactly one REAL time value "
        f"but found {len(time_values)}."
    )


observation_time = pd.to_datetime(
    time_values[0],
    errors="coerce"
)


if pd.isna(observation_time):

    ds.close()

    fail(
        "The REAL salinity observation time "
        "could not be decoded."
    )


print()
print("REAL observation time:")
print(
    observation_time
)

print()
print(
    "PASS: Exactly one REAL observation time found."
)


# ======================================================================
# STEP 7
# READ REAL DEPTH
# ======================================================================

print()
print("=" * 70)
print("7. READING REAL SURFACE DEPTH")
print("=" * 70)

depth_values = np.asarray(
    ds[depth_name].values
).flatten()


depth_values = depth_values[
    np.isfinite(depth_values)
]


if len(depth_values) != 1:

    ds.close()

    fail(
        "Expected exactly one REAL depth value "
        f"but found {len(depth_values)}."
    )


surface_depth = float(
    depth_values[0]
)


print()
print("REAL depth:")
print(
    f"{surface_depth} m"
)

print()
print(
    "PASS: Exactly one REAL depth value found."
)


# ======================================================================
# STEP 8
# READ REAL LATITUDE
# ======================================================================

print()
print("=" * 70)
print("8. VERIFYING REAL LATITUDE GRID")
print("=" * 70)

lat = np.asarray(
    ds[lat_name].values
)


lat_finite = lat[
    np.isfinite(lat)
]


if len(lat_finite) == 0:

    ds.close()

    fail(
        "Latitude coordinate contains no finite values."
    )


lat_min = float(
    np.min(lat_finite)
)

lat_max = float(
    np.max(lat_finite)
)


print()
print("Latitude range:")
print(
    f"{lat_min} to {lat_max}"
)

print()
print("Latitude count:")
print(
    len(lat)
)


if not np.isclose(
    lat_min,
    MIN_LATITUDE,
    rtol=0,
    atol=1e-6
):

    ds.close()

    fail(
        "Latitude minimum does not match requested region.\n"
        f"Expected: {MIN_LATITUDE}\n"
        f"Actual:   {lat_min}"
    )


if not np.isclose(
    lat_max,
    MAX_LATITUDE,
    rtol=0,
    atol=1e-6
):

    ds.close()

    fail(
        "Latitude maximum does not match requested region.\n"
        f"Expected: {MAX_LATITUDE}\n"
        f"Actual:   {lat_max}"
    )


print()
print(
    "PASS: REAL latitude grid preserved."
)


# ======================================================================
# STEP 9
# READ REAL LONGITUDE
# ======================================================================

print()
print("=" * 70)
print("9. VERIFYING REAL LONGITUDE GRID")
print("=" * 70)

lon = np.asarray(
    ds[lon_name].values
)


lon_finite = lon[
    np.isfinite(lon)
]


if len(lon_finite) == 0:

    ds.close()

    fail(
        "Longitude coordinate contains no finite values."
    )


lon_min = float(
    np.min(lon_finite)
)

lon_max = float(
    np.max(lon_finite)
)


print()
print("Longitude range:")
print(
    f"{lon_min} to {lon_max}"
)

print()
print("Longitude count:")
print(
    len(lon)
)


if not np.isclose(
    lon_min,
    MIN_LONGITUDE,
    rtol=0,
    atol=1e-6
):

    ds.close()

    fail(
        "Longitude minimum does not match requested region.\n"
        f"Expected: {MIN_LONGITUDE}\n"
        f"Actual:   {lon_min}"
    )


if not np.isclose(
    lon_max,
    MAX_LONGITUDE,
    rtol=0,
    atol=1e-6
):

    ds.close()

    fail(
        "Longitude maximum does not match requested region.\n"
        f"Expected: {MAX_LONGITUDE}\n"
        f"Actual:   {lon_max}"
    )


print()
print(
    "PASS: REAL longitude grid preserved."
)


# ======================================================================
# STEP 10
# READ SALINITY WITHOUT INTERPOLATION
# ======================================================================

print()
print("=" * 70)
print("10. READING REAL SALINITY VALUES")
print("=" * 70)

salinity = ds[
    VARIABLE
]


print()
print("Original salinity dimensions:")
print(
    salinity.dims
)

print()
print("Original salinity shape:")
print(
    salinity.shape
)


# ----------------------------------------------------------------------
# IMPORTANT
# ----------------------------------------------------------------------
# The verified download already contains exactly one time and one depth.
#
# We use isel only to remove those singleton dimensions.
#
# This is NOT interpolation.
# This is NOT nearest-neighbour selection.
# This does NOT change the coordinate values.
# ----------------------------------------------------------------------

if time_name in salinity.dims:

    if salinity.sizes[
        time_name
    ] != 1:

        ds.close()

        fail(
            "Expected exactly one time dimension."
        )

    salinity = salinity.isel(
        {
            time_name: 0
        },
        drop=True
    )


if depth_name in salinity.dims:

    if salinity.sizes[
        depth_name
    ] != 1:

        ds.close()

        fail(
            "Expected exactly one depth dimension."
        )

    salinity = salinity.isel(
        {
            depth_name: 0
        },
        drop=True
    )


print()
print("Processed salinity dimensions:")
print(
    salinity.dims
)

print()
print("Processed salinity shape:")
print(
    salinity.shape
)


expected_shape = (
    721,
    961
)


if salinity.shape != expected_shape:

    ds.close()

    fail(
        "Processed salinity shape is incorrect.\n"
        f"Expected: {expected_shape}\n"
        f"Actual:   {salinity.shape}"
    )


print()
print(
    "PASS: Real salinity grid is 721 × 961."
)


# ======================================================================
# STEP 11
# LOAD REAL VALUES
# ======================================================================

print()
print("=" * 70)
print("11. LOADING REAL SALINITY VALUES")
print("=" * 70)

try:

    salinity_values = np.asarray(
        salinity.load().values,
        dtype=float
    )

except Exception as exc:

    ds.close()

    fail(
        "Could not load salinity values.\n"
        f"Error: {exc}"
    )


print()
print(
    "PASS: Salinity values loaded."
)


# ======================================================================
# STEP 12
# CHECK MISSING VALUES
# ======================================================================

print()
print("=" * 70)
print("12. CHECKING REAL / MISSING VALUES")
print("=" * 70)

total_cells = int(
    salinity_values.size
)

finite_mask = np.isfinite(
    salinity_values
)

finite_count = int(
    np.count_nonzero(
        finite_mask
    )
)

missing_count = (
    total_cells -
    finite_count
)


print()
print("Total cells:")
print(
    f"{total_cells:,}"
)

print()
print("Finite REAL cells:")
print(
    f"{finite_count:,}"
)

print()
print("Missing/non-finite cells:")
print(
    f"{missing_count:,}"
)


if total_cells != 692881:

    ds.close()

    fail(
        "Unexpected number of grid cells.\n"
        f"Expected: 692881\n"
        f"Actual:   {total_cells}"
    )


if finite_count == 0:

    ds.close()

    fail(
        "No finite salinity observations were found."
    )


print()
print(
    "PASS: Real and missing cells preserved."
)


# ======================================================================
# STEP 13
# SALINITY STATISTICS
# ======================================================================

print()
print("=" * 70)
print("13. REAL SALINITY STATISTICS")
print("=" * 70)

finite_values = salinity_values[
    finite_mask
]


minimum_value = float(
    np.min(finite_values)
)

maximum_value = float(
    np.max(finite_values)
)

mean_value = float(
    np.mean(finite_values)
)


print()
print("Minimum:")
print(
    f"{minimum_value}"
)

print()
print("Maximum:")
print(
    f"{maximum_value}"
)

print()
print("Mean:")
print(
    f"{mean_value}"
)


# ======================================================================
# STEP 14
# CREATE PROCESSED NETCDF
# ======================================================================

print()
print("=" * 70)
print("14. CREATING PROCESSED SALINITY NETCDF")
print("=" * 70)

# ----------------------------------------------------------------------
# Rename only the DATA VARIABLE.
#
# Original:
#     so
#
# Processed:
#     salinity
#
# Values and coordinates are unchanged.
# ----------------------------------------------------------------------

processed_salinity = salinity.rename(
    "salinity"
)


processed = xr.Dataset(
    {
        "salinity": processed_salinity
    }
)


# Preserve useful provenance attributes.

processed.attrs[
    "source_dataset"
] = "cmems_mod_glo_phy_my_0.083deg_P1D-m"

processed.attrs[
    "source_variable"
] = "so"

processed.attrs[
    "processing"
] = (
    "Direct extraction of the verified REAL Copernicus "
    "surface salinity observation. No interpolation, "
    "imputation, resampling, or spatial averaging."
)

processed.attrs[
    "observation_date"
] = observation_time.strftime(
    "%Y-%m-%d"
)

processed.attrs[
    "surface_depth_m"
] = surface_depth

processed.attrs[
    "region"
] = (
    "40E-120E, -30N-30N"
)


# ----------------------------------------------------------------------
# Remove previous output only after all checks above have passed.
# ----------------------------------------------------------------------

if os.path.exists(
    OUTPUT_NC
):

    try:

        os.remove(
            OUTPUT_NC
        )

    except Exception as exc:

        ds.close()
        processed.close()

        fail(
            "Could not remove previous processed salinity file.\n"
            f"Error: {exc}"
        )


try:

    processed.to_netcdf(
        OUTPUT_NC,
        engine="netcdf4"
    )

except Exception as exc:

    ds.close()
    processed.close()

    print()
    print("NetCDF write error:")
    print(exc)

    fail(
        "Could not create processed salinity NetCDF."
    )


print()
print(
    "PASS: Processed salinity NetCDF saved."
)

print()
print(
    OUTPUT_NC
)


# ======================================================================
# STEP 15
# CREATE CSV
# ======================================================================

print()
print("=" * 70)
print("15. CREATING SALINITY GRID CSV")
print("=" * 70)

# ----------------------------------------------------------------------
# IMPORTANT:
#
# Only FINITE observations are written to CSV.
#
# Missing observations are NOT replaced.
# Missing observations are NOT interpolated.
# Missing observations are NOT averaged.
#
# This CSV therefore contains only REAL observed salinity cells.
# ----------------------------------------------------------------------

lat_grid, lon_grid = np.meshgrid(
    lat,
    lon,
    indexing="ij"
)


finite_indices = np.where(
    finite_mask
)


csv_lat = lat_grid[
    finite_indices
]

csv_lon = lon_grid[
    finite_indices
]

csv_salinity = salinity_values[
    finite_indices
]


salinity_df = pd.DataFrame(
    {
        "latitude": csv_lat,
        "longitude": csv_lon,
        "salinity": csv_salinity
    }
)


# Add the actual observation date.

salinity_df.insert(
    0,
    "observation_date",
    observation_time.strftime(
        "%Y-%m-%d"
    )
)


# Add the actual surface depth.

salinity_df.insert(
    1,
    "depth_m",
    surface_depth
)


print()
print("CSV REAL observation rows:")
print(
    f"{len(salinity_df):,}"
)


if len(salinity_df) != finite_count:

    ds.close()
    processed.close()

    fail(
        "CSV row count does not match finite REAL "
        "salinity observations."
    )


try:

    salinity_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

except Exception as exc:

    ds.close()
    processed.close()

    fail(
        "Could not save salinity CSV.\n"
        f"Error: {exc}"
    )


print()
print(
    "PASS: Salinity grid CSV saved."
)

print()
print(
    OUTPUT_CSV
)


# ======================================================================
# STEP 16
# CREATE MAP
# ======================================================================

print()
print("=" * 70)
print("16. CREATING SALINITY MAP")
print("=" * 70)

plt.figure(
    figsize=(12, 7)
)


mesh = plt.pcolormesh(
    lon,
    lat,
    salinity_values,
    shading="auto"
)


plt.colorbar(
    mesh,
    label="Sea Water Salinity"
)


plt.xlabel(
    "Longitude (°E)"
)

plt.ylabel(
    "Latitude (°N)"
)


plt.title(
    "SARGAWATCH - Indian Ocean Surface Salinity"
)


plt.xlim(
    MIN_LONGITUDE,
    MAX_LONGITUDE
)

plt.ylim(
    MIN_LATITUDE,
    MAX_LATITUDE
)


plt.grid(
    True,
    alpha=0.3
)


try:

    plt.savefig(
        OUTPUT_PNG,
        dpi=200,
        bbox_inches="tight"
    )

except Exception as exc:

    plt.close()

    ds.close()
    processed.close()

    fail(
        "Could not save salinity map.\n"
        f"Error: {exc}"
    )


plt.close()


print()
print(
    "PASS: Salinity map saved."
)

print()
print(
    OUTPUT_PNG
)


# ======================================================================
# STEP 17
# FINAL PROCESSED-DATA VERIFICATION
# ======================================================================

print()
print("=" * 70)
print("17. FINAL PROCESSED-DATA VERIFICATION")
print("=" * 70)

try:

    check_ds = xr.open_dataset(
        OUTPUT_NC,
        engine="netcdf4"
    )

except Exception as exc:

    ds.close()
    processed.close()

    fail(
        "Could not reopen the processed salinity NetCDF "
        "for final verification.\n"
        f"Error: {exc}"
    )


print()
print("Processed variables:")
print(
    list(check_ds.data_vars)
)


if "salinity" not in check_ds.data_vars:

    check_ds.close()
    ds.close()
    processed.close()

    fail(
        "Processed NetCDF does not contain "
        "'salinity' variable."
    )


check_salinity = np.asarray(
    check_ds["salinity"].values,
    dtype=float
)


if check_salinity.shape != (
    721,
    961
):

    check_ds.close()
    ds.close()
    processed.close()

    fail(
        "Processed NetCDF shape changed unexpectedly.\n"
        f"Expected: (721, 961)\n"
        f"Actual:   {check_salinity.shape}"
    )


# ----------------------------------------------------------------------
# Verify values were not changed.
# ----------------------------------------------------------------------

original_values = salinity_values


same_mask = (
    np.isnan(original_values) &
    np.isnan(check_salinity)
)

equal_finite = (
    np.isfinite(original_values) &
    np.isfinite(check_salinity) &
    np.isclose(
        original_values,
        check_salinity,
        rtol=0,
        atol=0
    )
)

value_match = np.all(
    same_mask | equal_finite
)


if not value_match:

    check_ds.close()
    ds.close()
    processed.close()

    fail(
        "Processed salinity values do not exactly match "
        "the values read from the verified input."
    )


print()
print(
    "PASS: Processed salinity values exactly match "
    "the verified input values."
)


# ----------------------------------------------------------------------
# Verify missing mask.
# ----------------------------------------------------------------------

original_missing = np.isnan(
    original_values
)

processed_missing = np.isnan(
    check_salinity
)


if not np.array_equal(
    original_missing,
    processed_missing
):

    check_ds.close()
    ds.close()
    processed.close()

    fail(
        "Missing-value mask changed during processing."
    )


print()
print(
    "PASS: Missing-value mask preserved exactly."
)


# ----------------------------------------------------------------------
# Close verification dataset.
# ----------------------------------------------------------------------

check_ds.close()


# ======================================================================
# CLOSE ORIGINAL DATASETS
# ======================================================================

try:

    ds.close()

except Exception:

    pass


try:

    processed.close()

except Exception:

    pass


# ======================================================================
# FINAL SUCCESS
# ======================================================================

print()
print("=" * 70)
print("SALINITY PROCESSING COMPLETE")
print("=" * 70)

print()
print("Input:")
print(
    INPUT_FILE
)

print()
print("Processed NetCDF:")
print(
    OUTPUT_NC
)

print()
print("Processed CSV:")
print(
    OUTPUT_CSV
)

print()
print("Map:")
print(
    OUTPUT_PNG
)

print()
print("REAL observation date:")
print(
    observation_time.strftime(
        "%Y-%m-%d"
    )
)

print()
print("REAL surface depth:")
print(
    f"{surface_depth} m"
)

print()
print("Grid:")
print(
    "721 × 961"
)

print()
print("Total cells:")
print(
    f"{total_cells:,}"
)

print()
print("Finite REAL observations:")
print(
    f"{finite_count:,}"
)

print()
print("Missing observations:")
print(
    f"{missing_count:,}"
)

print()
print("Scientific safety:")
print("NO synthetic values")
print("NO imputation")
print("NO interpolation")
print("NO temporal interpolation")
print("NO spatial averaging")
print("NO resampling")
print("NO fabricated dates")
print("NO fabricated coordinates")
print("NO coordinate modification")

print()
print(
    "SARGAWATCH_RESULT=SALINITY_PROCESSING_COMPLETE"
)