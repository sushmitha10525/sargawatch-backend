"""
======================================================================
SARGAWATCH STEP 13
SALINITY DOWNLOADER
======================================================================

PURPOSE
-------
Download the latest REAL sea-water salinity observation from
Copernicus Marine.

DATASET
-------
cmems_mod_glo_phy_my_0.083deg_P1D-m

VARIABLE
--------
so = Sea Water Salinity

REGION
------
Longitude: 40E to 120E
Latitude : -30N to 30N

DEPTH
-----
Automatically obtained from the REAL Copernicus depth coordinate.

TIME
----
Automatically obtained from the REAL Copernicus dataset time coordinate.

SCIENTIFIC SAFETY
-----------------
NO synthetic values
NO imputation
NO interpolation
NO temporal interpolation
NO spatial averaging
NO resampling
NO fabricated dates
NO fabricated coordinates
NO coordinate modification

VALIDATION DESIGN
-----------------
Copernicus download and NetCDF validation are intentionally performed
in separate Python processes.

Reason:
On Windows, the Copernicus Marine package can load native DLLs which
can conflict with the netCDF4 native DLL inside the same process.

The downloaded file itself is NOT modified.
======================================================================
"""

import os
import sys
import traceback
import subprocess
import json

import numpy as np
import pandas as pd
import xarray as xr
import copernicusmarine
from copernicusmarine import subset


# ======================================================================
# CONFIGURATION
# ======================================================================

DATASET_ID = "cmems_mod_glo_phy_my_0.083deg_P1D-m"

VARIABLE = "so"

OUTPUT_FOLDER = os.path.join(
    "datasets",
    "salinity"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_salinity.nc"
)

TEMP_OUTPUT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_salinity_download_temp.nc"
)

VALIDATOR_FILE = os.path.join(
    OUTPUT_FOLDER,
    "validate_salinity_download_temp.py"
)

MIN_LONGITUDE = 40.0
MAX_LONGITUDE = 120.0

MIN_LATITUDE = -30.0
MAX_LATITUDE = 30.0

MAX_DEPTHS_TO_PRINT = 20


# ======================================================================
# FAILURE HANDLER
# ======================================================================

def fail(message):

    print()
    print("=" * 70)
    print("SALINITY DOWNLOAD FAILED")
    print("=" * 70)

    print()
    print(message)

    print()
    print("SARGAWATCH_RESULT=SALINITY_DOWNLOAD_FAILED")

    sys.exit(1)


# ======================================================================
# TIME CONVERSION
# ======================================================================

def convert_time(value):
    """
    Convert a REAL decoded Copernicus time coordinate value.

    This function never creates a date.
    """

    try:

        timestamp = pd.to_datetime(
            value,
            errors="coerce"
        )

        if pd.isna(timestamp):
            return None

        return timestamp

    except Exception:

        return None


# ======================================================================
# FIND COORDINATE
# ======================================================================

def find_coordinate(ds, names):

    for name in names:

        if name in ds.coords:
            return name

        if name in ds.variables:
            return name

    return None


# ======================================================================
# OPEN ACTUAL COPERNICUS DATASET
# ======================================================================

def open_actual_dataset():

    print()
    print("=" * 70)
    print("OPENING ACTUAL COPERNICUS DATASET")
    print("=" * 70)

    print()
    print("Dataset:")
    print(DATASET_ID)

    try:

        ds = copernicusmarine.open_dataset(
            dataset_id=DATASET_ID
        )

        print()
        print("PASS: Actual Copernicus dataset opened.")

        return ds

    except Exception as exc:

        print()
        print("Could not open actual Copernicus dataset.")

        print()
        print("Error:")
        print(exc)

        print()
        print("Traceback:")
        traceback.print_exc()

        fail(
            "Copernicus actual dataset could not be opened."
        )


# ======================================================================
# READ ACTUAL TIME
# ======================================================================

def get_actual_time(ds):

    print()
    print("=" * 70)
    print("READING ACTUAL DATASET TIME COORDINATE")
    print("=" * 70)

    time_name = find_coordinate(
        ds,
        ["time"]
    )

    if time_name is None:

        fail(
            "No actual time coordinate was found."
        )

    print()
    print("Time coordinate:")
    print(time_name)

    try:

        raw_values = np.asarray(
            ds[time_name].values
        ).flatten()

    except Exception as exc:

        fail(
            "Could not read actual time coordinate.\n"
            f"Error: {exc}"
        )

    if len(raw_values) == 0:

        fail(
            "Actual time coordinate is empty."
        )

    print()
    print("Number of time values:")
    print(len(raw_values))

    print()
    print("First raw time value:")
    print(raw_values[0])

    print()
    print("Last raw time value:")
    print(raw_values[-1])

    converted_times = []

    for value in raw_values:

        converted = convert_time(value)

        if converted is not None:

            converted_times.append(
                converted
            )

    if len(converted_times) == 0:

        fail(
            "Actual time coordinate could not be converted "
            "to valid datetime values."
        )

    earliest = min(
        converted_times
    )

    latest = max(
        converted_times
    )

    print()
    print("=" * 70)
    print("ACTUAL DATASET TIME RANGE")
    print("=" * 70)

    print()
    print("Minimum actual time:")
    print(earliest)

    print()
    print("Maximum actual time:")
    print(latest)

    # ------------------------------------------------------------------
    # SAFETY CHECK
    # ------------------------------------------------------------------

    if latest.year < 1990:

        fail(
            "Actual dataset time was interpreted as an implausible "
            f"date: {latest}"
        )

    observation_date = latest.strftime(
        "%Y-%m-%d"
    )

    print()
    print("Latest REAL salinity observation:")
    print(observation_date)

    print()
    print(
        "PASS: Date came from the actual dataset time coordinate."
    )

    return latest, observation_date


# ======================================================================
# READ ACTUAL SURFACE DEPTH
# ======================================================================

def get_surface_depth(ds):

    print()
    print("=" * 70)
    print("READING ACTUAL DATASET DEPTH COORDINATE")
    print("=" * 70)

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

    if depth_name is None:

        print()
        print(
            "No depth coordinate found."
        )

        return None

    print()
    print("Depth coordinate:")
    print(depth_name)

    try:

        depth_values = np.asarray(
            ds[depth_name].values
        ).flatten()

        depth_values = depth_values[
            np.isfinite(depth_values)
        ]

    except Exception as exc:

        fail(
            "Could not read actual depth coordinate.\n"
            f"Error: {exc}"
        )

    if len(depth_values) == 0:

        fail(
            "Depth coordinate contains no finite values."
        )

    print()
    print("REAL depth values:")

    for depth in depth_values[
        :MAX_DEPTHS_TO_PRINT
    ]:

        print(
            f"  {float(depth)} m"
        )

    valid_depths = depth_values[
        depth_values >= 0
    ]

    if len(valid_depths) == 0:

        fail(
            "No valid non-negative real depth was found."
        )

    surface_depth = float(
        np.min(valid_depths)
    )

    print()
    print("Selected REAL surface depth:")
    print(
        f"  {surface_depth} m"
    )

    return surface_depth


# ======================================================================
# WRITE SEPARATE VALIDATOR
# ======================================================================

def create_validator():

    validator_code = r'''
import sys
import traceback
import numpy as np
import pandas as pd
import xarray as xr


# ======================================================================
# INPUTS
# ======================================================================

file_path = sys.argv[1]
expected_date = sys.argv[2]
expected_depth = float(sys.argv[3])
expected_min_lon = float(sys.argv[4])
expected_max_lon = float(sys.argv[5])
expected_min_lat = float(sys.argv[6])
expected_max_lat = float(sys.argv[7])


VARIABLE = "so"


# ======================================================================
# FAILURE
# ======================================================================

def fail(message):

    print()
    print("=" * 70)
    print("SALINITY FILE VALIDATION FAILED")
    print("=" * 70)

    print()
    print(message)

    print()
    print("SARGAWATCH_VALIDATION=FAILED")

    sys.exit(1)


# ======================================================================
# COORDINATE FINDER
# ======================================================================

def find_coordinate(ds, names):

    for name in names:

        if name in ds.coords:
            return name

        if name in ds.variables:
            return name

    return None


# ======================================================================
# TIME CONVERTER
# ======================================================================

def convert_time(value):

    try:

        timestamp = pd.to_datetime(
            value,
            errors="coerce"
        )

        if pd.isna(timestamp):
            return None

        return timestamp

    except Exception:

        return None


# ======================================================================
# OPEN FILE
# ======================================================================

print()
print("=" * 70)
print("SEPARATE SALINITY NETCDF VALIDATION PROCESS")
print("=" * 70)

print()
print("File:")
print(file_path)

try:

    downloaded = xr.open_dataset(
        file_path,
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
        "Downloaded salinity NetCDF could not be opened "
        "in the separate validation process."
    )


print()
print(
    "PASS: NetCDF opened successfully."
)


# ======================================================================
# VARIABLE
# ======================================================================

print()
print("=" * 70)
print("VERIFYING SALINITY VARIABLE")
print("=" * 70)

if VARIABLE not in downloaded.variables:

    available = list(
        downloaded.variables
    )

    downloaded.close()

    fail(
        f"Variable '{VARIABLE}' is missing.\n"
        f"Available variables: {available}"
    )


print()
print(
    f"PASS: Variable '{VARIABLE}' exists."
)


# ======================================================================
# TIME
# ======================================================================

print()
print("=" * 70)
print("VERIFYING REAL TIME")
print("=" * 70)

time_name = find_coordinate(
    downloaded,
    ["time"]
)

if time_name is None:

    downloaded.close()

    fail(
        "Downloaded file has no time coordinate."
    )


time_values = np.asarray(
    downloaded[time_name].values
).flatten()


if len(time_values) == 0:

    downloaded.close()

    fail(
        "Downloaded time coordinate is empty."
    )


times = []

for value in time_values:

    converted = convert_time(
        value
    )

    if converted is not None:

        times.append(
            converted
        )


if len(times) == 0:

    downloaded.close()

    fail(
        "Downloaded time could not be decoded."
    )


downloaded_latest = max(times)

expected_timestamp = pd.Timestamp(
    expected_date
)

print()
print("Downloaded REAL time:")
print(downloaded_latest)

print()
print("Expected REAL time:")
print(expected_timestamp)


if downloaded_latest != expected_timestamp:

    downloaded.close()

    fail(
        "Downloaded time does not match the actual "
        "Copernicus observation time.\n"
        f"Downloaded: {downloaded_latest}\n"
        f"Expected:   {expected_timestamp}"
    )


print()
print(
    "PASS: Downloaded time exactly matches "
    "the REAL Copernicus observation."
)


# ======================================================================
# DEPTH
# ======================================================================

print()
print("=" * 70)
print("VERIFYING REAL DEPTH")
print("=" * 70)

depth_name = find_coordinate(
    downloaded,
    [
        "depth",
        "deptht",
        "depthu",
        "depthv",
        "lev"
    ]
)

if depth_name is None:

    downloaded.close()

    fail(
        "Downloaded file has no depth coordinate."
    )


depth_values = np.asarray(
    downloaded[depth_name].values
).flatten()


depth_values = depth_values[
    np.isfinite(depth_values)
]


if len(depth_values) == 0:

    downloaded.close()

    fail(
        "Downloaded depth coordinate contains "
        "no finite values."
    )


print()
print("Downloaded REAL depth values:")

for depth in depth_values:

    print(
        f"  {float(depth)} m"
    )


if not np.any(
    np.isclose(
        depth_values,
        expected_depth,
        rtol=0,
        atol=1e-6
    )
):

    downloaded.close()

    fail(
        "Downloaded depth does not contain the selected "
        "REAL surface depth.\n"
        f"Expected: {expected_depth}"
    )


print()
print(
    "PASS: Downloaded depth matches "
    "the REAL Copernicus depth."
)


# ======================================================================
# LATITUDE
# ======================================================================

print()
print("=" * 70)
print("VERIFYING LATITUDE")
print("=" * 70)

lat_name = find_coordinate(
    downloaded,
    [
        "latitude",
        "lat"
    ]
)

if lat_name is None:

    downloaded.close()

    fail(
        "Downloaded file has no latitude coordinate."
    )


lat_values = np.asarray(
    downloaded[lat_name].values
).flatten()


lat_values = lat_values[
    np.isfinite(lat_values)
]


if len(lat_values) == 0:

    downloaded.close()

    fail(
        "Downloaded latitude coordinate contains "
        "no finite values."
    )


lat_min = float(
    np.min(lat_values)
)

lat_max = float(
    np.max(lat_values)
)


print()
print("Downloaded latitude range:")
print(
    f"{lat_min} to {lat_max}"
)


if not np.isclose(
    lat_min,
    expected_min_lat,
    rtol=0,
    atol=1e-5
):

    downloaded.close()

    fail(
        "Downloaded minimum latitude does not match "
        "requested region.\n"
        f"Expected:   {expected_min_lat}\n"
        f"Downloaded: {lat_min}"
    )


if not np.isclose(
    lat_max,
    expected_max_lat,
    rtol=0,
    atol=1e-5
):

    downloaded.close()

    fail(
        "Downloaded maximum latitude does not match "
        "requested region.\n"
        f"Expected:   {expected_max_lat}\n"
        f"Downloaded: {lat_max}"
    )


print()
print(
    "PASS: Latitude range matches requested region."
)


# ======================================================================
# LONGITUDE
# ======================================================================

print()
print("=" * 70)
print("VERIFYING LONGITUDE")
print("=" * 70)

lon_name = find_coordinate(
    downloaded,
    [
        "longitude",
        "lon"
    ]
)

if lon_name is None:

    downloaded.close()

    fail(
        "Downloaded file has no longitude coordinate."
    )


lon_values = np.asarray(
    downloaded[lon_name].values
).flatten()


lon_values = lon_values[
    np.isfinite(lon_values)
]


if len(lon_values) == 0:

    downloaded.close()

    fail(
        "Downloaded longitude coordinate contains "
        "no finite values."
    )


lon_min = float(
    np.min(lon_values)
)

lon_max = float(
    np.max(lon_values)
)


print()
print("Downloaded longitude range:")
print(
    f"{lon_min} to {lon_max}"
)


if not np.isclose(
    lon_min,
    expected_min_lon,
    rtol=0,
    atol=1e-5
):

    downloaded.close()

    fail(
        "Downloaded minimum longitude does not match "
        "requested region.\n"
        f"Expected:   {expected_min_lon}\n"
        f"Downloaded: {lon_min}"
    )


if not np.isclose(
    lon_max,
    expected_max_lon,
    rtol=0,
    atol=1e-5
):

    downloaded.close()

    fail(
        "Downloaded maximum longitude does not match "
        "requested region.\n"
        f"Expected:   {expected_max_lon}\n"
        f"Downloaded: {lon_max}"
    )


print()
print(
    "PASS: Longitude range matches requested region."
)


# ======================================================================
# SALINITY VALUES
# ======================================================================

print()
print("=" * 70)
print("VERIFYING REAL SALINITY VALUES")
print("=" * 70)

salinity = np.asarray(
    downloaded[VARIABLE].values
)


print()
print("Salinity array shape:")
print(
    salinity.shape
)


total_count = int(
    salinity.size
)


finite_mask = np.isfinite(
    salinity
)


finite_count = int(
    np.count_nonzero(
        finite_mask
    )
)


missing_count = (
    total_count -
    finite_count
)


print()
print("Total cells:")
print(
    f"{total_count:,}"
)


print()
print("Finite REAL salinity cells:")
print(
    f"{finite_count:,}"
)


print()
print("Missing/non-finite cells:")
print(
    f"{missing_count:,}"
)


if finite_count == 0:

    downloaded.close()

    fail(
        "Downloaded salinity contains zero finite values."
    )


finite_values = salinity[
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
print("REAL salinity statistics:")

print(
    f"Minimum: {minimum_value}"
)

print(
    f"Maximum: {maximum_value}"
)

print(
    f"Mean   : {mean_value}"
)


# ======================================================================
# DIMENSIONS
# ======================================================================

print()
print("=" * 70)
print("DATASET STRUCTURE")
print("=" * 70)

print()
print("Dimensions:")

for name, size in downloaded.sizes.items():

    print(
        f"  {name}: {size}"
    )


# ======================================================================
# ATTRIBUTES
# ======================================================================

print()
print("Salinity variable attributes:")

for key, value in downloaded[
    VARIABLE
].attrs.items():

    print(
        f"  {key}: {value}"
    )


# ======================================================================
# CLOSE
# ======================================================================

try:

    downloaded.close()

except Exception:

    pass


# ======================================================================
# SUCCESS
# ======================================================================

print()
print("=" * 70)
print("SALINITY FILE VALIDATION COMPLETE")
print("=" * 70)

print()
print(
    "PASS: REAL salinity NetCDF validated successfully."
)

print()
print(
    "SARGAWATCH_VALIDATION=PASS"
)
'''

    try:

        with open(
            VALIDATOR_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                validator_code
            )

    except Exception as exc:

        fail(
            "Could not create separate salinity validator.\n"
            f"Error: {exc}"
        )


# ======================================================================
# RUN SEPARATE VALIDATOR
# ======================================================================

def run_separate_validator(
    latest_time,
    surface_depth
):

    print()
    print("=" * 70)
    print("RUNNING SEPARATE SALINITY VALIDATION PROCESS")
    print("=" * 70)

    create_validator()

    python_executable = sys.executable

    command = [
        python_executable,
        VALIDATOR_FILE,
        TEMP_OUTPUT_FILE,
        latest_time.strftime("%Y-%m-%d"),
        str(surface_depth),
        str(MIN_LONGITUDE),
        str(MAX_LONGITUDE),
        str(MIN_LATITUDE),
        str(MAX_LATITUDE)
    ]

    print()
    print("Validation Python executable:")
    print(python_executable)

    print()
    print(
        "Starting independent validation process..."
    )

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
        )

    except Exception as exc:

        fail(
            "Could not start the separate salinity validation "
            "process.\n"
            f"Error: {exc}"
        )


    # --------------------------------------------------------------
    # PRINT VALIDATOR OUTPUT
    # --------------------------------------------------------------

    if result.stdout:

        print()
        print(
            result.stdout
        )


    if result.stderr:

        print()
        print(
            "VALIDATOR STDERR:"
        )

        print(
            result.stderr
        )


    # --------------------------------------------------------------
    # VALIDATOR RESULT
    # --------------------------------------------------------------

    if result.returncode != 0:

        fail(
            "Separate salinity NetCDF validation failed.\n"
            "The downloaded file has NOT been promoted to "
            "the production location."
        )


    if "SARGAWATCH_VALIDATION=PASS" not in result.stdout:

        fail(
            "Separate validation process exited successfully, "
            "but the required validation PASS marker was not found."
        )


    print()
    print(
        "PASS: Separate salinity NetCDF validation completed."
    )


# ======================================================================
# MAIN
# ======================================================================

print("=" * 70)
print("SARGAWATCH STEP 13")
print("SALINITY DOWNLOADER")
print("=" * 70)

print()
print("Dataset:")
print(DATASET_ID)

print()
print("Variable:")
print(
    f"{VARIABLE} = Sea Water Salinity"
)

print()
print("Region:")
print(
    f"Longitude: {MIN_LONGITUDE}E to "
    f"{MAX_LONGITUDE}E"
)

print(
    f"Latitude : {MIN_LATITUDE} to "
    f"{MAX_LATITUDE}"
)

print()
print("Observation date:")
print(
    "Automatically obtained from the REAL "
    "dataset time coordinate."
)

print()
print("Depth:")
print(
    "Automatically obtained from the REAL "
    "dataset depth coordinate."
)


# ======================================================================
# STEP 1
# OPEN ACTUAL DATASET
# ======================================================================

ds = open_actual_dataset()


# ======================================================================
# STEP 2
# VERIFY VARIABLE
# ======================================================================

print()
print("=" * 70)
print("2. VERIFYING SALINITY VARIABLE")
print("=" * 70)

if VARIABLE not in ds.variables:

    print()
    print("Available variables:")

    for name in ds.variables:

        print(
            f"  {name}"
        )

    try:
        ds.close()
    except Exception:
        pass

    fail(
        f"Required variable '{VARIABLE}' was not found."
    )


print()
print(
    f"PASS: Required variable '{VARIABLE}' exists."
)


# ======================================================================
# STEP 3
# GET REAL TIME
# ======================================================================

latest_time, observation_date = get_actual_time(
    ds
)


# ======================================================================
# STEP 4
# GET REAL DEPTH
# ======================================================================

surface_depth = get_surface_depth(
    ds
)


# ======================================================================
# DATASET STRUCTURE
# ======================================================================

print()
print("=" * 70)
print("DATASET STRUCTURE")
print("=" * 70)

print()
print("Dimensions:")

for name, size in ds.sizes.items():

    print(
        f"  {name}: {size}"
    )


# ======================================================================
# CLOSE DISCOVERY DATASET
# ======================================================================

try:

    ds.close()

except Exception:

    pass


# ======================================================================
# STEP 5
# PREPARE OUTPUT
# ======================================================================

print()
print("=" * 70)
print("5. PREPARING SALINITY DOWNLOAD")
print("=" * 70)

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


if os.path.exists(
    TEMP_OUTPUT_FILE
):

    try:

        os.remove(
            TEMP_OUTPUT_FILE
        )

    except Exception as exc:

        fail(
            "Could not remove previous temporary salinity file.\n"
            f"Error: {exc}"
        )


# ======================================================================
# STEP 6
# DOWNLOAD
# ======================================================================

print()
print("=" * 70)
print("6. DOWNLOADING LATEST REAL SALINITY")
print("=" * 70)

print()
print("Dataset:")
print(DATASET_ID)

print()
print("Variable:")
print(VARIABLE)

print()
print("Actual observation date:")
print(observation_date)

print()
print("Region:")
print(
    f"{MIN_LONGITUDE}E to "
    f"{MAX_LONGITUDE}E"
)

print(
    f"{MIN_LATITUDE} to "
    f"{MAX_LATITUDE}"
)

print()
print("Actual surface depth:")
print(
    f"{surface_depth} m"
)


# ======================================================================
# SUBSET PARAMETERS
# ======================================================================

subset_kwargs = {

    "dataset_id":
        DATASET_ID,

    "variables":
        [
            VARIABLE
        ],

    "minimum_longitude":
        MIN_LONGITUDE,

    "maximum_longitude":
        MAX_LONGITUDE,

    "minimum_latitude":
        MIN_LATITUDE,

    "maximum_latitude":
        MAX_LATITUDE,

    "start_datetime":
        f"{observation_date}T00:00:00",

    "end_datetime":
        f"{observation_date}T00:00:00",

    "output_directory":
        OUTPUT_FOLDER,

    "output_filename":
        os.path.basename(
            TEMP_OUTPUT_FILE
        ),

    "force_download":
        True,

    "minimum_depth":
        surface_depth,

    "maximum_depth":
        surface_depth
}


# ======================================================================
# EXECUTE COPERNICUS DOWNLOAD
# ======================================================================

try:

    subset(
        **subset_kwargs
    )

except Exception as exc:

    print()
    print("=" * 70)
    print("COPERNICUS SALINITY SUBSET FAILED")
    print("=" * 70)

    print()
    print("Error:")
    print(exc)

    print()
    print("Requested observation date:")
    print(observation_date)

    print()
    print("Actual dataset maximum obtained:")
    print(latest_time)

    print()
    print("Traceback:")
    traceback.print_exc()

    fail(
        "Copernicus rejected the salinity subset request."
    )


print()
print(
    "PASS: Copernicus salinity subset completed."
)


# ======================================================================
# STEP 7
# VERIFY FILE EXISTS
# ======================================================================

print()
print("=" * 70)
print("7. VERIFYING DOWNLOADED FILE")
print("=" * 70)

if not os.path.exists(
    TEMP_OUTPUT_FILE
):

    fail(
        "Expected salinity NetCDF file was not created."
    )


file_size = os.path.getsize(
    TEMP_OUTPUT_FILE
)


print()
print("Temporary file:")
print(
    TEMP_OUTPUT_FILE
)

print()
print("File size:")
print(
    f"{file_size:,} bytes"
)


if file_size <= 0:

    fail(
        "Downloaded salinity file is empty."
    )


print()
print(
    "PASS: Downloaded NetCDF file is non-empty."
)


# ======================================================================
# STEP 8
# SEPARATE VALIDATION PROCESS
# ======================================================================

run_separate_validator(
    latest_time,
    surface_depth
)


# ======================================================================
# REMOVE VALIDATOR SCRIPT
# ======================================================================

try:

    if os.path.exists(
        VALIDATOR_FILE
    ):

        os.remove(
            VALIDATOR_FILE
        )

except Exception:

    pass


# ======================================================================
# STEP 9
# SAVE VERIFIED FILE
# ======================================================================

print()
print("=" * 70)
print("9. SAVING VERIFIED SALINITY DATASET")
print("=" * 70)


try:

    if os.path.exists(
        OUTPUT_FILE
    ):

        os.remove(
            OUTPUT_FILE
        )

    os.replace(
        TEMP_OUTPUT_FILE,
        OUTPUT_FILE
    )

except Exception as exc:

    fail(
        "Could not move verified salinity file "
        "to production output.\n"
        f"Error: {exc}"
    )


# ======================================================================
# FINAL SUCCESS
# ======================================================================

print()
print("=" * 70)
print("SALINITY DOWNLOAD COMPLETE")
print("=" * 70)

print()
print("Production file:")
print(
    OUTPUT_FILE
)

print()
print("Dataset:")
print(
    DATASET_ID
)

print()
print("Variable:")
print(
    VARIABLE
)

print()
print("Actual observation date:")
print(
    observation_date
)

print()
print("Actual surface depth:")
print(
    f"{surface_depth} m"
)

print()
print("Region:")
print(
    f"{MIN_LONGITUDE}E to "
    f"{MAX_LONGITUDE}E, "
    f"{MIN_LATITUDE} to "
    f"{MAX_LATITUDE}"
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
    "SARGAWATCH_RESULT=SALINITY_DOWNLOAD_COMPLETE"
)