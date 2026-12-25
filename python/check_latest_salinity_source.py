"""
======================================================================
SARGAWATCH
SALINITY LATEST SOURCE DATE CHECKER
======================================================================

PURPOSE
-------
Check the latest REAL available sea-water salinity observation
from Copernicus Marine.

CHECK-ONLY SCRIPT

This script does NOT:
- download salinity
- process salinity
- replace salinity files
- modify existing data
- interpolate
- impute
- average
- resample
- fabricate observations
- fabricate dates
- modify coordinates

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
======================================================================
"""

import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xarray as xr
import copernicusmarine


# =====================================================================
# CONFIGURATION
# =====================================================================

DATASET_ID = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
VARIABLE = "so"

LOCAL_SALINITY_FILE = os.path.join(
    "datasets",
    "salinity",
    "indian_ocean_salinity.nc"
)

PROCESSED_SALINITY_FILE = os.path.join(
    "processed_data",
    "indian_ocean_salinity_processed.nc"
)

MIN_LONGITUDE = 40.0
MAX_LONGITUDE = 120.0

MIN_LATITUDE = -30.0
MAX_LATITUDE = 30.0


# =====================================================================
# HEADER
# =====================================================================

print("=" * 70)
print("SARGAWATCH SALINITY LATEST SOURCE DATE CHECKER")
print("=" * 70)

print()
print("SCIENTIFIC SAFETY MODE")
print("-" * 70)
print("Real Copernicus salinity data only")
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

print()
print("CHECK-ONLY MODE")
print("-" * 70)
print("NO SALINITY DOWNLOAD")
print("NO SALINITY PROCESSING")
print("NO SALINITY FILE MODIFICATION")


# =====================================================================
# CURRENT UTC TIME
# =====================================================================

NOW_UTC = datetime.now(timezone.utc)

print()
print("=" * 70)
print("CURRENT UTC TIME")
print("=" * 70)

print(
    NOW_UTC.isoformat()
)


# =====================================================================
# TIME CONVERSION
# =====================================================================

def convert_time(value):

    try:

        timestamp = pd.to_datetime(
            value,
            errors="coerce"
        )

        if pd.isna(timestamp):
            return None

        if timestamp.tzinfo is None:

            timestamp = timestamp.tz_localize(
                "UTC"
            )

        else:

            timestamp = timestamp.tz_convert(
                "UTC"
            )

        return timestamp.to_pydatetime()

    except Exception:

        return None


# =====================================================================
# FIND COORDINATE
# =====================================================================

def find_coordinate(ds, names):

    for name in names:

        if name in ds.coords:
            return name

        if name in ds.variables:
            return name

    return None


# =====================================================================
# INSPECT LOCAL SALINITY
# =====================================================================

def inspect_local_file(path):

    if not os.path.exists(path):

        return None

    print()
    print("Local salinity file found:")
    print(path)

    try:

        with xr.open_dataset(
            path,
            engine="h5netcdf"
        ) as ds:

            print()
            print("Local dimensions:")
            print(dict(ds.sizes))

            if VARIABLE not in ds.variables:

                print()
                print(
                    f"WARNING: Variable '{VARIABLE}' not found."
                )

                return None

            # ---------------------------------------------------------
            # TIME
            # ---------------------------------------------------------

            time_name = find_coordinate(
                ds,
                ["time"]
            )

            local_datetime = None

            if time_name is not None:

                raw_times = np.asarray(
                    ds[time_name].values
                ).flatten()

                decoded_times = []

                for value in raw_times:

                    converted = convert_time(
                        value
                    )

                    if converted is not None:

                        decoded_times.append(
                            converted
                        )

                if decoded_times:

                    local_datetime = max(
                        decoded_times
                    )

            # ---------------------------------------------------------
            # LATITUDE
            # ---------------------------------------------------------

            lat_name = find_coordinate(
                ds,
                [
                    "latitude",
                    "lat"
                ]
            )

            lat_min = None
            lat_max = None

            if lat_name is not None:

                lat_values = np.asarray(
                    ds[lat_name].values
                ).flatten()

                lat_values = lat_values[
                    np.isfinite(lat_values)
                ]

                if len(lat_values) > 0:

                    lat_min = float(
                        np.min(lat_values)
                    )

                    lat_max = float(
                        np.max(lat_values)
                    )

            # ---------------------------------------------------------
            # LONGITUDE
            # ---------------------------------------------------------

            lon_name = find_coordinate(
                ds,
                [
                    "longitude",
                    "lon"
                ]
            )

            lon_min = None
            lon_max = None

            if lon_name is not None:

                lon_values = np.asarray(
                    ds[lon_name].values
                ).flatten()

                lon_values = lon_values[
                    np.isfinite(lon_values)
                ]

                if len(lon_values) > 0:

                    lon_min = float(
                        np.min(lon_values)
                    )

                    lon_max = float(
                        np.max(lon_values)
                    )

            # ---------------------------------------------------------
            # PRINT
            # ---------------------------------------------------------

            print()
            print("Local observation datetime:")

            if local_datetime is not None:
                print(
                    local_datetime.isoformat()
                )
            else:
                print("UNAVAILABLE")

            print()
            print("Local coverage:")

            if (
                lat_min is not None
                and lat_max is not None
            ):

                print(
                    f"Latitude : {lat_min} to {lat_max}"
                )

            else:

                print(
                    "Latitude : UNAVAILABLE"
                )

            if (
                lon_min is not None
                and lon_max is not None
            ):

                print(
                    f"Longitude: {lon_min} to {lon_max}"
                )

            else:

                print(
                    "Longitude: UNAVAILABLE"
                )

            # ---------------------------------------------------------
            # COVERAGE CHECK
            # ---------------------------------------------------------

            coverage_complete = (

                lat_min is not None
                and lat_max is not None
                and lon_min is not None
                and lon_max is not None

                and lat_min <= MIN_LATITUDE
                and lat_max >= MAX_LATITUDE

                and lon_min <= MIN_LONGITUDE
                and lon_max >= MAX_LONGITUDE
            )

            print()
            print(
                "Local spatial coverage complete:",
                "YES"
                if coverage_complete
                else "NO"
            )

            return {
                "path": path,
                "datetime": local_datetime,
                "coverage_complete": coverage_complete
            }

    except Exception as error:

        print()
        print(
            "WARNING: Could not read local salinity file."
        )

        print(error)

        return None


# =====================================================================
# FIND LOCAL DATA
# =====================================================================

print()
print("=" * 70)
print("CHECKING LOCAL SALINITY DATA")
print("=" * 70)

local_info = None

for candidate in [
    LOCAL_SALINITY_FILE,
    PROCESSED_SALINITY_FILE
]:

    result = inspect_local_file(
        candidate
    )

    if result is not None:

        local_info = result
        break


if local_info is None:

    print()
    print(
        "No readable local salinity dataset was found."
    )

    print()
    print(
        "No local date will be guessed."
    )

    print()
    print(
        "SARGAWATCH_RESULT=SALINITY_SOURCE_DATE_FAIL"
    )

    sys.exit(1)


# =====================================================================
# COPERNICUS METADATA
# =====================================================================

print()
print("=" * 70)
print("CHECKING COPERNICUS SALINITY DATASET")
print("=" * 70)

print()
print("Dataset:")
print(DATASET_ID)

print()
print("Variable:")
print(VARIABLE)

try:

    catalogue = copernicusmarine.describe(
        dataset_id=DATASET_ID,
        disable_progress_bar=False,
        raise_on_error=True
    )

except Exception as error:

    print()
    print(
        "❌ COPERNICUS METADATA REQUEST FAILED"
    )

    print(error)

    print()
    print(
        "No salinity date will be guessed."
    )

    print()
    print(
        "SARGAWATCH_RESULT=SALINITY_SOURCE_DATE_FAIL"
    )

    sys.exit(1)


print()
print(
    "PASS: Copernicus metadata received."
)


# =====================================================================
# LOCATE DATASET
# =====================================================================

print()
print("=" * 70)
print("LOCATING SALINITY DATASET")
print("=" * 70)

try:

    target_dataset = None

    for product in catalogue.products:

        for dataset in product.datasets:

            if dataset.dataset_id == DATASET_ID:

                target_dataset = dataset
                break

        if target_dataset is not None:
            break

    if target_dataset is None:

        raise RuntimeError(
            "Target salinity dataset was not found "
            "in Copernicus metadata."
        )

    print(
        "PASS: Dataset found."
    )

    print(
        "Dataset ID:",
        target_dataset.dataset_id
    )

    print(
        "Dataset name:",
        target_dataset.dataset_name
    )

except Exception as error:

    print()
    print(
        "❌ DATASET LOCATION FAILED"
    )

    print(error)

    print()
    print(
        "SARGAWATCH_RESULT=SALINITY_SOURCE_DATE_FAIL"
    )

    sys.exit(1)


# =====================================================================
# FIND REAL TIME COORDINATE
# =====================================================================

print()
print("=" * 70)
print("FINDING REAL salinity TIME COORDINATE")
print("=" * 70)

minimum_time_ms = None
maximum_time_ms = None

try:

    for version in target_dataset.versions:

        for part in version.parts:

            for service in part.services:

                for variable in service.variables:

                    if variable.short_name != VARIABLE:
                        continue

                    if variable.coordinates is None:
                        continue

                    for coordinate in variable.coordinates:

                        if coordinate.coordinate_id != "time":
                            continue

                        if coordinate.minimum_value is not None:

                            value = float(
                                coordinate.minimum_value
                            )

                            if (
                                minimum_time_ms is None
                                or value < minimum_time_ms
                            ):

                                minimum_time_ms = value

                        if coordinate.maximum_value is not None:

                            value = float(
                                coordinate.maximum_value
                            )

                            if (
                                maximum_time_ms is None
                                or value > maximum_time_ms
                            ):

                                maximum_time_ms = value

    if minimum_time_ms is None:

        raise RuntimeError(
            "Could not find REAL minimum time "
            "for salinity."
        )

    if maximum_time_ms is None:

        raise RuntimeError(
            "Could not find REAL maximum time "
            "for salinity."
        )

    print(
        "PASS: Real salinity temporal metadata found."
    )

except Exception as error:

    print()
    print(
        "❌ SALINITY TIME METADATA ERROR"
    )

    print(error)

    print()
    print(
        "No date will be guessed."
    )

    print()
    print(
        "SARGAWATCH_RESULT=SALINITY_SOURCE_DATE_FAIL"
    )

    sys.exit(1)


# =====================================================================
# CONVERT COPERNICUS MILLISECONDS
# =====================================================================

try:

    minimum_datetime = datetime.fromtimestamp(
        minimum_time_ms / 1000.0,
        tz=timezone.utc
    )

    maximum_datetime = datetime.fromtimestamp(
        maximum_time_ms / 1000.0,
        tz=timezone.utc
    )

except Exception as error:

    print()
    print(
        "❌ TIME CONVERSION FAILED"
    )

    print(error)

    print()
    print(
        "SARGAWATCH_RESULT=SALINITY_SOURCE_DATE_FAIL"
    )

    sys.exit(1)


print()
print("REAL Copernicus salinity minimum:")
print(
    minimum_datetime.isoformat()
)

print()
print("REAL Copernicus salinity maximum:")
print(
    maximum_datetime.isoformat()
)


# =====================================================================
# FUTURE DATE SAFETY
# =====================================================================

print()
print("=" * 70)
print("SELECTING LATEST REAL NON-FUTURE SALINITY")
print("=" * 70)

print()
print("Current actual UTC time:")
print(
    NOW_UTC.isoformat()
)

print()
print("Copernicus metadata maximum:")
print(
    maximum_datetime.isoformat()
)

if maximum_datetime > NOW_UTC:

    print()
    print(
        "WARNING: Copernicus metadata maximum "
        "is in the future."
    )

    print()
    print(
        "The checker will NOT select a future date."
    )

    print()
    print(
        "SARGAWATCH_RESULT=SALINITY_SOURCE_DATE_FAIL"
    )

    sys.exit(1)


latest_real_datetime = maximum_datetime


print()
print("Latest REAL non-future salinity datetime:")
print(
    latest_real_datetime.isoformat()
)

print()
print("Latest REAL salinity date:")
print(
    latest_real_datetime.date()
)


# =====================================================================
# LOCAL VS SOURCE
# =====================================================================

print()
print("=" * 70)
print("SALINITY SOURCE UPDATE DECISION")
print("=" * 70)

print()
print("Local salinity datetime:")

if local_info["datetime"] is not None:

    print(
        local_info["datetime"].isoformat()
    )

else:

    print("UNAVAILABLE")


print()
print("Latest real Copernicus datetime:")
print(
    latest_real_datetime.isoformat()
)

print()
print("Local spatial coverage complete:")

print(
    "YES"
    if local_info["coverage_complete"]
    else "NO"
)


# =====================================================================
# CURRENT
# =====================================================================

if (

    local_info["datetime"] is not None

    and local_info["datetime"]
    >= latest_real_datetime

    and local_info["coverage_complete"]

):

    print()
    print(
        "LOCAL SALINITY DATA IS ALREADY CURRENT."
    )

    print()
    print(
        "No salinity download is required."
    )

    print()
    print(
        "CHECK-ONLY RESULT: PASS"
    )

    print()
    print(
        "SARGAWATCH_RESULT=SALINITY_SOURCE_DATE_PASS"
    )

    print(
        "SARGAWATCH_SALINITY_LATEST_DATE="
        + latest_real_datetime.date().isoformat()
    )

    print()
    print(
        "NO DOWNLOAD PERFORMED."
    )

    print(
        "NO FILE MODIFIED."
    )

    sys.exit(0)


# =====================================================================
# NEWER SOURCE AVAILABLE
# =====================================================================

print()
print(
    "NEWER REAL COPERNICUS SALINITY DATA IS AVAILABLE."
)

print()
print("Local date:")

if local_info["datetime"] is not None:

    print(
        local_info["datetime"].date()
    )

else:

    print("UNAVAILABLE")


print()
print("New real Copernicus date:")
print(
    latest_real_datetime.date()
)

print()
print(
    "CHECK-ONLY RESULT: PASS"
)

print()
print(
    "A separate download step may update the dataset."
)

print()
print(
    "SARGAWATCH_RESULT=SALINITY_SOURCE_DATE_PASS"
)

print(
    "SARGAWATCH_SALINITY_LATEST_DATE="
    + latest_real_datetime.date().isoformat()
)

print()
print(
    "NO DOWNLOAD PERFORMED."
)

print(
    "NO FILE MODIFIED."
)