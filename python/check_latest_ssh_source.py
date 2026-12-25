"""
======================================================================
SARGAWATCH
SSH LATEST SOURCE DATE CHECKER
======================================================================

PURPOSE
-------
Check the latest REAL available Sea Surface Height (SSH) observation
from Copernicus Marine.

This script is CHECK-ONLY.

It does NOT:
- download SSH data
- process SSH data
- modify existing SSH files
- interpolate
- impute
- average
- resample
- fabricate observations
- fabricate dates

DATASET
-------
cmems_mod_glo_phy_my_0.083deg_P1D-m

VARIABLE
--------
zos = sea_surface_height_above_geoid

REGION
------
Longitude: 40E to 120E
Latitude : 30S to 30N
======================================================================
"""

import os
import sys
from datetime import datetime, timezone

import copernicusmarine
import xarray as xr


# =====================================================================
# CONFIGURATION
# =====================================================================

DATASET_ID = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
VARIABLE = "zos"

LOCAL_SSH_FILE = os.path.join(
    "datasets",
    "ssh",
    "indian_ocean_ssh_latest.nc"
)

# Some projects may still have the validated processed file under
# this name. We check both without modifying either one.
LOCAL_SSH_DOWNLOAD_FILE = os.path.join(
    "datasets",
    "ssh",
    "indian_ocean_ssh_download.nc"
)

PROCESSED_SSH_FILE = os.path.join(
    "processed_data",
    "indian_ocean_ssh_processed.nc"
)

MIN_LONGITUDE = 40.0
MAX_LONGITUDE = 120.0

MIN_LATITUDE = -30.0
MAX_LATITUDE = 30.0


# =====================================================================
# SAFETY HEADER
# =====================================================================

print("=" * 70)
print("SARGAWATCH SSH LATEST SOURCE DATE CHECKER")
print("=" * 70)

print()
print("SCIENTIFIC SAFETY MODE")
print("-" * 70)
print("Real Copernicus SSH data only")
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
print("NO SSH DOWNLOAD")
print("NO SSH PROCESSING")
print("NO SSH FILE MODIFICATION")


# =====================================================================
# UTC NOW
# =====================================================================

NOW_UTC = datetime.now(timezone.utc)

print()
print("=" * 70)
print("CURRENT UTC TIME")
print("=" * 70)

print(NOW_UTC.isoformat())


# =====================================================================
# LOCAL SSH INSPECTION
# =====================================================================

print()
print("=" * 70)
print("CHECKING LOCAL SSH DATA")
print("=" * 70)


def inspect_local_file(path):
    """
    Read-only inspection of one possible local SSH file.
    """

    if not os.path.exists(path):
        return None

    print()
    print("Local SSH file found:")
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
                print("WARNING: zos variable not found.")
                return None

            # ---------------------------------------------------------
            # Time
            # ---------------------------------------------------------

            local_datetime = None

            if "time" in ds.coords:

                time_values = ds["time"].values

                if len(time_values) > 0:

                    raw_time = time_values[-1]

                    try:
                        local_datetime = (
                            xr.coding.times.cftime_to_nptime(raw_time)
                            if hasattr(raw_time, "calendar")
                            else raw_time
                        )
                    except Exception:
                        local_datetime = raw_time

                    try:
                        local_datetime = (
                            local_datetime.astype(
                                "datetime64[ns]"
                            ).astype(
                                "object"
                            )
                        )
                    except Exception:
                        pass

                    if isinstance(
                        local_datetime,
                        datetime
                    ):

                        if local_datetime.tzinfo is None:
                            local_datetime = local_datetime.replace(
                                tzinfo=timezone.utc
                            )
                        else:
                            local_datetime = local_datetime.astimezone(
                                timezone.utc
                            )

                    else:
                        # Fallback for numpy datetime64
                        local_datetime = (
                            datetime.fromisoformat(
                                str(time_values[-1])
                            ).replace(
                                tzinfo=timezone.utc
                            )
                        )

            # ---------------------------------------------------------
            # Coverage
            # ---------------------------------------------------------

            lat_min = None
            lat_max = None
            lon_min = None
            lon_max = None

            if "latitude" in ds.coords:

                lat_values = ds["latitude"].values

                lat_min = float(lat_values.min())
                lat_max = float(lat_values.max())

            if "longitude" in ds.coords:

                lon_values = ds["longitude"].values

                lon_min = float(lon_values.min())
                lon_max = float(lon_values.max())

            print()
            print("Local observation datetime:")

            if local_datetime is not None:
                print(local_datetime.isoformat())
            else:
                print("UNAVAILABLE")

            print()
            print("Local coverage:")

            if lat_min is not None:
                print(
                    f"Latitude : {lat_min} to {lat_max}"
                )
            else:
                print("Latitude : UNAVAILABLE")

            if lon_min is not None:
                print(
                    f"Longitude: {lon_min} to {lon_max}"
                )
            else:
                print("Longitude: UNAVAILABLE")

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
                "YES" if coverage_complete else "NO"
            )

            return {
                "path": path,
                "datetime": local_datetime,
                "coverage_complete": coverage_complete,
                "lat_min": lat_min,
                "lat_max": lat_max,
                "lon_min": lon_min,
                "lon_max": lon_max,
            }

    except Exception as error:

        print()
        print("WARNING: Could not read local SSH file.")
        print(error)

        return None


local_info = None

for candidate in [
    LOCAL_SSH_FILE,
    LOCAL_SSH_DOWNLOAD_FILE,
    PROCESSED_SSH_FILE,
]:

    result = inspect_local_file(candidate)

    if result is not None:

        # Prefer the first readable production/download file.
        local_info = result
        break


if local_info is None:

    print()
    print("No readable local SSH dataset was found.")

    print()
    print("This is not treated as permission to fabricate")
    print("a local observation date.")

    print(
        "SARGAWATCH_RESULT=SSH_SOURCE_DATE_FAIL"
    )

    sys.exit(1)


# =====================================================================
# COPERNICUS METADATA
# =====================================================================

print()
print("=" * 70)
print("CHECKING COPERNICUS SSH DATASET TIME COVERAGE")
print("=" * 70)

print()
print("Dataset:")
print(DATASET_ID)

try:

    catalogue = copernicusmarine.describe(
        dataset_id=DATASET_ID,
        disable_progress_bar=False,
        raise_on_error=True
    )

except Exception as error:

    print()
    print("❌ COPERNICUS METADATA REQUEST FAILED")
    print(error)

    print()
    print("No SSH date will be guessed.")

    print(
        "SARGAWATCH_RESULT=SSH_SOURCE_DATE_FAIL"
    )

    sys.exit(1)


print()
print("Copernicus metadata received.")


# =====================================================================
# FIND TARGET DATASET
# =====================================================================

print()
print("=" * 70)
print("LOCATING SSH DATASET")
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
            f"Dataset not found in Copernicus metadata: "
            f"{DATASET_ID}"
        )

    print("PASS: Dataset found.")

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
    print("❌ DATASET METADATA PARSING FAILED")
    print(error)

    print(
        "SARGAWATCH_RESULT=SSH_SOURCE_DATE_FAIL"
    )

    sys.exit(1)


# =====================================================================
# FIND REAL zos TIME COORDINATE
# =====================================================================

print()
print("=" * 70)
print("FINDING REAL zos TEMPORAL COVERAGE")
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

                            if (
                                minimum_time_ms is None
                                or coordinate.minimum_value
                                < minimum_time_ms
                            ):

                                minimum_time_ms = (
                                    coordinate.minimum_value
                                )

                        if coordinate.maximum_value is not None:

                            if (
                                maximum_time_ms is None
                                or coordinate.maximum_value
                                > maximum_time_ms
                            ):

                                maximum_time_ms = (
                                    coordinate.maximum_value
                                )

    if maximum_time_ms is None:

        raise RuntimeError(
            "Could not find a temporal maximum for zos."
        )

    if minimum_time_ms is None:

        raise RuntimeError(
            "Could not find a temporal minimum for zos."
        )

    print("PASS: zos temporal metadata found.")

except Exception as error:

    print()
    print("❌ zos TIME METADATA ERROR")
    print(error)

    print(
        "SARGAWATCH_RESULT=SSH_SOURCE_DATE_FAIL"
    )

    sys.exit(1)


# =====================================================================
# CONVERT REAL COPERNICUS TIME
# =====================================================================

try:

    minimum_datetime = datetime.fromtimestamp(
        float(minimum_time_ms) / 1000.0,
        tz=timezone.utc
    )

    maximum_datetime = datetime.fromtimestamp(
        float(maximum_time_ms) / 1000.0,
        tz=timezone.utc
    )

except Exception as error:

    print()
    print("❌ COPERNICUS TIME CONVERSION FAILED")
    print(error)

    print(
        "SARGAWATCH_RESULT=SSH_SOURCE_DATE_FAIL"
    )

    sys.exit(1)


print()
print("REAL Copernicus zos minimum:")
print(minimum_datetime.isoformat())

print()
print("REAL Copernicus zos maximum:")
print(maximum_datetime.isoformat())


# =====================================================================
# FUTURE-DATE SAFETY
# =====================================================================

print()
print("=" * 70)
print("SELECTING LATEST REAL NON-FUTURE SSH OBSERVATION")
print("=" * 70)

print()
print("Current actual UTC time:")
print(NOW_UTC.isoformat())

print()
print("Copernicus metadata maximum:")
print(maximum_datetime.isoformat())


# Do NOT use tomorrow or today's end as the cutoff.
# We compare against the actual current UTC time.

if maximum_datetime > NOW_UTC:

    print()
    print("Copernicus metadata maximum is in the future.")

    print(
        "The checker will NOT guess or select a future observation."
    )

    print()
    print(
        "SARGAWATCH_RESULT=SSH_SOURCE_DATE_FAIL"
    )

    sys.exit(1)


latest_non_future_datetime = maximum_datetime


# =====================================================================
# LOCAL VS ONLINE COMPARISON
# =====================================================================

print()
print("=" * 70)
print("SSH SOURCE UPDATE DECISION")
print("=" * 70)

print()
print("Local SSH datetime:")

if local_info["datetime"] is not None:
    print(
        local_info["datetime"].isoformat()
    )
else:
    print("UNAVAILABLE")

print()
print("Latest real Copernicus datetime:")
print(
    latest_non_future_datetime.isoformat()
)

print()
print("Local spatial coverage complete:")
print(
    "YES"
    if local_info["coverage_complete"]
    else "NO"
)


# =====================================================================
# DECISION
# =====================================================================

if (
    local_info["datetime"] is not None
    and local_info["datetime"] >= latest_non_future_datetime
    and local_info["coverage_complete"]
):

    print()
    print("LOCAL SSH DATA IS CURRENT.")

    print()
    print("No SSH download is required.")

    print()
    print("CHECK-ONLY RESULT:")
    print("PASS")

    print()
    print(
        "SARGAWATCH_RESULT=SSH_SOURCE_DATE_PASS"
    )

    print(
        "SARGAWATCH_SSH_LATEST_DATE="
        + latest_non_future_datetime.date().isoformat()
    )

    print()
    print("NO DOWNLOAD PERFORMED.")

    sys.exit(0)


# =====================================================================
# NEWER SOURCE AVAILABLE
# =====================================================================

print()
print("NEWER REAL COPERNICUS SSH DATA IS AVAILABLE.")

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
    latest_non_future_datetime.date()
)

print()
print("CHECK-ONLY RESULT:")
print("PASS")

print()
print(
    "A separate download step may update the dataset."
)

print()
print(
    "SARGAWATCH_RESULT=SSH_SOURCE_DATE_PASS"
)

print(
    "SARGAWATCH_SSH_LATEST_DATE="
    + latest_non_future_datetime.date().isoformat()
)

print()
print("NO DOWNLOAD PERFORMED.")
print("NO FILE MODIFIED.")