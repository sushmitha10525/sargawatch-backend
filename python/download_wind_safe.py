"""
======================================================================
SARGAWATCH — SAFE WIND DATA DOWNLOADER
======================================================================

PURPOSE
-------
Download the latest available REAL ASCAT wind observation from
Copernicus Marine and replace the existing local wind file ONLY
after the downloaded file passes safety checks.

SCIENTIFIC SAFETY
-----------------
NO hard-coded observation date
NO fabricated dates
NO synthetic values
NO interpolation
NO imputation
NO spatial averaging
NO temporal interpolation
NO resampling
NO coordinate modification
NO label modification

IMPORTANT
---------
The native Copernicus grid is preserved exactly.

A boundary difference such as:
    -29.9375 to 29.9375
    40.0625 to 119.9375

is NOT filled artificially.

DATASET
-------
cmems_obs-wind_glo_phy_nrt_l3-metopb-ascat-asc-0.125deg_P1D-i

REGION REQUEST
--------------
Longitude: 40E to 120E
Latitude : -30N to 30N
======================================================================
"""

import os
import sys
import shutil
import tempfile
from datetime import datetime, timezone

import numpy as np
import h5netcdf
import copernicusmarine


# ======================================================================
# CONFIGURATION
# ======================================================================

DATASET_ID = (
    "cmems_obs-wind_glo_phy_nrt_l3-metopb-ascat-asc-0.125deg_P1D-i"
)

OUTPUT_FOLDER = os.path.join(
    "datasets",
    "wind"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_wind.nc"
)

TEMP_FILE = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_wind_download.part.nc"
)

MIN_LONGITUDE = 40.0
MAX_LONGITUDE = 120.0

MIN_LATITUDE = -30.0
MAX_LATITUDE = 30.0


# ======================================================================
# HEADER
# ======================================================================

print("=" * 70)
print("SARGAWATCH SAFE WIND DATA DOWNLOADER")
print("=" * 70)

print()
print("DATASET")
print("-" * 70)
print(DATASET_ID)

print()
print("REQUESTED REGION")
print("-" * 70)
print(f"Longitude: {MIN_LONGITUDE} to {MAX_LONGITUDE}")
print(f"Latitude : {MIN_LATITUDE} to {MAX_LATITUDE}")

print()
print("SCIENTIFIC SAFETY")
print("-" * 70)
print("NO hard-coded observation date")
print("NO fabricated dates")
print("NO synthetic values")
print("NO interpolation")
print("NO imputation")
print("NO spatial averaging")
print("NO temporal interpolation")
print("NO resampling")
print("NO coordinate modification")
print("NO label modification")

print()
print("SAFE DOWNLOAD MODE")
print("-" * 70)
print("Download -> Validate -> Promote")
print("Existing production file is protected until validation passes.")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ======================================================================
# HELPER — FIND LATEST REAL TIMESTAMP
# ======================================================================

def find_latest_timestamp(obj):
    """
    Recursively search Copernicus catalogue metadata for the real
    time coordinate and return its maximum value.

    Copernicus catalogue time values are expected to be milliseconds
    since Unix epoch.
    """

    latest = None

    if obj is None:
        return None

    # ------------------------------------------------------------------
    # Coordinate object
    # ------------------------------------------------------------------

    if hasattr(obj, "coordinate_id"):

        coordinate_id = getattr(
            obj,
            "coordinate_id",
            None
        )

        if coordinate_id == "time":

            maximum_value = getattr(
                obj,
                "maximum_value",
                None
            )

            if maximum_value is not None:

                try:

                    value = float(maximum_value)

                    if latest is None or value > latest:
                        latest = value

                except (TypeError, ValueError):
                    pass

    # ------------------------------------------------------------------
    # Dictionary
    # ------------------------------------------------------------------

    if isinstance(obj, dict):

        for value in obj.values():

            found = find_latest_timestamp(value)

            if found is not None:

                if latest is None or found > latest:
                    latest = found

    # ------------------------------------------------------------------
    # List / tuple / set
    # ------------------------------------------------------------------

    elif isinstance(obj, (list, tuple, set)):

        for value in obj:

            found = find_latest_timestamp(value)

            if found is not None:

                if latest is None or found > latest:
                    latest = found

    # ------------------------------------------------------------------
    # Object attributes
    # ------------------------------------------------------------------

    else:

        try:
            attributes = vars(obj)
        except TypeError:
            attributes = {}

        for value in attributes.values():

            found = find_latest_timestamp(value)

            if found is not None:

                if latest is None or found > latest:
                    latest = found

    return latest


# ======================================================================
# HELPER — FIND VARIABLE
# ======================================================================

def find_variable(ds, candidates):

    for name in candidates:

        if name in ds.variables:
            return ds.variables[name]

    return None


# ======================================================================
# STEP 1 — READ COPERNICUS CATALOGUE
# ======================================================================

print()
print("=" * 70)
print("STEP 1 — READING COPERNICUS CATALOGUE")
print("=" * 70)

try:

    catalogue = copernicusmarine.describe(
        dataset_id=DATASET_ID
    )

    print("PASS: Copernicus catalogue retrieved.")

except Exception as e:

    print()
    print("FAIL: Could not retrieve Copernicus catalogue.")
    print(f"ERROR: {e}")

    print()
    print("SARGAWATCH_RESULT=WIND_DOWNLOAD_FAIL")

    sys.exit(1)


# ======================================================================
# STEP 2 — FIND LATEST REAL OBSERVATION
# ======================================================================

print()
print("=" * 70)
print("STEP 2 — DETECTING LATEST REAL WIND OBSERVATION")
print("=" * 70)

latest_timestamp_ms = find_latest_timestamp(
    catalogue
)

if latest_timestamp_ms is None:

    print()
    print("FAIL: Could not find the real Wind time coordinate.")

    print()
    print("SARGAWATCH_RESULT=WIND_DOWNLOAD_FAIL")

    sys.exit(1)


try:

    latest_datetime = datetime.fromtimestamp(
        latest_timestamp_ms / 1000.0,
        tz=timezone.utc
    )

except Exception as e:

    print()
    print("FAIL: Could not decode catalogue timestamp.")
    print(f"ERROR: {e}")

    print()
    print("SARGAWATCH_RESULT=WIND_DOWNLOAD_FAIL")

    sys.exit(1)


now_utc = datetime.now(timezone.utc)


print()
print("Latest catalogue timestamp:")
print(latest_datetime.isoformat())

print()
print("Current UTC time:")
print(now_utc.isoformat())


# ======================================================================
# FUTURE DATE PROTECTION
# ======================================================================

if latest_datetime > now_utc:

    print()
    print("FAIL: Catalogue returned a future observation.")

    print(f"Current UTC : {now_utc.isoformat()}")
    print(f"Source time : {latest_datetime.isoformat()}")

    print()
    print("Existing production file will NOT be modified.")

    print()
    print("SARGAWATCH_RESULT=WIND_DOWNLOAD_FAIL")

    sys.exit(1)


LATEST_DATE = latest_datetime.strftime(
    "%Y-%m-%d"
)

print()
print("PASS: Latest real observation is not in the future.")

print()
print(f"Latest real Wind date: {LATEST_DATE}")


# ======================================================================
# STEP 3 — DOWNLOAD TO TEMPORARY FILE
# ======================================================================

print()
print("=" * 70)
print("STEP 3 — DOWNLOADING REAL WIND DATA")
print("=" * 70)

START_DATETIME = f"{LATEST_DATE}T00:00:00"
END_DATETIME = f"{LATEST_DATE}T23:59:59"

print()
print(f"Start: {START_DATETIME}")
print(f"End  : {END_DATETIME}")

# Remove stale temporary file only.
# Production file is NEVER touched here.

if os.path.exists(TEMP_FILE):

    try:
        os.remove(TEMP_FILE)
        print()
        print("Removed previous temporary download.")
    except Exception as e:

        print()
        print("FAIL: Could not remove old temporary file.")
        print(f"ERROR: {e}")

        print()
        print("SARGAWATCH_RESULT=WIND_DOWNLOAD_FAIL")

        sys.exit(1)


try:

    copernicusmarine.subset(

        dataset_id=DATASET_ID,

        minimum_longitude=MIN_LONGITUDE,
        maximum_longitude=MAX_LONGITUDE,

        minimum_latitude=MIN_LATITUDE,
        maximum_latitude=MAX_LATITUDE,

        start_datetime=START_DATETIME,
        end_datetime=END_DATETIME,

        output_filename=TEMP_FILE
    )

except Exception as e:

    print()
    print("FAIL: Wind download failed.")
    print(f"ERROR: {e}")

    if os.path.exists(TEMP_FILE):

        try:
            os.remove(TEMP_FILE)
        except Exception:
            pass

    print()
    print("Existing production file was NOT modified.")

    print()
    print("SARGAWATCH_RESULT=WIND_DOWNLOAD_FAIL")

    sys.exit(1)


# ======================================================================
# STEP 4 — BASIC TEMP FILE CHECK
# ======================================================================

print()
print("=" * 70)
print("STEP 4 — BASIC DOWNLOADED FILE CHECK")
print("=" * 70)


if not os.path.exists(TEMP_FILE):

    print()
    print("FAIL: Temporary Wind file was not created.")

    print()
    print("SARGAWATCH_RESULT=WIND_DOWNLOAD_FAIL")

    sys.exit(1)


temp_size = os.path.getsize(TEMP_FILE)


if temp_size <= 0:

    print()
    print("FAIL: Temporary Wind file is empty.")

    try:
        os.remove(TEMP_FILE)
    except Exception:
        pass

    print()
    print("SARGAWATCH_RESULT=WIND_DOWNLOAD_FAIL")

    sys.exit(1)


print()
print("PASS: Temporary Wind NetCDF exists.")
print(f"Temporary file: {TEMP_FILE}")
print(f"Size: {temp_size:,} bytes")


# ======================================================================
# STEP 5 — VALIDATE ACTUAL DOWNLOADED NETCDF
# ======================================================================

print()
print("=" * 70)
print("STEP 5 — VALIDATING ACTUAL DOWNLOADED WIND FILE")
print("=" * 70)


validation_pass = True


try:

    with h5netcdf.File(
        TEMP_FILE,
        "r"
    ) as ds:

        # --------------------------------------------------------------
        # Dimensions
        # --------------------------------------------------------------

        print()
        print("Dimensions:")

        dimensions = {}

        for name, dim in ds.dimensions.items():

            try:
                dimensions[name] = len(dim)
            except TypeError:
                dimensions[name] = int(dim)

        print(dimensions)

        # --------------------------------------------------------------
        # Find coordinates
        # --------------------------------------------------------------

        lat_var = find_variable(
            ds,
            [
                "latitude",
                "lat",
                "LATITUDE",
                "LAT"
            ]
        )

        lon_var = find_variable(
            ds,
            [
                "longitude",
                "lon",
                "LONGITUDE",
                "LON"
            ]
        )

        time_var = find_variable(
            ds,
            [
                "time",
                "TIME",
                "Time"
            ]
        )

        if lat_var is None:

            print()
            print("FAIL: Latitude coordinate not found.")
            validation_pass = False

        if lon_var is None:

            print()
            print("FAIL: Longitude coordinate not found.")
            validation_pass = False

        if time_var is None:

            print()
            print("FAIL: Time coordinate not found.")
            validation_pass = False


        # --------------------------------------------------------------
        # Coordinate validation
        # --------------------------------------------------------------

        if (
            lat_var is not None
            and lon_var is not None
            and time_var is not None
        ):

            lat_values = np.asarray(
                lat_var[:]
            )

            lon_values = np.asarray(
                lon_var[:]
            )

            time_values = np.asarray(
                time_var[:]
            )

            if lat_values.size == 0:

                print()
                print("FAIL: Latitude coordinate is empty.")
                validation_pass = False

            if lon_values.size == 0:

                print()
                print("FAIL: Longitude coordinate is empty.")
                validation_pass = False

            if time_values.size == 0:

                print()
                print("FAIL: Time coordinate is empty.")
                validation_pass = False


            if lat_values.size > 0:

                actual_min_lat = float(
                    np.nanmin(lat_values)
                )

                actual_max_lat = float(
                    np.nanmax(lat_values)
                )

            else:

                actual_min_lat = None
                actual_max_lat = None


            if lon_values.size > 0:

                actual_min_lon = float(
                    np.nanmin(lon_values)
                )

                actual_max_lon = float(
                    np.nanmax(lon_values)
                )

            else:

                actual_min_lon = None
                actual_max_lon = None


            print()
            print("Actual downloaded latitude:")
            print(
                f"{actual_min_lat} to {actual_max_lat}"
            )

            print()
            print("Actual downloaded longitude:")
            print(
                f"{actual_min_lon} to {actual_max_lon}"
            )


            # ----------------------------------------------------------
            # Native-grid coverage report
            # ----------------------------------------------------------

            lat_complete = (
                actual_min_lat <= MIN_LATITUDE
                and actual_max_lat >= MAX_LATITUDE
            )

            lon_complete = (
                actual_min_lon <= MIN_LONGITUDE
                and actual_max_lon >= MAX_LONGITUDE
            )

            print()
            print(
                "Latitude reaches requested boundaries:",
                "YES" if lat_complete else "NO"
            )

            print(
                "Longitude reaches requested boundaries:",
                "YES" if lon_complete else "NO"
            )

            if not lat_complete or not lon_complete:

                print()
                print(
                    "WARNING: Native Wind grid does not reach "
                    "every requested boundary."
                )

                print(
                    "This is NOT repaired by interpolation, "
                    "resampling, or synthetic values."
                )

                print(
                    "The native Copernicus grid will be preserved."
                )


            # ----------------------------------------------------------
            # Actual time validation
            # ----------------------------------------------------------

            time_units = str(
                time_var.attrs.get(
                    "units",
                    ""
                )
            )

            print()
            print("Downloaded time units:")
            print(time_units)


            actual_time = None

            if "since" in time_units.lower():

                unit_part, origin_part = time_units.split(
                    "since",
                    1
                )

                unit_part = unit_part.strip().lower()
                origin_part = origin_part.strip()

                origin_part = origin_part.replace(
                    " UTC",
                    ""
                )

                try:

                    origin = datetime.fromisoformat(
                        origin_part.replace(
                            "Z",
                            "+00:00"
                        )
                    )

                except ValueError:

                    origin = datetime.strptime(
                        origin_part,
                        "%Y-%m-%d %H:%M:%S"
                    )

                if origin.tzinfo is None:

                    origin = origin.replace(
                        tzinfo=timezone.utc
                    )


                first_time = float(
                    time_values[0]
                )


                if unit_part.startswith("second"):

                    from datetime import timedelta

                    actual_time = (
                        origin
                        + timedelta(
                            seconds=first_time
                        )
                    )

                elif unit_part.startswith("minute"):

                    from datetime import timedelta

                    actual_time = (
                        origin
                        + timedelta(
                            minutes=first_time
                        )
                    )

                elif unit_part.startswith("hour"):

                    from datetime import timedelta

                    actual_time = (
                        origin
                        + timedelta(
                            hours=first_time
                        )
                    )

                elif unit_part.startswith("day"):

                    from datetime import timedelta

                    actual_time = (
                        origin
                        + timedelta(
                            days=first_time
                        )
                    )

                elif unit_part.startswith("millisecond"):

                    from datetime import timedelta

                    actual_time = (
                        origin
                        + timedelta(
                            milliseconds=first_time
                        )
                    )


            if actual_time is None:

                print()
                print(
                    "FAIL: Could not decode actual downloaded "
                    "Wind timestamp."
                )

                validation_pass = False

            else:

                print()
                print(
                    "Actual downloaded observation:"
                )

                print(
                    actual_time.isoformat()
                )


                # ------------------------------------------------------
                # Actual date must not be future
                # ------------------------------------------------------

                if actual_time > now_utc:

                    print()
                    print(
                        "FAIL: Downloaded Wind observation "
                        "is in the future."
                    )

                    validation_pass = False


                # ------------------------------------------------------
                # Actual date must match requested source date
                # ------------------------------------------------------

                if actual_time.date() != latest_datetime.date():

                    print()
                    print(
                        "FAIL: Downloaded observation date "
                        "does not match the real source date."
                    )

                    print(
                        f"Expected: {latest_datetime.date()}"
                    )

                    print(
                        f"Actual  : {actual_time.date()}"
                    )

                    validation_pass = False

                else:

                    print()
                    print(
                        "PASS: Actual downloaded date matches "
                        "latest real source date."
                    )


        # --------------------------------------------------------------
        # Find wind variables
        # --------------------------------------------------------------

        print()
        print("Available data variables:")

        for name in ds.variables.keys():

            print(
                f"  - {name}"
            )


        # --------------------------------------------------------------
        # Identify likely wind data variables
        # --------------------------------------------------------------

        coordinate_names = {
            "latitude",
            "lat",
            "longitude",
            "lon",
            "time",
            "TIME",
            "LATITUDE",
            "LONGITUDE",
            "LAT",
            "LON"
        }

        data_variables = []

        for name in ds.variables.keys():

            if name not in coordinate_names:

                data_variables.append(
                    name
                )


        if len(data_variables) == 0:

            print()
            print(
                "FAIL: No Wind data variable found."
            )

            validation_pass = False

        else:

            print()
            print(
                "Wind data variables detected:"
            )

            for name in data_variables:

                print(
                    f"  - {name}"
                )


        # --------------------------------------------------------------
        # Check real finite observations
        # --------------------------------------------------------------

        finite_found = False

        for name in data_variables:

            try:

                values = np.asarray(
                    ds.variables[name][:]
                )

                numeric_values = values.astype(
                    np.float64
                )

                finite_mask = np.isfinite(
                    numeric_values
                )

                finite_count = int(
                    finite_mask.sum()
                )

                total_count = int(
                    numeric_values.size
                )

                print()
                print(
                    f"Variable: {name}"
                )

                print(
                    f"Total values : {total_count:,}"
                )

                print(
                    f"Finite values: {finite_count:,}"
                )

                if finite_count > 0:

                    finite_found = True

                    valid_values = numeric_values[
                        finite_mask
                    ]

                    print(
                        f"Minimum      : "
                        f"{float(valid_values.min())}"
                    )

                    print(
                        f"Maximum      : "
                        f"{float(valid_values.max())}"
                    )

            except Exception as e:

                print()
                print(
                    f"WARNING: Could not inspect variable {name}."
                )

                print(
                    f"Reason: {e}"
                )


        if not finite_found:

            print()
            print(
                "FAIL: No finite real Wind observations found."
            )

            validation_pass = False

        else:

            print()
            print(
                "PASS: Real finite Wind observations found."
            )


except Exception as e:

    print()
    print(
        "FAIL: Could not validate downloaded NetCDF."
    )

    print(
        f"ERROR: {e}"
    )

    validation_pass = False


# ======================================================================
# STEP 6 — PROMOTE ONLY AFTER VALIDATION
# ======================================================================

print()
print("=" * 70)
print("STEP 6 — SAFE FILE PROMOTION")
print("=" * 70)


if not validation_pass:

    print()
    print(
        "WIND DOWNLOAD VALIDATION FAILED."
    )

    print(
        "Production Wind file will NOT be replaced."
    )

    print(
        f"Existing file remains: {OUTPUT_FILE}"
    )

    if os.path.exists(TEMP_FILE):

        try:
            os.remove(TEMP_FILE)
            print(
                "Temporary invalid file removed."
            )
        except Exception as e:
            print(
                "WARNING: Could not remove temporary file."
            )
            print(
                f"ERROR: {e}"
            )

    print()
    print(
        "SARGAWATCH_RESULT=WIND_DOWNLOAD_FAIL"
    )

    sys.exit(1)


# ======================================================================
# PROMOTE VERIFIED FILE
# ======================================================================

backup_file = None

if os.path.exists(OUTPUT_FILE):

    backup_file = (
        OUTPUT_FILE
        + ".previous"
    )

    try:

        if os.path.exists(backup_file):
            os.remove(backup_file)

        shutil.copy2(
            OUTPUT_FILE,
            backup_file
        )

        print()
        print(
            "Previous production Wind file backed up:"
        )

        print(
            backup_file
        )

    except Exception as e:

        print()
        print(
            "FAIL: Could not create production backup."
        )

        print(
            f"ERROR: {e}"
        )

        print()
        print(
            "Production file was NOT replaced."
        )

        print()
        print(
            "SARGAWATCH_RESULT=WIND_DOWNLOAD_FAIL"
        )

        sys.exit(1)


try:

    os.replace(
        TEMP_FILE,
        OUTPUT_FILE
    )

except Exception as e:

    print()
    print(
        "FAIL: Could not promote verified Wind file."
    )

    print(
        f"ERROR: {e}"
    )

    print()
    print(
        "SARGAWATCH_RESULT=WIND_DOWNLOAD_FAIL"
    )

    sys.exit(1)


# ======================================================================
# FINAL RESULT
# ======================================================================

final_size = os.path.getsize(
    OUTPUT_FILE
)


print()
print("=" * 70)
print("WIND DOWNLOAD SUCCESSFULLY COMPLETED")
print("=" * 70)

print()
print("Latest REAL Wind date:")
print(LATEST_DATE)

print()
print("Production file:")
print(OUTPUT_FILE)

print()
print(f"Final file size: {final_size:,} bytes")

print()
print("Native Copernicus grid preserved.")
print("No interpolation performed.")
print("No imputation performed.")
print("No resampling performed.")
print("No spatial averaging performed.")
print("No synthetic values created.")

print()
print("SARGAWATCH_RESULT=WIND_DOWNLOAD_COMPLETE")
print(f"SARGAWATCH_WIND_DATE={LATEST_DATE}")

print("=" * 70)