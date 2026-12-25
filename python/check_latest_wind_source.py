
"""
======================================================================
SARGAWATCH WIND LATEST SOURCE DATE CHECKER
======================================================================

PURPOSE
-------
Check the latest available REAL ASCAT wind observation from
Copernicus Marine and compare it with the local SARGAWATCH
wind dataset.

THIS SCRIPT IS CHECK-ONLY.

NO DOWNLOAD
NO PROCESSING
NO FILE MODIFICATION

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

DATASET
-------
cmems_obs-wind_glo_phy_nrt_l3-metopb-ascat-asc-0.125deg_P1D-i

REGION
------
Longitude: 40E to 120E
Latitude : -30N to 30N
======================================================================
"""

import os
from datetime import datetime, timezone

import h5netcdf
import copernicusmarine


# ======================================================================
# CONFIGURATION
# ======================================================================

DATASET_ID = (
    "cmems_obs-wind_glo_phy_nrt_l3-metopb-ascat-asc-0.125deg_P1D-i"
)

LOCAL_WIND_FILE = os.path.join(
    "datasets",
    "wind",
    "indian_ocean_wind.nc"
)

MIN_LONGITUDE = 40.0
MAX_LONGITUDE = 120.0

MIN_LATITUDE = -30.0
MAX_LATITUDE = 30.0


# ======================================================================
# HEADER
# ======================================================================

print("=" * 70)
print("SARGAWATCH WIND LATEST SOURCE DATE CHECKER")
print("=" * 70)

print()
print("SCIENTIFIC SAFETY MODE")
print("-" * 70)
print("Real Copernicus ASCAT wind data only")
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
print("NO WIND DOWNLOAD")
print("NO WIND PROCESSING")
print("NO WIND FILE MODIFICATION")


# ======================================================================
# CURRENT UTC TIME
# ======================================================================

NOW_UTC = datetime.now(timezone.utc)

print()
print("=" * 70)
print("CURRENT UTC TIME")
print("=" * 70)

print(NOW_UTC.isoformat())


# ======================================================================
# HELPER — CONVERT COPERNICUS TIME
# ======================================================================

def convert_copernicus_time(value):
    """
    Convert Copernicus catalogue time values expressed as
    milliseconds since Unix epoch into timezone-aware UTC datetime.
    """

    if value is None:
        return None

    try:
        value = float(value)

        return datetime.fromtimestamp(
            value / 1000.0,
            tz=timezone.utc
        )

    except (TypeError, ValueError, OverflowError):
        return None


# ======================================================================
# HELPER — FIND TIME COORDINATE RECURSIVELY
# ======================================================================

def find_latest_timestamp(obj):
    """
    Recursively search the Copernicus catalogue object for objects
    representing the real 'time' coordinate.

    Expected metadata structure contains:

        coordinate_id = 'time'
        minimum_value
        maximum_value

    Returns
    -------
    float or None
        Latest timestamp in milliseconds since Unix epoch.
    """

    latest = None

    if obj is None:
        return None

    # ------------------------------------------------------------------
    # Direct coordinate object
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
# STEP 1 — CHECK LOCAL WIND FILE
# ======================================================================

print()
print("=" * 70)
print("CHECKING LOCAL WIND DATA")
print("=" * 70)


if not os.path.exists(LOCAL_WIND_FILE):

    print()
    print("FAIL: Local wind file was not found.")
    print(f"Expected: {LOCAL_WIND_FILE}")

    print()
    print("SARGAWATCH_RESULT=WIND_SOURCE_DATE_FAIL")

    raise SystemExit(1)


print()
print("Local wind file found:")
print(LOCAL_WIND_FILE)


# ======================================================================
# READ LOCAL NETCDF
# ======================================================================

try:

    with h5netcdf.File(
        LOCAL_WIND_FILE,
        "r"
    ) as ds:

        print()
        print("Local dimensions:")

        dimensions = {}

        for name, dim in ds.dimensions.items():

            try:
                dimensions[name] = len(dim)
            except TypeError:
                dimensions[name] = int(dim)

        print(dimensions)

        # --------------------------------------------------------------
        # Find local time coordinate
        # --------------------------------------------------------------

        time_variable = None

        for candidate in (
            "time",
            "TIME",
            "Time"
        ):

            if candidate in ds.variables:

                time_variable = ds.variables[candidate]
                break

        if time_variable is None:

            print()
            print("FAIL: Local wind time coordinate not found.")

            print()
            print("SARGAWATCH_RESULT=WIND_SOURCE_DATE_FAIL")

            raise SystemExit(1)

        local_time_values = time_variable[:]

        if len(local_time_values) == 0:

            print()
            print("FAIL: Local wind time coordinate is empty.")

            print()
            print("SARGAWATCH_RESULT=WIND_SOURCE_DATE_FAIL")

            raise SystemExit(1)

        # --------------------------------------------------------------
        # Decode local time
        # --------------------------------------------------------------

        local_time_value = local_time_values[-1]

        units = time_variable.attrs.get(
            "units",
            ""
        )

        units = str(units)

        if "since" not in units.lower():

            print()
            print("FAIL: Local wind time units could not be interpreted.")
            print(f"Units: {units}")

            print()
            print("SARGAWATCH_RESULT=WIND_SOURCE_DATE_FAIL")

            raise SystemExit(1)

        # Example:
        # hours since 1970-01-01 00:00:00
        # days since 1950-01-01 00:00:00

        unit_part, origin_part = units.split(
            "since",
            1
        )

        unit_part = unit_part.strip().lower()
        origin_part = origin_part.strip()

        # Normalize common UTC suffixes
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

            # Handle common NetCDF format
            origin = datetime.strptime(
                origin_part,
                "%Y-%m-%d %H:%M:%S"
            )

        if origin.tzinfo is None:

            origin = origin.replace(
                tzinfo=timezone.utc
            )

        numeric_time = float(
            local_time_value
        )

        if unit_part.startswith("second"):

            local_datetime = (
                origin
                + __import__("datetime").timedelta(
                    seconds=numeric_time
                )
            )

        elif unit_part.startswith("minute"):

            local_datetime = (
                origin
                + __import__("datetime").timedelta(
                    minutes=numeric_time
                )
            )

        elif unit_part.startswith("hour"):

            local_datetime = (
                origin
                + __import__("datetime").timedelta(
                    hours=numeric_time
                )
            )

        elif unit_part.startswith("day"):

            local_datetime = (
                origin
                + __import__("datetime").timedelta(
                    days=numeric_time
                )
            )

        elif unit_part.startswith("millisecond"):

            local_datetime = (
                origin
                + __import__("datetime").timedelta(
                    milliseconds=numeric_time
                )
            )

        else:

            print()
            print("FAIL: Unsupported local wind time unit.")
            print(f"Units: {units}")

            print()
            print("SARGAWATCH_RESULT=WIND_SOURCE_DATE_FAIL")

            raise SystemExit(1)

        # --------------------------------------------------------------
        # Read coordinates
        # --------------------------------------------------------------

        latitude_variable = None
        longitude_variable = None

        for candidate in (
            "latitude",
            "lat",
            "LATITUDE",
            "LAT"
        ):

            if candidate in ds.variables:

                latitude_variable = ds.variables[candidate]
                break

        for candidate in (
            "longitude",
            "lon",
            "LONGITUDE",
            "LON"
        ):

            if candidate in ds.variables:

                longitude_variable = ds.variables[candidate]
                break

        if latitude_variable is None:

            print()
            print("FAIL: Local latitude coordinate not found.")

            print()
            print("SARGAWATCH_RESULT=WIND_SOURCE_DATE_FAIL")

            raise SystemExit(1)

        if longitude_variable is None:

            print()
            print("FAIL: Local longitude coordinate not found.")

            print()
            print("SARGAWATCH_RESULT=WIND_SOURCE_DATE_FAIL")

            raise SystemExit(1)

        lat_values = latitude_variable[:]
        lon_values = longitude_variable[:]

        local_min_lat = float(lat_values.min())
        local_max_lat = float(lat_values.max())

        local_min_lon = float(lon_values.min())
        local_max_lon = float(lon_values.max())

except SystemExit:
    raise

except Exception as e:

    print()
    print("FAIL: Could not inspect local wind NetCDF.")
    print(f"ERROR: {e}")

    print()
    print("SARGAWATCH_RESULT=WIND_SOURCE_DATE_FAIL")

    raise SystemExit(1)


# ======================================================================
# LOCAL DATA REPORT
# ======================================================================

print()
print("Local observation datetime:")
print(local_datetime.isoformat())

print()
print("Local coverage:")
print(
    f"Latitude : {local_min_lat} to {local_max_lat}"
)

print(
    f"Longitude: {local_min_lon} to {local_max_lon}"
)


local_coverage_complete = (
    local_min_lat <= MIN_LATITUDE
    and local_max_lat >= MAX_LATITUDE
    and local_min_lon <= MIN_LONGITUDE
    and local_max_lon >= MAX_LONGITUDE
)


print()
print(
    "Local spatial coverage complete:",
    "YES" if local_coverage_complete else "NO"
)


# ======================================================================
# STEP 2 — COPERNICUS CATALOGUE
# ======================================================================

print()
print("=" * 70)
print("CHECKING COPERNICUS WIND DATASET")
print("=" * 70)

print()
print("Dataset:")
print(DATASET_ID)

print()
print("Fetching catalogue...")


try:

    catalogue = copernicusmarine.describe(
        dataset_id=DATASET_ID
    )

    print("PASS: Copernicus metadata received.")

except Exception as e:

    print()
    print("FAIL: Could not retrieve Copernicus metadata.")
    print(f"ERROR: {e}")

    print()
    print("SARGAWATCH_RESULT=WIND_SOURCE_DATE_FAIL")

    raise SystemExit(1)


# ======================================================================
# DATASET CONFIRMATION
# ======================================================================

print()
print("=" * 70)
print("LOCATING WIND DATASET")
print("=" * 70)


dataset_found = False
dataset_name = None


def search_dataset_name(obj):
    """
    Recursively find the requested dataset ID and dataset name.
    """

    global dataset_found
    global dataset_name

    if obj is None:
        return

    if hasattr(obj, "dataset_id"):

        current_id = getattr(
            obj,
            "dataset_id",
            None
        )

        if current_id == DATASET_ID:

            dataset_found = True

            dataset_name = getattr(
                obj,
                "dataset_name",
                None
            )

            return

    if isinstance(obj, dict):

        for value in obj.values():

            search_dataset_name(value)

            if dataset_found:
                return

    elif isinstance(obj, (list, tuple, set)):

        for value in obj:

            search_dataset_name(value)

            if dataset_found:
                return

    else:

        try:
            attributes = vars(obj)
        except TypeError:
            attributes = {}

        for value in attributes.values():

            search_dataset_name(value)

            if dataset_found:
                return


search_dataset_name(catalogue)


if dataset_found:

    print("PASS: Dataset found.")
    print(f"Dataset ID: {DATASET_ID}")

    if dataset_name is not None:
        print(f"Dataset name: {dataset_name}")

else:

    print()
    print("FAIL: Requested wind dataset was not found.")

    print()
    print("SARGAWATCH_RESULT=WIND_SOURCE_DATE_FAIL")

    raise SystemExit(1)


# ======================================================================
# STEP 3 — REAL TIME METADATA
# ======================================================================

print()
print("=" * 70)
print("FINDING REAL WIND TIME COORDINATE")
print("=" * 70)


latest_timestamp_ms = find_latest_timestamp(
    catalogue
)


if latest_timestamp_ms is None:

    print()
    print(
        "FAIL: Could not identify the real Copernicus "
        "wind time coordinate."
    )

    print()
    print("SARGAWATCH_RESULT=WIND_SOURCE_DATE_FAIL")

    raise SystemExit(1)


latest_datetime = convert_copernicus_time(
    latest_timestamp_ms
)


if latest_datetime is None:

    print()
    print("FAIL: Could not decode Copernicus wind timestamp.")

    print()
    print("SARGAWATCH_RESULT=WIND_SOURCE_DATE_FAIL")

    raise SystemExit(1)


# ======================================================================
# SOURCE TIME REPORT
# ======================================================================

print()
print("PASS: Real wind temporal metadata found.")

print()
print("REAL Copernicus wind latest datetime:")
print(latest_datetime.isoformat())

print()
print("Latest REAL wind date:")
print(latest_datetime.date())


# ======================================================================
# FUTURE DATE SAFETY
# ======================================================================

print()
print("=" * 70)
print("SELECTING LATEST REAL NON-FUTURE WIND")
print("=" * 70)

print()
print("Current actual UTC time:")
print(NOW_UTC.isoformat())

print()
print("Copernicus metadata maximum:")
print(latest_datetime.isoformat())


if latest_datetime > NOW_UTC:

    print()
    print("FAIL: Copernicus returned a future observation.")

    print(f"Current UTC : {NOW_UTC.isoformat()}")
    print(f"Source time : {latest_datetime.isoformat()}")

    print()
    print("SARGAWATCH_RESULT=WIND_SOURCE_DATE_FAIL")

    raise SystemExit(1)


latest_real_datetime = latest_datetime
latest_real_date = latest_real_datetime.date()


print()
print("PASS: Latest REAL wind observation is not in the future.")

print()
print("Latest REAL non-future wind datetime:")
print(latest_real_datetime.isoformat())

print()
print("Latest REAL wind date:")
print(latest_real_date)


# ======================================================================
# STEP 4 — UPDATE DECISION
# ======================================================================

print()
print("=" * 70)
print("WIND SOURCE UPDATE DECISION")
print("=" * 70)

print()
print("Local wind datetime:")
print(local_datetime.isoformat())

print()
print("Latest real Copernicus datetime:")
print(latest_real_datetime.isoformat())

print()
print(
    "Local spatial coverage complete:",
    "YES" if local_coverage_complete else "NO"
)


# ======================================================================
# COMPARE LOCAL AND ONLINE
# ======================================================================

if (
    local_datetime >= latest_real_datetime
    and local_coverage_complete
):

    print()
    print("LOCAL WIND DATA IS ALREADY CURRENT.")
    print()
    print("No wind download is required.")

    print()
    print("CHECK-ONLY RESULT: PASS")

    print()
    print("SARGAWATCH_RESULT=WIND_SOURCE_DATE_PASS")
    print(
        f"SARGAWATCH_WIND_LATEST_DATE="
        f"{latest_real_date}"
    )

    print()
    print("NO DOWNLOAD PERFORMED.")
    print("NO FILE MODIFIED.")

    raise SystemExit(0)


# ======================================================================
# UPDATE REQUIRED
# ======================================================================

print()
print("LOCAL WIND DATA REQUIRES AN UPDATE.")

if local_datetime < latest_real_datetime:

    print(
        "Reason: A newer REAL Copernicus wind observation "
        "is available."
    )

elif not local_coverage_complete:

    print(
        "Reason: Local wind spatial coverage is incomplete."
    )

else:

    print(
        "Reason: Local wind dataset does not satisfy "
        "the current source requirements."
    )


print()
print("CHECK-ONLY RESULT: UPDATE REQUIRED")

print()
print("SARGAWATCH_RESULT=WIND_SOURCE_UPDATE_REQUIRED")
print(
    f"SARGAWATCH_WIND_LATEST_DATE="
    f"{latest_real_date}"
)

print()
print("NO DOWNLOAD PERFORMED.")
print("NO FILE MODIFIED.")
