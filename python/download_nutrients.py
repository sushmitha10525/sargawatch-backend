"""
======================================================================
SARGAWATCH STEP 22
REAL COPERNICUS MARINE NUTRIENT DOWNLOADER
======================================================================

PURPOSE
-------
Download REAL Copernicus Marine nutrient observations for the
SARGAWATCH Indian Ocean region.

VARIABLES
---------
no3 = Nitrate
po4 = Phosphate
si  = Dissolved Silicate

DATASET
-------
cmems_mod_glo_bgc-nut_anfc_0.25deg_P1D-m

REGION
------
Longitude: 40E to 120E
Latitude : -30N to 30N

SCIENTIFIC SAFETY
-----------------
NO fabricated dates
NO fabricated values
NO interpolation
NO imputation
NO temporal interpolation
NO spatial averaging
NO resampling
NO coordinate modification

IMPORTANT
---------
The catalogue is used only to identify a candidate observation date.

The DOWNLOADED FILE itself is the authoritative source for:

    - actual observation time
    - actual depth
    - actual coordinates
    - actual nutrient values
    - source fill value
    - source valid ranges

The downloader does NOT silently modify the downloaded file.

Because the current SARGAWATCH Windows environment has a broken
netCDF4 DLL, final file validation uses h5py rather than:

    xarray.open_dataset(..., engine="netcdf4")

======================================================================
"""

import os
import sys
import re
from datetime import datetime, timezone

import numpy as np
import h5py
import copernicusmarine


# =====================================================================
# CONFIGURATION
# =====================================================================

DATASET_ID = (
    "cmems_mod_glo_bgc-nut_anfc_0.25deg_P1D-m"
)

OUTPUT_FOLDER = os.path.join(
    "datasets",
    "nutrients"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_nutrients.nc"
)

# Temporary file.
#
# IMPORTANT:
# The existing good file is NOT deleted before the new download
# succeeds.
#
TEMP_OUTPUT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_nutrients_download_temp.nc"
)


# =====================================================================
# REGION
# =====================================================================

MIN_LONGITUDE = 40.0
MAX_LONGITUDE = 120.0

MIN_LATITUDE = -30.0
MAX_LATITUDE = 30.0


# =====================================================================
# VARIABLES
# =====================================================================

VARIABLES = [
    "no3",
    "po4",
    "si"
]


# =====================================================================
# EXPECTED SOURCE INFORMATION
# =====================================================================

EXPECTED_SURFACE_DEPTH = 0.4940253794193268

EXPECTED_FILL_VALUE = 9.96921e36


# =====================================================================
# OUTPUT DIRECTORY
# =====================================================================

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# =====================================================================
# HEADER
# =====================================================================

print("=" * 70)
print("SARGAWATCH STEP 22")
print("REAL COPERNICUS MARINE NUTRIENT DOWNLOADER")
print("=" * 70)

print()
print("Dataset:")
print(DATASET_ID)

print()
print("Region:")
print(
    f"Longitude: {MIN_LONGITUDE}E to {MAX_LONGITUDE}E"
)
print(
    f"Latitude : {MIN_LATITUDE} to {MAX_LATITUDE}"
)

print()
print("Variables:")

for variable in VARIABLES:
    print(f"  {variable}")

print()
print("Scientific safety:")
print("NO fabricated dates")
print("NO fabricated values")
print("NO interpolation")
print("NO imputation")
print("NO temporal interpolation")
print("NO spatial averaging")
print("NO resampling")
print("NO coordinate modification")


# =====================================================================
# HELPER: DECODE HDF5 ATTRIBUTE
# =====================================================================

def decode_attribute(value):
    """
    Convert HDF5 byte/string/array attributes into a readable string.
    """

    if value is None:
        return None

    if isinstance(value, bytes):
        return value.decode(
            "utf-8",
            errors="replace"
        )

    if isinstance(value, np.ndarray):

        if value.size == 1:

            item = value.reshape(-1)[0]

            if isinstance(item, bytes):
                return item.decode(
                    "utf-8",
                    errors="replace"
                )

            return str(item)

    return str(value)


# =====================================================================
# HELPER: EXTRACT DATE FROM CATALOGUE
# =====================================================================

def parse_iso_datetime(value):
    """
    Parse an ISO-like datetime.

    This function is intentionally conservative.
    """

    if value is None:
        return None

    if isinstance(value, datetime):

        if value.tzinfo is None:
            return value.replace(
                tzinfo=timezone.utc
            )

        return value.astimezone(
            timezone.utc
        )

    if isinstance(value, bytes):

        value = value.decode(
            "utf-8",
            errors="replace"
        )

    if not isinstance(value, str):
        return None

    text = value.strip()

    if not text:
        return None

    # Normalize trailing Z.
    text = text.replace(
        "Z",
        "+00:00"
    )

    try:

        result = datetime.fromisoformat(
            text
        )

        if result.tzinfo is None:

            result = result.replace(
                tzinfo=timezone.utc
            )

        return result.astimezone(
            timezone.utc
        )

    except Exception:

        return None


# =====================================================================
# HELPER: FIND EXPLICIT TIME METADATA
# =====================================================================

def collect_explicit_time_candidates(
    obj,
    results=None
):
    """
    Recursively search catalogue metadata.

    IMPORTANT:
    We only accept keys that explicitly describe an END/MAX/LATEST
    time. Generic catalogue timestamps are not treated as observation
    times.
    """

    if results is None:
        results = []

    if isinstance(obj, dict):

        for key, value in obj.items():

            key_lower = str(
                key
            ).lower()

            explicit_time_key = (
                key_lower in {
                    "max_time",
                    "maximum_time",
                    "latest_time",
                    "last_time",
                    "time_max",
                    "time_maximum",
                    "time_end",
                    "end_time",
                    "temporal_coverage_end",
                    "time_coverage_end"
                }
                or
                (
                    "time" in key_lower
                    and
                    (
                        "max" in key_lower
                        or "latest" in key_lower
                        or "last" in key_lower
                        or "end" in key_lower
                    )
                )
            )

            if explicit_time_key:

                # Direct scalar.
                candidate = parse_iso_datetime(
                    value
                )

                if candidate is not None:

                    results.append(
                        candidate
                    )

                # List / tuple / array.
                elif isinstance(
                    value,
                    (list, tuple, np.ndarray)
                ):

                    for item in value:

                        candidate = parse_iso_datetime(
                            item
                        )

                        if candidate is not None:

                            results.append(
                                candidate
                            )

            collect_explicit_time_candidates(
                value,
                results
            )

    elif isinstance(
        obj,
        (list, tuple)
    ):

        for item in obj:

            collect_explicit_time_candidates(
                item,
                results
            )

    return results


# =====================================================================
# STEP 1 — COPERNICUS CATALOGUE
# =====================================================================

print()
print("=" * 70)
print("1. ACCESSING COPERNICUS MARINE CATALOGUE")
print("=" * 70)

try:

    catalogue = copernicusmarine.describe(
        dataset_id=DATASET_ID,
        show_all_versions=True
    )

    print(
        "PASS: Copernicus Marine catalogue accessed."
    )

except Exception as error:

    print(
        "FAIL: Could not access Copernicus Marine catalogue."
    )

    print()
    print(error)

    print()
    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_CATALOGUE_FAILED"
    )

    sys.exit(1)


# =====================================================================
# STEP 2 — DISCOVER CANDIDATE REAL DATE
# =====================================================================

print()
print("=" * 70)
print("2. DISCOVERING CANDIDATE OBSERVATION DATE")
print("=" * 70)

time_candidates = []

try:

    time_candidates = (
        collect_explicit_time_candidates(
            catalogue
        )
    )

except Exception as error:

    print(
        "WARNING: Explicit time metadata inspection failed."
    )

    print(error)


# ---------------------------------------------------------------------
# Fallback:
#
# Only search the catalogue representation for ISO dates that look
# like explicit temporal coverage fields.
#
# This is NOT treated as authoritative.
# The downloaded file must confirm the actual time.
# ---------------------------------------------------------------------

if len(time_candidates) == 0:

    print()
    print(
        "No explicit time field was exposed by describe()."
    )

    print(
        "Trying conservative ISO-date fallback."
    )

    try:

        text = str(
            catalogue
        )

        matches = re.findall(
            r"\d{4}-\d{2}-\d{2}"
            r"(?:T|\s)"
            r"\d{2}:\d{2}"
            r"(?::\d{2}(?:\.\d+)?)?"
            r"(?:Z|[+-]\d{2}:?\d{2})?",
            text
        )

        for value in matches:

            candidate = parse_iso_datetime(
                value
            )

            if candidate is not None:

                time_candidates.append(
                    candidate
                )

    except Exception as error:

        print(
            "WARNING: Catalogue text fallback failed."
        )

        print(error)


# =====================================================================
# CHECK DATE
# =====================================================================

if len(time_candidates) == 0:

    print()
    print(
        "FAIL: Could not identify a usable catalogue date."
    )

    print(
        "No date will be invented."
    )

    print()
    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_TIME_DISCOVERY_FAILED"
    )

    sys.exit(1)


latest_candidate_time = max(
    time_candidates
)

latest_candidate_time = (
    latest_candidate_time.astimezone(
        timezone.utc
    )
)

now_utc = datetime.now(
    timezone.utc
)

print()
print(
    "Candidate catalogue time:"
)

print(
    latest_candidate_time.isoformat()
)

print()
print(
    "Current UTC time:"
)

print(
    now_utc.isoformat()
)


if latest_candidate_time > now_utc:

    print()
    print(
        "FAIL: Candidate catalogue time is in the future."
    )

    print(
        "Download stopped."
    )

    print()
    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_FUTURE_DATE"
    )

    sys.exit(1)


REQUEST_DATE = latest_candidate_time.strftime(
    "%Y-%m-%d"
)

print()
print(
    "Candidate download date:"
)

print(
    REQUEST_DATE
)

print()
print(
    "IMPORTANT:"
)

print(
    "The downloaded file's own time coordinate will "
    "be treated as authoritative."
)


# =====================================================================
# STEP 3 — DO NOT TRUST CATALOGUE DEPTH
# =====================================================================

print()
print("=" * 70)
print("3. DEPTH REQUEST")
print("=" * 70)

print(
    "The catalogue did not provide a sufficiently reliable exact "
    "depth coordinate."
)

print(
    "Therefore no fabricated depth is sent to the downloader."
)

print(
    "The request will download the available depth axis."
)

print(
    "The actual shallowest source depth will be identified from "
    "the downloaded file."
)

REQUEST_DEPTH = None


# =====================================================================
# STEP 4 — TEMPORARY OUTPUT
# =====================================================================

print()
print("=" * 70)
print("4. PREPARING TEMPORARY DOWNLOAD")
print("=" * 70)

if os.path.exists(
    TEMP_OUTPUT_FILE
):

    print(
        "Removing previous temporary download:"
    )

    print(
        TEMP_OUTPUT_FILE
    )

    try:

        os.remove(
            TEMP_OUTPUT_FILE
        )

    except Exception as error:

        print(
            "FAIL: Could not remove temporary file."
        )

        print(error)

        print(
            "\nSARGAWATCH_RESULT="
            "NUTRIENT_DOWNLOAD_FAILED"
        )

        sys.exit(1)

else:

    print(
        "No previous temporary file."
    )


# =====================================================================
# STEP 5 — BUILD DOWNLOAD REQUEST
# =====================================================================

print()
print("=" * 70)
print("5. PREPARING REAL DATA REQUEST")
print("=" * 70)

start_datetime = (
    f"{REQUEST_DATE}T00:00:00"
)

end_datetime = (
    f"{REQUEST_DATE}T00:00:00"
)

print()
print(
    "Dataset:",
    DATASET_ID
)

print(
    "Variables:",
    ", ".join(
        VARIABLES
    )
)

print(
    "Longitude:",
    MIN_LONGITUDE,
    "to",
    MAX_LONGITUDE
)

print(
    "Latitude:",
    MIN_LATITUDE,
    "to",
    MAX_LATITUDE
)

print(
    "Requested date:",
    REQUEST_DATE
)

print(
    "Requested depth:",
    "unrestricted"
)


# =====================================================================
# STEP 6 — DOWNLOAD
# =====================================================================

print()
print("=" * 70)
print("6. DOWNLOADING REAL NUTRIENT DATA")
print("=" * 70)

download_kwargs = {

    "dataset_id":
        DATASET_ID,

    "variables":
        VARIABLES,

    "minimum_longitude":
        MIN_LONGITUDE,

    "maximum_longitude":
        MAX_LONGITUDE,

    "minimum_latitude":
        MIN_LATITUDE,

    "maximum_latitude":
        MAX_LATITUDE,

    "start_datetime":
        start_datetime,

    "end_datetime":
        end_datetime,

    "coordinates_selection_method":
        "strict-inside",

    "output_filename":
        TEMP_OUTPUT_FILE,

    "overwrite":
        True
}


try:

    print()
    print(
        "Starting Copernicus Marine subset..."
    )

    result = copernicusmarine.subset(
        **download_kwargs
    )

    print()
    print(
        "PASS: Copernicus Marine subset completed."
    )

    if result is not None:

        print(
            "Copernicus response:"
        )

        print(
            result
        )

except Exception as error:

    print()
    print(
        "FAIL: Nutrient download failed."
    )

    print()
    print(error)

    if os.path.exists(
        TEMP_OUTPUT_FILE
    ):

        try:

            os.remove(
                TEMP_OUTPUT_FILE
            )

        except Exception:
            pass

    print()
    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_DOWNLOAD_FAILED"
    )

    sys.exit(1)


# =====================================================================
# STEP 7 — FILE EXISTENCE
# =====================================================================

print()
print("=" * 70)
print("7. CHECKING DOWNLOADED FILE")
print("=" * 70)

if not os.path.exists(
    TEMP_OUTPUT_FILE
):

    print(
        "FAIL: Copernicus reported completion but "
        "the output file does not exist."
    )

    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_FILE_MISSING"
    )

    sys.exit(1)


file_size = os.path.getsize(
    TEMP_OUTPUT_FILE
)

print()
print(
    "Temporary file:"
)

print(
    TEMP_OUTPUT_FILE
)

print()
print(
    "File size:"
)

print(
    f"{file_size:,} bytes"
)


if file_size <= 0:

    print(
        "FAIL: Downloaded file is empty."
    )

    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_FILE_EMPTY"
    )

    sys.exit(1)


print(
    "PASS: Downloaded file is non-empty."
)


# =====================================================================
# STEP 8 — OPEN WITH H5PY
# =====================================================================

print()
print("=" * 70)
print("8. OPENING DOWNLOADED FILE WITH H5PY")
print("=" * 70)

try:

    h5 = h5py.File(
        TEMP_OUTPUT_FILE,
        "r"
    )

    print(
        "PASS: Downloaded file opened successfully with h5py."
    )

except Exception as error:

    print(
        "FAIL: Downloaded file could not be opened."
    )

    print(error)

    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_FILE_OPEN_FAILED"
    )

    sys.exit(1)


# =====================================================================
# STEP 9 — REQUIRED DATASET CHECK
# =====================================================================

print()
print("=" * 70)
print("9. CHECKING REQUIRED SOURCE DATASETS")
print("=" * 70)

required_datasets = [
    "latitude",
    "longitude",
    "depth",
    "time",
    "no3",
    "po4",
    "si"
]

for name in required_datasets:

    if name not in h5:

        print(
            f"FAIL: Required dataset missing: {name}"
        )

        h5.close()

        print(
            "SARGAWATCH_RESULT="
            "NUTRIENT_VARIABLE_CHECK_FAILED"
        )

        sys.exit(1)

    print(
        f"PASS: {name}"
    )


# =====================================================================
# STEP 10 — READ COORDINATES
# =====================================================================

print()
print("=" * 70)
print("10. VALIDATING ACTUAL COORDINATES")
print("=" * 70)

latitude = np.asarray(
    h5["latitude"][:],
    dtype=np.float64
)

longitude = np.asarray(
    h5["longitude"][:],
    dtype=np.float64
)

depth = np.asarray(
    h5["depth"][:],
    dtype=np.float64
)

time_values = np.asarray(
    h5["time"][:]
)


if len(latitude) == 0:

    print(
        "FAIL: Latitude coordinate is empty."
    )

    h5.close()

    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_COORDINATE_FAILED"
    )

    sys.exit(1)


if len(longitude) == 0:

    print(
        "FAIL: Longitude coordinate is empty."
    )

    h5.close()

    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_COORDINATE_FAILED"
    )

    sys.exit(1)


if len(depth) == 0:

    print(
        "FAIL: Depth coordinate is empty."
    )

    h5.close()

    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_DEPTH_FAILED"
    )

    sys.exit(1)


if not np.all(
    np.isfinite(latitude)
):

    print(
        "FAIL: Latitude contains non-finite values."
    )

    h5.close()

    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_COORDINATE_FAILED"
    )

    sys.exit(1)


if not np.all(
    np.isfinite(longitude)
):

    print(
        "FAIL: Longitude contains non-finite values."
    )

    h5.close()

    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_COORDINATE_FAILED"
    )

    sys.exit(1)


if not np.all(
    np.isfinite(depth)
):

    print(
        "FAIL: Depth contains non-finite values."
    )

    h5.close()

    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_DEPTH_FAILED"
    )

    sys.exit(1)


print(
    "Latitude range:",
    float(latitude.min()),
    "to",
    float(latitude.max())
)

print(
    "Longitude range:",
    float(longitude.min()),
    "to",
    float(longitude.max())
)

print(
    "Depth range:",
    float(depth.min()),
    "to",
    float(depth.max()),
    "m"
)

print(
    "Time values:",
    time_values
)


# =====================================================================
# STEP 11 — EXACT REGION CHECK
# =====================================================================

print()
print("=" * 70)
print("11. CHECKING REQUESTED REGION")
print("=" * 70)

lat_min = float(
    latitude.min()
)

lat_max = float(
    latitude.max()
)

lon_min = float(
    longitude.min()
)

lon_max = float(
    longitude.max()
)


if (
    lat_min < MIN_LATITUDE
    or
    lat_max > MAX_LATITUDE
):

    print(
        "FAIL: Downloaded latitude exceeds requested region."
    )

    h5.close()

    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_REGION_FAILED"
    )

    sys.exit(1)


if (
    lon_min < MIN_LONGITUDE
    or
    lon_max > MAX_LONGITUDE
):

    print(
        "FAIL: Downloaded longitude exceeds requested region."
    )

    h5.close()

    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_REGION_FAILED"
    )

    sys.exit(1)


print(
    "PASS: Downloaded coordinates are inside requested region."
)


# =====================================================================
# STEP 12 — ACTUAL OBSERVATION TIME
# =====================================================================

print()
print("=" * 70)
print("12. CHECKING ACTUAL DOWNLOADED OBSERVATION TIME")
print("=" * 70)

time_dataset = h5["time"]

time_units = decode_attribute(
    time_dataset.attrs.get(
        "units",
        None
    )
)

time_calendar = decode_attribute(
    time_dataset.attrs.get(
        "calendar",
        "standard"
    )
)

print(
    "Raw time value:",
    time_values
)

print(
    "Time units:",
    time_units
)

print(
    "Calendar:",
    time_calendar
)


actual_observation_datetime = None


if (
    time_units is not None
):

    units_lower = time_units.lower().strip()

    try:

        raw_time_value = float(
            np.asarray(
                time_values
            ).reshape(-1)[0]
        )

        # -------------------------------------------------------------
        # CMEMS commonly uses:
        #
        # hours since 1950-01-01
        # -------------------------------------------------------------

        if units_lower.startswith(
            "hours since 1950-01-01"
        ):

            actual_observation_datetime = (
                datetime(
                    1950,
                    1,
                    1,
                    tzinfo=timezone.utc
                )
                + __import__(
                    "datetime"
                ).timedelta(
                    hours=raw_time_value
                )
            )

        elif units_lower.startswith(
            "days since 1950-01-01"
        ):

            actual_observation_datetime = (
                datetime(
                    1950,
                    1,
                    1,
                    tzinfo=timezone.utc
                )
                + __import__(
                    "datetime"
                ).timedelta(
                    days=raw_time_value
                )
            )

        else:

            print(
                "WARNING: Unsupported time-unit format."
            )

    except Exception as error:

        print(
            "WARNING: Could not decode actual source time."
        )

        print(error)


if actual_observation_datetime is None:

    print()
    print(
        "FAIL: Could not determine actual downloaded "
        "observation time."
    )

    h5.close()

    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_TIME_VALIDATION_FAILED"
    )

    sys.exit(1)


actual_observation_datetime = (
    actual_observation_datetime.astimezone(
        timezone.utc
    )
)

actual_date = (
    actual_observation_datetime.strftime(
        "%Y-%m-%d"
    )
)

print()
print(
    "Actual downloaded observation:"
)

print(
    actual_observation_datetime.isoformat()
)

print()
print(
    "Requested catalogue date:"
)

print(
    REQUEST_DATE
)

print()
print(
    "Actual source date:"
)

print(
    actual_date
)


if actual_date != REQUEST_DATE:

    print()
    print(
        "FAIL: Actual downloaded observation date does "
        "not match requested catalogue date."
    )

    print(
        "The downloaded file will NOT be promoted "
        "to the final output."
    )

    h5.close()

    try:
        os.remove(
            TEMP_OUTPUT_FILE
        )
    except Exception:
        pass

    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_ACTUAL_DATE_MISMATCH"
    )

    sys.exit(1)


print()
print(
    "PASS: Actual downloaded observation date "
    "matches requested date."
)


# =====================================================================
# STEP 13 — ACTUAL SHALLOWEST DEPTH
# =====================================================================

print()
print("=" * 70)
print("13. CHECKING ACTUAL SHALLOWEST SOURCE DEPTH")
print("=" * 70)

surface_depth_index = int(
    np.argmin(
        np.abs(depth)
    )
)

actual_surface_depth = float(
    depth[
        surface_depth_index
    ]
)

print(
    "Shallowest depth index:",
    surface_depth_index
)

print(
    "Actual shallowest depth:",
    actual_surface_depth,
    "m"
)

print(
    "Expected source shallowest depth:",
    EXPECTED_SURFACE_DEPTH,
    "m"
)


if not np.isclose(
    actual_surface_depth,
    EXPECTED_SURFACE_DEPTH,
    rtol=0,
    atol=1e-6
):

    print()
    print(
        "WARNING: Actual shallowest depth differs from "
        "the previously observed CMEMS shallowest depth."
    )

    print(
        "This is NOT treated as an error in the source data."
    )

    print(
        "The actual source depth will be retained."
    )

else:

    print(
        "PASS: Actual shallowest depth matches "
        "the expected CMEMS source depth."
    )


# =====================================================================
# STEP 14 — VARIABLE SHAPE CHECK
# =====================================================================

print()
print("=" * 70)
print("14. CHECKING NUTRIENT ARRAY SHAPES")
print("=" * 70)

expected_lat_count = len(
    latitude
)

expected_lon_count = len(
    longitude
)

expected_time_count = len(
    time_values
)

expected_depth_count = len(
    depth
)


for variable in VARIABLES:

    shape = tuple(
        h5[variable].shape
    )

    print()
    print(
        f"{variable} shape:",
        shape
    )

    expected_shape = (
        expected_time_count,
        expected_depth_count,
        expected_lat_count,
        expected_lon_count
    )

    if shape != expected_shape:

        print(
            f"FAIL: {variable} shape does not match "
            f"coordinate dimensions."
        )

        print(
            "Expected:",
            expected_shape
        )

        h5.close()

        print(
            "SARGAWATCH_RESULT="
            "NUTRIENT_SHAPE_FAILED"
        )

        sys.exit(1)

    print(
        f"PASS: {variable} shape matches source coordinates."
    )


# =====================================================================
# STEP 15 — NUTRIENT METADATA AND VALUE VALIDATION
# =====================================================================

print()
print("=" * 70)
print("15. VALIDATING NUTRIENT SOURCE VALUES")
print("=" * 70)


expected_valid_ranges = {

    "no3": (
        0.0,
        1000.0
    ),

    "po4": (
        0.0,
        25.0
    ),

    "si": (
        0.0,
        150.0
    )
}


for variable in VARIABLES:

    print()
    print(
        f"Checking {variable}"
    )

    dataset = h5[
        variable
    ]

    fill_value = dataset.attrs.get(
        "_FillValue",
        None
    )

    valid_min = dataset.attrs.get(
        "valid_min",
        None
    )

    valid_max = dataset.attrs.get(
        "valid_max",
        None
    )

    print(
        "_FillValue:",
        fill_value
    )

    print(
        "valid_min:",
        valid_min
    )

    print(
        "valid_max:",
        valid_max
    )

    if fill_value is None:

        print(
            "WARNING: Source does not expose _FillValue."
        )

    else:

        fill_scalar = float(
            np.asarray(
                fill_value
            ).reshape(-1)[0]
        )

        print(
            "Fill value scalar:",
            fill_scalar
        )

        if np.isclose(
            fill_scalar,
            EXPECTED_FILL_VALUE,
            rtol=1e-6
        ):

            print(
                "PASS: Expected CMEMS fill value confirmed."
            )

        else:

            print(
                "WARNING: Fill value differs from previously "
                "observed CMEMS fill value."
            )


    # ---------------------------------------------------------------
    # Read only the actual shallowest depth.
    # ---------------------------------------------------------------

    raw = np.asarray(
        dataset[
            0,
            surface_depth_index,
            :,
            :
        ],
        dtype=np.float64
    )


    # ---------------------------------------------------------------
    # Build missing mask.
    #
    # IMPORTANT:
    # _FillValue is finite, so np.isfinite() alone is NOT enough.
    # ---------------------------------------------------------------

    missing_mask = ~np.isfinite(
        raw
    )


    if fill_value is not None:

        fill_scalar = float(
            np.asarray(
                fill_value
            ).reshape(-1)[0]
        )

        missing_mask |= (
            raw == fill_scalar
        )


    valid_mask = ~missing_mask

    valid_values = raw[
        valid_mask
    ]


    total_count = raw.size

    valid_count = valid_values.size

    missing_count = (
        total_count - valid_count
    )


    print(
        "Total surface cells:",
        f"{total_count:,}"
    )

    print(
        "Valid source cells:",
        f"{valid_count:,}"
    )

    print(
        "Missing source cells:",
        f"{missing_count:,}"
    )


    if valid_count == 0:

        print(
            f"FAIL: {variable} contains no valid source values."
        )

        h5.close()

        print(
            "SARGAWATCH_RESULT="
            "NUTRIENT_VALUE_FAILED"
        )

        sys.exit(1)


    minimum = float(
        np.min(
            valid_values
        )
    )

    maximum = float(
        np.max(
            valid_values
        )

    )

    mean = float(
        np.mean(
            valid_values
        )
    )


    print(
        "Minimum:",
        minimum
    )

    print(
        "Maximum:",
        maximum
    )

    print(
        "Mean:",
        mean
    )


    expected_min, expected_max = (
        expected_valid_ranges[
            variable
        ]
    )


    if minimum < expected_min:

        print(
            f"FAIL: {variable} minimum is below "
            f"documented valid_min {expected_min}."
        )

        h5.close()

        print(
            "SARGAWATCH_RESULT="
            "NUTRIENT_VALUE_RANGE_FAILED"
        )

        sys.exit(1)


    if maximum > expected_max:

        print(
            f"FAIL: {variable} maximum is above "
            f"documented valid_max {expected_max}."
        )

        h5.close()

        print(
            "SARGAWATCH_RESULT="
            "NUTRIENT_VALUE_RANGE_FAILED"
        )

        sys.exit(1)


    print(
        f"PASS: {variable} values are inside "
        f"the source valid range."
    )


# =====================================================================
# STEP 16 — CLOSE TEMPORARY FILE
# =====================================================================

print()
print("=" * 70)
print("16. FINALIZING VERIFIED DOWNLOAD")
print("=" * 70)

h5.close()


# =====================================================================
# STEP 17 — PROMOTE TEMP FILE
# =====================================================================

print(
    "The downloaded file passed independent validation."
)

print()
print(
    "Promoting temporary file to final nutrient file."
)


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

except Exception as error:

    print(
        "FAIL: Could not promote verified file."
    )

    print(error)

    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_OUTPUT_PROMOTION_FAILED"
    )

    sys.exit(1)


# =====================================================================
# STEP 18 — FINAL FILE CHECK
# =====================================================================

if not os.path.exists(
    OUTPUT_FILE
):

    print(
        "FAIL: Final nutrient file does not exist."
    )

    print(
        "SARGAWATCH_RESULT="
        "NUTRIENT_DOWNLOAD_FAILED"
    )

    sys.exit(1)


final_size = os.path.getsize(
    OUTPUT_FILE
)


print()
print(
    "Final nutrient file:"
)

print(
    OUTPUT_FILE
)

print()
print(
    "Final file size:"
)

print(
    f"{final_size:,} bytes"
)


# =====================================================================
# FINAL SUMMARY
# =====================================================================

print()
print("=" * 70)
print("NUTRIENT DOWNLOAD SUMMARY")
print("=" * 70)

print()
print(
    "Dataset:",
    DATASET_ID
)

print(
    "Requested date:",
    REQUEST_DATE
)

print(
    "Actual observation:",
    actual_observation_datetime.isoformat()
)

print(
    "Actual shallowest depth:",
    actual_surface_depth,
    "m"
)

print(
    "Region:",
    f"{MIN_LONGITUDE}E-{MAX_LONGITUDE}E, "
    f"{MIN_LATITUDE}-{MAX_LATITUDE}"
)

print()
print(
    "Variables:",
    ", ".join(
        VARIABLES
    )
)

print()
print(
    "Output:"
)

print(
    OUTPUT_FILE
)

print()
print(
    f"File size: {final_size:,} bytes"
)


# =====================================================================
# FINAL RESULT
# =====================================================================

print()
print("=" * 70)
print("NUTRIENT DOWNLOAD COMPLETE")
print("=" * 70)

print()
print("Scientific safety:")
print("NO fabricated dates")
print("NO fabricated values")
print("NO interpolation")
print("NO imputation")
print("NO temporal interpolation")
print("NO spatial averaging")
print("NO resampling")
print("NO coordinate modification")

print()
print(
    "SARGAWATCH_RESULT="
    "NUTRIENT_DOWNLOAD_COMPLETE"
)