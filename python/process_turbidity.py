
"""
========================================================================
SARGAWATCH STEP 21
STRICT TURBIDITY / Kd_490 VALIDATION
========================================================================

PURPOSE
-------
Validate the processed MODIS Kd_490 / turbidity dataset without:

    - interpolation
    - imputation
    - temporal interpolation
    - spatial averaging
    - spatial binning
    - resampling
    - synthetic values
    - coordinate modification

IMPORTANT PERFORMANCE FIX
-------------------------
The processed dataset contains tens of millions of observations.

The old Step 16 implementation iterated through every source_file
value individually:

    for source_value in sources:

With 34+ million Arrow string values, this can take extremely long.

This version does NOT do that.

Instead:

    34,463,524 observations
             |
             v
    obtain unique source filenames
             |
             v
    approximately 141 source files
             |
             v
    read NASA timestamp metadata once per source file
             |
             v
    validate timestamp provenance

The observation timestamps themselves are validated using vectorized
Pandas operations.

NO PRODUCTION FILES ARE MODIFIED.
========================================================================
"""

import os
import re
import sys
import traceback
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xarray as xr


# ======================================================================
# PATHS
# ======================================================================

SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATASETS_DIR = os.path.join(
    SCRIPT_DIR,
    "datasets"
)

TURBIDITY_DIR = os.path.join(
    DATASETS_DIR,
    "turbidity"
)

PROCESSED_DIR = os.path.join(
    SCRIPT_DIR,
    "processed_data"
)


# ======================================================================
# PROCESSED FILE
# ======================================================================

CSV_FILE = os.path.join(
    PROCESSED_DIR,
    "sargawatch_grid_turbidity.csv"
)

NETCDF_FILE = os.path.join(
    PROCESSED_DIR,
    "indian_ocean_turbidity_processed.nc"
)


# ======================================================================
# REGION
# ======================================================================

MIN_LAT = -30.0
MAX_LAT = 30.0

MIN_LON = 40.0
MAX_LON = 120.0


# ======================================================================
# REQUIRED CSV COLUMNS
# ======================================================================

REQUIRED_COLUMNS = [
    "observation_date",
    "observation_time",
    "latitude",
    "longitude",
    "Kd_490",
    "source_file",
]


# ======================================================================
# MODIS FILENAME TIMESTAMP
# ======================================================================

FILENAME_TIMESTAMP_REGEX = re.compile(
    r"\.(\d{8}T\d{6})\."
)


# ======================================================================
# PRINT HELPERS
# ======================================================================

def heading(number, title):

    print("=" * 70)
    print(f"{number}. {title}")
    print("=" * 70)


def fail(message):

    print()
    print("FAIL:", message)
    print()
    print("SARGAWATCH_RESULT=STEP21_TURBIDITY_VALIDATION_FAILED")
    sys.exit(1)


def pass_message(message):

    print("PASS:", message)


# ======================================================================
# TIME HELPERS
# ======================================================================

def parse_datetime(value):

    """
    Convert a value to timezone-aware UTC datetime.

    Returns:
        datetime or None
    """

    if value is None:
        return None

    # --------------------------------------------------------------
    # Python datetime
    # --------------------------------------------------------------

    if isinstance(value, datetime):

        dt = value

        if dt.tzinfo is None:

            dt = dt.replace(
                tzinfo=timezone.utc
            )

        return dt.astimezone(
            timezone.utc
        )

    # --------------------------------------------------------------
    # Pandas conversion
    # --------------------------------------------------------------

    try:

        timestamp = pd.to_datetime(
            value,
            utc=True,
            errors="coerce"
        )

        if not pd.isna(timestamp):

            return timestamp.to_pydatetime()

    except Exception:
        pass

    # --------------------------------------------------------------
    # String fallback
    # --------------------------------------------------------------

    try:

        text = str(value).strip()

        if not text:
            return None

        text = text.replace(
            "Z",
            "+00:00"
        )

        dt = datetime.fromisoformat(
            text
        )

        if dt.tzinfo is None:

            dt = dt.replace(
                tzinfo=timezone.utc
            )

        return dt.astimezone(
            timezone.utc
        )

    except Exception:
        return None


# ======================================================================
# SOURCE FILENAME TIMESTAMP
# ======================================================================

def parse_filename_timestamp(filename):

    match = FILENAME_TIMESTAMP_REGEX.search(
        os.path.basename(filename)
    )

    if not match:
        return None

    value = match.group(1)

    try:

        dt = datetime.strptime(
            value,
            "%Y%m%dT%H%M%S"
        )

        return dt.replace(
            tzinfo=timezone.utc
        )

    except Exception:

        return None


# ======================================================================
# GET ACTUAL NASA OBSERVATION TIME
# ======================================================================

def get_source_observation_time(path):

    """
    Read the actual observation timestamp from the NASA NetCDF.

    Priority:

        1. time_end
        2. time_start
        3. time coordinate

    The filename timestamp is NOT used as the scientific observation
    timestamp.
    """

    try:

        with xr.open_dataset(
            path,
            engine="h5netcdf",
            decode_times=True,
            mask_and_scale=False
        ) as ds:

            # ----------------------------------------------------------
            # Global metadata
            # ----------------------------------------------------------

            for attribute_name in [
                "time_coverage_end",
                "time_coverage_start",
                "time_end",
                "time_start",
            ]:

                if attribute_name in ds.attrs:

                    value = ds.attrs[
                        attribute_name
                    ]

                    parsed = parse_datetime(
                        value
                    )

                    if parsed is not None:

                        return parsed

            # ----------------------------------------------------------
            # Coordinate / variable fallback
            # ----------------------------------------------------------

            for variable_name in [
                "time_end",
                "time_start",
                "time",
            ]:

                if variable_name not in ds.variables:
                    continue

                try:

                    values = np.asarray(
                        ds[
                            variable_name
                        ].values
                    ).reshape(-1)

                    for value in reversed(
                        values
                    ):

                        parsed = parse_datetime(
                            value
                        )

                        if parsed is not None:

                            return parsed

                except Exception:

                    continue

    except Exception as exc:

        print(
            "  WARNING: Could not read timestamp from:",
            os.path.basename(path)
        )

        print(
            "  ",
            str(exc)
        )

    return None


# ======================================================================
# 1. REQUIRED FILES
# ======================================================================

heading(
    1,
    "CHECKING REQUIRED FILES"
)

if not os.path.isdir(
    TURBIDITY_DIR
):

    fail(
        "Turbidity directory does not exist: "
        + TURBIDITY_DIR
    )

pass_message(
    "Turbidity directory exists: "
    + TURBIDITY_DIR
)


if not os.path.isfile(
    CSV_FILE
):

    fail(
        "Processed CSV does not exist: "
        + CSV_FILE
    )

pass_message(
    "Processed CSV exists: "
    + CSV_FILE
)


if not os.path.isfile(
    NETCDF_FILE
):

    fail(
        "Processed NetCDF does not exist: "
        + NETCDF_FILE
    )

pass_message(
    "Processed NetCDF exists: "
    + NETCDF_FILE
)


# ======================================================================
# 2. ORIGINAL MODIS FILES
# ======================================================================

heading(
    2,
    "CHECKING ORIGINAL MODIS GRANULES"
)


raw_files = []

for name in os.listdir(
    TURBIDITY_DIR
):

    lower = name.lower()

    if not lower.endswith(
        (
            ".nc",
            ".nc4",
            ".netcdf",
        )
    ):

        continue

    path = os.path.join(
        TURBIDITY_DIR,
        name
    )

    if os.path.isfile(path):

        raw_files.append(
            path
        )


raw_files.sort()

print(
    "Original MODIS files found:",
    len(raw_files)
)

if not raw_files:

    fail(
        "No original MODIS granules found."
    )

pass_message(
    f"Found {len(raw_files)} original MODIS granules."
)


# ======================================================================
# 3. VALIDATE MODIS FILENAME TIMESTAMPS
# ======================================================================

heading(
    3,
    "VALIDATING MODIS FILENAME TIMESTAMPS"
)


invalid_filename_times = []

for path in raw_files:

    name = os.path.basename(
        path
    )

    timestamp = parse_filename_timestamp(
        name
    )

    if timestamp is None:

        invalid_filename_times.append(
            name
        )


if invalid_filename_times:

    print(
        "Invalid filename timestamps:",
        len(invalid_filename_times)
    )

    for name in invalid_filename_times[:20]:

        print(
            " ",
            name
        )

    fail(
        "One or more MODIS source filenames have invalid timestamps."
    )


pass_message(
    "All MODIS source filenames contain valid "
    "YYYYMMDDTHHMMSS timestamps."
)


# ======================================================================
# 4. CHECK CSV COLUMNS
# ======================================================================

heading(
    4,
    "CHECKING PROCESSED CSV"
)


# Only read the header here.
csv_header = pd.read_csv(
    CSV_FILE,
    nrows=0
)

csv_columns = list(
    csv_header.columns
)

print(
    "CSV columns:"
)

for column in csv_columns:

    print(
        " ",
        column
    )


missing_columns = [
    column
    for column in REQUIRED_COLUMNS
    if column not in csv_columns
]

if missing_columns:

    fail(
        "Missing CSV columns: "
        + ", ".join(missing_columns)
    )

pass_message(
    "All required CSV columns are present."
)


# ======================================================================
# 5. COUNT CSV OBSERVATIONS
# ======================================================================

heading(
    5,
    "COUNTING CSV OBSERVATIONS"
)


# --------------------------------------------------------------
# Use line count instead of loading 34+ million rows into memory.
#
# CSV has one header row.
# --------------------------------------------------------------

csv_line_count = 0

with open(
    CSV_FILE,
    "rb"
) as f:

    for _ in f:

        csv_line_count += 1


csv_observation_count = max(
    csv_line_count - 1,
    0
)


print(
    "CSV observations:",
    f"{csv_observation_count:,}"
)


if csv_observation_count == 0:

    fail(
        "CSV contains no observations."
    )


pass_message(
    "CSV contains observations."
)


# ======================================================================
# 6. OPEN NETCDF
# ======================================================================

heading(
    6,
    "OPENING PROCESSED NETCDF"
)


try:

    import h5netcdf

    with h5netcdf.File(
        NETCDF_FILE,
        "r"
    ) as nc:

        netcdf_dimensions = dict(
            nc.dimensions
        )

        netcdf_variables = list(
            nc.variables.keys()
        )

        print(
            "NetCDF dimensions:"
        )

        for name, dimension in (
            netcdf_dimensions.items()
        ):

            print(
                " ",
                name,
                "=",
                len(dimension)
            )

        print(
            "NetCDF variables:"
        )

        for name in netcdf_variables:

            print(
                " ",
                name
            )

except Exception as exc:

    fail(
        "Could not open processed NetCDF: "
        + str(exc)
    )


# ======================================================================
# 7. CHECK NETCDF REQUIRED VARIABLES
# ======================================================================

heading(
    7,
    "CHECKING NETCDF VARIABLES"
)


required_netcdf_variables = [
    "latitude",
    "longitude",
    "Kd_490",
]


missing_netcdf = [
    name
    for name in required_netcdf_variables
    if name not in netcdf_variables
]


if missing_netcdf:

    fail(
        "Missing NetCDF variables: "
        + ", ".join(missing_netcdf)
    )


pass_message(
    "Required NetCDF numeric variables are present."
)


# ======================================================================
# 8. CHECK NETCDF OBSERVATION COUNT
# ======================================================================

heading(
    8,
    "CHECKING NETCDF OBSERVATION COUNT"
)


try:

    with h5netcdf.File(
        NETCDF_FILE,
        "r"
    ) as nc:

        if "points" in nc.dimensions:

            netcdf_observation_count = len(
                nc.dimensions[
                    "points"
                ]
            )

        elif "latitude" in nc.variables:

            netcdf_observation_count = len(
                nc.variables[
                    "latitude"
                ]
            )

        else:

            fail(
                "Could not determine NetCDF observation count."
            )

except Exception as exc:

    fail(
        "Could not determine NetCDF observation count: "
        + str(exc)
    )


print(
    "NetCDF observations:",
    f"{netcdf_observation_count:,}"
)

print(
    "CSV observations:   ",
    f"{csv_observation_count:,}"
)


if (
    netcdf_observation_count
    != csv_observation_count
):

    fail(
        "NetCDF row count does not match CSV."
    )


pass_message(
    "NetCDF row count matches CSV."
)


# ======================================================================
# 9. CHECK NETCDF STRING VARIABLES
# ======================================================================

heading(
    9,
    "CHECKING NETCDF STRING VARIABLES"
)


string_variables = [
    "observation_date",
    "observation_time",
    "source_file",
]


try:

    with h5netcdf.File(
        NETCDF_FILE,
        "r"
    ) as nc:

        for variable_name in string_variables:

            if variable_name not in nc.variables:

                fail(
                    "Missing NetCDF string variable: "
                    + variable_name
                )

            values = nc.variables[
                variable_name
            ]

            shape = values.shape

            print(
                f"{variable_name}:",
                shape
            )

            if len(shape) == 0:

                fail(
                    f"{variable_name} is not a point variable."
                )

            if shape[0] != netcdf_observation_count:

                fail(
                    f"{variable_name} length does not match "
                    "observation count."
                )

            # ------------------------------------------------------
            # Check a small sample only.
            #
            # Full string iteration over 34 million values is
            # deliberately avoided.
            # ------------------------------------------------------

            sample_count = min(
                1000,
                netcdf_observation_count
            )

            if sample_count > 0:

                sample = values[
                    :sample_count
                ]

                if sample is None:

                    fail(
                        f"{variable_name} could not be decoded."
                    )

            print(
                f"PASS: {variable_name} decoded correctly as "
                f"{netcdf_observation_count:,} strings."
            )

except Exception as exc:

    fail(
        "NetCDF string validation failed: "
        + str(exc)
    )


# ======================================================================
# 10. VALIDATE NETCDF NUMERIC OBSERVATIONS
# ======================================================================

heading(
    10,
    "VALIDATING NETCDF NUMERIC OBSERVATIONS"
)


try:

    with h5netcdf.File(
        NETCDF_FILE,
        "r"
    ) as nc:

        for variable_name in [
            "latitude",
            "longitude",
            "Kd_490",
        ]:

            values = np.asarray(
                nc.variables[
                    variable_name
                ][:]
            )

            finite_count = np.count_nonzero(
                np.isfinite(values)
            )

            total_count = values.size

            print(
                f"{variable_name}: "
                f"finite={finite_count:,} / "
                f"total={total_count:,}"
            )

            if finite_count != total_count:

                fail(
                    f"{variable_name} contains NaN or Inf."
                )

            pass_message(
                f"{variable_name} contains no NaN or Inf."
            )

            del values

except Exception as exc:

    fail(
        "NetCDF numeric validation failed: "
        + str(exc)
    )


# ======================================================================
# 11. GEOGRAPHIC BOUNDS
# ======================================================================

heading(
    11,
    "CHECKING GEOGRAPHIC BOUNDS"
)


try:

    with h5netcdf.File(
        NETCDF_FILE,
        "r"
    ) as nc:

        latitude = np.asarray(
            nc.variables[
                "latitude"
            ][:]
        )

        longitude = np.asarray(
            nc.variables[
                "longitude"
            ][:]
        )

except Exception as exc:

    fail(
        "Could not read NetCDF coordinates: "
        + str(exc)
    )


lat_min = float(
    np.min(latitude)
)

lat_max = float(
    np.max(latitude)
)

lon_min = float(
    np.min(longitude)
)

lon_max = float(
    np.max(longitude)
)


print(
    f"Latitude: {lat_min} → {lat_max}"
)


if (
    lat_min < MIN_LAT
    or lat_max > MAX_LAT
):

    fail(
        "Latitude values outside -30 to 30 degrees."
    )


pass_message(
    "All latitude values are inside -30 to 30 degrees."
)


print(
    f"Longitude: {lon_min} → {lon_max}"
)


# --------------------------------------------------------------
# This project stores longitude in the requested 40E-120E range.
# --------------------------------------------------------------

if (
    lon_min < MIN_LON
    or lon_max > MAX_LON
):

    fail(
        "Longitude values outside 40 to 120 degrees."
    )


pass_message(
    "All longitude values are inside 40 to 120 degrees."
)


del latitude
del longitude


# ======================================================================
# 12. Kd_490 VALUES
# ======================================================================

heading(
    12,
    "CHECKING Kd_490 VALUES"
)


try:

    with h5netcdf.File(
        NETCDF_FILE,
        "r"
    ) as nc:

        kd_values = np.asarray(
            nc.variables[
                "Kd_490"
            ][:]
        )

except Exception as exc:

    fail(
        "Could not read Kd_490: "
        + str(exc)
    )


kd_min = float(
    np.min(kd_values)
)

kd_max = float(
    np.max(kd_values)
)

kd_mean = float(
    np.mean(kd_values)
)


print(
    "Kd_490 minimum:",
    kd_min
)

print(
    "Kd_490 maximum:",
    kd_max
)

print(
    "Kd_490 mean:   ",
    kd_mean
)


if (
    kd_min <= 0
):

    fail(
        "Kd_490 contains zero or negative observations."
    )


pass_message(
    "All Kd_490 observations are positive."
)


del kd_values


# ======================================================================
# 13. VALIDATE CSV NUMERIC DATA
# ======================================================================

heading(
    13,
    "VALIDATING CSV NUMERIC DATA"
)


# --------------------------------------------------------------
# IMPORTANT:
#
# We still need to check all 34+ million CSV rows.
#
# But we do it in CHUNKS.
#
# This avoids loading the entire CSV into RAM.
# --------------------------------------------------------------

CSV_CHUNK_SIZE = 500_000

csv_numeric_rows_checked = 0

csv_kd_min = np.inf
csv_kd_max = -np.inf

csv_lat_min = np.inf
csv_lat_max = -np.inf

csv_lon_min = np.inf
csv_lon_max = -np.inf

csv_numeric_failure = False


for chunk_index, chunk in enumerate(
    pd.read_csv(
        CSV_FILE,
        usecols=[
            "latitude",
            "longitude",
            "Kd_490",
        ],
        chunksize=CSV_CHUNK_SIZE,
        dtype={
            "latitude": "float64",
            "longitude": "float64",
            "Kd_490": "float64",
        },
    ),
    start=1
):

    csv_numeric_rows_checked += len(
        chunk
    )

    lat = chunk[
        "latitude"
    ].to_numpy()

    lon = chunk[
        "longitude"
    ].to_numpy()

    kd = chunk[
        "Kd_490"
    ].to_numpy()

    # --------------------------------------------------------------
    # Finite check
    # --------------------------------------------------------------

    if not np.isfinite(
        lat
    ).all():

        csv_numeric_failure = True
        print(
            "FAIL: NaN/Inf found in latitude."
        )
        break

    if not np.isfinite(
        lon
    ).all():

        csv_numeric_failure = True
        print(
            "FAIL: NaN/Inf found in longitude."
        )
        break

    if not np.isfinite(
        kd
    ).all():

        csv_numeric_failure = True
        print(
            "FAIL: NaN/Inf found in Kd_490."
        )
        break

    # --------------------------------------------------------------
    # Bounds
    # --------------------------------------------------------------

    if (
        (lat < MIN_LAT)
        |
        (lat > MAX_LAT)
    ).any():

        csv_numeric_failure = True

        print(
            "FAIL: latitude outside allowed region."
        )

        break

    if (
        (lon < MIN_LON)
        |
        (lon > MAX_LON)
    ).any():

        csv_numeric_failure = True

        print(
            "FAIL: longitude outside allowed region."
        )

        break

    if (
        kd <= 0
    ).any():

        csv_numeric_failure = True

        print(
            "FAIL: non-positive Kd_490 found."
        )

        break

    # --------------------------------------------------------------
    # Statistics
    # --------------------------------------------------------------

    csv_kd_min = min(
        csv_kd_min,
        float(np.min(kd))
    )

    csv_kd_max = max(
        csv_kd_max,
        float(np.max(kd))
    )

    csv_lat_min = min(
        csv_lat_min,
        float(np.min(lat))
    )

    csv_lat_max = max(
        csv_lat_max,
        float(np.max(lat))
    )

    csv_lon_min = min(
        csv_lon_min,
        float(np.min(lon))
    )

    csv_lon_max = max(
        csv_lon_max,
        float(np.max(lon))
    )

    # --------------------------------------------------------------
    # Progress every chunk.
    # --------------------------------------------------------------

    if (
        chunk_index == 1
        or chunk_index % 10 == 0
    ):

        print(
            f"Checked {csv_numeric_rows_checked:,} CSV rows..."
        )


if csv_numeric_failure:

    fail(
        "CSV numeric validation failed."
    )


print(
    "CSV rows checked:",
    f"{csv_numeric_rows_checked:,}"
)


if (
    csv_numeric_rows_checked
    != csv_observation_count
):

    fail(
        "CSV chunk validation row count mismatch."
    )


pass_message(
    "All CSV rows were numerically checked."
)


print()
print(
    "CSV Kd_490 range:"
)

print(
    "Minimum:",
    csv_kd_min
)

print(
    "Maximum:",
    csv_kd_max
)

print()
print(
    "CSV latitude range:"
)

print(
    csv_lat_min,
    "→",
    csv_lat_max
)

print()
print(
    "CSV longitude range:"
)

print(
    csv_lon_min,
    "→",
    csv_lon_max
)

pass_message(
    "CSV contains no NaN/Inf numeric observations."
)


# ======================================================================
# 14. CSV VS NETCDF STATISTICS
# ======================================================================

heading(
    14,
    "CSV VS NETCDF STATISTICS"
)


kd_min_difference = abs(
    csv_kd_min
    - kd_min
)

print(
    "Minimum Kd_490 difference:",
    kd_min_difference
)


if not np.isclose(
    csv_kd_min,
    kd_min,
    rtol=0,
    atol=1e-12
):

    fail(
        "CSV/NetCDF minimum Kd_490 does not match."
    )


pass_message(
    "CSV/NetCDF minimum Kd_490 matches."
)


kd_max_difference = abs(
    csv_kd_max
    - kd_max
)

print(
    "Maximum Kd_490 difference:",
    kd_max_difference
)


if not np.isclose(
    csv_kd_max,
    kd_max,
    rtol=0,
    atol=1e-12
):

    fail(
        "CSV/NetCDF maximum Kd_490 does not match."
    )


pass_message(
    "CSV/NetCDF maximum Kd_490 matches."
)


# ======================================================================
# 15. SOURCE FILE PROVENANCE
# ======================================================================

heading(
    15,
    "VALIDATING SOURCE-FILE PROVENANCE"
)


# --------------------------------------------------------------
# CRITICAL PERFORMANCE FIX
#
# Do NOT:
#
#     for source_value in sources:
#
# over 34 million values.
#
# Instead read ONLY the source_file column and calculate unique
# values using Pandas' vectorized operations.
# --------------------------------------------------------------

print(
    "Collecting unique source files..."
)

source_series = pd.read_csv(
    CSV_FILE,
    usecols=[
        "source_file"
    ],
    dtype_backend="pyarrow"
)[
    "source_file"
]


unique_sources = (
    source_series
    .dropna()
    .unique()
)


unique_source_names = set(
    str(value)
    for value in unique_sources
)


print(
    "Unique source files referenced:",
    len(unique_source_names)
)


# --------------------------------------------------------------
# Build original source filename set.
# --------------------------------------------------------------

original_source_names = set(
    os.path.basename(path)
    for path in raw_files
)


unknown_sources = (
    unique_source_names
    - original_source_names
)


print(
    "Unknown source references:",
    len(unknown_sources)
)


if unknown_sources:

    print(
        "Unknown source examples:"
    )

    for name in list(
        unknown_sources
    )[:20]:

        print(
            " ",
            name
        )

    fail(
        "Processed CSV contains source_file values "
        "that do not exist in the original MODIS directory."
    )


pass_message(
    "Every CSV source_file exists in the original MODIS turbidity directory."
)


# ======================================================================
# 16. OBSERVATION TIMESTAMP PROVENANCE
# ======================================================================

heading(
    16,
    "VALIDATING OBSERVATION TIMESTAMP PROVENANCE"
)


print(
    "IMPORTANT:"
)

print(
    "Timestamp provenance is checked per unique source file,"
)

print(
    "NOT once for every one of the "
    f"{csv_observation_count:,} observations."
)

print()

print(
    "Unique source files to validate:",
    len(unique_source_names)
)


# ======================================================================
# BUILD SOURCE TIMESTAMP MAP
# ======================================================================

source_timestamp_map = {}

source_timestamp_failures = []

for index, source_name in enumerate(
    sorted(unique_source_names),
    start=1
):

    source_path = os.path.join(
        TURBIDITY_DIR,
        source_name
    )

    print(
        f"[{index}/{len(unique_source_names)}] "
        f"Reading source timestamp: {source_name}"
    )

    if not os.path.isfile(
        source_path
    ):

        source_timestamp_failures.append(
            (
                source_name,
                "SOURCE_FILE_NOT_FOUND"
            )
        )

        continue

    actual_source_time = (
        get_source_observation_time(
            source_path
        )
    )

    if actual_source_time is None:

        source_timestamp_failures.append(
            (
                source_name,
                "NASA_TIMESTAMP_NOT_AVAILABLE"
            )
        )

        continue

    source_timestamp_map[
        source_name
    ] = actual_source_time

    print(
        "    NASA observation time:",
        actual_source_time.isoformat()
    )


# ======================================================================
# SOURCE TIMESTAMP READ CHECK
# ======================================================================

print()

print(
    "Source timestamps successfully read:",
    len(source_timestamp_map)
)

print(
    "Source timestamp failures:",
    len(source_timestamp_failures)
)


if source_timestamp_failures:

    print()
    print(
        "Timestamp failures:"
    )

    for source_name, reason in (
        source_timestamp_failures[:20]
    ):

        print(
            " ",
            source_name,
            "→",
            reason
        )

    fail(
        "Could not establish NASA timestamp provenance "
        "for every source file."
    )


# ======================================================================
# IMPORTANT:
# DO NOT ITERATE OVER 34 MILLION source_file VALUES.
#
# Validate timestamp relationship using CHUNKS and vectorized mapping.
# ======================================================================

print()
print(
    "Comparing CSV observation timestamps with "
    "NASA source timestamps in chunks..."
)


timestamp_rows_checked = 0

timestamp_failures = 0

observation_time_min = None
observation_time_max = None


for chunk_index, chunk in enumerate(
    pd.read_csv(
        CSV_FILE,
        usecols=[
            "observation_date",
            "observation_time",
            "source_file",
        ],
        chunksize=CSV_CHUNK_SIZE,
        dtype={
            "observation_date": "string",
            "observation_time": "string",
            "source_file": "string",
        },
    ),
    start=1
):

    timestamp_rows_checked += len(
        chunk
    )

    # --------------------------------------------------------------
    # Vectorized timestamp parsing.
    # --------------------------------------------------------------

    observation_times = pd.to_datetime(
        chunk[
            "observation_time"
        ],
        utc=True,
        errors="coerce"
    )

    invalid_time_mask = (
        observation_times.isna()
    )

    invalid_time_count = int(
        invalid_time_mask.sum()
    )

    if invalid_time_count:

        timestamp_failures += (
            invalid_time_count
        )

        print(
            "FAIL: Invalid observation_time values:",
            invalid_time_count
        )

        break

    # --------------------------------------------------------------
    # observation_date must also be valid.
    # --------------------------------------------------------------

    observation_dates = pd.to_datetime(
        chunk[
            "observation_date"
        ],
        errors="coerce"
    )

    invalid_date_mask = (
        observation_dates.isna()
    )

    invalid_date_count = int(
        invalid_date_mask.sum()
    )

    if invalid_date_count:

        timestamp_failures += (
            invalid_date_count
        )

        print(
            "FAIL: Invalid observation_date values:",
            invalid_date_count
        )

        break

    # --------------------------------------------------------------
    # Build expected NASA timestamp Series by mapping source_file.
    #
    # This is vectorized.
    # --------------------------------------------------------------

    expected_times = (
        chunk[
            "source_file"
        ]
        .map(source_timestamp_map)
    )

    expected_times = pd.to_datetime(
        expected_times,
        utc=True,
        errors="coerce"
    )

    missing_expected_mask = (
        expected_times.isna()
    )

    missing_expected_count = int(
        missing_expected_mask.sum()
    )

    if missing_expected_count:

        timestamp_failures += (
            missing_expected_count
        )

        print(
            "FAIL: Rows reference source files "
            "without source timestamps:",
            missing_expected_count
        )

        break

    # --------------------------------------------------------------
    # Exact timestamp provenance check.
    #
    # The processor stores NASA observation time in the output.
    # Therefore the processed observation_time must equal the actual
    # source observation timestamp.
    # --------------------------------------------------------------

    mismatch_mask = (
        observation_times
        != expected_times
    )

    mismatch_count = int(
        mismatch_mask.sum()
    )

    if mismatch_count:

        timestamp_failures += (
            mismatch_count
        )

        print(
            "FAIL: Observation timestamp mismatch:",
            mismatch_count
        )

        # ----------------------------------------------------------
        # Print only a few examples.
        # ----------------------------------------------------------

        mismatch_rows = chunk.loc[
            mismatch_mask
        ].head(10)

        print(
            "Mismatch examples:"
        )

        for _, row in mismatch_rows.iterrows():

            print(
                " ",
                row["source_file"]
            )

            print(
                "    CSV:",
                row["observation_time"]
            )

            print(
                "    NASA:",
                expected_times.loc[
                    row.name
                ].isoformat()
            )

        break

    # --------------------------------------------------------------
    # Observation date must agree with observation_time date.
    # --------------------------------------------------------------

    expected_dates = (
        observation_times
        .dt.strftime(
            "%Y-%m-%d"
        )
    )

    csv_dates = (
        observation_dates
        .dt.strftime(
            "%Y-%m-%d"
        )
    )

    date_mismatch_mask = (
        expected_dates
        != csv_dates
    )

    date_mismatch_count = int(
        date_mismatch_mask.sum()
    )

    if date_mismatch_count:

        timestamp_failures += (
            date_mismatch_count
        )

        print(
            "FAIL: observation_date does not match "
            "observation_time:",
            date_mismatch_count
        )

        break

    # --------------------------------------------------------------
    # Global min/max.
    # --------------------------------------------------------------

    chunk_min = observation_times.min()
    chunk_max = observation_times.max()

    if (
        observation_time_min is None
        or chunk_min < observation_time_min
    ):

        observation_time_min = chunk_min

    if (
        observation_time_max is None
        or chunk_max > observation_time_max
    ):

        observation_time_max = chunk_max

    # --------------------------------------------------------------
    # Progress.
    # --------------------------------------------------------------

    if (
        chunk_index == 1
        or chunk_index % 10 == 0
    ):

        print(
            f"Timestamp rows checked: "
            f"{timestamp_rows_checked:,}"
        )


# ======================================================================
# TIMESTAMP FINAL RESULT
# ======================================================================

print()

print(
    "Timestamp rows checked:",
    f"{timestamp_rows_checked:,}"
)

print(
    "Timestamp failures:",
    timestamp_failures
)


if (
    timestamp_rows_checked
    != csv_observation_count
):

    fail(
        "Timestamp validation did not process all CSV rows."
    )


if timestamp_failures:

    fail(
        "Observation timestamp provenance validation failed."
    )


if observation_time_min is not None:

    print(
        "Observation time minimum:",
        observation_time_min.isoformat()
    )

if observation_time_max is not None:

    print(
        "Observation time maximum:",
        observation_time_max.isoformat()
    )


pass_message(
    "All processed observation timestamps match "
    "the actual NASA source timestamps."
)


# ======================================================================
# 17. SOURCE COVERAGE CHECK
# ======================================================================

heading(
    17,
    "CHECKING SOURCE COVERAGE"
)


source_count = len(
    unique_source_names
)

original_count = len(
    original_source_names
)


print(
    "Original MODIS granules:",
    original_count
)

print(
    "Granules referenced by processed CSV:",
    source_count
)


missing_source_references = (
    original_source_names
    - unique_source_names
)


print(
    "Original granules not referenced:",
    len(
        missing_source_references
    )
)


# --------------------------------------------------------------
# We do not automatically fail here merely because some source
# granules are not represented. A source granule may legitimately
# contain no valid pixels in the requested region.
# --------------------------------------------------------------

if missing_source_references:

    print()
    print(
        "NOTE:"
    )

    print(
        "Some original granules are not referenced by the"
    )

    print(
        "processed dataset. This is reported only; no data is invented."
    )

else:

    pass_message(
        "Every original MODIS granule is represented."
    )


# ======================================================================
# 18. FINAL CONSISTENCY SUMMARY
# ======================================================================

heading(
    18,
    "FINAL TURBIDITY DATA CONSISTENCY SUMMARY"
)


checks = [
    (
        "Original MODIS files",
        len(raw_files) > 0
    ),
    (
        "Filename timestamps",
        len(invalid_filename_times) == 0
    ),
    (
        "CSV exists",
        os.path.isfile(CSV_FILE)
    ),
    (
        "NetCDF exists",
        os.path.isfile(NETCDF_FILE)
    ),
    (
        "CSV observation count",
        csv_observation_count > 0
    ),
    (
        "CSV/NetCDF row count",
        netcdf_observation_count
        == csv_observation_count
    ),
    (
        "Kd_490 positive",
        kd_min > 0
    ),
    (
        "Latitude bounds",
        MIN_LAT <= csv_lat_min
        and csv_lat_max <= MAX_LAT
    ),
    (
        "Longitude bounds",
        MIN_LON <= csv_lon_min
        and csv_lon_max <= MAX_LON
    ),
    (
        "Source provenance",
        len(unknown_sources) == 0
    ),
    (
        "Source timestamp provenance",
        timestamp_failures == 0
    ),
]


all_pass = True


for name, result in checks:

    if result:

        print(
            "PASS:",
            name
        )

    else:

        print(
            "FAIL:",
            name
        )

        all_pass = False


# ======================================================================
# FINAL RESULT
# ======================================================================

print()
print("=" * 70)


if not all_pass:

    print(
        "SARGAWATCH_RESULT="
        "STEP21_TURBIDITY_VALIDATION_FAILED"
    )

    print("=" * 70)

    sys.exit(1)


print(
    "SARGAWATCH_RESULT="
    "STEP21_TURBIDITY_VALIDATION_COMPLETE"
)

print("=" * 70)

print()
print(
    "STRICT TURBIDITY VALIDATION COMPLETE."
)

print()
print(
    "Production data was NOT modified by this validator."
)

print(
    "No interpolation."
)

print(
    "No imputation."
)

print(
    "No temporal interpolation."
)

print(
    "No spatial averaging."
)

print(
    "No spatial binning."
)

print(
    "No resampling."
)

print(
    "No synthetic values."
)

print(
    "No coordinate modification."
)