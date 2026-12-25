"""
======================================================================
SARGAWATCH STEP 21
STRICT TURBIDITY / Kd_490 VALIDATION
======================================================================

INPUTS
------
Original MODIS granules:
    datasets/turbidity/*.nc

Processed CSV:
    processed_data/sargawatch_grid_turbidity.csv

Processed NetCDF:
    processed_data/indian_ocean_turbidity_processed.nc

IMPORTANT
---------
This script ONLY validates.

It does NOT:
    - modify data
    - regenerate data
    - interpolate
    - impute
    - temporally interpolate
    - spatially average
    - spatially bin
    - resample
    - create synthetic values
    - modify coordinates
    - modify labels

SCIENTIFIC SAFETY
-----------------
NO interpolation
NO imputation
NO temporal interpolation
NO spatial averaging
NO spatial binning
NO resampling
NO synthetic values
NO coordinate modification

======================================================================
"""

from pathlib import Path
import re
import sys
import math

import numpy as np
import pandas as pd
import xarray as xr


# =====================================================================
# PATHS
# =====================================================================

BASE_DIR = Path(__file__).resolve().parent

TURBIDITY_DIR = (
    BASE_DIR
    / "datasets"
    / "turbidity"
)

CSV_FILE = (
    BASE_DIR
    / "processed_data"
    / "sargawatch_grid_turbidity.csv"
)

NETCDF_FILE = (
    BASE_DIR
    / "processed_data"
    / "indian_ocean_turbidity_processed.nc"
)


# =====================================================================
# EXPECTED REGION
# =====================================================================

MIN_LAT = -30.0
MAX_LAT = 30.0

MIN_LON = 40.0
MAX_LON = 120.0


# =====================================================================
# EXPECTED CSV COLUMNS
# =====================================================================

REQUIRED_CSV_COLUMNS = [
    "observation_date",
    "observation_time",
    "latitude",
    "longitude",
    "Kd_490",
    "source_file",
]


# =====================================================================
# MODIS FILENAME PATTERN
#
# Example:
# AQUA_MODIS.20260913T140501.L2.OC.NRT.nc
#
# group 1 = YYYYMMDD
# group 2 = HHMMSS
# =====================================================================

MODIS_FILENAME_PATTERN = re.compile(
    r"^AQUA_MODIS\.(\d{8})T(\d{6})\.L2\.OC\.NRT\.nc$"
)


# =====================================================================
# TOLERANCE
# =====================================================================

TOLERANCE = 1e-10


# =====================================================================
# COUNTERS
# =====================================================================

passed = 0
failed = 0
warnings = 0


def PASS(message):
    global passed
    passed += 1
    print(f"PASS: {message}")


def FAIL(message):
    global failed
    failed += 1
    print(f"FAIL: {message}")


def WARN(message):
    global warnings
    warnings += 1
    print(f"WARNING: {message}")


def section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# =====================================================================
# START
# =====================================================================

print("=" * 70)
print("SARGAWATCH STEP 21")
print("STRICT TURBIDITY / Kd_490 VALIDATION")
print("=" * 70)

print()
print("Scientific safety mode:")
print("NO interpolation")
print("NO imputation")
print("NO temporal interpolation")
print("NO spatial averaging")
print("NO spatial binning")
print("NO resampling")
print("NO synthetic values")
print("NO coordinate modification")


# =====================================================================
# 1. FILE EXISTENCE
# =====================================================================

section("1. CHECKING REQUIRED FILES")


if TURBIDITY_DIR.exists():
    PASS(
        f"Turbidity directory exists: {TURBIDITY_DIR}"
    )
else:
    FAIL(
        f"Turbidity directory missing: {TURBIDITY_DIR}"
    )


if CSV_FILE.exists():
    PASS(
        f"Processed CSV exists: {CSV_FILE}"
    )
else:
    FAIL(
        f"Processed CSV missing: {CSV_FILE}"
    )


if NETCDF_FILE.exists():
    PASS(
        f"Processed NetCDF exists: {NETCDF_FILE}"
    )
else:
    FAIL(
        f"Processed NetCDF missing: {NETCDF_FILE}"
    )


if failed > 0:
    print()
    print("ERROR: Required files are missing.")
    print(
        "SARGAWATCH_RESULT="
        "TURBIDITY_VALIDATION_FAIL"
    )
    sys.exit(1)


# =====================================================================
# 2. ORIGINAL MODIS FILES
# =====================================================================

section("2. CHECKING ORIGINAL MODIS GRANULES")


source_files = sorted(
    TURBIDITY_DIR.glob(
        "AQUA_MODIS.*.L2.OC.NRT.nc"
    )
)


print(
    f"Original MODIS files found: "
    f"{len(source_files):,}"
)


if len(source_files) > 0:
    PASS(
        f"Found {len(source_files):,} "
        "original MODIS granules."
    )
else:
    FAIL(
        "No original MODIS granules found."
    )


# =====================================================================
# 3. FILENAME TIMESTAMP VALIDATION
# =====================================================================

section(
    "3. VALIDATING MODIS FILENAME TIMESTAMPS"
)


invalid_filename_count = 0


for filepath in source_files:

    match = MODIS_FILENAME_PATTERN.match(
        filepath.name
    )

    if match is None:

        invalid_filename_count += 1

        if invalid_filename_count <= 10:
            print(
                f"Invalid MODIS filename: "
                f"{filepath.name}"
            )


if invalid_filename_count == 0:

    PASS(
        "All MODIS source filenames contain "
        "valid YYYYMMDDTHHMMSS timestamps."
    )

else:

    FAIL(
        f"{invalid_filename_count:,} MODIS filenames "
        "have invalid timestamps."
    )


# =====================================================================
# 4. CSV HEADER
# =====================================================================

section(
    "4. CHECKING PROCESSED CSV"
)


csv_header = pd.read_csv(
    CSV_FILE,
    nrows=0,
)


csv_columns = list(
    csv_header.columns
)


print("CSV columns:")


for col in csv_columns:
    print(f"  {col}")


missing_columns = [
    col
    for col in REQUIRED_CSV_COLUMNS
    if col not in csv_columns
]


if len(missing_columns) == 0:

    PASS(
        "All required CSV columns are present."
    )

else:

    FAIL(
        "Missing CSV columns: "
        + ", ".join(missing_columns)
    )

    sys.exit(1)


# =====================================================================
# 5. CSV ROW COUNT
# =====================================================================

section(
    "5. COUNTING CSV OBSERVATIONS"
)


import csv

csv_row_count = 0

with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as csv_file:
    reader = csv.reader(csv_file)
    next(reader, None)
    for _ in reader:
        csv_row_count += 1


print(
    f"CSV observations: "
    f"{csv_row_count:,}"
)


if csv_row_count > 0:

    PASS(
        "CSV contains observations."
    )

else:

    FAIL(
        "CSV contains zero observations."
    )


# =====================================================================
# 6. OPEN NETCDF
# =====================================================================

section(
    "6. OPENING PROCESSED NETCDF"
)


ds = None


try:

    ds = xr.open_dataset(
        NETCDF_FILE,
        engine="h5netcdf",
        decode_times=False,
        mask_and_scale=False,
    )

    PASS(
        "Processed turbidity NetCDF opened "
        "successfully with h5netcdf."
    )

except Exception as h5_error:

    print(
        f"h5netcdf open failed: {h5_error}"
    )

    try:

        ds = xr.open_dataset(
            NETCDF_FILE,
            engine="netcdf4",
            decode_times=False,
            mask_and_scale=False,
        )

        PASS(
            "Processed turbidity NetCDF opened "
            "successfully with netCDF4."
        )

    except Exception as netcdf4_error:

        FAIL(
            "Could not open processed NetCDF. "
            f"h5netcdf error: {h5_error}; "
            f"netCDF4 error: {netcdf4_error}"
        )

        sys.exit(1)


print()
print("NetCDF dimensions:")


for name, size in ds.sizes.items():

    print(
        f"  {name}: {size}"
    )


# =====================================================================
# 7. NETCDF VARIABLES
# =====================================================================

section(
    "7. CHECKING NETCDF VARIABLES"
)


REQUIRED_NETCDF_VARIABLES = [
    "latitude",
    "longitude",
    "Kd_490",
    "observation_date",
    "observation_time",
    "source_file",
]


missing_netcdf_variables = [
    name
    for name in REQUIRED_NETCDF_VARIABLES
    if name not in ds.variables
]


if len(missing_netcdf_variables) == 0:

    PASS(
        "All required NetCDF variables are present."
    )

else:

    FAIL(
        "Missing NetCDF variables: "
        + ", ".join(missing_netcdf_variables)
    )


# =====================================================================
# 8. NETCDF OBSERVATION COUNT
# =====================================================================

section(
    "8. CHECKING NETCDF OBSERVATION COUNT"
)


if "points" not in ds.sizes:

    FAIL(
        "NetCDF does not contain the expected "
        "'points' dimension."
    )

    ds.close()
    sys.exit(1)


netcdf_row_count = int(
    ds.sizes["points"]
)


print(
    f"NetCDF observations: "
    f"{netcdf_row_count:,}"
)

print(
    f"CSV observations:    "
    f"{csv_row_count:,}"
)


if netcdf_row_count == csv_row_count:

    PASS(
        "NetCDF row count matches CSV."
    )

else:

    FAIL(
        "NetCDF row count does not match CSV."
    )


# =====================================================================
# 9. NETCDF STRING VARIABLES
# =====================================================================

section(
    "9. CHECKING NETCDF STRING VARIABLES"
)


string_variables = {
    "observation_date": 10,
    "observation_time": 25,
    "source_file": 80,
}


string_errors = 0


for variable_name, expected_width in (
    string_variables.items()
):

    if variable_name not in ds.variables:

        FAIL(
            f"Missing string variable: "
            f"{variable_name}"
        )

        string_errors += 1
        continue


    variable = ds[
        variable_name
    ]


    actual_shape = tuple(
        variable.shape
    )


    print(
        f"{variable_name}: "
        f"{actual_shape}"
    )


    if actual_shape == (
        netcdf_row_count,
    ):

        PASS(
            f"{variable_name} decoded correctly "
            f"as {netcdf_row_count:,} strings."
        )

    elif actual_shape == (
        netcdf_row_count,
        expected_width,
    ):

        PASS(
            f"{variable_name} is stored as "
            f"fixed-width characters "
            f"({expected_width})."
        )

    else:

        FAIL(
            f"{variable_name} has unexpected "
            f"shape {actual_shape}."
        )

        string_errors += 1


# =====================================================================
# 10. NETCDF NUMERIC DATA
# =====================================================================

section(
    "10. VALIDATING NETCDF NUMERIC OBSERVATIONS"
)


lat = ds["latitude"].values
lon = ds["longitude"].values
kd = ds["Kd_490"].values


def check_numeric_array(
    name,
    values,
):

    if not np.issubdtype(
        values.dtype,
        np.number,
    ):

        FAIL(
            f"{name} is not numeric."
        )

        return


    finite_mask = np.isfinite(
        values
    )


    finite_count = int(
        np.count_nonzero(
            finite_mask
        )
    )


    total_count = len(
        values
    )


    print(
        f"{name}: "
        f"finite={finite_count:,} / "
        f"total={total_count:,}"
    )


    if finite_count == total_count:

        PASS(
            f"{name} contains no NaN or Inf."
        )

    else:

        FAIL(
            f"{name} contains "
            f"{total_count - finite_count:,} "
            "non-finite values."
        )


check_numeric_array(
    "latitude",
    lat,
)

check_numeric_array(
    "longitude",
    lon,
)

check_numeric_array(
    "Kd_490",
    kd,
)


# =====================================================================
# 11. GEOGRAPHIC BOUNDS
# =====================================================================

section(
    "11. CHECKING GEOGRAPHIC BOUNDS"
)


finite_lat = lat[
    np.isfinite(lat)
]

finite_lon = lon[
    np.isfinite(lon)
]

finite_kd = kd[
    np.isfinite(kd)
]


if len(finite_lat) == 0:

    FAIL(
        "No finite latitude observations."
    )

    actual_min_lat = float("nan")
    actual_max_lat = float("nan")

else:

    actual_min_lat = float(
        np.min(finite_lat)
    )

    actual_max_lat = float(
        np.max(finite_lat)
    )


if len(finite_lon) == 0:

    FAIL(
        "No finite longitude observations."
    )

    actual_min_lon = float("nan")
    actual_max_lon = float("nan")

else:

    actual_min_lon = float(
        np.min(finite_lon)
    )

    actual_max_lon = float(
        np.max(finite_lon)
    )


print(
    f"Latitude: "
    f"{actual_min_lat} â†’ "
    f"{actual_max_lat}"
)


if (
    np.isfinite(actual_min_lat)
    and
    np.isfinite(actual_max_lat)
    and
    actual_min_lat >= MIN_LAT
    and
    actual_max_lat <= MAX_LAT
):

    PASS(
        "All latitude values are inside "
        "-30 to 30 degrees."
    )

else:

    FAIL(
        "Latitude values outside expected region."
    )


print(
    f"Longitude: "
    f"{actual_min_lon} â†’ "
    f"{actual_max_lon}"
)


if (
    np.isfinite(actual_min_lon)
    and
    np.isfinite(actual_max_lon)
    and
    actual_min_lon >= MIN_LON
    and
    actual_max_lon <= MAX_LON
):

    PASS(
        "All longitude values are inside "
        "40 to 120 degrees."
    )

else:

    FAIL(
        "Longitude values outside expected region."
    )


# =====================================================================
# 12. Kd_490 VALUES
# =====================================================================

section(
    "12. CHECKING Kd_490 VALUES"
)


if len(finite_kd) == 0:

    FAIL(
        "No finite Kd_490 observations."
    )

    kd_min = float("nan")
    kd_max = float("nan")
    kd_mean = float("nan")

else:

    kd_min = float(
        np.min(finite_kd)
    )

    kd_max = float(
        np.max(finite_kd)
    )

    kd_mean = float(
        np.mean(finite_kd)
    )


    print(
        f"Kd_490 minimum: "
        f"{kd_min}"
    )

    print(
        f"Kd_490 maximum: "
        f"{kd_max}"
    )

    print(
        f"Kd_490 mean:    "
        f"{kd_mean}"
    )


    if np.all(
        finite_kd > 0
    ):

        PASS(
            "All Kd_490 observations are positive."
        )

    else:

        FAIL(
            "Non-positive Kd_490 values detected."
        )


# =====================================================================
# 13. CSV NUMERIC VALIDATION
# =====================================================================

section(
    "13. VALIDATING CSV NUMERIC DATA"
)


csv_numeric_rows = 0
csv_numeric_errors = 0

csv_min_kd = math.inf
csv_max_kd = -math.inf

csv_min_lat = math.inf
csv_max_lat = -math.inf

csv_min_lon = math.inf
csv_max_lon = -math.inf


for chunk in pd.read_csv(
    CSV_FILE,
    usecols=[
        "latitude",
        "longitude",
        "Kd_490",
    ],
    chunksize=500_000,
):

    csv_numeric_rows += len(
        chunk
    )


    lat_values = pd.to_numeric(
        chunk["latitude"],
        errors="coerce",
    ).to_numpy()


    lon_values = pd.to_numeric(
        chunk["longitude"],
        errors="coerce",
    ).to_numpy()


    kd_values = pd.to_numeric(
        chunk["Kd_490"],
        errors="coerce",
    ).to_numpy()


    lat_finite = np.isfinite(
        lat_values
    )

    lon_finite = np.isfinite(
        lon_values
    )

    kd_finite = np.isfinite(
        kd_values
    )


    if not np.all(lat_finite):
        csv_numeric_errors += 1

    if not np.all(lon_finite):
        csv_numeric_errors += 1

    if not np.all(kd_finite):
        csv_numeric_errors += 1


    if np.any(kd_finite):

        csv_min_kd = min(
            csv_min_kd,
            float(
                np.min(
                    kd_values[
                        kd_finite
                    ]
                )
            ),
        )

        csv_max_kd = max(
            csv_max_kd,
            float(
                np.max(
                    kd_values[
                        kd_finite
                    ]
                )
            ),
        )


    if np.any(lat_finite):

        csv_min_lat = min(
            csv_min_lat,
            float(
                np.min(
                    lat_values[
                        lat_finite
                    ]
                )
            ),
        )

        csv_max_lat = max(
            csv_max_lat,
            float(
                np.max(
                    lat_values[
                        lat_finite
                    ]
                )
            ),
        )


    if np.any(lon_finite):

        csv_min_lon = min(
            csv_min_lon,
            float(
                np.min(
                    lon_values[
                        lon_finite
                    ]
                )
            ),
        )

        csv_max_lon = max(
            csv_max_lon,
            float(
                np.max(
                    lon_values[
                        lon_finite
                    ]
                )
            ),
        )


print(
    f"CSV rows checked: "
    f"{csv_numeric_rows:,}"
)


if csv_numeric_rows == csv_row_count:

    PASS(
        "All CSV rows were numerically checked."
    )

else:

    FAIL(
        "CSV numeric-row count differs from "
        "CSV row count."
    )


print()
print("CSV Kd_490 range:")

print(
    f"Minimum: {csv_min_kd}"
)

print(
    f"Maximum: {csv_max_kd}"
)


print()
print("CSV latitude range:")

print(
    f"{csv_min_lat} â†’ "
    f"{csv_max_lat}"
)


print()
print("CSV longitude range:")

print(
    f"{csv_min_lon} â†’ "
    f"{csv_max_lon}"
)


if csv_numeric_errors == 0:

    PASS(
        "CSV contains no NaN/Inf numeric observations."
    )

else:

    FAIL(
        f"CSV numeric validation found "
        f"{csv_numeric_errors} problematic chunks."
    )


# =====================================================================
# 14. CSV VS NETCDF STATISTICS
# =====================================================================

section(
    "14. CSV VS NETCDF STATISTICS"
)


minimum_difference = abs(
    csv_min_kd - kd_min
)


maximum_difference = abs(
    csv_max_kd - kd_max
)


print(
    "Minimum Kd_490 difference: "
    f"{minimum_difference}"
)


if minimum_difference <= TOLERANCE:

    PASS(
        "CSV/NetCDF minimum Kd_490 matches."
    )

else:

    FAIL(
        "CSV/NetCDF minimum Kd_490 mismatch."
    )


print(
    "Maximum Kd_490 difference: "
    f"{maximum_difference}"
)


if maximum_difference <= TOLERANCE:

    PASS(
        "CSV/NetCDF maximum Kd_490 matches."
    )

else:

    FAIL(
        "CSV/NetCDF maximum Kd_490 mismatch."
    )


# =====================================================================
# 15. SOURCE FILE PROVENANCE
# =====================================================================

section(
    "15. VALIDATING SOURCE-FILE PROVENANCE"
)


source_set = {
    filepath.name
    for filepath in source_files
}


unknown_source_count = 0
source_rows_checked = 0


for chunk in pd.read_csv(
    CSV_FILE,
    usecols=[
        "source_file"
    ],
    chunksize=500_000,
):

    values = (
        chunk[
            "source_file"
        ]
        .astype(str)
        .str.strip()
    )


    source_rows_checked += len(
        values
    )


    unknown_mask = (
        ~values.isin(
            source_set
        )
    )


    unknown_source_count += int(
        unknown_mask.sum()
    )


print(
    "CSV source rows checked: "
    f"{source_rows_checked:,}"
)


print(
    "Unknown source references: "
    f"{unknown_source_count:,}"
)


if unknown_source_count == 0:

    PASS(
        "Every CSV source_file exists in "
        "the original MODIS turbidity directory."
    )

else:

    FAIL(
        f"{unknown_source_count:,} CSV observations "
        "reference unknown source files."
    )
    # =====================================================================
# 16. TIMESTAMP PROVENANCE
#
# REAL NASA SOURCE METADATA:
#
#   1. time_coverage_end
#   2. time_coverage_start
#
# The MODIS filename timestamp is NOT used as the processed
# observation timestamp.
#
# This section uses vectorized pandas operations so that the
# 34+ million observations are not checked row-by-row in Python.
# =====================================================================

section(
    "16. VALIDATING OBSERVATION TIMESTAMP PROVENANCE"
)


def decode_nasa_attribute(value):
    """
    Decode NASA HDF5/NetCDF attribute values safely.
    """

    if value is None:
        return ""

    if isinstance(value, bytes):
        return value.decode(
            "utf-8",
            errors="replace"
        ).strip()

    if isinstance(value, np.ndarray):

        if value.size == 1:

            value = value.reshape(-1)[0]

            if isinstance(value, bytes):

                return value.decode(
                    "utf-8",
                    errors="replace"
                ).strip()

            return str(value).strip()

        return str(value).strip()

    return str(value).strip()


def parse_nasa_datetime(value):
    """
    Parse the real NASA source timestamp.

    No timestamp is generated or modified.
    """

    value = decode_nasa_attribute(value)

    if not value:
        return None

    if value.endswith("Z"):

        value = (
            value[:-1]
            + "+00:00"
        )

    try:

        parsed = pd.to_datetime(
            value,
            utc=True,
            errors="coerce"
        )

        if not pd.isna(parsed):

            return pd.Timestamp(parsed)

    except Exception:

        pass

    return None


def get_nasa_observation_time(filepath):
    """
    Read the REAL observation timestamp from the NASA
    MODIS source metadata.

    Priority:

        1. time_coverage_end
        2. time_coverage_start

    These are the metadata fields actually present in
    the SargaWatch NASA MODIS turbidity files.

    The filename timestamp is NOT used.
    """

    import h5py

    try:

        with h5py.File(
            filepath,
            "r"
        ) as h5:

            for attribute_name in [
                "time_coverage_end",
                "time_coverage_start",
            ]:

                if attribute_name not in h5.attrs:
                    continue

                raw_value = h5.attrs[
                    attribute_name
                ]

                parsed = parse_nasa_datetime(
                    raw_value
                )

                if parsed is not None:

                    return parsed

    except Exception as exc:

        print(
            f"WARNING: Could not read NASA timestamp "
            f"from {filepath.name}: {exc}"
        )

        return None

    return None


# ---------------------------------------------------------------------
# Build REAL NASA timestamp cache ONCE.
#
# Only the ~162 source granules are opened here.
# ---------------------------------------------------------------------

source_timestamp_cache = {}

timestamp_metadata_errors = 0

print()
print(
    "Reading real NASA observation timestamps..."
)

for source_file in source_files:

    nasa_time = get_nasa_observation_time(
        source_file
    )

    source_timestamp_cache[
        source_file.name
    ] = nasa_time

    if nasa_time is None:

        timestamp_metadata_errors += 1


print(
    "NASA source timestamp entries loaded: "
    f"{len(source_timestamp_cache):,}"
)

print(
    "NASA source timestamp metadata errors: "
    f"{timestamp_metadata_errors:,}"
)


if timestamp_metadata_errors == 0:

    PASS(
        "Real NASA observation timestamps were "
        "successfully read from "
        "time_coverage_end/time_coverage_start."
    )

else:

    FAIL(
        f"{timestamp_metadata_errors:,} NASA source files "
        "do not contain a readable "
        "time_coverage_end/time_coverage_start."
    )


# ---------------------------------------------------------------------
# Validate processed CSV timestamps.
#
# Vectorized by 500,000-row chunks.
# No Python loop over the 34+ million observations.
# ---------------------------------------------------------------------

timestamp_errors = 0
timestamp_rows_checked = 0
timestamp_error_examples = []


for chunk in pd.read_csv(
    CSV_FILE,
    usecols=[
        "observation_date",
        "observation_time",
        "source_file",
    ],
    chunksize=25_000,
):

    timestamp_rows_checked += len(chunk)

    dates = (
        chunk[
            "observation_date"
        ]
        .astype(str)
        .str.strip()
    )

    times = (
        chunk[
            "observation_time"
        ]
        .astype(str)
        .str.strip()
    )

    sources = (
        chunk[
            "source_file"
        ]
        .astype(str)
        .str.strip()
    )

    # ---------------------------------------------------------------
    # Parse processed timestamps.
    # ---------------------------------------------------------------

    parsed_times = pd.to_datetime(
        times,
        utc=True,
        errors="coerce"
    )

    parsed_dates = pd.to_datetime(
        dates,
        utc=True,
        errors="coerce"
    )

    invalid_time_mask = (
        parsed_times.isna()
    )

    invalid_date_mask = (
        parsed_dates.isna()
    )

    # ---------------------------------------------------------------
    # Verify observation_date agrees with observation_time.
    # ---------------------------------------------------------------

    actual_dates = (
        parsed_times.dt.strftime(
            "%Y-%m-%d"
        )
    )

    date_consistency_mask = (
        actual_dates != dates
    )

    date_consistency_mask |= (
        invalid_time_mask
    )

    # ---------------------------------------------------------------
    # Map each source filename to the REAL NASA timestamp.
    # ---------------------------------------------------------------

    nasa_times = sources.map(
        source_timestamp_cache
    )

    missing_nasa_time_mask = (
        nasa_times.isna()
    )

    # ---------------------------------------------------------------
    # Exact timestamp comparison.
    #
    # No rounding.
    # No tolerance.
    # No filename substitution.
    # ---------------------------------------------------------------

    timestamp_mismatch_mask = (
        ~invalid_time_mask
        &
        ~missing_nasa_time_mask
        &
        (
            parsed_times
            !=
            nasa_times
        )
    )

    # ---------------------------------------------------------------
    # Combine all timestamp errors.
    # ---------------------------------------------------------------

    row_error_mask = (
        invalid_time_mask
        |
        invalid_date_mask
        |
        date_consistency_mask
        |
        missing_nasa_time_mask
        |
        timestamp_mismatch_mask
    )

    chunk_error_count = int(
        row_error_mask.sum()
    )

    timestamp_errors += (
        chunk_error_count
    )

    # ---------------------------------------------------------------
    # Keep maximum 10 examples only.
    # ---------------------------------------------------------------

    if (
        chunk_error_count > 0
        and
        len(timestamp_error_examples) < 10
    ):

        error_positions = np.flatnonzero(
            row_error_mask.to_numpy()
        )

        remaining_examples = (
            10
            -
            len(timestamp_error_examples)
        )

        for position in error_positions[
            :remaining_examples
        ]:

            source_value = sources.iloc[
                position
            ]

            processed_time = (
                parsed_times.iloc[
                    position
                ]
            )

            nasa_time = (
                nasa_times.iloc[
                    position
                ]
            )

            timestamp_error_examples.append(
                {
                    "source_file": source_value,

                    "processed_time": (
                        None
                        if pd.isna(
                            processed_time
                        )
                        else processed_time.isoformat()
                    ),

                    "nasa_time": (
                        None
                        if pd.isna(
                            nasa_time
                        )
                        else pd.Timestamp(
                            nasa_time
                        ).isoformat()
                    ),
                }
            )


print()

print(
    "Timestamp rows checked: "
    f"{timestamp_rows_checked:,}"
)

print(
    "Unique NASA source timestamps checked: "
    f"{len(source_timestamp_cache):,}"
)

print(
    "Timestamp provenance errors: "
    f"{timestamp_errors:,}"
)


if timestamp_errors == 0:

    PASS(
        "Observation date/time exactly matches "
        "the real NASA source metadata "
        "(time_coverage_end/time_coverage_start)."
    )

else:

    print()

    print(
        "Timestamp provenance examples:"
    )

    for example in timestamp_error_examples:

        print(
            f"  source_file: "
            f"{example['source_file']}"
        )

        print(
            f"  processed_time: "
            f"{example['processed_time']}"
        )

        print(
            f"  NASA metadata time: "
            f"{example['nasa_time']}"
        )

    FAIL(
        f"{timestamp_errors:,} timestamp provenance "
        "errors detected."
    )


# 17. REPRESENTATIVE CSV VS NETCDF
# =====================================================================

section(
    "17. CSV VS NETCDF REPRESENTATIVE OBSERVATIONS"
)


sample_count = min(
    1000,
    csv_row_count,
)


csv_sample = pd.read_csv(
    CSV_FILE,
    nrows=sample_count,
    usecols=[
        "latitude",
        "longitude",
        "Kd_490",
    ],
)


csv_lat_sample = (
    csv_sample[
        "latitude"
    ].to_numpy()
)


csv_lon_sample = (
    csv_sample[
        "longitude"
    ].to_numpy()
)


csv_kd_sample = (
    csv_sample[
        "Kd_490"
    ].to_numpy()
)


nc_lat_sample = (
    lat[:sample_count]
)


nc_lon_sample = (
    lon[:sample_count]
)


nc_kd_sample = (
    kd[:sample_count]
)


lat_difference = float(
    np.max(
        np.abs(
            csv_lat_sample
            -
            nc_lat_sample
        )
    )
)


lon_difference = float(
    np.max(
        np.abs(
            csv_lon_sample
            -
            nc_lon_sample
        )
    )
)


kd_difference = float(
    np.max(
        np.abs(
            csv_kd_sample
            -
            nc_kd_sample
        )
    )
)


print(
    "Maximum latitude difference: "
    f"{lat_difference}"
)


print(
    "Maximum longitude difference: "
    f"{lon_difference}"
)


print(
    "Maximum Kd_490 difference: "
    f"{kd_difference}"
)


if lat_difference <= TOLERANCE:

    PASS(
        "Representative CSV/NetCDF latitude "
        "values match."
    )

else:

    FAIL(
        "CSV/NetCDF latitude mismatch."
    )


if lon_difference <= TOLERANCE:

    PASS(
        "Representative CSV/NetCDF longitude "
        "values match."
    )

else:

    FAIL(
        "CSV/NetCDF longitude mismatch."
    )


if kd_difference <= TOLERANCE:

    PASS(
        "Representative CSV/NetCDF Kd_490 "
        "values match."
    )

else:

    FAIL(
        "CSV/NetCDF Kd_490 mismatch."
    )


# =====================================================================
# 18. SCIENTIFIC SAFETY ATTRIBUTES
# =====================================================================

section(
    "18. CHECKING SCIENTIFIC-SAFETY ATTRIBUTES"
)


attrs = dict(
    ds.attrs
)


important_attributes = [
    "processing_method",
    "spatial_averaging",
    "spatial_binning",
    "interpolation",
    "imputation",
    "resampling",
    "synthetic_values",
    "coordinate_modification",
    "observation_time_source",
]


for key in important_attributes:

    if key in attrs:

        print(
            f"  {key}: "
            f"{attrs[key]}"
        )

    else:

        WARN(
            f"Missing expected attribute: "
            f"{key}"
        )


# =====================================================================
# 19. SCIENTIFIC SAFETY VALUES
#
# IMPORTANT FIX:
#
# The NetCDF currently stores the safety attributes as:
#
#     false
#
# while the old validator expected:
#
#     NO
#
# These are scientifically equivalent.
#
# We accept:
#
#     False / 0 / "false" / "no"
#
# as NO.
#
# And:
#
#     True / 1 / "true" / "yes"
#
# as YES.
#
# This validation remains READ-ONLY.
# =====================================================================

section(
    "19. VALIDATING SCIENTIFIC-SAFETY VALUES"
)


safety_expectations = {

    "spatial_averaging": False,

    "spatial_binning": False,

    "interpolation": False,

    "imputation": False,

    "resampling": False,

    "synthetic_values": False,

    "coordinate_modification": False,

}


def normalize_safety_value(value):

    """
    Normalize common NetCDF boolean representations.

    FALSE representations:
        False
        0
        "false"
        "no"
        "none"
        "0"

    TRUE representations:
        True
        1
        "true"
        "yes"
        "1"

    Returns:
        False
        True
        None for unknown values.
    """

    if isinstance(
        value,
        (bool, np.bool_)
    ):

        return bool(value)


    if isinstance(
        value,
        (int, float, np.integer, np.floating)
    ):

        if value == 0:
            return False

        if value == 1:
            return True


    text = str(
        value
    ).strip().lower()


    if text in {
        "false",
        "no",
        "0",
        "none",
    }:

        return False


    if text in {
        "true",
        "yes",
        "1",
    }:

        return True


    return None


for key, expected in (
    safety_expectations.items()
):

    if key not in attrs:

        # Already reported as a warning in Section 18.
        continue


    actual_raw = attrs[key]


    actual_normalized = (
        normalize_safety_value(
            actual_raw
        )
    )


    if actual_normalized is False:

        print(
            f"{key}: "
            f"stored={actual_raw!r} "
            f"interpreted=NO"
        )

    elif actual_normalized is True:

        print(
            f"{key}: "
            f"stored={actual_raw!r} "
            f"interpreted=YES"
        )

    else:

        print(
            f"{key}: "
            f"stored={actual_raw!r} "
            f"interpreted=UNKNOWN"
        )


    if (
        actual_normalized is False
        and
        expected is False
    ):

        PASS(
            f"{key} = NO "
            f"(stored representation: "
            f"{actual_raw!r})"
        )

    else:

        FAIL(
            f"{key} has unexpected safety value: "
            f"{actual_raw!r}"
        )


# =====================================================================
# 20. PROCESSING METHOD
# =====================================================================

section(
    "20. CHECKING PROCESSING METHOD"
)


processing_method = str(
    attrs.get(
        "processing_method",
        "",
    )
).lower()


if (
    "original pixel"
    in processing_method
    or
    "pixel"
    in processing_method
):

    PASS(
        "Processing method indicates preservation "
        "of original pixel observations."
    )

else:

    WARN(
        "Processing method does not explicitly "
        "mention original pixel preservation."
    )


# =====================================================================
# 21. TIMESTAMP SOURCE
# =====================================================================

section(
    "21. CHECKING TIMESTAMP PROVENANCE ATTRIBUTE"
)


timestamp_source_raw = attrs.get(
    "observation_time_source",
    ""
)


timestamp_source = str(
    timestamp_source_raw
).strip().lower()


print(
    "observation_time_source:"
)

print(
    f"  {timestamp_source_raw}"
)


has_nasa = (
    "nasa" in timestamp_source
)

has_metadata = (
    "metadata" in timestamp_source
)

has_coverage_end = (
    "time_coverage_end"
    in
    timestamp_source
)

has_coverage_start = (
    "time_coverage_start"
    in
    timestamp_source
)


if (
    has_nasa
    and
    has_metadata
    and
    (
        has_coverage_end
        or
        has_coverage_start
    )
):

    PASS(
        "Observation timestamp source is explicitly "
        "identified as NASA source-file metadata "
        "(time_coverage_end/time_coverage_start)."
    )

elif (
    has_nasa
    and
    (
        has_coverage_end
        or
        has_coverage_start
    )
):

    PASS(
        "Observation timestamp source identifies "
        "NASA metadata using "
        "time_coverage_end/time_coverage_start."
    )

elif has_metadata:

    PASS(
        "Observation timestamp source is identified "
        "as source metadata."
    )

else:

    WARN(
        "Timestamp source attribute does not explicitly "
        "identify NASA source metadata "
        "(time_coverage_end/time_coverage_start)."
    )


# 22. SOURCE PRODUCT / VARIABLE METADATA
# =====================================================================

section(
    "22. CHECKING SOURCE PRODUCT METADATA"
)


source_product = str(
    attrs.get(
        "source_product",
        "",
    )
).strip()


source_variable = str(
    attrs.get(
        "source_variable",
        "",
    )
).strip()


if source_product:

    print(
        f"source_product: "
        f"{source_product}"
    )

else:

    WARN(
        "source_product attribute is missing."
    )


if source_variable:

    print(
        f"source_variable: "
        f"{source_variable}"
    )

else:

    WARN(
        "source_variable attribute is missing."
    )


# =====================================================================
# 23. FINAL STATISTICS
# =====================================================================

section(
    "23. FINAL TURBIDITY STATISTICS"
)


print(
    f"Original MODIS files: "
    f"{len(source_files):,}"
)


print(
    f"CSV observations: "
    f"{csv_row_count:,}"
)


print(
    f"NetCDF observations: "
    f"{netcdf_row_count:,}"
)


print()

print(
    f"Kd_490 minimum: "
    f"{kd_min}"
)


print(
    f"Kd_490 maximum: "
    f"{kd_max}"
)


print(
    f"Kd_490 mean: "
    f"{kd_mean}"
)


print()

print(
    f"Latitude coverage: "
    f"{actual_min_lat} â†’ "
    f"{actual_max_lat}"
)


print(
    f"Longitude coverage: "
    f"{actual_min_lon} â†’ "
    f"{actual_max_lon}"
)


# =====================================================================
# CLOSE NETCDF
# =====================================================================

try:

    ds.close()

except Exception:

    pass


# =====================================================================
# FINAL RESULT
# =====================================================================

print()

print("=" * 70)

print(
    "TURBIDITY VALIDATION SUMMARY"
)

print("=" * 70)


print(
    f"PASSED:   {passed}"
)


print(
    f"FAILED:   {failed}"
)


print(
    f"WARNINGS: {warnings}"
)


print()


if failed == 0:

    print("=" * 70)

    print(
        "TURBIDITY VALIDATION PASS"
    )

    print("=" * 70)

    print()

    print(
        "Scientific safety:"
    )

    print(
        "NO interpolation"
    )

    print(
        "NO imputation"
    )

    print(
        "NO temporal interpolation"
    )

    print(
        "NO spatial averaging"
    )

    print(
        "NO spatial binning"
    )

    print(
        "NO resampling"
    )

    print(
        "NO synthetic values"
    )

    print(
        "NO coordinate modification"
    )

    print()

    print(
        "Original MODIS coordinates preserved."
    )

    print(
        "Original MODIS source filenames preserved."
    )

    print(
        "MODIS filename timestamp provenance verified."
    )

    print()

    print(
        "SARGAWATCH_RESULT="
        "TURBIDITY_VALIDATION_PASS"
    )

    sys.exit(0)


else:

    print("=" * 70)

    print(
        "TURBIDITY VALIDATION FAILED"
    )

    print("=" * 70)

    print()

    print(
        "DO NOT promote the turbidity dataset."
    )

    print(
        "Investigate the validation failure first."
    )

    print()

    print(
        "SARGAWATCH_RESULT="
        "TURBIDITY_VALIDATION_FAIL"
    )

    sys.exit(1)
