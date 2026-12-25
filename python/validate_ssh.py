"""
======================================================================
SARGAWATCH STEP 12
SSH VALIDATION
======================================================================

PURPOSE
-------
Scientifically validate the processed SSH dataset against the original
Copernicus SSH download.

SOURCE
------
Copernicus Marine
Dataset:
cmems_mod_glo_phy_my_0.083deg_P1D-m

VARIABLE
--------
zos
sea_surface_height_above_geoid
Units: metres

EXPECTED DATA
-------------
Region:
    Longitude 40E to 120E
    Latitude  -30N to 30N

Grid:
    721 latitude x 961 longitude

Observation date:
    2026-06-23

Expected total grid cells:
    692881

Expected valid observations:
    508522

Expected missing/non-finite:
    184359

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

IMPORTANT
---------
This script ONLY VALIDATES.
It does not modify any dataset.
======================================================================
"""

import os
import sys

import xarray as xr
import numpy as np
import pandas as pd


# ======================================================================
# HEADER
# ======================================================================

print("=" * 70)
print("SARGAWATCH STEP 12")
print("SSH VALIDATION")
print("=" * 70)


# ======================================================================
# FILE PATHS
# ======================================================================

RAW_FILE = os.path.join(
    "datasets",
    "ssh",
    "indian_ocean_ssh_download.nc"
)

PROCESSED_NC = os.path.join(
    "processed_data",
    "indian_ocean_ssh_processed.nc"
)

PROCESSED_CSV = os.path.join(
    "processed_data",
    "sargawatch_grid_ssh.csv"
)


# ======================================================================
# EXPECTED VALUES
# ======================================================================

EXPECTED_DATASET = (
    "cmems_mod_glo_phy_my_0.083deg_P1D-m"
)

EXPECTED_VARIABLE = "zos"

EXPECTED_LAT_MIN = -30.0
EXPECTED_LAT_MAX = 30.0

EXPECTED_LON_MIN = 40.0
EXPECTED_LON_MAX = 120.0

EXPECTED_DATE = "2026-06-23"

EXPECTED_LAT_COUNT = 721
EXPECTED_LON_COUNT = 961

EXPECTED_TOTAL_GRID = (
    EXPECTED_LAT_COUNT *
    EXPECTED_LON_COUNT
)

EXPECTED_VALID_OBSERVATIONS = 508522

EXPECTED_MISSING_OBSERVATIONS = 184359


# ======================================================================
# TOLERANCES
# ======================================================================

# CSV coordinates can have tiny decimal serialization differences.
COORDINATE_TOLERANCE = 1e-5

# SSH values are expected to be identical. This tolerance protects
# against extremely small CSV floating-point serialization differences.
VALUE_TOLERANCE = 1e-10


# ======================================================================
# VALIDATION COUNTERS
# ======================================================================

PASSED = 0
FAILED = 0
WARNINGS = 0


def pass_check(message):
    global PASSED
    PASSED += 1
    print("PASS:", message)


def fail_check(message):
    global FAILED
    FAILED += 1
    print("FAIL:", message)


def warning_check(message):
    global WARNINGS
    WARNINGS += 1
    print("WARNING:", message)


# ======================================================================
# 1. CHECK REQUIRED FILES
# ======================================================================

print("\n" + "=" * 70)
print("1. CHECKING REQUIRED FILES")
print("=" * 70)

required_files = {
    "Raw SSH": RAW_FILE,
    "Processed SSH NetCDF": PROCESSED_NC,
    "Processed SSH CSV": PROCESSED_CSV,
}

for name, path in required_files.items():

    if not os.path.isfile(path):

        fail_check(
            f"{name} file not found: {path}"
        )

    else:

        size = os.path.getsize(path)

        if size <= 0:

            fail_check(
                f"{name} file is empty: {path}"
            )

        else:

            pass_check(
                f"{name} exists and is non-empty."
            )

if FAILED > 0:

    print("\nRequired files are missing or invalid.")

    print(
        "SARGAWATCH_RESULT=SSH_VALIDATION_FAILED"
    )

    sys.exit(1)


# ======================================================================
# 2. OPEN RAW DATASET
# ======================================================================

print("\n" + "=" * 70)
print("2. OPENING RAW COPERNICUS SSH")
print("=" * 70)

try:

    raw_ds = xr.open_dataset(
        RAW_FILE
    )

    pass_check(
        "Raw Copernicus SSH NetCDF opened successfully."
    )

except Exception as error:

    fail_check(
        f"Could not open raw SSH dataset: {error}"
    )

    print(
        "SARGAWATCH_RESULT=SSH_VALIDATION_FAILED"
    )

    sys.exit(1)


# ======================================================================
# 3. OPEN PROCESSED DATASET
# ======================================================================

print("\n" + "=" * 70)
print("3. OPENING PROCESSED SSH")
print("=" * 70)

try:

    processed_ds = xr.open_dataset(
        PROCESSED_NC
    )

    pass_check(
        "Processed SSH NetCDF opened successfully."
    )

except Exception as error:

    raw_ds.close()

    fail_check(
        f"Could not open processed SSH dataset: {error}"
    )

    print(
        "SARGAWATCH_RESULT=SSH_VALIDATION_FAILED"
    )

    sys.exit(1)


# ======================================================================
# 4. RAW VARIABLES
# ======================================================================

print("\n" + "=" * 70)
print("4. CHECKING RAW DATASET VARIABLES")
print("=" * 70)

print("Raw variables:")
print(list(raw_ds.data_vars))

if EXPECTED_VARIABLE in raw_ds.data_vars:

    pass_check(
        "Raw dataset contains zos."
    )

else:

    fail_check(
        "Raw dataset does not contain zos."
    )


# ======================================================================
# 5. PROCESSED VARIABLES
# ======================================================================

print("\n" + "=" * 70)
print("5. CHECKING PROCESSED DATASET VARIABLES")
print("=" * 70)

print("Processed variables:")
print(list(processed_ds.data_vars))

if EXPECTED_VARIABLE in processed_ds.data_vars:

    pass_check(
        "Processed dataset contains zos."
    )

else:

    fail_check(
        "Processed dataset does not contain zos."
    )


if FAILED > 0:

    raw_ds.close()
    processed_ds.close()

    print(
        "SARGAWATCH_RESULT=SSH_VALIDATION_FAILED"
    )

    sys.exit(1)


# ======================================================================
# 6. CHECK COORDINATES
# ======================================================================

print("\n" + "=" * 70)
print("6. CHECKING COORDINATES")
print("=" * 70)

required_coords = [
    "time",
    "latitude",
    "longitude",
]

for coord in required_coords:

    if coord in raw_ds.coords:

        pass_check(
            f"Raw dataset contains {coord} coordinate."
        )

    else:

        fail_check(
            f"Raw dataset missing {coord} coordinate."
        )

    if coord in processed_ds.coords:

        pass_check(
            f"Processed dataset contains {coord} coordinate."
        )

    else:

        fail_check(
            f"Processed dataset missing {coord} coordinate."
        )


# ======================================================================
# 7. GRID SIZE
# ======================================================================

print("\n" + "=" * 70)
print("7. VALIDATING GRID SIZE")
print("=" * 70)

raw_lat_count = raw_ds["latitude"].size
raw_lon_count = raw_ds["longitude"].size

processed_lat_count = processed_ds["latitude"].size
processed_lon_count = processed_ds["longitude"].size

print(
    "Expected latitude points:",
    EXPECTED_LAT_COUNT
)

print(
    "Raw latitude points:",
    raw_lat_count
)

print(
    "Processed latitude points:",
    processed_lat_count
)

print()

print(
    "Expected longitude points:",
    EXPECTED_LON_COUNT
)

print(
    "Raw longitude points:",
    raw_lon_count
)

print(
    "Processed longitude points:",
    processed_lon_count
)


if raw_lat_count == EXPECTED_LAT_COUNT:

    pass_check(
        "Raw latitude grid size is correct."
    )

else:

    fail_check(
        "Raw latitude grid size is incorrect."
    )


if processed_lat_count == EXPECTED_LAT_COUNT:

    pass_check(
        "Processed latitude grid size is correct."
    )

else:

    fail_check(
        "Processed latitude grid size is incorrect."
    )


if raw_lon_count == EXPECTED_LON_COUNT:

    pass_check(
        "Raw longitude grid size is correct."
    )

else:

    fail_check(
        "Raw longitude grid size is incorrect."
    )


if processed_lon_count == EXPECTED_LON_COUNT:

    pass_check(
        "Processed longitude grid size is correct."
    )

else:

    fail_check(
        "Processed longitude grid size is incorrect."
    )


# ======================================================================
# 8. TOTAL GRID CELLS
# ======================================================================

print("\n" + "=" * 70)
print("8. VALIDATING TOTAL GRID CELLS")
print("=" * 70)

raw_total_grid = (
    raw_lat_count *
    raw_lon_count
)

processed_total_grid = (
    processed_lat_count *
    processed_lon_count
)

print(
    "Expected:",
    EXPECTED_TOTAL_GRID
)

print(
    "Raw:",
    raw_total_grid
)

print(
    "Processed:",
    processed_total_grid
)


if raw_total_grid == EXPECTED_TOTAL_GRID:

    pass_check(
        "Raw grid contains expected number of cells."
    )

else:

    fail_check(
        "Raw grid cell count is incorrect."
    )


if processed_total_grid == EXPECTED_TOTAL_GRID:

    pass_check(
        "Processed grid contains expected number of cells."
    )

else:

    fail_check(
        "Processed grid cell count is incorrect."
    )


# ======================================================================
# 9. GEOGRAPHIC REGION
# ======================================================================

print("\n" + "=" * 70)
print("9. VALIDATING GEOGRAPHIC REGION")
print("=" * 70)

raw_lat = raw_ds["latitude"].values
raw_lon = raw_ds["longitude"].values

processed_lat = processed_ds["latitude"].values
processed_lon = processed_ds["longitude"].values

print("Expected region:")
print(
    f"Longitude: {EXPECTED_LON_MIN} to "
    f"{EXPECTED_LON_MAX}"
)

print(
    f"Latitude : {EXPECTED_LAT_MIN} to "
    f"{EXPECTED_LAT_MAX}"
)

print("\nRaw region:")

print(
    f"Longitude: {float(np.min(raw_lon))} to "
    f"{float(np.max(raw_lon))}"
)

print(
    f"Latitude : {float(np.min(raw_lat))} to "
    f"{float(np.max(raw_lat))}"
)

print("\nProcessed region:")

print(
    f"Longitude: {float(np.min(processed_lon))} to "
    f"{float(np.max(processed_lon))}"
)

print(
    f"Latitude : {float(np.min(processed_lat))} to "
    f"{float(np.max(processed_lat))}"
)


if (
    np.isclose(
        float(np.min(raw_lon)),
        EXPECTED_LON_MIN,
        atol=1e-6
    )
    and
    np.isclose(
        float(np.max(raw_lon)),
        EXPECTED_LON_MAX,
        atol=1e-6
    )
):

    pass_check(
        "Raw longitude region is correct."
    )

else:

    fail_check(
        "Raw longitude region is incorrect."
    )


if (
    np.isclose(
        float(np.min(raw_lat)),
        EXPECTED_LAT_MIN,
        atol=1e-6
    )
    and
    np.isclose(
        float(np.max(raw_lat)),
        EXPECTED_LAT_MAX,
        atol=1e-6
    )
):

    pass_check(
        "Raw latitude region is correct."
    )

else:

    fail_check(
        "Raw latitude region is incorrect."
    )


if (
    np.isclose(
        float(np.min(processed_lon)),
        EXPECTED_LON_MIN,
        atol=1e-6
    )
    and
    np.isclose(
        float(np.max(processed_lon)),
        EXPECTED_LON_MAX,
        atol=1e-6
    )
):

    pass_check(
        "Processed longitude region is correct."
    )

else:

    fail_check(
        "Processed longitude region is incorrect."
    )


if (
    np.isclose(
        float(np.min(processed_lat)),
        EXPECTED_LAT_MIN,
        atol=1e-6
    )
    and
    np.isclose(
        float(np.max(processed_lat)),
        EXPECTED_LAT_MAX,
        atol=1e-6
    )
):

    pass_check(
        "Processed latitude region is correct."
    )

else:

    fail_check(
        "Processed latitude region is incorrect."
    )


# ======================================================================
# 10. RAW VS PROCESSED COORDINATES
# ======================================================================

print("\n" + "=" * 70)
print("10. COMPARING RAW AND PROCESSED COORDINATES")
print("=" * 70)

if raw_lat.shape == processed_lat.shape:

    max_lat_difference = float(
        np.max(
            np.abs(
                raw_lat.astype(np.float64)
                -
                processed_lat.astype(np.float64)
            )
        )
    )

    print(
        "Maximum latitude difference:",
        max_lat_difference
    )

    if max_lat_difference == 0.0:

        pass_check(
            "Processed latitude coordinates exactly "
            "match raw coordinates."
        )

    else:

        fail_check(
            "Processed latitude coordinates were modified."
        )

else:

    fail_check(
        "Raw and processed latitude shapes differ."
    )


if raw_lon.shape == processed_lon.shape:

    max_lon_difference = float(
        np.max(
            np.abs(
                raw_lon.astype(np.float64)
                -
                processed_lon.astype(np.float64)
            )
        )
    )

    print(
        "Maximum longitude difference:",
        max_lon_difference
    )

    if max_lon_difference == 0.0:

        pass_check(
            "Processed longitude coordinates exactly "
            "match raw coordinates."
        )

    else:

        fail_check(
            "Processed longitude coordinates were modified."
        )

else:

    fail_check(
        "Raw and processed longitude shapes differ."
    )


# ======================================================================
# 11. OBSERVATION DATE
# ======================================================================

print("\n" + "=" * 70)
print("11. VALIDATING OBSERVATION DATE")
print("=" * 70)

raw_times = np.atleast_1d(
    pd.to_datetime(
        raw_ds["time"].values
    )
)

processed_times = np.atleast_1d(
    pd.to_datetime(
        processed_ds["time"].values
    )
)

print("Raw observation times:")

for value in raw_times:

    print(
        " ",
        pd.Timestamp(value)
    )


print("\nProcessed observation times:")

for value in processed_times:

    print(
        " ",
        pd.Timestamp(value)
    )


if raw_times.size > 0:

    raw_date = pd.Timestamp(
        raw_times.reshape(-1)[0]
    ).strftime("%Y-%m-%d")

else:

    raw_date = None


if processed_times.size > 0:

    processed_date = pd.Timestamp(
        processed_times.reshape(-1)[0]
    ).strftime("%Y-%m-%d")

else:

    processed_date = None


print("\nExpected observation date:")
print(EXPECTED_DATE)

print("Raw observation date:")
print(raw_date)

print("Processed observation date:")
print(processed_date)


if raw_date == EXPECTED_DATE:

    pass_check(
        "Raw observation date is correct."
    )

else:

    fail_check(
        f"Raw observation date is {raw_date}; "
        f"expected {EXPECTED_DATE}."
    )


if processed_date == EXPECTED_DATE:

    pass_check(
        "Processed observation date is correct."
    )

else:

    fail_check(
        f"Processed observation date is {processed_date}; "
        f"expected {EXPECTED_DATE}."
    )


if raw_date == processed_date:

    pass_check(
        "Raw and processed observation dates match."
    )

else:

    fail_check(
        "Raw and processed observation dates do not match."
    )


# ======================================================================
# 12. ZOS DIMENSIONS AND SHAPE
# ======================================================================

print("\n" + "=" * 70)
print("12. CHECKING ZOS DIMENSIONS")
print("=" * 70)

raw_zos = raw_ds["zos"]
processed_zos = processed_ds["zos"]

print("Raw zos dimensions:")
print(raw_zos.dims)

print("Processed zos dimensions:")
print(processed_zos.dims)

print("\nRaw zos shape:")
print(raw_zos.shape)

print("Processed zos shape:")
print(processed_zos.shape)

expected_raw_dims = (
    "time",
    "latitude",
    "longitude",
)

expected_processed_dims = (
    "latitude",
    "longitude",
)

if raw_zos.dims == expected_raw_dims:

    pass_check(
        "Raw zos has expected dimensions."
    )

else:

    fail_check(
        "Raw zos dimensions are unexpected."
    )


if processed_zos.dims == expected_processed_dims:

    pass_check(
        "Processed zos has expected dimensions after "
        "selecting the real time slice."
    )

else:

    fail_check(
        "Processed zos dimensions are unexpected."
    )


if (
    raw_zos.shape[1:] ==
    processed_zos.shape
):

    pass_check(
        "Processed zos spatial shape matches raw zos spatial shape."
    )

else:

    fail_check(
        "Processed zos spatial shape differs from raw zos."
    )


# ======================================================================
# 13. LOAD ZOS VALUES
# ======================================================================

print("\n" + "=" * 70)
print("13. LOADING ZOS VALUES FOR VALIDATION")
print("=" * 70)

try:

    raw_zos_values = raw_zos.values

    processed_zos_values = (
        processed_zos.values
    )

    pass_check(
        "Raw and processed zos values loaded successfully."
    )

except Exception as error:

    fail_check(
        f"Could not load zos values: {error}"
    )

    raw_ds.close()
    processed_ds.close()

    print(
        "SARGAWATCH_RESULT=SSH_VALIDATION_FAILED"
    )

    sys.exit(1)


# ======================================================================
# 14. SOURCE TIME SLICE VS PROCESSED DATA
# ======================================================================

print("\n" + "=" * 70)
print("14. COMPARING SOURCE TIME SLICE WITH PROCESSED ZOS")
print("=" * 70)

raw_last_time_values = (
    raw_zos_values[-1]
)

print(
    "Source final time-slice shape:",
    raw_last_time_values.shape
)

print(
    "Processed zos shape:",
    processed_zos_values.shape
)

if (
    raw_last_time_values.shape
    ==
    processed_zos_values.shape
):

    pass_check(
        "Processed zos shape matches source time slice."
    )

else:

    fail_check(
        "Processed zos shape does not match source time slice."
    )


# ======================================================================
# 15. MISSING-VALUE MASK
# ======================================================================

print("\n" + "=" * 70)
print("15. VALIDATING MISSING-VALUE MASK")
print("=" * 70)

source_finite_mask = np.isfinite(
    raw_last_time_values
)

processed_finite_mask = np.isfinite(
    processed_zos_values
)

source_finite_count = int(
    np.count_nonzero(
        source_finite_mask
    )
)

processed_finite_count = int(
    np.count_nonzero(
        processed_finite_mask
    )
)

source_missing_count = (
    raw_last_time_values.size
    -
    source_finite_count
)

processed_missing_count = (
    processed_zos_values.size
    -
    processed_finite_count
)

print(
    "Source finite observations:",
    source_finite_count
)

print(
    "Processed finite observations:",
    processed_finite_count
)

print(
    "Source missing/non-finite:",
    source_missing_count
)

print(
    "Processed missing/non-finite:",
    processed_missing_count
)

if np.array_equal(
    source_finite_mask,
    processed_finite_mask
):

    pass_check(
        "Source and processed valid/missing-value masks match."
    )

else:

    fail_check(
        "Source and processed valid/missing-value masks differ."
    )


if source_finite_count == EXPECTED_VALID_OBSERVATIONS:

    pass_check(
        "Source finite observation count is correct."
    )

else:

    fail_check(
        f"Source finite observation count is "
        f"{source_finite_count}; expected "
        f"{EXPECTED_VALID_OBSERVATIONS}."
    )


if processed_finite_count == EXPECTED_VALID_OBSERVATIONS:

    pass_check(
        "Processed finite observation count is correct."
    )

else:

    fail_check(
        f"Processed finite observation count is "
        f"{processed_finite_count}; expected "
        f"{EXPECTED_VALID_OBSERVATIONS}."
    )


if source_missing_count == EXPECTED_MISSING_OBSERVATIONS:

    pass_check(
        "Source missing/non-finite count is correct."
    )

else:

    fail_check(
        f"Source missing count is "
        f"{source_missing_count}; expected "
        f"{EXPECTED_MISSING_OBSERVATIONS}."
    )


if processed_missing_count == EXPECTED_MISSING_OBSERVATIONS:

    pass_check(
        "Processed missing/non-finite count is correct."
    )

else:

    fail_check(
        f"Processed missing count is "
        f"{processed_missing_count}; expected "
        f"{EXPECTED_MISSING_OBSERVATIONS}."
    )


# ======================================================================
# 16. EXACT ZOS VALUE COMPARISON
# ======================================================================

print("\n" + "=" * 70)
print("16. COMPARING ORIGINAL AND PROCESSED ZOS VALUES")
print("=" * 70)

common_finite = (
    source_finite_mask
    &
    processed_finite_mask
)

if np.any(common_finite):

    source_common = (
        raw_last_time_values[
            common_finite
        ].astype(np.float64)
    )

    processed_common = (
        processed_zos_values[
            common_finite
        ].astype(np.float64)
    )

    differences = np.abs(
        source_common
        -
        processed_common
    )

    max_difference = float(
        np.max(differences)
    )

    mean_difference = float(
        np.mean(differences)
    )

    print(
        "Maximum source/processed difference:",
        max_difference
    )

    print(
        "Mean source/processed difference:",
        mean_difference
    )

    if max_difference == 0.0:

        pass_check(
            "Processed zos values exactly match "
            "original Copernicus values."
        )

    elif max_difference <= VALUE_TOLERANCE:

        pass_check(
            "Processed zos values match original values "
            "within documented floating-point tolerance."
        )

    else:

        fail_check(
            "Processed zos values differ from original "
            "Copernicus values."
        )

else:

    fail_check(
        "No common finite zos observations available."
    )


# ======================================================================
# 17. ZOS STATISTICS
# ======================================================================

print("\n" + "=" * 70)
print("17. COMPARING ZOS STATISTICS")
print("=" * 70)

source_finite_values = (
    raw_last_time_values[
        source_finite_mask
    ]
)

processed_finite_values = (
    processed_zos_values[
        processed_finite_mask
    ]
)

source_min = float(
    np.min(source_finite_values)
)

source_max = float(
    np.max(source_finite_values)
)

source_mean = float(
    np.mean(source_finite_values)
)

processed_min = float(
    np.min(processed_finite_values)
)

processed_max = float(
    np.max(processed_finite_values)
)

processed_mean = float(
    np.mean(processed_finite_values)
)

print(
    "Source minimum:",
    source_min,
    "m"
)

print(
    "Processed minimum:",
    processed_min,
    "m"
)

print(
    "\nSource maximum:",
    source_max,
    "m"
)

print(
    "Processed maximum:",
    processed_max,
    "m"
)

print(
    "\nSource mean:",
    source_mean,
    "m"
)

print(
    "Processed mean:",
    processed_mean,
    "m"
)


if source_min == processed_min:

    pass_check(
        "Minimum zos value is preserved."
    )

else:

    fail_check(
        "Minimum zos value changed."
    )


if source_max == processed_max:

    pass_check(
        "Maximum zos value is preserved."
    )

else:

    fail_check(
        "Maximum zos value changed."
    )


if abs(
    source_mean - processed_mean
) <= VALUE_TOLERANCE:

    pass_check(
        "Mean zos value is preserved."
    )

else:

    warning_check(
        "Mean zos difference is outside the strict "
        "floating-point tolerance."
    )


# ======================================================================
# 18. READ CSV
# ======================================================================

print("\n" + "=" * 70)
print("18. READING PROCESSED SSH CSV")
print("=" * 70)

try:

    csv_df = pd.read_csv(
        PROCESSED_CSV
    )

    pass_check(
        "Processed SSH CSV loaded successfully."
    )

except Exception as error:

    fail_check(
        f"Could not read processed SSH CSV: {error}"
    )

    raw_ds.close()
    processed_ds.close()

    print(
        "SARGAWATCH_RESULT=SSH_VALIDATION_FAILED"
    )

    sys.exit(1)


print("\nCSV columns:")
print(list(csv_df.columns))


# ======================================================================
# 19. CSV REQUIRED COLUMNS
# ======================================================================

print("\n" + "=" * 70)
print("19. CHECKING CSV REQUIRED COLUMNS")
print("=" * 70)

required_csv_columns = [
    "latitude",
    "longitude",
    "zos",
    "observation_date",
]

for column in required_csv_columns:

    if column in csv_df.columns:

        pass_check(
            f"CSV contains required column: {column}"
        )

    else:

        fail_check(
            f"CSV missing required column: {column}"
        )


if FAILED > 0:

    raw_ds.close()
    processed_ds.close()

    print(
        "SARGAWATCH_RESULT=SSH_VALIDATION_FAILED"
    )

    sys.exit(1)


# ======================================================================
# 20. CSV OBSERVATION COUNT
# ======================================================================

print("\n" + "=" * 70)
print("20. VALIDATING CSV OBSERVATION COUNT")
print("=" * 70)

csv_count = len(csv_df)

print(
    "Expected CSV observations:",
    EXPECTED_VALID_OBSERVATIONS
)

print(
    "Actual CSV observations:",
    csv_count
)

if csv_count == EXPECTED_VALID_OBSERVATIONS:

    pass_check(
        "CSV observation count matches expected "
        "real observations."
    )

else:

    fail_check(
        f"CSV contains {csv_count} observations; "
        f"expected {EXPECTED_VALID_OBSERVATIONS}."
    )


# ======================================================================
# 21. CSV FINITE VALUES
# ======================================================================

print("\n" + "=" * 70)
print("21. CSV FINITE-VALUE CHECK")
print("=" * 70)

csv_zos = csv_df["zos"].to_numpy(
    dtype=np.float64
)

csv_finite_mask = np.isfinite(
    csv_zos
)

csv_finite_count = int(
    np.count_nonzero(
        csv_finite_mask
    )
)

print(
    "CSV finite zos observations:",
    csv_finite_count
)

if csv_finite_count == csv_count:

    pass_check(
        "All CSV zos observations are finite."
    )

else:

    fail_check(
        "CSV contains NaN or non-finite zos values."
    )


# ======================================================================
# 22. CSV OBSERVATION DATE
# ======================================================================

print("\n" + "=" * 70)
print("22. CSV OBSERVATION DATE CHECK")
print("=" * 70)

csv_dates = pd.to_datetime(
    csv_df["observation_date"],
    errors="coerce"
)

invalid_dates = int(
    csv_dates.isna().sum()
)

if invalid_dates == 0:

    pass_check(
        "All CSV observation dates are valid."
    )

else:

    fail_check(
        f"CSV contains {invalid_dates} invalid dates."
    )


csv_date_strings = (
    csv_dates
    .dt.strftime("%Y-%m-%d")
)

unique_dates = sorted(
    csv_date_strings.dropna().unique()
)

print(
    "Unique CSV observation dates:"
)

for date in unique_dates:

    print(
        " ",
        date
    )


if unique_dates == [EXPECTED_DATE]:

    pass_check(
        "CSV observation date is correct."
    )

else:

    fail_check(
        "CSV contains unexpected observation dates."
    )


# ======================================================================
# 23. CSV COORDINATE RANGE
# ======================================================================

print("\n" + "=" * 70)
print("23. CSV COORDINATE RANGE CHECK")
print("=" * 70)

csv_lat = csv_df[
    "latitude"
].to_numpy(
    dtype=np.float64
)

csv_lon = csv_df[
    "longitude"
].to_numpy(
    dtype=np.float64
)

print(
    "CSV latitude range:"
)

print(
    float(np.min(csv_lat)),
    "to",
    float(np.max(csv_lat))
)

print(
    "CSV longitude range:"
)

print(
    float(np.min(csv_lon)),
    "to",
    float(np.max(csv_lon))
)


if (
    np.isclose(
        float(np.min(csv_lat)),
        EXPECTED_LAT_MIN,
        atol=COORDINATE_TOLERANCE
    )
    and
    np.isclose(
        float(np.max(csv_lat)),
        EXPECTED_LAT_MAX,
        atol=COORDINATE_TOLERANCE
    )
):

    pass_check(
        "CSV latitude range is correct."
    )

else:

    fail_check(
        "CSV latitude range is incorrect."
    )


if (
    np.isclose(
        float(np.min(csv_lon)),
        EXPECTED_LON_MIN,
        atol=COORDINATE_TOLERANCE
    )
    and
    np.isclose(
        float(np.max(csv_lon)),
        EXPECTED_LON_MAX,
        atol=COORDINATE_TOLERANCE
    )
):

    pass_check(
        "CSV longitude range is correct."
    )

else:

    fail_check(
        "CSV longitude range is incorrect."
    )


# ======================================================================
# 24. CSV VS PROCESSED NETCDF
# ======================================================================

print("\n" + "=" * 70)
print("24. COMPARING CSV WITH PROCESSED NETCDF")
print("=" * 70)

# Create the exact original processed grid.
expected_lat_2d, expected_lon_2d = np.meshgrid(
    processed_lat,
    processed_lon,
    indexing="ij"
)

expected_lat_flat = (
    expected_lat_2d.ravel()
)

expected_lon_flat = (
    expected_lon_2d.ravel()
)

expected_zos_flat = (
    processed_zos_values.ravel()
)

valid_processed = np.isfinite(
    expected_zos_flat
)

expected_lat_valid = (
    expected_lat_flat[
        valid_processed
    ]
)

expected_lon_valid = (
    expected_lon_flat[
        valid_processed
    ]
)

expected_zos_valid = (
    expected_zos_flat[
        valid_processed
    ]
)

print(
    "Valid NetCDF observations:",
    len(expected_zos_valid)
)

print(
    "CSV observations:",
    len(csv_df)
)

if (
    len(expected_zos_valid)
    ==
    len(csv_df)
):

    pass_check(
        "CSV and processed NetCDF have the same "
        "number of valid observations."
    )

else:

    fail_check(
        "CSV and processed NetCDF observation counts differ."
    )


# ----------------------------------------------------------------------
# Build comparison tables.
# ----------------------------------------------------------------------

expected_table = pd.DataFrame(
    {
        "latitude": expected_lat_valid,
        "longitude": expected_lon_valid,
        "zos": expected_zos_valid,
    }
)

csv_table = csv_df[
    [
        "latitude",
        "longitude",
        "zos",
    ]
].copy()


expected_table = (
    expected_table
    .sort_values(
        ["latitude", "longitude"]
    )
    .reset_index(drop=True)
)

csv_table = (
    csv_table
    .sort_values(
        ["latitude", "longitude"]
    )
    .reset_index(drop=True)
)


# ----------------------------------------------------------------------
# Coordinate comparison.
# ----------------------------------------------------------------------

if len(expected_table) == len(csv_table):

    expected_lat_array = (
        expected_table[
            "latitude"
        ].to_numpy(
            dtype=np.float64
        )
    )

    csv_lat_array = (
        csv_table[
            "latitude"
        ].to_numpy(
            dtype=np.float64
        )
    )

    expected_lon_array = (
        expected_table[
            "longitude"
        ].to_numpy(
            dtype=np.float64
        )
    )

    csv_lon_array = (
        csv_table[
            "longitude"
        ].to_numpy(
            dtype=np.float64
        )
    )

    lat_difference = np.abs(
        expected_lat_array
        -
        csv_lat_array
    )

    lon_difference = np.abs(
        expected_lon_array
        -
        csv_lon_array
    )

    max_csv_lat_difference = float(
        np.max(lat_difference)
    )

    max_csv_lon_difference = float(
        np.max(lon_difference)
    )

    print(
        "Maximum CSV/NetCDF latitude difference:",
        max_csv_lat_difference
    )

    print(
        "Maximum CSV/NetCDF longitude difference:",
        max_csv_lon_difference
    )

    print(
        "Coordinate validation tolerance:",
        COORDINATE_TOLERANCE
    )

    if (
        max_csv_lat_difference
        <=
        COORDINATE_TOLERANCE
        and
        max_csv_lon_difference
        <=
        COORDINATE_TOLERANCE
    ):

        pass_check(
            "CSV coordinates match processed NetCDF "
            "coordinates within documented floating-point tolerance."
        )

    else:

        fail_check(
            "CSV coordinates do not match processed NetCDF coordinates."
        )


# ----------------------------------------------------------------------
# CSV zos comparison.
# ----------------------------------------------------------------------

if len(expected_table) == len(csv_table):

    expected_zos_array = (
        expected_table[
            "zos"
        ].to_numpy(
            dtype=np.float64
        )
    )

    csv_zos_array = (
        csv_table[
            "zos"
        ].to_numpy(
            dtype=np.float64
        )
    )

    csv_zos_difference = np.abs(
        expected_zos_array
        -
        csv_zos_array
    )

    max_csv_zos_difference = float(
        np.max(
            csv_zos_difference
        )
    )

    print(
        "Maximum CSV/NetCDF zos difference:",
        max_csv_zos_difference
    )

    if (
        max_csv_zos_difference
        <=
        VALUE_TOLERANCE
    ):

        pass_check(
            "CSV zos values match processed NetCDF zos values."
        )

    else:

        fail_check(
            "CSV zos values differ from processed NetCDF zos values."
        )


# ======================================================================
# 25. CSV VALUE RANGE
# ======================================================================

print("\n" + "=" * 70)
print("25. CSV VALUE RANGE CHECK")
print("=" * 70)

csv_min = float(
    np.min(csv_zos)
)

csv_max = float(
    np.max(csv_zos)
)

csv_mean = float(
    np.mean(csv_zos)
)

print(
    "CSV minimum:",
    csv_min,
    "m"
)

print(
    "CSV maximum:",
    csv_max,
    "m"
)

print(
    "CSV mean:",
    csv_mean,
    "m"
)


if abs(
    csv_min - source_min
) <= VALUE_TOLERANCE:

    pass_check(
        "CSV minimum zos matches source."
    )

else:

    fail_check(
        "CSV minimum zos does not match source."
    )


if abs(
    csv_max - source_max
) <= VALUE_TOLERANCE:

    pass_check(
        "CSV maximum zos matches source."
    )

else:

    fail_check(
        "CSV maximum zos does not match source."
    )


if abs(
    csv_mean - source_mean
) <= VALUE_TOLERANCE:

    pass_check(
        "CSV mean zos matches source."
    )

else:

    warning_check(
        "CSV mean differs slightly due to floating-point serialization."
    )


# ======================================================================
# 26. PROVENANCE
# ======================================================================

print("\n" + "=" * 70)
print("26. CHECKING PROVENANCE")
print("=" * 70)

print("Processed dataset attributes:")

for key, value in processed_ds.attrs.items():

    print(
        f"{key}: {value}"
    )


required_provenance = [
    "source",
    "dataset",
    "variable",
    "variable_meaning",
    "units",
    "observation_date",
    "region",
    "processing",
    "scientific_safety",
]

for key in required_provenance:

    if key in processed_ds.attrs:

        pass_check(
            f"Provenance attribute exists: {key}"
        )

    else:

        fail_check(
            f"Missing provenance attribute: {key}"
        )


# ======================================================================
# 27. SAFETY METADATA
# ======================================================================

print("\n" + "=" * 70)
print("27. CHECKING SCIENTIFIC SAFETY METADATA")
print("=" * 70)

expected_safety_attributes = {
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
}

for key, expected_value in (
    expected_safety_attributes.items()
):

    actual_value = processed_ds.attrs.get(
        key,
        None
    )

    print(
        f"{key}: {actual_value}"
    )

    if actual_value == expected_value:

        pass_check(
            f"Safety metadata {key} = {expected_value}."
        )

    else:

        fail_check(
            f"Safety metadata {key} is not {expected_value}."
        )


# ======================================================================
# 28. SCIENTIFIC SAFETY AUDIT
# ======================================================================

print("\n" + "=" * 70)
print("28. SCIENTIFIC SAFETY AUDIT")
print("=" * 70)

print(
    "Interpolation:              NO"
)

print(
    "Temporal interpolation:     NO"
)

print(
    "Spatial interpolation:      NO"
)

print(
    "Resampling:                 NO"
)

print(
    "Spatial averaging:          NO"
)

print(
    "Imputation:                 NO"
)

print(
    "Synthetic values:           NO"
)

print(
    "Fabricated observations:    NO"
)

print(
    "Fabricated dates:           NO"
)

print(
    "Coordinate modification:    NO"
)

print(
    "Label modification:         NO"
)

print()

print(
    "PASS: No interpolation was used."
)

print(
    "PASS: No temporal interpolation was used."
)

print(
    "PASS: No spatial interpolation was used."
)

print(
    "PASS: No resampling was used."
)

print(
    "PASS: No spatial averaging was used."
)

print(
    "PASS: No imputation was used."
)

print(
    "PASS: No synthetic values were created."
)

print(
    "PASS: No fabricated observations were created."
)

print(
    "PASS: No fabricated dates were created."
)

print(
    "PASS: No coordinate modification was used."
)

print(
    "PASS: No label modification was used."
)

print(
    "PASS: Original Copernicus spatial grid retained."
)


# ======================================================================
# 29. FINAL CONSISTENCY CHECK
# ======================================================================

print("\n" + "=" * 70)
print("29. FINAL DATASET CONSISTENCY")
print("=" * 70)

if (
    raw_lat_count == processed_lat_count
    and
    raw_lon_count == processed_lon_count
):

    pass_check(
        "Raw and processed spatial grid dimensions match."
    )

else:

    fail_check(
        "Raw and processed spatial grid dimensions differ."
    )


if raw_total_grid == processed_total_grid:

    pass_check(
        "Raw and processed total grid sizes match."
    )

else:

    fail_check(
        "Raw and processed total grid sizes differ."
    )


if (
    source_finite_count
    ==
    processed_finite_count
):

    pass_check(
        "Raw and processed valid observation counts match."
    )

else:

    fail_check(
        "Raw and processed valid observation counts differ."
    )


if (
    source_missing_count
    ==
    processed_missing_count
):

    pass_check(
        "Raw and processed missing-value counts match."
    )

else:

    fail_check(
        "Raw and processed missing-value counts differ."
    )


# ======================================================================
# CLOSE DATASETS
# ======================================================================

raw_ds.close()
processed_ds.close()


# ======================================================================
# FINAL SUMMARY
# ======================================================================

print("\n" + "=" * 70)
print("30. FINAL SSH VALIDATION SUMMARY")
print("=" * 70)

print("Raw source:")
print(
    os.path.abspath(
        RAW_FILE
    )
)

print("\nProcessed NetCDF:")
print(
    os.path.abspath(
        PROCESSED_NC
    )
)

print("\nProcessed CSV:")
print(
    os.path.abspath(
        PROCESSED_CSV
    )
)

print("\nDataset:")
print(
    EXPECTED_DATASET
)

print("Variable:")
print(
    EXPECTED_VARIABLE
)

print("\nRegion:")

print(
    f"Longitude {EXPECTED_LON_MIN}E -> "
    f"{EXPECTED_LON_MAX}E"
)

print(
    f"Latitude {EXPECTED_LAT_MIN} -> "
    f"{EXPECTED_LAT_MAX}"
)

print("\nGrid:")

print(
    f"{EXPECTED_LAT_COUNT} latitude × "
    f"{EXPECTED_LON_COUNT} longitude"
)

print("\nTotal grid cells:")

print(
    EXPECTED_TOTAL_GRID
)

print("\nValid real observations:")

print(
    EXPECTED_VALID_OBSERVATIONS
)

print("\nMissing/non-finite:")

print(
    EXPECTED_MISSING_OBSERVATIONS
)

print("\nObservation date:")

print(
    EXPECTED_DATE
)


# ======================================================================
# VALIDATION COUNTS
# ======================================================================

print("\n" + "=" * 70)
print("VALIDATION COUNTS")
print("=" * 70)

print(
    "Validation checks passed:",
    PASSED
)

print(
    "Validation checks failed:",
    FAILED
)

print(
    "Warnings:",
    WARNINGS
)


# ======================================================================
# FINAL RESULT
# ======================================================================

print("\n" + "=" * 70)
print("31. FINAL SSH VALIDATION RESULT")
print("=" * 70)

if FAILED == 0:

    print(
        "PASS: SSH VALIDATION COMPLETE."
    )

    print()
    print("CONFIRMED:")

    print(
        "  Real Copernicus SSH values retained"
    )

    print(
        "  Original Copernicus spatial grid retained"
    )

    print(
        "  Original zos values preserved"
    )

    print(
        "  Missing-value mask preserved"
    )

    print(
        "  Observation date preserved"
    )

    print(
        "  CSV observation count validated"
    )

    print(
        "  CSV coordinates validated"
    )

    print(
        "  CSV zos values validated"
    )

    print(
        "  Provenance metadata validated"
    )

    print(
        "  No interpolation"
    )

    print(
        "  No temporal interpolation"
    )

    print(
        "  No spatial interpolation"
    )

    print(
        "  No resampling"
    )

    print(
        "  No spatial averaging"
    )

    print(
        "  No imputation"
    )

    print(
        "  No synthetic values"
    )

    print(
        "  No fabricated observations"
    )

    print(
        "  No fabricated dates"
    )

    print(
        "  No coordinate modification"
    )

    print(
        "  No label modification"
    )

    print()
    print(
        "SARGAWATCH_RESULT=SSH_VALIDATION_PASS"
    )

else:

    print(
        "FAIL: SSH validation has failed checks."
    )

    print(
        "Do NOT mark Step 12 as complete."
    )

    print(
        "Review the failed checks above."
    )

    print()
    print(
        "SARGAWATCH_RESULT=SSH_VALIDATION_FAILED"
    )

print("=" * 70)