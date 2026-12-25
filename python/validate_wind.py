"""
======================================================================
SARGAWATCH STEP 18
WIND DATA VALIDATION
======================================================================

PURPOSE
-------
Validate the REAL wind dataset produced by Step 16 and Step 17.

SOURCE
------
Copernicus Marine ASCAT wind dataset

Dataset:
cmems_obs-wind_glo_phy_nrt_l3-metopb-ascat-asc-0.125deg_P1D-i

REGION
------
Requested:
Longitude: 40E to 120E
Latitude : -30N to 30N

IMPORTANT:
The ASCAT source uses a native grid:
Latitude : approximately -29.9375 to 29.9375
Longitude: approximately 40.0625 to 119.9375

The native boundary difference is accepted.
NO extrapolation or artificial boundary filling is performed.

SCIENTIFIC SAFETY
-----------------
NO synthetic values
NO imputation
NO interpolation
NO temporal interpolation
NO spatial averaging
NO resampling
NO coordinate modification
NO fabricated observations

VALIDATES
---------
Raw input
Processed NetCDF
Processed CSV
Raw -> processed preservation
Missing masks
Derived wind speed
Derived wind direction
CSV consistency
Provenance
Observation date
Native coordinate preservation
Scientific-safety metadata

IMPORTANT FILL-VALUE HANDLING
-----------------------------
The source ASCAT file contains a fill/sentinel value of -32767
for missing wind observations.

The validator masks the source fill value BEFORE comparing
raw and processed data.

This is required because a finite numeric sentinel must not
be treated as a real observation.
======================================================================
"""

import os
import sys

import numpy as np
import pandas as pd
import xarray as xr


# ======================================================================
# CONFIGURATION
# ======================================================================

RAW_FILE = (
    "datasets/wind/indian_ocean_wind.nc"
)

PROCESSED_FILE = (
    "processed_data/indian_ocean_wind_processed.nc"
)

CSV_FILE = (
    "processed_data/sargawatch_grid_wind.csv"
)

SOURCE_DATASET = (
    "cmems_obs-wind_glo_phy_nrt_l3-metopb-ascat-asc-0.125deg_P1D-i"
)

MIN_LON = 40.0
MAX_LON = 120.0

MIN_LAT = -30.0
MAX_LAT = 30.0

# Native ASCAT grid tolerance.
BOUNDARY_TOLERANCE = 0.2

# Source ASCAT fill/sentinel.
SOURCE_FILL_VALUE = -32767.0

# Numerical tolerance for deterministic derived quantities.
DERIVED_TOLERANCE = 1e-12


# ======================================================================
# COUNTERS
# ======================================================================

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


def WARNING(message):
    global warnings
    warnings += 1
    print(f"WARNING: {message}")


# ======================================================================
# HELPER FUNCTIONS
# ======================================================================

def source_valid_mask(values):
    """
    Return mask of REAL source observations.

    A source value is valid only when:
    - finite
    - not equal to the known source fill/sentinel value

    No replacement/imputation is performed.
    """
    values = np.asarray(values, dtype=float)

    return (
        np.isfinite(values)
        &
        (values != SOURCE_FILL_VALUE)
    )


def masked_source_values(values):
    """
    Convert source fill/sentinel cells to NaN ONLY for validation.

    This is masking, not imputation.
    """
    values = np.asarray(values, dtype=float).copy()

    invalid = (
        ~np.isfinite(values)
        |
        (values == SOURCE_FILL_VALUE)
    )

    values[invalid] = np.nan

    return values


def maximum_finite_difference(a, b):
    """
    Compare two arrays only where both values are finite.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    both_valid = (
        np.isfinite(a)
        &
        np.isfinite(b)
    )

    if not np.any(both_valid):
        return 0.0

    difference = np.abs(
        a[both_valid] - b[both_valid]
    )

    return float(np.max(difference))


def compare_masks(source_values, processed_values):
    """
    Compare source-valid mask against processed-valid mask.
    """
    source_mask = source_valid_mask(source_values)

    processed_values = np.asarray(
        processed_values,
        dtype=float
    )

    processed_mask = np.isfinite(
        processed_values
    )

    return int(
        np.count_nonzero(
            source_mask != processed_mask
        )
    )


# ======================================================================
# HEADER
# ======================================================================

print("=" * 70)
print("SARGAWATCH STEP 18")
print("WIND DATA VALIDATION")
print("=" * 70)


# ======================================================================
# 1. FILE CHECKS
# ======================================================================

print()
print("1. Checking required files...")
print("-" * 70)

for file_path in [
    RAW_FILE,
    PROCESSED_FILE,
    CSV_FILE
]:

    if os.path.exists(file_path):

        size = os.path.getsize(file_path)

        if size > 0:

            PASS(
                f"File exists and is non-empty: {file_path}"
            )

        else:

            FAIL(
                f"File is empty: {file_path}"
            )

    else:

        FAIL(
            f"Required file missing: {file_path}"
        )


if failed > 0:

    print()
    print("Cannot continue because required files are missing.")
    print("SARGAWATCH_RESULT=WIND_VALIDATION_FAILED")
    sys.exit(1)


# ======================================================================
# 2. OPEN RAW DATASET
# ======================================================================

print()
print("2. Opening raw wind dataset...")
print("-" * 70)

try:

    raw = xr.open_dataset(
        RAW_FILE,
        engine="netcdf4"
    )

    PASS(
        "Raw wind NetCDF opened successfully."
    )

except Exception as error:

    FAIL(
        f"Could not open raw wind NetCDF: {error}"
    )

    sys.exit(1)


# ======================================================================
# 3. OPEN PROCESSED DATASET
# ======================================================================

print()
print("3. Opening processed wind dataset...")
print("-" * 70)

try:

    processed = xr.open_dataset(
        PROCESSED_FILE,
        engine="netcdf4"
    )

    PASS(
        "Processed wind NetCDF opened successfully."
    )

except Exception as error:

    FAIL(
        f"Could not open processed wind NetCDF: {error}"
    )

    raw.close()
    sys.exit(1)


# ======================================================================
# 4. RAW VARIABLES
# ======================================================================

print()
print("4. Checking raw wind variables...")
print("-" * 70)

print(
    "Raw variables:",
    list(raw.data_vars)
)


if "eastward_wind" in raw.data_vars:

    PASS(
        "Raw eastward_wind variable exists."
    )

else:

    FAIL(
        "Raw eastward_wind variable missing."
    )


if "northward_wind" in raw.data_vars:

    PASS(
        "Raw northward_wind variable exists."
    )

else:

    FAIL(
        "Raw northward_wind variable missing."
    )


# ======================================================================
# 5. PROCESSED VARIABLES
# ======================================================================

print()
print("5. Checking processed variables...")
print("-" * 70)

required_processed = [
    "eastward_wind",
    "northward_wind",
    "wind_speed",
    "wind_direction"
]

for variable in required_processed:

    if variable in processed.data_vars:

        PASS(
            f"Processed variable exists: {variable}"
        )

    else:

        FAIL(
            f"Processed variable missing: {variable}"
        )


# ======================================================================
# 6. COORDINATES
# ======================================================================

print()
print("6. Checking coordinates...")
print("-" * 70)

for coordinate in [
    "latitude",
    "longitude"
]:

    if coordinate in raw.coords:

        PASS(
            f"Raw {coordinate} coordinate exists."
        )

    else:

        FAIL(
            f"Raw {coordinate} coordinate missing."
        )


    if coordinate in processed.coords:

        PASS(
            f"Processed {coordinate} coordinate exists."
        )

    else:

        FAIL(
            f"Processed {coordinate} coordinate missing."
        )


lat = np.asarray(
    raw["latitude"].values,
    dtype=float
)

lon = np.asarray(
    raw["longitude"].values,
    dtype=float
)


# ======================================================================
# 7. COORDINATE RANGE
# ======================================================================

print()
print("7. Checking coordinate ranges...")
print("-" * 70)

raw_lat_min = float(np.min(lat))
raw_lat_max = float(np.max(lat))

raw_lon_min = float(np.min(lon))
raw_lon_max = float(np.max(lon))

print(
    f"Latitude : {raw_lat_min} to {raw_lat_max}"
)

print(
    f"Longitude: {raw_lon_min} to {raw_lon_max}"
)


if (
    raw_lat_min >= MIN_LAT - BOUNDARY_TOLERANCE
    and
    raw_lat_max <= MAX_LAT + BOUNDARY_TOLERANCE
):

    PASS(
        "Latitude range is within the requested region."
    )

else:

    FAIL(
        "Latitude range outside expected region."
    )


if (
    raw_lon_min >= MIN_LON - BOUNDARY_TOLERANCE
    and
    raw_lon_max <= MAX_LON + BOUNDARY_TOLERANCE
):

    PASS(
        "Longitude range is within the requested region."
    )

else:

    FAIL(
        "Longitude range outside expected region."
    )


# Native-grid boundary information.
if (
    abs(raw_lat_min - MIN_LAT) > 1e-9
    or
    abs(raw_lat_max - MAX_LAT) > 1e-9
    or
    abs(raw_lon_min - MIN_LON) > 1e-9
    or
    abs(raw_lon_max - MAX_LON) > 1e-9
):

    WARNING(
        "Wind dataset uses native ASCAT boundaries rather than "
        "exact requested boundary coordinates. No extrapolation "
        "or artificial boundary filling is performed."
    )


# ======================================================================
# 8. DIMENSIONS
# ======================================================================

print()
print("8. Checking dimensions...")
print("-" * 70)

print("Raw dimensions:")
print(raw.sizes)

print()
print("Processed dimensions:")
print(processed.sizes)


if "time" not in raw.dims:

    FAIL(
        "Raw dataset has no time dimension."
    )

elif raw.sizes["time"] < 1:

    FAIL(
        "Raw dataset contains no time observations."
    )

else:

    PASS(
        f"Raw time dimension exists: {raw.sizes['time']}"
    )


raw_u = raw[
    "eastward_wind"
].isel(
    time=0,
    drop=True
)

raw_v = raw[
    "northward_wind"
].isel(
    time=0,
    drop=True
)


processed_u = processed[
    "eastward_wind"
]

processed_v = processed[
    "northward_wind"
]

processed_speed = processed[
    "wind_speed"
]

processed_direction = processed[
    "wind_direction"
]


if raw_u.shape == processed_u.shape:

    PASS(
        f"U shape preserved: {raw_u.shape}"
    )

else:

    FAIL(
        f"U shape changed: raw={raw_u.shape}, "
        f"processed={processed_u.shape}"
    )


if raw_v.shape == processed_v.shape:

    PASS(
        f"V shape preserved: {raw_v.shape}"
    )

else:

    FAIL(
        f"V shape changed: raw={raw_v.shape}, "
        f"processed={processed_v.shape}"
    )


if processed_speed.shape == raw_u.shape:

    PASS(
        "Wind-speed shape matches source grid."
    )

else:

    FAIL(
        "Wind-speed shape does not match source grid."
    )


if processed_direction.shape == raw_u.shape:

    PASS(
        "Wind-direction shape matches source grid."
    )

else:

    FAIL(
        "Wind-direction shape does not match source grid."
    )


# ======================================================================
# 9. OBSERVATION DATE
# ======================================================================

print()
print("9. Checking actual observation date...")
print("-" * 70)

raw_time = np.atleast_1d(
    raw["time"].values
)

processed_date = processed.attrs.get(
    "observation_date",
    None
)

print(
    "Raw time coordinate:",
    raw_time
)

print(
    "Processed observation_date:",
    processed_date
)

actual_raw_date = None

if len(raw_time) == 1:

    try:

        actual_raw_date = pd.Timestamp(
            raw_time[0]
        ).strftime("%Y-%m-%d")

        print(
            f"Actual raw observation date: "
            f"{actual_raw_date}"
        )

        if processed_date == actual_raw_date:

            PASS(
                "Processed observation date matches raw observation date."
            )

        else:

            FAIL(
                "Processed observation date does not match "
                "raw observation date."
            )

    except Exception as error:

        FAIL(
            f"Could not decode raw observation date: {error}"
        )

else:

    WARNING(
        "Raw dataset contains multiple time coordinates."
    )


# ======================================================================
# 10. LOAD RAW AND PROCESSED U/V
# ======================================================================

print()
print("10. Loading raw and processed U/V...")
print("-" * 70)

raw_u_values = np.asarray(
    raw_u.values,
    dtype=float
)

raw_v_values = np.asarray(
    raw_v.values,
    dtype=float
)

processed_u_values = np.asarray(
    processed_u.values,
    dtype=float
)

processed_v_values = np.asarray(
    processed_v.values,
    dtype=float
)


print(
    f"Raw U total cells: {raw_u_values.size:,}"
)

print(
    f"Raw V total cells: {raw_v_values.size:,}"
)


# ======================================================================
# 11. SOURCE FILL / MISSING VALUE AUDIT
# ======================================================================

print()
print("11. Checking source fill/sentinel values...")
print("-" * 70)

raw_u_finite = np.isfinite(
    raw_u_values
)

raw_v_finite = np.isfinite(
    raw_v_values
)

raw_u_fill = (
    raw_u_values == SOURCE_FILL_VALUE
)

raw_v_fill = (
    raw_v_values == SOURCE_FILL_VALUE
)

raw_u_valid = source_valid_mask(
    raw_u_values
)

raw_v_valid = source_valid_mask(
    raw_v_values
)

raw_u_missing = ~raw_u_valid
raw_v_missing = ~raw_v_valid


print(
    f"Source U finite cells       : "
    f"{np.count_nonzero(raw_u_finite):,}"
)

print(
    f"Source U fill/sentinel cells: "
    f"{np.count_nonzero(raw_u_fill):,}"
)

print(
    f"Source U valid observations : "
    f"{np.count_nonzero(raw_u_valid):,}"
)

print(
    f"Source U missing observations: "
    f"{np.count_nonzero(raw_u_missing):,}"
)

print()

print(
    f"Source V finite cells       : "
    f"{np.count_nonzero(raw_v_finite):,}"
)

print(
    f"Source V fill/sentinel cells: "
    f"{np.count_nonzero(raw_v_fill):,}"
)

print(
    f"Source V valid observations : "
    f"{np.count_nonzero(raw_v_valid):,}"
)

print(
    f"Source V missing observations: "
    f"{np.count_nonzero(raw_v_missing):,}"
)


if np.count_nonzero(raw_u_valid) > 0:

    PASS(
        "Real eastward-wind observations exist after "
        "masking the source fill value."
    )

else:

    FAIL(
        "No real eastward-wind observations found."
    )


if np.count_nonzero(raw_v_valid) > 0:

    PASS(
        "Real northward-wind observations exist after "
        "masking the source fill value."
    )

else:

    FAIL(
        "No real northward-wind observations found."
    )


# ======================================================================
# 12. RAW → PROCESSED VALUE COMPARISON
# ======================================================================

print()
print("12. Raw → processed U/V verification...")
print("-" * 70)


# IMPORTANT:
# Convert source fill values to NaN ONLY for comparison.
# This does not modify the actual source file.

raw_u_clean = masked_source_values(
    raw_u_values
)

raw_v_clean = masked_source_values(
    raw_v_values
)


u_processed_finite = np.isfinite(
    processed_u_values
)

v_processed_finite = np.isfinite(
    processed_v_values
)


u_mask_difference = compare_masks(
    raw_u_values,
    processed_u_values
)

v_mask_difference = compare_masks(
    raw_v_values,
    processed_v_values
)


u_diff = np.abs(
    raw_u_clean -
    processed_u_values
)

v_diff = np.abs(
    raw_v_clean -
    processed_v_values
)


if np.isfinite(u_diff).any():

    max_u_diff = float(
        np.nanmax(u_diff)
    )

else:

    max_u_diff = 0.0


if np.isfinite(v_diff).any():

    max_v_diff = float(
        np.nanmax(v_diff)
    )

else:

    max_v_diff = 0.0


print(
    f"U missing-mask differences: "
    f"{u_mask_difference}"
)

print(
    f"V missing-mask differences: "
    f"{v_mask_difference}"
)

print(
    f"Maximum U difference: "
    f"{max_u_diff}"
)

print(
    f"Maximum V difference: "
    f"{max_v_diff}"
)


if u_mask_difference == 0:

    PASS(
        "U missing-data mask preserved."
    )

else:

    FAIL(
        "U missing-data mask changed."
    )


if v_mask_difference == 0:

    PASS(
        "V missing-data mask preserved."
    )

else:

    FAIL(
        "V missing-data mask changed."
    )


if max_u_diff <= DERIVED_TOLERANCE:

    PASS(
        "U real values preserved exactly."
    )

else:

    FAIL(
        f"U values changed. Maximum difference={max_u_diff}"
    )


if max_v_diff <= DERIVED_TOLERANCE:

    PASS(
        "V real values preserved exactly."
    )

else:

    FAIL(
        f"V values changed. Maximum difference={max_v_diff}"
    )


# ======================================================================
# 13. PROCESSED MISSING MASK
# ======================================================================

print()
print("13. Checking processed missing-data representation...")
print("-" * 70)

processed_u_missing = ~u_processed_finite
processed_v_missing = ~v_processed_finite


print(
    f"Processed U missing cells: "
    f"{np.count_nonzero(processed_u_missing):,}"
)

print(
    f"Processed V missing cells: "
    f"{np.count_nonzero(processed_v_missing):,}"
)


if (
    np.count_nonzero(processed_u_missing)
    ==
    np.count_nonzero(raw_u_missing)
):

    PASS(
        "Processed U missing-cell count matches source."
    )

else:

    FAIL(
        "Processed U missing-cell count differs from source."
    )


if (
    np.count_nonzero(processed_v_missing)
    ==
    np.count_nonzero(raw_v_missing)
):

    PASS(
        "Processed V missing-cell count matches source."
    )

else:

    FAIL(
        "Processed V missing-cell count differs from source."
    )


# ======================================================================
# 14. GRID COORDINATE COMPARISON
# ======================================================================

print()
print("14. Checking processed coordinates...")
print("-" * 70)

processed_lat = np.asarray(
    processed["latitude"].values,
    dtype=float
)

processed_lon = np.asarray(
    processed["longitude"].values,
    dtype=float
)


if len(lat) == len(processed_lat):

    PASS(
        "Latitude count preserved."
    )

else:

    FAIL(
        "Latitude count changed."
    )


if len(lon) == len(processed_lon):

    PASS(
        "Longitude count preserved."
    )

else:

    FAIL(
        "Longitude count changed."
    )


if len(lat) == len(processed_lat):

    lat_difference = float(
        np.max(
            np.abs(
                lat -
                processed_lat
            )
        )
    )

else:

    lat_difference = np.inf


if len(lon) == len(processed_lon):

    lon_difference = float(
        np.max(
            np.abs(
                lon -
                processed_lon
            )
        )
    )

else:

    lon_difference = np.inf


print(
    f"Maximum latitude difference: "
    f"{lat_difference}"
)

print(
    f"Maximum longitude difference: "
    f"{lon_difference}"
)


if lat_difference == 0:

    PASS(
        "Latitude coordinates preserved exactly."
    )

else:

    FAIL(
        "Latitude coordinates changed."
    )


if lon_difference == 0:

    PASS(
        "Longitude coordinates preserved exactly."
    )

else:

    FAIL(
        "Longitude coordinates changed."
    )


# ======================================================================
# 15. WIND SPEED DERIVATION
# ======================================================================

print()
print("15. Validating wind-speed calculation...")
print("-" * 70)


expected_speed = np.full(
    raw_u_values.shape,
    np.nan,
    dtype=float
)


valid_uv = (
    source_valid_mask(raw_u_values)
    &
    source_valid_mask(raw_v_values)
)


expected_speed[valid_uv] = np.sqrt(
    raw_u_clean[valid_uv] ** 2
    +
    raw_v_clean[valid_uv] ** 2
)


processed_speed_values = np.asarray(
    processed_speed.values,
    dtype=float
)


speed_difference = np.abs(
    expected_speed -
    processed_speed_values
)


if np.isfinite(speed_difference).any():

    max_speed_difference = float(
        np.nanmax(speed_difference)
    )

else:

    max_speed_difference = 0.0


print(
    f"Valid U/V cells: "
    f"{np.count_nonzero(valid_uv):,}"
)

print(
    f"Maximum wind-speed difference: "
    f"{max_speed_difference}"
)


if max_speed_difference <= DERIVED_TOLERANCE:

    PASS(
        "Wind speed is correctly derived from real U/V values."
    )

else:

    FAIL(
        "Wind-speed calculation mismatch."
    )


# Check speed mask separately.
expected_speed_mask = np.isfinite(
    expected_speed
)

processed_speed_mask = np.isfinite(
    processed_speed_values
)

speed_mask_difference = int(
    np.count_nonzero(
        expected_speed_mask
        !=
        processed_speed_mask
    )
)

print(
    f"Wind-speed missing-mask differences: "
    f"{speed_mask_difference}"
)


if speed_mask_difference == 0:

    PASS(
        "Wind-speed missing mask is correct."
    )

else:

    FAIL(
        "Wind-speed missing mask is incorrect."
    )


# ======================================================================
# 16. WIND DIRECTION DERIVATION
# ======================================================================

print()
print("16. Validating wind-direction calculation...")
print("-" * 70)


expected_direction = np.full(
    raw_u_values.shape,
    np.nan,
    dtype=float
)


expected_direction[valid_uv] = (
    np.degrees(
        np.arctan2(
            -raw_u_clean[valid_uv],
            -raw_v_clean[valid_uv]
        )
    )
    +
    360.0
) % 360.0


processed_direction_values = np.asarray(
    processed_direction.values,
    dtype=float
)


direction_difference = np.abs(
    expected_direction -
    processed_direction_values
)


if np.isfinite(direction_difference).any():

    max_direction_difference = float(
        np.nanmax(direction_difference)
    )

else:

    max_direction_difference = 0.0


print(
    f"Maximum wind-direction difference: "
    f"{max_direction_difference}"
)


if max_direction_difference <= DERIVED_TOLERANCE:

    PASS(
        "Wind direction is correctly derived from real U/V values."
    )

else:

    FAIL(
        "Wind-direction calculation mismatch."
    )


# Check direction mask.
expected_direction_mask = np.isfinite(
    expected_direction
)

processed_direction_mask = np.isfinite(
    processed_direction_values
)

direction_mask_difference = int(
    np.count_nonzero(
        expected_direction_mask
        !=
        processed_direction_mask
    )
)

print(
    f"Wind-direction missing-mask differences: "
    f"{direction_mask_difference}"
)


if direction_mask_difference == 0:

    PASS(
        "Wind-direction missing mask is correct."
    )

else:

    FAIL(
        "Wind-direction missing mask is incorrect."
    )


# ======================================================================
# 17. STATISTICS
# ======================================================================

print()
print("17. Checking wind statistics...")
print("-" * 70)


speed_finite_count = int(
    np.count_nonzero(
        np.isfinite(
            processed_speed_values
        )
    )
)

speed_missing_count = int(
    processed_speed_values.size -
    speed_finite_count
)


print(
    f"Total grid cells : "
    f"{processed_speed_values.size:,}"
)

print(
    f"Finite speed     : "
    f"{speed_finite_count:,}"
)

print(
    f"Missing speed    : "
    f"{speed_missing_count:,}"
)


if speed_finite_count > 0:

    speed_min = float(
        np.nanmin(
            processed_speed_values
        )
    )

    speed_max = float(
        np.nanmax(
            processed_speed_values
        )
    )

    speed_mean = float(
        np.nanmean(
            processed_speed_values
        )
    )

    print(
        f"Minimum speed: {speed_min} m/s"
    )

    print(
        f"Maximum speed: {speed_max} m/s"
    )

    print(
        f"Mean speed   : {speed_mean} m/s"
    )

    PASS(
        "Finite wind-speed observations exist."
    )

else:

    FAIL(
        "No finite wind-speed observations."
    )


# ======================================================================
# 18. WIND DIRECTION RANGE
# ======================================================================

print()
print("18. Checking wind-direction range...")
print("-" * 70)


finite_direction = np.isfinite(
    processed_direction_values
)


if np.any(finite_direction):

    direction_min = float(
        np.nanmin(
            processed_direction_values
        )
    )

    direction_max = float(
        np.nanmax(
            processed_direction_values
        )
    )

    print(
        f"Direction range: "
        f"{direction_min} to {direction_max}"
    )


    if (
        direction_min >= 0.0
        and
        direction_max < 360.0
    ):

        PASS(
            "Wind-direction values are within 0–360 degrees."
        )

    else:

        FAIL(
            "Wind-direction values outside valid range."
        )

else:

    FAIL(
        "No finite wind-direction values."
    )


# ======================================================================
# 19. CSV CHECK
# ======================================================================

print()
print("19. Checking wind CSV...")
print("-" * 70)


try:

    df = pd.read_csv(
        CSV_FILE
    )

    PASS(
        "Wind CSV opened successfully."
    )

except Exception as error:

    FAIL(
        f"Could not open wind CSV: {error}"
    )

    df = None


if df is not None:

    required_columns = [
        "observation_date",
        "latitude",
        "longitude",
        "wind_speed",
        "wind_direction"
    ]

    for column in required_columns:

        if column in df.columns:

            PASS(
                f"CSV column exists: {column}"
            )

        else:

            FAIL(
                f"CSV column missing: {column}"
            )


    print(
        f"CSV rows: {len(df):,}"
    )


# ======================================================================
# 20. CSV DATE
# ======================================================================

if (
    df is not None
    and
    "observation_date" in df.columns
):

    csv_dates = (
        df["observation_date"]
        .astype(str)
        .unique()
    )

    print(
        "CSV observation dates:",
        csv_dates
    )


    if len(csv_dates) == 1:

        csv_date = csv_dates[0]

        if processed_date == csv_date:

            PASS(
                "CSV observation date matches processed date."
            )

        else:

            FAIL(
                "CSV observation date does not match processed date."
            )

    else:

        FAIL(
            "CSV contains multiple observation dates."
        )


# ======================================================================
# 21. CSV COORDINATE RANGE
# ======================================================================

if (
    df is not None
    and
    "latitude" in df.columns
    and
    "longitude" in df.columns
):

    csv_lat = df[
        "latitude"
    ].to_numpy(
        dtype=float
    )

    csv_lon = df[
        "longitude"
    ].to_numpy(
        dtype=float
    )


    if (
        np.min(csv_lat)
        >=
        MIN_LAT - BOUNDARY_TOLERANCE
        and
        np.max(csv_lat)
        <=
        MAX_LAT + BOUNDARY_TOLERANCE
    ):

        PASS(
            "CSV latitude range is valid."
        )

    else:

        FAIL(
            "CSV latitude range is invalid."
        )


    if (
        np.min(csv_lon)
        >=
        MIN_LON - BOUNDARY_TOLERANCE
        and
        np.max(csv_lon)
        <=
        MAX_LON + BOUNDARY_TOLERANCE
    ):

        PASS(
            "CSV longitude range is valid."
        )

    else:

        FAIL(
            "CSV longitude range is invalid."
        )


# ======================================================================
# 22. CSV WIND SPEED
# ======================================================================

csv_speed = None
csv_direction = None

if (
    df is not None
    and
    "wind_speed" in df.columns
):

    csv_speed = df[
        "wind_speed"
    ].to_numpy(
        dtype=float
    )


    if np.all(
        np.isfinite(csv_speed)
    ):

        PASS(
            "All CSV wind-speed observations are finite."
        )

    else:

        FAIL(
            "CSV contains non-finite wind-speed values."
        )


# ======================================================================
# 23. CSV VALUE MATCH
# ======================================================================

print()
print("23. Comparing CSV wind-speed values...")
print("-" * 70)


if (
    df is not None
    and
    csv_speed is not None
):

    nc_speed_flat = (
        processed_speed_values
        .ravel()
    )

    nc_valid = np.isfinite(
        nc_speed_flat
    )

    nc_speed_valid = (
        nc_speed_flat[nc_valid]
    )


    if len(csv_speed) == len(
        nc_speed_valid
    ):

        # CSV row order is not assumed to match NetCDF
        # flatten order. Compare sorted real values.

        csv_sorted = np.sort(
            csv_speed
        )

        nc_sorted = np.sort(
            nc_speed_valid
        )


        if np.allclose(
            csv_sorted,
            nc_sorted,
            rtol=0,
            atol=DERIVED_TOLERANCE
        ):

            PASS(
                "CSV wind-speed values match "
                "processed NetCDF values."
            )

        else:

            difference = float(
                np.max(
                    np.abs(
                        csv_sorted -
                        nc_sorted
                    )
                )
            )

            FAIL(
                "CSV wind-speed values do not match "
                f"NetCDF. Maximum difference={difference}"
            )

    else:

        FAIL(
            "CSV row count does not match finite "
            "NetCDF wind-speed observations."
        )


# ======================================================================
# 24. CSV WIND DIRECTION
# ======================================================================

if (
    df is not None
    and
    "wind_direction" in df.columns
):

    csv_direction = df[
        "wind_direction"
    ].to_numpy(
        dtype=float
    )


    if np.all(
        np.isfinite(csv_direction)
    ):

        PASS(
            "All CSV wind-direction observations are finite."
        )

    else:

        FAIL(
            "CSV contains non-finite wind-direction values."
        )


# ======================================================================
# 25. CSV DIRECTION VALUE MATCH
# ======================================================================

print()
print("25. Comparing CSV wind-direction values...")
print("-" * 70)


if csv_direction is not None:

    nc_direction_flat = (
        processed_direction_values
        .ravel()
    )

    nc_direction_valid = (
        nc_direction_flat[
            np.isfinite(nc_direction_flat)
        ]
    )


    if len(csv_direction) == len(
        nc_direction_valid
    ):

        csv_direction_sorted = np.sort(
            csv_direction
        )

        nc_direction_sorted = np.sort(
            nc_direction_valid
        )


        if np.allclose(
            csv_direction_sorted,
            nc_direction_sorted,
            rtol=0,
            atol=DERIVED_TOLERANCE
        ):

            PASS(
                "CSV wind-direction values match "
                "processed NetCDF values."
            )

        else:

            difference = float(
                np.max(
                    np.abs(
                        csv_direction_sorted -
                        nc_direction_sorted
                    )
                )
            )

            FAIL(
                "CSV wind-direction values do not match "
                f"NetCDF. Maximum difference={difference}"
            )

    else:

        FAIL(
            "CSV row count does not match finite "
            "NetCDF wind-direction observations."
        )


# ======================================================================
# 26. CSV ROW COUNT
# ======================================================================

print()
print("26. Checking CSV observation count...")
print("-" * 70)


expected_csv_count = int(
    np.count_nonzero(
        expected_speed_mask
    )
)


if (
    df is not None
    and
    len(df) == expected_csv_count
):

    PASS(
        "CSV contains exactly the real wind observations."
    )

elif df is not None:

    FAIL(
        f"CSV row count differs from expected real "
        f"observations: CSV={len(df):,}, "
        f"expected={expected_csv_count:,}"
    )


# ======================================================================
# 27. CSV DUPLICATE COORDINATES
# ======================================================================

print()
print("27. Checking CSV duplicate coordinates...")
print("-" * 70)


if (
    df is not None
    and
    "latitude" in df.columns
    and
    "longitude" in df.columns
):

    duplicate_count = int(
        df.duplicated(
            subset=[
                "latitude",
                "longitude"
            ]
        ).sum()
    )

    print(
        f"Duplicate latitude/longitude rows: "
        f"{duplicate_count:,}"
    )


    if duplicate_count == 0:

        PASS(
            "CSV contains no duplicate grid coordinates."
        )

    else:

        FAIL(
            "CSV contains duplicate grid coordinates."
        )


# ======================================================================
# 28. PROVENANCE
# ======================================================================

print()
print("28. Checking provenance...")
print("-" * 70)


source_attr = processed.attrs.get(
    "source_dataset",
    ""
)


if SOURCE_DATASET in str(source_attr):

    PASS(
        "Processed dataset contains correct source dataset."
    )

else:

    FAIL(
        "Source dataset provenance missing or incorrect."
    )


if "observation_date" in processed.attrs:

    PASS(
        "Processed dataset contains observation_date."
    )

else:

    FAIL(
        "Processed dataset missing observation_date."
    )


if "observation_time" in processed.attrs:

    PASS(
        "Processed dataset contains observation_time."
    )

else:

    FAIL(
        "Processed dataset missing observation_time."
    )


# ======================================================================
# 29. SCIENTIFIC SAFETY METADATA
# ======================================================================

print()
print("29. Checking scientific-safety metadata...")
print("-" * 70)


processing_text = str(
    processed.attrs.get(
        "processing",
        ""
    )
).lower()


required_safety_phrases = [
    "no interpolation",
    "no imputation",
    "no spatial averaging",
    "no temporal interpolation",
    "no resampling"
]


for phrase in required_safety_phrases:

    if phrase in processing_text:

        PASS(
            f"Safety metadata contains: {phrase}"
        )

    else:

        FAIL(
            f"Safety metadata missing: {phrase}"
        )


# ======================================================================
# 30. SOURCE DATASET PROVENANCE ATTRIBUTE
# ======================================================================

print()
print("30. Checking source fill-value provenance...")
print("-" * 70)


fill_metadata_text = (
    str(
        raw["eastward_wind"].attrs
    )
    +
    str(
        raw["northward_wind"].attrs
    )
)


if (
    SOURCE_FILL_VALUE == -32767.0
    and
    "-32767" in fill_metadata_text
):

    PASS(
        "Source ASCAT fill/sentinel value -32767 is "
        "documented in raw variable metadata."
    )

else:

    WARNING(
        "Raw variable metadata does not explicitly expose "
        "the -32767 fill value; validator still applies the "
        "known ASCAT source sentinel."
    )


# ======================================================================
# 31. FINAL GRID INTEGRITY CHECK
# ======================================================================

print()
print("31. Final grid integrity check...")
print("-" * 70)


if (
    raw_u.shape
    ==
    processed_speed_values.shape
):

    PASS(
        "Raw and processed grids have identical shape."
    )

else:

    FAIL(
        "Raw and processed grid shapes differ."
    )


# ======================================================================
# 32. NO ARTIFICIAL VALUES CHECK
# ======================================================================

print()
print("32. Checking for invalid artificial wind values...")
print("-" * 70)


processed_speed_valid = (
    np.isfinite(processed_speed_values)
)

processed_direction_valid = (
    np.isfinite(processed_direction_values)
)


if np.any(processed_speed_valid):

    speed_values = (
        processed_speed_values[
            processed_speed_valid
        ]
    )

    if np.all(
        speed_values >= 0.0
    ):

        PASS(
            "All finite wind-speed values are physically "
            "non-negative."
        )

    else:

        FAIL(
            "Negative finite wind-speed values detected."
        )


if np.any(processed_direction_valid):

    direction_values = (
        processed_direction_values[
            processed_direction_valid
        ]
    )

    if np.all(
        (
            direction_values >= 0.0
        )
        &
        (
            direction_values < 360.0
        )
    ):

        PASS(
            "All finite wind-direction values are within "
            "the valid circular range."
        )

    else:

        FAIL(
            "Invalid finite wind-direction values detected."
        )


# ======================================================================
# CLOSE FILES
# ======================================================================

raw.close()
processed.close()


# ======================================================================
# FINAL SUMMARY
# ======================================================================

print()
print("=" * 70)
print("WIND VALIDATION SUMMARY")
print("=" * 70)

print(
    f"Passed : {passed}"
)

print(
    f"Failed : {failed}"
)

print(
    f"Warnings: {warnings}"
)

print()

print(
    "Actual downloaded observation date:",
    actual_raw_date if actual_raw_date is not None else "UNKNOWN"
)

print(
    "Processed observation date:",
    processed_date
)


# ======================================================================
# FINAL RESULT
# ======================================================================

if failed == 0:

    print()
    print("=" * 70)
    print("WIND VALIDATION PASSED")
    print("=" * 70)

    print()
    print(
        "SARGAWATCH_RESULT=WIND_VALIDATION_PASS"
    )

else:

    print()
    print("=" * 70)
    print("WIND VALIDATION FAILED")
    print("=" * 70)

    print()
    print(
        "SARGAWATCH_RESULT=WIND_VALIDATION_FAILED"
    )


print("=" * 70)


# Do not hide validation failure from shell.
if failed > 0:
    sys.exit(1)