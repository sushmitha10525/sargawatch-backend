"""
======================================================================
SARGAWATCH WAVE HEIGHT VALIDATION
======================================================================

PURPOSE
-------
Independently validate the Wave Height source and processed datasets.

SOURCE DATASET
--------------
CMEMS Global Ocean Waves Reanalysis

Dataset ID:
cmems_mod_glo_wav_my_0.2deg_PT3H-i

Variable:
VHM0

SCIENTIFIC SAFETY RULES
-----------------------
NO synthetic values
NO imputation
NO interpolation
NO temporal interpolation
NO spatial averaging
NO resampling
NO coordinate modification
NO fabricated observations
NO fabricated dates
NO label creation

VALIDATION
----------
1. Raw source file
2. Raw variables
3. Coordinates
4. Time
5. VHM0 metadata
6. Fill-value handling
7. Scale-factor decoding
8. Processed file
9. Exact grid preservation
10. Exact missing-mask preservation
11. Exact numerical reconstruction
12. Provenance
13. Scientific safety metadata

HDF5 MODE
---------
Uses h5py only.
Does NOT use xarray/netCDF4.
======================================================================
"""

import os
import h5py
import numpy as np


# =====================================================================
# CONFIGURATION
# =====================================================================

SOURCE_FILE = os.path.join(
    "datasets",
    "waves",
    "indian_ocean_wave_height.nc"
)

PROCESSED_FILE = os.path.join(
    "processed_data",
    "indian_ocean_wave_height_processed.nc"
)

MAP_FILE = os.path.join(
    "processed_data",
    "indian_ocean_wave_height_map.png"
)

EXPECTED_DATASET_ID = (
    "cmems_mod_glo_wav_my_0.2deg_PT3H-i"
)

EXPECTED_SOURCE_VARIABLE = "VHM0"

EXPECTED_PROCESSED_VARIABLE = "wave_height"

MIN_LON = 40.0
MAX_LON = 120.0
MIN_LAT = -30.0
MAX_LAT = 30.0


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


def section(number, title):
    print()
    print("=" * 70)
    print(f"{number}. {title}")
    print("=" * 70)


# =====================================================================
# HELPER
# =====================================================================

def scalar_attr(attrs, name, default=None):

    if name not in attrs:
        return default

    value = attrs[name]

    if isinstance(value, np.ndarray):

        if value.size == 0:
            return default

        value = value.flat[0]

    return value


def decode_time_hours_since_1950(raw_time):

    """
    Decode the specific source time representation used by this dataset.

    Expected:
        hours since 1950-01-01
        gregorian
    """

    from datetime import datetime, timedelta

    value = float(raw_time)

    epoch = datetime(
        1950,
        1,
        1
    )

    return epoch + timedelta(
        hours=value
    )


# =====================================================================
# HEADER
# =====================================================================

print("=" * 70)
print(" SARGAWATCH WAVE HEIGHT VALIDATION")
print(" HDF5 MODE - INDEPENDENT REAL-DATA VALIDATION")
print("=" * 70)


# =====================================================================
# 1. FILE EXISTENCE
# =====================================================================

section(
    1,
    "CHECKING REQUIRED FILES"
)

if os.path.exists(SOURCE_FILE):

    source_size = os.path.getsize(
        SOURCE_FILE
    )

    if source_size > 0:

        PASS(
            f"Raw source exists: {SOURCE_FILE}"
        )

        print(
            f"Source size: {source_size:,} bytes"
        )

    else:

        FAIL(
            "Raw source file is empty."
        )

else:

    FAIL(
        f"Raw source file not found: {SOURCE_FILE}"
    )


if os.path.exists(PROCESSED_FILE):

    processed_size = os.path.getsize(
        PROCESSED_FILE
    )

    if processed_size > 0:

        PASS(
            f"Processed file exists: {PROCESSED_FILE}"
        )

        print(
            f"Processed size: {processed_size:,} bytes"
        )

    else:

        FAIL(
            "Processed Wave file is empty."
        )

else:

    FAIL(
        f"Processed file not found: {PROCESSED_FILE}"
    )


if os.path.exists(MAP_FILE):

    map_size = os.path.getsize(
        MAP_FILE
    )

    if map_size > 0:

        PASS(
            f"Wave map exists: {MAP_FILE}"
        )

    else:

        WARN(
            "Wave map exists but is empty."
        )

else:

    WARN(
        "Wave map not found."
    )


if failed > 0:

    print()
    print(
        "Cannot continue because required files are missing."
    )

    print(
        f"SARGAWATCH_RESULT=WAVE_VALIDATION_FAIL"
    )

    raise SystemExit(1)


# =====================================================================
# 2. OPEN RAW SOURCE
# =====================================================================

section(
    2,
    "OPENING RAW WAVE SOURCE"
)

try:

    source = h5py.File(
        SOURCE_FILE,
        "r"
    )

    PASS(
        "Raw Wave source opened successfully with HDF5."
    )

except Exception as error:

    FAIL(
        f"Could not open raw Wave source: {error}"
    )

    print(
        "\nSARGAWATCH_RESULT=WAVE_VALIDATION_FAIL"
    )

    raise SystemExit(1)


# =====================================================================
# 3. RAW DATASETS
# =====================================================================

section(
    3,
    "CHECKING RAW DATASETS"
)

required_raw = [
    "VHM0",
    "latitude",
    "longitude",
    "time"
]

print(
    "Root datasets:"
)

print(
    list(source.keys())
)

for name in required_raw:

    if name in source:

        PASS(
            f"Raw dataset exists: {name}"
        )

    else:

        FAIL(
            f"Missing raw dataset: {name}"
        )


# =====================================================================
# 4. RAW COORDINATES
# =====================================================================

section(
    4,
    "VALIDATING RAW COORDINATES"
)

latitude = np.asarray(
    source["latitude"][:],
    dtype=np.float64
)

longitude = np.asarray(
    source["longitude"][:],
    dtype=np.float64
)

print(
    "Latitude shape:",
    latitude.shape
)

print(
    "Longitude shape:",
    longitude.shape
)

print(
    "Latitude range:",
    np.min(latitude),
    "to",
    np.max(latitude)
)

print(
    "Longitude range:",
    np.min(longitude),
    "to",
    np.max(longitude)
)


if np.all(np.isfinite(latitude)):

    PASS(
        "All latitude coordinates are finite."
    )

else:

    FAIL(
        "Latitude contains non-finite values."
    )


if np.all(np.isfinite(longitude)):

    PASS(
        "All longitude coordinates are finite."
    )

else:

    FAIL(
        "Longitude contains non-finite values."
    )


if (
    np.isclose(np.min(latitude), MIN_LAT)
    and
    np.isclose(np.max(latitude), MAX_LAT)
):

    PASS(
        "Latitude exactly matches configured region."
    )

else:

    FAIL(
        "Latitude does not match configured region."
    )


if (
    np.isclose(np.min(longitude), MIN_LON)
    and
    np.isclose(np.max(longitude), MAX_LON)
):

    PASS(
        "Longitude exactly matches configured region."
    )

else:

    FAIL(
        "Longitude does not match configured region."
    )


# =====================================================================
# 5. RAW GRID
# =====================================================================

section(
    5,
    "VALIDATING RAW GRID"
)

vhm0 = source["VHM0"]

raw_shape = vhm0.shape

expected_shape = (
    1,
    len(latitude),
    len(longitude)
)

print(
    "VHM0 shape:",
    raw_shape
)

print(
    "Expected shape:",
    expected_shape
)


if raw_shape == expected_shape:

    PASS(
        "Raw VHM0 shape exactly matches time × latitude × longitude."
    )

else:

    FAIL(
        "Raw VHM0 shape does not match source coordinates."
    )


# =====================================================================
# 6. RAW TIME
# =====================================================================

section(
    6,
    "VALIDATING RAW TIME"
)

raw_time = np.asarray(
    source["time"][:]
)

time_units = source["time"].attrs.get(
    "units",
    None
)

calendar = source["time"].attrs.get(
    "calendar",
    None
)

print(
    "Raw time:",
    raw_time
)

print(
    "Units:",
    time_units
)

print(
    "Calendar:",
    calendar
)


if raw_time.size == 1:

    PASS(
        "Exactly one source time observation is present."
    )

else:

    FAIL(
        f"Unexpected source time count: {raw_time.size}"
    )


if str(time_units) == "hours since 1950-01-01":

    PASS(
        "Time units match source metadata."
    )

else:

    WARN(
        f"Unexpected time units: {time_units}"
    )


if str(calendar) == "gregorian":

    PASS(
        "Calendar matches source metadata."
    )

else:

    WARN(
        f"Unexpected calendar: {calendar}"
    )


try:

    decoded_time = decode_time_hours_since_1950(
        raw_time[0]
    )

    print(
        "Decoded source time:",
        decoded_time.isoformat()
    )

    PASS(
        "Source time successfully decoded."
    )

except Exception as error:

    FAIL(
        f"Could not decode source time: {error}"
    )


# =====================================================================
# 7. VHM0 METADATA
# =====================================================================

section(
    7,
    "VALIDATING RAW VHM0 METADATA"
)

fill_value = scalar_attr(
    vhm0.attrs,
    "_FillValue",
    None
)

scale_factor = scalar_attr(
    vhm0.attrs,
    "scale_factor",
    1.0
)

add_offset = scalar_attr(
    vhm0.attrs,
    "add_offset",
    0.0
)

units = vhm0.attrs.get(
    "units",
    None
)

standard_name = vhm0.attrs.get(
    "standard_name",
    None
)

long_name = vhm0.attrs.get(
    "long_name",
    None
)

print(
    "_FillValue:",
    fill_value
)

print(
    "scale_factor:",
    scale_factor
)

print(
    "add_offset:",
    add_offset
)

print(
    "units:",
    units
)

print(
    "standard_name:",
    standard_name
)

print(
    "long_name:",
    long_name
)


if fill_value is not None:

    PASS(
        "VHM0 has an explicit source fill value."
    )

else:

    FAIL(
        "VHM0 has no source fill value."
    )


if np.isclose(
    float(scale_factor),
    0.01
):

    PASS(
        "VHM0 scale factor = 0.01."
    )

else:

    FAIL(
        f"Unexpected VHM0 scale factor: {scale_factor}"
    )


if np.isclose(
    float(add_offset),
    0.0
):

    PASS(
        "VHM0 add_offset = 0."
    )

else:

    FAIL(
        f"Unexpected VHM0 add_offset: {add_offset}"
    )


if str(units) == "m":

    PASS(
        "VHM0 units are metres."
    )

else:

    FAIL(
        f"Unexpected VHM0 units: {units}"
    )


if str(standard_name) == (
    "sea_surface_wave_significant_height"
):

    PASS(
        "VHM0 standard_name is correct."
    )

else:

    WARN(
        f"Unexpected standard_name: {standard_name}"
    )


# =====================================================================
# 8. RAW VALUE DECODING
# =====================================================================

section(
    8,
    "VALIDATING RAW VHM0 VALUES"
)

raw_values = np.asarray(
    vhm0[:]
)

raw_selected = raw_values[-1]

raw_selected = raw_selected.astype(
    np.float64
)

fill_mask = (
    raw_selected == float(fill_value)
)

fill_count = np.count_nonzero(
    fill_mask
)

total_cells = raw_selected.size

print(
    "Total cells:",
    total_cells
)

print(
    "Source fill cells:",
    fill_count
)


if fill_count > 0:

    PASS(
        "Source fill-value cells are present and identifiable."
    )

else:

    WARN(
        "No fill-value cells were found."
    )


decoded_source = np.full(
    raw_selected.shape,
    np.nan,
    dtype=np.float64
)

source_valid_mask = ~fill_mask

decoded_source[source_valid_mask] = (
    raw_selected[source_valid_mask]
    * float(scale_factor)
    + float(add_offset)
)

valid_values = decoded_source[
    np.isfinite(decoded_source)
]

valid_count = valid_values.size

missing_count = (
    decoded_source.size
    - valid_count
)


print(
    "Valid decoded observations:",
    valid_count
)

print(
    "Missing decoded observations:",
    missing_count
)


if valid_count > 0:

    PASS(
        "Raw source contains real decoded observations."
    )

else:

    FAIL(
        "No valid decoded Wave observations."
    )


# =====================================================================
# 9. RAW PHYSICAL VALUES
# =====================================================================

section(
    9,
    "VALIDATING RAW PHYSICAL WAVE VALUES"
)

if valid_count > 0:

    raw_min = np.min(
        valid_values
    )

    raw_max = np.max(
        valid_values
    )

    raw_mean = np.mean(
        valid_values
    )

    negative_count = np.count_nonzero(
        valid_values < 0
    )

    nonfinite_count = np.count_nonzero(
        ~np.isfinite(valid_values)
    )

    print(
        "Minimum:",
        raw_min,
        "m"
    )

    print(
        "Maximum:",
        raw_max,
        "m"
    )

    print(
        "Mean:",
        raw_mean,
        "m"
    )

    print(
        "Negative count:",
        negative_count
    )

    if negative_count == 0:

        PASS(
            "No negative significant wave heights."
        )

    else:

        FAIL(
            f"Negative wave heights detected: {negative_count}"
        )

    if nonfinite_count == 0:

        PASS(
            "All decoded valid observations are finite."
        )

    else:

        FAIL(
            "Non-finite decoded observations detected."
        )


# =====================================================================
# 10. CLOSE RAW SOURCE
# =====================================================================

source.close()

PASS(
    "Raw Wave source closed."
)


# =====================================================================
# 11. OPEN PROCESSED FILE
# =====================================================================

section(
    10,
    "OPENING PROCESSED WAVE DATASET"
)

try:

    processed = h5py.File(
        PROCESSED_FILE,
        "r"
    )

    PASS(
        "Processed Wave file opened successfully with HDF5."
    )

except Exception as error:

    FAIL(
        f"Could not open processed Wave file: {error}"
    )

    print(
        "\nSARGAWATCH_RESULT=WAVE_VALIDATION_FAIL"
    )

    raise SystemExit(1)


print(
    "Processed root datasets:"
)

print(
    list(processed.keys())
)


# =====================================================================
# 12. PROCESSED VARIABLES
# =====================================================================

section(
    11,
    "CHECKING PROCESSED VARIABLES"
)

required_processed = [
    "wave_height",
    "latitude",
    "longitude",
    "time"
]

for name in required_processed:

    if name in processed:

        PASS(
            f"Processed dataset exists: {name}"
        )

    else:

        FAIL(
            f"Missing processed dataset: {name}"
        )


if failed > 0:

    processed.close()

    print(
        "\nSARGAWATCH_RESULT=WAVE_VALIDATION_FAIL"
    )

    raise SystemExit(1)


# =====================================================================
# 13. PROCESSED COORDINATES
# =====================================================================

section(
    12,
    "VALIDATING PROCESSED COORDINATES"
)

processed_lat = np.asarray(
    processed["latitude"][:],
    dtype=np.float64
)

processed_lon = np.asarray(
    processed["longitude"][:],
    dtype=np.float64
)

print(
    "Processed latitude shape:",
    processed_lat.shape
)

print(
    "Processed longitude shape:",
    processed_lon.shape
)


if np.array_equal(
    processed_lat,
    latitude
):

    PASS(
        "Processed latitude is exactly identical to source latitude."
    )

else:

    FAIL(
        "Processed latitude differs from source."
    )


if np.array_equal(
    processed_lon,
    longitude
):

    PASS(
        "Processed longitude is exactly identical to source longitude."
    )

else:

    FAIL(
        "Processed longitude differs from source."
    )


# =====================================================================
# 14. PROCESSED TIME
# =====================================================================

section(
    13,
    "VALIDATING PROCESSED TIME"
)

processed_time = np.asarray(
    processed["time"][:]
)

print(
    "Processed time:",
    processed_time
)

if processed_time.size == 1:

    PASS(
        "Processed dataset contains one time observation."
    )

else:

    FAIL(
        "Processed dataset contains unexpected time count."
    )


if np.array_equal(
    processed_time,
    raw_time
):

    PASS(
        "Processed time is exactly identical to source time."
    )

else:

    FAIL(
        "Processed time differs from source time."
    )


processed_time_units = processed["time"].attrs.get(
    "units",
    None
)

processed_calendar = processed["time"].attrs.get(
    "calendar",
    None
)


if str(processed_time_units) == str(time_units):

    PASS(
        "Processed time units preserve source units."
    )

else:

    FAIL(
        "Processed time units were modified."
    )


if str(processed_calendar) == str(calendar):

    PASS(
        "Processed calendar preserves source calendar."
    )

else:

    FAIL(
        "Processed calendar was modified."
    )


# =====================================================================
# 15. PROCESSED WAVE GRID
# =====================================================================

section(
    14,
    "VALIDATING PROCESSED WAVE GRID"
)

processed_wave = processed[
    "wave_height"
]

processed_wave_values = np.asarray(
    processed_wave[:],
    dtype=np.float64
)

print(
    "Processed wave shape:",
    processed_wave_values.shape
)

expected_processed_shape = (
    len(latitude),
    len(longitude)
)

if processed_wave_values.shape == expected_processed_shape:

    PASS(
        "Processed wave grid matches original spatial grid."
    )

else:

    FAIL(
        "Processed wave grid shape differs from source grid."
    )


# =====================================================================
# 16. EXACT MISSING MASK
# =====================================================================

section(
    15,
    "VALIDATING EXACT MISSING-VALUE MASK"
)

processed_missing_mask = ~np.isfinite(
    processed_wave_values
)

source_missing_mask = ~np.isfinite(
    decoded_source
)


if np.array_equal(
    processed_missing_mask,
    source_missing_mask
):

    PASS(
        "Processed missing-value mask exactly matches source."
    )

else:

    mismatch_count = np.count_nonzero(
        processed_missing_mask
        != source_missing_mask
    )

    FAIL(
        f"Missing-mask mismatch cells: {mismatch_count}"
    )


# =====================================================================
# 17. EXACT NUMERICAL RECONSTRUCTION
# =====================================================================

section(
    16,
    "VALIDATING EXACT DECODED VALUES"
)

common_valid = (
    np.isfinite(decoded_source)
    &
    np.isfinite(processed_wave_values)
)

source_common = decoded_source[
    common_valid
]

processed_common = processed_wave_values[
    common_valid
]

if source_common.size == 0:

    FAIL(
        "No common valid observations available for comparison."
    )

else:

    difference = np.abs(
        source_common
        - processed_common
    )

    max_difference = np.max(
        difference
    )

    mean_difference = np.mean(
        difference
    )

    print(
        "Common valid observations:",
        source_common.size
    )

    print(
        "Maximum absolute difference:",
        max_difference
    )

    print(
        "Mean absolute difference:",
        mean_difference
    )


    if np.allclose(
        source_common,
        processed_common,
        rtol=0.0,
        atol=1e-12
    ):

        PASS(
            "Processed wave values exactly match source decoding."
        )

    else:

        FAIL(
            "Processed wave values do not exactly match source decoding."
        )


# =====================================================================
# 18. PROCESSED VALUE RANGE
# =====================================================================

section(
    17,
    "VALIDATING PROCESSED VALUE RANGE"
)

processed_valid = processed_wave_values[
    np.isfinite(processed_wave_values)
]

if processed_valid.size > 0:

    processed_min = np.min(
        processed_valid
    )

    processed_max = np.max(
        processed_valid
    )

    processed_mean = np.mean(
        processed_valid
    )

    processed_negative = np.count_nonzero(
        processed_valid < 0
    )

    print(
        "Minimum:",
        processed_min,
        "m"
    )

    print(
        "Maximum:",
        processed_max,
        "m"
    )

    print(
        "Mean:",
        processed_mean,
        "m"
    )

    print(
        "Negative values:",
        processed_negative
    )


    if processed_negative == 0:

        PASS(
            "Processed Wave data contains no negative values."
        )

    else:

        FAIL(
            "Processed Wave data contains negative values."
        )


    if np.isclose(
        processed_min,
        raw_min,
        rtol=0.0,
        atol=1e-12
    ):

        PASS(
            "Processed minimum matches source minimum."
        )

    else:

        FAIL(
            "Processed minimum differs from source."
        )


    if np.isclose(
        processed_max,
        raw_max,
        rtol=0.0,
        atol=1e-12
    ):

        PASS(
            "Processed maximum matches source maximum."
        )

    else:

        FAIL(
            "Processed maximum differs from source."
        )


    if np.isclose(
        processed_mean,
        raw_mean,
        rtol=0.0,
        atol=1e-12
    ):

        PASS(
            "Processed mean matches source mean."
        )

    else:

        FAIL(
            "Processed mean differs from source."
        )


# =====================================================================
# 19. PROCESSED METADATA
# =====================================================================

section(
    18,
    "VALIDATING PROCESSED METADATA"
)

processed_attrs = dict(
    processed.attrs
)

wave_attrs = dict(
    processed_wave.attrs
)


print(
    "Processed root metadata fields:",
    len(processed_attrs)
)

print(
    "Processed wave metadata fields:",
    len(wave_attrs)
)


# Dataset ID
processed_dataset_id = processed.attrs.get(
    "source_dataset_id",
    None
)

if str(processed_dataset_id) == EXPECTED_DATASET_ID:

    PASS(
        "Processed provenance contains expected CMEMS dataset ID."
    )

else:

    FAIL(
        f"Unexpected dataset ID: {processed_dataset_id}"
    )


# Source variable
processed_source_variable = processed.attrs.get(
    "source_variable",
    None
)

if str(processed_source_variable) == EXPECTED_SOURCE_VARIABLE:

    PASS(
        "Processed provenance identifies source variable VHM0."
    )

else:

    FAIL(
        f"Unexpected source variable: {processed_source_variable}"
    )


# Processed variable
processed_variable_name = processed_wave.name

print(
    "Processed variable:",
    processed_variable_name
)


# Units
processed_units = processed_wave.attrs.get(
    "units",
    None
)

if str(processed_units) == "m":

    PASS(
        "Processed wave units are metres."
    )

else:

    FAIL(
        f"Unexpected processed units: {processed_units}"
    )


# Standard name
processed_standard_name = processed_wave.attrs.get(
    "standard_name",
    None
)

if str(processed_standard_name) == (
    "sea_surface_wave_significant_height"
):

    PASS(
        "Processed standard_name is correct."
    )

else:

    WARN(
        f"Unexpected processed standard_name: {processed_standard_name}"
    )


# Source file provenance
source_file_attr = processed.attrs.get(
    "source_file",
    None
)

if str(source_file_attr) == (
    "indian_ocean_wave_height.nc"
):

    PASS(
        "Processed provenance identifies original source file."
    )

else:

    FAIL(
        "Processed source-file provenance is incorrect."
    )


# =====================================================================
# 20. SCIENTIFIC SAFETY METADATA
# =====================================================================

section(
    19,
    "VALIDATING SCIENTIFIC SAFETY METADATA"
)

safety_fields = [
    "synthetic_values",
    "imputation",
    "interpolation",
    "temporal_interpolation",
    "spatial_averaging",
    "resampling",
    "coordinate_modification"
]

for field in safety_fields:

    value = processed.attrs.get(
        field,
        None
    )

    if value is None:

        WARN(
            f"Missing safety metadata: {field}"
        )

    else:

        text = str(value).lower()

        if text in [
            "none",
            "no"
        ]:

            PASS(
                f"{field} = {value}"
            )

        elif field == "coordinate_modification" and text == "none":

            PASS(
                f"{field} = none"
            )

        else:

            FAIL(
                f"Unsafe metadata value for {field}: {value}"
            )


# =====================================================================
# 21. CHECK FOR FORBIDDEN DERIVED PRODUCTS
# =====================================================================

section(
    20,
    "CHECKING FOR UNAUTHORIZED DERIVED DATA"
)

root_keys = list(
    processed.keys()
)

forbidden_names = [
    "interpolated_wave_height",
    "imputed_wave_height",
    "averaged_wave_height",
    "resampled_wave_height",
    "synthetic_wave_height",
    "wave_label"
]

found_forbidden = []

for name in forbidden_names:

    if name in root_keys:

        found_forbidden.append(
            name
        )


if len(found_forbidden) == 0:

    PASS(
        "No unauthorized derived Wave datasets found."
    )

else:

    FAIL(
        "Unauthorized derived datasets found: "
        + ", ".join(found_forbidden)
    )


# =====================================================================
# 22. CHECK PROCESSED DATASET NAME
# =====================================================================

section(
    21,
    "VALIDATING PROCESSED DATASET NAME"
)

if "wave_height" in processed:

    PASS(
        "Processed Wave variable is named wave_height."
    )

else:

    FAIL(
        "wave_height variable is missing."
    )


# =====================================================================
# 23. CHECK SOURCE GRID PRESERVATION
# =====================================================================

section(
    22,
    "VALIDATING ORIGINAL GRID PRESERVATION"
)

if (
    processed_wave_values.shape
    ==
    (
        len(latitude),
        len(longitude)
    )
):

    PASS(
        "Original source spatial grid was preserved."
    )

else:

    FAIL(
        "Spatial grid was modified."
    )


# =====================================================================
# 24. CHECK NO EXTRA SPATIAL PROCESSING
# =====================================================================

section(
    23,
    "CHECKING PROCESSING METHOD"
)

processing_method = processed.attrs.get(
    "processing_method",
    None
)

print(
    "Processing method:",
    processing_method
)

if processing_method is not None:

    method_text = str(
        processing_method
    ).lower()

    forbidden_processing_terms = [
        "interpolat",
        "imput",
        "spatial average",
        "spatial averaging",
        "resampl",
        "synthetic"
    ]

    bad_terms = [
        term
        for term in forbidden_processing_terms
        if term in method_text
    ]

    if len(bad_terms) == 0:

        PASS(
            "Processing method contains no forbidden processing operation."
        )

    else:

        FAIL(
            "Processing method contains forbidden operation(s): "
            + ", ".join(bad_terms)
        )

else:

    WARN(
        "Processing method metadata is missing."
    )


# =====================================================================
# 25. FINAL SOURCE/PROCESSED COUNTS
# =====================================================================

section(
    24,
    "FINAL SOURCE VS PROCESSED COUNTS"
)

print(
    "Source total cells:",
    total_cells
)

print(
    "Processed total cells:",
    processed_wave_values.size
)

print(
    "Source valid:",
    valid_count
)

print(
    "Processed valid:",
    np.count_nonzero(
        np.isfinite(processed_wave_values)
    )
)

print(
    "Source missing:",
    missing_count
)

print(
    "Processed missing:",
    np.count_nonzero(
        ~np.isfinite(processed_wave_values)
    )
)


if (
    total_cells
    ==
    processed_wave_values.size
):

    PASS(
        "Source and processed total cell counts match."
    )

else:

    FAIL(
        "Source and processed cell counts differ."
    )


if (
    valid_count
    ==
    np.count_nonzero(
        np.isfinite(processed_wave_values)
    )
):

    PASS(
        "Source and processed valid-observation counts match."
    )

else:

    FAIL(
        "Source and processed valid-observation counts differ."
    )


if (
    missing_count
    ==
    np.count_nonzero(
        ~np.isfinite(processed_wave_values)
    )
):

    PASS(
        "Source and processed missing-observation counts match."
    )

else:

    FAIL(
        "Source and processed missing-observation counts differ."
    )


# =====================================================================
# CLOSE PROCESSED
# =====================================================================

processed.close()

PASS(
    "Processed Wave file closed."
)


# =====================================================================
# FINAL SUMMARY
# =====================================================================

print()
print("=" * 70)
print(" WAVE VALIDATION SUMMARY")
print("=" * 70)

print(
    f"Passed checks : {passed}"
)

print(
    f"Failed checks : {failed}"
)

print(
    f"Warnings      : {warnings}"
)

print()
print(
    "Source dataset:"
)

print(
    EXPECTED_DATASET_ID
)

print()
print(
    "Source variable:"
)

print(
    EXPECTED_SOURCE_VARIABLE
)

print()
print(
    "Grid:"
)

print(
    f"{len(latitude)} latitude × {len(longitude)} longitude"
)

print()
print(
    "Source valid observations:"
)

print(
    valid_count
)

print()
print(
    "Source missing observations:"
)

print(
    missing_count
)

print()
print(
    "Source minimum:"
)

print(
    raw_min,
    "m"
)

print()
print(
    "Source maximum:"
)

print(
    raw_max,
    "m"
)

print()
print(
    "Source mean:"
)

print(
    raw_mean,
    "m"
)

print()
print(
    "Scientific safety:"
)

print(
    "NO synthetic values"
)

print(
    "NO imputation"
)

print(
    "NO interpolation"
)

print(
    "NO temporal interpolation"
)

print(
    "NO spatial averaging"
)

print(
    "NO resampling"
)

print(
    "NO coordinate modification"
)


# =====================================================================
# FINAL RESULT
# =====================================================================

print()
print("=" * 70)

if failed == 0:

    if warnings == 0:

        print(
            "VALIDATION STATUS: PASS"
        )

    else:

        print(
            "VALIDATION STATUS: PASS WITH WARNINGS"
        )

    print(
        "SARGAWATCH_RESULT=WAVE_VALIDATION_PASS"
    )

else:

    print(
        "VALIDATION STATUS: FAIL"
    )

    print(
        "SARGAWATCH_RESULT=WAVE_VALIDATION_FAIL"
    )

print("=" * 70)