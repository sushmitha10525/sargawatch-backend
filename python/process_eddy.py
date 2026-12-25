"""
======================================================================
SARGAWATCH
EDDY PROCESSING / DERIVED FEATURES
======================================================================

SOURCE
------
Copernicus Marine Global Ocean Physics Analysis and Forecast

INPUT
-----
datasets/eddy/indian_ocean_eddy_sla.nc

SOURCE VARIABLE
---------------
zos = Sea Surface Height

DERIVED FEATURES
----------------
1. sea_surface_height
2. ssh_gradient_lat
3. ssh_gradient_lon
4. ssh_gradient_magnitude
5. eddy_activity_proxy

SCIENTIFIC SAFETY
-----------------
NO synthetic values
NO imputation
NO interpolation
NO temporal interpolation
NO spatial averaging
NO resampling
NO fabricated observations
NO fabricated dates
NO coordinate modification
NO artificial binary eddy labels

IMPORTANT
---------
The source ZOS variable is packed int16 data.

The processing therefore:

    raw ZOS
        ↓
    identify source _FillValue
        ↓
    mask source fill values
        ↓
    apply scale_factor
        ↓
    apply add_offset
        ↓
    decoded Sea Surface Height
        ↓
    calculate horizontal SSH gradients
        ↓
    derive gradient magnitude

We DO NOT calculate:

    SSH anomaly = SSH - daily spatial mean

because a one-day spatial mean is not an authoritative
sea-level-anomaly reference.

The resulting eddy_activity_proxy is therefore a deterministic
SSH-gradient-based circulation/eddy proxy.

It is NOT an official eddy-tracking product.
It is NOT an eddy presence/absence label.
======================================================================
"""

import os
import sys
import numpy as np
import h5py
import matplotlib.pyplot as plt


# ======================================================================
# START
# ======================================================================

print("=" * 70)
print(" SARGAWATCH EDDY PROCESSING")
print("=" * 70)

print("\nScientific mode:")
print("NO SYNTHETIC VALUES")
print("NO IMPUTATION")
print("NO INTERPOLATION")
print("NO TEMPORAL INTERPOLATION")
print("NO SPATIAL AVERAGING")
print("NO RESAMPLING")
print("NO FABRICATED OBSERVATIONS")
print("NO FABRICATED DATES")
print("NO COORDINATE MODIFICATION")


# ======================================================================
# FOLDERS
# ======================================================================

INPUT_FOLDER = "datasets/eddy"
OUTPUT_FOLDER = "processed_data"

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# ======================================================================
# INPUT FILE
# ======================================================================

INPUT_FILE = os.path.join(
    INPUT_FOLDER,
    "indian_ocean_eddy_sla.nc"
)

if not os.path.exists(INPUT_FILE):

    print("\n❌ Eddy source file not found:")
    print(INPUT_FILE)

    print(
        "\nPlease run the Eddy downloader first."
    )

    sys.exit(1)


print("\n" + "=" * 70)
print(" SOURCE FILE")
print("=" * 70)

print(
    "Eddy source file found:"
)

print(
    INPUT_FILE
)

print(
    "File size:",
    os.path.getsize(INPUT_FILE),
    "bytes"
)


# ======================================================================
# OUTPUT FILES
# ======================================================================

OUTPUT_NC = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_eddy_processed.nc"
)

OUTPUT_PNG = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_eddy_activity_map.png"
)


# ======================================================================
# HELPER: SCALAR ATTRIBUTE
# ======================================================================

def scalar_attribute(value):
    """
    Convert scalar or 1-element NetCDF/HDF5 attribute
    into a Python scalar.

    HDF5 may return attributes such as:

        [-32767]

    rather than:

        -32767

    This helper handles both safely.
    """

    if value is None:
        return None

    try:

        arr = np.asarray(
            value
        )

        if arr.size == 0:
            return None

        value = arr.reshape(-1)[0]

        if isinstance(
            value,
            bytes
        ):

            value = value.decode(
                "utf-8",
                errors="replace"
            )

        return value

    except Exception:

        return value


# ======================================================================
# HELPER: READ ATTRIBUTE
# ======================================================================

def read_attribute(
    dataset,
    name,
    default=None
):

    if name not in dataset.attrs:

        return default

    return scalar_attribute(
        dataset.attrs[name]
    )


# ======================================================================
# OPEN SOURCE DATASET
# ======================================================================

print("\n" + "=" * 70)
print(" OPENING SOURCE DATASET")
print("=" * 70)

try:

    source = h5py.File(
        INPUT_FILE,
        "r"
    )

except Exception as error:

    print(
        "❌ Could not open Eddy source file:"
    )

    print(
        error
    )

    sys.exit(1)


print(
    "✅ Source dataset opened successfully with h5py"
)


# ======================================================================
# LIST SOURCE DATASETS
# ======================================================================

print("\nAvailable datasets:")


def list_dataset_items(
    name,
    obj
):

    if isinstance(
        obj,
        h5py.Dataset
    ):

        print(
            "   ",
            name
        )


source.visititems(
    list_dataset_items
)


# ======================================================================
# REQUIRED VARIABLES
# ======================================================================

print("\n" + "=" * 70)
print(" CHECKING REQUIRED VARIABLES")
print("=" * 70)

required_variables = [
    "latitude",
    "longitude",
    "time",
    "zos"
]

missing_variables = []

for variable in required_variables:

    if variable in source:

        print(
            "  PASS:",
            variable
        )

    else:

        print(
            "  FAIL:",
            variable
        )

        missing_variables.append(
            variable
        )


if missing_variables:

    print(
        "\n❌ Required variables missing:"
    )

    for variable in missing_variables:

        print(
            "   ",
            variable
        )

    source.close()

    sys.exit(1)


print(
    "\n✅ All required variables found"
)


# ======================================================================
# SOURCE DATASET OBJECTS
# ======================================================================

lat_dataset = source[
    "latitude"
]

lon_dataset = source[
    "longitude"
]

time_dataset = source[
    "time"
]

zos_dataset = source[
    "zos"
]


# ======================================================================
# READ COORDINATES
# ======================================================================

print("\n" + "=" * 70)
print(" READING SOURCE COORDINATES")
print("=" * 70)

lat = np.asarray(
    lat_dataset[:],
    dtype=np.float64
)

lon = np.asarray(
    lon_dataset[:],
    dtype=np.float64
)

source_time = np.asarray(
    time_dataset[:]
)


print(
    "Latitude count:",
    len(lat)
)

print(
    "Longitude count:",
    len(lon)
)

print(
    "Time count:",
    len(source_time)
)

print(
    "Latitude range:",
    float(np.nanmin(lat)),
    "to",
    float(np.nanmax(lat))
)

print(
    "Longitude range:",
    float(np.nanmin(lon)),
    "to",
    float(np.nanmax(lon))
)


# ======================================================================
# COORDINATE VALIDATION
# ======================================================================

print("\n" + "=" * 70)
print(" VALIDATING COORDINATES")
print("=" * 70)

if lat.ndim != 1:

    print(
        "❌ Latitude must be 1-D."
    )

    source.close()
    sys.exit(1)


if lon.ndim != 1:

    print(
        "❌ Longitude must be 1-D."
    )

    source.close()
    sys.exit(1)


if len(lat) < 2:

    print(
        "❌ Not enough latitude points."
    )

    source.close()
    sys.exit(1)


if len(lon) < 2:

    print(
        "❌ Not enough longitude points."
    )

    source.close()
    sys.exit(1)


if not np.all(
    np.isfinite(lat)
):

    print(
        "❌ Latitude contains non-finite values."
    )

    source.close()
    sys.exit(1)


if not np.all(
    np.isfinite(lon)
):

    print(
        "❌ Longitude contains non-finite values."
    )

    source.close()
    sys.exit(1)


print(
    "✅ Latitude valid"
)

print(
    "✅ Longitude valid"
)

print(
    "✅ No coordinate values were created or modified"
)


# ======================================================================
# READ RAW ZOS
# ======================================================================

print("\n" + "=" * 70)
print(" READING RAW ZOS")
print("=" * 70)

raw_zos = np.asarray(
    zos_dataset[:]
)

print(
    "Raw ZOS shape:",
    raw_zos.shape
)

print(
    "Raw ZOS dtype:",
    raw_zos.dtype
)


# ======================================================================
# EXPECTED SOURCE SHAPE
# ======================================================================

expected_shape = (
    len(source_time),
    len(lat),
    len(lon)
)

print(
    "\nExpected ZOS shape:",
    expected_shape
)

print(
    "Actual ZOS shape:",
    raw_zos.shape
)


if raw_zos.shape != expected_shape:

    print(
        "❌ ZOS shape mismatch."
    )

    print(
        "Expected:",
        expected_shape
    )

    print(
        "Actual:",
        raw_zos.shape
    )

    source.close()

    sys.exit(1)


print(
    "✅ ZOS dimensions validated"
)


# ======================================================================
# READ ZOS ATTRIBUTES
# ======================================================================

print("\n" + "=" * 70)
print(" READING ZOS ATTRIBUTES")
print("=" * 70)

zos_long_name = read_attribute(
    zos_dataset,
    "long_name",
    "Sea Surface Height"
)

zos_units = read_attribute(
    zos_dataset,
    "units",
    None
)

scale_factor = read_attribute(
    zos_dataset,
    "scale_factor",
    None
)

add_offset = read_attribute(
    zos_dataset,
    "add_offset",
    None
)

fill_value = read_attribute(
    zos_dataset,
    "_FillValue",
    None
)

valid_min = read_attribute(
    zos_dataset,
    "valid_min",
    None
)

valid_max = read_attribute(
    zos_dataset,
    "valid_max",
    None
)


print(
    "long_name:",
    zos_long_name
)

print(
    "units:",
    zos_units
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


# ======================================================================
# ATTRIBUTE VALIDATION
# ======================================================================

print("\n" + "=" * 70)
print(" VALIDATING ZOS ATTRIBUTES")
print("=" * 70)

if scale_factor is None:

    scale = 1.0

    print(
        "⚠️ scale_factor not present."
    )

    print(
        "Using 1.0 because no packing scale was declared."
    )

else:

    try:

        scale = float(
            scale_factor
        )

    except Exception:

        print(
            "❌ Invalid scale_factor:"
        )

        print(
            scale_factor
        )

        source.close()

        sys.exit(1)


if add_offset is None:

    offset = 0.0

else:

    try:

        offset = float(
            add_offset
        )

    except Exception:

        print(
            "❌ Invalid add_offset:"
        )

        print(
            add_offset
        )

        source.close()

        sys.exit(1)


print(
    "Decoded scale factor:",
    scale
)

print(
    "Decoded add offset:",
    offset
)


if fill_value is not None:

    try:

        fill_float = float(
            fill_value
        )

    except Exception:

        print(
            "❌ Invalid _FillValue:"
        )

        print(
            fill_value
        )

        source.close()

        sys.exit(1)

else:

    fill_float = None

    print(
        "⚠️ No _FillValue attribute found."
    )


# ======================================================================
# RAW ZOS STATISTICS
# ======================================================================

print("\n" + "=" * 70)
print(" RAW ZOS VALIDATION")
print("=" * 70)

raw_float = raw_zos.astype(
    np.float64
)

raw_finite = np.isfinite(
    raw_float
)


if fill_float is not None:

    raw_fill_mask = (
        raw_float == fill_float
    )

else:

    raw_fill_mask = np.zeros(
        raw_float.shape,
        dtype=bool
    )


raw_nonfinite_mask = (
    ~raw_finite
)

raw_valid_mask = (
    raw_finite
    &
    ~raw_fill_mask
)


raw_total = raw_float.size

raw_fill_count = int(
    np.count_nonzero(
        raw_fill_mask
    )
)

raw_nonfinite_count = int(
    np.count_nonzero(
        raw_nonfinite_mask
    )
)

raw_valid_count = int(
    np.count_nonzero(
        raw_valid_mask
    )
)


print(
    "Total raw cells:",
    raw_total
)

print(
    "Raw fill cells:",
    raw_fill_count
)

print(
    "Raw non-finite cells:",
    raw_nonfinite_count
)

print(
    "Raw valid cells:",
    raw_valid_count
)


if raw_valid_count == 0:

    print(
        "❌ No valid raw ZOS cells."
    )

    source.close()

    sys.exit(1)


raw_valid_values = raw_float[
    raw_valid_mask
]


raw_min = float(
    np.min(
        raw_valid_values
    )
)

raw_max = float(
    np.max(
        raw_valid_values
    )
)


print(
    "Raw valid minimum:",
    raw_min
)

print(
    "Raw valid maximum:",
    raw_max
)


# ======================================================================
# VALID MIN / MAX CHECK
# ======================================================================

if valid_min is not None:

    try:

        declared_valid_min = float(
            valid_min
        )

        print(
            "Declared raw valid_min:",
            declared_valid_min
        )

        if raw_min < declared_valid_min:

            print(
                "⚠️ Raw values exist below declared valid_min."
            )

        else:

            print(
                "✅ Raw minimum respects valid_min"
            )

    except Exception:

        print(
            "⚠️ Could not interpret valid_min."
        )


if valid_max is not None:

    try:

        declared_valid_max = float(
            valid_max
        )

        print(
            "Declared raw valid_max:",
            declared_valid_max
        )

        if raw_max > declared_valid_max:

            print(
                "⚠️ Raw values exist above declared valid_max."
            )

        else:

            print(
                "✅ Raw maximum respects valid_max"
            )

    except Exception:

        print(
            "⚠️ Could not interpret valid_max."
        )


# ======================================================================
# DECODE ZOS
# ======================================================================

print("\n" + "=" * 70)
print(" DECODING SEA SURFACE HEIGHT")
print("=" * 70)

print(
    "Step 1: preserve source fill mask"
)

print(
    "Step 2: apply scale_factor"
)

print(
    "Step 3: apply add_offset"
)

print(
    "Step 4: restore fill cells as NaN"
)


# Apply mathematical packing conversion.
decoded_ssh = (
    raw_float * scale
) + offset


# IMPORTANT:
# Mask source fill values AFTER conversion.
# This ensures raw -32767 never becomes a fake real value.

decoded_ssh[
    raw_fill_mask
] = np.nan


# Also treat original non-finite values as missing.

decoded_ssh[
    raw_nonfinite_mask
] = np.nan


# Any resulting non-finite values remain missing.

decoded_ssh[
    ~np.isfinite(
        decoded_ssh
    )
] = np.nan


print(
    "✅ Scale factor applied"
)

print(
    "✅ Add offset applied"
)

print(
    "✅ Source fill values masked"
)


# ======================================================================
# DECODED SSH VALIDATION
# ======================================================================

print("\n" + "=" * 70)
print(" VALIDATING DECODED SSH")
print("=" * 70)

decoded_valid_mask = np.isfinite(
    decoded_ssh
)

decoded_valid_count = int(
    np.count_nonzero(
        decoded_valid_mask
    )
)

decoded_missing_count = int(
    decoded_ssh.size
    -
    decoded_valid_count
)


print(
    "Total cells:",
    decoded_ssh.size
)

print(
    "Valid cells:",
    decoded_valid_count
)

print(
    "Missing/fill cells:",
    decoded_missing_count
)


if decoded_valid_count == 0:

    print(
        "❌ No valid decoded SSH observations."
    )

    source.close()

    sys.exit(1)


decoded_valid_values = decoded_ssh[
    decoded_valid_mask
]


ssh_min = float(
    np.min(
        decoded_valid_values
    )
)

ssh_max = float(
    np.max(
        decoded_valid_values
    )

)

ssh_mean = float(
    np.mean(
        decoded_valid_values
    )
)


print(
    "Decoded SSH minimum:",
    ssh_min
)

print(
    "Decoded SSH maximum:",
    ssh_max
)

print(
    "Decoded SSH mean:",
    ssh_mean
)


# ======================================================================
# CHECK THAT FILL VALUE IS NOT INCLUDED
# ======================================================================

if (
    fill_float is not None
    and
    np.isclose(
        fill_float * scale + offset,
        ssh_min,
        rtol=0,
        atol=1e-12
    )
):

    print(
        "⚠️ Warning: decoded minimum equals decoded fill value."
    )

    print(
        "This indicates fill masking may have failed."
    )

    source.close()

    sys.exit(1)


print(
    "✅ Fill values are excluded from valid SSH statistics"
)


# ======================================================================
# UNIT CHECK
# ======================================================================

print("\n" + "=" * 70)
print(" CHECKING SSH UNITS")
print("=" * 70)

if zos_units is None:

    print(
        "⚠️ Source units attribute is missing."
    )

else:

    print(
        "Source ZOS units:",
        zos_units
    )


# ======================================================================
# SOURCE TIME
# ======================================================================

print("\n" + "=" * 70)
print(" SOURCE TIME")
print("=" * 70)

print(
    "Source time values:"
)

print(
    source_time
)

time_units = read_attribute(
    time_dataset,
    "units",
    None
)

time_calendar = read_attribute(
    time_dataset,
    "calendar",
    "standard"
)

print(
    "Time units:",
    time_units
)

print(
    "Calendar:",
    time_calendar
)


# ======================================================================
# TIME HANDLING
# ======================================================================

# The downloader already validated the actual observation date.
# This processing step preserves the source time rather than
# inventing a new timestamp.

if len(source_time) != 1:

    print(
        "\n⚠️ Source contains multiple time records."
    )

    print(
        "Processing the final source record only."
    )

    ssh = decoded_ssh[-1, :, :]

    selected_time = source_time[-1]

else:

    ssh = decoded_ssh[0, :, :]

    selected_time = source_time[0]


print(
    "Selected source time value:",
    selected_time
)

print(
    "No fabricated time value created."
)


# ======================================================================
# FINAL SSH GRID SHAPE
# ======================================================================

print("\n" + "=" * 70)
print(" FINAL SOURCE GRID")
print("=" * 70)

print(
    "SSH grid shape:",
    ssh.shape
)

print(
    "Expected grid shape:",
    (
        len(lat),
        len(lon)
    )
)


if ssh.shape != (
    len(lat),
    len(lon)
):

    print(
        "❌ SSH grid shape does not match coordinates."
    )

    source.close()

    sys.exit(1)


print(
    "✅ SSH grid matches source latitude/longitude"
)


# ======================================================================
# COORDINATE SPACING INSPECTION
# ======================================================================

print("\n" + "=" * 70)
print(" INSPECTING SOURCE GRID SPACING")
print("=" * 70)

lat_diff = np.diff(
    lat
)

lon_diff = np.diff(
    lon
)


print(
    "Latitude spacing minimum:",
    float(np.min(np.abs(lat_diff)))
)

print(
    "Latitude spacing maximum:",
    float(np.max(np.abs(lat_diff)))
)

print(
    "Longitude spacing minimum:",
    float(np.min(np.abs(lon_diff)))
)

print(
    "Longitude spacing maximum:",
    float(np.max(np.abs(lon_diff)))
)


# ----------------------------------------------------------------------
# We do NOT require exact floating-point equality.
#
# Copernicus coordinates may contain tiny binary floating-point
# differences, for example:
#
# 0.0833320617
# 0.0833339691
#
# This is not a reason to resample the grid.
#
# We retain the original coordinate arrays exactly.
# ----------------------------------------------------------------------

lat_spacing_median = float(
    np.median(
        np.abs(lat_diff)
    )
)

lon_spacing_median = float(
    np.median(
        np.abs(lon_diff)
    )
)


lat_spacing_tolerance = max(
    1e-5,
    abs(lat_spacing_median) * 1e-4
)

lon_spacing_tolerance = max(
    1e-5,
    abs(lon_spacing_median) * 1e-4
)


lat_spacing_regular = np.all(
    np.abs(
        np.abs(lat_diff)
        -
        lat_spacing_median
    )
    <=
    lat_spacing_tolerance
)


lon_spacing_regular = np.all(
    np.abs(
        np.abs(lon_diff)
        -
        lon_spacing_median
    )
    <=
    lon_spacing_tolerance
)


if lat_spacing_regular:

    print(
        "✅ Latitude grid is regular within "
        "floating-point tolerance"
    )

else:

    print(
        "⚠️ Latitude spacing is not perfectly regular."
    )

    print(
        "No interpolation or resampling will be performed."
    )


if lon_spacing_regular:

    print(
        "✅ Longitude grid is regular within "
        "floating-point tolerance"
    )

else:

    print(
        "⚠️ Longitude spacing is not perfectly regular."
    )

    print(
        "No interpolation or resampling will be performed."
    )


# ======================================================================
# SSH ANOMALY POLICY
# ======================================================================

print("\n" + "=" * 70)
print(" SSH ANOMALY POLICY")
print("=" * 70)

print(
    "❌ No artificial one-day spatial-mean SSH anomaly created."
)

print(
    "Reason:"
)

print(
    "A one-day spatial mean is not an authoritative "
    "sea-level-anomaly reference."
)

print(
    "The real source Sea Surface Height is preserved."
)

print(
    "Spatial SSH gradients are derived directly "
    "from the real source field."
)


# ======================================================================
# CALCULATE PHYSICAL GRID DISTANCES
# ======================================================================

print("\n" + "=" * 70)
print(" CALCULATING GRID DISTANCES")
print("=" * 70)


# Mean Earth radius used only for coordinate-to-distance
# conversion. It does not create environmental observations.

EARTH_RADIUS_M = 6371000.0


# Convert coordinate differences from degrees to radians.

lat_rad = np.deg2rad(
    lat
)


# Actual latitude spacing.
dlat_rad = np.abs(
    np.deg2rad(
        lat_diff
    )
)


# Actual longitude spacing.
dlon_rad = np.abs(
    np.deg2rad(
        lon_diff
    )
)


# For the source grid, use the actual median spacing as the
# grid-distance reference. This does NOT modify coordinates
# or SSH observations.

median_dlat_rad = float(
    np.median(
        dlat_rad
    )
)

median_dlon_rad = float(
    np.median(
        dlon_rad
    )
)


dy_m = (
    EARTH_RADIUS_M
    *
    median_dlat_rad
)


# Longitude physical distance varies by latitude.

dx_m_by_lat = (
    EARTH_RADIUS_M
    *
    np.cos(
        lat_rad
    )
    *
    median_dlon_rad
)


print(
    "Median latitude grid spacing:",
    dy_m,
    "m"
)

print(
    "Longitude grid spacing range:",
    float(
        np.min(
            dx_m_by_lat
        )
    ),
    "to",
    float(
        np.max(
            dx_m_by_lat
        )
    ),
    "m"
)


# ======================================================================
# CALCULATE SSH GRADIENTS
# ======================================================================

print("\n" + "=" * 70)
print(" DERIVING SSH GRADIENT FEATURES")
print("=" * 70)

print(
    "Method: finite differences on the original source grid."
)

print(
    "No interpolation."
)

print(
    "No spatial averaging."
)

print(
    "No resampling."
)


# ----------------------------------------------------------------------
# np.gradient calculates local derivatives from the source field.
#
# Missing cells remain NaN.
#
# We do NOT fill gaps.
# ----------------------------------------------------------------------

ssh_gradient_lat = np.full(
    ssh.shape,
    np.nan,
    dtype=np.float64
)

ssh_gradient_lon = np.full(
    ssh.shape,
    np.nan,
    dtype=np.float64
)


# ======================================================================
# LATITUDE GRADIENT
# ======================================================================

print(
    "\nCalculating meridional SSH gradient..."
)


for j in range(
    len(lon)
):

    column = ssh[
        :,
        j
    ]

    finite = np.isfinite(
        column
    )

    valid_indices = np.where(
        finite
    )[0]


    if len(valid_indices) < 2:

        continue


    # Find contiguous source-valid segments.
    # We never bridge across missing cells.

    segment_start = valid_indices[0]

    previous_index = valid_indices[0]


    for current_index in valid_indices[1:]:

        if current_index != previous_index + 1:

            segment_end = previous_index

            segment = column[
                segment_start:
                segment_end + 1
            ]


            if len(segment) >= 2:

                gradient = np.gradient(
                    segment,
                    dy_m
                )

                ssh_gradient_lat[
                    segment_start:
                    segment_end + 1,
                    j
                ] = gradient


            segment_start = current_index


        previous_index = current_index


    # Process final contiguous segment.

    segment_end = previous_index

    segment = column[
        segment_start:
        segment_end + 1
    ]


    if len(segment) >= 2:

        gradient = np.gradient(
            segment,
            dy_m
        )

        ssh_gradient_lat[
            segment_start:
            segment_end + 1,
            j
        ] = gradient


print(
    "✅ Meridional SSH gradient calculated"
)


# ======================================================================
# LONGITUDE GRADIENT
# ======================================================================

print(
    "\nCalculating zonal SSH gradient..."
)


for i in range(
    len(lat)
):

    row = ssh[
        i,
        :
    ]

    finite = np.isfinite(
        row
    )

    valid_indices = np.where(
        finite
    )[0]


    if len(valid_indices) < 2:

        continue


    segment_start = valid_indices[0]

    previous_index = valid_indices[0]


    for current_index in valid_indices[1:]:

        if current_index != previous_index + 1:

            segment_end = previous_index

            segment = row[
                segment_start:
                segment_end + 1
            ]


            if len(segment) >= 2:

                gradient = np.gradient(
                    segment,
                    dx_m_by_lat[i]
                )

                ssh_gradient_lon[
                    i,
                    segment_start:
                    segment_end + 1
                ] = gradient


            segment_start = current_index


        previous_index = current_index


    # Process final contiguous segment.

    segment_end = previous_index

    segment = row[
        segment_start:
        segment_end + 1
    ]


    if len(segment) >= 2:

        gradient = np.gradient(
            segment,
            dx_m_by_lat[i]
        )

        ssh_gradient_lon[
            i,
            segment_start:
            segment_end + 1
        ] = gradient


print(
    "✅ Zonal SSH gradient calculated"
)


# ======================================================================
# SSH GRADIENT MAGNITUDE
# ======================================================================

print("\nCalculating horizontal SSH gradient magnitude...")


gradient_complete_mask = (
    np.isfinite(
        ssh_gradient_lat
    )
    &
    np.isfinite(
        ssh_gradient_lon
    )
)


ssh_gradient_magnitude = np.full(
    ssh.shape,
    np.nan,
    dtype=np.float64
)


ssh_gradient_magnitude[
    gradient_complete_mask
] = np.sqrt(
    (
        ssh_gradient_lat[
            gradient_complete_mask
        ]
        ** 2
    )
    +
    (
        ssh_gradient_lon[
            gradient_complete_mask
        ]
        ** 2
    )
)


print(
    "✅ SSH gradient magnitude calculated"
)


# ======================================================================
# EDDY ACTIVITY PROXY
# ======================================================================

print("\n" + "=" * 70)
print(" EDDY ACTIVITY PROXY")
print("=" * 70)


eddy_activity_proxy = (
    ssh_gradient_magnitude.copy()
)


print(
    "Definition:"
)

print(
    "eddy_activity_proxy = "
    "horizontal SSH gradient magnitude"
)

print(
    "✅ Eddy/circulation proxy derived"
)

print(
    "⚠️ This is NOT a dedicated eddy-tracking product."
)

print(
    "⚠️ This is NOT an eddy label."
)


# ======================================================================
# STATISTICS HELPER
# ======================================================================

def print_statistics(
    name,
    array,
    units
):

    valid = np.isfinite(
        array
    )

    count = int(
        np.count_nonzero(
            valid
        )
    )

    print(
        "\n" + name
    )

    print(
        "  Valid:",
        count
    )

    print(
        "  Missing:",
        array.size - count
    )

    if count == 0:

        print(
            "  No valid observations"
        )

        return


    values = array[
        valid
    ]


    print(
        "  Minimum:",
        float(
            np.min(values)
        ),
        units
    )

    print(
        "  Maximum:",
        float(
            np.max(values)
        ),
        units
    )

    print(
        "  Mean:",
        float(
            np.mean(values)
        ),
        units
    )


# ======================================================================
# STATISTICS
# ======================================================================

print("\n" + "=" * 70)
print(" EDDY PROCESSING STATISTICS")
print("=" * 70)


print_statistics(
    "Sea Surface Height",
    ssh,
    "m"
)


print_statistics(
    "SSH gradient latitude",
    ssh_gradient_lat,
    "m/m"
)


print_statistics(
    "SSH gradient longitude",
    ssh_gradient_lon,
    "m/m"
)


print_statistics(
    "SSH gradient magnitude",
    ssh_gradient_magnitude,
    "m/m"
)


# ======================================================================
# OUTPUT DATASET
# ======================================================================

print("\n" + "=" * 70)
print(" CREATING PROCESSED EDDY DATASET")
print("=" * 70)


try:

    with h5py.File(
        OUTPUT_NC,
        "w"
    ) as output:

        # --------------------------------------------------------------
        # Dimensions are represented by dataset shapes.
        # --------------------------------------------------------------

        output.create_dataset(
            "latitude",
            data=lat
        )

        output.create_dataset(
            "longitude",
            data=lon
        )


        # --------------------------------------------------------------
        # Coordinate attributes
        # --------------------------------------------------------------

        output[
            "latitude"
        ].attrs[
            "units"
        ] = "degrees_north"

        output[
            "latitude"
        ].attrs[
            "standard_name"
        ] = "latitude"


        output[
            "longitude"
        ].attrs[
            "units"
        ] = "degrees_east"

        output[
            "longitude"
        ].attrs[
            "standard_name"
        ] = "longitude"


        # --------------------------------------------------------------
        # Sea Surface Height
        # --------------------------------------------------------------

        dset_ssh = output.create_dataset(
            "sea_surface_height",
            data=ssh,
            compression="gzip",
            compression_opts=4
        )

        dset_ssh.attrs[
            "long_name"
        ] = (
            "Sea Surface Height decoded from "
            "source zos"
        )

        dset_ssh.attrs[
            "units"
        ] = "m"

        dset_ssh.attrs[
            "source_variable"
        ] = "zos"


        # --------------------------------------------------------------
        # Latitude SSH gradient
        # --------------------------------------------------------------

        dset_lat = output.create_dataset(
            "ssh_gradient_lat",
            data=ssh_gradient_lat,
            compression="gzip",
            compression_opts=4
        )

        dset_lat.attrs[
            "long_name"
        ] = (
            "Meridional Sea Surface Height gradient"
        )

        dset_lat.attrs[
            "units"
        ] = "m/m"


        # --------------------------------------------------------------
        # Longitude SSH gradient
        # --------------------------------------------------------------

        dset_lon = output.create_dataset(
            "ssh_gradient_lon",
            data=ssh_gradient_lon,
            compression="gzip",
            compression_opts=4
        )

        dset_lon.attrs[
            "long_name"
        ] = (
            "Zonal Sea Surface Height gradient"
        )

        dset_lon.attrs[
            "units"
        ] = "m/m"


        # --------------------------------------------------------------
        # Gradient magnitude
        # --------------------------------------------------------------

        dset_magnitude = output.create_dataset(
            "ssh_gradient_magnitude",
            data=ssh_gradient_magnitude,
            compression="gzip",
            compression_opts=4
        )

        dset_magnitude.attrs[
            "long_name"
        ] = (
            "Magnitude of horizontal "
            "Sea Surface Height gradient"
        )

        dset_magnitude.attrs[
            "units"
        ] = "m/m"


        # --------------------------------------------------------------
        # Eddy activity proxy
        # --------------------------------------------------------------

        dset_eddy = output.create_dataset(
            "eddy_activity_proxy",
            data=eddy_activity_proxy,
            compression="gzip",
            compression_opts=4
        )

        dset_eddy.attrs[
            "long_name"
        ] = (
            "Eddy/circulation activity proxy "
            "from horizontal SSH gradient magnitude"
        )

        dset_eddy.attrs[
            "units"
        ] = "m/m"

        dset_eddy.attrs[
            "scientific_status"
        ] = (
            "Deterministic derived proxy; "
            "not a dedicated eddy tracking product"
        )


        # --------------------------------------------------------------
        # Source time
        # --------------------------------------------------------------

        output.create_dataset(
            "source_time",
            data=np.asarray(
                [selected_time]
            )
        )


        if time_units is not None:

            output[
                "source_time"
            ].attrs[
                "units"
            ] = str(
                time_units
            )


        if time_calendar is not None:

            output[
                "source_time"
            ].attrs[
                "calendar"
            ] = str(
                time_calendar
            )


        # --------------------------------------------------------------
        # Global provenance
        # --------------------------------------------------------------

        output.attrs[
            "title"
        ] = (
            "SARGAWATCH Indian Ocean "
            "Eddy/Circulation Derived Features"
        )

        output.attrs[
            "source_file"
        ] = os.path.basename(
            INPUT_FILE
        )

        output.attrs[
            "source_variable"
        ] = "zos"


        output.attrs[
            "processing_method"
        ] = (
            "Direct mathematical spatial derivatives "
            "of the original source SSH grid"
        )


        output.attrs[
            "spatial_resampling"
        ] = "none"


        output.attrs[
            "spatial_averaging"
        ] = "none"


        output.attrs[
            "interpolation"
        ] = "none"


        output.attrs[
            "temporal_interpolation"
        ] = "none"


        output.attrs[
            "imputation"
        ] = "none"


        output.attrs[
            "synthetic_values"
        ] = "none"


        output.attrs[
            "coordinate_modification"
        ] = "none"


        output.attrs[
            "eddy_label"
        ] = "not created"


        output.attrs[
            "ssh_anomaly"
        ] = (
            "not created; no authoritative anomaly "
            "reference supplied"
        )


        output.attrs[
            "eddy_activity_definition"
        ] = (
            "horizontal SSH gradient magnitude"
        )


        output.attrs[
            "source_scale_factor"
        ] = scale


        output.attrs[
            "source_add_offset"
        ] = offset


        output.attrs[
            "source_fill_value"
        ] = (
            fill_float
            if fill_float is not None
            else "not supplied"
        )


except Exception as error:

    print(
        "\n❌ Failed to create processed Eddy dataset:"
    )

    print(
        error
    )

    source.close()

    sys.exit(1)


print(
    "\n✅ Processed Eddy dataset saved:"
)

print(
    OUTPUT_NC
)

print(
    "Output size:",
    os.path.getsize(
        OUTPUT_NC
    ),
    "bytes"
)


# ======================================================================
# CREATE MAP
# ======================================================================

print("\n" + "=" * 70)
print(" CREATING EDDY ACTIVITY MAP")
print("=" * 70)


try:

    plt.figure(
        figsize=(12, 7)
    )


    mesh = plt.pcolormesh(
        lon,
        lat,
        eddy_activity_proxy,
        shading="auto"
    )


    plt.colorbar(
        mesh,
        label="SSH Gradient Magnitude (m/m)"
    )


    plt.xlabel(
        "Longitude (°E)"
    )


    plt.ylabel(
        "Latitude (°N)"
    )


    plt.title(
        "SARGAWATCH - Indian Ocean "
        "Eddy/Circulation Activity Proxy"
    )


    plt.xlim(
        40,
        120
    )


    plt.ylim(
        -30,
        30
    )


    plt.grid(
        True,
        alpha=0.3
    )


    plt.savefig(
        OUTPUT_PNG,
        dpi=200,
        bbox_inches="tight"
    )


    plt.close()


except Exception as error:

    print(
        "❌ Failed to create Eddy activity map:"
    )

    print(
        error
    )

    source.close()

    sys.exit(1)


print(
    "✅ Eddy activity map saved:"
)

print(
    OUTPUT_PNG
)


# ======================================================================
# FINAL OUTPUT VALIDATION
# ======================================================================

print("\n" + "=" * 70)
print(" FINAL OUTPUT VALIDATION")
print("=" * 70)


try:

    with h5py.File(
        OUTPUT_NC,
        "r"
    ) as check:

        required_outputs = [
            "latitude",
            "longitude",
            "sea_surface_height",
            "ssh_gradient_lat",
            "ssh_gradient_lon",
            "ssh_gradient_magnitude",
            "eddy_activity_proxy",
            "source_time"
        ]


        validation_pass = True


        for variable in required_outputs:

            if variable in check:

                print(
                    "  PASS:",
                    variable
                )

            else:

                print(
                    "  FAIL:",
                    variable
                )

                validation_pass = False


        # --------------------------------------------------------------
        # Coordinate validation
        # --------------------------------------------------------------

        output_lat = np.asarray(
            check[
                "latitude"
            ][:]
        )

        output_lon = np.asarray(
            check[
                "longitude"
            ][:]
        )


        if np.array_equal(
            output_lat,
            lat
        ):

            print(
                "  PASS: latitude preserved exactly"
            )

        else:

            print(
                "  FAIL: latitude changed"
            )

            validation_pass = False


        if np.array_equal(
            output_lon,
            lon
        ):

            print(
                "  PASS: longitude preserved exactly"
            )

        else:

            print(
                "  FAIL: longitude changed"
            )

            validation_pass = False


        # --------------------------------------------------------------
        # SSH shape
        # --------------------------------------------------------------

        output_ssh = np.asarray(
            check[
                "sea_surface_height"
            ][:]
        )


        if output_ssh.shape == (
            len(lat),
            len(lon)
        ):

            print(
                "  PASS: SSH output shape"
            )

        else:

            print(
                "  FAIL: SSH output shape"
            )

            validation_pass = False


        # --------------------------------------------------------------
        # Eddy proxy shape
        # --------------------------------------------------------------

        output_eddy = np.asarray(
            check[
                "eddy_activity_proxy"
            ][:]
        )


        if output_eddy.shape == (
            len(lat),
            len(lon)
        ):

            print(
                "  PASS: Eddy proxy output shape"
            )

        else:

            print(
                "  FAIL: Eddy proxy output shape"
            )

            validation_pass = False


        # --------------------------------------------------------------
        # Ensure output has no fabricated finite values where
        # source SSH was missing.
        # --------------------------------------------------------------

        source_missing = ~np.isfinite(
            ssh
        )

        output_ssh_missing = ~np.isfinite(
            output_ssh
        )


        if np.all(
            output_ssh_missing[
                source_missing
            ]
        ):

            print(
                "  PASS: source missing cells remain missing"
            )

        else:

            print(
                "  FAIL: missing source cells became values"
            )

            validation_pass = False


        # --------------------------------------------------------------
        # Eddy proxy finite values cannot exist where the SSH
        # gradient could not be calculated.
        # --------------------------------------------------------------

        proxy_valid = np.isfinite(
            output_eddy
        )

        source_valid = np.isfinite(
            output_ssh
        )


        if np.all(
            proxy_valid
            <=
            source_valid
        ):

            print(
                "  PASS: Eddy proxy does not exceed "
                "SSH source coverage"
            )

        else:

            print(
                "  FAIL: Eddy proxy contains values "
                "outside SSH coverage"
            )

            validation_pass = False


except Exception as error:

    print(
        "❌ Final output validation failed:"
    )

    print(
        error
    )

    source.close()

    sys.exit(1)


# ======================================================================
# CLOSE SOURCE
# ======================================================================

source.close()


# ======================================================================
# FINAL RESULT
# ======================================================================

if not validation_pass:

    print("\n" + "=" * 70)
    print(" EDDY PROCESSING FAILED ❌")
    print("=" * 70)

    print(
        "\nFinal output validation did not pass."
    )

    print(
        "Do not use the processed Eddy dataset."
    )

    sys.exit(1)


print("\n" + "=" * 70)
print(" EDDY PROCESSING COMPLETE ✅")
print("=" * 70)


print("\nCreated files:")

print(
    "1.",
    OUTPUT_NC
)

print(
    "2.",
    OUTPUT_PNG
)


print("\nProcessed features:")

print(
    "1. sea_surface_height"
)

print(
    "2. ssh_gradient_lat"
)

print(
    "3. ssh_gradient_lon"
)

print(
    "4. ssh_gradient_magnitude"
)

print(
    "5. eddy_activity_proxy"
)


print("\nScientific interpretation:")

print(
    "eddy_activity_proxy = "
    "horizontal SSH gradient magnitude"
)

print(
    "This is a deterministic derived "
    "Eddy/Circulation proxy."
)

print(
    "It is NOT a dedicated eddy-tracking product."
)

print(
    "It is NOT an eddy presence/absence label."
)

print(
    "No artificial SSH anomaly was created."
)

print(
    "No interpolation was performed."
)

print(
    "No imputation was performed."
)

print(
    "No spatial averaging was performed."
)

print(
    "No resampling was performed."
)

print(
    "Original source coordinates were preserved."
)


print(
    "\nSARGAWATCH_RESULT=EDDY_PROCESSING_PASS"
)