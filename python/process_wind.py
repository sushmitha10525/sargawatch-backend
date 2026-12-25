"""
======================================================================
SARGAWATCH STEP 17
REAL WIND DATA PROCESSING
======================================================================

PURPOSE
-------
Process the latest REAL ASCAT wind observation downloaded from
Copernicus Marine.

SOURCE
------
Copernicus Marine
Dataset:
cmems_obs-wind_glo_phy_nrt_l3-metopb-ascat-asc-0.125deg_P1D-i

REGION
------
Requested bounding box:
Longitude: 40E to 120E
Latitude : -30N to 30N

IMPORTANT
---------
The ASCAT source uses its own native grid.

The native grid may not reach the requested bounding-box edges
exactly. The original source coordinates are preserved.

NO:
    synthetic values
    imputation
    interpolation
    temporal interpolation
    spatial interpolation
    spatial averaging
    resampling
    coordinate modification
    fabricated dates
    fabricated observations

Missing/fill values from the source are converted to NaN only so
that they are not treated as real observations.

Derived variables:
    wind_speed
    wind_direction

These are calculated mathematically ONLY from valid real U/V
wind components.

======================================================================
OUTPUTS
======================================================================

processed_data/indian_ocean_wind_processed.nc
processed_data/sargawatch_grid_wind.csv
processed_data/indian_ocean_wind_speed_map.png
processed_data/indian_ocean_wind_direction_map.png
======================================================================
"""

import os
import sys
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt


# ======================================================================
# CONFIGURATION
# ======================================================================

INPUT_FILE = "datasets/wind/indian_ocean_wind.nc"

OUTPUT_FOLDER = "processed_data"

OUTPUT_NC = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_wind_processed.nc"
)

OUTPUT_CSV = os.path.join(
    OUTPUT_FOLDER,
    "sargawatch_grid_wind.csv"
)

OUTPUT_SPEED_MAP = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_wind_speed_map.png"
)

OUTPUT_DIRECTION_MAP = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_wind_direction_map.png"
)

EXPECTED_MIN_LON = 40.0
EXPECTED_MAX_LON = 120.0

EXPECTED_MIN_LAT = -30.0
EXPECTED_MAX_LAT = 30.0

SOURCE_DATASET = (
    "cmems_obs-wind_glo_phy_nrt_l3-metopb-ascat-asc-0.125deg_P1D-i"
)


# ======================================================================
# HEADER
# ======================================================================

print("=" * 70)
print("SARGAWATCH STEP 17")
print("REAL WIND DATA PROCESSING")
print("=" * 70)

print(f"Input : {INPUT_FILE}")
print(f"Output: {OUTPUT_NC}")
print(f"Region: {EXPECTED_MIN_LON}E to {EXPECTED_MAX_LON}E")
print(f"Lat   : {EXPECTED_MIN_LAT} to {EXPECTED_MAX_LAT}")
print("=" * 70)


# ======================================================================
# CREATE OUTPUT DIRECTORY
# ======================================================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ======================================================================
# STEP 1 — INPUT FILE CHECK
# ======================================================================

print()
print("1. Checking input file...")
print("-" * 70)

if not os.path.exists(INPUT_FILE):

    print("FAIL: Wind NetCDF file not found.")
    print(INPUT_FILE)
    sys.exit(1)

file_size = os.path.getsize(INPUT_FILE)

if file_size <= 0:

    print("FAIL: Wind NetCDF file is empty.")
    sys.exit(1)

print("PASS: Wind input file exists.")
print(f"File size: {file_size:,} bytes")


# ======================================================================
# STEP 2 — OPEN DATASET
# ======================================================================

print()
print("2. Opening wind NetCDF...")
print("-" * 70)

try:

    ds = xr.open_dataset(
        INPUT_FILE,
        engine="netcdf4"
    )

except Exception as error:

    print("FAIL: Could not open wind dataset.")
    print(error)
    sys.exit(1)

print("PASS: Wind dataset opened successfully.")


# ======================================================================
# SHOW DATASET INFORMATION
# ======================================================================

print()
print("Dataset dimensions:")
print(ds.dims)

print()
print("Coordinates:")
print(list(ds.coords))

print()
print("Data variables:")
print(list(ds.data_vars))


# ======================================================================
# STEP 3 — FIND LATITUDE/LONGITUDE
# ======================================================================

print()
print("3. Detecting latitude/longitude coordinates...")
print("-" * 70)


def find_coordinate(dataset, possible_names):

    for name in possible_names:

        if name in dataset.coords:
            return name

        if name in dataset.variables:
            return name

    return None


lat_name = find_coordinate(
    ds,
    [
        "latitude",
        "lat"
    ]
)

lon_name = find_coordinate(
    ds,
    [
        "longitude",
        "lon"
    ]
)


if lat_name is None:

    print("FAIL: Latitude coordinate not found.")
    ds.close()
    sys.exit(1)


if lon_name is None:

    print("FAIL: Longitude coordinate not found.")
    ds.close()
    sys.exit(1)


print(f"PASS: Latitude coordinate = {lat_name}")
print(f"PASS: Longitude coordinate = {lon_name}")


# ======================================================================
# STEP 4 — CHECK COORDINATE RANGES
# ======================================================================

print()
print("4. Checking coordinate ranges...")
print("-" * 70)

lat = np.asarray(
    ds[lat_name].values,
    dtype=float
)

lon = np.asarray(
    ds[lon_name].values,
    dtype=float
)

lat_min = float(np.nanmin(lat))
lat_max = float(np.nanmax(lat))

lon_min = float(np.nanmin(lon))
lon_max = float(np.nanmax(lon))

print(f"Latitude range : {lat_min} to {lat_max}")
print(f"Longitude range: {lon_min} to {lon_max}")


# ----------------------------------------------------------------------
# The source grid is allowed to be slightly inside the requested
# bounding box.
# ----------------------------------------------------------------------

if lat_min < EXPECTED_MIN_LAT - 0.2:

    print(
        "FAIL: Latitude extends unexpectedly below "
        "requested region."
    )

    ds.close()
    sys.exit(1)


if lat_max > EXPECTED_MAX_LAT + 0.2:

    print(
        "FAIL: Latitude extends unexpectedly above "
        "requested region."
    )

    ds.close()
    sys.exit(1)


if lon_min < EXPECTED_MIN_LON - 0.2:

    print(
        "FAIL: Longitude extends unexpectedly below "
        "requested region."
    )

    ds.close()
    sys.exit(1)


if lon_max > EXPECTED_MAX_LON + 0.2:

    print(
        "FAIL: Longitude extends unexpectedly above "
        "requested region."
    )

    ds.close()
    sys.exit(1)


print(
    "PASS: Coordinate ranges are consistent with "
    "the requested region."
)

if (
    lat_min > EXPECTED_MIN_LAT
    or
    lat_max < EXPECTED_MAX_LAT
    or
    lon_min > EXPECTED_MIN_LON
    or
    lon_max < EXPECTED_MAX_LON
):

    print(
        "INFO: Native ASCAT grid does not exactly touch "
        "one or more requested region boundaries."
    )

    print(
        "INFO: Native coordinates will be preserved."
    )

    print(
        "INFO: No extrapolation/interpolation will be performed."
    )


# ======================================================================
# STEP 5 — DETERMINE TIME
# ======================================================================

print()
print("5. Checking observation time...")
print("-" * 70)


if (
    "time" not in ds.coords
    and
    "time" not in ds.variables
):

    print("FAIL: Time coordinate not found.")
    ds.close()
    sys.exit(1)


time_values = ds["time"].values

print(
    f"Number of time coordinates: "
    f"{len(np.atleast_1d(time_values))}"
)

if np.size(time_values) == 0:

    print("FAIL: No time coordinate found.")
    ds.close()
    sys.exit(1)


time_array = np.atleast_1d(time_values)

print("Time coordinates:")

for value in time_array:
    print(f"  {value}")


# ======================================================================
# STRICT TIME HANDLING
# ======================================================================

if len(time_array) > 1:

    print()
    print("WARNING: More than one time coordinate exists.")
    print("Selecting the latest ACTUAL time coordinate.")

    latest_index = len(time_array) - 1

    selected_time = time_array[latest_index]

    ds_selected = ds.isel(
        time=latest_index,
        drop=True
    )

else:

    selected_time = time_array[0]

    ds_selected = ds.isel(
        time=0,
        drop=True
    )


try:

    selected_timestamp = pd.Timestamp(
        selected_time
    )

except Exception as error:

    print("FAIL: Could not decode observation time.")
    print(error)

    ds.close()
    sys.exit(1)


observation_date = selected_timestamp.strftime(
    "%Y-%m-%d"
)

print()
print(
    f"Selected REAL observation time: "
    f"{selected_timestamp}"
)

print(
    f"Observation date              : "
    f"{observation_date}"
)


# ======================================================================
# STEP 6 — FIND WIND VARIABLES
# ======================================================================

print()
print("6. Detecting wind variables...")
print("-" * 70)


u_candidates = [
    "eastward_wind",
    "eastward_wind_10m",
    "wind_u",
    "u10",
    "uwnd",
    "u"
]

v_candidates = [
    "northward_wind",
    "northward_wind_10m",
    "wind_v",
    "v10",
    "vwnd",
    "v"
]

u_name = None
v_name = None


for name in u_candidates:

    if name in ds_selected.data_vars:

        u_name = name
        break


for name in v_candidates:

    if name in ds_selected.data_vars:

        v_name = name
        break


# ----------------------------------------------------------------------
# Metadata fallback
# ----------------------------------------------------------------------

if u_name is None:

    for name, variable in ds_selected.data_vars.items():

        standard_name = str(
            variable.attrs.get(
                "standard_name",
                ""
            )
        ).lower()

        long_name = str(
            variable.attrs.get(
                "long_name",
                ""
            )
        ).lower()

        text = standard_name + " " + long_name

        if (
            "eastward wind" in text
            or
            "eastward_wind" in text
        ):

            u_name = name
            break


if v_name is None:

    for name, variable in ds_selected.data_vars.items():

        standard_name = str(
            variable.attrs.get(
                "standard_name",
                ""
            )
        ).lower()

        long_name = str(
            variable.attrs.get(
                "long_name",
                ""
            )
        ).lower()

        text = standard_name + " " + long_name

        if (
            "northward wind" in text
            or
            "northward_wind" in text
        ):

            v_name = name
            break


print(f"Detected U variable: {u_name}")
print(f"Detected V variable: {v_name}")


# ======================================================================
# STEP 7 — CHECK SOURCE-PROVIDED SPEED/DIRECTION
# ======================================================================

speed_name = None
direction_name = None


speed_candidates = [
    "wind_speed",
    "windspeed",
    "wind_speed_10m",
    "speed"
]

direction_candidates = [
    "wind_direction",
    "wind_dir",
    "direction"
]


for name in speed_candidates:

    if name in ds_selected.data_vars:

        speed_name = name
        break


for name in direction_candidates:

    if name in ds_selected.data_vars:

        direction_name = name
        break


print(
    f"Existing wind speed variable     : "
    f"{speed_name}"
)

print(
    f"Existing wind direction variable : "
    f"{direction_name}"
)


# ======================================================================
# STEP 8 — REQUIRE VALID WIND DATA PATH
# ======================================================================

if u_name is None or v_name is None:

    if speed_name is None:

        print()
        print("FAIL: Could not find either:")
        print("  1. U/V wind components")
        print("  2. An existing wind_speed variable")

        print()
        print("Available variables:")

        for name in ds_selected.data_vars:
            print(f"  - {name}")

        ds.close()
        sys.exit(1)


# ======================================================================
# HELPER — IDENTIFY MISSING/FILL VALUES
# ======================================================================

def clean_real_values(data_array, variable_name):
    """
    Load a source variable and convert only source-defined
    missing/fill values and non-finite values to NaN.

    No interpolation.
    No imputation.
    No fabricated values.

    xarray/netCDF4 normally decodes CF scale_factor/add_offset and
    masks fill values automatically. This function additionally
    checks the decoded array against source metadata so that unusual
    finite sentinel values cannot be treated as observations.
    """

    da = data_array.load()

    values = np.asarray(
        da.values,
        dtype=float
    )

    original_shape = values.shape

    # --------------------------------------------------------------
    # Metadata values
    # --------------------------------------------------------------

    fill_values = []

    for attr_name in [
        "_FillValue",
        "missing_value"
    ]:

        if attr_name in da.attrs:

            raw_value = da.attrs[attr_name]

            try:

                raw_array = np.asarray(
                    raw_value,
                    dtype=float
                ).ravel()

                for item in raw_array:

                    if np.isfinite(item):
                        fill_values.append(float(item))

            except Exception:
                pass


    # --------------------------------------------------------------
    # Also inspect encoding metadata.
    # --------------------------------------------------------------

    for attr_name in [
        "_FillValue",
        "missing_value"
    ]:

        if attr_name in da.encoding:

            raw_value = da.encoding[attr_name]

            try:

                raw_array = np.asarray(
                    raw_value,
                    dtype=float
                ).ravel()

                for item in raw_array:

                    if np.isfinite(item):
                        fill_values.append(float(item))

            except Exception:
                pass


    # Remove duplicate metadata values
    fill_values = sorted(
        set(fill_values)
    )


    print()
    print(
        f"Variable {variable_name} source missing/fill "
        f"metadata values:"
    )

    if fill_values:

        for value in fill_values:
            print(f"  {value}")

    else:

        print("  None explicitly exposed by xarray")


    # --------------------------------------------------------------
    # First remove non-finite values.
    # --------------------------------------------------------------

    finite_mask = np.isfinite(values)

    cleaned = values.copy()

    cleaned[~finite_mask] = np.nan


    # --------------------------------------------------------------
    # IMPORTANT:
    #
    # Because xarray may already decode/mask _FillValue, the source
    # sentinel may no longer appear in da.values.
    #
    # We nevertheless check any exposed finite fill values.
    # --------------------------------------------------------------

    fill_mask_count = 0

    for fill_value in fill_values:

        mask = np.isclose(
            cleaned,
            fill_value,
            rtol=0,
            atol=0
        )

        count = int(
            np.count_nonzero(mask)
        )

        if count > 0:

            cleaned[mask] = np.nan
            fill_mask_count += count


    print(
        f"Non-finite source cells converted to NaN: "
        f"{int(np.count_nonzero(~finite_mask)):,}"
    )

    print(
        f"Explicit finite fill/sentinel cells masked: "
        f"{fill_mask_count:,}"
    )

    if cleaned.shape != original_shape:

        print(
            "FAIL: Cleaning operation changed data shape."
        )

        raise RuntimeError(
            "Wind data shape changed during missing-value handling."
        )


    return cleaned, fill_values


# ======================================================================
# STEP 9 — LOAD REAL WIND DATA
# ======================================================================

print()
print("7. Loading real wind data...")
print("-" * 70)


if u_name is not None and v_name is not None:

    print(f"Loading U: {u_name}")
    print(f"Loading V: {v_name}")


    # --------------------------------------------------------------
    # Correct source missing/fill handling
    # --------------------------------------------------------------

    u_values, u_fill_values = clean_real_values(
        ds_selected[u_name],
        u_name
    )

    v_values, v_fill_values = clean_real_values(
        ds_selected[v_name],
        v_name
    )


    print()
    print(f"U shape: {u_values.shape}")
    print(f"V shape: {v_values.shape}")


    # --------------------------------------------------------------
    # Ensure dimensions match
    # --------------------------------------------------------------

    if u_values.shape != v_values.shape:

        print(
            "FAIL: U and V shapes do not match."
        )

        ds.close()
        sys.exit(1)


    # --------------------------------------------------------------
    # Valid U/V cells
    # --------------------------------------------------------------

    u_finite = np.isfinite(
        u_values
    )

    v_finite = np.isfinite(
        v_values
    )

    valid_uv = (
        u_finite
        &
        v_finite
    )


    u_valid_count = int(
        np.count_nonzero(u_finite)
    )

    v_valid_count = int(
        np.count_nonzero(v_finite)
    )

    uv_valid_count = int(
        np.count_nonzero(valid_uv)
    )


    print()
    print(
        f"Valid U observations: "
        f"{u_valid_count:,}"
    )

    print(
        f"Valid V observations: "
        f"{v_valid_count:,}"
    )

    print(
        f"Cells with valid U AND V: "
        f"{uv_valid_count:,}"
    )


    # --------------------------------------------------------------
    # Wind speed
    # --------------------------------------------------------------

    print()
    print(
        "Calculating wind speed from REAL U/V values..."
    )

    wind_speed = np.full(
        u_values.shape,
        np.nan,
        dtype=float
    )

    wind_speed[valid_uv] = np.sqrt(
        u_values[valid_uv] ** 2
        +
        v_values[valid_uv] ** 2
    )


    # --------------------------------------------------------------
    # Wind direction
    #
    # Meteorological convention:
    # direction FROM which the wind is coming.
    # --------------------------------------------------------------

    print(
        "Calculating wind direction from REAL U/V values..."
    )

    wind_direction = np.full(
        u_values.shape,
        np.nan,
        dtype=float
    )

    wind_direction[valid_uv] = (
        np.degrees(
            np.arctan2(
                -u_values[valid_uv],
                -v_values[valid_uv]
            )
        )
        + 360.0
    ) % 360.0


    wind_source_method = (
        "wind_speed and wind_direction deterministically "
        "derived from real eastward and northward wind "
        "components after masking source-defined missing/fill "
        "values"
    )


else:

    # --------------------------------------------------------------
    # Source-provided wind speed
    # --------------------------------------------------------------

    print()
    print(
        f"Using source-provided real wind speed: "
        f"{speed_name}"
    )

    wind_speed, speed_fill_values = clean_real_values(
        ds_selected[speed_name],
        speed_name
    )


    if direction_name is not None:

        print(
            f"Using source-provided real wind direction: "
            f"{direction_name}"
        )

        wind_direction, direction_fill_values = (
            clean_real_values(
                ds_selected[direction_name],
                direction_name
            )
        )

    else:

        print()
        print(
            "WARNING: Source provides wind speed but "
            "no wind direction."
        )

        wind_direction = np.full(
            wind_speed.shape,
            np.nan,
            dtype=float
        )


    wind_source_method = (
        "real source-provided wind speed/direction after "
        "masking source-defined missing/fill values"
    )


# ======================================================================
# STEP 10 — DETERMINE GRID SHAPE
# ======================================================================

print()
print("8. Checking processed grid...")
print("-" * 70)

print(
    f"Latitude count : {len(lat)}"
)

print(
    f"Longitude count: {len(lon)}"
)

print(
    f"Wind shape     : {wind_speed.shape}"
)


expected_shape = (
    len(lat),
    len(lon)
)


if wind_speed.shape != expected_shape:

    print()
    print(
        "FAIL: Wind data shape does not match "
        "latitude/longitude grid."
    )

    print(
        f"Expected: {expected_shape}"
    )

    print(
        f"Actual  : {wind_speed.shape}"
    )

    ds.close()
    sys.exit(1)


print(
    "PASS: Wind shape matches latitude/longitude grid."
)


# ======================================================================
# STEP 11 — WIND SPEED STATISTICS
# ======================================================================

print()
print("=" * 70)
print("9. WIND SPEED STATISTICS")
print("=" * 70)


speed_finite = np.isfinite(
    wind_speed
)

speed_count = int(
    np.count_nonzero(speed_finite)
)

speed_missing = int(
    wind_speed.size - speed_count
)


if speed_count == 0:

    print(
        "FAIL: No valid real wind-speed observations found."
    )

    ds.close()
    sys.exit(1)


speed_min = float(
    np.nanmin(wind_speed)
)

speed_max = float(
    np.nanmax(wind_speed)
)

speed_mean = float(
    np.nanmean(wind_speed)
)


print(
    f"Total grid cells : {wind_speed.size:,}"
)

print(
    f"Valid values     : {speed_count:,}"
)

print(
    f"Missing values   : {speed_missing:,}"
)

print(
    f"Minimum          : {speed_min} m/s"
)

print(
    f"Maximum          : {speed_max} m/s"
)

print(
    f"Mean             : {speed_mean} m/s"
)


# ======================================================================
# BASIC PHYSICAL SANITY CHECK
# ======================================================================

if speed_min < 0:

    print(
        "FAIL: Wind speed contains a negative value."
    )

    ds.close()
    sys.exit(1)


print(
    "PASS: Wind speed is non-negative."
)


# ======================================================================
# DIRECTION STATISTICS
# ======================================================================

direction_finite = np.isfinite(
    wind_direction
)

direction_count = int(
    np.count_nonzero(direction_finite)
)

direction_missing = int(
    wind_direction.size - direction_count
)


print()
print("=" * 70)
print("WIND DIRECTION STATISTICS")
print("=" * 70)

print(
    f"Finite directions : {direction_count:,}"
)

print(
    f"Missing directions: {direction_missing:,}"
)


if direction_count > 0:

    direction_min = float(
        np.nanmin(wind_direction)
    )

    direction_max = float(
        np.nanmax(wind_direction)
    )

    print(
        f"Minimum direction : "
        f"{direction_min} degrees"
    )

    print(
        f"Maximum direction : "
        f"{direction_max} degrees"
    )


    if (
        direction_min < 0
        or
        direction_max >= 360
    ):

        print(
            "FAIL: Wind direction is outside "
            "the valid 0–360 degree range."
        )

        ds.close()
        sys.exit(1)


    print(
        "PASS: Wind direction is within "
        "0–360 degrees."
    )


# ======================================================================
# STEP 12 — CREATE PROCESSED XARRAY DATASET
# ======================================================================

print()
print("10. Creating processed wind NetCDF...")
print("-" * 70)


if (
    u_name is not None
    and
    v_name is not None
):

    output_dims = ds_selected[
        u_name
    ].dims

else:

    output_dims = ds_selected[
        speed_name
    ].dims


# ----------------------------------------------------------------------
# Coordinates copied from REAL source
# ----------------------------------------------------------------------

output_coords = {}

for coord_name in ds_selected.coords:

    if coord_name == "time":
        continue

    output_coords[coord_name] = ds_selected[
        coord_name
    ]


# ----------------------------------------------------------------------
# Processed variables
# ----------------------------------------------------------------------

data_vars = {
    "wind_speed": (
        output_dims,
        wind_speed
    ),

    "wind_direction": (
        output_dims,
        wind_direction
    )
}


# Include U/V if available
if (
    u_name is not None
    and
    v_name is not None
):

    data_vars["eastward_wind"] = (
        output_dims,
        u_values
    )

    data_vars["northward_wind"] = (
        output_dims,
        v_values
    )


processed = xr.Dataset(
    data_vars=data_vars,
    coords=output_coords
)


# ======================================================================
# METADATA
# ======================================================================

processed.attrs[
    "source_dataset"
] = SOURCE_DATASET

processed.attrs[
    "observation_date"
] = observation_date

processed.attrs[
    "observation_time"
] = str(
    selected_timestamp
)

processed.attrs[
    "source_file"
] = INPUT_FILE

processed.attrs[
    "native_grid"
] = (
    "Original Copernicus ASCAT native grid preserved; "
    "no boundary extrapolation"
)

processed.attrs[
    "processing"
] = (
    "No interpolation, no imputation, no spatial averaging, "
    "no temporal interpolation, no resampling"
)

processed.attrs[
    "missing_value_handling"
] = (
    "Source-defined fill/missing values are represented as NaN; "
    "no missing observations are filled"
)

processed.attrs[
    "wind_derivation"
] = wind_source_method


processed[
    "wind_speed"
].attrs[
    "long_name"
] = "Surface wind speed"

processed[
    "wind_speed"
].attrs[
    "units"
] = "m s-1"


processed[
    "wind_direction"
].attrs[
    "long_name"
] = (
    "Meteorological wind direction "
    "(direction from which wind is coming)"
)

processed[
    "wind_direction"
].attrs[
    "units"
] = "degrees"


# ======================================================================
# SAVE PROCESSED NETCDF
# ======================================================================

processed.to_netcdf(
    OUTPUT_NC
)

print(
    "PASS: Processed wind NetCDF saved:"
)

print(
    OUTPUT_NC
)


# ======================================================================
# STEP 13 — CREATE CSV GRID
# ======================================================================

print()
print("11. Creating SARGAWATCH wind CSV grid...")
print("-" * 70)


lat_2d, lon_2d = np.meshgrid(
    lat,
    lon,
    indexing="ij"
)


speed_flat = wind_speed.ravel()

direction_flat = wind_direction.ravel()

lat_flat = lat_2d.ravel()

lon_flat = lon_2d.ravel()


# ----------------------------------------------------------------------
# Only valid real wind-speed observations are exported.
# ----------------------------------------------------------------------

valid_csv = np.isfinite(
    speed_flat
)


valid_csv_count = int(
    np.count_nonzero(valid_csv)
)


csv_data = {
    "observation_date": np.full(
        valid_csv_count,
        observation_date
    ),

    "latitude": lat_flat[
        valid_csv
    ],

    "longitude": lon_flat[
        valid_csv
    ],

    "wind_speed": speed_flat[
        valid_csv
    ],

    "wind_direction": direction_flat[
        valid_csv
    ]
}


if (
    u_name is not None
    and
    v_name is not None
):

    csv_data[
        "eastward_wind"
    ] = u_values.ravel()[
        valid_csv
    ]

    csv_data[
        "northward_wind"
    ] = v_values.ravel()[
        valid_csv
    ]


wind_df = pd.DataFrame(
    csv_data
)


wind_df.to_csv(
    OUTPUT_CSV,
    index=False
)


print(
    f"PASS: Wind CSV saved with "
    f"{len(wind_df):,} real observations."
)

print(
    OUTPUT_CSV
)


# ======================================================================
# STEP 14 — VERIFY CSV VALUES
# ======================================================================

print()
print("12. Verifying CSV against processed arrays...")
print("-" * 70)


csv_speed = wind_df[
    "wind_speed"
].to_numpy(
    dtype=float
)


expected_csv_speed = speed_flat[
    valid_csv
]


if len(csv_speed) != len(
    expected_csv_speed
):

    print(
        "FAIL: CSV row count does not match "
        "valid processed observations."
    )

    ds.close()
    processed.close()
    sys.exit(1)


max_csv_difference = float(
    np.max(
        np.abs(
            csv_speed
            -
            expected_csv_speed
        )
    )
)


csv_value_mismatches = int(
    np.count_nonzero(
        ~np.isclose(
            csv_speed,
            expected_csv_speed,
            rtol=0,
            atol=1e-12
        )
    )
)


print(
    "Maximum CSV wind-speed difference:",
    max_csv_difference
)

print(
    "CSV wind-speed mismatches:",
    csv_value_mismatches
)


if csv_value_mismatches != 0:

    print(
        "FAIL: CSV values do not match "
        "processed wind-speed values."
    )

    ds.close()
    processed.close()
    sys.exit(1)


print(
    "PASS: CSV wind-speed values match "
    "processed values."
)


# ======================================================================
# VERIFY CSV COORDINATES
# ======================================================================

csv_lat = wind_df[
    "latitude"
].to_numpy(
    dtype=float
)

csv_lon = wind_df[
    "longitude"
].to_numpy(
    dtype=float
)


if not np.array_equal(
    csv_lat,
    lat_flat[valid_csv]
):

    print(
        "FAIL: CSV latitude values changed."
    )

    ds.close()
    processed.close()
    sys.exit(1)


if not np.array_equal(
    csv_lon,
    lon_flat[valid_csv]
):

    print(
        "FAIL: CSV longitude values changed."
    )

    ds.close()
    processed.close()
    sys.exit(1)


print(
    "PASS: CSV coordinates exactly match "
    "the native source grid."
)


# ======================================================================
# STEP 15 — RAW → PROCESSED VERIFICATION
# ======================================================================

print()
print("13. Verifying raw wind data against processed data...")
print("-" * 70)


raw_check = xr.open_dataset(
    INPUT_FILE,
    engine="netcdf4"
)


raw_selected = raw_check.isel(
    time=-1,
    drop=True
)


# ======================================================================
# U/V VERIFICATION
# ======================================================================

if (
    u_name is not None
    and
    v_name is not None
):

    print()
    print("Verifying U component...")

    raw_u, _ = clean_real_values(
        raw_selected[u_name],
        u_name
    )

    raw_v, _ = clean_real_values(
        raw_selected[v_name],
        v_name
    )


    # --------------------------------------------------------------
    # Masks
    # --------------------------------------------------------------

    raw_u_finite = np.isfinite(
        raw_u
    )

    raw_v_finite = np.isfinite(
        raw_v
    )

    processed_u_finite = np.isfinite(
        u_values
    )

    processed_v_finite = np.isfinite(
        v_values
    )


    u_mask_difference = int(
        np.count_nonzero(
            raw_u_finite
            !=
            processed_u_finite
        )
    )

    v_mask_difference = int(
        np.count_nonzero(
            raw_v_finite
            !=
            processed_v_finite
        )
    )


    # --------------------------------------------------------------
    # Compare valid values only
    # --------------------------------------------------------------

    u_valid = (
        raw_u_finite
        &
        processed_u_finite
    )

    v_valid = (
        raw_v_finite
        &
        processed_v_finite
    )


    if np.any(u_valid):

        max_u_difference = float(
            np.max(
                np.abs(
                    raw_u[u_valid]
                    -
                    u_values[u_valid]
                )
            )
        )

    else:

        max_u_difference = 0.0


    if np.any(v_valid):

        max_v_difference = float(
            np.max(
                np.abs(
                    raw_v[v_valid]
                    -
                    v_values[v_valid]
                )
            )
        )

    else:

        max_v_difference = 0.0


    print(
        f"U missing-mask differences: "
        f"{u_mask_difference}"
    )

    print(
        f"V missing-mask differences: "
        f"{v_mask_difference}"
    )

    print(
        f"Maximum U raw/processed difference: "
        f"{max_u_difference}"
    )

    print(
        f"Maximum V raw/processed difference: "
        f"{max_v_difference}"
    )


    if u_mask_difference != 0:

        print(
            "FAIL: U missing mask changed."
        )

        raw_check.close()
        ds.close()
        processed.close()

        sys.exit(1)


    if v_mask_difference != 0:

        print(
            "FAIL: V missing mask changed."
        )

        raw_check.close()
        ds.close()
        processed.close()

        sys.exit(1)


    if max_u_difference > 1e-12:

        print(
            "FAIL: U valid values changed."
        )

        raw_check.close()
        ds.close()
        processed.close()

        sys.exit(1)


    if max_v_difference > 1e-12:

        print(
            "FAIL: V valid values changed."
        )

        raw_check.close()
        ds.close()
        processed.close()

        sys.exit(1)


    print(
        "PASS: Raw U/V valid values and missing "
        "masks are preserved."
    )


# ======================================================================
# VERIFY DERIVED WIND SPEED
# ======================================================================

if (
    u_name is not None
    and
    v_name is not None
):

    print()
    print(
        "Verifying mathematically derived "
        "wind speed..."
    )


    expected_speed = np.full(
        u_values.shape,
        np.nan,
        dtype=float
    )


    valid = (
        np.isfinite(u_values)
        &
        np.isfinite(v_values)
    )


    expected_speed[valid] = np.sqrt(
        u_values[valid] ** 2
        +
        v_values[valid] ** 2
    )


    speed_valid = (
        np.isfinite(expected_speed)
        &
        np.isfinite(wind_speed)
    )


    speed_mask_difference = int(
        np.count_nonzero(
            np.isfinite(expected_speed)
            !=
            np.isfinite(wind_speed)
        )
    )


    if np.any(speed_valid):

        max_speed_difference = float(
            np.max(
                np.abs(
                    expected_speed[speed_valid]
                    -
                    wind_speed[speed_valid]
                )
            )
        )

    else:

        max_speed_difference = 0.0


    print(
        "Derived-speed mask differences:",
        speed_mask_difference
    )

    print(
        "Maximum derived wind-speed difference:",
        max_speed_difference
    )


    if speed_mask_difference != 0:

        print(
            "FAIL: Derived wind-speed missing mask "
            "does not match U/V validity."
        )

        raw_check.close()
        ds.close()
        processed.close()

        sys.exit(1)


    if max_speed_difference > 1e-12:

        print(
            "FAIL: Wind-speed derivation "
            "verification failed."
        )

        raw_check.close()
        ds.close()
        processed.close()

        sys.exit(1)


    print(
        "PASS: Wind speed is mathematically "
        "derived only from valid real U/V values."
    )


# ======================================================================
# VERIFY DERIVED WIND DIRECTION
# ======================================================================

if (
    u_name is not None
    and
    v_name is not None
):

    print()
    print(
        "Verifying mathematically derived "
        "wind direction..."
    )


    expected_direction = np.full(
        u_values.shape,
        np.nan,
        dtype=float
    )


    expected_direction[valid] = (
        np.degrees(
            np.arctan2(
                -u_values[valid],
                -v_values[valid]
            )
        )
        + 360.0
    ) % 360.0


    direction_valid = (
        np.isfinite(
            expected_direction
        )
        &
        np.isfinite(
            wind_direction
        )
    )


    direction_mask_difference = int(
        np.count_nonzero(
            np.isfinite(expected_direction)
            !=
            np.isfinite(wind_direction)
        )
    )


    if np.any(direction_valid):

        max_direction_difference = float(
            np.max(
                np.abs(
                    expected_direction[
                        direction_valid
                    ]
                    -
                    wind_direction[
                        direction_valid
                    ]
                )
            )
        )

    else:

        max_direction_difference = 0.0


    print(
        "Derived-direction mask differences:",
        direction_mask_difference
    )

    print(
        "Maximum derived direction difference:",
        max_direction_difference
    )


    if direction_mask_difference != 0:

        print(
            "FAIL: Derived wind-direction missing "
            "mask does not match U/V validity."
        )

        raw_check.close()
        ds.close()
        processed.close()

        sys.exit(1)


    if max_direction_difference > 1e-12:

        print(
            "FAIL: Wind-direction derivation "
            "verification failed."
        )

        raw_check.close()
        ds.close()
        processed.close()

        sys.exit(1)


    print(
        "PASS: Wind direction is mathematically "
        "derived only from valid real U/V values."
    )


raw_check.close()


# ======================================================================
# STEP 16 — CREATE WIND SPEED MAP
# ======================================================================

print()
print("14. Creating wind-speed map...")
print("-" * 70)


plt.figure(
    figsize=(12, 7)
)


plt.pcolormesh(
    lon,
    lat,
    wind_speed,
    shading="auto"
)


plt.colorbar(
    label="Wind Speed (m/s)"
)


plt.xlabel(
    "Longitude (°E)"
)

plt.ylabel(
    "Latitude (°N)"
)


plt.title(
    "SARGAWATCH - Indian Ocean Surface Wind Speed"
)


plt.xlim(
    EXPECTED_MIN_LON,
    EXPECTED_MAX_LON
)

plt.ylim(
    EXPECTED_MIN_LAT,
    EXPECTED_MAX_LAT
)


plt.grid(
    True,
    alpha=0.3
)


plt.savefig(
    OUTPUT_SPEED_MAP,
    dpi=200,
    bbox_inches="tight"
)

plt.close()


print(
    "PASS: Wind-speed map saved:"
)

print(
    OUTPUT_SPEED_MAP
)


# ======================================================================
# STEP 17 — CREATE WIND DIRECTION MAP
# ======================================================================

print()
print("15. Creating wind-direction map...")
print("-" * 70)


if np.isfinite(
    wind_direction
).any():

    plt.figure(
        figsize=(12, 7)
    )


    plt.pcolormesh(
        lon,
        lat,
        wind_direction,
        shading="auto"
    )


    plt.colorbar(
        label="Wind Direction (degrees)"
    )


    plt.xlabel(
        "Longitude (°E)"
    )

    plt.ylabel(
        "Latitude (°N)"
    )


    plt.title(
        "SARGAWATCH - Indian Ocean Wind Direction"
    )


    plt.xlim(
        EXPECTED_MIN_LON,
        EXPECTED_MAX_LON
    )

    plt.ylim(
        EXPECTED_MIN_LAT,
        EXPECTED_MAX_LAT
    )


    plt.grid(
        True,
        alpha=0.3
    )


    plt.savefig(
        OUTPUT_DIRECTION_MAP,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


    print(
        "PASS: Wind-direction map saved:"
    )

    print(
        OUTPUT_DIRECTION_MAP
    )

else:

    print(
        "WARNING: No finite wind-direction values "
        "available; direction map not created."
    )


# ======================================================================
# STEP 18 — FINAL REOPEN CHECK
# ======================================================================

print()
print(
    "16. Reopening processed NetCDF for final check..."
)

print("-" * 70)


processed_check = xr.open_dataset(
    OUTPUT_NC,
    engine="netcdf4"
)


if (
    "wind_speed"
    not in
    processed_check.data_vars
):

    print(
        "FAIL: wind_speed missing from "
        "processed NetCDF."
    )

    processed_check.close()
    ds.close()
    processed.close()

    sys.exit(1)


if (
    "wind_direction"
    not in
    processed_check.data_vars
):

    print(
        "FAIL: wind_direction missing from "
        "processed NetCDF."
    )

    processed_check.close()
    ds.close()
    processed.close()

    sys.exit(1)


processed_speed_check = np.asarray(
    processed_check[
        "wind_speed"
    ].values,
    dtype=float
)


processed_direction_check = np.asarray(
    processed_check[
        "wind_direction"
    ].values,
    dtype=float
)


# ----------------------------------------------------------------------
# Compare masks first
# ----------------------------------------------------------------------

speed_reopen_mask_difference = int(
    np.count_nonzero(
        np.isfinite(
            processed_speed_check
        )
        !=
        np.isfinite(
            wind_speed
        )
    )
)


direction_reopen_mask_difference = int(
    np.count_nonzero(
        np.isfinite(
            processed_direction_check
        )
        !=
        np.isfinite(
            wind_direction
        )
    )
)


# ----------------------------------------------------------------------
# Compare valid values only
# ----------------------------------------------------------------------

speed_reopen_valid = (
    np.isfinite(
        processed_speed_check
    )
    &
    np.isfinite(
        wind_speed
    )
)


direction_reopen_valid = (
    np.isfinite(
        processed_direction_check
    )
    &
    np.isfinite(
        wind_direction
    )
)


if np.any(speed_reopen_valid):

    speed_reopen_difference = float(
        np.max(
            np.abs(
                processed_speed_check[
                    speed_reopen_valid
                ]
                -
                wind_speed[
                    speed_reopen_valid
                ]
            )
        )
    )

else:

    speed_reopen_difference = 0.0


if np.any(direction_reopen_valid):

    direction_reopen_difference = float(
        np.max(
            np.abs(
                processed_direction_check[
                    direction_reopen_valid
                ]
                -
                wind_direction[
                    direction_reopen_valid
                ]
            )
        )
    )

else:

    direction_reopen_difference = 0.0


print(
    "Wind-speed reopen mask differences:",
    speed_reopen_mask_difference
)

print(
    "Wind-direction reopen mask differences:",
    direction_reopen_mask_difference
)

print(
    "Maximum wind-speed reopen difference:",
    speed_reopen_difference
)

print(
    "Maximum wind-direction reopen difference:",
    direction_reopen_difference
)


if speed_reopen_mask_difference != 0:

    print(
        "FAIL: Wind-speed missing mask changed "
        "after writing NetCDF."
    )

    processed_check.close()
    ds.close()
    processed.close()

    sys.exit(1)


if direction_reopen_mask_difference != 0:

    print(
        "FAIL: Wind-direction missing mask changed "
        "after writing NetCDF."
    )

    processed_check.close()
    ds.close()
    processed.close()

    sys.exit(1)


if speed_reopen_difference > 1e-12:

    print(
        "FAIL: Processed wind-speed valid values "
        "changed after writing NetCDF."
    )

    processed_check.close()
    ds.close()
    processed.close()

    sys.exit(1)


if direction_reopen_difference > 1e-12:

    print(
        "FAIL: Processed wind-direction valid values "
        "changed after writing NetCDF."
    )

    processed_check.close()
    ds.close()
    processed.close()

    sys.exit(1)


print(
    "PASS: Processed NetCDF values and missing "
    "masks verified."
)


processed_check.close()


# ======================================================================
# CLOSE DATASETS
# ======================================================================

ds.close()
processed.close()


# ======================================================================
# FINAL RESULT
# ======================================================================

print()
print("=" * 70)
print("STEP 17 WIND PROCESSING COMPLETE")
print("=" * 70)

print()
print(
    f"Observation date : {observation_date}"
)

print(
    f"Wind speed cells : {speed_count:,}"
)

print(
    f"Wind missing     : {speed_missing:,}"
)

print()
print("Native source grid:")
print(
    f"  Latitude : {lat_min} to {lat_max}"
)

print(
    f"  Longitude: {lon_min} to {lon_max}"
)

print()
print("Outputs:")
print(
    f"  {OUTPUT_NC}"
)

print(
    f"  {OUTPUT_CSV}"
)

print(
    f"  {OUTPUT_SPEED_MAP}"
)

if np.isfinite(
    wind_direction
).any():

    print(
        f"  {OUTPUT_DIRECTION_MAP}"
    )


print()
print("Scientific safety:")
print("  No interpolation")
print("  No imputation")
print("  No spatial averaging")
print("  No temporal interpolation")
print("  No resampling")
print("  No synthetic observations")
print("  Original coordinates preserved")
print("  Source fill/missing values masked only")
print("  Missing observations not filled")
print("  Derived wind variables are deterministic")

print()
print(
    "SARGAWATCH_RESULT=WIND_PROCESSING_COMPLETE"
)

print("=" * 70)