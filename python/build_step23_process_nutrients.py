"""
======================================================================
SARGAWATCH STEP 23
REAL NUTRIENT DATA PROCESSING
======================================================================

PURPOSE
-------
Process the already downloaded Copernicus Marine nutrient dataset.

SOURCE VARIABLES
----------------
no3  = Nitrate
po4  = Phosphate
si   = Dissolved Silicate

SCIENTIFIC SAFETY
-----------------
NO SYNTHETIC VALUES
NO IMPUTATION
NO INTERPOLATION
NO TEMPORAL INTERPOLATION
NO SPATIAL AVERAGING
NO RESAMPLING
NO FABRICATED VALUES
NO COORDINATE MODIFICATION

IMPORTANT
---------
The raw nutrient file is opened using h5py because the current Windows
environment has a broken netCDF4 DLL.

The source _FillValue is explicitly detected and converted to NaN
ONLY for representation of missing observations.

No missing nutrient value is replaced with another value.
======================================================================
"""

import os
import sys
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


print("=" * 70)
print("SARGAWATCH STEP 23")
print("REAL NUTRIENT DATA PROCESSING")
print("=" * 70)


# =====================================================================
# PATHS
# =====================================================================

INPUT_FILE = os.path.join(
    "datasets",
    "nutrients",
    "indian_ocean_nutrients.nc"
)

OUTPUT_FOLDER = "processed_data"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# =====================================================================
# CHECK INPUT
# =====================================================================

print("\n1. CHECKING RAW NUTRIENT FILE")
print("-" * 70)

if not os.path.exists(INPUT_FILE):

    print("FAIL: Nutrient file not found:")
    print(INPUT_FILE)

    print("\nSARGAWATCH_RESULT=NUTRIENT_PROCESSING_FAILED")
    sys.exit(1)

print("PASS: Raw nutrient file found:")
print(INPUT_FILE)

file_size = os.path.getsize(INPUT_FILE)

print(
    f"File size: {file_size / (1024 * 1024):.2f} MB"
)


# =====================================================================
# OPEN WITH H5PY
# =====================================================================

print("\n2. OPENING RAW NETCDF/HDF5 FILE")
print("-" * 70)

try:

    h5 = h5py.File(
        INPUT_FILE,
        "r"
    )

except Exception as error:

    print("FAIL: Could not open nutrient file with h5py.")
    print(error)

    print("\nSARGAWATCH_RESULT=NUTRIENT_PROCESSING_FAILED")
    sys.exit(1)

print("PASS: Raw nutrient file opened successfully with h5py.")


# =====================================================================
# CHECK REQUIRED DATASETS
# =====================================================================

print("\n3. CHECKING REQUIRED DATASETS")
print("-" * 70)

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

        print(f"FAIL: Required dataset missing: {name}")

        h5.close()

        print("\nSARGAWATCH_RESULT=NUTRIENT_PROCESSING_FAILED")
        sys.exit(1)

    print(f"PASS: {name}")


# =====================================================================
# READ COORDINATES
# =====================================================================

print("\n4. READING SOURCE COORDINATES")
print("-" * 70)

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

print(
    f"Latitude count : {len(latitude)}"
)

print(
    f"Longitude count: {len(longitude)}"
)

print(
    f"Depth count    : {len(depth)}"
)

print(
    f"Time count     : {len(time_values)}"
)


# =====================================================================
# COORDINATE VALIDATION
# =====================================================================

print("\n5. VALIDATING SOURCE COORDINATES")
print("-" * 70)

if not np.all(np.isfinite(latitude)):

    print("FAIL: Latitude contains non-finite values.")

    h5.close()

    print("\nSARGAWATCH_RESULT=NUTRIENT_PROCESSING_FAILED")
    sys.exit(1)


if not np.all(np.isfinite(longitude)):

    print("FAIL: Longitude contains non-finite values.")

    h5.close()

    print("\nSARGAWATCH_RESULT=NUTRIENT_PROCESSING_FAILED")
    sys.exit(1)


if not np.all(np.isfinite(depth)):

    print("FAIL: Depth contains non-finite values.")

    h5.close()

    print("\nSARGAWATCH_RESULT=NUTRIENT_PROCESSING_FAILED")
    sys.exit(1)


print(
    f"Latitude range : {latitude.min()} to {latitude.max()}"
)

print(
    f"Longitude range: {longitude.min()} to {longitude.max()}"
)

print(
    f"Depth range    : {depth.min()} to {depth.max()} m"
)

print("PASS: Coordinates are finite.")


# =====================================================================
# FIND ACTUAL SHALLOWEST SOURCE DEPTH
# =====================================================================

print("\n6. SELECTING ACTUAL SHALLOWEST SOURCE DEPTH")
print("-" * 70)

surface_depth_index = int(
    np.argmin(
        np.abs(depth)
    )
)

surface_depth = float(
    depth[surface_depth_index]
)

print(
    f"Selected depth index: {surface_depth_index}"
)

print(
    f"Selected source depth: {surface_depth} m"
)

EXPECTED_SURFACE_DEPTH = 0.4940253794193268

if not np.isclose(
    surface_depth,
    EXPECTED_SURFACE_DEPTH,
    rtol=0,
    atol=1e-6
):

    print("FAIL: Unexpected shallowest depth.")

    print(
        f"Expected approximately: {EXPECTED_SURFACE_DEPTH}"
    )

    h5.close()

    print("\nSARGAWATCH_RESULT=NUTRIENT_PROCESSING_FAILED")
    sys.exit(1)

print(
    "PASS: Exact shallowest source depth confirmed."
)


# =====================================================================
# READ RAW TIME METADATA
# =====================================================================

print("\n7. READING ACTUAL SOURCE OBSERVATION TIME")
print("-" * 70)

time_dataset = h5["time"]

time_units = time_dataset.attrs.get(
    "units",
    None
)

time_calendar = time_dataset.attrs.get(
    "calendar",
    "standard"
)


def decode_hdf5_attribute(value):

    """
    Convert HDF5 byte/string/array attributes into Python strings.
    """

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


time_units = (
    decode_hdf5_attribute(time_units)
    if time_units is not None
    else None
)

time_calendar = decode_hdf5_attribute(
    time_calendar
)

print(
    f"Raw time value: {time_values}"
)

print(
    f"Time units: {time_units}"
)

print(
    f"Calendar: {time_calendar}"
)


# =====================================================================
# DECODE ACTUAL TIME
# =====================================================================

actual_observation_time = None


if time_units is not None:

    try:

        decoded_time = pd.to_datetime(
            "1950-01-01"
        )

        # Copernicus CMEMS time coordinates are normally expressed
        # as hours since 1950-01-01.
        #
        # We only use this branch when the actual source metadata
        # explicitly contains that unit definition.

        units_lower = time_units.lower().strip()

        if units_lower.startswith(
            "hours since 1950-01-01"
        ):

            hours = float(
                np.asarray(
                    time_values
                ).reshape(-1)[0]
            )

            actual_observation_time = (
                decoded_time
                + pd.to_timedelta(
                    hours,
                    unit="h"
                )
            )

        elif units_lower.startswith(
            "days since 1950-01-01"
        ):

            days = float(
                np.asarray(
                    time_values
                ).reshape(-1)[0]
            )

            actual_observation_time = (
                decoded_time
                + pd.to_timedelta(
                    days,
                    unit="D"
                )
            )

        else:

            print(
                "WARNING: Time units are not one of the "
                "explicitly supported CMEMS forms."
            )

    except Exception as error:

        print(
            "WARNING: Could not decode source time:"
        )

        print(error)


if actual_observation_time is not None:

    print(
        "PASS: Actual observation time decoded:"
    )

    print(
        actual_observation_time
    )

else:

    print(
        "WARNING: Observation time could not be decoded."
    )

    print(
        "The raw time coordinate is preserved."
    )


# =====================================================================
# READ VARIABLE METADATA
# =====================================================================

print("\n8. READING NUTRIENT VARIABLE METADATA")
print("-" * 70)


def get_attr(dataset, name, default=None):

    if name not in dataset.attrs:

        return default

    return dataset.attrs[name]


variable_info = {}

for variable in [
    "no3",
    "po4",
    "si"
]:

    dataset = h5[variable]

    fill_value = get_attr(
        dataset,
        "_FillValue",
        None
    )

    valid_min = get_attr(
        dataset,
        "valid_min",
        None
    )

    valid_max = get_attr(
        dataset,
        "valid_max",
        None
    )

    units = get_attr(
        dataset,
        "units",
        None
    )

    variable_info[variable] = {
        "fill_value": fill_value,
        "valid_min": valid_min,
        "valid_max": valid_max,
        "units": units
    }

    print(f"\n{variable}")

    print(
        f"  _FillValue: {fill_value}"
    )

    print(
        f"  valid_min : {valid_min}"
    )

    print(
        f"  valid_max : {valid_max}"
    )

    print(
        f"  units     : {units}"
    )


# =====================================================================
# PROCESS ONE NUTRIENT
# =====================================================================

def process_nutrient(
    variable_name,
    surface_index
):

    print(
        f"\nProcessing {variable_name.upper()}..."
    )

    dataset = h5[variable_name]

    # --------------------------------------------------------------
    # Read ONLY the actual shallowest source depth.
    #
    # Dataset shape:
    #     time x depth x latitude x longitude
    # --------------------------------------------------------------

    raw = np.asarray(
        dataset[
            0,
            surface_index,
            :,
            :
        ],
        dtype=np.float64
    )

    print(
        f"Source array shape: {raw.shape}"
    )

    fill_value = variable_info[
        variable_name
    ]["fill_value"]

    valid_min = variable_info[
        variable_name
    ]["valid_min"]

    valid_max = variable_info[
        variable_name
    ]["valid_max"]

    # --------------------------------------------------------------
    # Convert only source fill values to NaN.
    #
    # This does NOT create data.
    # It only represents missing source observations.
    # --------------------------------------------------------------

    processed = raw.copy()

    missing_mask = ~np.isfinite(
        processed
    )

    if fill_value is not None:

        try:

            fill_scalar = float(
                np.asarray(
                    fill_value
                ).reshape(-1)[0]
            )

            missing_mask |= (
                processed == fill_scalar
            )

        except Exception:

            pass

    processed[
        missing_mask
    ] = np.nan

    # --------------------------------------------------------------
    # Respect source valid range.
    #
    # Values outside the documented source range are not converted
    # into new values. They are simply excluded as invalid.
    # --------------------------------------------------------------

    if valid_min is not None:

        try:

            min_value = float(
                np.asarray(
                    valid_min
                ).reshape(-1)[0]
            )

            processed[
                processed < min_value
            ] = np.nan

        except Exception:

            pass

    if valid_max is not None:

        try:

            max_value = float(
                np.asarray(
                    valid_max
                ).reshape(-1)[0]
            )

            processed[
                processed > max_value
            ] = np.nan

        except Exception:

            pass

    valid_mask = np.isfinite(
        processed
    )

    valid_count = int(
        valid_mask.sum()
    )

    missing_count = int(
        processed.size - valid_count
    )

    print(
        f"Valid observations  : {valid_count}"
    )

    print(
        f"Missing observations: {missing_count}"
    )

    if valid_count > 0:

        print(
            f"Minimum: {np.nanmin(processed)}"
        )

        print(
            f"Maximum: {np.nanmax(processed)}"
        )

        print(
            f"Mean   : {np.nanmean(processed)}"
        )

    else:

        print(
            "WARNING: No valid observations."
        )

    return processed


# =====================================================================
# PROCESS NO3 / PO4 / SI
# =====================================================================

print("\n9. PROCESSING NUTRIENT VARIABLES")
print("-" * 70)

no3_values = process_nutrient(
    "no3",
    surface_depth_index
)

po4_values = process_nutrient(
    "po4",
    surface_depth_index
)

si_values = process_nutrient(
    "si",
    surface_depth_index
)


# =====================================================================
# SHAPE VALIDATION
# =====================================================================

print("\n10. VALIDATING PROCESSED ARRAY SHAPES")
print("-" * 70)

expected_shape = (
    len(latitude),
    len(longitude)
)

for name, values in [
    ("nitrate", no3_values),
    ("phosphate", po4_values),
    ("silicate", si_values)
]:

    if values.shape != expected_shape:

        print(
            f"FAIL: {name} shape mismatch."
        )

        print(
            f"Expected: {expected_shape}"
        )

        print(
            f"Actual: {values.shape}"
        )

        h5.close()

        print(
            "\nSARGAWATCH_RESULT="
            "NUTRIENT_PROCESSING_FAILED"
        )

        sys.exit(1)

    print(
        f"PASS: {name} shape {values.shape}"
    )


# =====================================================================
# CREATE PROCESSED NETCDF
# =====================================================================

print("\n11. CREATING PROCESSED NUTRIENT NETCDF")
print("-" * 70)

output_nc = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_nutrients_processed.nc"
)


# ---------------------------------------------------------------------
# Use h5py directly to avoid the broken netCDF4 DLL.
#
# The processed file contains:
#
# latitude
# longitude
# nitrate
# phosphate
# silicate
#
# NaN values are stored as NaN.
# ---------------------------------------------------------------------

try:

    with h5py.File(
        output_nc,
        "w"
    ) as out:

        # ----------------------------------------------------------
        # Coordinates
        # ----------------------------------------------------------

        lat_dataset = out.create_dataset(
            "latitude",
            data=latitude,
            dtype="f8"
        )

        lon_dataset = out.create_dataset(
            "longitude",
            data=longitude,
            dtype="f8"
        )

        # ----------------------------------------------------------
        # Nutrients
        # ----------------------------------------------------------

        nitrate_dataset = out.create_dataset(
            "nitrate",
            data=no3_values,
            dtype="f8"
        )

        phosphate_dataset = out.create_dataset(
            "phosphate",
            data=po4_values,
            dtype="f8"
        )

        silicate_dataset = out.create_dataset(
            "silicate",
            data=si_values,
            dtype="f8"
        )

        # ----------------------------------------------------------
        # Coordinate attributes
        # ----------------------------------------------------------

        lat_dataset.attrs[
            "units"
        ] = "degrees_north"

        lon_dataset.attrs[
            "units"
        ] = "degrees_east"

        lat_dataset.attrs[
            "source"
        ] = "Copernicus Marine Service"
        
        lon_dataset.attrs[
            "source"
        ] = "Copernicus Marine Service"

        # ----------------------------------------------------------
        # Nutrient attributes
        # ----------------------------------------------------------

        nitrate_dataset.attrs[
            "source_variable"
        ] = "no3"

        nitrate_dataset.attrs[
            "long_name"
        ] = "Nitrate"

        nitrate_dataset.attrs[
            "units"
        ] = "mmol m-3"

        nitrate_dataset.attrs[
            "source_file"
        ] = os.path.basename(INPUT_FILE)

        phosphate_dataset.attrs[
            "source_variable"
        ] = "po4"

        phosphate_dataset.attrs[
            "long_name"
        ] = "Phosphate"

        phosphate_dataset.attrs[
            "units"
        ] = "mmol m-3"

        phosphate_dataset.attrs[
            "source_file"
        ] = os.path.basename(INPUT_FILE)

        silicate_dataset.attrs[
            "source_variable"
        ] = "si"

        silicate_dataset.attrs[
            "long_name"
        ] = "Dissolved Silicate"

        silicate_dataset.attrs[
            "units"
        ] = "mmol m-3"

        silicate_dataset.attrs[
            "source_file"
        ] = os.path.basename(INPUT_FILE)

        # ----------------------------------------------------------
        # Processing provenance
        # ----------------------------------------------------------

        out.attrs[
            "title"
        ] = (
            "SARGAWATCH processed Indian Ocean "
            "surface nutrients"
        )

        out.attrs[
            "source"
        ] = (
            "Copernicus Marine Service"
        )

        out.attrs[
            "processing_method"
        ] = (
            "Direct extraction of source shallowest "
            "depth; no interpolation, imputation, "
            "spatial averaging, or resampling"
        )

        out.attrs[
            "source_file"
        ] = os.path.basename(INPUT_FILE)

        out.attrs[
            "source_depth_m"
        ] = surface_depth

        out.attrs[
            "source_time_raw"
        ] = str(
            np.asarray(
                time_values
            ).reshape(-1)[0]
        )

        if time_units is not None:

            out.attrs[
                "source_time_units"
            ] = time_units

        if actual_observation_time is not None:

            out.attrs[
                "source_observation_time"
            ] = str(
                actual_observation_time
            )

    print(
        "PASS: Processed nutrient NetCDF saved:"
    )

    print(
        output_nc
    )

except Exception as error:

    print(
        "FAIL: Could not create processed nutrient file."
    )

    print(error)

    h5.close()

    print(
        "\nSARGAWATCH_RESULT="
        "NUTRIENT_PROCESSING_FAILED"
    )

    sys.exit(1)


# =====================================================================
# CREATE CSV
# =====================================================================

print("\n12. CREATING PROCESSED NUTRIENT CSV")
print("-" * 70)

output_csv = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_nutrients_processed.csv"
)


# ---------------------------------------------------------------------
# IMPORTANT:
# The source grid is retained exactly.
# No averaging or spatial binning is performed.
# ---------------------------------------------------------------------

lat_grid, lon_grid = np.meshgrid(
    latitude,
    longitude,
    indexing="ij"
)

rows = pd.DataFrame(
    {
        "latitude": lat_grid.ravel(),
        "longitude": lon_grid.ravel(),
        "nitrate": no3_values.ravel(),
        "phosphate": po4_values.ravel(),
        "silicate": si_values.ravel()
    }
)


if actual_observation_time is not None:

    rows.insert(
        0,
        "observation_time",
        str(actual_observation_time)
    )

else:

    rows.insert(
        0,
        "observation_time",
        str(
            np.asarray(
                time_values
            ).reshape(-1)[0]
        )
    )


rows.insert(
    0,
    "source_file",
    os.path.basename(INPUT_FILE)
)

rows.insert(
    0,
    "source_depth_m",
    surface_depth
)


rows.to_csv(
    output_csv,
    index=False
)


print(
    "PASS: Processed nutrient CSV saved:"
)

print(
    output_csv
)

print(
    f"CSV rows: {len(rows):,}"
)


# =====================================================================
# CREATE MAPS
# =====================================================================

print("\n13. CREATING NUTRIENT MAPS")
print("-" * 70)


def create_map(
    values,
    title,
    colorbar_label,
    filename
):

    plt.figure(
        figsize=(12, 7)
    )

    plt.pcolormesh(
        longitude,
        latitude,
        values,
        shading="auto"
    )

    plt.colorbar(
        label=colorbar_label
    )

    plt.xlabel(
        "Longitude (°E)"
    )

    plt.ylabel(
        "Latitude (°N)"
    )

    plt.title(
        title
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

    output_path = os.path.join(
        OUTPUT_FOLDER,
        filename
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"PASS: Map saved: {output_path}"
    )


create_map(
    no3_values,
    "SARGAWATCH - Indian Ocean Surface Nitrate",
    "Nitrate (mmol m⁻³)",
    "indian_ocean_nitrate_map.png"
)

create_map(
    po4_values,
    "SARGAWATCH - Indian Ocean Surface Phosphate",
    "Phosphate (mmol m⁻³)",
    "indian_ocean_phosphate_map.png"
)

create_map(
    si_values,
    "SARGAWATCH - Indian Ocean Surface Silicate",
    "Silicate (mmol m⁻³)",
    "indian_ocean_silicate_map.png"
)


# =====================================================================
# CLOSE SOURCE
# =====================================================================

h5.close()


# =====================================================================
# FINAL OUTPUT CHECK
# =====================================================================

print("\n14. FINAL OUTPUT CHECK")
print("-" * 70)

outputs = [
    output_nc,
    output_csv,
    os.path.join(
        OUTPUT_FOLDER,
        "indian_ocean_nitrate_map.png"
    ),
    os.path.join(
        OUTPUT_FOLDER,
        "indian_ocean_phosphate_map.png"
    ),
    os.path.join(
        OUTPUT_FOLDER,
        "indian_ocean_silicate_map.png"
    )
]


all_outputs_exist = True

for output in outputs:

    if os.path.exists(output):

        size = os.path.getsize(output)

        print(
            f"PASS: {output} "
            f"({size / (1024 * 1024):.2f} MB)"
        )

    else:

        print(
            f"FAIL: Missing output: {output}"
        )

        all_outputs_exist = False


# =====================================================================
# FINAL RESULT
# =====================================================================

print("\n" + "=" * 70)

if all_outputs_exist:

    print(
        "NUTRIENT PROCESSING COMPLETE"
    )

    print("=" * 70)

    print(
        "SARGAWATCH_RESULT=NUTRIENT_PROCESSING_PASS"
    )

else:

    print(
        "NUTRIENT PROCESSING FAILED"
    )

    print("=" * 70)

    print(
        "SARGAWATCH_RESULT=NUTRIENT_PROCESSING_FAILED"
    )
