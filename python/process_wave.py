import os
import h5py
import numpy as np
import matplotlib.pyplot as plt


print("==============================================================")
print(" SARGAWATCH WAVE HEIGHT PROCESSING")
print(" HDF5 MODE - STRICT REAL DATA")
print("==============================================================")


# ==============================================================
# FILES
# ==============================================================

SOURCE_FILE = os.path.join(
    "datasets",
    "waves",
    "indian_ocean_wave_height.nc"
)

OUTPUT_FOLDER = "processed_data"

OUTPUT_NC = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_wave_height_processed.nc"
)

OUTPUT_PNG = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_wave_height_map.png"
)

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# ==============================================================
# CHECK SOURCE FILE
# ==============================================================

print("\n1. CHECKING WAVE SOURCE FILE")
print("--------------------------------------------------------------")

if not os.path.exists(SOURCE_FILE):

    print("❌ Source file not found:")
    print(SOURCE_FILE)

    raise SystemExit(1)


source_size = os.path.getsize(
    SOURCE_FILE
)

print("✅ Source file found:")
print(SOURCE_FILE)

print(
    f"Source file size: {source_size:,} bytes"
)

if source_size <= 0:

    print("❌ Source file is empty.")
    raise SystemExit(1)


# ==============================================================
# OPEN SOURCE
# ==============================================================

print("\n2. OPENING SOURCE WAVE DATASET")
print("--------------------------------------------------------------")

try:

    source = h5py.File(
        SOURCE_FILE,
        "r"
    )

except Exception as error:

    print("❌ Could not open Wave file:")
    print(error)

    raise SystemExit(1)


print("✅ HDF5 Wave file opened successfully.")

print(
    "\nRoot datasets:"
)

print(
    list(source.keys())
)


# ==============================================================
# REQUIRED DATASETS
# ==============================================================

print("\n3. CHECKING REQUIRED VARIABLES")
print("--------------------------------------------------------------")

required = [
    "VHM0",
    "latitude",
    "longitude",
    "time"
]

for name in required:

    if name not in source:

        print(
            f"❌ Missing required dataset: {name}"
        )

        source.close()
        raise SystemExit(1)

    print(
        f"✅ {name} found"
    )


# ==============================================================
# READ COORDINATES
# ==============================================================

print("\n4. READING SOURCE COORDINATES")
print("--------------------------------------------------------------")

latitude = np.asarray(
    source["latitude"][:],
    dtype=np.float64
)

longitude = np.asarray(
    source["longitude"][:],
    dtype=np.float64
)

time_raw = np.asarray(
    source["time"][:]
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
    "Time shape:",
    time_raw.shape
)


# ==============================================================
# COORDINATE CHECK
# ==============================================================

print("\n5. CHECKING COORDINATE RANGES")
print("--------------------------------------------------------------")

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


if not np.all(
    np.isfinite(latitude)
):

    print(
        "❌ Latitude contains non-finite values."
    )

    source.close()
    raise SystemExit(1)


if not np.all(
    np.isfinite(longitude)
):

    print(
        "❌ Longitude contains non-finite values."
    )

    source.close()
    raise SystemExit(1)


print(
    "✅ Latitude coordinates are finite."
)

print(
    "✅ Longitude coordinates are finite."
)


# ==============================================================
# REGION CHECK
# ==============================================================

print("\n6. CHECKING INDIAN OCEAN REGION")
print("--------------------------------------------------------------")

if (
    np.min(longitude) < 40
    or np.max(longitude) > 120
):

    print(
        "⚠️ Longitude outside configured region."
    )

else:

    print(
        "✅ Longitude within configured region."
    )


if (
    np.min(latitude) < -30
    or np.max(latitude) > 30
):

    print(
        "⚠️ Latitude outside configured region."
    )

else:

    print(
        "✅ Latitude within configured region."
    )


# ==============================================================
# TIME
# ==============================================================

print("\n7. CHECKING SOURCE TIME")
print("--------------------------------------------------------------")

time_dataset = source["time"]

time_units = time_dataset.attrs.get(
    "units",
    "NOT_SPECIFIED"
)

time_calendar = time_dataset.attrs.get(
    "calendar",
    "NOT_SPECIFIED"
)

print(
    "Raw time:",
    time_raw
)

print(
    "Time units:",
    time_units
)

print(
    "Calendar:",
    time_calendar
)


if len(time_raw) == 0:

    print(
        "❌ No source time found."
    )

    source.close()
    raise SystemExit(1)


# ==============================================================
# VHM0
# ==============================================================

print("\n8. READING RAW VHM0")
print("--------------------------------------------------------------")

vhm0 = source["VHM0"]

print(
    "Raw VHM0 shape:",
    vhm0.shape
)

print(
    "Raw VHM0 dtype:",
    vhm0.dtype
)


# ==============================================================
# VHM0 ATTRIBUTES
# ==============================================================

print("\n9. READING VHM0 METADATA")
print("--------------------------------------------------------------")

vhm0_attrs = dict(
    vhm0.attrs
)

for key, value in vhm0_attrs.items():

    print(
        f"{key}: {value}"
    )


# ==============================================================
# FILL VALUE
# ==============================================================

fill_value = vhm0.attrs.get(
    "_FillValue",
    None
)

if isinstance(
    fill_value,
    np.ndarray
):

    if fill_value.size > 0:

        fill_value = fill_value.flat[0]


print(
    "\nDetected _FillValue:",
    fill_value
)


# ==============================================================
# SCALE FACTOR
# ==============================================================

scale_factor = vhm0.attrs.get(
    "scale_factor",
    1.0
)

if isinstance(
    scale_factor,
    np.ndarray
):

    if scale_factor.size > 0:

        scale_factor = scale_factor.flat[0]


scale_factor = float(
    scale_factor
)


# ==============================================================
# ADD OFFSET
# ==============================================================

add_offset = vhm0.attrs.get(
    "add_offset",
    0.0
)

if isinstance(
    add_offset,
    np.ndarray
):

    if add_offset.size > 0:

        add_offset = add_offset.flat[0]


add_offset = float(
    add_offset
)


print(
    "Scale factor:",
    scale_factor
)

print(
    "Add offset:",
    add_offset
)


# ==============================================================
# LOAD RAW VALUES
# ==============================================================

print("\n10. LOADING RAW WAVE VALUES")
print("--------------------------------------------------------------")

raw_values = np.asarray(
    vhm0[:]
)

print(
    "Raw array loaded."
)

print(
    "Raw shape:",
    raw_values.shape
)


# ==============================================================
# SELECT SOURCE TIME
# ==============================================================

print("\n11. SELECTING SOURCE OBSERVATION")
print("--------------------------------------------------------------")

if raw_values.ndim == 3:

    if raw_values.shape[0] != 1:

        print(
            "⚠️ Multiple source time slices:",
            raw_values.shape[0]
        )

        print(
            "Selecting final source observation."
        )

    raw_selected = raw_values[-1]

    selected_time_raw = time_raw[-1]

elif raw_values.ndim == 2:

    raw_selected = raw_values

    selected_time_raw = time_raw[-1]

else:

    print(
        "❌ Unexpected VHM0 dimensions:",
        raw_values.shape
    )

    source.close()
    raise SystemExit(1)


print(
    "Selected VHM0 shape:",
    raw_selected.shape
)

print(
    "Selected raw time:",
    selected_time_raw
)


# ==============================================================
# GRID SHAPE
# ==============================================================

print("\n12. CHECKING GRID SHAPE")
print("--------------------------------------------------------------")

expected_shape = (
    len(latitude),
    len(longitude)
)

print(
    "Expected:",
    expected_shape
)

print(
    "Actual:",
    raw_selected.shape
)

if raw_selected.shape != expected_shape:

    print(
        "❌ VHM0 does not match latitude/longitude grid."
    )

    source.close()
    raise SystemExit(1)


print(
    "✅ VHM0 matches original source grid."
)


# ==============================================================
# MASK SOURCE FILL VALUES
# ==============================================================

print("\n13. MASKING SOURCE FILL VALUES")
print("--------------------------------------------------------------")

raw_float = raw_selected.astype(
    np.float64
)


if fill_value is not None:

    fill_mask = (
        raw_float == float(fill_value)
    )

else:

    fill_mask = np.zeros(
        raw_float.shape,
        dtype=bool
    )


total_cells = raw_float.size

fill_count = np.count_nonzero(
    fill_mask
)

print(
    "Total cells:",
    total_cells
)

print(
    "Source fill-value cells:",
    fill_count
)


# ==============================================================
# DECODE SOURCE VALUES
# ==============================================================

print("\n14. DECODING VHM0")
print("--------------------------------------------------------------")

decoded = np.full(
    raw_float.shape,
    np.nan,
    dtype=np.float64
)

valid_raw = ~fill_mask

decoded[valid_raw] = (
    raw_float[valid_raw]
    * scale_factor
    + add_offset
)


# ==============================================================
# FINAL VALID MASK
# ==============================================================

valid_mask = np.isfinite(
    decoded
)

valid_count = np.count_nonzero(
    valid_mask
)

missing_count = (
    decoded.size
    - valid_count
)


print(
    "Valid real observations:",
    valid_count
)

print(
    "Missing observations:",
    missing_count
)


# ==============================================================
# STATISTICS
# ==============================================================

print("\n15. WAVE HEIGHT STATISTICS")
print("--------------------------------------------------------------")

if valid_count == 0:

    print(
        "❌ No valid VHM0 observations."
    )

    source.close()
    raise SystemExit(1)


valid_values = decoded[
    valid_mask
]


minimum_value = np.min(
    valid_values
)

maximum_value = np.max(
    valid_values
)

mean_value = np.mean(
    valid_values
)


print(
    "Minimum:",
    minimum_value,
    "m"
)

print(
    "Maximum:",
    maximum_value,
    "m"
)

print(
    "Mean:",
    mean_value,
    "m"
)


# ==============================================================
# NEGATIVE CHECK
# ==============================================================

negative_count = np.count_nonzero(
    valid_values < 0
)

print(
    "Negative VHM0 values:",
    negative_count
)

if negative_count == 0:

    print(
        "✅ No negative significant wave heights."
    )

else:

    print(
        "⚠️ Negative values detected."
    )


# ==============================================================
# SOURCE METADATA
# ==============================================================

print("\n16. COLLECTING SOURCE METADATA")
print("--------------------------------------------------------------")

source_attrs = dict(
    source.attrs
)

print(
    "Root metadata fields:",
    len(source_attrs)
)

print(
    "VHM0 units:",
    vhm0.attrs.get(
        "units",
        "NOT_SPECIFIED"
    )
)

print(
    "VHM0 standard_name:",
    vhm0.attrs.get(
        "standard_name",
        "NOT_SPECIFIED"
    )
)

print(
    "VHM0 long_name:",
    vhm0.attrs.get(
        "long_name",
        "NOT_SPECIFIED"
    )
)


# ==============================================================
# CLOSE SOURCE
# ==============================================================

source.close()

print(
    "\n✅ Source file closed."
)


# ==============================================================
# CREATE PROCESSED NETCDF/HDF5
# ==============================================================

print("\n17. CREATING PROCESSED WAVE FILE")
print("--------------------------------------------------------------")


try:

    processed = h5py.File(
        OUTPUT_NC,
        "w"
    )

except Exception as error:

    print(
        "❌ Could not create processed file:"
    )

    print(error)

    raise SystemExit(1)


# ==============================================================
# CREATE DIMENSIONS
# ==============================================================

lat_dimension = processed.create_dataset(
    "latitude",
    data=latitude
)

lon_dimension = processed.create_dataset(
    "longitude",
    data=longitude
)

time_dimension = processed.create_dataset(
    "time",
    data=np.asarray(
        [selected_time_raw]
    )
)


# ==============================================================
# CREATE WAVE DATASET
# ==============================================================

wave_output = processed.create_dataset(
    "wave_height",
    data=decoded,
    dtype="float64"
)


# ==============================================================
# COORDINATE ATTRIBUTES
# ==============================================================

lat_dimension.attrs["units"] = "degrees_north"
lat_dimension.attrs["standard_name"] = "latitude"

lon_dimension.attrs["units"] = "degrees_east"
lon_dimension.attrs["standard_name"] = "longitude"

time_dimension.attrs["units"] = str(
    time_units
)

time_dimension.attrs["calendar"] = str(
    time_calendar
)


# ==============================================================
# WAVE ATTRIBUTES
# ==============================================================

wave_output.attrs["long_name"] = (
    "Spectral significant wave height (Hm0)"
)

wave_output.attrs["standard_name"] = (
    "sea_surface_wave_significant_height"
)

wave_output.attrs["units"] = "m"

wave_output.attrs["source_variable"] = "VHM0"

wave_output.attrs["source_dataset"] = (
    "cmems_mod_glo_wav_my_0.2deg_PT3H-i"
)

wave_output.attrs["source_file"] = (
    "indian_ocean_wave_height.nc"
)

wave_output.attrs["processing_method"] = (
    "Direct extraction of original VHM0 values "
    "with source fill-value masking and source "
    "scale-factor decoding"
)

wave_output.attrs["coordinate_modification"] = "none"

wave_output.attrs["synthetic_values"] = "none"

wave_output.attrs["imputation"] = "none"

wave_output.attrs["interpolation"] = "none"

wave_output.attrs["temporal_interpolation"] = "none"

wave_output.attrs["spatial_averaging"] = "none"

wave_output.attrs["resampling"] = "none"


# ==============================================================
# ROOT ATTRIBUTES
# ==============================================================

processed.attrs["title"] = (
    "SARGAWATCH Indian Ocean Significant Wave Height"
)

processed.attrs["source_dataset_id"] = (
    "cmems_mod_glo_wav_my_0.2deg_PT3H-i"
)

processed.attrs["source_variable"] = "VHM0"

processed.attrs["source_file"] = (
    "indian_ocean_wave_height.nc"
)

processed.attrs["source_time_raw"] = str(
    selected_time_raw
)

processed.attrs["source_time_units"] = str(
    time_units
)

processed.attrs["source_calendar"] = str(
    time_calendar
)

processed.attrs["region"] = (
    "40E to 120E, -30N to 30N"
)

processed.attrs["processing_method"] = (
    "Direct extraction of original source VHM0 grid"
)

processed.attrs["synthetic_values"] = "none"

processed.attrs["imputation"] = "none"

processed.attrs["interpolation"] = "none"

processed.attrs["temporal_interpolation"] = "none"

processed.attrs["spatial_averaging"] = "none"

processed.attrs["resampling"] = "none"

processed.attrs["coordinate_modification"] = "none"


# ==============================================================
# CLOSE PROCESSED FILE
# ==============================================================

processed.close()


if not os.path.exists(
    OUTPUT_NC
):

    print(
        "❌ Processed file was not created."
    )

    raise SystemExit(1)


processed_size = os.path.getsize(
    OUTPUT_NC
)


print(
    "✅ Processed Wave file saved:"
)

print(
    OUTPUT_NC
)

print(
    f"Processed file size: {processed_size:,} bytes"
)


# ==============================================================
# CREATE MAP
# ==============================================================

print("\n18. CREATING WAVE HEIGHT MAP")
print("--------------------------------------------------------------")

plt.figure(
    figsize=(12, 7)
)

plt.pcolormesh(
    longitude,
    latitude,
    decoded,
    shading="auto"
)

plt.colorbar(
    label="Significant Wave Height (m)"
)

plt.xlabel(
    "Longitude (°E)"
)

plt.ylabel(
    "Latitude (°N)"
)

plt.title(
    "SARGAWATCH - Indian Ocean Significant Wave Height"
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


if not os.path.exists(
    OUTPUT_PNG
):

    print(
        "❌ Wave map was not created."
    )

    raise SystemExit(1)


print(
    "✅ Wave height map saved:"
)

print(
    OUTPUT_PNG
)


# ==============================================================
# FINAL SUMMARY
# ==============================================================

print("\n==============================================================")
print(" WAVE HEIGHT PROCESSING SUMMARY")
print("==============================================================")


print("\nSource file:")
print(SOURCE_FILE)

print("\nProcessed file:")
print(OUTPUT_NC)

print("\nMap:")
print(OUTPUT_PNG)

print("\nSource variable:")
print("VHM0")

print("\nProcessed variable:")
print("wave_height")

print("\nRaw source time:")
print(selected_time_raw)

print("\nTime units:")
print(time_units)

print("\nGrid:")
print(
    f"{len(latitude)} latitude × "
    f"{len(longitude)} longitude"
)

print("\nTotal grid cells:")
print(total_cells)

print("\nValid real observations:")
print(valid_count)

print("\nMissing observations:")
print(missing_count)

print("\nMinimum:")
print(minimum_value, "m")

print("\nMaximum:")
print(maximum_value, "m")

print("\nMean:")
print(mean_value, "m")

print("\nScientific safety:")
print("NO synthetic values")
print("NO imputation")
print("NO interpolation")
print("NO temporal interpolation")
print("NO spatial averaging")
print("NO resampling")
print("NO coordinate modification")

print("\n==============================================================")
print(" WAVE HEIGHT PROCESSING COMPLETE")
print("==============================================================")

print(
    "\nSARGAWATCH_RESULT=WAVE_PROCESSING_PASS"
)