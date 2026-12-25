import os
import re
from datetime import datetime, timezone, timedelta

from copernicusmarine import subset, describe


print("==============================================")
print(" SARGAWATCH WAVE HEIGHT DOWNLOADER")
print(" DYNAMIC SOURCE-DATE VERSION")
print("==============================================")


# ==========================================================
# DATASET
# ==========================================================

DATASET_ID = "cmems_mod_glo_wav_my_0.2deg_PT3H-i"

VARIABLE = "VHM0"

# VHM0 = Significant Wave Height
# Unit = meters


# ==========================================================
# OUTPUT FOLDER
# ==========================================================

OUTPUT_FOLDER = "datasets/waves"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

OUTPUT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_wave_height.nc"
)


# ==========================================================
# INDIAN OCEAN REGION
# ==========================================================

MIN_LONGITUDE = 40
MAX_LONGITUDE = 120

MIN_LATITUDE = -30
MAX_LATITUDE = 30


# ==========================================================
# CONVERT CATALOGUE TIME TO UTC
# ==========================================================

def convert_catalogue_time(value, unit=None):

    if value is None:
        raise ValueError(
            "Catalogue returned no time value."
        )

    unit_text = str(unit or "").strip().lower()

    # ------------------------------------------------------
    # Remove explanatory text such as:
    # "(no leap seconds)"
    # ------------------------------------------------------

    unit_clean = re.sub(
        r"\s*\([^)]*\)",
        "",
        unit_text
    ).strip()

    # ------------------------------------------------------
    # Numeric value
    # ------------------------------------------------------

    numeric_value = float(value)

    # ------------------------------------------------------
    # Handle "milliseconds since ..."
    # ------------------------------------------------------

    if "milliseconds since" in unit_clean:

        reference_text = unit_clean.split(
            "milliseconds since",
            1
        )[1].strip()

        reference_text = (
            reference_text
            .replace("z", "")
            .strip()
        )

        reference_dt = datetime.strptime(
            reference_text,
            "%Y-%m-%d %H:%M:%S"
        ).replace(
            tzinfo=timezone.utc
        )

        return reference_dt + timedelta(
            milliseconds=numeric_value
        )

    # ------------------------------------------------------
    # Handle "microseconds since ..."
    # ------------------------------------------------------

    if "microseconds since" in unit_clean:

        reference_text = unit_clean.split(
            "microseconds since",
            1
        )[1].strip()

        reference_text = (
            reference_text
            .replace("z", "")
            .strip()
        )

        reference_dt = datetime.strptime(
            reference_text,
            "%Y-%m-%d %H:%M:%S"
        ).replace(
            tzinfo=timezone.utc
        )

        return reference_dt + timedelta(
            microseconds=numeric_value
        )

    # ------------------------------------------------------
    # Handle "seconds since ..."
    # ------------------------------------------------------

    if "seconds since" in unit_clean:

        reference_text = unit_clean.split(
            "seconds since",
            1
        )[1].strip()

        reference_text = (
            reference_text
            .replace("z", "")
            .strip()
        )

        reference_dt = datetime.strptime(
            reference_text,
            "%Y-%m-%d %H:%M:%S"
        ).replace(
            tzinfo=timezone.utc
        )

        return reference_dt + timedelta(
            seconds=numeric_value
        )

    # ------------------------------------------------------
    # Handle "minutes since ..."
    # ------------------------------------------------------

    if "minutes since" in unit_clean:

        reference_text = unit_clean.split(
            "minutes since",
            1
        )[1].strip()

        reference_text = (
            reference_text
            .replace("z", "")
            .strip()
        )

        reference_dt = datetime.strptime(
            reference_text,
            "%Y-%m-%d %H:%M:%S"
        ).replace(
            tzinfo=timezone.utc
        )

        return reference_dt + timedelta(
            minutes=numeric_value
        )

    # ------------------------------------------------------
    # Handle "hours since ..."
    # ------------------------------------------------------

    if "hours since" in unit_clean:

        reference_text = unit_clean.split(
            "hours since",
            1
        )[1].strip()

        reference_text = (
            reference_text
            .replace("z", "")
            .strip()
        )

        reference_dt = datetime.strptime(
            reference_text,
            "%Y-%m-%d %H:%M:%S"
        ).replace(
            tzinfo=timezone.utc
        )

        return reference_dt + timedelta(
            hours=numeric_value
        )

    # ------------------------------------------------------
    # Handle "days since ..."
    # ------------------------------------------------------

    if "days since" in unit_clean:

        reference_text = unit_clean.split(
            "days since",
            1
        )[1].strip()

        reference_text = (
            reference_text
            .replace("z", "")
            .strip()
        )

        reference_dt = datetime.strptime(
            reference_text,
            "%Y-%m-%d %H:%M:%S"
        ).replace(
            tzinfo=timezone.utc
        )

        return reference_dt + timedelta(
            days=numeric_value
        )

    # ------------------------------------------------------
    # Fallback for Unix milliseconds
    # ------------------------------------------------------

    if "millisecond" in unit_clean:

        return datetime.fromtimestamp(
            numeric_value / 1000.0,
            tz=timezone.utc
        )

    # ------------------------------------------------------
    # Fallback for Unix seconds
    # ------------------------------------------------------

    return datetime.fromtimestamp(
        numeric_value,
        tz=timezone.utc
    )


# ==========================================================
# FIND ACTUAL LATEST AVAILABLE OBSERVATION
# ==========================================================

def get_latest_available_time():

    print("\n==============================================")
    print(" CHECKING COPERNICUS MARINE CATALOGUE")
    print("==============================================")

    print("\nDataset ID:")
    print(DATASET_ID)

    print("\nRequesting dataset metadata...")

    catalogue = describe(
        dataset_id=DATASET_ID,
        disable_progress_bar=True
    )

    # ------------------------------------------------------
    # Check products
    # ------------------------------------------------------

    if not catalogue.products:

        raise RuntimeError(
            "Copernicus catalogue returned no products."
        )

    product = catalogue.products[0]

    print("\nDataset found:")
    print(
        getattr(
            product,
            "title",
            "Unknown"
        )
    )

    # ------------------------------------------------------
    # Check datasets
    # ------------------------------------------------------

    if not product.datasets:

        raise RuntimeError(
            "Copernicus catalogue returned no datasets."
        )

    dataset = product.datasets[0]

    print("\nDataset ID:")
    print(
        getattr(
            dataset,
            "dataset_id",
            DATASET_ID
        )
    )

    # ------------------------------------------------------
    # Dataset version
    # ------------------------------------------------------

    if not dataset.versions:

        raise RuntimeError(
            "No dataset versions were returned."
        )

    version = dataset.versions[0]

    print("\nDataset version:")
    print(
        getattr(
            version,
            "label",
            "Unknown"
        )
    )

    # ------------------------------------------------------
    # Default part
    # ------------------------------------------------------

    part = version.get_part("default")

    # ------------------------------------------------------
    # Coordinates
    # ------------------------------------------------------

    coordinates = part.get_coordinates()

    if "time" not in coordinates:

        raise RuntimeError(
            "Dataset does not expose a time coordinate."
        )

    time_coordinate = coordinates["time"][0]

    minimum_value = time_coordinate.minimum_value
    maximum_value = time_coordinate.maximum_value
    coordinate_unit = time_coordinate.coordinate_unit

    print("\nTime coordinate:")
    print("Minimum:", minimum_value)
    print("Maximum:", maximum_value)
    print("Unit   :", coordinate_unit)

    # ------------------------------------------------------
    # Convert maximum catalogue value
    # ------------------------------------------------------

    latest_datetime = convert_catalogue_time(
        maximum_value,
        coordinate_unit
    )

    return latest_datetime


# ==========================================================
# MAIN
# ==========================================================

try:

    # ------------------------------------------------------
    # Determine actual latest source observation
    # ------------------------------------------------------

    latest_datetime = get_latest_available_time()

    DATE = latest_datetime.strftime(
        "%Y-%m-%d"
    )

    TIME = latest_datetime.strftime(
        "%H:%M:%S"
    )

    DATETIME = latest_datetime.strftime(
        "%Y-%m-%dT%H:%M:%S"
    )

    # ------------------------------------------------------
    # Display selected observation
    # ------------------------------------------------------

    print("\n==============================================")
    print(" ACTUAL SOURCE OBSERVATION SELECTED")
    print("==============================================")

    print("\nDataset:")
    print(DATASET_ID)

    print("\nVariable:")
    print("VHM0 = Significant Wave Height")

    print("\nUnit:")
    print("meters")

    print("\nRegion:")
    print(
        f"Longitude: {MIN_LONGITUDE}E to "
        f"{MAX_LONGITUDE}E"
    )

    print(
        f"Latitude : {MIN_LATITUDE} to "
        f"{MAX_LATITUDE}"
    )

    print("\nActual catalogue latest observation:")
    print(
        latest_datetime.isoformat()
    )

    print("\nExact download request:")
    print(DATETIME)

    print("\nOutput file:")
    print(OUTPUT_FILE)

    # ------------------------------------------------------
    # Download
    # ------------------------------------------------------

    print("\n==============================================")
    print(" STARTING WAVE HEIGHT DOWNLOAD")
    print("==============================================")

    subset(
        dataset_id=DATASET_ID,

        variables=[VARIABLE],

        minimum_longitude=MIN_LONGITUDE,
        maximum_longitude=MAX_LONGITUDE,

        minimum_latitude=MIN_LATITUDE,
        maximum_latitude=MAX_LATITUDE,

        start_datetime=DATETIME,
        end_datetime=DATETIME,

        output_filename=OUTPUT_FILE,

        # No scientific transformation
        netcdf_compression_level=0
    )

    # ------------------------------------------------------
    # Verify output
    # ------------------------------------------------------

    if not os.path.exists(OUTPUT_FILE):

        raise RuntimeError(
            "Download completed but output file "
            "was not created."
        )

    file_size = os.path.getsize(
        OUTPUT_FILE
    )

    if file_size <= 0:

        raise RuntimeError(
            "Output file exists but is empty."
        )

    # ------------------------------------------------------
    # SUCCESS
    # ------------------------------------------------------

    print("\n==============================================")
    print(" WAVE HEIGHT DOWNLOAD SUCCESSFUL")
    print("==============================================")

    print("\nFile saved:")
    print(OUTPUT_FILE)

    print("\nFile size:")
    print(
        f"{file_size:,} bytes"
    )

    print("\nActual source observation:")
    print(
        latest_datetime.isoformat()
    )

    print("\nVariable:")
    print(VARIABLE)

    print("\nRegion:")
    print(
        f"{MIN_LONGITUDE}E to "
        f"{MAX_LONGITUDE}E"
    )

    print(
        f"{MIN_LATITUDE} to "
        f"{MAX_LATITUDE}"
    )

    print(
        "\nSARGAWATCH_RESULT="
        "WAVE_DOWNLOAD_COMPLETE"
    )


except Exception as error:

    print("\n==============================================")
    print(" WAVE HEIGHT DOWNLOAD FAILED")
    print("==============================================")

    print("\nError:")
    print(error)

    print(
        "\nSARGAWATCH_RESULT="
        "WAVE_DOWNLOAD_FAILED"
    )