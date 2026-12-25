"""
======================================================================
SARGAWATCH STEP 10
AUTOMATIC SSH DOWNLOAD
======================================================================

PURPOSE
-------
Download the latest REAL available Sea Surface Height (SSH)
observation from Copernicus Marine.

DATASET
-------
cmems_mod_glo_phy_my_0.083deg_P1D-m

VARIABLE
--------
zos = sea_surface_height_above_geoid
Units = metres

REGION
------
Longitude: 40E to 120E
Latitude : 30S to 30N

DATE
----
Automatically obtained from Copernicus dataset metadata.

IMPORTANT
---------
The script does NOT use a hard-coded date.

It:
1. Reads Copernicus metadata.
2. Finds the actual temporal maximum for zos.
3. Compares it with today's UTC date.
4. Selects the latest real date that is not in the future.
5. Downloads exactly that observation.
6. Does NOT use depth because zos is a surface variable.
7. Does NOT interpolate.
8. Does NOT resample.
9. Does NOT average.
10. Does NOT fabricate values.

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
======================================================================
"""

import os
import sys
from datetime import datetime, timezone

import copernicusmarine


# =====================================================================
# CONFIGURATION
# =====================================================================

DATASET_ID = "cmems_mod_glo_phy_my_0.083deg_P1D-m"

OUTPUT_FOLDER = os.path.join(
    "datasets",
    "ssh"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_ssh_download.nc"
)

# Indian Ocean region
MIN_LONGITUDE = 40.0
MAX_LONGITUDE = 120.0

MIN_LATITUDE = -30.0
MAX_LATITUDE = 30.0

# SSH variable
VARIABLE = "zos"


# =====================================================================
# HEADER
# =====================================================================

print("=" * 70)
print("SARGAWATCH STEP 10")
print("AUTOMATIC SSH DOWNLOAD")
print("=" * 70)

print()
print("Dataset:")
print(DATASET_ID)

print()
print("Variable:")
print("zos = sea_surface_height_above_geoid")
print("Units = metres")

print()
print("Region:")
print(f"Longitude: {MIN_LONGITUDE}E to {MAX_LONGITUDE}E")
print(f"Latitude : {MIN_LATITUDE} to {MAX_LATITUDE}")

print()
print("Date:")
print("AUTOMATIC")
print("Date will be obtained from Copernicus metadata.")

print()
print("Depth:")
print("NOT USED")
print("zos is a surface variable and has no depth coordinate.")

print()


# =====================================================================
# CREATE OUTPUT DIRECTORY
# =====================================================================

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# =====================================================================
# CURRENT UTC DATE
# =====================================================================

TODAY_UTC = datetime.now(
    timezone.utc
).date()

print("=" * 70)
print("CURRENT UTC DATE")
print("=" * 70)

print(TODAY_UTC)


# =====================================================================
# GET COPERNICUS METADATA
# =====================================================================

print()
print("=" * 70)
print("READING COPERNICUS DATASET METADATA")
print("=" * 70)

try:

    catalogue = copernicusmarine.describe(
        dataset_id=DATASET_ID,
        disable_progress_bar=False,
        raise_on_error=True
    )

    print()
    print("PASS: Copernicus metadata retrieved.")

except Exception as error:

    print()
    print("=" * 70)
    print("❌ METADATA DOWNLOAD FAILED")
    print("=" * 70)

    print(error)

    print()
    print("No SSH file was created.")
    print("The script will not guess a date.")

    sys.exit(1)


# =====================================================================
# FIND DATASET
# =====================================================================

print()
print("=" * 70)
print("LOCATING DATASET")
print("=" * 70)

try:

    target_dataset = None

    for product in catalogue.products:

        for dataset in product.datasets:

            if dataset.dataset_id == DATASET_ID:

                target_dataset = dataset
                break

        if target_dataset is not None:
            break

    if target_dataset is None:

        raise RuntimeError(
            f"Dataset not found in Copernicus metadata: {DATASET_ID}"
        )

    print("PASS: Dataset found.")
    print("Dataset ID:", target_dataset.dataset_id)
    print("Dataset name:", target_dataset.dataset_name)

except Exception as error:

    print()
    print("❌ DATASET METADATA PARSING FAILED")
    print(error)

    sys.exit(1)


# =====================================================================
# FIND zos TIME COORDINATE
# =====================================================================

print()
print("=" * 70)
print("FINDING REAL zos TEMPORAL COVERAGE")
print("=" * 70)

maximum_time_ms = None
minimum_time_ms = None

try:

    # The metadata structure returned by copernicusmarine 2.4.1
    # contains versions -> parts -> services -> variables.

    for version in target_dataset.versions:

        for part in version.parts:

            for service in part.services:

                for variable in service.variables:

                    if variable.short_name != VARIABLE:
                        continue

                    # Only use services that actually expose
                    # coordinate metadata.
                    for coordinate in variable.coordinates:

                        if coordinate.coordinate_id != "time":
                            continue

                        if coordinate.minimum_value is not None:

                            if (
                                minimum_time_ms is None
                                or coordinate.minimum_value < minimum_time_ms
                            ):
                                minimum_time_ms = coordinate.minimum_value

                        if coordinate.maximum_value is not None:

                            if (
                                maximum_time_ms is None
                                or coordinate.maximum_value > maximum_time_ms
                            ):
                                maximum_time_ms = coordinate.maximum_value

    if maximum_time_ms is None:

        raise RuntimeError(
            "Could not find a temporal maximum for zos."
        )

    print("PASS: zos temporal metadata found.")

except Exception as error:

    print()
    print("❌ zos TIME METADATA ERROR")
    print(error)

    sys.exit(1)


# =====================================================================
# CONVERT COPERNICUS MILLISECONDS TO UTC DATETIME
# =====================================================================

try:

    minimum_datetime = datetime.fromtimestamp(
        minimum_time_ms / 1000.0,
        tz=timezone.utc
    )

    maximum_datetime = datetime.fromtimestamp(
        maximum_time_ms / 1000.0,
        tz=timezone.utc
    )

except Exception as error:

    print()
    print("❌ TIME CONVERSION FAILED")
    print(error)

    sys.exit(1)


print()
print("Copernicus zos minimum:")
print(minimum_datetime.isoformat())

print()
print("Copernicus zos maximum:")
print(maximum_datetime.isoformat())


# =====================================================================
# SELECT LATEST REAL NON-FUTURE DATE
# =====================================================================

available_date = maximum_datetime.date()

print()
print("=" * 70)
print("AUTOMATIC DATE SELECTION")
print("=" * 70)

print("Today's UTC date:")
print(TODAY_UTC)

print()
print("Latest Copernicus zos date:")
print(available_date)

if available_date > TODAY_UTC:

    print()
    print("WARNING:")
    print("Copernicus metadata reports a future date.")

    print()
    print("The script will NOT download it.")

    sys.exit(1)

SELECTED_DATE = available_date

print()
print("SELECTED REAL OBSERVATION DATE:")
print(SELECTED_DATE)

print()
print("PASS: Selected date is not in the future.")


# =====================================================================
# DOWNLOAD SSH
# =====================================================================

print()
print("=" * 70)
print("STARTING SSH DOWNLOAD")
print("=" * 70)

print()
print("Dataset:", DATASET_ID)
print("Variable:", VARIABLE)

print()
print("Selected date:")
print(SELECTED_DATE)

print()
print("Region:")
print(f"Longitude: {MIN_LONGITUDE} -> {MAX_LONGITUDE}")
print(f"Latitude : {MIN_LATITUDE} -> {MAX_LATITUDE}")

print()
print("Depth restriction:")
print("NONE")

print()


try:

    copernicusmarine.subset(

        dataset_id=DATASET_ID,

        variables=[
            VARIABLE
        ],

        minimum_longitude=MIN_LONGITUDE,
        maximum_longitude=MAX_LONGITUDE,

        minimum_latitude=MIN_LATITUDE,
        maximum_latitude=MAX_LATITUDE,

        start_datetime=f"{SELECTED_DATE}T00:00:00",

        end_datetime=f"{SELECTED_DATE}T00:00:00",

        output_filename=OUTPUT_FILE

    )


except Exception as error:

    print()
    print("=" * 70)
    print("❌ SSH DOWNLOAD FAILED")
    print("=" * 70)

    print(error)

    sys.exit(1)


# =====================================================================
# VERIFY OUTPUT FILE
# =====================================================================

print()
print("=" * 70)
print("VERIFYING DOWNLOADED FILE")
print("=" * 70)

if not os.path.exists(OUTPUT_FILE):

    print()
    print("❌ DOWNLOAD COMMAND COMPLETED BUT FILE DOES NOT EXIST")

    sys.exit(1)


file_size = os.path.getsize(
    OUTPUT_FILE
)

if file_size == 0:

    print()
    print("❌ SSH FILE IS EMPTY")

    sys.exit(1)


print()
print("PASS: SSH file exists.")

print("File:")
print(os.path.abspath(OUTPUT_FILE))

print()
print("File size:")
print(f"{file_size:,} bytes")


# =====================================================================
# FINAL SAFETY SUMMARY
# =====================================================================

print()
print("=" * 70)
print("SCIENTIFIC SAFETY SUMMARY")
print("=" * 70)

print("Real Copernicus data:       YES")
print("Synthetic values:           NO")
print("Imputation:                 NO")
print("Interpolation:              NO")
print("Temporal interpolation:     NO")
print("Spatial interpolation:      NO")
print("Spatial averaging:          NO")
print("Resampling:                 NO")
print("Fabricated observations:    NO")
print("Fabricated dates:           NO")
print("Coordinate modification:    NO")
print("Label modification:         NO")

print()
print("Original Copernicus grid:")
print("RETAINED BY SUBSETTING ONLY")

print()
print("SSH variable:")
print("zos")

print()
print("SSH meaning:")
print("sea_surface_height_above_geoid")

print()
print("Selected observation date:")
print(SELECTED_DATE)

print()
print("Region:")
print("40E to 120E")
print("30S to 30N")

print()
print("=" * 70)
print("SARGAWATCH_RESULT=SSH_DOWNLOAD_COMPLETE")
print("=" * 70)