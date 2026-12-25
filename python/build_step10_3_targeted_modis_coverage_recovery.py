# ============================================================
# SARGAWATCH STEP 10.3
# TARGETED REAL MODIS CHLOROPHYLL COVERAGE RECOVERY
# ============================================================
#
# PURPOSE
# -------
# Recover REAL NASA MODIS Aqua Level-2 chlorophyll observations
# for the critical spatial gap identified by Step 10.2.
#
# STEP 10.2 FINDING
# -----------------
#
#     60E - 85E = 0 real chlorophyll points
#
# Therefore this step targets ONLY:
#
#     Longitude: 60E - 85E
#     Latitude : -40S - 30N
#
#
# SCIENTIFIC SAFETY
# -----------------
#
# REAL NASA DATA ONLY
# NO INTERPOLATION
# NO IMPUTATION
# NO SYNTHETIC VALUES
# NO SPATIAL EXTRAPOLATION
# NO LABEL CREATION
# NO LABEL MODIFICATION
# EXISTING DATA PRESERVED
# NO OVERWRITING
#
#
# DOWNLOAD SAFETY
# ---------------
#
# The previous version attempted to download 126 granules.
#
# This version:
#
#     - searches all five target tiles
#     - keeps real NASA granules
#     - ignores files already downloaded
#     - downloads only a controlled number
#     - downloads ONE GRANULE AT A TIME
#     - avoids large parallel earthaccess batches
#
# ============================================================


import os
import sys
import glob
import time
from datetime import datetime, timedelta, timezone

import earthaccess


# ============================================================
# MASTER SARGAWATCH REGION
# ============================================================

MASTER_LON_MIN = 40.0
MASTER_LON_MAX = 120.0

MASTER_LAT_MIN = -40.0
MASTER_LAT_MAX = 30.0


# ============================================================
# TARGET MISSING REGION
# ============================================================

TARGET_LON_MIN = 60.0
TARGET_LON_MAX = 85.0

TARGET_LAT_MIN = -40.0
TARGET_LAT_MAX = 30.0


# ============================================================
# TARGET TILES
# ============================================================

LONGITUDE_TILES = [
    (60.0, 65.0),
    (65.0, 70.0),
    (70.0, 75.0),
    (75.0, 80.0),
    (80.0, 85.0),
]


# ============================================================
# NASA SEARCH WINDOW
# ============================================================

# Dynamically determine the recent NASA search window in UTC.
# The exact source observation dates come from NASA metadata.
# No acquisition date is hard-coded.
SEARCH_DAYS = 60

_today_utc = datetime.now(timezone.utc).date()
START_DATE = (_today_utc - timedelta(days=SEARCH_DAYS)).strftime("%Y-%m-%d")
END_DATE = _today_utc.strftime("%Y-%m-%d")


# ============================================================
# NASA DATASET
# ============================================================

SHORT_NAME = "MODISA_L2_OC_NRT"

PROVIDER = "OB_CLOUD"


# ============================================================
# SEARCH SETTINGS
# ============================================================

SEARCH_COUNT = 100


# ============================================================
# CONTROLLED DOWNLOAD SETTINGS
# ============================================================
#
# Number of NEW granules downloaded from each tile.
#
# Five tiles x three granules = maximum 15 new files.
#
# This is intentionally conservative.
#
# ============================================================

MAX_NEW_PER_TILE = 3


# ============================================================
# WAIT BETWEEN DOWNLOADS
# ============================================================

DOWNLOAD_PAUSE_SECONDS = 3


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


DOWNLOAD_FOLDER = os.path.join(
    BASE_DIR,
    "datasets",
    "chlorophyll"
)


os.makedirs(
    DOWNLOAD_FOLDER,
    exist_ok=True
)


# ============================================================
# HELPER
# ============================================================

def print_line():
    print("=" * 70)


# ============================================================
# START
# ============================================================

print_line()

print(
    "SARGAWATCH STEP 10.3"
)

print(
    "TARGETED REAL MODIS CHLOROPHYLL COVERAGE RECOVERY"
)

print_line()


# ============================================================
# SAFETY
# ============================================================

print()
print(
    "SCIENTIFIC SAFETY MODE"
)

print()

print(
    "  REAL NASA DATA ONLY"
)

print(
    "  NO INTERPOLATION"
)

print(
    "  NO IMPUTATION"
)

print(
    "  NO SYNTHETIC VALUES"
)

print(
    "  NO SPATIAL EXTRAPOLATION"
)

print(
    "  NO LABEL CREATION"
)

print(
    "  NO LABEL MODIFICATION"
)

print(
    "  EXISTING DATA PRESERVED"
)

print(
    "  NO DATA OVERWRITING"
)


# ============================================================
# MASTER REGION
# ============================================================

print()
print_line()

print(
    "MASTER SARGAWATCH REGION"
)

print_line()

print(
    f"Longitude: "
    f"{MASTER_LON_MIN} to {MASTER_LON_MAX}"
)

print(
    f"Latitude : "
    f"{MASTER_LAT_MIN} to {MASTER_LAT_MAX}"
)


# ============================================================
# TARGET REGION
# ============================================================

print()
print_line()

print(
    "TARGETED MISSING REGION"
)

print_line()

print(
    f"Longitude: "
    f"{TARGET_LON_MIN} to {TARGET_LON_MAX}"
)

print(
    f"Latitude : "
    f"{TARGET_LAT_MIN} to {TARGET_LAT_MAX}"
)

print()

print(
    "Step 10.2 identified zero real chlorophyll points"
)

print(
    "between 60E and 85E."
)


# ============================================================
# DATE
# ============================================================

print()
print_line()

print(
    "NASA SEARCH WINDOW"
)

print_line()

print(
    f"Start: {START_DATE}"
)

print(
    f"End  : {END_DATE}"
)


# ============================================================
# FOLDER
# ============================================================

print()
print(
    "Download folder:"
)

print(
    os.path.abspath(
        DOWNLOAD_FOLDER
    )
)


# ============================================================
# EXISTING FILES
# ============================================================

existing_files = glob.glob(
    os.path.join(
        DOWNLOAD_FOLDER,
        "AQUA_MODIS.*.L2.OC.NRT.nc"
    )
)


existing_names = {
    os.path.basename(
        path
    )
    for path in existing_files
}


print()
print(
    "Existing MODIS L2 files:",
    len(existing_names)
)


# ============================================================
# NASA LOGIN
# ============================================================

print()
print_line()

print(
    "NASA EARTHDATA LOGIN"
)

print_line()


try:

    earthaccess.login()

except Exception as error:

    print()
    print(
        "ERROR: NASA Earthdata login failed."
    )

    print(
        error
    )

    print()
    print(
        "SARGAWATCH_RESULT="
        "NASA_LOGIN_FAILED"
    )

    sys.exit(1)


print(
    "NASA Earthdata login successful."
)


# ============================================================
# SEARCH
# ============================================================

all_granules = {}

tile_candidates = {}


for tile_index, (
    lon_min,
    lon_max
) in enumerate(
    LONGITUDE_TILES,
    start=1
):

    print()
    print_line()

    print(
        f"TILE {tile_index}/{len(LONGITUDE_TILES)}"
    )

    print_line()

    print(
        f"Longitude: {lon_min} to {lon_max}"
    )

    print(
        f"Latitude : "
        f"{TARGET_LAT_MIN} to {TARGET_LAT_MAX}"
    )


    # --------------------------------------------------------
    # NASA SEARCH
    # --------------------------------------------------------

    try:

        results = earthaccess.search_data(

            short_name=SHORT_NAME,

            provider=PROVIDER,

            temporal=(
                START_DATE,
                END_DATE
            ),

            bounding_box=(
                lon_min,
                TARGET_LAT_MIN,
                lon_max,
                TARGET_LAT_MAX
            ),

            count=SEARCH_COUNT
        )

        results = list(
            results
        )


    except Exception as error:

        print()
        print(
            "WARNING: NASA search failed."
        )

        print(
            error
        )

        tile_candidates[
            (lon_min, lon_max)
        ] = []

        continue


    print()
    print(
        "Granules returned:",
        len(results)
    )


    # --------------------------------------------------------
    # UNIQUE TILE GRANULES
    # --------------------------------------------------------

    tile_files = []


    for granule in results:

        try:

            links = granule.data_links()

        except Exception:

            continue


        if not links:

            continue


        for url in links:

            if not url:

                continue


            filename = os.path.basename(
                url
            )


            if (
                ".L2.OC.NRT.nc"
                not in filename
            ):

                continue


            if filename in all_granules:

                continue


            all_granules[
                filename
            ] = granule


            tile_files.append(
                filename
            )

            break


    # --------------------------------------------------------
    # REMOVE ALREADY DOWNLOADED FILES
    # --------------------------------------------------------

    new_tile_files = [
        filename
        for filename in tile_files
        if filename not in existing_names
    ]


    tile_candidates[
        (lon_min, lon_max)
    ] = new_tile_files


    print(
        "Unique new candidates:",
        len(new_tile_files)
    )


# ============================================================
# SEARCH SUMMARY
# ============================================================

print()
print_line()

print(
    "SEARCH SUMMARY"
)

print_line()


total_candidates = 0


for (
    lon_min,
    lon_max
), candidates in tile_candidates.items():

    print(
        f"{lon_min:5.1f}E - "
        f"{lon_max:5.1f}E : "
        f"{len(candidates):4d} new candidates"
    )

    total_candidates += len(
        candidates
    )


print()
print(
    "Total unique new candidates:",
    total_candidates
)


# ============================================================
# CONTROLLED SELECTION
# ============================================================

print()
print_line()

print(
    "CONTROLLED REAL DATA SELECTION"
)

print_line()


selected = []


for (
    lon_min,
    lon_max
), candidates in tile_candidates.items():

    # --------------------------------------------------------
    # Sort for deterministic behavior
    # --------------------------------------------------------

    candidates = sorted(
        candidates
    )


    selected_for_tile = candidates[
        :MAX_NEW_PER_TILE
    ]


    print()
    print(
        f"Tile {lon_min:.1f}E - "
        f"{lon_max:.1f}E"
    )

    print(
        "Candidates:",
        len(candidates)
    )

    print(
        "Selected:",
        len(selected_for_tile)
    )


    for filename in selected_for_tile:

        selected.append(
            (
                filename,
                all_granules[
                    filename
                ]
            )
        )

        print(
            "  SELECTED:",
            filename
        )


# ============================================================
# NOTHING TO DOWNLOAD
# ============================================================

if not selected:

    print()
    print_line()

    print(
        "NO NEW MODIS FILES REQUIRED"
    )

    print_line()

    print()
    print(
        "All selected real NASA granules already exist."
    )

    print(
        "Existing data was preserved."
    )

    print()
    print(
        "SARGAWATCH_RESULT="
        "NO_NEW_MODIS_GRANULES"
    )

    sys.exit(0)


# ============================================================
# DOWNLOAD SUMMARY
# ============================================================

print()
print_line()

print(
    "CONTROLLED DOWNLOAD"
)

print_line()

print()

print(
    "Selected new granules:",
    len(selected)
)

print(
    "Maximum per tile:",
    MAX_NEW_PER_TILE
)

print(
    "Download mode:",
    "ONE GRANULE AT A TIME"
)


# ============================================================
# DOWNLOAD ONE AT A TIME
# ============================================================

successful = 0
failed = 0


for download_index, (
    filename,
    granule
) in enumerate(
    selected,
    start=1
):

    print()
    print("-" * 70)

    print(
        f"DOWNLOAD {download_index}/"
        f"{len(selected)}"
    )

    print("-" * 70)

    print(
        "Filename:",
        filename
    )


    # --------------------------------------------------------
    # SAFETY CHECK
    # --------------------------------------------------------

    expected_path = os.path.join(
        DOWNLOAD_FOLDER,
        filename
    )


    if os.path.isfile(
        expected_path
    ):

        print(
            "Already exists."
        )

        print(
            "Skipping."
        )

        continue


    # --------------------------------------------------------
    # DOWNLOAD
    # --------------------------------------------------------

    try:

        print(
            "Downloading from NASA..."
        )


        downloaded = earthaccess.download(
            granule,
            local_path=DOWNLOAD_FOLDER
        )


    except KeyboardInterrupt:

        print()
        print(
            "DOWNLOAD INTERRUPTED BY USER."
        )

        print(
            "Existing files are preserved."
        )

        print()
        print(
            "SARGAWATCH_RESULT="
            "DOWNLOAD_INTERRUPTED"
        )

        sys.exit(1)


    except Exception as error:

        failed += 1

        print()
        print(
            "WARNING: This granule failed."
        )

        print(
            error
        )

        print(
            "Continuing."
        )

        continue


    # --------------------------------------------------------
    # VERIFY
    # --------------------------------------------------------

    verified = False


    if downloaded:

        for item in downloaded:

            if item is None:

                continue


            item = str(
                item
            )


            if os.path.isfile(
                item
            ):

                print(
                    "Downloaded:",
                    os.path.basename(
                        item
                    )
                )

                verified = True

                break


    # --------------------------------------------------------
    # FALLBACK FILE CHECK
    # --------------------------------------------------------

    if (
        not verified
        and
        os.path.isfile(
            expected_path
        )
    ):

        print(
            "File found locally:"
        )

        print(
            expected_path
        )

        verified = True


    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    if verified:

        successful += 1

        print(
            "STATUS: VERIFIED"
        )

    else:

        failed += 1

        print(
            "STATUS: DOWNLOAD NOT VERIFIED"
        )


    # --------------------------------------------------------
    # PAUSE
    # --------------------------------------------------------

    if (
        download_index
        <
        len(selected)
    ):

        time.sleep(
            DOWNLOAD_PAUSE_SECONDS
        )


# ============================================================
# FINAL FILE INVENTORY
# ============================================================

final_files = glob.glob(
    os.path.join(
        DOWNLOAD_FOLDER,
        "AQUA_MODIS.*.L2.OC.NRT.nc"
    )
)


final_names = {
    os.path.basename(
        path
    )
    for path in final_files
}


new_files = (
    final_names
    -
    existing_names
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print_line()

print(
    "STEP 10.3 DOWNLOAD SUMMARY"
)

print_line()

print()

print(
    "Files before:",
    len(existing_names)
)

print(
    "Files after :",
    len(final_names)
)

print(
    "New files   :",
    len(new_files)
)

print(
    "Successful  :",
    successful
)

print(
    "Failed      :",
    failed
)


# ============================================================
# NEW FILES
# ============================================================

if new_files:

    print()
    print(
        "NEW REAL NASA FILES:"
    )


    for filename in sorted(
        new_files
    ):

        print(
            " -",
            filename
        )


else:

    print()
    print(
        "No new files were created."
    )


# ============================================================
# SCIENTIFIC NOTE
# ============================================================

print()
print_line()

print(
    "SCIENTIFIC NOTE"
)

print_line()

print()

print(
    "Successful download does NOT mean that usable"
)

print(
    "chlorophyll pixels exist in the target region."
)

print()

print(
    "Coverage must be determined by processing the"
)

print(
    "actual NASA Level-2 observations."
)


# ============================================================
# NEXT STEP
# ============================================================

print()
print_line()

print(
    "NEXT STEP"
)

print_line()

print()

print(
    "Run:"
)

print(
    "python .\\process_chlorophyll.py"
)

print()

print(
    "Then:"
)

print(
    "python .\\build_step10_satellite_spatial_coverage_audit.py"
)

print()

print(
    "Then:"
)

print(
    "python .\\build_step10_2_chlorophyll_source_diagnostic.py"
)


# ============================================================
# FINAL RESULT
# ============================================================

print()
print_line()

print(
    "SARGAWATCH STEP 10.3 COMPLETE"
)

print_line()

print()

if successful > 0:

    print(
        "REAL NASA MODIS GRANULES WERE ACQUIRED."
    )

    print(
        "Existing data was preserved."
    )

    print()
    print(
        "SARGAWATCH_RESULT="
        "TARGETED_MODIS_COVERAGE_RECOVERY_COMPLETE"
    )

else:

    print(
        "No new MODIS granules were successfully acquired."
    )

    print(
        "Existing data was preserved."
    )

    print()
    print(
        "SARGAWATCH_RESULT="
        "TARGETED_MODIS_NO_SUCCESSFUL_DOWNLOADS"
    )


print_line()