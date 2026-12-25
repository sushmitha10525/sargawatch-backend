import os
import sys
import earthaccess


# ==========================================================
# SARGAWATCH - DOWNLOAD MODIS CHLOROPHYLL
# STEP 1: OBIS COVERAGE DOWNLOAD
# ==========================================================

print("=" * 70)
print("SARGAWATCH - MODIS CHLOROPHYLL DOWNLOAD")
print("OBIS COVERAGE MODE")
print("=" * 70)


# ==========================================================
# MASTER SARGAWATCH / OBIS REGION
# ==========================================================
#
# Based on the current OBIS reference coverage:
#
# Latitude  : approximately -33.6 to +29.2
# Longitude : approximately 40.6 to 120.0
#
# We use a slightly expanded region so that satellite
# observations close to the OBIS boundary are included.
#
# ==========================================================

LON_MIN = 40.0
LON_MAX = 121.0

LAT_MIN = -35.0
LAT_MAX = 31.0


# ==========================================================
# DATE RANGE
# ==========================================================
#
# Search multiple days rather than one hard-coded date.
#
# This gives us more MODIS swaths over the OBIS region.
#
# Change these dates when a new observation period is needed.
# ==========================================================

START_DATE = "2026-08-01"
END_DATE = "2026-08-15"


# ==========================================================
# DOWNLOAD FOLDER
# ==========================================================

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


# ==========================================================
# START
# ==========================================================

print()
print("=" * 70)
print("TARGET SATELLITE COVERAGE")
print("=" * 70)

print(
    f"Longitude: {LON_MIN} to {LON_MAX}"
)

print(
    f"Latitude : {LAT_MIN} to {LAT_MAX}"
)

print()
print(
    f"Date range: {START_DATE} to {END_DATE}"
)

print()
print(
    "Download folder:"
)

print(
    os.path.abspath(
        DOWNLOAD_FOLDER
    )
)


# ==========================================================
# NASA LOGIN
# ==========================================================

print()
print("=" * 70)
print("NASA EARTHDATA LOGIN")
print("=" * 70)

try:

    earthaccess.login()

    print(
        "NASA Earthdata login successful."
    )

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
        "SARGAWATCH_RESULT=NASA_LOGIN_FAILED"
    )

    sys.exit(1)


# ==========================================================
# SEARCH MODIS LEVEL-2 OC NRT
# ==========================================================

print()
print("=" * 70)
print("SEARCHING MODIS LEVEL-2 CHLOROPHYLL GRANULES")
print("=" * 70)

print()
print(
    "Short name: MODISA_L2_OC_NRT"
)

print(
    "Provider: OB_CLOUD"
)

print(
    "Spatial region:"
)

print(
    f"  West  = {LON_MIN}"
)

print(
    f"  South = {LAT_MIN}"
)

print(
    f"  East  = {LON_MAX}"
)

print(
    f"  North = {LAT_MAX}"
)


try:

    results = earthaccess.search_data(
        short_name="MODISA_L2_OC_NRT",
        provider="OB_CLOUD",
        temporal=(
            START_DATE,
            END_DATE
        ),
        bounding_box=(
            LON_MIN,
            LAT_MIN,
            LON_MAX,
            LAT_MAX
        ),
        count=200
    )

except Exception as error:

    print()
    print(
        "ERROR: MODIS search failed."
    )

    print(
        error
    )

    print()
    print(
        "SARGAWATCH_RESULT=MODIS_SEARCH_FAILED"
    )

    sys.exit(1)


results = list(
    results
)


print()
print(
    "Search results found:",
    len(results)
)


# ==========================================================
# NO RESULTS
# ==========================================================

if len(results) == 0:

    print()
    print("=" * 70)
    print("NO MODIS GRANULES FOUND")
    print("=" * 70)

    print()
    print(
        "No MODIS Level-2 chlorophyll granules were found "
        "for the requested OBIS coverage and date range."
    )

    print()
    print(
        "SARGAWATCH_RESULT=NO_MODIS_GRANULES"
    )

    sys.exit(1)


# ==========================================================
# REMOVE DUPLICATE GRANULES
# ==========================================================

print()
print("=" * 70)
print("CHECKING GRANULES")
print("=" * 70)


selected_granules = []
seen_urls = set()


for granule in results:

    try:

        links = granule.data_links()

    except Exception as error:

        print(
            "Could not read granule links:",
            error
        )

        continue


    if not links:
        continue


    nc_links = [
        url
        for url in links
        if (
            ".L2.OC.NRT.nc"
            in url
        )
    ]


    for url in nc_links:

        if url in seen_urls:
            continue

        seen_urls.add(
            url
        )

        selected_granules.append(
            granule
        )

        break


print()
print(
    "Unique MODIS granules selected:",
    len(selected_granules)
)


# ==========================================================
# SHOW GRANULES
# ==========================================================

for index, granule in enumerate(
    selected_granules,
    start=1
):

    print()
    print(
        f"[{index}]"
    )

    try:

        links = granule.data_links()

        nc_links = [
            url
            for url in links
            if ".L2.OC.NRT.nc" in url
        ]

        if nc_links:

            print(
                os.path.basename(
                    nc_links[0]
                )
            )

    except Exception:

        print(
            "Granule information unavailable."
        )


# ==========================================================
# DOWNLOAD
# ==========================================================

print()
print("=" * 70)
print("DOWNLOADING MODIS GRANULES")
print("=" * 70)

try:

    files = earthaccess.download(
        selected_granules,
        local_path=DOWNLOAD_FOLDER
    )

except Exception as error:

    print()
    print(
        "ERROR: MODIS download failed."
    )

    print(
        error
    )

    print()
    print(
        "SARGAWATCH_RESULT=MODIS_DOWNLOAD_FAILED"
    )

    sys.exit(1)


# ==========================================================
# VERIFY DOWNLOAD
# ==========================================================

if not files:

    print()
    print(
        "ERROR: No files were downloaded."
    )

    print()
    print(
        "SARGAWATCH_RESULT=MODIS_DOWNLOAD_EMPTY"
    )

    sys.exit(1)


print()
print("=" * 70)
print("DOWNLOAD COMPLETE")
print("=" * 70)

print()
print(
    "Downloaded files:",
    len(files)
)


for file_path in files:

    print(
        "Saved:",
        file_path
    )


# ==========================================================
# FINAL
# ==========================================================

print()
print("=" * 70)
print("SARGAWATCH MODIS DOWNLOAD COMPLETE")
print("=" * 70)

print()
print(
    "OBIS target coverage:"
)

print(
    f"Longitude: {LON_MIN} to {LON_MAX}"
)

print(
    f"Latitude : {LAT_MIN} to {LAT_MAX}"
)

print()
print(
    "Downloaded granules:",
    len(files)
)

print()
print(
    "SARGAWATCH_RESULT=CHLOROPHYLL_DOWNLOAD_COMPLETE"
)

print("=" * 70)