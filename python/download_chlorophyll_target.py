# ============================================================
# SARGAWATCH
# Automatic NASA MODIS Chlorophyll Downloader
#
# Master SARGAWATCH Indian Ocean region:
# Longitude: 40E to 120E
# Latitude : -40S to 30N
#
# The downloader searches recent MODIS L2 Ocean Color data,
# checks the returned granules for usable chlorophyll pixels,
# and downloads the latest usable granule.
# ============================================================

import os
import glob
import re
from datetime import datetime, timedelta, timezone

import earthaccess
import numpy as np
import xarray as xr


# ============================================================
# MASTER SARGAWATCH TARGET REGION
# ============================================================

MIN_LON = 40.0
MAX_LON = 120.0

MIN_LAT = -40.0
MAX_LAT = 30.0

# Minimum number of valid chlorophyll pixels
MIN_VALID_PIXELS = 1000


# ============================================================
# DIRECTORIES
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
# START
# ============================================================

print("=" * 70)
print("SARGAWATCH - NASA MODIS CHLOROPHYLL DOWNLOADER")
print("=" * 70)

print("\nMASTER SARGAWATCH TARGET REGION:")
print(
    f"Longitude : {MIN_LON} to {MAX_LON}"
)

print(
    f"Latitude  : {MIN_LAT} to {MAX_LAT}"
)

print(
    "\nMinimum valid chlorophyll pixels:",
    MIN_VALID_PIXELS
)


# ============================================================
# NASA EARTHDATA LOGIN
# ============================================================

print("\nLogging into NASA Earthdata...")

try:

    earthaccess.login()

except Exception as error:

    print("\n❌ NASA Earthdata login failed:")
    print(error)

    raise SystemExit(1)

print("✅ NASA login successful!")


# ============================================================
# DATE RANGE
# ============================================================

today = datetime.now(
    timezone.utc
).date()

# Search recent + slightly extended window
start_date = today - timedelta(days=2)
end_date = today

print("\nSearching NASA MODIS chlorophyll data...")

print(
    f"Date: {start_date} to {end_date}"
)


# ============================================================
# SEARCH NASA
# ============================================================

try:

    results = earthaccess.search_data(

        short_name="MODISA_L2_OC_NRT",

        provider="OB_CLOUD",

        bounding_box=(
            MIN_LON,
            MIN_LAT,
            MAX_LON,
            MAX_LAT
        ),

        temporal=(
            start_date.strftime("%Y-%m-%d"),
            end_date.strftime("%Y-%m-%d")
        ),

        count=100
    )

except Exception as error:

    print(
        "\n❌ NASA MODIS search failed:"
    )

    print(error)

    raise SystemExit(1)


print(
    "\nMODIS granules found:",
    len(results)
)


# ============================================================
# NO RESULTS
# ============================================================

if not results:

    print(
        "\n⚠️ No MODIS chlorophyll granules "
        "were found for the current window."
    )

    print(
        "\nThe automatic pipeline should retain "
        "the previous valid chlorophyll dataset "
        "rather than deleting it."
    )

    print(
        "\nSARGAWATCH_RESULT=NO_NEW_CHLOROPHYLL"
    )

    # Important:
    # Return success so the automatic pipeline can
    # continue using the last valid local dataset.
    raise SystemExit(0)


# ============================================================
# GET GRANULE TIME
# ============================================================

def get_granule_time(granule):

    try:

        umm = granule.get(
            "umm",
            {}
        )

        temporal = umm.get(
            "TemporalExtent",
            {}
        )

        range_dt = temporal.get(
            "RangeDateTime",
            {}
        )

        ending = range_dt.get(
            "EndingDateTime"
        )

        if ending:

            return datetime.fromisoformat(
                ending.replace(
                    "Z",
                    "+00:00"
                )
            )

    except Exception:
        pass

    return datetime(
        1970,
        1,
        1,
        tzinfo=timezone.utc
    )


# ============================================================
# SORT LATEST FIRST
# ============================================================

results = sorted(
    results,
    key=get_granule_time,
    reverse=True
)


# ============================================================
# TEMPORARY TEST FOLDER
# ============================================================

print(
    "\nChecking latest granules for valid "
    "chlorophyll coverage..."
)


# ============================================================
# CHECK GRANULES
# ============================================================

selected_file = None
selected_valid_pixels = 0
selected_candidate = None


for index, granule in enumerate(
    results,
    start=1
):

    print("\n----------------------------------------------")
    print(
        f"Candidate {index}/{len(results)}"
    )
    print("----------------------------------------------")

    print(
        "Observation end:",
        get_granule_time(granule)
    )

    # --------------------------------------------------------
    # Get expected filename
    # --------------------------------------------------------

    expected_filename = None

    try:

        links = granule.data_links()

        if links:

            expected_filename = os.path.basename(
                links[0]
            )

    except Exception:
        pass

    if expected_filename:

        print(
            "Expected filename:",
            expected_filename
        )

    # --------------------------------------------------------
    # Check whether already downloaded
    # --------------------------------------------------------

    local_file = None

    if expected_filename:

        possible_file = os.path.join(
            DOWNLOAD_FOLDER,
            expected_filename
        )

        if os.path.exists(
            possible_file
        ):

            local_file = possible_file

            print(
                "✅ Candidate already downloaded."
            )

    # --------------------------------------------------------
    # Download if necessary
    # --------------------------------------------------------

    if local_file:

        candidate_files = [
            local_file
        ]

    else:

        print(
            "Downloading candidate..."
        )

        try:

            candidate_files = (
                earthaccess.download(
                    granule,
                    local_path=DOWNLOAD_FOLDER
                )
            )

        except Exception as error:

            print(
                "⚠️ Candidate download failed:"
            )

            print(error)

            continue


    if not candidate_files:

        print(
            "⚠️ No file returned."
        )

        continue


    # --------------------------------------------------------
    # Inspect candidate
    # --------------------------------------------------------

    for candidate in candidate_files:

        candidate = str(
            candidate
        )

        if not os.path.exists(
            candidate
        ):

            continue

        print(
            "Candidate file:",
            candidate
        )

        geo = None
        nav = None

        try:

            geo = xr.open_dataset(
                candidate,
                group="geophysical_data"
            )

            nav = xr.open_dataset(
                candidate,
                group="navigation_data"
            )

            if "chlor_a" not in geo.data_vars:

                print(
                    "❌ chlor_a not found."
                )

                continue

            if (
                "latitude"
                not in nav.data_vars
                or
                "longitude"
                not in nav.data_vars
            ):

                print(
                    "❌ Latitude/Longitude not found."
                )

                continue

            chlorophyll = np.asarray(
                geo[
                    "chlor_a"
                ].load().values,
                dtype=float
            )

            latitude = np.asarray(
                nav[
                    "latitude"
                ].load().values,
                dtype=float
            )

            longitude = np.asarray(
                nav[
                    "longitude"
                ].load().values,
                dtype=float
            )

            if not (
                chlorophyll.shape
                == latitude.shape
                == longitude.shape
            ):

                print(
                    "❌ Data shapes do not match."
                )

                continue

            # ------------------------------------------------
            # REGION MASK
            # ------------------------------------------------

            region_mask = (
                (latitude >= MIN_LAT)
                &
                (latitude <= MAX_LAT)
                &
                (longitude >= MIN_LON)
                &
                (longitude <= MAX_LON)
            )

            region_pixels = int(
                np.count_nonzero(
                    region_mask
                )
            )

            # ------------------------------------------------
            # VALID CHLOROPHYLL
            # ------------------------------------------------

            valid_mask = (
                region_mask
                &
                np.isfinite(
                    chlorophyll
                )
                &
                (chlorophyll > 0)
            )

            valid_pixels = int(
                np.count_nonzero(
                    valid_mask
                )
            )

            print(
                "Pixels in master region:",
                region_pixels
            )

            print(
                "Valid chlorophyll pixels:",
                valid_pixels
            )

            # ------------------------------------------------
            # VALID GRANULE
            # ------------------------------------------------

            if valid_pixels < MIN_VALID_PIXELS:

                print(
                    "❌ Not enough valid chlorophyll pixels."
                )

                continue

            selected_file = candidate
            selected_valid_pixels = (
                valid_pixels
            )

            selected_candidate = index

            print(
                "\n✅ USABLE CHLOROPHYLL GRANULE FOUND"
            )

            break

        except Exception as error:

            print(
                "⚠️ Could not inspect candidate:"
            )

            print(error)

        finally:

            if geo is not None:

                try:
                    geo.close()
                except Exception:
                    pass

            if nav is not None:

                try:
                    nav.close()
                except Exception:
                    pass

    if selected_file:

        break


# ============================================================
# NO USABLE GRANULE
# ============================================================

if selected_file is None:

    print(
        "\n=============================================="
    )

    print(
        "❌ NO USABLE CHLOROPHYLL GRANULE FOUND"
    )

    print(
        "=============================================="
    )

    print(
        "\nThe NASA search returned granules, "
        "but none had enough valid chlorophyll "
        "pixels in the master SARGAWATCH region."
    )

    print(
        "\nExisting local data will be retained."
    )

    print(
        "\nSARGAWATCH_RESULT="
        "NO_NEW_CHLOROPHYLL"
    )

    raise SystemExit(0)


# ============================================================
# FINAL RESULT
# ============================================================

print(
    "\n=============================================="
)

print(
    "CHLOROPHYLL DOWNLOAD SUCCESSFUL ✅"
)

print(
    "=============================================="
)

print(
    "Candidate:",
    selected_candidate
)

print(
    "File:",
    selected_file
)

print(
    "Valid chlorophyll pixels:",
    selected_valid_pixels
)

print(
    "\nSaved inside:"
)

print(
    os.path.abspath(
        DOWNLOAD_FOLDER
    )
)

print(
    "\nSARGAWATCH_RESULT="
    "CHLOROPHYLL_DOWNLOADED"
)

print(
    "\nNext step:"
)

print(
    "python .\\process_chlorophyll.py"
)