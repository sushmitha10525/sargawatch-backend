
import os
import glob
from datetime import datetime, timezone, timedelta

import earthaccess
import pandas as pd
import numpy as np
import xarray as xr


# ==========================================================
# SARGAWATCH - DYNAMIC MULTI-GRANULE TURBIDITY DOWNLOADER
# ==========================================================
#
# Dataset:
# NASA Aqua MODIS Ocean Color Level-2 NRT
#
# Parameter:
# Kd_490
#
# IMPORTANT:
# - NO hard-coded observation date
# - Searches dynamically whenever Node starts
# - Finds the latest available real MODIS granules
# - Uses the chlorophyll dataset region
# - Does NOT interpolate
# - Does NOT impute
# - Does NOT resample
# - Does NOT spatially average
# - Does NOT create environmental values
#
# Output:
# python/datasets/turbidity/
#
# Next:
# python .\process_turbidity.py
# ==========================================================


print("=" * 70)
print(" SARGAWATCH - DYNAMIC MODIS Kd_490 DOWNLOADER")
print("=" * 70)


# ==========================================================
# PATH CONFIGURATION
# ==========================================================
#
# IMPORTANT:
# Resolve all dataset paths relative to THIS SCRIPT.
#
# This prevents:
#
# C:\sargawatch\sargawatch-backend\processed_data
#
# from being used accidentally when the intended location is:
#
# C:\sargawatch\sargawatch-backend\python\processed_data
#
# ==========================================================

SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PYTHON_DIR = SCRIPT_DIR


CHLOROPHYLL_FILE = os.path.join(
    PYTHON_DIR,
    "processed_data",
    "chlorophyll_clean.csv"
)


OUTPUT_FOLDER = os.path.join(
    PYTHON_DIR,
    "datasets",
    "turbidity"
)


os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# ==========================================================
# DISPLAY PATHS
# ==========================================================

print()
print("SCRIPT DIRECTORY")
print("-" * 70)

print(
    SCRIPT_DIR
)


print()
print("CHLOROPHYLL REFERENCE FILE")
print("-" * 70)

print(
    CHLOROPHYLL_FILE
)


print()
print("TURBIDITY OUTPUT DIRECTORY")
print("-" * 70)

print(
    OUTPUT_FOLDER
)


# ==========================================================
# DYNAMIC SEARCH CONFIGURATION
# ==========================================================

# Search the recent past dynamically.
#
# This is NOT an observation date.
# It is only a search window used to discover the
# latest real NASA MODIS observation.
#
# Increase this if NASA has a longer data delay.

SEARCH_DAYS = 30

MAX_USABLE_GRANULES = 40


# ==========================================================
# READ CHLOROPHYLL COVERAGE
# ==========================================================

print()
print("1. READING CHLOROPHYLL COVERAGE")
print("-" * 70)


if not os.path.exists(
    CHLOROPHYLL_FILE
):

    print("ERROR: Chlorophyll file not found:")

    print(
        CHLOROPHYLL_FILE
    )

    raise SystemExit(1)


try:

    chl = pd.read_csv(
        CHLOROPHYLL_FILE,
        usecols=[
            "latitude",
            "longitude"
        ]
    )

except Exception as error:

    print("ERROR: Could not read chlorophyll CSV.")
    print(error)

    raise SystemExit(1)


# ==========================================================
# CLEAN COORDINATES
# ==========================================================

chl["latitude"] = pd.to_numeric(
    chl["latitude"],
    errors="coerce"
)

chl["longitude"] = pd.to_numeric(
    chl["longitude"],
    errors="coerce"
)


chl = chl.dropna(
    subset=[
        "latitude",
        "longitude"
    ]
)


if chl.empty:

    print(
        "ERROR: No valid chlorophyll coordinates found."
    )

    raise SystemExit(1)


# ==========================================================
# CHLOROPHYLL REGION
# ==========================================================

MIN_LAT = float(
    chl["latitude"].min()
)

MAX_LAT = float(
    chl["latitude"].max()
)

MIN_LON = float(
    chl["longitude"].min()
)

MAX_LON = float(
    chl["longitude"].max()
)


print()
print("CHLOROPHYLL REFERENCE REGION")
print("-" * 70)

print(
    f"Latitude : {MIN_LAT:.6f} to {MAX_LAT:.6f}"
)

print(
    f"Longitude: {MIN_LON:.6f} to {MAX_LON:.6f}"
)


# ==========================================================
# DYNAMIC SEARCH DATES
# ==========================================================

print()
print("2. CALCULATING DYNAMIC SEARCH WINDOW")
print("-" * 70)


now_utc = datetime.now(
    timezone.utc
)


search_start = (
    now_utc
    - timedelta(
        days=SEARCH_DAYS
    )
)


START_DATE = search_start.strftime(
    "%Y-%m-%d"
)

END_DATE = now_utc.strftime(
    "%Y-%m-%d"
)


print(
    "Current UTC time:",
    now_utc.isoformat()
)

print(
    "Search start:",
    START_DATE
)

print(
    "Search end:",
    END_DATE
)

print(
    f"Searching last {SEARCH_DAYS} days "
    "for the latest REAL MODIS observation."
)


# ==========================================================
# NASA EARTHDATA LOGIN
# ==========================================================

print()
print("3. NASA EARTHDATA LOGIN")
print("-" * 70)


try:

    auth = earthaccess.login()

except Exception as error:

    print("ERROR: NASA Earthdata login failed.")
    print(error)

    raise SystemExit(1)


if auth:

    print(
        "NASA Earthdata login successful."
    )

else:

    print(
        "NASA Earthdata login returned no "
        "authentication object."
    )

    raise SystemExit(1)


# ==========================================================
# SEARCH MODIS L2 GRANULES
# ==========================================================

print()
print("4. SEARCHING MODIS L2 GRANULES")
print("-" * 70)


print(
    "Dataset: MODISA_L2_OC_NRT"
)

print(
    f"Search period: {START_DATE} to {END_DATE}"
)

print(
    "Bounding box:"
)

print(
    f"  Longitude: {MIN_LON:.6f} to {MAX_LON:.6f}"
)

print(
    f"  Latitude : {MIN_LAT:.6f} to {MAX_LAT:.6f}"
)


try:

    results = earthaccess.search_data(

        short_name="MODISA_L2_OC_NRT",

        temporal=(
            START_DATE,
            END_DATE
        ),

        bounding_box=(
            MIN_LON,
            MIN_LAT,
            MAX_LON,
            MAX_LAT
        )
    )

except Exception as error:

    print()
    print(
        "ERROR: MODIS search failed."
    )

    print(error)

    raise SystemExit(1)


print()
print(
    "MODIS granules found:",
    len(results)
)


if not results:

    print()
    print(
        "NO MODIS GRANULES FOUND."
    )

    print(
        "The dynamic search window contained "
        "no available MODIS observations."
    )

    raise SystemExit(1)


# ==========================================================
# TIME HELPER
# ==========================================================

def get_end_time(granule):

    try:

        umm = granule.get(
            "umm",
            {}
        )

        temporal = umm.get(
            "TemporalExtent",
            {}
        )

        range_datetime = temporal.get(
            "RangeDateTime",
            {}
        )

        end_time = range_datetime.get(
            "EndingDateTime"
        )

        if end_time:

            dt = datetime.fromisoformat(
                end_time.replace(
                    "Z",
                    "+00:00"
                )
            )

            if dt.tzinfo is None:

                dt = dt.replace(
                    tzinfo=timezone.utc
                )

            return dt

    except Exception:

        pass


    return datetime(
        1970,
        1,
        1,
        tzinfo=timezone.utc
    )


# ==========================================================
# SORT LATEST FIRST
# ==========================================================

results = sorted(
    results,
    key=get_end_time,
    reverse=True
)


# ==========================================================
# SHOW LATEST CATALOGUE OBSERVATION
# ==========================================================

latest_catalogue_time = get_end_time(
    results[0]
)


print()
print("=" * 70)
print(" LATEST NASA MODIS CATALOGUE OBSERVATION")
print("=" * 70)


print(
    "Latest catalogue timestamp:",
    latest_catalogue_time.isoformat()
)

print(
    "Latest catalogue date:",
    latest_catalogue_time.strftime(
        "%Y-%m-%d"
    )
)

print(
    "This date was discovered dynamically."
)


# ==========================================================
# CLEAN ZERO-BYTE FILES
# ==========================================================

print()
print("5. CHECKING LOCAL TURBIDITY FILES")
print("-" * 70)


existing_files = glob.glob(
    os.path.join(
        OUTPUT_FOLDER,
        "AQUA_MODIS*.L2.OC.NRT.nc"
    )
)


print(
    "Existing MODIS L2 files:",
    len(existing_files)
)


removed = 0


for path in existing_files:

    try:

        size = os.path.getsize(
            path
        )

        if size == 0:

            print(
                "Removing empty file:",
                os.path.basename(path)
            )

            os.remove(
                path
            )

            removed += 1

    except Exception:

        pass


print(
    "Empty files removed:",
    removed
)


# ==========================================================
# ACTUAL FILE TIME INSPECTION
# ==========================================================

def get_actual_file_time(filepath):

    root = None

    try:

        root = xr.open_dataset(
            filepath
        )

        attrs = root.attrs

        # MODIS files commonly contain time_start/time_end.

        for key in [
            "time_end",
            "time_start"
        ]:

            value = attrs.get(
                key
            )

            if value:

                if isinstance(
                    value,
                    datetime
                ):

                    dt = value

                else:

                    text = str(
                        value
                    )

                    try:

                        dt = datetime.fromisoformat(
                            text.replace(
                                "Z",
                                "+00:00"
                            )
                        )

                    except Exception:

                        continue


                if dt.tzinfo is None:

                    dt = dt.replace(
                        tzinfo=timezone.utc
                    )

                return dt

    except Exception:

        pass

    finally:

        try:

            if root is not None:

                root.close()

        except Exception:

            pass


    return None


# ==========================================================
# VALIDATE GRANULE
# ==========================================================

def inspect_granule(filepath):

    geo = None
    nav = None

    try:

        # --------------------------------------------------
        # Open geophysical data
        # --------------------------------------------------

        geo = xr.open_dataset(
            filepath,
            group="geophysical_data"
        )

        # --------------------------------------------------
        # Open navigation data
        # --------------------------------------------------

        nav = xr.open_dataset(
            filepath,
            group="navigation_data"
        )


        # --------------------------------------------------
        # Required variables
        # --------------------------------------------------

        if "Kd_490" not in geo.data_vars:

            return None


        if "latitude" not in nav.data_vars:

            return None


        if "longitude" not in nav.data_vars:

            return None


        # --------------------------------------------------
        # Load arrays
        # --------------------------------------------------

        kd = np.asarray(
            geo["Kd_490"].load().values,
            dtype=float
        )

        lat = np.asarray(
            nav["latitude"].load().values,
            dtype=float
        )

        lon = np.asarray(
            nav["longitude"].load().values,
            dtype=float
        )


        # --------------------------------------------------
        # Shape check
        # --------------------------------------------------

        if not (
            kd.shape
            ==
            lat.shape
            ==
            lon.shape
        ):

            return None


        # --------------------------------------------------
        # Geographic overlap
        # --------------------------------------------------

        overlap = (

            (lat >= MIN_LAT)

            &

            (lat <= MAX_LAT)

            &

            (lon >= MIN_LON)

            &

            (lon <= MAX_LON)

        )


        overlap_count = int(
            np.count_nonzero(
                overlap
            )
        )


        if overlap_count == 0:

            return None


        # --------------------------------------------------
        # Valid Kd_490
        # --------------------------------------------------

        valid = (

            overlap

            &

            np.isfinite(kd)

            &

            (kd > 0)

        )


        valid_count = int(
            np.count_nonzero(
                valid
            )
        )


        if valid_count == 0:

            return None


        # --------------------------------------------------
        # Coverage information
        # --------------------------------------------------

        lat_overlap = lat[
            overlap
        ]

        lon_overlap = lon[
            overlap
        ]


        return {

            "valid_count":
                valid_count,

            "overlap_count":
                overlap_count,

            "lat_min":
                float(
                    np.nanmin(
                        lat_overlap
                    )
                ),

            "lat_max":
                float(
                    np.nanmax(
                        lat_overlap
                    )
                ),

            "lon_min":
                float(
                    np.nanmin(
                        lon_overlap
                    )
                ),

            "lon_max":
                float(
                    np.nanmax(
                        lon_overlap
                    )
                )
        }


    except Exception:

        return None


    finally:

        try:

            if geo is not None:

                geo.close()

        except Exception:

            pass


        try:

            if nav is not None:

                nav.close()

        except Exception:

            pass


# ==========================================================
# DOWNLOAD LATEST USABLE GRANULES
# ==========================================================

print()
print("6. CHECKING / DOWNLOADING MODIS GRANULES")
print("-" * 70)


usable_files = []


for index, granule in enumerate(
    results,
    start=1
):

    if len(
        usable_files
    ) >= MAX_USABLE_GRANULES:

        break


    catalogue_time = get_end_time(
        granule
    )


    print()
    print("=" * 70)

    print(
        f"Candidate {index}/{len(results)}"
    )

    print(
        "Catalogue observation:",
        catalogue_time.isoformat()
    )


    # ======================================================
    # GET DATA LINK
    # ======================================================

    candidate_filename = None


    try:

        links = granule.data_links()

        if links:

            candidate_filename = os.path.basename(
                links[0]
            )

    except Exception as error:

        print(
            "Could not read data link:",
            error
        )


    if not candidate_filename:

        print(
            "Could not determine MODIS filename."
        )

        continue


    print(
        "Filename:",
        candidate_filename
    )


    local_path = os.path.join(
        OUTPUT_FOLDER,
        candidate_filename
    )


    # ======================================================
    # CHECK EXISTING FILE
    # ======================================================

    if os.path.exists(
        local_path
    ):

        file_size = os.path.getsize(
            local_path
        )


        if file_size == 0:

            print(
                "Existing file is empty."
            )

            try:

                os.remove(
                    local_path
                )

            except Exception:

                pass


        else:

            print(
                f"Existing file found: "
                f"{file_size / (1024 * 1024):.2f} MB"
            )

            print(
                "Validating existing file..."
            )


            info = inspect_granule(
                local_path
            )


            if info is not None:

                print(
                    "Existing file is usable."
                )

                actual_time = get_actual_file_time(
                    local_path
                )


                if actual_time is not None:

                    print(
                        "Actual file observation:",
                        actual_time.isoformat()
                    )


                print(
                    "VALID Kd_490 PIXELS:",
                    info["valid_count"]
                )

                print(
                    "OVERLAP PIXELS:",
                    info["overlap_count"]
                )

                print(
                    "LAT:",
                    info["lat_min"],
                    "to",
                    info["lat_max"]
                )

                print(
                    "LON:",
                    info["lon_min"],
                    "to",
                    info["lon_max"]
                )


                usable_files.append(
                    local_path
                )

                continue


            else:

                print(
                    "Existing file is not usable."
                )

                print(
                    "Removing it and downloading again."
                )


                try:

                    os.remove(
                        local_path
                    )

                except Exception:

                    pass


    # ======================================================
    # DOWNLOAD
    # ======================================================

    print()
    print(
        "Downloading MODIS granule..."
    )


    try:

        downloaded = earthaccess.download(
            granule,
            local_path=OUTPUT_FOLDER
        )

    except Exception as error:

        print(
            "Download failed:"
        )

        print(
            error
        )

        continue


    if not downloaded:

        print(
            "No file returned by Earthdata."
        )

        continue


    # ======================================================
    # VALIDATE DOWNLOADED FILE
    # ======================================================

    for downloaded_file in downloaded:

        downloaded_file = str(
            downloaded_file
        )


        if not os.path.exists(
            downloaded_file
        ):

            print(
                "Downloaded path does not exist:"
            )

            print(
                downloaded_file
            )

            continue


        file_size = os.path.getsize(
            downloaded_file
        )


        if file_size == 0:

            print(
                "Downloaded file is empty."
            )

            try:

                os.remove(
                    downloaded_file
                )

            except Exception:

                pass

            continue


        print()
        print(
            "Downloaded:"
        )

        print(
            downloaded_file
        )

        print(
            f"Size: "
            f"{file_size / (1024 * 1024):.2f} MB"
        )


        # ==================================================
        # ACTUAL OBSERVATION TIME
        # ==================================================

        actual_time = get_actual_file_time(
            downloaded_file
        )


        if actual_time is not None:

            print()
            print(
                "ACTUAL FILE OBSERVATION:"
            )

            print(
                actual_time.isoformat()
            )


            print(
                "CATALOGUE OBSERVATION:"
            )

            print(
                catalogue_time.isoformat()
            )


            # ------------------------------------------------
            # IMPORTANT DATE INTEGRITY CHECK
            # ------------------------------------------------

            if actual_time.date() != catalogue_time.date():

                print()
                print(
                    "WARNING:"
                )

                print(
                    "Catalogue date and actual file "
                    "observation date differ."
                )

                print(
                    "Catalogue:",
                    catalogue_time.strftime(
                        "%Y-%m-%d"
                    )
                )

                print(
                    "Actual file:",
                    actual_time.strftime(
                        "%Y-%m-%d"
                    )
                )

                print(
                    "The real file will NOT be modified."
                )

                print(
                    "Continuing only after validating "
                    "that the file contains real Kd_490 data."
                )


        # ==================================================
        # INSPECT Kd_490
        # ==================================================

        print()
        print(
            "Inspecting Kd_490..."
        )


        info = inspect_granule(
            downloaded_file
        )


        if info is None:

            print(
                "Not usable."
            )

            print(
                "Reason: no valid Kd_490 pixels "
                "overlapping the chlorophyll region."
            )

            continue


        # ==================================================
        # VALID RESULT
        # ==================================================

        print()
        print(
            "USABLE REAL MODIS GRANULE"
        )


        print(
            "VALID Kd_490 PIXELS:",
            info["valid_count"]
        )

        print(
            "OVERLAP PIXELS:",
            info["overlap_count"]
        )

        print(
            "LAT:",
            info["lat_min"],
            "to",
            info["lat_max"]
        )

        print(
            "LON:",
            info["lon_min"],
            "to",
            info["lon_max"]
        )


        if actual_time is not None:

            print(
                "ACTUAL OBSERVATION DATE:",
                actual_time.strftime(
                    "%Y-%m-%d"
                )
            )


        usable_files.append(
            downloaded_file
        )


        if len(
            usable_files
        ) >= MAX_USABLE_GRANULES:

            break


# ==========================================================
# FINAL SUMMARY
# ==========================================================

print()
print("=" * 70)
print(" TURBIDITY DOWNLOAD SUMMARY")
print("=" * 70)


print(
    "Latest catalogue observation:",
    latest_catalogue_time.isoformat()
)


print(
    "Usable MODIS granules:",
    len(usable_files)
)


if usable_files:

    print()
    print(
        "USABLE FILES:"
    )


    for path in usable_files:

        try:

            size = os.path.getsize(
                path
            )

            actual_time = get_actual_file_time(
                path
            )


            if actual_time is not None:

                print(
                    f" - {os.path.basename(path)} "
                    f"({size / (1024 * 1024):.2f} MB) "
                    f"| observation: "
                    f"{actual_time.strftime('%Y-%m-%d')}"
                )

            else:

                print(
                    f" - {os.path.basename(path)} "
                    f"({size / (1024 * 1024):.2f} MB)"
                )


        except Exception:

            print(
                " -",
                os.path.basename(path)
            )


# ==========================================================
# FAILURE
# ==========================================================

if not usable_files:

    print()
    print(
        "NO USABLE Kd_490 GRANULES FOUND"
    )

    print()
    print(
        "Check:"
    )

    print(
        "1. NASA Earthdata login"
    )

    print(
        "2. MODIS search results"
    )

    print(
        "3. Dynamic search window"
    )

    print(
        "4. Geographic overlap"
    )

    print(
        "5. Kd_490 availability"
    )

    raise SystemExit(1)


# ==========================================================
# SUCCESS
# ==========================================================

print()
print(
    "SARGAWATCH_RESULT=TURBIDITY_DOWNLOADED"
)

print()
print(
    "Turbidity files are available in:"
)

print(
    OUTPUT_FOLDER
)

print()
print(
    "NEXT STEP:"
)

print(
    "python .\\process_turbidity.py"
)

print("=" * 70)
