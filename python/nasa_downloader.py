import requests
from html.parser import HTMLParser
from urllib.parse import urljoin
from pathlib import Path
import xarray as xr
import numpy as np
import os
from datetime import datetime, timedelta, timezone


# ==========================================================
# DOWNLOAD LOCATION
# ==========================================================

DOWNLOAD_DIR = Path(
    r"C:\sargawatch\sargawatch-backend\python\datasets\chlorophyll"
)

DOWNLOAD_DIR.mkdir(
    parents=True,
    exist_ok=True
)


print("======================================")
print(" SARGAWATCH NASA AUTO DOWNLOADER")
print("======================================")


# ==========================================================
# LOGIN
# ==========================================================

print("\nUsing NASA Ocean Color direct data access.")
print("Existing Earthdata login is not required for this download route.")


# ==========================================================
# INDIAN OCEAN REGION
# ==========================================================

LAT_MIN = -35.0
LAT_MAX = 31.0

LON_MIN = 40.0
LON_MAX = 121.0


print("\nTarget region: Indian Ocean")

print(
    "Latitude :",
    LAT_MIN,
    "to",
    LAT_MAX
)

print(
    "Longitude:",
    LON_MIN,
    "to",
    LON_MAX
)


# ==========================================================
# CURRENT DATE
# ==========================================================

today = datetime.now(timezone.utc).date()

# Search the last 14 days
start_date = today - timedelta(days=14)

start_time = start_date.isoformat()
end_time = today.isoformat()


print("\nSearching RECENT NASA data...")

print("From:", start_time)
print("To  :", end_time)


# ==========================================================
# SEARCH NASA MODIS LEVEL-2
# ==========================================================

class NASAListingParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)


results = []

# Search each day in the existing 14-day window, newest first.
for day_offset in range((today - start_date).days, -1, -1):
    day = start_date + timedelta(days=day_offset)
    day_folder = day.strftime("%d-%b-%Y")

    directory_url = (
        "https://oceandata.sci.gsfc.nasa.gov/directdataaccess/"
        f"Level-2/Aqua-MODIS/{day.year}/{day_folder}/"
    )

    try:
        response = requests.get(directory_url, timeout=45)
        response.raise_for_status()

        parser = NASAListingParser()
        parser.feed(response.text)

        daily_files = [
            urljoin(directory_url, href)
            for href in parser.links
            if href.split("?")[0].endswith(".L2.OC.NRT.nc")
        ]

        results.extend(daily_files)
        print(f"{day_folder}: {len(daily_files)} chlorophyll granules")

    except requests.RequestException as error:
        print(f"Could not list {day_folder}: {error}")

# Deduplicate URLs and evaluate newest granules first.
results = list(dict.fromkeys(results))
results.sort(
    key=lambda url: url.rsplit("/", 1)[-1].split("?", 1)[0],
    reverse=True,
)
# CHECK SEARCH RESULTS
# ==========================================================

if len(results) == 0:

    print("\n======================================")
    print(" NO RECENT DATA FOUND")
    print("======================================")

    print(
        "NASA did not return MODIS Level-2 data"
    )

    print(
        "for the last 14 days."
    )

    exit()


print(
    "\nRecent datasets found:",
    len(results)
)


# ==========================================================
# CHECK EACH RECENT DATASET
# ==========================================================

MIN_VALID_PIXELS = 1000
selected_file = None
print("\nChecking recent datasets...")


for i, result in enumerate(results):

    print("\n--------------------------------------")
    print(
        f"Checking dataset {i + 1} of {len(results)}"
    )
    print("--------------------------------------")


    try:

        # ==================================================
        # DOWNLOAD CANDIDATE
        # ==================================================

        filename = result.rsplit("/", 1)[-1].split("?", 1)[0]
        file_path = DOWNLOAD_DIR / filename

        # Validate existing files without overwriting them.
        if file_path.exists():
            print("Checking existing NASA file:", file_path)
            with file_path.open("rb") as existing:
                signature = existing.read(8)

            if signature != b"\x89HDF\r\n\x1a\n":
                raise RuntimeError(
                    f"Existing file has an invalid HDF5 signature; "
                    f"preserving it without overwriting: {file_path}"
                )
        else:
            print("Downloading from NASA:", filename)
            temp_path = file_path.with_name(file_path.name + ".part")

            try:
                with requests.get(
                    result,
                    stream=True,
                    timeout=(30, 180)
                ) as response:
                    response.raise_for_status()
                    content_type = response.headers.get(
                        "Content-Type", ""
                    ).lower()

                    if "text/html" in content_type:
                        raise RuntimeError(
                            "NASA returned HTML instead of a NetCDF file."
                        )

                    with temp_path.open("wb") as output:
                        for chunk in response.iter_content(
                            chunk_size=1024 * 1024
                        ):
                            if chunk:
                                output.write(chunk)

                with temp_path.open("rb") as downloaded:
                    signature = downloaded.read(8)

                if signature != b"\x89HDF\r\n\x1a\n":
                    raise RuntimeError(
                        f"Downloaded file has an invalid HDF5 signature: "
                        f"{filename}"
                    )

                temp_path.replace(file_path)
                print("Download validated successfully:", file_path)

            finally:
                if temp_path.exists():
                    temp_path.unlink()

        files = [str(file_path)]


        if not files:

            print(
                "Download failed."
            )

            continue


        # ==================================================
        # CHECK DOWNLOADED FILE
        # ==================================================

        for file in files:

            file_path = Path(file)

            print(
                "\nDownloaded:"
            )

            print(file_path)


            # ==================================================
            # OPEN NAVIGATION DATA
            # ==================================================

            try:

                nav = xr.open_dataset(
                    file_path,
                    group="navigation_data",
                    mask_and_scale=True
                )


                lat = nav["latitude"].values
                lon = nav["longitude"].values


                if np.ma.isMaskedArray(lat):
                    lat = lat.filled(np.nan)

                if np.ma.isMaskedArray(lon):
                    lon = lon.filled(np.nan)


                lat = np.asarray(
                    lat,
                    dtype=np.float64
                )

                lon = np.asarray(
                    lon,
                    dtype=np.float64
                )


                # ==================================================
                # FLATTEN
                # ==================================================

                lat = lat.ravel()
                lon = lon.ravel()


                # ==================================================
                # VALID GEOGRAPHIC DATA
                # ==================================================

                geo_mask = (
                    np.isfinite(lat) &
                    np.isfinite(lon)
                )


                lat = lat[geo_mask]
                lon = lon[geo_mask]


                # ==================================================
                # INDIAN OCEAN MASK
                # ==================================================

                ocean_mask = (

                    (lat >= LAT_MIN) &
                    (lat <= LAT_MAX) &

                    (lon >= LON_MIN) &
                    (lon <= LON_MAX)

                )


                indian_pixels = np.sum(
                    ocean_mask
                )


                print(
                    "Indian Ocean geographic pixels:",
                    indian_pixels
                )


                nav.close()


                # ==================================================
                # NOT ENOUGH COVERAGE
                # ==================================================

                if indian_pixels < 10000:

                    print(
                        "Not enough Indian Ocean coverage."
                    )

                    try:
                        pass  # Deletion disabled to preserve downloaded NASA granules
                    except:
                        pass

                    continue


                print(
                    "Good Indian Ocean coverage found!"
                )


                # ==================================================
                # OPEN CHLOROPHYLL
                # ==================================================

                geo = xr.open_dataset(

                    file_path,

                    group="geophysical_data",

                    mask_and_scale=True

                )


                chl = geo["chlor_a"].values


                if np.ma.isMaskedArray(chl):

                    chl = chl.filled(
                        np.nan
                    )


                chl = np.asarray(
                    chl,
                    dtype=np.float64
                )


                chl = chl.ravel()


                geo.close()


                # ==================================================
                # REOPEN NAVIGATION FOR SAME PIXELS
                # ==================================================

                nav = xr.open_dataset(

                    file_path,

                    group="navigation_data",

                    mask_and_scale=True

                )


                lat = nav["latitude"].values
                lon = nav["longitude"].values


                if np.ma.isMaskedArray(lat):

                    lat = lat.filled(
                        np.nan
                    )


                if np.ma.isMaskedArray(lon):

                    lon = lon.filled(
                        np.nan
                    )


                lat = np.asarray(
                    lat,
                    dtype=np.float64
                ).ravel()


                lon = np.asarray(
                    lon,
                    dtype=np.float64
                ).ravel()


                nav.close()


                # ==================================================
                # SAME GEOGRAPHIC MASK
                # ==================================================

                geo_mask = (

                    np.isfinite(lat) &
                    np.isfinite(lon)

                )


                lat = lat[geo_mask]
                lon = lon[geo_mask]
                chl = chl[geo_mask]


                # ==================================================
                # INDIAN OCEAN CHLOROPHYLL
                # ==================================================

                ocean_mask = (

                    (lat >= LAT_MIN) &
                    (lat <= LAT_MAX) &

                    (lon >= LON_MIN) &
                    (lon <= LON_MAX)

                )


                chl_ocean = chl[ocean_mask]


                # ==================================================
                # VALID CHLOROPHYLL
                # ==================================================

                valid_chl = (

                    np.isfinite(chl_ocean) &

                    (chl_ocean > 0) &

                    (chl_ocean < 100)

                )


                valid_pixels = np.sum(
                    valid_chl
                )


                print(
                    "Valid chlorophyll pixels:",
                    valid_pixels
                )


                # ==================================================
                # SUCCESS
                # ==================================================

                if valid_pixels >= MIN_VALID_PIXELS:
                    print("\n======================================")
                    print(" VALID CURRENT DATASET FOUND!")
                    print("======================================")


                    selected_file = file_path


                    break


                else:

                    print(
                        "No valid chlorophyll values."
                    )

                    try:
                        pass  # Deletion disabled to preserve downloaded NASA granules
                    except:
                        pass


            except Exception as error:

                print(
                    "Validation error:"
                )

                print(error)

                try:
                    pass  # Deletion disabled to preserve downloaded NASA granules
                except:
                    pass


    except Exception as error:

        print(
            "Dataset error:"
        )

        print(error)

        continue


    # ==================================================
    # STOP WHEN VALID DATA FOUND
    # ==================================================

    if selected_file is not None:

        break


# ==========================================================
# FINAL CHECK
# ==========================================================

if selected_file is None:

    print("\n======================================")
    print(" NO VALID RECENT DATASET FOUND")
    print("======================================")

    print(
        "\nTry increasing the search period"
    )

    print(
        "from 14 days to 30 days."
    )

    exit()


# ==========================================================
# SUCCESS
# ==========================================================

print("\n======================================")
print(" SARGAWATCH DATA READY")
print("======================================")

print(
    "\nSelected dataset:"
)

print(
    selected_file
)

print(
    "\nSaved inside:"
)

print(
    DOWNLOAD_DIR
)

print("\n======================================")
