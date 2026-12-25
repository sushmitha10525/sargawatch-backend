import os
import requests
import xarray as xr
import pandas as pd

print("==============================================")
print(" SARGAWATCH SST DATE COMPARISON")
print("==============================================")

# ==========================================================
# NOAA OISST
# ==========================================================

INFO_URL = (
    "https://www.ncei.noaa.gov/erddap/info/"
    "ncdc_oisst_v2_avhrr_by_time_zlev_lat_lon/"
    "index.json"
)

# ==========================================================
# LOCAL PROCESSED SST
# ==========================================================

LOCAL_FILE = "processed_data/indian_ocean_sst_processed.nc"


# ==========================================================
# STEP 1 — NOAA LATEST DATE
# ==========================================================

print("\n🌊 Checking NOAA latest SST date...")

try:

    response = requests.get(
        INFO_URL,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    rows = data["table"]["rows"]

    online_timestamp = None

    for row in rows:

        if (
            len(row) >= 5
            and row[0] == "attribute"
            and row[1] == "NC_GLOBAL"
            and row[2] == "time_coverage_end"
        ):

            online_timestamp = row[4]
            break

    if online_timestamp is None:

        print("❌ NOAA latest date not found.")
        exit()

    online_date = pd.to_datetime(
        online_timestamp
    ).date()

    print("✅ NOAA latest date:")
    print(online_date)

except Exception as error:

    print("❌ NOAA check failed:")
    print(error)
    exit()


# ==========================================================
# STEP 2 — LOCAL SST
# ==========================================================

print("\n📁 Checking local SST dataset...")

if not os.path.exists(LOCAL_FILE):

    print("❌ Local SST file not found:")
    print(LOCAL_FILE)
    exit()

try:

    ds = xr.open_dataset(LOCAL_FILE)

    print("✅ Local SST dataset opened.")

    print("\nCoordinates:")
    print(list(ds.coords))

    if "time" not in ds.coords:

        print("❌ No time coordinate found.")
        ds.close()
        exit()

    # ------------------------------------------------------
    # IMPORTANT:
    # time is a scalar in your processed SST file
    # ------------------------------------------------------

    local_time = ds["time"].values

    print("\nRaw local time:")
    print(local_time)

    # Convert scalar time safely
    local_date = pd.to_datetime(
        local_time
    ).date()

    print("\n📅 Local SST date:")
    print(local_date)

    ds.close()

except Exception as error:

    print("❌ Could not read local SST date:")
    print(error)
    exit()


# ==========================================================
# STEP 3 — COMPARE DATES
# ==========================================================

print("\n==============================================")
print(" DATE COMPARISON")
print("==============================================")

print("\nNOAA online:")
print(online_date)

print("\nLocal dataset:")
print(local_date)


# ==========================================================
# CASE 1 — ONLINE IS NEWER
# ==========================================================

if online_date > local_date:

    print("\n🆕 NEW SST DATA IS AVAILABLE!")

    print("Online date :", online_date)
    print("Local date  :", local_date)

    print("\nAction:")
    print("DOWNLOAD NEW DATA")


# ==========================================================
# CASE 2 — SAME DATE
# ==========================================================

elif online_date == local_date:

    print("\n✅ SST DATA IS UP TO DATE.")

    print("Online date :", online_date)
    print("Local date  :", local_date)

    print("\nAction:")
    print("NO DOWNLOAD NEEDED")


# ==========================================================
# CASE 3 — LOCAL IS NEWER
# ==========================================================

else:

    print("\n✅ LOCAL SST DATA IS NEWER.")

    print("Online date :", online_date)
    print("Local date  :", local_date)

    print("\nAction:")
    print("KEEP LOCAL DATA")


# ==========================================================
# COMPLETE
# ==========================================================

print("\n==============================================")
print(" STEP A3.2 COMPLETE ✅")
print("==============================================")