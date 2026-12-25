import requests

print("==============================================")
print(" SARGAWATCH SST LATEST DATA CHECK")
print("==============================================")

INFO_URL = (
    "https://www.ncei.noaa.gov/erddap/info/"
    "ncdc_oisst_v2_avhrr_by_time_zlev_lat_lon/"
    "index.json"
)

print("\n🌊 Checking NOAA OISST online...")
print("Source:")
print(INFO_URL)

try:

    response = requests.get(
        INFO_URL,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    rows = data["table"]["rows"]

    latest_date = None

    for row in rows:

        # NOAA metadata row:
        # ['attribute', 'NC_GLOBAL', 'time_coverage_end', 'String', '2026-07-25T12:00:00Z']

        if (
            len(row) >= 5
            and row[0] == "attribute"
            and row[1] == "NC_GLOBAL"
            and row[2] == "time_coverage_end"
        ):
            latest_date = row[4]
            break

    if latest_date:

        observation_date = latest_date[:10]

        print("\n==============================================")
        print("✅ NOAA SST FOUND")
        print("==============================================")

        print("Dataset:")
        print("NOAA OISST v2.1 AVHRR")

        print("\nLatest observation:")
        print(observation_date)

        print("\nFull timestamp:")
        print(latest_date)

        print("\n==============================================")
        print("✅ STEP A3.1 COMPLETE")
        print("==============================================")

    else:

        print("\n❌ Could not find time_coverage_end.")

except Exception as error:

    print("\n==============================================")
    print("❌ SST ONLINE CHECK FAILED")
    print("==============================================")

    print(error)