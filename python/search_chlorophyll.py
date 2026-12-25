import earthaccess
from datetime import datetime, timedelta, timezone

print("==============================================")
print("SARGAWATCH - Search Matching Chlorophyll Data")
print("==============================================")

# ============================================================
# SEARCH REGION
# ============================================================

MIN_LON = 88.0
MAX_LON = 101.0

MIN_LAT = 21.0
MAX_LAT = 30.0

# Search the most recent 2-day UTC window dynamically.
# No acquisition date is hard-coded.
today = datetime.now(timezone.utc).date()
start_date = today - timedelta(days=2)
end_date = today

print("\nSearching area:")
print(f"Longitude: {MIN_LON:g} to {MAX_LON:g}")
print(f"Latitude : {MIN_LAT:g} to {MAX_LAT:g}")
print(f"Date: {start_date} to {end_date}")

try:
    print("\nLogging into NASA Earthdata...")
    earthaccess.login()
    print("NASA Earthdata login successful.")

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
        count=20
    )

except Exception as error:
    print("\nERROR: NASA MODIS search failed.")
    print(error)
    raise SystemExit(1)

print("\nFound:", len(results))

for i, r in enumerate(results, 1):
    print("\n==============================================")
    print("RESULT", i)
    print("==============================================")
    print(r)

print("\n==============================================")
print("SARGAWATCH_RESULT=CHLOROPHYLL_SEARCH_COMPLETE")
print("==============================================")
