from datetime import datetime, timedelta, UTC
import earthaccess

# Login to NASA Earthdata
earthaccess.login()

# Get today's date and yesterday's date
today = datetime.now(UTC)
yesterday = today - timedelta(days=1)

print(f"Searching from {yesterday.date()} to {today.date()}")

# Search latest Near Real-Time MODIS Aqua chlorophyll data
results = earthaccess.search_data(
    short_name="MODISA_L2_OC_NRT",
    provider="OB_CLOUD",
    temporal=(
        yesterday.strftime("%Y-%m-%d"),
        today.strftime("%Y-%m-%d")
    ),
    count=10
)

print("Found:", len(results))

for i, r in enumerate(results, 1):
    print(f"\nDataset {i}")
    print(r)