import requests
import pandas as pd
import os
import time

# ==========================================================
# SARGAWATCH - OBIS SARGASSUM DATA DOWNLOADER
# ==========================================================

OBIS_URL = "https://api.obis.org/v3/occurrence"

# ==========================================================
# SARGAWATCH INDIAN OCEAN REGION
# ==========================================================

MIN_LON = 40
MAX_LON = 120
MIN_LAT = -40
MAX_LAT = 30

# ==========================================================
# OUTPUT
# ==========================================================

OUTPUT_DIR = os.path.join("datasets", "obis")
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "sargassum_obis.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("SARGAWATCH - OBIS SARGASSUM DATA DOWNLOADER")
print("=" * 60)

print()
print("Region:")
print(f"Longitude: {MIN_LON} to {MAX_LON}")
print(f"Latitude : {MIN_LAT} to {MAX_LAT}")
print()

# ==========================================================
# CREATE POLYGON
# ==========================================================

geometry = (
    f"POLYGON(("
    f"{MIN_LON} {MIN_LAT},"
    f"{MAX_LON} {MIN_LAT},"
    f"{MAX_LON} {MAX_LAT},"
    f"{MIN_LON} {MAX_LAT},"
    f"{MIN_LON} {MIN_LAT}"
    f"))"
)

# ==========================================================
# FIRST REQUEST - GET TOTAL RECORD COUNT
# ==========================================================

params = {
    "scientificname": "Sargassum",
    "geometry": geometry,
    "size": 1
}

print("Connecting to OBIS...")

try:
    response = requests.get(
        OBIS_URL,
        params=params,
        timeout=60
    )

    response.raise_for_status()

except requests.RequestException as e:

    print()
    print("ERROR: Could not connect to OBIS.")
    print(e)

    raise SystemExit(1)

data = response.json()

total_records = data.get("total", 0)

print()
print("OBIS connection successful.")
print(f"Total Sargassum records found: {total_records}")
print()

if total_records == 0:

    print("No Sargassum records found.")

    raise SystemExit(0)

# ==========================================================
# DOWNLOAD ALL RECORDS
# ==========================================================

PAGE_SIZE = 500

offset = 0

all_records = []

print("Starting download...")
print()

while offset < total_records:

    # Calculate remaining records
    remaining = total_records - offset

    # Important:
    # Last request will contain only the remaining records.
    current_size = min(
        PAGE_SIZE,
        remaining
    )

    start_record = offset + 1
    end_record = offset + current_size

    print(
        f"Downloading records "
        f"{start_record} - "
        f"{end_record} "
        f"of {total_records}..."
    )

    params = {
        "scientificname": "Sargassum",
        "geometry": geometry,
        "size": current_size,
        "offset": offset
    }

    try:

        response = requests.get(
            OBIS_URL,
            params=params,
            timeout=120
        )

        response.raise_for_status()

        page_data = response.json()

        records = page_data.get(
            "results",
            []
        )

    except requests.RequestException as e:

        print()
        print("ERROR while downloading OBIS records:")
        print(e)
        print()

        print(
            "Waiting 5 seconds "
            "before retry..."
        )

        time.sleep(5)

        continue

    if not records:

        print()
        print("No more records returned.")
        break

    all_records.extend(records)

    print(
        f"Downloaded this batch: "
        f"{len(records)}"
    )

    offset += len(records)

    print(
        f"Total downloaded so far: "
        f"{len(all_records)}"
    )

    print()

    # Prevent requests from being too fast
    time.sleep(0.5)

# ==========================================================
# DOWNLOAD COUNT CHECK
# ==========================================================

print("=" * 60)
print("DOWNLOAD COUNT CHECK")
print("=" * 60)

print()
print(f"OBIS reported records : {total_records}")
print(f"Records downloaded    : {len(all_records)}")
print()

if len(all_records) == total_records:

    print(
        "SUCCESS: Downloaded exactly "
        "the OBIS reported total."
    )

elif len(all_records) < total_records:

    print(
        "WARNING: Fewer records were "
        "downloaded than OBIS reported."
    )

else:

    print(
        "WARNING: More records were "
        "downloaded than OBIS reported."
    )

print()

if len(all_records) == 0:

    print("No records downloaded.")

    raise SystemExit(1)

# ==========================================================
# CONVERT TO DATAFRAME
# ==========================================================

df = pd.DataFrame(
    all_records
)

print("=" * 60)
print("PROCESSING OBIS DATA")
print("=" * 60)

print()

print("Original record count:")
print(len(df))

print()

print("Original columns:")
print(list(df.columns))

print()

# ==========================================================
# SELECT USEFUL COLUMNS
# ==========================================================

wanted_columns = [

    "id",

    "occurrenceID",

    "scientificName",

    "species",

    "genus",

    "family",

    "decimalLatitude",

    "decimalLongitude",

    "eventDate",

    "date_year",

    "basisOfRecord",

    "occurrenceStatus",

    "absence",

    "marine",

    "sst",

    "sss",

    "bathymetry",

    "shoredistance",

    "country",

    "locality",

    "dataset_id"

]

available_columns = [

    column

    for column in wanted_columns

    if column in df.columns

]

df = df[
    available_columns
]

# ==========================================================
# RENAME COORDINATE COLUMNS
# ==========================================================

rename_columns = {

    "decimalLatitude": "latitude",

    "decimalLongitude": "longitude"

}

df = df.rename(
    columns=rename_columns
)

# ==========================================================
# CONVERT COORDINATES TO NUMERIC
# ==========================================================

df["latitude"] = pd.to_numeric(
    df["latitude"],
    errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"],
    errors="coerce"
)

# ==========================================================
# REMOVE MISSING COORDINATES
# ==========================================================

before = len(df)

df = df.dropna(
    subset=[
        "latitude",
        "longitude"
    ]
)

print(
    f"Records before coordinate cleaning: "
    f"{before}"
)

print(
    f"Records after removing missing coordinates: "
    f"{len(df)}"
)

# ==========================================================
# KEEP ONLY SARGAWATCH REGION
# ==========================================================

before_region = len(df)

df = df[
    (df["longitude"] >= MIN_LON)
    & (df["longitude"] <= MAX_LON)
    & (df["latitude"] >= MIN_LAT)
    & (df["latitude"] <= MAX_LAT)
]

print(
    f"Records after region filtering: "
    f"{len(df)}"
)

print(
    f"Records outside region removed: "
    f"{before_region - len(df)}"
)

# ==========================================================
# REMOVE DUPLICATES
# ==========================================================

before_duplicates = len(df)

duplicate_columns = [

    column

    for column in [

        "latitude",

        "longitude",

        "scientificName",

        "eventDate"

    ]

    if column in df.columns

]

if duplicate_columns:

    df = df.drop_duplicates(
        subset=duplicate_columns
    )

duplicates_removed = (
    before_duplicates - len(df)
)

print(
    f"Duplicates removed: "
    f"{duplicates_removed}"
)

print(
    f"Unique records remaining: "
    f"{len(df)}"
)

# ==========================================================
# SORT DATA
# ==========================================================

sort_columns = [

    column

    for column in [

        "latitude",

        "longitude",

        "eventDate"

    ]

    if column in df.columns

]

if sort_columns:

    df = df.sort_values(
        by=sort_columns
    )

# ==========================================================
# RESET INDEX
# ==========================================================

df = df.reset_index(
    drop=True
)

# ==========================================================
# SAVE CSV
# ==========================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)

# ==========================================================
# FINAL SUMMARY
# ==========================================================

print()
print("=" * 60)
print("OBIS DOWNLOAD COMPLETE")
print("=" * 60)

print()

print(
    f"OBIS reported records : "
    f"{total_records}"
)

print(
    f"Records downloaded    : "
    f"{len(all_records)}"
)

print(
    f"Final unique records  : "
    f"{len(df)}"
)

print()

print(
    f"Output file:"
)

print(
    OUTPUT_FILE
)

print()

print("Final columns:")

print(
    list(df.columns)
)

print()

# ==========================================================
# DATA QUALITY SUMMARY
# ==========================================================

print("=" * 60)
print("DATA QUALITY SUMMARY")
print("=" * 60)

print()

if "species" in df.columns:

    print(
        f"Unique species: "
        f"{df['species'].nunique()}"
    )

if "date_year" in df.columns:

    print(
        f"Year range: "
        f"{df['date_year'].min()} "
        f"to "
        f"{df['date_year'].max()}"
    )

if "latitude" in df.columns:

    print(
        f"Latitude range: "
        f"{df['latitude'].min()} "
        f"to "
        f"{df['latitude'].max()}"
    )

if "longitude" in df.columns:

    print(
        f"Longitude range: "
        f"{df['longitude'].min()} "
        f"to "
        f"{df['longitude'].max()}"
    )

if "basisOfRecord" in df.columns:

    print()
    print("Basis of record:")

    print(
        df["basisOfRecord"]
        .value_counts(
            dropna=False
        )
    )

if "occurrenceStatus" in df.columns:

    print()
    print("Occurrence status:")

    print(
        df["occurrenceStatus"]
        .value_counts(
            dropna=False
        )
    )

print()

print("First 5 records:")

print(
    df.head().to_string()
)

print()

print(
    "Dataset saved successfully."
)

print("=" * 60)