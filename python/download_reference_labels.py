import os
import sys
import requests
import pandas as pd


# ==========================================================
# SARGAWATCH STEP 10A
# OBIS SARGASSUM REFERENCE OBSERVATIONS
# ==========================================================

print("==============================================")
print("SARGAWATCH STEP 10A")
print("OBIS SARGASSUM REFERENCE OBSERVATIONS")
print("==============================================")


# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "reference"
)

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "processed_data"
)

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)


SOURCE_FILE = os.path.join(
    DATASET_DIR,
    "verified_sargassum_observations.csv"
)

REFERENCE_FILE = os.path.join(
    PROCESSED_DIR,
    "sargassum_reference_labels.csv"
)


# ==========================================================
# TARGET REGION
# ==========================================================

LAT_MIN = -18.7
LAT_MAX = 0.0

LON_MIN = 40.0
LON_MAX = 49.0


# ==========================================================
# OBIS API
# ==========================================================

URL = "https://api.obis.org/v3/occurrence"

PARAMS = {
    "scientificname": "Sargassum",
    "geometry": (
        "POLYGON(("
        "40 -18.7,"
        "49 -18.7,"
        "49 0,"
        "40 0,"
        "40 -18.7"
        "))"
    ),
    "size": 100
}


# ==========================================================
# DOWNLOAD
# ==========================================================

print("\n==============================================")
print("1. DOWNLOADING OBIS RECORDS")
print("==============================================")

print("\nSource:")
print(URL)

try:

    response = requests.get(
        URL,
        params=PARAMS,
        timeout=60
    )

    response.raise_for_status()

except Exception as error:

    print("\n❌ OBIS request failed:")
    print(error)

    sys.exit(1)


data = response.json()

total = data.get("total", 0)

records = data.get(
    "results",
    []
)

print(f"\nOBIS total records: {total}")
print(f"Records downloaded: {len(records)}")


if not records:

    print("\n❌ No Sargassum observations found.")

    print(
        "\nSARGAWATCH_RESULT="
        "REFERENCE_SOURCE_EMPTY"
    )

    sys.exit(1)


# ==========================================================
# EXTRACT IMPORTANT FIELDS
# ==========================================================

rows = []

for record in records:

    latitude = record.get(
        "decimalLatitude"
    )

    longitude = record.get(
        "decimalLongitude"
    )

    if latitude is None or longitude is None:
        continue

    try:

        latitude = float(latitude)
        longitude = float(longitude)

    except (TypeError, ValueError):

        continue


    # Geographic safety check

    if not (
        LAT_MIN <= latitude <= LAT_MAX
        and
        LON_MIN <= longitude <= LON_MAX
    ):
        continue


    rows.append({

        "latitude": latitude,

        "longitude": longitude,

        "scientificName":
            record.get("scientificName"),

        "genus":
            record.get("genus"),

        "species":
            record.get("species"),

        "year":
            record.get("year"),

        "eventDate":
            record.get("eventDate"),

        "occurrenceStatus":
            record.get("occurrenceStatus"),

        "occurrenceID":
            record.get("occurrenceID"),

        "datasetID":
            record.get("datasetID"),

        "locality":
            record.get("locality"),

        "country":
            record.get("country"),

        "recordedBy":
            record.get("recordedBy"),

        "basisOfRecord":
            record.get("basisOfRecord"),

        "source":
            "OBIS"

    })


# ==========================================================
# CREATE DATAFRAME
# ==========================================================

df = pd.DataFrame(rows)


if df.empty:

    print(
        "\n❌ No valid geographic "
        "Sargassum observations."
    )

    sys.exit(1)


# ==========================================================
# REMOVE DUPLICATES
# ==========================================================

df = df.drop_duplicates(
    subset=[
        "latitude",
        "longitude",
        "scientificName",
        "year",
        "occurrenceID"
    ]
)


# ==========================================================
# SAVE RAW VERIFIED OBSERVATIONS
# ==========================================================

df.to_csv(
    SOURCE_FILE,
    index=False
)


print("\n==============================================")
print("2. VERIFIED OBSERVATIONS SAVED")
print("==============================================")

print(
    f"\nFile:\n{SOURCE_FILE}"
)

print(
    f"\nValid records: {len(df):,}"
)


# ==========================================================
# IMPORTANT:
# DO NOT CONVERT OCCURRENCES INTO BLOOM LABELS
# ==========================================================

print("\n==============================================")
print("3. LABEL SAFETY CHECK")
print("==============================================")

print(
    "\nThese records represent documented "
    "Sargassum occurrences."
)

print(
    "\nThey are NOT automatically classified "
    "as satellite floating-bloom pixels."
)

print(
    "\nTherefore this script will NOT:"
)

print("- assign bloom_label=1 to every occurrence")
print("- create random non-bloom labels")
print("- use chlorophyll thresholds")
print("- use previous ML predictions")
print("- invent coordinates")


# ==========================================================
# SAVE REFERENCE FILE ONLY IF EXPLICITLY VALIDATED
# ==========================================================

print("\n==============================================")
print("REFERENCE OBSERVATIONS READY")
print("==============================================")

print(
    "\nRaw reference dataset:"
)

print(
    SOURCE_FILE
)

print(
    "\nNext step:"
)

print(
    "Validate whether these observations "
    "can legitimately be linked to satellite "
    "bloom observations."
)

print(
    "\nSARGAWATCH_RESULT="
    "REFERENCE_OBSERVATIONS_DOWNLOADED"
)
