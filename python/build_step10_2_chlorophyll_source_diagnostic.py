import os
import sys
import numpy as np
import pandas as pd


# ==========================================================
# SARGAWATCH STEP 10.2
# CHLOROPHYLL SOURCE COVERAGE DIAGNOSTIC
# ==========================================================

print("=" * 70)
print("SARGAWATCH STEP 10.2")
print("CHLOROPHYLL SOURCE COVERAGE DIAGNOSTIC")
print("=" * 70)

print()
print("SCIENTIFIC SAFETY MODE")
print()
print("  READ-ONLY")
print("  NO LABEL CREATION")
print("  NO INTERPOLATION")
print("  NO IMPUTATION")
print("  NO SYNTHETIC VALUES")
print("  NO SPATIAL EXTRAPOLATION")


# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "processed_data"
)

CHLOROPHYLL_FILE = os.path.join(
    PROCESSED_DIR,
    "chlorophyll_clean.csv"
)

OUTPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "step10_2_chlorophyll_source_diagnostic.csv"
)


# ==========================================================
# TARGET REGION
# ==========================================================

TARGET_MIN_LAT = -40.0
TARGET_MAX_LAT = 30.0

TARGET_MIN_LON = 40.0
TARGET_MAX_LON = 120.0


# ==========================================================
# REQUIRED COLUMNS
# ==========================================================

REQUIRED_COLUMNS = [
    "latitude",
    "longitude"
]


# ==========================================================
# CHECK FILE
# ==========================================================

print()
print("=" * 70)
print("1. CHECKING CHLOROPHYLL FILE")
print("=" * 70)

print()
print("File:")
print(CHLOROPHYLL_FILE)

if not os.path.isfile(CHLOROPHYLL_FILE):

    print()
    print("❌ Chlorophyll file not found.")

    print(
        "SARGAWATCH_RESULT=CHLOROPHYLL_FILE_MISSING"
    )

    sys.exit(1)

print("STATUS: FOUND")


# ==========================================================
# LOAD
# ==========================================================

print()
print("=" * 70)
print("2. LOADING CHLOROPHYLL")
print("=" * 70)

df = pd.read_csv(
    CHLOROPHYLL_FILE
)

print()
print(
    "Rows:",
    f"{len(df):,}"
)

print()
print("Columns:")
print(
    list(df.columns)
)


# ==========================================================
# CHECK COORDINATES
# ==========================================================

missing_columns = [
    column
    for column in REQUIRED_COLUMNS
    if column not in df.columns
]

if missing_columns:

    print()
    print(
        "❌ Missing coordinate columns:",
        missing_columns
    )

    print(
        "SARGAWATCH_RESULT=CHLOROPHYLL_COORDINATES_MISSING"
    )

    sys.exit(1)


df["latitude"] = pd.to_numeric(
    df["latitude"],
    errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"],
    errors="coerce"
)

df = df.dropna(
    subset=[
        "latitude",
        "longitude"
    ]
).copy()


# ==========================================================
# BASIC COVERAGE
# ==========================================================

print()
print("=" * 70)
print("3. REAL CHLOROPHYLL COVERAGE")
print("=" * 70)

print()

print(
    "Latitude :",
    f"{df['latitude'].min():.6f}",
    "to",
    f"{df['latitude'].max():.6f}"
)

print(
    "Longitude:",
    f"{df['longitude'].min():.6f}",
    "to",
    f"{df['longitude'].max():.6f}"
)


# ==========================================================
# TARGET REGION
# ==========================================================

inside = (
    (df["latitude"] >= TARGET_MIN_LAT)
    &
    (df["latitude"] <= TARGET_MAX_LAT)
    &
    (df["longitude"] >= TARGET_MIN_LON)
    &
    (df["longitude"] <= TARGET_MAX_LON)
)

target_df = df[inside].copy()

print()
print(
    "Points inside target region:",
    f"{len(target_df):,}"
)


# ==========================================================
# LONGITUDE BINS
# ==========================================================

print()
print("=" * 70)
print("4. LONGITUDE COVERAGE")
print("=" * 70)

longitude_bins = [
    (40, 45),
    (45, 50),
    (50, 55),
    (55, 60),
    (60, 65),
    (65, 70),
    (70, 75),
    (75, 80),
    (80, 85),
    (85, 90),
    (90, 95),
    (95, 100),
    (100, 105),
    (105, 110),
    (110, 115),
    (115, 120)
]

records = []

for min_lon, max_lon in longitude_bins:

    mask = (
        (target_df["longitude"] >= min_lon)
        &
        (target_df["longitude"] < max_lon)
    )

    count = int(mask.sum())

    records.append(
        {
            "dimension": "longitude",
            "minimum": min_lon,
            "maximum": max_lon,
            "point_count": count
        }
    )

    status = (
        "AVAILABLE"
        if count > 0
        else "MISSING"
    )

    print(
        f"{min_lon:>3}-{max_lon:<3} : "
        f"{count:>10,}   {status}"
    )


# ==========================================================
# LATITUDE BINS
# ==========================================================

print()
print("=" * 70)
print("5. LATITUDE COVERAGE")
print("=" * 70)

latitude_bins = [
    (-40, -35),
    (-35, -30),
    (-30, -25),
    (-25, -20),
    (-20, -15),
    (-15, -10),
    (-10, -5),
    (-5, 0),
    (0, 5),
    (5, 10),
    (10, 15),
    (15, 20),
    (20, 25),
    (25, 30)
]

for min_lat, max_lat in latitude_bins:

    mask = (
        (target_df["latitude"] >= min_lat)
        &
        (target_df["latitude"] < max_lat)
    )

    count = int(mask.sum())

    records.append(
        {
            "dimension": "latitude",
            "minimum": min_lat,
            "maximum": max_lat,
            "point_count": count
        }
    )

    status = (
        "AVAILABLE"
        if count > 0
        else "MISSING"
    )

    print(
        f"{min_lat:>4}-{max_lat:<3} : "
        f"{count:>10,}   {status}"
    )


# ==========================================================
# EXACT MISSING CORE REGION
# ==========================================================

print()
print("=" * 70)
print("6. CRITICAL COVERAGE GAPS")
print("=" * 70)

critical_regions = [
    {
        "region": "60-85E",
        "min_lat": TARGET_MIN_LAT,
        "max_lat": TARGET_MAX_LAT,
        "min_lon": 60.0,
        "max_lon": 85.0
    },
    {
        "region": "115-120E",
        "min_lat": TARGET_MIN_LAT,
        "max_lat": TARGET_MAX_LAT,
        "min_lon": 115.0,
        "max_lon": 120.0
    },
    {
        "region": "South of -35",
        "min_lat": -40.0,
        "max_lat": -35.0,
        "min_lon": TARGET_MIN_LON,
        "max_lon": TARGET_MAX_LON
    },
    {
        "region": "North of 27",
        "min_lat": 27.0,
        "max_lat": TARGET_MAX_LAT,
        "min_lon": TARGET_MIN_LON,
        "max_lon": TARGET_MAX_LON
    }
]

for region in critical_regions:

    mask = (
        (df["latitude"] >= region["min_lat"])
        &
        (df["latitude"] <= region["max_lat"])
        &
        (df["longitude"] >= region["min_lon"])
        &
        (df["longitude"] <= region["max_lon"])
    )

    count = int(mask.sum())

    print()
    print(
        region["region"],
        ":",
        f"{count:,}",
        "points"
    )

    if count == 0:
        print("STATUS: MISSING")
    else:
        print("STATUS: HAS REAL DATA")


# ==========================================================
# GRID-LIKE CHECK
# ==========================================================

print()
print("=" * 70)
print("7. UNIQUE COORDINATE STRUCTURE")
print("=" * 70)

unique_latitudes = (
    target_df["latitude"]
    .nunique()
)

unique_longitudes = (
    target_df["longitude"]
    .nunique()
)

print()
print(
    "Unique latitude values:",
    f"{unique_latitudes:,}"
)

print(
    "Unique longitude values:",
    f"{unique_longitudes:,}"
)


# ==========================================================
# DUPLICATE CHECK
# ==========================================================

print()
print("=" * 70)
print("8. DUPLICATE COORDINATE CHECK")
print("=" * 70)

duplicate_count = int(
    target_df.duplicated(
        subset=[
            "latitude",
            "longitude"
        ]
    ).sum()
)

print()
print(
    "Duplicate coordinate rows:",
    f"{duplicate_count:,}"
)


# ==========================================================
# SAVE
# ==========================================================

print()
print("=" * 70)
print("9. SAVING DIAGNOSTIC")
print("=" * 70)

diagnostic = pd.DataFrame(
    records
)

diagnostic.to_csv(
    OUTPUT_FILE,
    index=False
)

print()
print("Saved:")
print(OUTPUT_FILE)


# ==========================================================
# FINAL
# ==========================================================

print()
print("=" * 70)
print("STEP 10.2 COMPLETE")
print("=" * 70)

print()
print(
    "SARGAWATCH_RESULT="
    "CHLOROPHYLL_SOURCE_DIAGNOSTIC_COMPLETE"
)

print("=" * 70)