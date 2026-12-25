import os
import sys
import pandas as pd
import numpy as np

# ==========================================================
# SARGAWATCH
# STEP 10A
# CREATE VERIFIED OBIS SARGASSUM REFERENCE LABELS
# ==========================================================

print("=" * 60)
print("SARGAWATCH - CREATE OBIS REFERENCE LABELS")
print("=" * 60)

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

OBIS_FILE = os.path.join(
    BASE_DIR,
    "datasets",
    "obis",
    "sargassum_obis.csv"
)

OUTPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "sargassum_reference_labels.csv"
)

os.makedirs(
    PROCESSED_DIR,
    exist_ok=True
)

# ==========================================================
# REGION
# ==========================================================

MIN_LON = 40
MAX_LON = 120

MIN_LAT = -40
MAX_LAT = 30

# ==========================================================
# CHECK INPUT
# ==========================================================

print("\n1. CHECKING OBIS DATASET")
print("-" * 60)

print("Input:")
print(OBIS_FILE)

if not os.path.isfile(OBIS_FILE):

    print("\nERROR: OBIS dataset not found.")
    print("Expected:")
    print(OBIS_FILE)

    sys.exit(1)

# ==========================================================
# LOAD OBIS
# ==========================================================

print("\n2. LOADING OBIS DATASET")
print("-" * 60)

df = pd.read_csv(
    OBIS_FILE
)

print(
    "OBIS rows:",
    len(df)
)

# ==========================================================
# REQUIRED COLUMNS
# ==========================================================

required_columns = [
    "latitude",
    "longitude"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    print(
        "\nERROR: Missing required columns:"
    )

    print(
        missing_columns
    )

    sys.exit(1)

# ==========================================================
# COORDINATE CLEANING
# ==========================================================

print("\n3. CLEANING COORDINATES")
print("-" * 60)

df["latitude"] = pd.to_numeric(
    df["latitude"],
    errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"],
    errors="coerce"
)

before = len(df)

df = df.dropna(
    subset=[
        "latitude",
        "longitude"
    ]
)

print(
    "Removed missing coordinates:",
    before - len(df)
)

# ==========================================================
# REGION FILTER
# ==========================================================

print("\n4. CHECKING INDIAN OCEAN REGION")
print("-" * 60)

before = len(df)

df = df[
    (df["longitude"] >= MIN_LON)
    &
    (df["longitude"] <= MAX_LON)
    &
    (df["latitude"] >= MIN_LAT)
    &
    (df["latitude"] <= MAX_LAT)
]

print(
    "Records inside region:",
    len(df)
)

print(
    "Records outside region removed:",
    before - len(df)
)

# ==========================================================
# REMOVE DUPLICATE COORDINATES
# ==========================================================

print("\n5. REMOVING DUPLICATE REFERENCE POINTS")
print("-" * 60)

before = len(df)

df = df.drop_duplicates(
    subset=[
        "latitude",
        "longitude"
    ]
)

print(
    "Duplicate coordinate records removed:",
    before - len(df)
)

# ==========================================================
# CREATE POSITIVE LABEL
# ==========================================================

print("\n6. CREATING BLOOM LABEL")
print("-" * 60)

# Every verified OBIS Sargassum occurrence
# becomes a positive Sargassum reference point.

df["bloom_label"] = 1

# ==========================================================
# SELECT OUTPUT
# ==========================================================

output_columns = [
    "latitude",
    "longitude",
    "bloom_label"
]

df = df[
    output_columns
]

# ==========================================================
# FINAL CLEANING
# ==========================================================

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna(
    subset=[
        "latitude",
        "longitude"
    ]
)

# ==========================================================
# SORT
# ==========================================================

df = df.sort_values(
    by=[
        "latitude",
        "longitude"
    ]
).reset_index(
    drop=True
)

# ==========================================================
# SAVE
# ==========================================================

print("\n7. SAVING REFERENCE LABELS")
print("-" * 60)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

# ==========================================================
# SUMMARY
# ==========================================================

print("\n" + "=" * 60)
print("OBIS REFERENCE LABEL CREATION COMPLETE")
print("=" * 60)

print()
print(
    "Input OBIS records:",
    len(pd.read_csv(OBIS_FILE))
)

print(
    "Final reference points:",
    len(df)
)

print(
    "Bloom labels:",
    int((df["bloom_label"] == 1).sum())
)

print(
    "No-bloom labels:",
    int((df["bloom_label"] == 0).sum())
)

print()
print("Output file:")
print(OUTPUT_FILE)

print()
print("Columns:")
print(
    list(df.columns)
)

print()
print("First 10 records:")
print(
    df.head(10).to_string(
        index=False
    )
)

print()
print("Dataset saved successfully.")
print("=" * 60)