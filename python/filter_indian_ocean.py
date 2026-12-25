import pandas as pd
import os

print("==============================================")
print("SARGAWATCH - INDIAN OCEAN DATA FILTER")
print("==============================================")


# ==========================================================
# INPUT FILE
# ==========================================================

INPUT_FILE = "processed_data/sargawatch_features.csv"


# ==========================================================
# OUTPUT FILE
# ==========================================================

OUTPUT_FILE = "processed_data/sargawatch_features_indian_ocean.csv"


# ==========================================================
# INDIAN OCEAN BOUNDING BOX
# ==========================================================

MIN_LAT = -40
MAX_LAT = 30

MIN_LON = 20
MAX_LON = 120


print()
print("Input:")
print(INPUT_FILE)

print()
print("Indian Ocean region:")
print(f"Latitude  : {MIN_LAT} to {MAX_LAT}")
print(f"Longitude : {MIN_LON} to {MAX_LON}")

print()
print("Loading dataset...")


# ==========================================================
# READ CSV
# ==========================================================

df = pd.read_csv(INPUT_FILE)


print("Original rows:", len(df))


# ==========================================================
# FILTER LATITUDE + LONGITUDE
# ==========================================================

indian_ocean_df = df[
    (df["latitude"] >= MIN_LAT) &
    (df["latitude"] <= MAX_LAT) &
    (df["longitude"] >= MIN_LON) &
    (df["longitude"] <= MAX_LON)
].copy()


# ==========================================================
# SAVE FILTERED DATASET
# ==========================================================

indian_ocean_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ==========================================================
# RESULTS
# ==========================================================

print()
print("==============================================")
print("FILTER COMPLETE")
print("==============================================")

print("Original rows :", len(df))
print("Indian Ocean rows :", len(indian_ocean_df))

print()
print("Removed rows :", len(df) - len(indian_ocean_df))

print()
print("Saved file:")
print(OUTPUT_FILE)

print()
print("==============================================")