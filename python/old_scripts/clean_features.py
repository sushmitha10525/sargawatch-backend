import pandas as pd
import os


print("===================================")
print("SARGAWATCH STEP 11")
print("ML DATA CLEANING")
print("===================================")


INPUT_FILE = "processed_data/sargawatch_features.csv"

OUTPUT_FILE = "processed_data/sargawatch_ml_ready.csv"


# Load dataset

print("\nLoading feature dataset...")

df = pd.read_csv(INPUT_FILE)

print("Original rows:", len(df))


# Remove missing values

df = df.dropna()


print("After removing empty values:", len(df))


# Keep Indian Ocean region

df = df[
    (df["latitude"] >= -30) &
    (df["latitude"] <= 30) &
    (df["longitude"] >= 40) &
    (df["longitude"] <= 120)
]


print("After Indian Ocean filtering:", len(df))


# Save clean dataset

df.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\n✅ ML READY DATASET CREATED")

print("Saved:")
print(OUTPUT_FILE)


print("\nColumns:")
print(df.columns)