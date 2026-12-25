import os
import pandas as pd
import numpy as np

print("==============================================")
print("SARGAWATCH - CHECK TRAINING LABELS")
print("==============================================")

FILE = "processed_data/sargawatch_training_dataset.csv"

# ==========================================================
# CHECK FILE
# ==========================================================

print("\nChecking input file...")

if not os.path.exists(FILE):
    print("❌ Training dataset not found:")
    print(FILE)
    raise SystemExit

print(f"✅ {FILE}")

# ==========================================================
# LOAD DATASET
# ==========================================================

print("\n==============================================")
print("LOADING TRAINING DATASET")
print("==============================================")

df = pd.read_csv(FILE)

print(f"Rows    : {len(df):,}")
print(f"Columns : {len(df.columns)}")

print("\nColumns:")
for column in df.columns:
    print(f"- {column}")

# ==========================================================
# REQUIRED COLUMNS
# ==========================================================

required_columns = [
    "latitude",
    "longitude",
    "chlorophyll",
    "chlorophyll_normalized",
    "Kd_490",
    "sst",
    "current_speed",
    "bloom_label"
]

print("\n==============================================")
print("CHECKING REQUIRED COLUMNS")
print("==============================================")

missing_columns = []

for column in required_columns:

    if column in df.columns:
        print(f"✅ {column}")
    else:
        print(f"❌ {column}")
        missing_columns.append(column)

if missing_columns:

    print("\n❌ Missing required columns:")
    for column in missing_columns:
        print(column)

    raise SystemExit

# ==========================================================
# LABEL VALUES
# ==========================================================

print("\n==============================================")
print("BLOOM LABEL ANALYSIS")
print("==============================================")

print("\nUnique bloom labels:")

print(
    df["bloom_label"]
    .value_counts(dropna=False)
    .sort_index()
)

unique_labels = sorted(
    df["bloom_label"]
    .dropna()
    .unique()
)

print("\nUnique label values:")
print(unique_labels)

# ==========================================================
# EXPECTED LABELS
# ==========================================================

print("\n==============================================")
print("LABEL VALIDATION")
print("==============================================")

invalid_labels = df[
    ~df["bloom_label"].isin([0, 1])
]

if len(invalid_labels) > 0:

    print(
        f"❌ Invalid bloom labels: "
        f"{len(invalid_labels)}"
    )

else:

    print("✅ All bloom labels are 0 or 1")

# ==========================================================
# MISSING LABELS
# ==========================================================

missing_labels = df["bloom_label"].isna().sum()

print(f"\nMissing bloom labels: {missing_labels}")

# ==========================================================
# CLASS BALANCE
# ==========================================================

print("\n==============================================")
print("CLASS BALANCE")
print("==============================================")

label_counts = df["bloom_label"].value_counts()

for label in [0, 1]:

    count = int(label_counts.get(label, 0))

    percentage = (
        count / len(df) * 100
        if len(df) > 0
        else 0
    )

    if label == 0:
        name = "NO BLOOM"
    else:
        name = "BLOOM"

    print(
        f"{name:10s}: "
        f"{count:,} "
        f"({percentage:.2f}%)"
    )

# ==========================================================
# FEATURE COMPARISON
# ==========================================================

print("\n==============================================")
print("FEATURE COMPARISON BY LABEL")
print("==============================================")

features = [
    "chlorophyll",
    "chlorophyll_normalized",
    "Kd_490",
    "sst",
    "current_speed"
]

for feature in features:

    print(f"\n{feature}")

    summary = (
        df.groupby("bloom_label")[feature]
        .agg(["count", "mean", "min", "max"])
    )

    print(summary)

# ==========================================================
# DUPLICATES
# ==========================================================

print("\n==============================================")
print("DUPLICATE CHECK")
print("==============================================")

duplicates = df.duplicated().sum()

print(f"Duplicate rows: {duplicates:,}")

if duplicates == 0:
    print("✅ No duplicate rows")
else:
    print("⚠️ Duplicate rows found")

# ==========================================================
# MISSING FEATURES
# ==========================================================

print("\n==============================================")
print("MISSING VALUE CHECK")
print("==============================================")

total_missing = 0

for column in required_columns:

    count = df[column].isna().sum()

    total_missing += count

    if count == 0:
        print(f"✅ {column}: 0 missing")
    else:
        print(
            f"⚠️ {column}: "
            f"{count:,} missing"
        )

print(
    f"\nTotal missing values: "
    f"{total_missing:,}"
)

# ==========================================================
# LABEL SPATIAL COVERAGE
# ==========================================================

print("\n==============================================")
print("LABEL SPATIAL COVERAGE")
print("==============================================")

for label in [0, 1]:

    subset = df[df["bloom_label"] == label]

    if len(subset) == 0:
        continue

    name = "NO BLOOM" if label == 0 else "BLOOM"

    print(f"\n{name}")

    print(
        f"Rows      : {len(subset):,}"
    )

    print(
        f"Latitude  : "
        f"{subset['latitude'].min():.6f} "
        f"to "
        f"{subset['latitude'].max():.6f}"
    )

    print(
        f"Longitude : "
        f"{subset['longitude'].min():.6f} "
        f"to "
        f"{subset['longitude'].max():.6f}"
    )

# ==========================================================
# FINAL RESULT
# ==========================================================

print("\n==============================================")
print("TRAINING LABEL CHECK COMPLETE")
print("==============================================")

if (
    len(invalid_labels) == 0
    and missing_labels == 0
    and set(unique_labels).issubset({0, 1})
):

    print("✅ Label structure is valid")

else:

    print("❌ Label structure needs correction")

print("\nSARGAWATCH_RESULT=TRAINING_LABEL_CHECK_COMPLETE")