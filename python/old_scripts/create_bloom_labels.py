import os
import pandas as pd
import numpy as np

print("==============================================")
print("SARGAWATCH - CREATE VERIFIED BLOOM LABELS")
print("==============================================")

# ==========================================================
# FILE PATHS
# ==========================================================

FEATURE_FILE = (
    "processed_data/"
    "sargawatch_features_combined.csv"
)

REFERENCE_FILE = (
    "processed_data/"
    "sargassum_reference_labels.csv"
)

OUTPUT_FILE = (
    "processed_data/"
    "sargawatch_training_dataset.csv"
)

# Existing prediction file is ONLY inspected.
# It must NOT be used as ground-truth labels.
PREDICTION_FILE = (
    "processed_data/"
    "sargawatch_predictions.csv"
)

# ==========================================================
# CHECK FEATURE DATASET
# ==========================================================

print("\n==============================================")
print("CHECKING FEATURE DATASET")
print("==============================================")

if not os.path.exists(FEATURE_FILE):

    print("\n❌ FEATURE DATASET NOT FOUND")
    print("----------------------------------------------")
    print("Expected:")
    print(FEATURE_FILE)

    print("\nSARGAWATCH_RESULT=FEATURE_DATASET_MISSING")
    raise SystemExit(1)

print("✅ Feature dataset found:")
print(FEATURE_FILE)

# ==========================================================
# LOAD FEATURES
# ==========================================================

print("\n==============================================")
print("LOADING FEATURE DATASET")
print("==============================================")

df = pd.read_csv(FEATURE_FILE)

print(f"Rows: {len(df):,}")

print("\nColumns:")
for column in df.columns:
    print("-", column)

# ==========================================================
# REQUIRED FEATURE COLUMNS
# ==========================================================

required_features = [
    "latitude",
    "longitude",
    "chlorophyll",
    "chlorophyll_normalized",
    "Kd_490",
    "sst",
    "current_speed",
]

missing_features = [
    column
    for column in required_features
    if column not in df.columns
]

if missing_features:

    print("\n❌ REQUIRED FEATURE COLUMNS MISSING")
    print("----------------------------------------------")

    for column in missing_features:
        print("-", column)

    print("\nSARGAWATCH_RESULT=FEATURE_COLUMNS_MISSING")
    raise SystemExit(1)

print("\n✅ All required features available")

# ==========================================================
# CLEAN FEATURE DATA
# ==========================================================

print("\n==============================================")
print("CLEANING FEATURE DATA")
print("==============================================")

before = len(df)

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna(
    subset=required_features
)

after = len(df)

print(f"Rows before cleaning: {before:,}")
print(f"Rows after cleaning : {after:,}")

# ==========================================================
# FEATURE SUMMARY
# ==========================================================

print("\n==============================================")
print("FEATURE SUMMARY")
print("==============================================")

for column in [
    "chlorophyll",
    "chlorophyll_normalized",
    "Kd_490",
    "sst",
    "current_speed",
]:

    print(
        f"{column}: "
        f"min={df[column].min():.6f}, "
        f"max={df[column].max():.6f}, "
        f"mean={df[column].mean():.6f}"
    )

# ==========================================================
# SPATIAL SUMMARY
# ==========================================================

print("\n==============================================")
print("SPATIAL SUMMARY")
print("==============================================")

print(
    f"Latitude : "
    f"{df['latitude'].min():.6f} "
    f"to "
    f"{df['latitude'].max():.6f}"
)

print(
    f"Longitude: "
    f"{df['longitude'].min():.6f} "
    f"to "
    f"{df['longitude'].max():.6f}"
)

# ==========================================================
# CHECK EXISTING PREDICTIONS
# ==========================================================

print("\n==============================================")
print("CHECKING EXISTING BLOOM PREDICTIONS")
print("==============================================")

if os.path.exists(PREDICTION_FILE):

    print("✅ Existing prediction file found:")
    print(PREDICTION_FILE)

    try:

        pred = pd.read_csv(PREDICTION_FILE)

        print(f"Prediction rows: {len(pred):,}")

        print("\nPrediction columns:")

        for column in pred.columns:
            print("-", column)

        print(
            "\n⚠️ IMPORTANT:"
        )

        print(
            "Prediction output will NOT be used as "
            "ground-truth training labels."
        )

    except Exception as e:

        print(
            f"⚠️ Could not read prediction file: {e}"
        )

else:

    print(
        "ℹ️ No existing prediction dataset found."
    )

# ==========================================================
# CHECK VERIFIED REFERENCE LABELS
# ==========================================================

print("\n==============================================")
print("CHECKING VERIFIED SARGASSUM REFERENCE LABELS")
print("==============================================")

if not os.path.exists(REFERENCE_FILE):

    print("\n⚠️ VERIFIED REFERENCE DATASET NOT FOUND")
    print("----------------------------------------------")

    print("\nExpected file:")
    print(REFERENCE_FILE)

    print("\nRequired columns:")
    print("- latitude")
    print("- longitude")
    print("- bloom_label")

    print("\n==============================================")
    print("IMPORTANT ML VALIDATION RULE")
    print("==============================================")

    print(
        "\n❌ We will NOT create labels from chlorophyll."
    )

    print(
        "❌ We will NOT use a chlorophyll percentile."
    )

    print(
        "❌ We will NOT assume high chlorophyll = Sargassum."
    )

    print(
        "❌ We will NOT use existing model predictions "
        "as ground truth."
    )

    print(
        "\nA genuine Sargassum reference dataset is required."
    )

    print("\nExample required format:")
    print("----------------------------------------------")
    print("latitude,longitude,bloom_label")
    print("12.7111,54.1602,1")
    print("11.9595,53.6558,0")
    print("----------------------------------------------")

    print("\nWhere:")
    print("1 = verified Sargassum bloom")
    print("0 = verified non-bloom")

    print("\nSARGAWATCH_RESULT=REFERENCE_LABELS_REQUIRED")

    raise SystemExit(0)

# ==========================================================
# LOAD REFERENCE LABELS
# ==========================================================

print("\n==============================================")
print("LOADING VERIFIED REFERENCE LABELS")
print("==============================================")

reference = pd.read_csv(
    REFERENCE_FILE
)

print(
    f"Reference rows: {len(reference):,}"
)

print("\nReference columns:")

for column in reference.columns:
    print("-", column)

# ==========================================================
# CHECK REFERENCE COLUMNS
# ==========================================================

required_reference_columns = [
    "latitude",
    "longitude",
    "bloom_label",
]

missing_reference = [
    column
    for column in required_reference_columns
    if column not in reference.columns
]

if missing_reference:

    print("\n❌ REFERENCE COLUMNS MISSING")

    for column in missing_reference:
        print("-", column)

    print(
        "\nSARGAWATCH_RESULT=REFERENCE_COLUMNS_MISSING"
    )

    raise SystemExit(1)

print(
    "\n✅ All required reference columns found"
)

# ==========================================================
# CLEAN REFERENCE LABELS
# ==========================================================

print("\n==============================================")
print("VALIDATING REFERENCE LABELS")
print("==============================================")

reference = reference.replace(
    [np.inf, -np.inf],
    np.nan
)

reference = reference.dropna(
    subset=[
        "latitude",
        "longitude",
        "bloom_label",
    ]
)

# Convert label to numeric
reference["bloom_label"] = pd.to_numeric(
    reference["bloom_label"],
    errors="coerce"
)

reference = reference.dropna(
    subset=["bloom_label"]
)

# Keep only binary labels
reference = reference[
    reference["bloom_label"].isin([0, 1])
].copy()

reference["bloom_label"] = (
    reference["bloom_label"]
    .astype(int)
)

print(
    f"Valid reference rows: {len(reference):,}"
)

print("\nReference label distribution:")

print(
    reference["bloom_label"]
    .value_counts()
    .sort_index()
)

# ==========================================================
# CHECK BOTH CLASSES
# ==========================================================

unique_labels = sorted(
    reference["bloom_label"].unique()
)

if unique_labels != [0, 1]:

    print("\n❌ INVALID CLASS DISTRIBUTION")

    print(
        "The reference dataset must contain both:"
    )

    print("0 = non-bloom")
    print("1 = bloom")

    print(
        "\nSARGAWATCH_RESULT=INVALID_REFERENCE_LABELS"
    )

    raise SystemExit(1)

# ==========================================================
# REMOVE DUPLICATE REFERENCE POINTS
# ==========================================================

before_duplicates = len(reference)

reference = reference.drop_duplicates(
    subset=[
        "latitude",
        "longitude",
    ]
)

after_duplicates = len(reference)

print(
    f"\nDuplicate reference points removed: "
    f"{before_duplicates - after_duplicates:,}"
)

# ==========================================================
# MATCH FEATURES WITH REFERENCE LABELS
# ==========================================================

print("\n==============================================")
print("MATCHING FEATURES WITH VERIFIED LABELS")
print("==============================================")

print(
    "Matching latitude/longitude coordinates..."
)

# ----------------------------------------------------------
# Use nearest spatial matching.
# Maximum distance is deliberately limited.
# ----------------------------------------------------------

feature_coords = df[
    [
        "latitude",
        "longitude",
    ]
].to_numpy()

reference_coords = reference[
    [
        "latitude",
        "longitude",
    ]
].to_numpy()

reference_labels = reference[
    "bloom_label"
].to_numpy()

# ----------------------------------------------------------
# Chunked nearest-neighbour calculation
# ----------------------------------------------------------

matched_indices = []
matched_distances = []

MAX_DISTANCE = 0.05

chunk_size = 5000

for start in range(
    0,
    len(feature_coords),
    chunk_size
):

    end = min(
        start + chunk_size,
        len(feature_coords)
    )

    chunk = feature_coords[start:end]

    # Calculate squared geographic distance
    distances = (
        (
            chunk[:, None, 0]
            - reference_coords[None, :, 0]
        ) ** 2
        +
        (
            chunk[:, None, 1]
            - reference_coords[None, :, 1]
        ) ** 2
    )

    nearest = np.argmin(
        distances,
        axis=1
    )

    nearest_distance = np.sqrt(
        distances[
            np.arange(len(chunk)),
            nearest
        ]
    )

    matched_indices.extend(
        nearest.tolist()
    )

    matched_distances.extend(
        nearest_distance.tolist()
    )

matched_indices = np.array(
    matched_indices
)

matched_distances = np.array(
    matched_distances
)

# ==========================================================
# APPLY MATCHING DISTANCE
# ==========================================================

valid_match = (
    matched_distances <= MAX_DISTANCE
)

matched_count = int(
    valid_match.sum()
)

unmatched_count = int(
    (~valid_match).sum()
)

print(
    f"Feature rows: {len(df):,}"
)

print(
    f"Matched rows: {matched_count:,}"
)

print(
    f"Unmatched rows: {unmatched_count:,}"
)

print(
    f"Maximum accepted distance: "
    f"{MAX_DISTANCE}"
)

if matched_count == 0:

    print(
        "\n❌ No feature points matched "
        "the reference dataset."
    )

    print(
        "\nSARGAWATCH_RESULT=NO_REFERENCE_MATCH"
    )

    raise SystemExit(1)

# ==========================================================
# CREATE LABELED DATASET
# ==========================================================

print("\n==============================================")
print("CREATING VERIFIED TRAINING DATASET")
print("==============================================")

training = df.loc[
    valid_match
].copy()

training["bloom_label"] = (
    reference_labels[
        matched_indices[valid_match]
    ]
)

# ==========================================================
# FINAL CLEANING
# ==========================================================

training = training.dropna(
    subset=[
        "latitude",
        "longitude",
        "chlorophyll",
        "chlorophyll_normalized",
        "Kd_490",
        "sst",
        "current_speed",
        "bloom_label",
    ]
)

training["bloom_label"] = (
    training["bloom_label"]
    .astype(int)
)

# ==========================================================
# REMOVE DUPLICATES
# ==========================================================

training = training.drop_duplicates(
    subset=[
        "latitude",
        "longitude",
    ]
)

# ==========================================================
# FINAL VALIDATION
# ==========================================================

print("\n==============================================")
print("FINAL TRAINING DATASET VALIDATION")
print("==============================================")

print(
    f"Final rows: {len(training):,}"
)

print(
    f"Final columns: {len(training.columns)}"
)

print("\nColumns:")

for column in training.columns:
    print("-", column)

print("\nBloom label distribution:")

print(
    training["bloom_label"]
    .value_counts()
    .sort_index()
)

# ==========================================================
# CLASS VALIDATION
# ==========================================================

if training["bloom_label"].nunique() < 2:

    print(
        "\n❌ TRAINING DATASET CONTAINS ONLY ONE CLASS"
    )

    print(
        "Both bloom and non-bloom reference labels "
        "are required."
    )

    print(
        "\nSARGAWATCH_RESULT=ONE_CLASS_ONLY"
    )

    raise SystemExit(1)

# ==========================================================
# SAVE TRAINING DATASET
# ==========================================================

print("\n==============================================")
print("SAVING TRAINING DATASET")
print("==============================================")

training.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n✅ Training dataset saved:")

print(
    os.path.abspath(OUTPUT_FILE)
)

print(
    f"Rows: {len(training):,}"
)

print(
    f"Size: "
    f"{os.path.getsize(OUTPUT_FILE):,} bytes"
)

# ==========================================================
# FINAL SUCCESS
# ==========================================================

print("\n==============================================")
print("VERIFIED BLOOM LABEL CREATION COMPLETE ✅")
print("==============================================")

print(
    "\nSARGAWATCH_RESULT=TRAINING_DATASET_CREATED"
)

print(
    "\nNext step:"
)

print(
    "python .\\train_model.py"
)