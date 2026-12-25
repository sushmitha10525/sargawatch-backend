import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


# ==========================================================
# SARGAWATCH STEP 10
# VERIFIED OBIS SARGASSUM BLOOM LABEL CREATION
# ==========================================================

print("=" * 70)
print("SARGAWATCH STEP 10")
print("CREATING VERIFIED SARGASSUM BLOOM LABELS")
print("=" * 70)


# ==========================================================
# PATH CONFIGURATION
# ==========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "processed_data"
)

FEATURE_FILE = os.path.join(
    PROCESSED_DIR,
    "sargawatch_features_combined.csv"
)

REFERENCE_FILE = os.path.join(
    PROCESSED_DIR,
    "sargassum_reference_labels.csv"
)

OUTPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "sargawatch_training_dataset.csv"
)


# ==========================================================
# MATCHING CONFIGURATION
# ==========================================================

# Earth radius.
EARTH_RADIUS_KM = 6371.0088


# Maximum distance allowed between an OBIS point
# and a satellite feature point.
#
# 15 km is used as a controlled matching radius.
#
# This is intentionally NOT set to a very large value.
POSITIVE_MATCH_RADIUS_KM = 15.0


# Background points must be at least this far from
# every OBIS reference observation.
NEGATIVE_EXCLUSION_RADIUS_KM = 25.0


# Maximum number of background points per positive.
NEGATIVE_TO_POSITIVE_RATIO = 3


# Reproducibility.
RANDOM_STATE = 42


# ==========================================================
# REQUIRED COLUMNS
# ==========================================================

FEATURE_COLUMNS = [
    "latitude",
    "longitude",
    "chlorophyll",
    "chlorophyll_normalized",
    "Kd_490",
    "sst",
    "current_speed"
]

REFERENCE_COLUMNS = [
    "latitude",
    "longitude",
    "bloom_label"
]

OUTPUT_COLUMNS = [
    "latitude",
    "longitude",
    "chlorophyll",
    "chlorophyll_normalized",
    "Kd_490",
    "sst",
    "current_speed",
    "bloom_label"
]


# ==========================================================
# ERROR HANDLER
# ==========================================================

def stop_pipeline(
    result_code,
    message
):

    print()
    print("=" * 70)
    print("STEP 10 STOPPED")
    print("=" * 70)

    print()
    print(message)

    print()
    print(
        f"SARGAWATCH_RESULT={result_code}"
    )

    sys.exit(1)


# ==========================================================
# HAVERSINE CONVERSION
# ==========================================================

def latlon_to_unit_sphere(
    latitude,
    longitude
):

    """
    Convert latitude/longitude to 3D unit-sphere
    Cartesian coordinates.

    This allows cKDTree to perform spatial searching
    without treating one degree of longitude as equal
    to one degree of latitude.
    """

    lat_rad = np.radians(
        latitude
    )

    lon_rad = np.radians(
        longitude
    )

    cos_lat = np.cos(
        lat_rad
    )

    x = (
        cos_lat
        *
        np.cos(lon_rad)
    )

    y = (
        cos_lat
        *
        np.sin(lon_rad)
    )

    z = np.sin(
        lat_rad
    )

    return np.column_stack(
        [
            x,
            y,
            z
        ]
    )


# ==========================================================
# CHORD DISTANCE TO KM
# ==========================================================

def chord_to_km(
    chord_distance
):

    """
    Convert 3D unit-sphere chord distance
    to great-circle distance in km.
    """

    chord_distance = np.asarray(
        chord_distance,
        dtype=float
    )

    half_chord = (
        chord_distance
        /
        2.0
    )

    half_chord = np.clip(
        half_chord,
        0.0,
        1.0
    )

    angle = (
        2.0
        *
        np.arcsin(
            half_chord
        )
    )

    return (
        EARTH_RADIUS_KM
        *
        angle
    )


# ==========================================================
# KM TO CHORD DISTANCE
# ==========================================================

def km_to_chord(
    distance_km
):

    """
    Convert km to unit-sphere chord distance.
    """

    angle = (
        distance_km
        /
        EARTH_RADIUS_KM
    )

    return (
        2.0
        *
        np.sin(
            angle
            /
            2.0
        )
    )


# ==========================================================
# CREATE DIRECTORY
# ==========================================================

os.makedirs(
    PROCESSED_DIR,
    exist_ok=True
)


# ==========================================================
# 1. CHECK FEATURE DATASET
# ==========================================================

print()
print("=" * 70)
print("1. CHECKING FEATURE DATASET")
print("=" * 70)

print(
    "Expected:"
)

print(
    FEATURE_FILE
)

if not os.path.isfile(
    FEATURE_FILE
):

    stop_pipeline(
        "FEATURE_DATASET_MISSING",
        "Feature dataset does not exist."
    )

print(
    "Feature dataset found."
)


# ==========================================================
# 2. CHECK OBIS REFERENCE DATASET
# ==========================================================

print()
print("=" * 70)
print("2. CHECKING OBIS REFERENCE DATASET")
print("=" * 70)

print(
    "Expected:"
)

print(
    REFERENCE_FILE
)

if not os.path.isfile(
    REFERENCE_FILE
):

    stop_pipeline(
        "REFERENCE_DATASET_MISSING",
        "OBIS reference dataset does not exist."
    )

print(
    "OBIS reference dataset found."
)


# ==========================================================
# 3. LOAD FEATURE DATASET
# ==========================================================

print()
print("=" * 70)
print("3. LOADING FEATURE DATASET")
print("=" * 70)

try:

    features = pd.read_csv(
        FEATURE_FILE
    )

except Exception as error:

    stop_pipeline(
        "FEATURE_DATASET_READ_ERROR",
        f"Could not read feature dataset:\n{error}"
    )


print(
    "Feature rows:",
    f"{len(features):,}"
)

print(
    "Feature columns:",
    list(features.columns)
)


# ==========================================================
# CHECK FEATURE COLUMNS
# ==========================================================

missing_features = [
    column
    for column in FEATURE_COLUMNS
    if column not in features.columns
]

if missing_features:

    stop_pipeline(
        "FEATURE_COLUMNS_MISSING",
        "Missing feature columns: "
        + str(missing_features)
    )


# ==========================================================
# 4. LOAD OBIS REFERENCE DATASET
# ==========================================================

print()
print("=" * 70)
print("4. LOADING OBIS REFERENCE DATASET")
print("=" * 70)

try:

    reference = pd.read_csv(
        REFERENCE_FILE
    )

except Exception as error:

    stop_pipeline(
        "REFERENCE_DATASET_READ_ERROR",
        f"Could not read OBIS reference dataset:\n{error}"
    )


print(
    "OBIS rows:",
    f"{len(reference):,}"
)

print(
    "OBIS columns:",
    list(reference.columns)
)


# ==========================================================
# CHECK REFERENCE COLUMNS
# ==========================================================

missing_reference = [
    column
    for column in REFERENCE_COLUMNS
    if column not in reference.columns
]

if missing_reference:

    stop_pipeline(
        "REFERENCE_COLUMNS_MISSING",
        "Missing OBIS columns: "
        + str(missing_reference)
    )


# ==========================================================
# 5. CLEAN COORDINATES
# ==========================================================

print()
print("=" * 70)
print("5. CLEANING COORDINATES")
print("=" * 70)


for column in [
    "latitude",
    "longitude"
]:

    features[column] = pd.to_numeric(
        features[column],
        errors="coerce"
    )

    reference[column] = pd.to_numeric(
        reference[column],
        errors="coerce"
    )


before_feature_clean = len(
    features
)

features = features.dropna(
    subset=[
        "latitude",
        "longitude"
    ]
).copy()


before_reference_clean = len(
    reference
)

reference = reference.dropna(
    subset=[
        "latitude",
        "longitude"
    ]
).copy()


print(
    "Feature coordinate rows removed:",
    before_feature_clean - len(features)
)

print(
    "OBIS coordinate rows removed:",
    before_reference_clean - len(reference)
)


# ==========================================================
# VALID COORDINATE RANGES
# ==========================================================

feature_coordinate_mask = (
    features["latitude"].between(
        -90,
        90
    )
    &
    features["longitude"].between(
        -180,
        180
    )
)

reference_coordinate_mask = (
    reference["latitude"].between(
        -90,
        90
    )
    &
    reference["longitude"].between(
        -180,
        180
    )
)


features = features[
    feature_coordinate_mask
].copy()

reference = reference[
    reference_coordinate_mask
].copy()


# ==========================================================
# CLEAN FEATURE VALUES
# ==========================================================

for column in FEATURE_COLUMNS:

    features[column] = pd.to_numeric(
        features[column],
        errors="coerce"
    )


features = features.replace(
    [np.inf, -np.inf],
    np.nan
)


before_value_clean = len(
    features
)

features = features.dropna(
    subset=FEATURE_COLUMNS
).copy()


print(
    "Feature rows removed because of missing values:",
    before_value_clean - len(features)
)


# ==========================================================
# CLEAN OBIS LABELS
# ==========================================================

reference["bloom_label"] = pd.to_numeric(
    reference["bloom_label"],
    errors="coerce"
)


reference = reference.dropna(
    subset=[
        "bloom_label"
    ]
).copy()


reference["bloom_label"] = (
    reference["bloom_label"]
    .astype(int)
)


# ==========================================================
# KEEP POSITIVE OBIS RECORDS
# ==========================================================

reference = reference[
    reference["bloom_label"] == 1
].copy()


print()
print(
    "Verified OBIS Sargassum points:",
    f"{len(reference):,}"
)


if len(reference) == 0:

    stop_pipeline(
        "NO_POSITIVE_REFERENCE",
        "The OBIS reference dataset contains no "
        "bloom_label=1 records."
    )


# ==========================================================
# 6. REMOVE DUPLICATES
# ==========================================================

print()
print("=" * 70)
print("6. REMOVING DUPLICATE COORDINATES")
print("=" * 70)


features = features.drop_duplicates(
    subset=[
        "latitude",
        "longitude"
    ]
).reset_index(
    drop=True
)


reference = reference.drop_duplicates(
    subset=[
        "latitude",
        "longitude"
    ]
).reset_index(
    drop=True
)


print(
    "Unique feature coordinates:",
    f"{len(features):,}"
)

print(
    "Unique OBIS points:",
    f"{len(reference):,}"
)


if len(features) == 0:

    stop_pipeline(
        "NO_FEATURE_POINTS",
        "The satellite feature dataset contains no "
        "valid feature points."
    )


# ==========================================================
# 7. SPATIAL COVERAGE CHECK
# ==========================================================

print()
print("=" * 70)
print("7. SPATIAL COVERAGE CHECK")
print("=" * 70)


feature_min_lat = float(
    features["latitude"].min()
)

feature_max_lat = float(
    features["latitude"].max()
)

feature_min_lon = float(
    features["longitude"].min()
)

feature_max_lon = float(
    features["longitude"].max()
)


reference_min_lat = float(
    reference["latitude"].min()
)

reference_max_lat = float(
    reference["latitude"].max()
)

reference_min_lon = float(
    reference["longitude"].min()
)

reference_max_lon = float(
    reference["longitude"].max()
)


print()
print(
    "FEATURE/SATELLITE COVERAGE"
)

print(
    f"Latitude : "
    f"{feature_min_lat:.6f} "
    f"to "
    f"{feature_max_lat:.6f}"
)

print(
    f"Longitude: "
    f"{feature_min_lon:.6f} "
    f"to "
    f"{feature_max_lon:.6f}"
)


print()
print(
    "OBIS COVERAGE"
)

print(
    f"Latitude : "
    f"{reference_min_lat:.6f} "
    f"to "
    f"{reference_max_lat:.6f}"
)

print(
    f"Longitude: "
    f"{reference_min_lon:.6f} "
    f"to "
    f"{reference_max_lon:.6f}"
)


# ==========================================================
# 8. BUILD SPHERICAL FEATURE KD TREE
# ==========================================================

print()
print("=" * 70)
print("8. MATCHING OBIS TO SATELLITE FEATURES")
print("=" * 70)


feature_coordinates = features[
    [
        "latitude",
        "longitude"
    ]
].to_numpy(
    dtype=float
)


reference_coordinates = reference[
    [
        "latitude",
        "longitude"
    ]
].to_numpy(
    dtype=float
)


print()
print(
    "Matching method:"
)

print(
    "Great-circle distance on Earth"
)

print(
    "Positive matching radius:",
    f"{POSITIVE_MATCH_RADIUS_KM:.2f} km"
)


# ==========================================================
# CONVERT TO UNIT SPHERE
# ==========================================================

feature_xyz = latlon_to_unit_sphere(
    feature_coordinates[:, 0],
    feature_coordinates[:, 1]
)

reference_xyz = latlon_to_unit_sphere(
    reference_coordinates[:, 0],
    reference_coordinates[:, 1]
)


feature_tree = cKDTree(
    feature_xyz
)


# ==========================================================
# QUERY NEAREST FEATURE
# ==========================================================

distances_chord, indices = feature_tree.query(
    reference_xyz,
    k=1
)


distances_km = chord_to_km(
    distances_chord
)


matched_mask = (
    distances_km
    <= POSITIVE_MATCH_RADIUS_KM
)


matched_reference_count = int(
    np.sum(
        matched_mask
    )
)


unmatched_reference_count = (
    len(reference)
    -
    matched_reference_count
)


print()
print(
    "OBIS reference points:",
    len(reference)
)

print(
    "Matched OBIS points:",
    matched_reference_count
)

print(
    "Unmatched OBIS points:",
    unmatched_reference_count
)


if len(
    distances_km
) > 0:

    print(
        "Nearest OBIS-to-feature distance:",
        f"{distances_km.min():.3f} km"
    )

    print(
        "Maximum OBIS-to-feature distance:",
        f"{distances_km.max():.3f} km"
    )


if matched_reference_count > 0:

    print(
        "Maximum accepted match distance:",
        f"{distances_km[matched_mask].max():.3f} km"
    )


# ==========================================================
# DISTANCE DISTRIBUTION
# ==========================================================

if len(
    distances_km
) > 0:

    print()
    print(
        "OBIS nearest-feature distance statistics:"
    )

    print(
        "25th percentile:",
        f"{np.percentile(distances_km, 25):.3f} km"
    )

    print(
        "50th percentile:",
        f"{np.percentile(distances_km, 50):.3f} km"
    )

    print(
        "75th percentile:",
        f"{np.percentile(distances_km, 75):.3f} km"
    )

    print(
        "90th percentile:",
        f"{np.percentile(distances_km, 90):.3f} km"
    )

    print(
        "95th percentile:",
        f"{np.percentile(distances_km, 95):.3f} km"
    )


# ==========================================================
# 9. CRITICAL COVERAGE FAILURE
# ==========================================================

if matched_reference_count == 0:

    print()
    print("=" * 70)
    print("CRITICAL: ZERO OBIS/SATELLITE OVERLAP")
    print("=" * 70)

    print()
    print(
        "No verified OBIS Sargassum point is located "
        "within the configured satellite matching radius."
    )

    print()
    print(
        "This is a DATA COVERAGE problem."
    )

    print(
        "It is NOT an ML training problem."
    )

    print()
    print(
        "Current positive matching radius:",
        f"{POSITIVE_MATCH_RADIUS_KM:.2f} km"
    )

    print()
    print(
        "Recommended action:"
    )

    print(
        "Acquire satellite observations covering "
        "the OBIS Sargassum observations."
    )

    print()
    print(
        "DO NOT run train_model.py."
    )

    print()
    print(
        "SARGAWATCH_RESULT=LABEL_COVERAGE_MISSING"
    )

    sys.exit(2)


# ==========================================================
# 10. CREATE POSITIVE FEATURE POINTS
# ==========================================================

print()
print("=" * 70)
print("10. CREATING VERIFIED POSITIVE LABELS")
print("=" * 70)


# ==========================================================
# PREVENT MULTIPLE OBIS POINTS FROM USING SAME PIXEL
# ==========================================================

matched_pairs = []

used_feature_indices = set()


matched_reference_indices = np.where(
    matched_mask
)[0]


# Process closest OBIS observations first.
sorted_reference_indices = (
    matched_reference_indices[
        np.argsort(
            distances_km[
                matched_reference_indices
            ]
        )
    ]
)


for reference_index in (
    sorted_reference_indices
):

    feature_index = int(
        indices[
            reference_index
        ]
    )

    if feature_index not in used_feature_indices:

        used_feature_indices.add(
            feature_index
        )

        matched_pairs.append(
            (
                int(reference_index),
                feature_index
            )
        )


positive_feature_indices = sorted(
    used_feature_indices
)


print(
    "Matched OBIS observations:",
    f"{matched_reference_count:,}"
)

print(
    "Unique verified positive feature points:",
    f"{len(positive_feature_indices):,}"
)


if len(
    positive_feature_indices
) == 0:

    stop_pipeline(
        "NO_POSITIVE_FEATURES",
        "OBIS points matched, but no unique satellite "
        "feature point could be assigned a positive label."
    )


# ==========================================================
# 11. SELECT BACKGROUND TRAINING POINTS
# ==========================================================

print()
print("=" * 70)
print("11. SELECTING BACKGROUND TRAINING POINTS")
print("=" * 70)


print()
print(
    "Background points will be selected at least"
)

print(
    f"{NEGATIVE_EXCLUSION_RADIUS_KM:.1f} km "
    "from OBIS observations."
)

print(
    "These are training background samples,"
)

print(
    "not independently verified no-Sargassum observations."
)


# ==========================================================
# OBIS KD TREE
# ==========================================================

reference_tree = cKDTree(
    reference_xyz
)


# ==========================================================
# DISTANCE FROM FEATURES TO OBIS
# ==========================================================

feature_reference_chord, _ = (
    reference_tree.query(
        feature_xyz,
        k=1
    )
)


feature_reference_distance_km = (
    chord_to_km(
        feature_reference_chord
    )
)


negative_mask = (
    feature_reference_distance_km
    >= NEGATIVE_EXCLUSION_RADIUS_KM
)


# Never use positive feature points as background.

for positive_index in (
    positive_feature_indices
):

    negative_mask[
        positive_index
    ] = False


negative_candidate_indices = np.where(
    negative_mask
)[0]


print()
print(
    "Background candidates:",
    f"{len(negative_candidate_indices):,}"
)


if len(
    negative_candidate_indices
) == 0:

    stop_pipeline(
        "NO_BACKGROUND_POINTS",
        "No sufficiently distant background feature "
        "points are available."
    )


# ==========================================================
# 12. BALANCE DATASET
# ==========================================================

print()
print("=" * 70)
print("12. BALANCING TRAINING DATASET")
print("=" * 70)


positive_indices = np.array(
    positive_feature_indices,
    dtype=int
)


maximum_negative_count = (
    len(positive_indices)
    *
    NEGATIVE_TO_POSITIVE_RATIO
)


negative_count = min(
    len(negative_candidate_indices),
    maximum_negative_count
)


rng = np.random.default_rng(
    RANDOM_STATE
)


selected_negative_indices = rng.choice(
    negative_candidate_indices,
    size=int(
        negative_count
    ),
    replace=False
)


print(
    "Positive rows:",
    f"{len(positive_indices):,}"
)

print(
    "Background rows:",
    f"{len(selected_negative_indices):,}"
)


# ==========================================================
# 13. CREATE LABELED DATA
# ==========================================================

print()
print("=" * 70)
print("13. APPLYING BLOOM LABELS")
print("=" * 70)


positive_data = features.iloc[
    positive_indices
].copy()

positive_data[
    "bloom_label"
] = 1


negative_data = features.iloc[
    selected_negative_indices
].copy()

negative_data[
    "bloom_label"
] = 0


training = pd.concat(
    [
        positive_data,
        negative_data
    ],
    ignore_index=True
)


# ==========================================================
# 14. CLEAN TRAINING DATA
# ==========================================================

training = training.replace(
    [np.inf, -np.inf],
    np.nan
)


training = training.dropna(
    subset=[
        "latitude",
        "longitude",
        "chlorophyll",
        "chlorophyll_normalized",
        "Kd_490",
        "sst",
        "current_speed",
        "bloom_label"
    ]
).copy()


# ==========================================================
# 15. SHUFFLE
# ==========================================================

training = training.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(
    drop=True
)


# ==========================================================
# 16. FINAL LABEL VALIDATION
# ==========================================================

print()
print("=" * 70)
print("14. FINAL LABEL VALIDATION")
print("=" * 70)


label_counts = (
    training[
        "bloom_label"
    ]
    .value_counts()
    .sort_index()
)


print(
    label_counts
)


unique_labels = sorted(
    training[
        "bloom_label"
    ].unique()
)


if unique_labels != [
    0,
    1
]:

    stop_pipeline(
        "ONE_CLASS_ONLY",
        "Training dataset does not contain both "
        "class 0 and class 1."
    )


# ==========================================================
# 17. SAVE TRAINING DATASET
# ==========================================================

print()
print("=" * 70)
print("15. SAVING TRAINING DATASET")
print("=" * 70)


training = training[
    OUTPUT_COLUMNS
].copy()


try:

    training.to_csv(
        OUTPUT_FILE,
        index=False
    )

except Exception as error:

    stop_pipeline(
        "TRAINING_DATASET_SAVE_ERROR",
        f"Could not save training dataset:\n{error}"
    )


# ==========================================================
# 18. FINAL STATISTICS
# ==========================================================

total_rows = len(
    training
)

bloom_rows = int(
    (
        training[
            "bloom_label"
        ]
        == 1
    ).sum()
)

background_rows = int(
    (
        training[
            "bloom_label"
        ]
        == 0
    ).sum()
)


bloom_percentage = (
    bloom_rows
    /
    total_rows
    *
    100
    if total_rows > 0
    else 0
)


print()
print("=" * 70)
print("SARGAWATCH STEP 10 COMPLETE")
print("=" * 70)


print()
print(
    "Total training rows:",
    f"{total_rows:,}"
)

print(
    "Verified bloom rows:",
    f"{bloom_rows:,}"
)

print(
    "Background rows:",
    f"{background_rows:,}"
)

print(
    "Bloom percentage:",
    f"{bloom_percentage:.2f}%"
)


print()
print(
    "Positive matching radius:",
    f"{POSITIVE_MATCH_RADIUS_KM:.2f} km"
)

print(
    "Background exclusion radius:",
    f"{NEGATIVE_EXCLUSION_RADIUS_KM:.2f} km"
)


print()
print(
    "Output:"
)

print(
    OUTPUT_FILE
)


print()
print(
    "Label distribution:"
)

print(
    training[
        "bloom_label"
    ]
    .value_counts()
    .sort_index()
)


print()
print(
    "SARGAWATCH_RESULT=LABELS_CREATED"
)

print("=" * 70)