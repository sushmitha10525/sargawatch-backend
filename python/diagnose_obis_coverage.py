import os
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


# ==========================================================
# SARGAWATCH STEP 11
# OBIS / SATELLITE COVERAGE DIAGNOSTIC
# ==========================================================

print("=" * 70)
print("SARGAWATCH STEP 11")
print("OBIS / SATELLITE COVERAGE DIAGNOSTIC")
print("=" * 70)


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
    "obis_coverage_diagnostic.csv"
)


# ==========================================================
# SETTINGS
# ==========================================================

MATCH_RADIUS_KM = 15.0


# ==========================================================
# HAVERSINE DISTANCE
# ==========================================================

def haversine_km(
    lat1,
    lon1,
    lat2,
    lon2
):
    """
    Calculate great-circle distance in kilometers.
    """

    earth_radius_km = 6371.0088

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)

    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2.0) ** 2
        +
        np.cos(lat1)
        *
        np.cos(lat2)
        *
        np.sin(dlon / 2.0) ** 2
    )

    a = np.clip(
        a,
        0.0,
        1.0
    )

    c = 2.0 * np.arcsin(
        np.sqrt(a)
    )

    return earth_radius_km * c


# ==========================================================
# CHECK FILES
# ==========================================================

print()
print("=" * 70)
print("1. CHECKING INPUT FILES")
print("=" * 70)

print()
print("Feature dataset:")
print(FEATURE_FILE)

if not os.path.isfile(
    FEATURE_FILE
):
    print()
    print("❌ Feature dataset not found.")
    print(
        "SARGAWATCH_RESULT=FEATURE_DATASET_MISSING"
    )
    sys.exit(1)

print("✅ Found")


print()
print("OBIS reference dataset:")
print(REFERENCE_FILE)

if not os.path.isfile(
    REFERENCE_FILE
):
    print()
    print("❌ OBIS reference dataset not found.")
    print(
        "SARGAWATCH_RESULT=REFERENCE_DATASET_MISSING"
    )
    sys.exit(1)

print("✅ Found")


# ==========================================================
# LOAD FEATURE DATASET
# ==========================================================

print()
print("=" * 70)
print("2. LOADING SATELLITE FEATURES")
print("=" * 70)

features = pd.read_csv(
    FEATURE_FILE,
    usecols=[
        "latitude",
        "longitude"
    ]
)

features["latitude"] = pd.to_numeric(
    features["latitude"],
    errors="coerce"
)

features["longitude"] = pd.to_numeric(
    features["longitude"],
    errors="coerce"
)

features = features.dropna(
    subset=[
        "latitude",
        "longitude"
    ]
)

features = features.drop_duplicates(
    subset=[
        "latitude",
        "longitude"
    ]
).reset_index(
    drop=True
)


print(
    "Satellite feature points:",
    f"{len(features):,}"
)


# ==========================================================
# LOAD OBIS
# ==========================================================

print()
print("=" * 70)
print("3. LOADING OBIS REFERENCE POINTS")
print("=" * 70)

reference = pd.read_csv(
    REFERENCE_FILE
)

required_columns = [
    "latitude",
    "longitude",
    "bloom_label"
]

missing = [
    column
    for column in required_columns
    if column not in reference.columns
]

if missing:

    print()
    print(
        "❌ Missing columns:",
        missing
    )

    print(
        "SARGAWATCH_RESULT=REFERENCE_COLUMNS_MISSING"
    )

    sys.exit(1)


reference["latitude"] = pd.to_numeric(
    reference["latitude"],
    errors="coerce"
)

reference["longitude"] = pd.to_numeric(
    reference["longitude"],
    errors="coerce"
)

reference["bloom_label"] = pd.to_numeric(
    reference["bloom_label"],
    errors="coerce"
)

reference = reference.dropna(
    subset=[
        "latitude",
        "longitude",
        "bloom_label"
    ]
).copy()

reference["bloom_label"] = (
    reference["bloom_label"]
    .astype(int)
)

reference = reference[
    reference["bloom_label"] == 1
].copy()

reference = reference.drop_duplicates(
    subset=[
        "latitude",
        "longitude"
    ]
).reset_index(
    drop=True
)


print(
    "OBIS positive points:",
    f"{len(reference):,}"
)


# ==========================================================
# SATELLITE COVERAGE
# ==========================================================

print()
print("=" * 70)
print("4. SATELLITE COVERAGE")
print("=" * 70)

feature_min_lat = features[
    "latitude"
].min()

feature_max_lat = features[
    "latitude"
].max()

feature_min_lon = features[
    "longitude"
].min()

feature_max_lon = features[
    "longitude"
].max()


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


# ==========================================================
# OBIS COVERAGE
# ==========================================================

print()
print("=" * 70)
print("5. OBIS COVERAGE")
print("=" * 70)

reference_min_lat = reference[
    "latitude"
].min()

reference_max_lat = reference[
    "latitude"
].max()

reference_min_lon = reference[
    "longitude"
].min()

reference_max_lon = reference[
    "longitude"
].max()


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
# BUILD KD TREE
# ==========================================================

print()
print("=" * 70)
print("6. CALCULATING NEAREST SATELLITE POINTS")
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


feature_tree = cKDTree(
    feature_coordinates
)


# ==========================================================
# FIRST FIND NEAREST FEATURE IN DEGREE SPACE
# ==========================================================

degree_distances, nearest_indices = (
    feature_tree.query(
        reference_coordinates,
        k=1
    )
)


# ==========================================================
# CALCULATE TRUE GREAT-CIRCLE DISTANCE
# ==========================================================

nearest_latitudes = features.iloc[
    nearest_indices
]["latitude"].to_numpy()

nearest_longitudes = features.iloc[
    nearest_indices
]["longitude"].to_numpy()


true_distances_km = haversine_km(
    reference["latitude"].to_numpy(),
    reference["longitude"].to_numpy(),
    nearest_latitudes,
    nearest_longitudes
)


# ==========================================================
# DETERMINE MATCH STATUS
# ==========================================================

matched = (
    true_distances_km
    <= MATCH_RADIUS_KM
)


# ==========================================================
# CHECK SIMPLE BOUNDING-BOX COVERAGE
# ==========================================================

inside_latitude = (
    (reference["latitude"] >= feature_min_lat)
    &
    (reference["latitude"] <= feature_max_lat)
)

inside_longitude = (
    (reference["longitude"] >= feature_min_lon)
    &
    (reference["longitude"] <= feature_max_lon)
)

inside_feature_bounds = (
    inside_latitude
    &
    inside_longitude
)


# ==========================================================
# CREATE DIAGNOSTIC DATAFRAME
# ==========================================================

diagnostic = reference.copy()

diagnostic[
    "nearest_feature_latitude"
] = nearest_latitudes

diagnostic[
    "nearest_feature_longitude"
] = nearest_longitudes

diagnostic[
    "nearest_distance_km"
] = true_distances_km

diagnostic[
    "inside_feature_latitude_range"
] = inside_latitude

diagnostic[
    "inside_feature_longitude_range"
] = inside_longitude

diagnostic[
    "inside_feature_bounds"
] = inside_feature_bounds

diagnostic[
    "matched_within_15km"
] = matched


diagnostic = diagnostic.sort_values(
    "nearest_distance_km"
).reset_index(
    drop=True
)


# ==========================================================
# PRINT RESULTS
# ==========================================================

print()
print("=" * 70)
print("7. OBIS MATCH RESULTS")
print("=" * 70)

matched_count = int(
    matched.sum()
)

unmatched_count = (
    len(reference)
    -
    matched_count
)


print()
print(
    "Total OBIS points:",
    f"{len(reference):,}"
)

print(
    "Matched within 15 km:",
    f"{matched_count:,}"
)

print(
    "Unmatched:",
    f"{unmatched_count:,}"
)


# ==========================================================
# DISTANCE STATISTICS
# ==========================================================

print()
print("=" * 70)
print("8. DISTANCE STATISTICS")
print("=" * 70)

if len(true_distances_km) > 0:

    print(
        "Minimum:",
        f"{np.min(true_distances_km):.3f} km"
    )

    print(
        "25th percentile:",
        f"{np.percentile(true_distances_km, 25):.3f} km"
    )

    print(
        "Median:",
        f"{np.percentile(true_distances_km, 50):.3f} km"
    )

    print(
        "75th percentile:",
        f"{np.percentile(true_distances_km, 75):.3f} km"
    )

    print(
        "90th percentile:",
        f"{np.percentile(true_distances_km, 90):.3f} km"
    )

    print(
        "95th percentile:",
        f"{np.percentile(true_distances_km, 95):.3f} km"
    )

    print(
        "Maximum:",
        f"{np.max(true_distances_km):.3f} km"
    )


# ==========================================================
# BOUNDING BOX ANALYSIS
# ==========================================================

print()
print("=" * 70)
print("9. BOUNDING-BOX ANALYSIS")
print("=" * 70)

inside_count = int(
    inside_feature_bounds.sum()
)

outside_count = (
    len(reference)
    -
    inside_count
)

print(
    "OBIS points inside satellite bounding box:",
    f"{inside_count:,}"
)

print(
    "OBIS points outside satellite bounding box:",
    f"{outside_count:,}"
)


# ==========================================================
# SHOW UNMATCHED POINTS
# ==========================================================

print()
print("=" * 70)
print("10. UNMATCHED OBIS POINTS")
print("=" * 70)

unmatched_df = diagnostic[
    ~diagnostic[
        "matched_within_15km"
    ]
].copy()


if len(unmatched_df) > 0:

    display_columns = [
        "latitude",
        "longitude",
        "nearest_feature_latitude",
        "nearest_feature_longitude",
        "nearest_distance_km",
        "inside_feature_bounds"
    ]

    print(
        unmatched_df[
            display_columns
        ].to_string(
            index=False
        )
    )

else:

    print(
        "All OBIS points matched."
    )


# ==========================================================
# SAVE CSV
# ==========================================================

print()
print("=" * 70)
print("11. SAVING DIAGNOSTIC FILE")
print("=" * 70)

diagnostic.to_csv(
    OUTPUT_FILE,
    index=False
)

print()
print(
    "Saved:"
)

print(
    OUTPUT_FILE
)


# ==========================================================
# FINAL STATUS
# ==========================================================

print()
print("=" * 70)
print("STEP 11 COMPLETE")
print("=" * 70)

print()
print(
    "Matched:",
    f"{matched_count:,}"
)

print(
    "Unmatched:",
    f"{unmatched_count:,}"
)

print()
print(
    "Diagnostic CSV:"
)

print(
    OUTPUT_FILE
)

print()
print(
    "SARGAWATCH_RESULT=OBIS_COVERAGE_DIAGNOSTIC_COMPLETE"
)

print("=" * 70)