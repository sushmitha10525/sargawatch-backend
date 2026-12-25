"""
======================================================================
SARGAWATCH STEP 29
REAL ENVIRONMENTAL SPATIAL COVERAGE INVESTIGATION
======================================================================

PURPOSE
-------
Investigate whether REAL environmental observations exist near the
75 VERIFIED Sargassum targets.

IMPORTANT:
This step is INVESTIGATION ONLY.

It does NOT:
    - create labels
    - create negative labels
    - modify labels
    - recover environmental values
    - overwrite Step 28 values
    - perform interpolation
    - perform imputation
    - perform nearest-neighbour recovery
    - create synthetic values
    - modify Step 27
    - modify Step 28

The purpose is to determine whether missing environmental features
are missing because the target coordinates do not exactly coincide
with the environmental source grid.

This step reports the nearest REAL source observation only as an
INVESTIGATION RESULT.

The nearest observation is NOT inserted into the target dataset.

======================================================================
INPUT
----------------------------------------------------------------------

processed_data/
    step28_environmental_feature_recovery.csv

REAL ENVIRONMENTAL SOURCES
----------------------------------------------------------------------

processed_data/
    sargawatch_grid_chlorophyll.csv
    sargawatch_grid_sst.csv
    sargawatch_grid_currents.csv
    sargawatch_grid_turbidity.csv

======================================================================
OUTPUT
----------------------------------------------------------------------

processed_data/
    step29_environmental_coverage_investigation.csv

processed_data/
    step29_environmental_coverage_summary.csv

======================================================================
SCIENTIFIC SAFETY
----------------------------------------------------------------------

Existing labels:
    PRESERVED

New labels:
    NONE

Environmental values:
    NOT RECOVERED

Nearest observations:
    REPORT ONLY

Interpolation:
    NONE

Imputation:
    NONE

Synthetic values:
    NONE

Random values:
    NONE

Missing -> zero:
    NONE

Step 28:
    NOT MODIFIED

======================================================================
"""

from pathlib import Path
import sys
import math
import pandas as pd
import numpy as np


# =====================================================================
# PATH CONFIGURATION
# =====================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"


# ---------------------------------------------------------------------
# INPUT
# ---------------------------------------------------------------------

STEP28_FILE = (
    PROCESSED_DIR /
    "step28_environmental_feature_recovery.csv"
)


# ---------------------------------------------------------------------
# OUTPUTS
# ---------------------------------------------------------------------

INVESTIGATION_FILE = (
    PROCESSED_DIR /
    "step29_environmental_coverage_investigation.csv"
)

SUMMARY_FILE = (
    PROCESSED_DIR /
    "step29_environmental_coverage_summary.csv"
)


# =====================================================================
# REAL SOURCE FILES
# =====================================================================

SOURCE_FILES = {

    "chlorophyll":
        PROCESSED_DIR /
        "sargawatch_grid_chlorophyll.csv",

    "sst":
        PROCESSED_DIR /
        "sargawatch_grid_sst.csv",

    "current_speed":
        PROCESSED_DIR /
        "sargawatch_grid_currents.csv",

    "Kd_490":
        PROCESSED_DIR /
        "sargawatch_grid_turbidity.csv",
}


# =====================================================================
# COLUMN ALIASES
# =====================================================================

LAT_ALIASES = [
    "latitude",
    "lat",
]

LON_ALIASES = [
    "longitude",
    "lon",
    "lng",
]


FEATURE_ALIASES = {

    "chlorophyll": [
        "chlorophyll",
        "chlorophyll_a",
        "chlor_a",
        "chl",
        "chl_a",
    ],

    "sst": [
        "sst",
        "sea_surface_temperature",
        "temperature",
        "sst_c",
    ],

    "current_speed": [
        "current_speed",
        "speed",
        "current_magnitude",
        "ocean_current_speed",
    ],

    "Kd_490": [
        "Kd_490",
        "kd_490",
        "kd490",
        "turbidity",
    ],
}


# =====================================================================
# REQUIRED FEATURES
# =====================================================================

FEATURES = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
]


# =====================================================================
# FUNCTIONS
# =====================================================================

def find_column(df, aliases):
    """
    Find a dataframe column using case-insensitive aliases.
    """

    normalized = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for alias in aliases:

        key = alias.strip().lower()

        if key in normalized:
            return normalized[key]

    return None


# ---------------------------------------------------------------------

def get_coordinates(df):
    """
    Return latitude and longitude column names.
    """

    lat_col = find_column(
        df,
        LAT_ALIASES
    )

    lon_col = find_column(
        df,
        LON_ALIASES
    )

    return lat_col, lon_col


# ---------------------------------------------------------------------

def haversine_distance_km(
    lat1,
    lon1,
    lat2,
    lon2
):
    """
    Calculate great-circle distance between two coordinates.

    Used ONLY for reporting spatial distance.

    It does NOT assign environmental values.
    """

    try:

        lat1 = float(lat1)
        lon1 = float(lon1)
        lat2 = float(lat2)
        lon2 = float(lon2)

    except Exception:

        return np.nan

    radius_km = 6371.0088

    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)

    delta_lat = math.radians(
        lat2 - lat1
    )

    delta_lon = math.radians(
        lon2 - lon1
    )

    a = (
        math.sin(delta_lat / 2) ** 2
        +
        math.cos(lat1_rad)
        *
        math.cos(lat2_rad)
        *
        math.sin(delta_lon / 2) ** 2
    )

    a = min(
        1.0,
        max(0.0, a)
    )

    c = 2 * math.asin(
        math.sqrt(a)
    )

    return radius_km * c


# ---------------------------------------------------------------------

def load_real_source(feature):
    """
    Load one real environmental source.

    Only valid coordinate/value rows are retained.

    No environmental value is created.
    """

    path = SOURCE_FILES[feature]

    print()
    print("-" * 70)
    print(f"LOADING REAL SOURCE: {feature}")
    print("-" * 70)

    print(
        f"File: {path.name}"
    )

    if not path.exists():

        print(
            "[WARNING] Source file does not exist."
        )

        return None

    try:

        df = pd.read_csv(
            path
        )

    except Exception as exc:

        print(
            f"[WARNING] Could not read source: {exc}"
        )

        return None

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Columns: {df.columns.tolist()}"
    )

    lat_col, lon_col = get_coordinates(
        df
    )

    if lat_col is None or lon_col is None:

        print(
            "[WARNING] Coordinate columns not found."
        )

        return None

    value_col = find_column(
        df,
        FEATURE_ALIASES[feature]
    )

    if value_col is None:

        print(
            "[WARNING] Environmental value column not found."
        )

        return None

    print(
        f"Latitude column : {lat_col}"
    )

    print(
        f"Longitude column: {lon_col}"
    )

    print(
        f"Value column    : {value_col}"
    )

    result = pd.DataFrame()

    result["latitude"] = pd.to_numeric(
        df[lat_col],
        errors="coerce"
    )

    result["longitude"] = pd.to_numeric(
        df[lon_col],
        errors="coerce"
    )

    result["value"] = pd.to_numeric(
        df[value_col],
        errors="coerce"
    )

    original_rows = len(result)

    result = result.dropna(
        subset=[
            "latitude",
            "longitude",
            "value",
        ]
    )

    removed_rows = (
        original_rows -
        len(result)
    )

    # -------------------------------------------------------------
    # VALID GEOGRAPHIC RANGE CHECK
    # -------------------------------------------------------------

    result = result[
        (result["latitude"] >= -90)
        &
        (result["latitude"] <= 90)
        &
        (result["longitude"] >= -180)
        &
        (result["longitude"] <= 180)
    ].copy()

    if len(result) == 0:

        print(
            "[WARNING] No valid real observations."
        )

        return None

    duplicate_rows = int(
        result.duplicated(
            subset=[
                "latitude",
                "longitude",
            ]
        ).sum()
    )

    result = result.drop_duplicates(
        subset=[
            "latitude",
            "longitude",
        ],
        keep="first"
    ).copy()

    print(
        f"Valid real observations: {len(result):,}"
    )

    print(
        f"Invalid/missing rows removed: {removed_rows:,}"
    )

    print(
        f"Duplicate source rows at same coordinate: "
        f"{duplicate_rows:,}"
    )

    print(
        f"Unique coordinate observations: {len(result):,}"
    )

    return result


# ---------------------------------------------------------------------

def prepare_source_arrays(source_df):
    """
    Convert source coordinates into NumPy arrays.

    This is used only to calculate distances.
    """

    return (
        source_df["latitude"].to_numpy(
            dtype=float
        ),
        source_df["longitude"].to_numpy(
            dtype=float
        ),
        source_df["value"].to_numpy(
            dtype=float
        ),
    )


# ---------------------------------------------------------------------

def find_nearest_real_observation(
    target_lat,
    target_lon,
    source_lat,
    source_lon,
    source_value
):
    """
    Find the nearest REAL source observation.

    IMPORTANT:
    The returned value is REPORT ONLY.

    It is NEVER inserted into Step 28 data.
    """

    if (
        pd.isna(target_lat)
        or
        pd.isna(target_lon)
    ):

        return (
            np.nan,
            np.nan,
            np.nan,
            np.nan,
        )

    try:

        target_lat = float(
            target_lat
        )

        target_lon = float(
            target_lon
        )

    except Exception:

        return (
            np.nan,
            np.nan,
            np.nan,
            np.nan,
        )

    if len(source_lat) == 0:

        return (
            np.nan,
            np.nan,
            np.nan,
            np.nan,
        )

    # -------------------------------------------------------------
    # Equirectangular approximation for candidate search.
    #
    # This is used ONLY to identify the nearest source observation.
    # The actual reported distance is calculated using Haversine.
    # -------------------------------------------------------------

    lat_scale = math.cos(
        math.radians(
            target_lat
        )
    )

    delta_lat = (
        source_lat -
        target_lat
    )

    delta_lon = (
        source_lon -
        target_lon
    )

    distance_squared = (
        delta_lat ** 2
        +
        (
            delta_lon *
            lat_scale
        ) ** 2
    )

    nearest_index = int(
        np.argmin(
            distance_squared
        )
    )

    nearest_lat = (
        source_lat[
            nearest_index
        ]
    )

    nearest_lon = (
        source_lon[
            nearest_index
        ]
    )

    nearest_value = (
        source_value[
            nearest_index
        ]
    )

    distance_km = haversine_distance_km(
        target_lat,
        target_lon,
        nearest_lat,
        nearest_lon
    )

    return (
        nearest_lat,
        nearest_lon,
        nearest_value,
        distance_km,
    )


# =====================================================================
# MAIN
# =====================================================================

def main():

    print("=" * 70)
    print("SARGAWATCH STEP 29")
    print("REAL ENVIRONMENTAL SPATIAL COVERAGE INVESTIGATION")
    print("=" * 70)

    print()
    print("Scientific safety mode:")
    print("  Investigation only")
    print("  Existing labels preserved")
    print("  No labels created")
    print("  No negative labels created")
    print("  No environmental values recovered")
    print("  No interpolation")
    print("  No imputation")
    print("  No synthetic values")
    print("  No random values")
    print("  No missing-to-zero conversion")
    print("  Step 28 will NOT be modified")
    print("  Nearest real observations are REPORT ONLY")

    # =================================================================
    # 1. CHECK INPUT
    # =================================================================

    print()
    print("1. CHECKING STEP 28 INPUT")
    print("-" * 70)

    if not STEP28_FILE.exists():

        print(
            f"[ERROR] Step 28 file not found:\n"
            f"{STEP28_FILE}"
        )

        return 1

    print(
        f"[FOUND] {STEP28_FILE}"
    )

    # =================================================================
    # 2. LOAD STEP 28
    # =================================================================

    print()
    print("2. LOADING STEP 28 DATA")
    print("-" * 70)

    try:

        targets = pd.read_csv(
            STEP28_FILE
        )

    except Exception as exc:

        print(
            f"[ERROR] Could not read Step 28: {exc}"
        )

        return 1

    original_targets = targets.copy(
        deep=True
    )

    print(
        f"Rows loaded   : {len(targets):,}"
    )

    print(
        f"Columns loaded: {len(targets.columns)}"
    )

    # =================================================================
    # 3. TARGET COUNT
    # =================================================================

    print()
    print("3. TARGET COUNT CHECK")
    print("-" * 70)

    if len(targets) != 75:

        print(
            f"[ERROR] Expected 75 targets, "
            f"found {len(targets)}."
        )

        return 1

    print(
        "PASS: Exactly 75 targets found."
    )

    # =================================================================
    # 4. COORDINATE CHECK
    # =================================================================

    print()
    print("4. LOCATION COLUMN CHECK")
    print("-" * 70)

    target_lat_col, target_lon_col = (
        get_coordinates(targets)
    )

    if (
        target_lat_col is None
        or
        target_lon_col is None
    ):

        print(
            "[ERROR] Target latitude/longitude columns not found."
        )

        return 1

    print(
        f"Latitude column : {target_lat_col}"
    )

    print(
        f"Longitude column: {target_lon_col}"
    )

    # =================================================================
    # 5. TARGET FEATURE CHECK
    # =================================================================

    print()
    print("5. TARGET ENVIRONMENTAL FEATURE CHECK")
    print("-" * 70)

    target_feature_columns = {}

    for feature in FEATURES:

        column = find_column(
            targets,
            FEATURE_ALIASES[feature]
        )

        if column is None:

            print(
                f"[ERROR] Missing target feature column: "
                f"{feature}"
            )

            return 1

        target_feature_columns[
            feature
        ] = column

        print(
            f"{feature:<20}: {column}"
        )

    # =================================================================
    # 6. BUILD REAL SOURCE DATA
    # =================================================================

    print()
    print("6. LOADING REAL ENVIRONMENTAL SOURCES")
    print("-" * 70)

    source_arrays = {}

    for feature in FEATURES:

        source_df = load_real_source(
            feature
        )

        if source_df is None:

            print(
                f"[WARNING] No usable source for {feature}."
            )

            source_arrays[feature] = (
                np.array([], dtype=float),
                np.array([], dtype=float),
                np.array([], dtype=float),
            )

        else:

            source_arrays[feature] = (
                prepare_source_arrays(
                    source_df
                )
            )

    # =================================================================
    # 7. COVERAGE INVESTIGATION
    # =================================================================

    print()
    print("7. INVESTIGATING REAL SPATIAL COVERAGE")
    print("-" * 70)

    investigation_rows = []

    summary_rows = []

    for feature in FEATURES:

        target_column = (
            target_feature_columns[
                feature
            ]
        )

        (
            source_lat,
            source_lon,
            source_value,
        ) = source_arrays[
            feature
        ]

        missing_targets = targets[
            targets[target_column].isna()
        ]

        total_missing = len(
            missing_targets
        )

        exact_matches = 0

        nearby_real_observations = 0

        no_source = 0

        invalid_targets = 0

        distances = []

        for _, target in missing_targets.iterrows():

            target_id = None

            # ---------------------------------------------------------
            # TARGET ID
            # ---------------------------------------------------------

            for possible_id in [
                "target_id",
                "id",
                "target",
            ]:

                if possible_id in targets.columns:

                    target_id = target[
                        possible_id
                    ]

                    break

            # ---------------------------------------------------------
            # COORDINATES
            # ---------------------------------------------------------

            target_lat = pd.to_numeric(
                target[target_lat_col],
                errors="coerce"
            )

            target_lon = pd.to_numeric(
                target[target_lon_col],
                errors="coerce"
            )

            if (
                pd.isna(target_lat)
                or
                pd.isna(target_lon)
                or
                target_lat < -90
                or
                target_lat > 90
                or
                target_lon < -180
                or
                target_lon > 180
            ):

                invalid_targets += 1

                investigation_rows.append({

                    "target_id":
                        target_id,

                    "latitude":
                        target_lat,

                    "longitude":
                        target_lon,

                    "feature":
                        feature,

                    "current_value":
                        np.nan,

                    "currently_missing":
                        True,

                    "real_source_observation_exists":
                        False,

                    "nearest_real_latitude":
                        np.nan,

                    "nearest_real_longitude":
                        np.nan,

                    "nearest_real_value":
                        np.nan,

                    "nearest_distance_km":
                        np.nan,

                    "exact_coordinate_match":
                        False,

                    "within_1km":
                        False,

                    "within_5km":
                        False,

                    "within_10km":
                        False,

                    "within_25km":
                        False,

                    "source_file":
                        SOURCE_FILES[
                            feature
                        ].name,

                    "investigation_only":
                        True,

                    "value_assigned":
                        False,

                })

                continue

            # ---------------------------------------------------------
            # NO SOURCE
            # ---------------------------------------------------------

            if len(source_lat) == 0:

                no_source += 1

                investigation_rows.append({

                    "target_id":
                        target_id,

                    "latitude":
                        target_lat,

                    "longitude":
                        target_lon,

                    "feature":
                        feature,

                    "current_value":
                        np.nan,

                    "currently_missing":
                        True,

                    "real_source_observation_exists":
                        False,

                    "nearest_real_latitude":
                        np.nan,

                    "nearest_real_longitude":
                        np.nan,

                    "nearest_real_value":
                        np.nan,

                    "nearest_distance_km":
                        np.nan,

                    "exact_coordinate_match":
                        False,

                    "within_1km":
                        False,

                    "within_5km":
                        False,

                    "within_10km":
                        False,

                    "within_25km":
                        False,

                    "source_file":
                        SOURCE_FILES[
                            feature
                        ].name,

                    "investigation_only":
                        True,

                    "value_assigned":
                        False,

                })

                continue

            # ---------------------------------------------------------
            # FIND NEAREST REAL OBSERVATION
            # ---------------------------------------------------------

            (
                nearest_lat,
                nearest_lon,
                nearest_value,
                distance_km,
            ) = find_nearest_real_observation(

                target_lat,
                target_lon,

                source_lat,
                source_lon,

                source_value,
            )

            if pd.isna(
                distance_km
            ):

                no_source += 1

            else:

                distances.append(
                    distance_km
                )

                if distance_km == 0:

                    exact_matches += 1

                if distance_km <= 1:

                    nearby_real_observations += 1

            investigation_rows.append({

                "target_id":
                    target_id,

                "latitude":
                    target_lat,

                "longitude":
                    target_lon,

                "feature":
                    feature,

                "current_value":
                    np.nan,

                "currently_missing":
                    True,

                "real_source_observation_exists":
                    not pd.isna(
                        distance_km
                    ),

                "nearest_real_latitude":
                    nearest_lat,

                "nearest_real_longitude":
                    nearest_lon,

                "nearest_real_value":
                    nearest_value,

                "nearest_distance_km":
                    distance_km,

                "exact_coordinate_match":
                    (
                        distance_km == 0
                        if not pd.isna(
                            distance_km
                        )
                        else False
                    ),

                "within_1km":
                    (
                        distance_km <= 1
                        if not pd.isna(
                            distance_km
                        )
                        else False
                    ),

                "within_5km":
                    (
                        distance_km <= 5
                        if not pd.isna(
                            distance_km
                        )
                        else False
                    ),

                "within_10km":
                    (
                        distance_km <= 10
                        if not pd.isna(
                            distance_km
                        )
                        else False
                    ),

                "within_25km":
                    (
                        distance_km <= 25
                        if not pd.isna(
                            distance_km
                        )
                        else False
                    ),

                "source_file":
                    SOURCE_FILES[
                        feature
                    ].name,

                "investigation_only":
                    True,

                "value_assigned":
                    False,

            })

        # -------------------------------------------------------------
        # SUMMARY
        # -------------------------------------------------------------

        if distances:

            minimum_distance = min(
                distances
            )

            maximum_distance = max(
                distances
            )

            mean_distance = float(
                np.mean(
                    distances
                )
            )

            median_distance = float(
                np.median(
                    distances
                )
            )

        else:

            minimum_distance = np.nan
            maximum_distance = np.nan
            mean_distance = np.nan
            median_distance = np.nan

        summary_rows.append({

            "feature":
                feature,

            "source_file":
                SOURCE_FILES[
                    feature
                ].name,

            "missing_targets":
                total_missing,

            "exact_coordinate_matches":
                exact_matches,

            "nearest_within_1km":
                sum(
                    d <= 1
                    for d in distances
                ),

            "nearest_within_5km":
                sum(
                    d <= 5
                    for d in distances
                ),

            "nearest_within_10km":
                sum(
                    d <= 10
                    for d in distances
                ),

            "nearest_within_25km":
                sum(
                    d <= 25
                    for d in distances
                ),

            "targets_with_any_real_source":
                len(distances),

            "targets_without_real_source":
                no_source,

            "invalid_target_coordinates":
                invalid_targets,

            "minimum_distance_km":
                minimum_distance,

            "maximum_distance_km":
                maximum_distance,

            "mean_distance_km":
                mean_distance,

            "median_distance_km":
                median_distance,

            "values_assigned":
                0,

            "investigation_only":
                True,

        })

        print()
        print(
            f"FEATURE: {feature}"
        )
        print("-" * 50)

        print(
            f"Missing targets                 : "
            f"{total_missing}"
        )

        print(
            f"Exact coordinate matches        : "
            f"{exact_matches}"
        )

        print(
            f"Real source within 1 km         : "
            f"{sum(d <= 1 for d in distances)}"
        )

        print(
            f"Real source within 5 km         : "
            f"{sum(d <= 5 for d in distances)}"
        )

        print(
            f"Real source within 10 km        : "
            f"{sum(d <= 10 for d in distances)}"
        )

        print(
            f"Real source within 25 km        : "
            f"{sum(d <= 25 for d in distances)}"
        )

        print(
            f"Any real source found           : "
            f"{len(distances)}"
        )

        print(
            f"No real source found             : "
            f"{no_source}"
        )

        if distances:

            print(
                f"Nearest distance (km)            : "
                f"{minimum_distance:.4f}"
            )

            print(
                f"Median nearest distance (km)    : "
                f"{median_distance:.4f}"
            )

    # =================================================================
    # 8. CREATE REPORT DATAFRAMES
    # =================================================================

    investigation_df = pd.DataFrame(
        investigation_rows
    )

    summary_df = pd.DataFrame(
        summary_rows
    )

    # =================================================================
    # 9. SAFETY CHECK
    # =================================================================

    print()
    print("9. SCIENTIFIC SAFETY CHECK")
    print("-" * 70)

    # -------------------------------------------------------------
    # Step 28 row count
    # -------------------------------------------------------------

    if len(targets) != len(
        original_targets
    ):

        print(
            "[ERROR] Target row count changed internally."
        )

        return 1

    print(
        "[PASS] Target row count remains 75."
    )

    # -------------------------------------------------------------
    # Coordinates
    # -------------------------------------------------------------

    if not targets[
        target_lat_col
    ].equals(
        original_targets[
            target_lat_col
        ]
    ):

        print(
            "[ERROR] Latitude changed."
        )

        return 1

    if not targets[
        target_lon_col
    ].equals(
        original_targets[
            target_lon_col
        ]
    ):

        print(
            "[ERROR] Longitude changed."
        )

        return 1

    print(
        "[PASS] Target coordinates unchanged."
    )

    # -------------------------------------------------------------
    # Labels
    # -------------------------------------------------------------

    label_candidates = [
        "sargassum_label",
        "label",
        "target",
        "class",
        "presence",
        "presence_label",
        "bloom_label",
    ]

    label_col = find_column(
        targets,
        label_candidates
    )

    if label_col is not None:

        if not targets[
            label_col
        ].equals(
            original_targets[
                label_col
            ]
        ):

            print(
                "[ERROR] Labels changed."
            )

            return 1

        print(
            f"[PASS] Labels preserved: {label_col}"
        )

    else:

        print(
            "[WARNING] Label column not found."
        )

    # =================================================================
    # 10. VERIFY NO VALUES WERE ASSIGNED
    # =================================================================

    print()
    print("10. VALUE ASSIGNMENT CHECK")
    print("-" * 70)

    assigned_count = int(
        investigation_df[
            "value_assigned"
        ].sum()
    )

    if assigned_count != 0:

        print(
            "[ERROR] Step 29 assigned environmental values."
        )

        return 1

    print(
        "[PASS] No environmental values were assigned."
    )

    # =================================================================
    # 11. VERIFY INVESTIGATION ONLY
    # =================================================================

    investigation_only_count = int(
        investigation_df[
            "investigation_only"
        ].sum()
    )

    if (
        investigation_only_count
        !=
        len(investigation_df)
    ):

        print(
            "[ERROR] Investigation-only flag failed."
        )

        return 1

    print(
        "[PASS] All records are investigation-only."
    )

    # =================================================================
    # 12. SAVE INVESTIGATION
    # =================================================================

    print()
    print("12. SAVING COVERAGE INVESTIGATION")
    print("-" * 70)

    investigation_df.to_csv(
        INVESTIGATION_FILE,
        index=False
    )

    print(
        f"[SAVED] {INVESTIGATION_FILE}"
    )

    # =================================================================
    # 13. SAVE SUMMARY
    # =================================================================

    print()
    print("13. SAVING COVERAGE SUMMARY")
    print("-" * 70)

    summary_df.to_csv(
        SUMMARY_FILE,
        index=False
    )

    print(
        f"[SAVED] {SUMMARY_FILE}"
    )

    # =================================================================
    # 14. FINAL STATUS
    # =================================================================

    print()
    print("=" * 70)
    print("STEP 29 FINAL SCIENTIFIC STATUS")
    print("=" * 70)

    print()
    print(
        "Step 28 targets              : 75"
    )

    print(
        "Environmental values assigned: 0"
    )

    print(
        "Labels created               : NO"
    )

    print(
        "Negative labels created      : NO"
    )

    print(
        "Synthetic values             : NO"
    )

    print(
        "Random values                : NO"
    )

    print(
        "Mean imputation              : NO"
    )

    print(
        "Median imputation            : NO"
    )

    print(
        "Missing -> zero              : NO"
    )

    print(
        "Interpolation                : NO"
    )

    print(
        "Step 28 modified             : NO"
    )

    print(
        "Step 27 modified             : NO"
    )

    print(
        "Nearest observations reported: YES"
    )

    print(
        "Nearest observations assigned: NO"
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "Step 29 only investigates the"
    )

    print(
        "spatial availability of REAL"
    )

    print(
        "environmental observations."
    )

    print()
    print(
        "The reported nearest real values"
    )

    print(
        "are NOT inserted into the ML dataset."
    )

    print()
    print(
        "======================================================================"
    )

    print(
        "STEP 29 COMPLETE"
    )

    print(
        "======================================================================"
    )

    return 0


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    sys.exit(
        main()
    )