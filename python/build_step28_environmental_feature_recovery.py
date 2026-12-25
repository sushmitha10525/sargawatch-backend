"""
======================================================================
SARGAWATCH STEP 28
REAL ENVIRONMENTAL FEATURE RECOVERY
======================================================================

PURPOSE
-------
Recover missing environmental features for the 75 VERIFIED Sargassum
targets using REAL EXISTING environmental observations.

IMPORTANT SCIENTIFIC SAFETY RULES
----------------------------------
1. Do NOT create labels.
2. Do NOT create negative labels.
3. Do NOT modify existing labels.
4. Do NOT create synthetic environmental values.
5. Do NOT create random values.
6. Do NOT use mean imputation.
7. Do NOT use median imputation.
8. Do NOT convert missing values to zero.
9. Do NOT treat no-record as absence.
10. Use only REAL existing observations.
11. Preserve all Step 27 rows.
12. Preserve all existing environmental values.
13. Recover ONLY missing environmental values.
14. If no exact real observation exists, keep NaN.
15. No threshold-based labeling.
16. No interpolation.
17. NO nearest-neighbour recovery.
18. NO spatial estimation.
19. NO averaging of multiple observations.
20. NO modification of Step 23, Step 25, or Step 26.

MATCHING RULE
-------------
A missing environmental value is recovered ONLY when:

    target latitude  == source latitude
    target longitude == source longitude

Coordinates are normalized to 5 decimal places ONLY for matching.

This is NOT nearest-neighbour matching.

If an exact coordinate does not exist in the source:
    value remains NaN.

INPUT
-----
processed_data/
    step27_validated_environmental_features.csv

REAL ENVIRONMENTAL SOURCES
--------------------------
processed_data/
    sargawatch_grid_chlorophyll.csv
    sargawatch_grid_sst.csv
    sargawatch_grid_currents.csv
    sargawatch_grid_turbidity.csv

OUTPUT
------
processed_data/
    step28_environmental_feature_recovery.csv

REPORT
------
processed_data/
    step28_environmental_recovery_report.csv

======================================================================
"""

from pathlib import Path
import sys
import pandas as pd
import numpy as np


# =====================================================================
# PATH CONFIGURATION
# =====================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"

STEP27_FILE = (
    PROCESSED_DIR /
    "step27_validated_environmental_features.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR /
    "step28_environmental_feature_recovery.csv"
)

REPORT_FILE = (
    PROCESSED_DIR /
    "step28_environmental_recovery_report.csv"
)


# =====================================================================
# EXPECTED REAL SOURCE FILES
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
# LABEL ALIASES
# =====================================================================

LABEL_ALIASES = [
    "label",
    "sargassum_label",
    "target",
    "class",
    "presence",
    "presence_label",
    "bloom_label",
]


# =====================================================================
# HELPER FUNCTIONS
# =====================================================================

def normalize_column_name(column):
    """
    Normalize a column name for comparison.
    """

    return str(column).strip().lower()


# ---------------------------------------------------------------------
# FIND COLUMN
# ---------------------------------------------------------------------

def find_column(df, aliases):

    normalized_columns = {
        normalize_column_name(column): column
        for column in df.columns
    }

    for alias in aliases:

        key = normalize_column_name(alias)

        if key in normalized_columns:

            return normalized_columns[key]

    return None


# ---------------------------------------------------------------------
# FIND COORDINATE COLUMNS
# ---------------------------------------------------------------------

def get_coordinates(df):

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
# CREATE EXACT COORDINATE KEY
# ---------------------------------------------------------------------

def make_key(lat, lon):

    if pd.isna(lat) or pd.isna(lon):

        return None

    try:

        lat_value = round(
            float(lat),
            5
        )

        lon_value = round(
            float(lon),
            5
        )

    except (TypeError, ValueError):

        return None

    return (
        lat_value,
        lon_value
    )


# =====================================================================
# LOAD REAL SOURCE
# =====================================================================

def load_source(feature, path):

    print()
    print("-" * 70)
    print(f"LOADING REAL SOURCE: {feature}")
    print("-" * 70)

    if not path.exists():

        print(
            f"[ERROR] Source file does not exist:\n{path}"
        )

        return None, None

    try:

        source = pd.read_csv(
            path
        )

    except Exception as exc:

        print(
            f"[ERROR] Could not read {path.name}: {exc}"
        )

        return None, None

    print(
        f"File: {path.name}"
    )

    print(
        f"Rows: {len(source):,}"
    )

    print(
        f"Columns: {source.columns.tolist()}"
    )

    lat_col, lon_col = get_coordinates(
        source
    )

    if lat_col is None:

        print(
            "[ERROR] Latitude column not found."
        )

        return None, None

    if lon_col is None:

        print(
            "[ERROR] Longitude column not found."
        )

        return None, None

    value_col = find_column(
        source,
        FEATURE_ALIASES[feature]
    )

    if value_col is None:

        print(
            f"[ERROR] Environmental column for "
            f"{feature} not found."
        )

        return None, None

    print(
        f"Latitude column : {lat_col}"
    )

    print(
        f"Longitude column: {lon_col}"
    )

    print(
        f"Value column    : {value_col}"
    )

    # ---------------------------------------------------------------
    # Extract only required columns
    # ---------------------------------------------------------------

    result = pd.DataFrame({

        "latitude":
            pd.to_numeric(
                source[lat_col],
                errors="coerce"
            ),

        "longitude":
            pd.to_numeric(
                source[lon_col],
                errors="coerce"
            ),

        "value":
            pd.to_numeric(
                source[value_col],
                errors="coerce"
            ),
    })

    # ---------------------------------------------------------------
    # Remove invalid observations
    # ---------------------------------------------------------------

    before = len(result)

    result = result.dropna(
        subset=[
            "latitude",
            "longitude",
            "value",
        ]
    ).copy()

    removed = before - len(result)

    print(
        f"Valid real observations: {len(result):,}"
    )

    print(
        f"Invalid/missing rows removed: {removed:,}"
    )

    if len(result) == 0:

        print(
            "[ERROR] No valid real observations found."
        )

        return None, None

    return result, value_col


# =====================================================================
# BUILD EXACT-COORDINATE LOOKUP
# =====================================================================

def build_exact_lookup(source_df):

    """
    Build lookup using EXACT coordinate keys.

    IMPORTANT:
    This function does NOT search for nearby coordinates.

    No nearest-neighbour logic.
    No distance calculation.
    No interpolation.
    No averaging.
    """

    working = source_df.copy()

    working["latitude_key"] = (
        working["latitude"]
        .round(5)
    )

    working["longitude_key"] = (
        working["longitude"]
        .round(5)
    )

    # ---------------------------------------------------------------
    # Detect duplicate coordinate observations
    # ---------------------------------------------------------------

    duplicate_mask = working.duplicated(
        subset=[
            "latitude_key",
            "longitude_key",
        ],
        keep=False
    )

    duplicate_count = int(
        duplicate_mask.sum()
    )

    duplicate_coordinate_pairs = int(
        working.loc[
            duplicate_mask,
            [
                "latitude_key",
                "longitude_key",
            ]
        ]
        .drop_duplicates()
        .shape[0]
    )

    print(
        f"Duplicate source rows at same coordinate: "
        f"{duplicate_count:,}"
    )

    print(
        f"Duplicate coordinate pairs: "
        f"{duplicate_coordinate_pairs:,}"
    )

    # ---------------------------------------------------------------
    # Scientific safety:
    #
    # We do NOT average duplicates.
    #
    # We keep the FIRST REAL OBSERVATION.
    #
    # This does not invent a value.
    # ---------------------------------------------------------------

    working = working.drop_duplicates(
        subset=[
            "latitude_key",
            "longitude_key",
        ],
        keep="first"
    )

    lookup = {}

    for row in working.itertuples(
        index=False
    ):

        key = (
            row.latitude_key,
            row.longitude_key
        )

        lookup[key] = row.value

    print(
        f"Unique exact-coordinate observations: "
        f"{len(lookup):,}"
    )

    return lookup


# =====================================================================
# MAIN
# =====================================================================

def main():

    print()
    print("=" * 70)
    print("SARGAWATCH STEP 28")
    print("REAL ENVIRONMENTAL FEATURE RECOVERY")
    print("=" * 70)

    print()
    print("Scientific safety mode:")
    print("  Existing labels preserved")
    print("  No labels created")
    print("  No negative labels created")
    print("  No synthetic values")
    print("  No random values")
    print("  No mean/median imputation")
    print("  No missing-to-zero conversion")
    print("  No interpolation")
    print("  No nearest-neighbour recovery")
    print("  Exact coordinate matching only")

    # =================================================================
    # 1. CHECK STEP 27 INPUT
    # =================================================================

    print()
    print("1. CHECKING STEP 27 INPUT")
    print("-" * 70)

    if not STEP27_FILE.exists():

        print(
            "[ERROR] Step 27 input file not found:"
        )

        print(
            STEP27_FILE
        )

        return 1

    print(
        f"[FOUND] {STEP27_FILE}"
    )

    # =================================================================
    # 2. LOAD STEP 27
    # =================================================================

    print()
    print("2. LOADING STEP 27 DATA")
    print("-" * 70)

    try:

        df = pd.read_csv(
            STEP27_FILE
        )

    except Exception as exc:

        print(
            f"[ERROR] Could not load Step 27: {exc}"
        )

        return 1

    original_df = df.copy(
        deep=True
    )

    original_columns = list(
        df.columns
    )

    original_row_count = len(
        df
    )

    print(
        f"Rows loaded   : {original_row_count}"
    )

    print(
        f"Columns loaded: {len(df.columns)}"
    )

    # =================================================================
    # 3. CHECK EXPECTED TARGET COUNT
    # =================================================================

    print()
    print("3. TARGET COUNT CHECK")
    print("-" * 70)

    if original_row_count != 75:

        print(
            f"[ERROR] Expected exactly 75 targets."
        )

        print(
            f"Found: {original_row_count}"
        )

        return 1

    print(
        "PASS: Exactly 75 targets found."
    )

    # =================================================================
    # 4. FIND COORDINATES
    # =================================================================

    print()
    print("4. LOCATION COLUMN CHECK")
    print("-" * 70)

    lat_col, lon_col = get_coordinates(
        df
    )

    if lat_col is None:

        print(
            "[ERROR] Latitude column not found."
        )

        return 1

    if lon_col is None:

        print(
            "[ERROR] Longitude column not found."
        )

        return 1

    print(
        f"Latitude column : {lat_col}"
    )

    print(
        f"Longitude column: {lon_col}"
    )

    # =================================================================
    # 5. IDENTIFY EXISTING FEATURES
    # =================================================================

    print()
    print("5. ENVIRONMENTAL FEATURE CHECK")
    print("-" * 70)

    feature_columns = {}

    for feature in FEATURE_ALIASES:

        column = find_column(
            df,
            FEATURE_ALIASES[feature]
        )

        if column is None:

            print(
                f"{feature:20s}: NOT PRESENT"
            )

            print(
                f"  Creating empty {feature} column."
            )

            df[feature] = np.nan

            feature_columns[feature] = feature

        else:

            feature_columns[feature] = column

            print(
                f"{feature:20s}: {column}"
            )

    # =================================================================
    # 6. BUILD REAL LOOKUPS
    # =================================================================

    print()
    print("6. BUILDING REAL EXACT-COORDINATE LOOKUPS")
    print("-" * 70)

    lookups = {}

    source_names = {}

    source_observation_counts = {}

    for feature in FEATURE_ALIASES:

        source_path = SOURCE_FILES[
            feature
        ]

        source_df, value_column = load_source(
            feature,
            source_path
        )

        if source_df is None:

            print(
                f"[NO VALID SOURCE] {feature}"
            )

            lookups[feature] = {}

            source_names[feature] = (
                "NONE"
            )

            source_observation_counts[
                feature
            ] = 0

            continue

        lookup = build_exact_lookup(
            source_df
        )

        lookups[feature] = lookup

        source_names[feature] = (
            source_path.name
        )

        source_observation_counts[
            feature
        ] = len(lookup)

    # =================================================================
    # 7. RECOVER MISSING FEATURES
    # =================================================================

    print()
    print("7. REAL ENVIRONMENTAL FEATURE RECOVERY")
    print("-" * 70)

    report = []

    total_recovered = 0

    for feature, column in feature_columns.items():

        print()
        print(
            f"FEATURE: {feature}"
        )

        print(
            "-" * 50
        )

        before_missing = int(
            df[column].isna().sum()
        )

        before_available = int(
            df[column].notna().sum()
        )

        recovered = 0

        exact_coordinate_matches = 0

        no_exact_coordinate = 0

        invalid_target_coordinates = 0

        for index in df.index:

            # ---------------------------------------------------------
            # SCIENTIFIC RULE:
            #
            # NEVER overwrite an existing value.
            # ---------------------------------------------------------

            if pd.notna(
                df.at[index, column]
            ):

                continue

            # ---------------------------------------------------------
            # Target coordinate
            # ---------------------------------------------------------

            key = make_key(
                df.at[index, lat_col],
                df.at[index, lon_col]
            )

            if key is None:

                invalid_target_coordinates += 1

                continue

            # ---------------------------------------------------------
            # EXACT MATCH ONLY
            #
            # No nearest-neighbour search.
            # No distance calculation.
            # No interpolation.
            # ---------------------------------------------------------

            if key not in lookups[feature]:

                no_exact_coordinate += 1

                continue

            exact_coordinate_matches += 1

            real_value = lookups[
                feature
            ][key]

            if pd.isna(real_value):

                continue

            # ---------------------------------------------------------
            # Recover real existing observation
            # ---------------------------------------------------------

            df.at[
                index,
                column
            ] = real_value

            recovered += 1

        after_missing = int(
            df[column].isna().sum()
        )

        after_available = int(
            df[column].notna().sum()
        )

        total_recovered += recovered

        print(
            f"Missing before              : "
            f"{before_missing}"
        )

        print(
            f"Already available           : "
            f"{before_available}"
        )

        print(
            f"Exact coordinate matches    : "
            f"{exact_coordinate_matches}"
        )

        print(
            f"Real values recovered       : "
            f"{recovered}"
        )

        print(
            f"No exact source coordinate  : "
            f"{no_exact_coordinate}"
        )

        print(
            f"Invalid target coordinates  : "
            f"{invalid_target_coordinates}"
        )

        print(
            f"Missing after               : "
            f"{after_missing}"
        )

        # -------------------------------------------------------------
        # Safety check
        # -------------------------------------------------------------

        expected_after_missing = (
            before_missing - recovered
        )

        if after_missing != expected_after_missing:

            print(
                f"[ERROR] Missing-value accounting "
                f"failed for {feature}."
            )

            return 1

        report.append({

            "feature":
                feature,

            "source_file":
                source_names[feature],

            "source_unique_exact_observations":
                source_observation_counts[feature],

            "missing_before":
                before_missing,

            "already_available_before":
                before_available,

            "exact_coordinate_matches":
                exact_coordinate_matches,

            "recovered_real_values":
                recovered,

            "no_exact_coordinate":
                no_exact_coordinate,

            "invalid_target_coordinates":
                invalid_target_coordinates,

            "missing_after":
                after_missing,

            "available_after":
                after_available,

            "synthetic_values":
                0,

            "random_values":
                0,

            "mean_imputation":
                0,

            "median_imputation":
                0,

            "missing_to_zero":
                0,

            "interpolation":
                0,

            "nearest_neighbour_recovery":
                0,
        })

    # =================================================================
    # 8. GLOBAL ROW COUNT SAFETY CHECK
    # =================================================================

    print()
    print("8. ROW COUNT SAFETY CHECK")
    print("-" * 70)

    if len(df) != original_row_count:

        print(
            "[ERROR] Row count changed."
        )

        print(
            f"Original: {original_row_count}"
        )

        print(
            f"Current : {len(df)}"
        )

        return 1

    print(
        f"PASS: Row count preserved at {len(df)}."
    )

    # =================================================================
    # 9. COLUMN SAFETY CHECK
    # =================================================================

    print()
    print("9. COLUMN SAFETY CHECK")
    print("-" * 70)

    # Existing columns must remain.
    for column in original_columns:

        if column not in df.columns:

            print(
                f"[ERROR] Original column removed: {column}"
            )

            return 1

    print(
        "PASS: All original columns preserved."
    )

    # =================================================================
    # 10. COORDINATE PRESERVATION
    # =================================================================

    print()
    print("10. COORDINATE PRESERVATION CHECK")
    print("-" * 70)

    if not df[lat_col].equals(
        original_df[lat_col]
    ):

        print(
            "[ERROR] Latitude values changed."
        )

        return 1

    if not df[lon_col].equals(
        original_df[lon_col]
    ):

        print(
            "[ERROR] Longitude values changed."
        )

        return 1

    print(
        "PASS: Latitude values unchanged."
    )

    print(
        "PASS: Longitude values unchanged."
    )

    # =================================================================
    # 11. LABEL PRESERVATION
    # =================================================================

    print()
    print("11. LABEL PRESERVATION CHECK")
    print("-" * 70)

    label_col = find_column(
        original_df,
        LABEL_ALIASES
    )

    if label_col is None:

        print(
            "[WARNING] No label column detected."
        )

    else:

        print(
            f"Label column: {label_col}"
        )

        if not df[label_col].equals(
            original_df[label_col]
        ):

            print(
                "[ERROR] Existing labels changed."
            )

            return 1

        print(
            "PASS: Existing labels preserved."
        )

    # =================================================================
    # 12. EXISTING ENVIRONMENTAL VALUE PRESERVATION
    # =================================================================

    print()
    print("12. EXISTING ENVIRONMENTAL VALUE PRESERVATION")
    print("-" * 70)

    for feature, column in feature_columns.items():

        if column not in original_df.columns:

            # This feature was not originally present.
            # It was created as NaN and populated only
            # from exact real source observations.
            continue

        original_values = (
            pd.to_numeric(
                original_df[column],
                errors="coerce"
            )
        )

        current_values = (
            pd.to_numeric(
                df[column],
                errors="coerce"
            )
        )

        original_available = (
            original_values.notna()
        )

        changed_existing = (
            original_available
            &
            (
                original_values
                != current_values
            )
        )

        changed_count = int(
            changed_existing.sum()
        )

        print(
            f"{feature:20s}: "
            f"existing values changed = {changed_count}"
        )

        if changed_count != 0:

            print(
                f"[ERROR] Existing {feature} values "
                f"were modified."
            )

            return 1

    print(
        "PASS: All previously existing environmental "
        "values were preserved."
    )

    # =================================================================
    # 13. LABEL DISTRIBUTION AFTER RECOVERY
    # =================================================================

    print()
    print("13. LABEL DISTRIBUTION CHECK")
    print("-" * 70)

    if label_col is not None:

        label_counts = (
            df[label_col]
            .value_counts(
                dropna=False
            )
            .sort_index()
        )

        print(
            label_counts.to_string()
        )

        original_label_counts = (
            original_df[label_col]
            .value_counts(
                dropna=False
            )
            .sort_index()
        )

        if not label_counts.equals(
            original_label_counts
        ):

            print(
                "[ERROR] Label distribution changed."
            )

            return 1

        print(
            "PASS: Label distribution unchanged."
        )

    # =================================================================
    # 14. FINAL FEATURE SUMMARY
    # =================================================================

    print()
    print("14. FINAL ENVIRONMENTAL FEATURE SUMMARY")
    print("-" * 70)

    for feature, column in feature_columns.items():

        available = int(
            df[column].notna().sum()
        )

        missing = int(
            df[column].isna().sum()
        )

        print(
            f"{feature:20s} "
            f"available={available:3d} "
            f"missing={missing:3d}"
        )

    # =================================================================
    # 15. COMPLETE FEATURE TARGET COUNT
    # =================================================================

    print()
    print("15. COMPLETE ENVIRONMENTAL TARGET CHECK")
    print("-" * 70)

    feature_column_list = [
        feature_columns["chlorophyll"],
        feature_columns["sst"],
        feature_columns["current_speed"],
        feature_columns["Kd_490"],
    ]

    complete_mask = (
        df[feature_column_list]
        .notna()
        .all(axis=1)
    )

    complete_targets = int(
        complete_mask.sum()
    )

    incomplete_targets = (
        len(df) - complete_targets
    )

    print(
        f"All 4 environmental features: "
        f"{complete_targets}/{len(df)}"
    )

    print(
        f"Still missing at least one    : "
        f"{incomplete_targets}/{len(df)}"
    )

    # =================================================================
    # 16. INFINITE VALUE CHECK
    # =================================================================

    print()
    print("16. INFINITE VALUE CHECK")
    print("-" * 70)

    for feature, column in feature_columns.items():

        numeric_values = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        infinite_count = int(
            np.isinf(
                numeric_values
            ).sum()
        )

        print(
            f"{feature:20s}: infinite={infinite_count}"
        )

        if infinite_count != 0:

            print(
                f"[ERROR] Infinite values detected "
                f"in {feature}."
            )

            return 1

    print(
        "PASS: No infinite environmental values."
    )

    # =================================================================
    # 17. SAVE OUTPUT
    # =================================================================

    print()
    print("17. SAVING STEP 28 DATASET")
    print("-" * 70)

    try:

        df.to_csv(
            OUTPUT_FILE,
            index=False
        )

    except Exception as exc:

        print(
            f"[ERROR] Could not save output: {exc}"
        )

        return 1

    print(
        f"[SAVED] {OUTPUT_FILE}"
    )

    # =================================================================
    # 18. SAVE REPORT
    # =================================================================

    print()
    print("18. SAVING RECOVERY REPORT")
    print("-" * 70)

    report_df = pd.DataFrame(
        report
    )

    try:

        report_df.to_csv(
            REPORT_FILE,
            index=False
        )

    except Exception as exc:

        print(
            f"[ERROR] Could not save report: {exc}"
        )

        return 1

    print(
        f"[SAVED] {REPORT_FILE}"
    )

    # =================================================================
    # 19. FINAL SCIENTIFIC SAFETY STATUS
    # =================================================================

    print()
    print("=" * 70)
    print("STEP 28 FINAL SCIENTIFIC STATUS")
    print("=" * 70)

    print()
    print(
        f"Step 27 targets                  : "
        f"{len(df)}"
    )

    print(
        f"Total real values recovered      : "
        f"{total_recovered}"
    )

    print(
        f"Complete environmental targets   : "
        f"{complete_targets}/{len(df)}"
    )

    print()

    print(
        "Existing labels preserved        : YES"
    )

    print(
        "New labels created               : NO"
    )

    print(
        "Negative labels created          : NO"
    )

    print(
        "Synthetic environmental values   : NO"
    )

    print(
        "Random environmental values      : NO"
    )

    print(
        "Mean imputation                  : NO"
    )

    print(
        "Median imputation                : NO"
    )

    print(
        "Missing converted to zero        : NO"
    )

    print(
        "Interpolation                    : NO"
    )

    print(
        "Nearest-neighbour recovery       : NO"
    )

    print(
        "Spatial estimation               : NO"
    )

    print(
        "Exact real observations only     : YES"
    )

    print(
        "Step 27 rows preserved           : YES"
    )

    print(
        "Existing environmental values    : PRESERVED"
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "A missing feature is recovered ONLY"
    )

    print(
        "when an exact real source observation"
    )

    print(
        "exists at the target coordinate."
    )

    print(
        "Otherwise the value remains NaN."
    )

    print()
    print("=" * 70)
    print("STEP 28 COMPLETE")
    print("=" * 70)

    return 0


# =====================================================================
# PROGRAM ENTRY
# =====================================================================

if __name__ == "__main__":

    sys.exit(
        main()
    )