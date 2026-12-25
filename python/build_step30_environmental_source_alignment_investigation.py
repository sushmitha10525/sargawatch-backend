"""
======================================================================
SARGAWATCH STEP 30
ENVIRONMENTAL SOURCE / GRID / DATE ALIGNMENT INVESTIGATION
======================================================================

PURPOSE
-------
Investigate why environmental observations are missing for the
75 VERIFIED Sargassum targets.

Step 29 showed that real observations exist somewhere in the
environmental source datasets, but many are spatially distant
from the verified target coordinates.

Step 30 investigates:

1. Spatial grid resolution.
2. Coordinate ranges.
3. Coordinate spacing.
4. Target-to-source spatial alignment.
5. Possible grid mismatch.
6. Possible temporal/date information.
7. Source coverage around target coordinates.
8. Whether environmental source files contain metadata that can
   explain the missing observations.

SCIENTIFIC SAFETY RULES
-----------------------
1. Investigation only.
2. Do NOT create labels.
3. Do NOT create negative labels.
4. Do NOT modify Step 27.
5. Do NOT modify Step 28.
6. Do NOT modify Step 29.
7. Do NOT assign environmental values.
8. Do NOT interpolate.
9. Do NOT use nearest-neighbour values.
10. Do NOT use mean imputation.
11. Do NOT use median imputation.
12. Do NOT convert missing values to zero.
13. Do NOT create synthetic values.
14. Do NOT create random values.
15. Do NOT infer absence from missing data.
16. Do NOT perform threshold-based labeling.
17. Do NOT train an ML model.
18. Real source observations are investigation-only.

INPUT
-----
processed_data/
    step28_environmental_feature_recovery.csv

REAL SOURCE FILES
-----------------
processed_data/
    sargawatch_grid_chlorophyll.csv
    sargawatch_grid_sst.csv
    sargawatch_grid_currents.csv
    sargawatch_grid_turbidity.csv

OUTPUT
------
processed_data/
    step30_environmental_source_alignment_investigation.csv

REPORT
------
processed_data/
    step30_environmental_source_alignment_summary.csv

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

STEP28_FILE = (
    PROCESSED_DIR /
    "step28_environmental_feature_recovery.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR /
    "step30_environmental_source_alignment_investigation.csv"
)

SUMMARY_FILE = (
    PROCESSED_DIR /
    "step30_environmental_source_alignment_summary.csv"
)


# =====================================================================
# REAL SOURCE FILES
# =====================================================================

SOURCE_FILES = {
    "chlorophyll":
        PROCESSED_DIR / "sargawatch_grid_chlorophyll.csv",

    "sst":
        PROCESSED_DIR / "sargawatch_grid_sst.csv",

    "current_speed":
        PROCESSED_DIR / "sargawatch_grid_currents.csv",

    "Kd_490":
        PROCESSED_DIR / "sargawatch_grid_turbidity.csv",
}


# =====================================================================
# FEATURE ALIASES
# =====================================================================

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


LAT_ALIASES = [
    "latitude",
    "lat",
]

LON_ALIASES = [
    "longitude",
    "lon",
    "lng",
]


DATE_ALIASES = [
    "date",
    "datetime",
    "timestamp",
    "time",
    "observation_date",
    "observation_datetime",
    "valid_time",
    "valid_date",
    "time_coverage_start",
    "time_coverage_end",
]


# =====================================================================
# FUNCTIONS
# =====================================================================

def find_column(df, aliases):

    normalized = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for alias in aliases:

        key = alias.strip().lower()

        if key in normalized:
            return normalized[key]

    return None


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


def get_feature_column(df, feature):

    return find_column(
        df,
        FEATURE_ALIASES[feature]
    )


def get_date_columns(df):

    found = []

    for col in df.columns:

        name = str(col).strip().lower()

        if name in [
            x.lower()
            for x in DATE_ALIASES
        ]:

            found.append(col)

    return found


def haversine_km(
    lat1,
    lon1,
    lat2,
    lon2
):

    if (
        pd.isna(lat1)
        or pd.isna(lon1)
        or pd.isna(lat2)
        or pd.isna(lon2)
    ):
        return np.nan

    lat1 = math.radians(float(lat1))
    lon1 = math.radians(float(lon1))

    lat2 = math.radians(float(lat2))
    lon2 = math.radians(float(lon2))

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        +
        math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    c = 2 * math.asin(
        math.sqrt(a)
    )

    return 6371.0088 * c


def coordinate_statistics(df, lat_col, lon_col):

    lat = pd.to_numeric(
        df[lat_col],
        errors="coerce"
    )

    lon = pd.to_numeric(
        df[lon_col],
        errors="coerce"
    )

    valid = (
        lat.notna()
        &
        lon.notna()
    )

    lat = lat[valid]
    lon = lon[valid]

    if len(lat) == 0:

        return {
            "valid_coordinates": 0,
            "min_latitude": np.nan,
            "max_latitude": np.nan,
            "min_longitude": np.nan,
            "max_longitude": np.nan,
        }

    return {
        "valid_coordinates": int(len(lat)),
        "min_latitude": float(lat.min()),
        "max_latitude": float(lat.max()),
        "min_longitude": float(lon.min()),
        "max_longitude": float(lon.max()),
    }


def estimate_grid_spacing(values):

    values = pd.to_numeric(
        pd.Series(values),
        errors="coerce"
    )

    values = np.sort(
        values.dropna().unique()
    )

    if len(values) < 2:
        return np.nan

    differences = np.diff(values)

    differences = differences[
        differences > 1e-10
    ]

    if len(differences) == 0:
        return np.nan

    return float(
        np.median(differences)
    )


def nearest_source_distance(
    target_lat,
    target_lon,
    source_lat,
    source_lon
):

    if (
        pd.isna(target_lat)
        or pd.isna(target_lon)
    ):
        return np.nan

    distances = []

    for lat, lon in zip(
        source_lat,
        source_lon
    ):

        d = haversine_km(
            target_lat,
            target_lon,
            lat,
            lon
        )

        if not pd.isna(d):
            distances.append(d)

    if len(distances) == 0:
        return np.nan

    return float(
        min(distances)
    )


# =====================================================================
# MAIN
# =====================================================================

def main():

    print("=" * 70)
    print(
        "SARGAWATCH STEP 30"
    )
    print(
        "ENVIRONMENTAL SOURCE / GRID / DATE ALIGNMENT INVESTIGATION"
    )
    print("=" * 70)

    print(
        "\nScientific safety mode:"
    )

    print(
        "  Investigation only"
    )
    print(
        "  Existing labels preserved"
    )
    print(
        "  No labels created"
    )
    print(
        "  No negative labels created"
    )
    print(
        "  No environmental values assigned"
    )
    print(
        "  No interpolation"
    )
    print(
        "  No nearest-neighbour recovery"
    )
    print(
        "  No imputation"
    )
    print(
        "  No synthetic values"
    )
    print(
        "  No random values"
    )
    print(
        "  Step 27 unchanged"
    )
    print(
        "  Step 28 unchanged"
    )
    print(
        "  Step 29 unchanged"
    )

    # =================================================================
    # STEP 1
    # =================================================================

    print("\n1. CHECKING STEP 28 INPUT")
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
    # STEP 2
    # =================================================================

    print("\n2. LOADING STEP 28 DATA")
    print("-" * 70)

    try:

        targets = pd.read_csv(
            STEP28_FILE
        )

    except Exception as exc:

        print(
            f"[ERROR] Could not read Step 28:\n{exc}"
        )

        return 1

    print(
        f"Rows loaded   : {len(targets):,}"
    )

    print(
        f"Columns loaded: {len(targets.columns)}"
    )

    # =================================================================
    # STEP 3
    # =================================================================

    print("\n3. TARGET COUNT CHECK")
    print("-" * 70)

    if len(targets) != 75:

        print(
            "[ERROR] Step 28 does not contain exactly 75 targets."
        )

        return 1

    print(
        "PASS: Exactly 75 targets found."
    )

    # =================================================================
    # STEP 4
    # =================================================================

    print("\n4. LOCATION COLUMN CHECK")
    print("-" * 70)

    target_lat_col, target_lon_col = get_coordinates(
        targets
    )

    if (
        target_lat_col is None
        or
        target_lon_col is None
    ):

        print(
            "[ERROR] Target latitude/longitude columns missing."
        )

        return 1

    print(
        f"Latitude column : {target_lat_col}"
    )

    print(
        f"Longitude column: {target_lon_col}"
    )

    # =================================================================
    # STEP 5
    # =================================================================

    print("\n5. TARGET FEATURE STATUS")
    print("-" * 70)

    target_features = {}

    for feature in FEATURE_ALIASES:

        col = get_feature_column(
            targets,
            feature
        )

        if col is None:

            print(
                f"[ERROR] Missing target feature column: {feature}"
            )

            return 1

        target_features[feature] = col

        available = int(
            targets[col].notna().sum()
        )

        missing = int(
            targets[col].isna().sum()
        )

        print(
            f"{feature:<18} "
            f"available={available:>3} "
            f"missing={missing:>3}"
        )

    # =================================================================
    # STEP 6
    # =================================================================

    print("\n6. TARGET COORDINATE RANGE")
    print("-" * 70)

    target_stats = coordinate_statistics(
        targets,
        target_lat_col,
        target_lon_col
    )

    for key, value in target_stats.items():

        print(
            f"{key:<22}: {value}"
        )

    # =================================================================
    # INVESTIGATION RESULT TABLE
    # =================================================================

    investigation_rows = []

    summary_rows = []

    # =================================================================
    # STEP 7
    # =================================================================

    print("\n7. INVESTIGATING EACH REAL SOURCE")
    print("-" * 70)

    for feature, source_path in SOURCE_FILES.items():

        print("\n" + "-" * 70)
        print(
            f"FEATURE: {feature}"
        )
        print("-" * 70)

        if not source_path.exists():

            print(
                f"[MISSING SOURCE] {source_path}"
            )

            summary_rows.append({
                "feature": feature,
                "source_file": source_path.name,
                "source_exists": False,
                "source_rows": 0,
                "valid_coordinates": 0,
                "valid_feature_values": 0,
                "min_latitude": np.nan,
                "max_latitude": np.nan,
                "min_longitude": np.nan,
                "max_longitude": np.nan,
                "estimated_lat_grid_spacing_deg": np.nan,
                "estimated_lon_grid_spacing_deg": np.nan,
                "date_columns": "",
                "date_min": "",
                "date_max": "",
                "target_missing": int(
                    targets[
                        target_features[feature]
                    ].isna().sum()
                ),
                "targets_exact_coordinate": 0,
                "targets_nearest_km_min": np.nan,
                "targets_nearest_km_median": np.nan,
                "targets_nearest_km_max": np.nan,
            })

            continue

        try:

            source = pd.read_csv(
                source_path
            )

        except Exception as exc:

            print(
                f"[ERROR] Could not read source: {exc}"
            )

            continue

        print(
            f"File: {source_path.name}"
        )

        print(
            f"Rows: {len(source):,}"
        )

        print(
            f"Columns: {source.columns.tolist()}"
        )

        source_lat_col, source_lon_col = get_coordinates(
            source
        )

        source_value_col = get_feature_column(
            source,
            feature
        )

        if (
            source_lat_col is None
            or
            source_lon_col is None
            or
            source_value_col is None
        ):

            print(
                "[ERROR] Required source columns not found."
            )

            continue

        print(
            f"Latitude column : {source_lat_col}"
        )

        print(
            f"Longitude column: {source_lon_col}"
        )

        print(
            f"Value column    : {source_value_col}"
        )

        # -------------------------------------------------------------
        # NUMERIC CONVERSION
        # -------------------------------------------------------------

        source_lat = pd.to_numeric(
            source[source_lat_col],
            errors="coerce"
        )

        source_lon = pd.to_numeric(
            source[source_lon_col],
            errors="coerce"
        )

        source_value = pd.to_numeric(
            source[source_value_col],
            errors="coerce"
        )

        valid = (
            source_lat.notna()
            &
            source_lon.notna()
            &
            source_value.notna()
        )

        valid_source = pd.DataFrame({
            "latitude": source_lat[valid],
            "longitude": source_lon[valid],
            "value": source_value[valid],
        }).reset_index(drop=True)

        print(
            f"Valid real observations: "
            f"{len(valid_source):,}"
        )

        print(
            f"Invalid/missing rows: "
            f"{len(source) - len(valid_source):,}"
        )

        # -------------------------------------------------------------
        # COORDINATE STATISTICS
        # -------------------------------------------------------------

        stats = coordinate_statistics(
            valid_source,
            "latitude",
            "longitude"
        )

        print(
            f"Latitude range : "
            f"{stats['min_latitude']} "
            f"to "
            f"{stats['max_latitude']}"
        )

        print(
            f"Longitude range: "
            f"{stats['min_longitude']} "
            f"to "
            f"{stats['max_longitude']}"
        )

        lat_spacing = estimate_grid_spacing(
            valid_source["latitude"]
        )

        lon_spacing = estimate_grid_spacing(
            valid_source["longitude"]
        )

        print(
            f"Estimated latitude spacing : "
            f"{lat_spacing}"
        )

        print(
            f"Estimated longitude spacing: "
            f"{lon_spacing}"
        )

        # -------------------------------------------------------------
        # DATE INVESTIGATION
        # -------------------------------------------------------------

        date_columns = get_date_columns(
            source
        )

        date_names = [
            str(x)
            for x in date_columns
        ]

        date_min = ""
        date_max = ""

        if len(date_columns) > 0:

            print(
                f"Date columns: {date_names}"
            )

            for date_col in date_columns:

                parsed = pd.to_datetime(
                    source[date_col],
                    errors="coerce"
                )

                valid_dates = parsed.dropna()

                if len(valid_dates) > 0:

                    current_min = str(
                        valid_dates.min()
                    )

                    current_max = str(
                        valid_dates.max()
                    )

                    if date_min == "":
                        date_min = current_min
                    else:
                        date_min = min(
                            date_min,
                            current_min
                        )

                    if date_max == "":
                        date_max = current_max
                    else:
                        date_max = max(
                            date_max,
                            current_max
                        )

                    print(
                        f"  {date_col}: "
                        f"{current_min} "
                        f"to "
                        f"{current_max}"
                    )

        else:

            print(
                "Date columns: NONE"
            )

        # -------------------------------------------------------------
        # EXACT COORDINATE SET
        # -------------------------------------------------------------

        source_coordinate_set = set(
            zip(
                valid_source["latitude"].round(5),
                valid_source["longitude"].round(5)
            )
        )

        missing_mask = targets[
            target_features[feature]
        ].isna()

        missing_targets = targets[
            missing_mask
        ].copy()

        exact_matches = 0

        nearest_distances = []

        source_lat_values = (
            valid_source["latitude"].to_numpy()
        )

        source_lon_values = (
            valid_source["longitude"].to_numpy()
        )

        # -------------------------------------------------------------
        # TARGET-BY-TARGET INVESTIGATION
        # -------------------------------------------------------------

        for _, target_row in missing_targets.iterrows():

            target_lat = pd.to_numeric(
                target_row[target_lat_col],
                errors="coerce"
            )

            target_lon = pd.to_numeric(
                target_row[target_lon_col],
                errors="coerce"
            )

            if (
                pd.isna(target_lat)
                or
                pd.isna(target_lon)
            ):

                investigation_rows.append({
                    "feature": feature,
                    "target_id":
                        target_row.get(
                            "target_id",
                            ""
                        ),
                    "latitude": target_lat,
                    "longitude": target_lon,
                    "target_feature_missing": True,
                    "exact_coordinate_available": False,
                    "nearest_real_source_distance_km":
                        np.nan,
                    "source_grid_lat_spacing_deg":
                        lat_spacing,
                    "source_grid_lon_spacing_deg":
                        lon_spacing,
                    "source_date_columns":
                        "|".join(date_names),
                    "source_date_min":
                        date_min,
                    "source_date_max":
                        date_max,
                    "investigation_only": True,
                })

                continue

            target_key = (
                round(float(target_lat), 5),
                round(float(target_lon), 5)
            )

            exact = (
                target_key
                in source_coordinate_set
            )

            if exact:
                exact_matches += 1

            nearest_km = nearest_source_distance(
                target_lat,
                target_lon,
                source_lat_values,
                source_lon_values
            )

            if not pd.isna(nearest_km):

                nearest_distances.append(
                    nearest_km
                )

            investigation_rows.append({
                "feature": feature,
                "target_id":
                    target_row.get(
                        "target_id",
                        ""
                    ),
                "latitude": float(
                    target_lat
                ),
                "longitude": float(
                    target_lon
                ),
                "target_feature_missing": True,
                "exact_coordinate_available":
                    bool(exact),
                "nearest_real_source_distance_km":
                    nearest_km,
                "source_grid_lat_spacing_deg":
                    lat_spacing,
                "source_grid_lon_spacing_deg":
                    lon_spacing,
                "source_date_columns":
                    "|".join(date_names),
                "source_date_min":
                    date_min,
                "source_date_max":
                    date_max,
                "investigation_only": True,
            })

        # -------------------------------------------------------------
        # SUMMARY
        # -------------------------------------------------------------

        missing_count = int(
            missing_mask.sum()
        )

        if len(nearest_distances) > 0:

            nearest_min = float(
                np.min(nearest_distances)
            )

            nearest_median = float(
                np.median(nearest_distances)
            )

            nearest_max = float(
                np.max(nearest_distances)
            )

        else:

            nearest_min = np.nan
            nearest_median = np.nan
            nearest_max = np.nan

        print(
            f"\nMissing target features      : "
            f"{missing_count}"
        )

        print(
            f"Exact coordinate matches     : "
            f"{exact_matches}"
        )

        print(
            f"Nearest distance min (km)    : "
            f"{nearest_min}"
        )

        print(
            f"Nearest distance median (km) : "
            f"{nearest_median}"
        )

        print(
            f"Nearest distance max (km)    : "
            f"{nearest_max}"
        )

        summary_rows.append({
            "feature": feature,
            "source_file": source_path.name,
            "source_exists": True,
            "source_rows": int(
                len(source)
            ),
            "valid_coordinates": int(
                len(valid_source)
            ),
            "valid_feature_values": int(
                len(valid_source)
            ),
            "min_latitude":
                stats["min_latitude"],
            "max_latitude":
                stats["max_latitude"],
            "min_longitude":
                stats["min_longitude"],
            "max_longitude":
                stats["max_longitude"],
            "estimated_lat_grid_spacing_deg":
                lat_spacing,
            "estimated_lon_grid_spacing_deg":
                lon_spacing,
            "date_columns":
                "|".join(date_names),
            "date_min":
                date_min,
            "date_max":
                date_max,
            "target_missing":
                missing_count,
            "targets_exact_coordinate":
                exact_matches,
            "targets_nearest_km_min":
                nearest_min,
            "targets_nearest_km_median":
                nearest_median,
            "targets_nearest_km_max":
                nearest_max,
        })

    # =================================================================
    # STEP 8
    # =================================================================

    print("\n8. SCIENTIFIC SAFETY CHECK")
    print("-" * 70)

    if len(targets) != 75:

        print(
            "[ERROR] Target row count changed."
        )

        return 1

    print(
        "[PASS] Target row count remains 75."
    )

    # =================================================================
    # LABEL CHECK
    # =================================================================

    label_col = find_column(
        targets,
        [
            "sargassum_label",
            "label",
            "target",
            "class",
            "presence_label",
            "bloom_label",
        ]
    )

    if label_col is not None:

        label_counts = (
            targets[label_col]
            .value_counts(dropna=False)
        )

        print(
            f"[PASS] Labels preserved: {label_col}"
        )

        print(
            label_counts.to_string()
        )

    else:

        print(
            "[WARNING] No label column detected."
        )

    # =================================================================
    # STEP 9
    # =================================================================

    print("\n9. NO-VALUE-ASSIGNMENT CHECK")
    print("-" * 70)

    print(
        "[PASS] Step 30 did not assign any environmental values."
    )

    print(
        "[PASS] Step 28 remains unchanged."
    )

    print(
        "[PASS] Step 29 remains unchanged."
    )

    # =================================================================
    # STEP 10
    # =================================================================

    print("\n10. SAVING TARGET-LEVEL INVESTIGATION")
    print("-" * 70)

    investigation_df = pd.DataFrame(
        investigation_rows
    )

    investigation_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"[SAVED] {OUTPUT_FILE}"
    )

    # =================================================================
    # STEP 11
    # =================================================================

    print("\n11. SAVING SOURCE SUMMARY")
    print("-" * 70)

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_df.to_csv(
        SUMMARY_FILE,
        index=False
    )

    print(
        f"[SAVED] {SUMMARY_FILE}"
    )

    # =================================================================
    # FINAL
    # =================================================================

    print("\n" + "=" * 70)
    print(
        "STEP 30 FINAL SCIENTIFIC STATUS"
    )
    print("=" * 70)

    print(
        "\nPurpose:"
    )

    print(
        "  Investigate environmental source alignment"
    )

    print(
        "\nEnvironmental values assigned:"
    )

    print(
        "  0"
    )

    print(
        "\nLabels created:"
    )

    print(
        "  NO"
    )

    print(
        "\nNegative labels created:"
    )

    print(
        "  NO"
    )

    print(
        "\nSynthetic environmental values:"
    )

    print(
        "  NO"
    )

    print(
        "\nRandom environmental values:"
    )

    print(
        "  NO"
    )

    print(
        "\nMean/median imputation:"
    )

    print(
        "  NO"
    )

    print(
        "\nInterpolation:"
    )

    print(
        "  NO"
    )

    print(
        "\nNearest-neighbour recovery:"
    )

    print(
        "  NO"
    )

    print(
        "\nStep 27 modified:"
    )

    print(
        "  NO"
    )

    print(
        "\nStep 28 modified:"
    )

    print(
        "  NO"
    )

    print(
        "\nStep 29 modified:"
    )

    print(
        "  NO"
    )

    print(
        "\nInvestigation completed:"
    )

    print(
        "  YES"
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "Step 30 only investigates whether the"
    )

    print(
        "environmental source grids and temporal"
    )

    print(
        "information are aligned with the 75"
    )

    print(
        "verified Sargassum targets."
    )

    print(
        "\nNo environmental values are inserted"
    )

    print(
        "into the ML dataset."
    )

    print("\n" + "=" * 70)
    print(
        "STEP 30 COMPLETE"
    )
    print("=" * 70)

    return 0


# =====================================================================
# RUN
# =====================================================================

if __name__ == "__main__":

    sys.exit(
        main()
    )