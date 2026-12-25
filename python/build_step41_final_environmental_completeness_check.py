"""
======================================================================
SARGAWATCH STEP 41
FINAL REAL ENVIRONMENTAL COMPLETENESS CHECK
======================================================================

PURPOSE
-------
Perform the final scientific validation of the environmental dataset
before ML dataset construction.

STEP 41 DOES NOT:
    - create labels
    - create negative labels
    - modify labels
    - guess dates
    - create synthetic values
    - perform imputation
    - perform interpolation
    - perform nearest-neighbour filling
    - convert missing values to zero
    - modify coordinates
    - train an ML model

INPUTS
------
Step 40:
    processed_data/
        step40_historical_sst_acquisition.csv

Step 39:
    processed_data/
        step39_historical_environmental_spatial_alignment.csv

Fallback:
    processed_data/
        step28_environmental_feature_recovery.csv

OUTPUTS
-------
processed_data/
    step41_final_environmental_dataset.csv
    step41_environmental_completeness_report.csv
    step41_environmental_row_status.csv
    step41_environmental_completeness_status.json

SCIENTIFIC PURPOSE
------------------
Determine whether the 75 verified target observations now have
sufficient real environmental coverage for the next ML-preparation
step.

IMPORTANT
---------
Step 41 does NOT decide whether ML training is scientifically ready.

Real negative-label verification remains a separate requirement.
======================================================================
"""

from pathlib import Path
from datetime import datetime, timezone
import json
import sys

import numpy as np
import pandas as pd


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed_data"

STEP40_FILE = (
    PROCESSED_DIR /
    "step40_historical_sst_acquisition.csv"
)

STEP39_FILE = (
    PROCESSED_DIR /
    "step39_historical_environmental_spatial_alignment.csv"
)

STEP28_FILE = (
    PROCESSED_DIR /
    "step28_environmental_feature_recovery.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR /
    "step41_final_environmental_dataset.csv"
)

REPORT_FILE = (
    PROCESSED_DIR /
    "step41_environmental_completeness_report.csv"
)

ROW_STATUS_FILE = (
    PROCESSED_DIR /
    "step41_environmental_row_status.csv"
)

STATUS_FILE = (
    PROCESSED_DIR /
    "step41_environmental_completeness_status.json"
)


# ======================================================================
# CONFIGURATION
# ======================================================================

EXPECTED_ROWS = 75

FEATURES = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
]

LAT_CANDIDATES = [
    "latitude",
    "lat",
    "Latitude",
    "LATITUDE",
]

LON_CANDIDATES = [
    "longitude",
    "lon",
    "Longitude",
    "LONGITUDE",
]

LABEL_CANDIDATES = [
    "sargassum_label",
    "label",
    "target",
    "presence",
    "presence_absence",
]


# ======================================================================
# HELPERS
# ======================================================================

def banner(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def line():
    print("-" * 70)


def now_utc():
    return datetime.now(
        timezone.utc
    ).isoformat()


def normalize_name(value):
    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def find_column(df, candidates):
    mapping = {
        normalize_name(col): col
        for col in df.columns
    }

    for candidate in candidates:
        key = normalize_name(candidate)

        if key in mapping:
            return mapping[key]

    return None


def safe_numeric(series):
    return pd.to_numeric(
        series,
        errors="coerce"
    )


def coordinate_key(lat, lon):
    try:
        if pd.isna(lat) or pd.isna(lon):
            return None

        return (
            round(float(lat), 6),
            round(float(lon), 6),
        )

    except Exception:
        return None


def load_csv(path):
    if not path.exists():
        return None

    return pd.read_csv(
        path,
        low_memory=False
    )


# ======================================================================
# LOAD SOURCE DATA
# ======================================================================

def load_best_base_dataset():
    """
    Priority:
        1. Step 40
        2. Step 39
        3. Step 28

    Step 40 is preferred because it contains the newest SST recovery.
    """

    banner(
        "1. LOADING LATEST ENVIRONMENTAL DATA"
    )

    candidates = [
        (
            "STEP40",
            STEP40_FILE
        ),
        (
            "STEP39",
            STEP39_FILE
        ),
        (
            "STEP28",
            STEP28_FILE
        ),
    ]

    for source_name, path in candidates:

        if not path.exists():
            print(
                f"[NOT FOUND] {source_name}: {path}"
            )
            continue

        df = load_csv(path)

        if df is None:
            continue

        print(
            f"[FOUND] {source_name}"
        )

        print(
            f"File: {path}"
        )

        print(
            f"Rows: {len(df):,}"
        )

        print(
            f"Columns: {len(df.columns):,}"
        )

        return (
            df,
            source_name,
            path
        )

    raise FileNotFoundError(
        "No Step 40, Step 39, or Step 28 dataset was found."
    )


# ======================================================================
# LOAD ALTERNATIVE ENVIRONMENTAL SOURCE
# ======================================================================

def merge_feature_from_dataset(
    base_df,
    source_df,
    feature,
    base_lat,
    base_lon,
):
    """
    Copy only an existing real feature value from the source dataset
    when the exact target row/coordinate already corresponds.

    No spatial estimation is performed.
    """

    if source_df is None:
        return base_df, 0

    if feature not in source_df.columns:
        return base_df, 0

    source_lat = find_column(
        source_df,
        LAT_CANDIDATES
    )

    source_lon = find_column(
        source_df,
        LON_CANDIDATES
    )

    if source_lat is None or source_lon is None:
        return base_df, 0

    working = source_df.copy()

    working["_lat"] = safe_numeric(
        working[source_lat]
    )

    working["_lon"] = safe_numeric(
        working[source_lon]
    )

    working[feature] = safe_numeric(
        working[feature]
    )

    working = working[
        working["_lat"].notna()
        &
        working["_lon"].notna()
        &
        working[feature].notna()
    ].copy()

    if working.empty:
        return base_df, 0

    source_map = {}

    for _, row in working.iterrows():

        key = coordinate_key(
            row["_lat"],
            row["_lon"]
        )

        if key is None:
            continue

        if key not in source_map:
            source_map[key] = row[feature]

    recovered = 0

    for index in base_df.index:

        if pd.notna(
            base_df.at[
                index,
                feature
            ]
        ):
            continue

        key = coordinate_key(
            base_df.at[
                index,
                base_lat
            ],
            base_df.at[
                index,
                base_lon
            ]
        )

        if key in source_map:

            base_df.at[
                index,
                feature
            ] = source_map[key]

            recovered += 1

    return (
        base_df,
        recovered
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 41\n"
        "FINAL REAL ENVIRONMENTAL COMPLETENESS CHECK"
    )

    print(
        """
SCIENTIFIC SAFETY MODE

  Existing labels preserved
  Existing environmental values preserved
  Real environmental values only
  No labels created
  No negative labels created
  No guessed dates
  No synthetic values
  No imputation
  No interpolation
  No nearest-neighbour filling
  No missing -> zero
  No coordinates changed
  No ML training
"""
    )

    # ==================================================================
    # 1. LOAD BEST DATASET
    # ==================================================================

    (
        df,
        base_source,
        base_path
    ) = load_best_base_dataset()

    original_df = df.copy(
        deep=True
    )

    if len(df) != EXPECTED_ROWS:

        raise ValueError(
            f"Expected {EXPECTED_ROWS} rows, "
            f"but found {len(df)}."
        )

    # ==================================================================
    # 2. CORE COLUMNS
    # ==================================================================

    banner(
        "2. CORE COLUMN VALIDATION"
    )

    lat_col = find_column(
        df,
        LAT_CANDIDATES
    )

    lon_col = find_column(
        df,
        LON_CANDIDATES
    )

    label_col = find_column(
        df,
        LABEL_CANDIDATES
    )

    print(
        f"Latitude column : {lat_col}"
    )

    print(
        f"Longitude column: {lon_col}"
    )

    print(
        f"Label column    : {label_col}"
    )

    if lat_col is None:
        raise ValueError(
            "Latitude column missing."
        )

    if lon_col is None:
        raise ValueError(
            "Longitude column missing."
        )

    # ==================================================================
    # 3. LABEL SAFETY
    # ==================================================================

    banner(
        "3. LABEL SAFETY"
    )

    if label_col is not None:

        print(
            df[
                label_col
            ].value_counts(
                dropna=False
            )
        )

        original_labels = (
            df[
                label_col
            ].copy()
        )

    else:

        original_labels = None

    # ==================================================================
    # 4. ENSURE FEATURE COLUMNS
    # ==================================================================

    banner(
        "4. CHECKING ENVIRONMENTAL FEATURES"
    )

    for feature in FEATURES:

        if feature not in df.columns:

            df[feature] = np.nan

        df[feature] = safe_numeric(
            df[feature]
        )

        available = int(
            df[feature].notna().sum()
        )

        missing = int(
            df[feature].isna().sum()
        )

        infinite = int(
            np.isinf(
                df[feature].to_numpy(
                    dtype=float
                )
            ).sum()
        )

        print(
            f"{feature:<18}"
            f"available={available:3d} "
            f"missing={missing:3d} "
            f"infinite={infinite}"
        )

    # ==================================================================
    # 5. OPTIONAL FEATURE RECOVERY FROM STEP 39
    # ==================================================================

    banner(
        "5. CROSS-CHECKING STEP 39 REAL ENVIRONMENTAL VALUES"
    )

    step39 = load_csv(
        STEP39_FILE
    )

    if step39 is not None:

        print(
            f"Step 39 rows: {len(step39):,}"
        )

        for feature in [
            "chlorophyll",
            "current_speed",
            "Kd_490",
        ]:

            before = int(
                df[feature].notna().sum()
            )

            (
                df,
                recovered
            ) = merge_feature_from_dataset(
                df,
                step39,
                feature,
                lat_col,
                lon_col
            )

            after = int(
                df[feature].notna().sum()
            )

            print(
                f"{feature:<18}"
                f"before={before:3d} "
                f"step39_same_coordinate={recovered:3d} "
                f"after={after:3d}"
            )

    else:

        print(
            "[INFO] Step 39 dataset not found."
        )

    # ==================================================================
    # 6. RE-CHECK FEATURE STATUS
    # ==================================================================

    banner(
        "6. FINAL FEATURE COUNTS"
    )

    feature_counts = {}

    for feature in FEATURES:

        available = int(
            df[feature].notna().sum()
        )

        missing = int(
            df[feature].isna().sum()
        )

        infinite = int(
            np.isinf(
                df[feature].to_numpy(
                    dtype=float
                )
            ).sum()
        )

        feature_counts[
            feature
        ] = {
            "available": available,
            "missing": missing,
            "infinite": infinite,
        }

        print(
            f"{feature:<18}"
            f"available={available:3d} "
            f"missing={missing:3d} "
            f"infinite={infinite}"
        )

        if infinite > 0:

            raise RuntimeError(
                f"Infinite values detected in {feature}."
            )

    # ==================================================================
    # 7. ROW-LEVEL COMPLETENESS
    # ==================================================================

    banner(
        "7. ROW-LEVEL ENVIRONMENTAL COMPLETENESS"
    )

    complete_mask = (
        df[
            FEATURES
        ]
        .notna()
        .all(axis=1)
    )

    complete_count = int(
        complete_mask.sum()
    )

    any_feature_mask = (
        df[
            FEATURES
        ]
        .notna()
        .any(axis=1)
    )

    any_feature_count = int(
        any_feature_mask.sum()
    )

    print(
        f"Targets with any environmental feature: "
        f"{any_feature_count}/{EXPECTED_ROWS}"
    )

    print(
        f"Targets with all four features       : "
        f"{complete_count}/{EXPECTED_ROWS}"
    )

    print(
        f"Targets missing one or more features : "
        f"{EXPECTED_ROWS - complete_count}/{EXPECTED_ROWS}"
    )

    # ==================================================================
    # 8. ROW STATUS TABLE
    # ==================================================================

    banner(
        "8. BUILDING TARGET-LEVEL STATUS"
    )

    row_status_rows = []

    for index in df.index:

        target_row = int(index) + 1

        row = {
            "target_row": target_row,
            "latitude": df.at[
                index,
                lat_col
            ],
            "longitude": df.at[
                index,
                lon_col
            ],
        }

        for feature in FEATURES:

            value = df.at[
                index,
                feature
            ]

            row[
                f"{feature}_available"
            ] = pd.notna(value)

        row[
            "all_four_features"
        ] = bool(
            complete_mask.loc[index]
        )

        row[
            "missing_feature_count"
        ] = int(
            df.loc[
                index,
                FEATURES
            ].isna().sum()
        )

        missing_features = [
            feature
            for feature in FEATURES
            if pd.isna(
                df.at[
                    index,
                    feature
                ]
            )
        ]

        row[
            "missing_features"
        ] = ",".join(
            missing_features
        )

        row_status_rows.append(
            row
        )

    row_status_df = pd.DataFrame(
        row_status_rows
    )

    # ==================================================================
    # 9. DATA INTEGRITY CHECK
    # ==================================================================

    banner(
        "9. DATA INTEGRITY CHECK"
    )

    if len(df) != len(
        original_df
    ):

        raise RuntimeError(
            "Row count changed."
        )

    print(
        "[PASS] Row count preserved."
    )

    if not df[
        lat_col
    ].equals(
        original_df[
            lat_col
        ]
    ):

        raise RuntimeError(
            "Latitude values changed."
        )

    print(
        "[PASS] Latitude preserved."
    )

    if not df[
        lon_col
    ].equals(
        original_df[
            lon_col
        ]
    ):

        raise RuntimeError(
            "Longitude values changed."
        )

    print(
        "[PASS] Longitude preserved."
    )

    if (
        label_col is not None
        and original_labels is not None
    ):

        if not df[
            label_col
        ].equals(
            original_labels
        ):

            raise RuntimeError(
                "Existing labels changed."
            )

        print(
            "[PASS] Existing labels preserved."
        )

    # ==================================================================
    # 10. CHECK ORIGINAL ENVIRONMENTAL VALUES
    # ==================================================================

    banner(
        "10. EXISTING ENVIRONMENTAL VALUE PRESERVATION"
    )

    for feature in FEATURES:

        if feature not in original_df.columns:
            continue

        original_available = (
            original_df[
                feature
            ].notna()
        )

        changed = 0

        for index in df.index:

            if not original_available.loc[
                index
            ]:

                continue

            old = pd.to_numeric(
                pd.Series(
                    [
                        original_df.at[
                            index,
                            feature
                        ]
                    ]
                ),
                errors="coerce"
            ).iloc[0]

            new = pd.to_numeric(
                pd.Series(
                    [
                        df.at[
                            index,
                            feature
                        ]
                    ]
                ),
                errors="coerce"
            ).iloc[0]

            if pd.isna(old):
                continue

            if pd.isna(new):

                changed += 1
                continue

            if not np.isclose(
                float(old),
                float(new),
                equal_nan=True
            ):

                changed += 1

        print(
            f"{feature:<18}"
            f"changed={changed}"
        )

        if changed != 0:

            raise RuntimeError(
                f"Existing {feature} "
                "values were changed."
            )

    print(
        "[PASS] Existing environmental values preserved."
    )

    # ==================================================================
    # 11. SAVE DATASET
    # ==================================================================

    banner(
        "11. SAVING STEP 41 DATASET"
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"[SAVED] {OUTPUT_FILE}"
    )

    # ==================================================================
    # 12. SAVE ROW STATUS
    # ==================================================================

    row_status_df.to_csv(
        ROW_STATUS_FILE,
        index=False
    )

    print(
        f"[SAVED] {ROW_STATUS_FILE}"
    )

    # ==================================================================
    # 13. BUILD REPORT
    # ==================================================================

    banner(
        "12. BUILDING COMPLETENESS REPORT"
    )

    report_rows = []

    for feature in FEATURES:

        report_rows.append(
            {
                "feature": feature,
                "available_rows":
                    feature_counts[
                        feature
                    ]["available"],
                "missing_rows":
                    feature_counts[
                        feature
                    ]["missing"],
                "infinite_rows":
                    feature_counts[
                        feature
                    ]["infinite"],
                "completeness_percent":
                    round(
                        100.0
                        *
                        feature_counts[
                            feature
                        ]["available"]
                        /
                        EXPECTED_ROWS,
                        2
                    ),
            }
        )

    report_rows.extend(
        [
            {
                "feature":
                    "ALL_FOUR_FEATURES",
                "available_rows":
                    complete_count,
                "missing_rows":
                    EXPECTED_ROWS
                    -
                    complete_count,
                "infinite_rows":
                    0,
                "completeness_percent":
                    round(
                        100.0
                        *
                        complete_count
                        /
                        EXPECTED_ROWS,
                        2
                    ),
            },
            {
                "feature":
                    "ANY_FEATURE",
                "available_rows":
                    any_feature_count,
                "missing_rows":
                    EXPECTED_ROWS
                    -
                    any_feature_count,
                "infinite_rows":
                    0,
                "completeness_percent":
                    round(
                        100.0
                        *
                        any_feature_count
                        /
                        EXPECTED_ROWS,
                        2
                    ),
            },
        ]
    )

    report_df = pd.DataFrame(
        report_rows
    )

    report_df.to_csv(
        REPORT_FILE,
        index=False
    )

    print(
        f"[SAVED] {REPORT_FILE}"
    )

    # ==================================================================
    # 14. ML ENVIRONMENTAL READINESS ONLY
    # ==================================================================

    banner(
        "13. ENVIRONMENTAL READINESS"
    )

    environmental_ready = (
        complete_count > 0
    )

    all_complete = (
        complete_count
        ==
        EXPECTED_ROWS
    )

    if all_complete:

        environmental_status = (
            "ALL_75_ENVIRONMENTALLY_COMPLETE"
        )

        print(
            "[PASS] All 75 targets have all four "
            "environmental features."
        )

    elif environmental_ready:

        environmental_status = (
            "PARTIALLY_ENVIRONMENTALLY_COMPLETE"
        )

        print(
            "[INFO] Some targets have all four "
            "environmental features."
        )

        print(
            "Those rows can be reviewed for the "
            "next scientifically controlled step."
        )

    else:

        environmental_status = (
            "NO_COMPLETE_ENVIRONMENTAL_ROWS"
        )

        print(
            "[FAIL] No target has all four "
            "environmental features."
        )

    # ==================================================================
    # 15. IMPORTANT NEGATIVE-LABEL STATUS
    # ==================================================================

    banner(
        "14. NEGATIVE LABEL STATUS"
    )

    negative_count = 0
    positive_count = 0

    if label_col is not None:

        labels = pd.to_numeric(
            df[
                label_col
            ],
            errors="coerce"
        )

        positive_count = int(
            (
                labels == 1
            ).sum()
        )

        negative_count = int(
            (
                labels == 0
            ).sum()
        )

    print(
        f"Positive labels: {positive_count}"
    )

    print(
        f"Negative labels: {negative_count}"
    )

    if negative_count == 0:

        print(
            "[IMPORTANT] No verified real negative "
            "labels are present."
        )

        print(
            "ML training remains blocked."
        )

    else:

        print(
            "[INFO] Real negative labels are present."
        )

    # ==================================================================
    # 16. FINAL STATUS JSON
    # ==================================================================

    banner(
        "15. SAVING STEP 41 STATUS"
    )

    status = {

        "step": 41,

        "step_name":
            "FINAL REAL ENVIRONMENTAL "
            "COMPLETENESS CHECK",

        "timestamp_utc":
            now_utc(),

        "base_input":
            str(base_path),

        "base_source":
            base_source,

        "targets":
            EXPECTED_ROWS,

        "feature_counts":
            feature_counts,

        "targets_with_any_environmental_feature":
            any_feature_count,

        "targets_with_all_four_environmental_features":
            complete_count,

        "all_75_environmentally_complete":
            bool(all_complete),

        "environmental_status":
            environmental_status,

        "positive_labels":
            positive_count,

        "negative_labels":
            negative_count,

        "ml_training_allowed":
            False,

        "scientific_safety":
            {
                "labels_created":
                    False,

                "negative_labels_created":
                    False,

                "dates_created":
                    False,

                "dates_guessed":
                    False,

                "synthetic_values":
                    False,

                "random_values":
                    False,

                "imputation":
                    False,

                "interpolation":
                    False,

                "nearest_neighbour_filling":
                    False,

                "missing_to_zero":
                    False,

                "coordinates_changed":
                    False,

                "existing_labels_changed":
                    False,

                "existing_environmental_values_overwritten":
                    False,

                "ml_training":
                    False,
            },

        "outputs":
            {
                "dataset":
                    str(OUTPUT_FILE),

                "report":
                    str(REPORT_FILE),

                "row_status":
                    str(ROW_STATUS_FILE),

                "status":
                    str(STATUS_FILE),
            },
    }

    with open(
        STATUS_FILE,
        "w",
        encoding="utf-8"
    ) as handle:

        json.dump(
            status,
            handle,
            indent=2
        )

    print(
        f"[SAVED] {STATUS_FILE}"
    )

    # ==================================================================
    # 17. FINAL
    # ==================================================================

    banner(
        "STEP 41 FINAL SCIENTIFIC STATUS"
    )

    print(
        f"Targets                         : "
        f"{EXPECTED_ROWS}"
    )

    print(
        f"Targets with any feature       : "
        f"{any_feature_count}/{EXPECTED_ROWS}"
    )

    print(
        f"Targets with all 4 features   : "
        f"{complete_count}/{EXPECTED_ROWS}"
    )

    print(
        f"Positive labels                : "
        f"{positive_count}"
    )

    print(
        f"Negative labels                : "
        f"{negative_count}"
    )

    print()
    print(
        "Existing labels preserved      : YES"
    )
    print(
        "New labels created             : NO"
    )
    print(
        "Negative labels created        : NO"
    )
    print(
        "Dates guessed                  : NO"
    )
    print(
        "Synthetic values               : NO"
    )
    print(
        "Imputation                     : NO"
    )
    print(
        "Interpolation                  : NO"
    )
    print(
        "Missing -> zero                : NO"
    )
    print(
        "Coordinates changed            : NO"
    )
    print(
        "ML training                    : NO"
    )

    print()

    if all_complete:

        print(
            "RESULT: ALL 75 TARGETS HAVE "
            "REAL ENVIRONMENTAL FEATURES"
        )

        if negative_count > 0:

            print(
                "Environmental completeness passes."
            )

        else:

            print(
                "Environmental completeness passes, "
                "but real negative-label verification "
                "is still required before ML."
            )

    elif complete_count > 0:

        print(
            "RESULT: SOME TARGETS HAVE ALL FOUR "
            "ENVIRONMENTAL FEATURES"
        )

        print(
            "Further filtering/ML dataset construction "
            "must be scientifically controlled."
        )

    else:

        print(
            "RESULT: NO COMPLETE FOUR-FEATURE TARGETS"
        )

        print(
            "ML training must NOT begin."
        )

    print()
    print("=" * 70)
    print(
        "STEP 41 COMPLETE"
    )
    print("=" * 70)

    return 0


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    try:

        sys.exit(
            main()
        )

    except KeyboardInterrupt:

        print(
            "\n[STOPPED] Step 41 interrupted."
        )

        sys.exit(1)

    except Exception as exc:

        print()
        print(
            "[ERROR] Step 41 failed:"
        )

        print(
            str(exc)
        )

        sys.exit(1)