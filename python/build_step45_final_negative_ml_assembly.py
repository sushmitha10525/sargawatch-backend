"""
======================================================================
SARGAWATCH STEP 45
FINAL NEGATIVE + ML DATASET ASSEMBLY
======================================================================

PURPOSE
-------
Build the final scientifically valid ML candidate dataset using:

    POSITIVE CLASS
        Step 39 verified positive records

    NEGATIVE CLASS
        Step 42.3 explicitly verified GBIF ABSENT records

    ENVIRONMENTAL VALUES
        Existing real environmental values from:
            Step 39
            Step 43
            Step 43.1
            Step 43.3

STEP 45 DOES NOT:
-----------------
1. Create labels.
2. Create negative labels.
3. Turn missing records into negatives.
4. Turn no-record into negatives.
5. Create random negatives.
6. Create synthetic negatives.
7. Create synthetic environmental values.
8. Impute missing values.
9. Interpolate values.
10. Perform nearest-neighbour filling.
11. Perform spatial averaging.
12. Increase the 15 km spatial rule.
13. Change Step 39.
14. Change Step 42.3.
15. Change Step 43 datasets.
16. Train an ML model.

SCIENTIFIC ML RULE
------------------
A row enters the final ML candidate dataset ONLY when:

    latitude is valid
    longitude is valid
    sargassum_label is valid
    chlorophyll is finite
    sst is finite
    current_speed is finite
    Kd_490 is finite

Both classes must be present.

Therefore:

    class 1 complete rows > 0
    AND
    class 0 complete rows > 0

are required before ML training.

IMPORTANT
---------
If there are no complete verified negative records, the script
must report BLOCKED.

It must NOT manufacture a solution.

INPUTS
------
processed_data/
    step39_historical_environmental_spatial_alignment.csv

    step42_3_verified_gbif_negative_labels.csv

    step43_negative_environmental_feature_recovery.csv

    step43_1_negative_targeted_source_recovery.csv

    step43_3_alternative_negative_source_recovery.csv

OUTPUTS
-------
processed_data/
    step45_final_ml_candidate_dataset.csv

    step45_complete_positive_records.csv

    step45_complete_verified_negative_records.csv

    step45_negative_assembly_audit.csv

    step45_ml_readiness_report.csv

    step45_ml_readiness_status.json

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

STEP39_FILE = (
    PROCESSED_DIR
    / "step39_historical_environmental_spatial_alignment.csv"
)

STEP42_3_FILE = (
    PROCESSED_DIR
    / "step42_3_verified_gbif_negative_labels.csv"
)

STEP43_FILE = (
    PROCESSED_DIR
    / "step43_negative_environmental_feature_recovery.csv"
)

STEP43_1_FILE = (
    PROCESSED_DIR
    / "step43_1_negative_targeted_source_recovery.csv"
)

STEP43_3_FILE = (
    PROCESSED_DIR
    / "step43_3_alternative_negative_source_recovery.csv"
)


OUTPUT_ML_FILE = (
    PROCESSED_DIR
    / "step45_final_ml_candidate_dataset.csv"
)

OUTPUT_POSITIVE_FILE = (
    PROCESSED_DIR
    / "step45_complete_positive_records.csv"
)

OUTPUT_NEGATIVE_FILE = (
    PROCESSED_DIR
    / "step45_complete_verified_negative_records.csv"
)

OUTPUT_AUDIT_FILE = (
    PROCESSED_DIR
    / "step45_negative_assembly_audit.csv"
)

OUTPUT_REPORT_FILE = (
    PROCESSED_DIR
    / "step45_ml_readiness_report.csv"
)

OUTPUT_STATUS_FILE = (
    PROCESSED_DIR
    / "step45_ml_readiness_status.json"
)


# ======================================================================
# SCIENTIFIC CONFIGURATION
# ======================================================================

FEATURES = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
]

EXPECTED_POSITIVE_COUNT = 75

EXPECTED_VERIFIED_NEGATIVE_COUNT = 2

REQUIRED_LABELS = [0, 1]

LATITUDE_CANDIDATES = [
    "latitude",
    "decimalLatitude",
    "_latitude",
    "lat",
]

LONGITUDE_CANDIDATES = [
    "longitude",
    "decimalLongitude",
    "_longitude",
    "lon",
]

LABEL_CANDIDATES = [
    "sargassum_label",
    "label",
    "class",
]

NEGATIVE_ID_CANDIDATES = [
    "negative_id",
    "gbifID",
    "gbif_id",
    "key",
    "id",
    "identifier",
]

REQUIRED_ML_COLUMNS = [
    "latitude",
    "longitude",
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
    "sargassum_label",
]

MIN_COMPLETE_POSITIVES = 1
MIN_COMPLETE_NEGATIVES = 1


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


def utc_now():
    return datetime.now(timezone.utc).isoformat()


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
        normalize_name(column): column
        for column in df.columns
    }

    for candidate in candidates:
        key = normalize_name(candidate)

        if key in mapping:
            return mapping[key]

    return None


def to_numeric(series):
    return pd.to_numeric(
        series,
        errors="coerce",
    )


def finite_array(series):
    return to_numeric(
        series
    ).to_numpy(
        dtype=float,
        na_value=np.nan,
    )


def safe_float(value):
    try:
        result = float(value)

        if not np.isfinite(result):
            return np.nan

        return result

    except (TypeError, ValueError):
        return np.nan


def file_exists(path):
    return path.exists() and path.is_file()


def choose_latest_existing_file(paths):
    for path in paths:
        if file_exists(path):
            return path
    return None


# ======================================================================
# LOAD STEP 39 POSITIVE DATA
# ======================================================================

def load_step39():

    banner(
        "1. LOADING STEP 39 POSITIVE DATA"
    )

    if not file_exists(STEP39_FILE):
        raise FileNotFoundError(
            f"Step 39 file not found:\n{STEP39_FILE}"
        )

    df = pd.read_csv(
        STEP39_FILE,
        low_memory=False,
    )

    print(
        f"Rows loaded   : {len(df)}"
    )

    print(
        f"Columns loaded: {len(df.columns)}"
    )

    if len(df) != EXPECTED_POSITIVE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_POSITIVE_COUNT} Step 39 rows "
            f"but found {len(df)}."
        )

    label_col = find_column(
        df,
        LABEL_CANDIDATES,
    )

    if label_col is None:
        raise ValueError(
            "Step 39 label column not found."
        )

    df["sargassum_label"] = to_numeric(
        df[label_col]
    )

    positive_count = int(
        (df["sargassum_label"] == 1).sum()
    )

    negative_count = int(
        (df["sargassum_label"] == 0).sum()
    )

    invalid_count = int(
        (~df["sargassum_label"].isin([0, 1])).sum()
    )

    print(
        f"Label column  : {label_col}"
    )

    print(
        f"Positive labels: {positive_count}"
    )

    print(
        f"Negative labels: {negative_count}"
    )

    print(
        f"Invalid labels : {invalid_count}"
    )

    if positive_count != EXPECTED_POSITIVE_COUNT:
        raise ValueError(
            "Step 39 does not contain the expected 75 positive records."
        )

    if negative_count != 0:
        raise ValueError(
            "Step 39 unexpectedly contains class-0 records."
        )

    if invalid_count != 0:
        raise ValueError(
            "Step 39 contains invalid labels."
        )

    return df


# ======================================================================
# LOAD VERIFIED NEGATIVES
# ======================================================================

def load_step42_3_negatives():

    banner(
        "2. LOADING VERIFIED STEP 42.3 NEGATIVES"
    )

    if not file_exists(STEP42_3_FILE):
        raise FileNotFoundError(
            f"Step 42.3 file not found:\n{STEP42_3_FILE}"
        )

    negatives = pd.read_csv(
        STEP42_3_FILE,
        low_memory=False,
    )

    print(
        f"Verified negative rows: {len(negatives)}"
    )

    if len(negatives) == 0:
        raise ValueError(
            "Step 42.3 contains no verified negatives."
        )

    label_col = find_column(
        negatives,
        LABEL_CANDIDATES,
    )

    if label_col is None:
        raise ValueError(
            "Step 42.3 label column not found."
        )

    negatives["sargassum_label"] = to_numeric(
        negatives[label_col]
    )

    class_zero = int(
        (negatives["sargassum_label"] == 0).sum()
    )

    class_one = int(
        (negatives["sargassum_label"] == 1).sum()
    )

    invalid = int(
        (
            ~negatives[
                "sargassum_label"
            ].isin([0, 1])
        ).sum()
    )

    print(
        f"Class-0 labels: {class_zero}"
    )

    print(
        f"Class-1 labels: {class_one}"
    )

    print(
        f"Invalid labels: {invalid}"
    )

    if class_zero == 0:
        raise ValueError(
            "No verified class-0 labels found."
        )

    if class_one != 0:
        raise ValueError(
            "Step 42.3 unexpectedly contains class-1 records."
        )

    if invalid != 0:
        raise ValueError(
            "Step 42.3 contains invalid labels."
        )

    return negatives


# ======================================================================
# NEGATIVE IDENTIFIER
# ======================================================================

def add_negative_identifier(df):

    id_col = find_column(
        df,
        NEGATIVE_ID_CANDIDATES,
    )

    if id_col is None:

        print(
            "[WARNING] No explicit negative identifier column found."
        )

        df["_assembly_negative_id"] = (
            np.arange(len(df))
            .astype(str)
        )

    else:

        df["_assembly_negative_id"] = (
            df[id_col]
            .astype(str)
            .str.strip()
        )

    return df


# ======================================================================
# ENSURE FEATURE COLUMNS
# ======================================================================

def ensure_feature_columns(df):

    for feature in FEATURES:

        if feature not in df.columns:
            df[feature] = np.nan

    return df


# ======================================================================
# MERGE ONE RECOVERY FILE INTO NEGATIVES
# ======================================================================

def merge_recovery_file(
    negatives,
    recovery_path,
    stage_name,
):

    if not file_exists(recovery_path):

        print(
            f"[SKIP] {stage_name} file not found."
        )

        return negatives

    print(
        f"[FOUND] {stage_name}:"
    )

    print(
        f"        {recovery_path}"
    )

    recovery = pd.read_csv(
        recovery_path,
        low_memory=False,
    )

    print(
        f"        rows={len(recovery)}"
    )

    recovery = ensure_feature_columns(
        recovery
    )

    recovery = add_negative_identifier(
        recovery
    )

    recovery = recovery[
        [
            "_assembly_negative_id",
            *FEATURES,
        ]
    ].copy()

    recovery = recovery.drop_duplicates(
        "_assembly_negative_id",
        keep="last",
    )

    recovery = recovery.set_index(
        "_assembly_negative_id"
    )

    imported = 0

    for index in negatives.index:

        negative_id = negatives.at[
            index,
            "_assembly_negative_id",
        ]

        if negative_id not in recovery.index:
            continue

        for feature in FEATURES:

            current_value = safe_float(
                negatives.at[
                    index,
                    feature,
                ]
            )

            incoming_value = safe_float(
                recovery.loc[
                    negative_id,
                    feature,
                ]
            )

            # ----------------------------------------------------------
            # IMPORTANT:
            # Never replace an existing real value.
            # Only fill an empty environmental field using another
            # previously generated real recovery output.
            # ----------------------------------------------------------

            if (
                pd.isna(current_value)
                and
                pd.notna(incoming_value)
            ):

                negatives.at[
                    index,
                    feature,
                ] = incoming_value

                imported += 1

    print(
        f"        real values imported={imported}"
    )

    return negatives


# ======================================================================
# BUILD NEGATIVE RECOVERY CHAIN
# ======================================================================

def build_negative_chain(negatives):

    banner(
        "3. MERGING EXISTING REAL NEGATIVE RECOVERY CHAIN"
    )

    negatives = ensure_feature_columns(
        negatives
    )

    negatives = add_negative_identifier(
        negatives
    )

    recovery_files = [
        (
            STEP43_FILE,
            "STEP 43",
        ),
        (
            STEP43_1_FILE,
            "STEP 43.1",
        ),
        (
            STEP43_3_FILE,
            "STEP 43.3",
        ),
    ]

    for path, stage_name in recovery_files:

        negatives = merge_recovery_file(
            negatives,
            path,
            stage_name,
        )

    return negatives


# ======================================================================
# AUDIT NEGATIVES
# ======================================================================

def audit_negative_records(
    negatives,
):

    banner(
        "4. NEGATIVE ENVIRONMENTAL COMPLETENESS AUDIT"
    )

    audit_rows = []

    complete_count = 0

    for index, row in negatives.iterrows():

        negative_id = row[
            "_assembly_negative_id"
        ]

        feature_status = {}

        complete = True

        for feature in FEATURES:

            value = safe_float(
                row[feature]
            )

            is_real_finite = (
                pd.notna(value)
                and
                np.isfinite(value)
            )

            feature_status[
                feature
            ] = bool(
                is_real_finite
            )

            if not is_real_finite:
                complete = False

        label = safe_float(
            row["sargassum_label"]
        )

        lat_col = find_column(
            negatives,
            LATITUDE_CANDIDATES,
        )

        lon_col = find_column(
            negatives,
            LONGITUDE_CANDIDATES,
        )

        latitude = (
            safe_float(
                row[lat_col]
            )
            if lat_col is not None
            else np.nan
        )

        longitude = (
            safe_float(
                row[lon_col]
            )
            if lon_col is not None
            else np.nan
        )

        coordinate_valid = (
            pd.notna(latitude)
            and
            pd.notna(longitude)
            and
            -90.0 <= latitude <= 90.0
            and
            -180.0 <= longitude <= 180.0
        )

        if not coordinate_valid:
            complete = False

        if label != 0:
            complete = False

        if complete:
            complete_count += 1

        audit_rows.append(
            {
                "negative_id":
                    negative_id,

                "label":
                    label,

                "latitude":
                    latitude,

                "longitude":
                    longitude,

                "chlorophyll":
                    feature_status[
                        "chlorophyll"
                    ],

                "sst":
                    feature_status[
                        "sst"
                    ],

                "current_speed":
                    feature_status[
                        "current_speed"
                    ],

                "Kd_490":
                    feature_status[
                        "Kd_490"
                    ],

                "coordinates_valid":
                    coordinate_valid,

                "complete_for_ml":
                    complete,
            }
        )

        print(
            f"negative={negative_id} "
            f"chlorophyll="
            f"{'YES' if feature_status['chlorophyll'] else 'NO'} "
            f"sst="
            f"{'YES' if feature_status['sst'] else 'NO'} "
            f"current="
            f"{'YES' if feature_status['current_speed'] else 'NO'} "
            f"Kd_490="
            f"{'YES' if feature_status['Kd_490'] else 'NO'} "
            f"complete="
            f"{'YES' if complete else 'NO'}"
        )

    print()
    print(
        f"Complete verified negatives: "
        f"{complete_count}/{len(negatives)}"
    )

    return (
        pd.DataFrame(audit_rows),
        complete_count,
    )


# ======================================================================
# COMPLETE POSITIVE DATASET
# ======================================================================

def build_complete_positive_dataset(
    positives,
):

    banner(
        "5. BUILDING COMPLETE POSITIVE RECORDS"
    )

    positives = ensure_feature_columns(
        positives
    )

    labels = to_numeric(
        positives[
            "sargassum_label"
        ]
    )

    label_mask = (
        labels == 1
    )

    coordinate_col_lat = find_column(
        positives,
        LATITUDE_CANDIDATES,
    )

    coordinate_col_lon = find_column(
        positives,
        LONGITUDE_CANDIDATES,
    )

    if (
        coordinate_col_lat is None
        or
        coordinate_col_lon is None
    ):
        raise ValueError(
            "Latitude/longitude columns missing from Step 39."
        )

    lat = to_numeric(
        positives[
            coordinate_col_lat
        ]
    )

    lon = to_numeric(
        positives[
            coordinate_col_lon
        ]
    )

    coordinate_mask = (
        lat.notna()
        &
        lon.notna()
        &
        lat.between(-90, 90)
        &
        lon.between(-180, 180)
    )

    feature_mask = pd.Series(
        True,
        index=positives.index,
    )

    for feature in FEATURES:

        values = finite_array(
            positives[feature]
        )

        feature_mask = (
            feature_mask
            &
            pd.Series(
                np.isfinite(values),
                index=positives.index,
            )
        )

    complete_mask = (
        label_mask
        &
        coordinate_mask
        &
        feature_mask
    )

    complete = positives.loc[
        complete_mask
    ].copy()

    print(
        f"Complete positive records: "
        f"{len(complete)}/{len(positives)}"
    )

    return complete


# ======================================================================
# COMPLETE NEGATIVE DATASET
# ======================================================================

def build_complete_negative_dataset(
    negatives,
):

    banner(
        "6. BUILDING COMPLETE VERIFIED NEGATIVE RECORDS"
    )

    negatives = ensure_feature_columns(
        negatives
    )

    label_mask = (
        to_numeric(
            negatives[
                "sargassum_label"
            ]
        )
        == 0
    )

    lat_col = find_column(
        negatives,
        LATITUDE_CANDIDATES,
    )

    lon_col = find_column(
        negatives,
        LONGITUDE_CANDIDATES,
    )

    if (
        lat_col is None
        or
        lon_col is None
    ):
        raise ValueError(
            "Latitude/longitude columns missing from "
            "verified negative dataset."
        )

    lat = to_numeric(
        negatives[
            lat_col
        ]
    )

    lon = to_numeric(
        negatives[
            lon_col
        ]
    )

    coordinate_mask = (
        lat.notna()
        &
        lon.notna()
        &
        lat.between(-90, 90)
        &
        lon.between(-180, 180)
    )

    feature_mask = pd.Series(
        True,
        index=negatives.index,
    )

    for feature in FEATURES:

        values = finite_array(
            negatives[feature]
        )

        feature_mask = (
            feature_mask
            &
            pd.Series(
                np.isfinite(values),
                index=negatives.index,
            )
        )

    complete_mask = (
        label_mask
        &
        coordinate_mask
        &
        feature_mask
    )

    complete = negatives.loc[
        complete_mask
    ].copy()

    print(
        f"Complete verified negative records: "
        f"{len(complete)}/{len(negatives)}"
    )

    return complete


# ======================================================================
# BUILD FINAL ML DATASET
# ======================================================================

def build_ml_candidate_dataset(
    positive_complete,
    negative_complete,
):

    banner(
        "7. BUILDING FINAL ML CANDIDATE DATASET"
    )

    required_columns = [
        "latitude",
        "longitude",
        *FEATURES,
        "sargassum_label",
    ]

    pos_lat_col = find_column(
        positive_complete,
        LATITUDE_CANDIDATES,
    )

    pos_lon_col = find_column(
        positive_complete,
        LONGITUDE_CANDIDATES,
    )

    neg_lat_col = find_column(
        negative_complete,
        LATITUDE_CANDIDATES,
    )

    neg_lon_col = find_column(
        negative_complete,
        LONGITUDE_CANDIDATES,
    )

    if (
        pos_lat_col is None
        or pos_lon_col is None
    ):
        raise ValueError(
            "Positive coordinate columns could not be identified."
        )

    if (
        not negative_complete.empty
        and
        (
            neg_lat_col is None
            or
            neg_lon_col is None
        )
    ):
        raise ValueError(
            "Negative coordinate columns could not be identified."
        )

    def normalize_ml_frame(
        df,
        lat_col,
        lon_col,
    ):

        result = pd.DataFrame(
            index=df.index
        )

        result["latitude"] = to_numeric(
            df[lat_col]
        )

        result["longitude"] = to_numeric(
            df[lon_col]
        )

        for feature in FEATURES:

            result[feature] = to_numeric(
                df[feature]
            )

        result[
            "sargassum_label"
        ] = to_numeric(
            df[
                "sargassum_label"
            ]
        )

        return result

    frames = []

    if not positive_complete.empty:

        frames.append(
            normalize_ml_frame(
                positive_complete,
                pos_lat_col,
                pos_lon_col,
            )
        )

    if not negative_complete.empty:

        frames.append(
            normalize_ml_frame(
                negative_complete,
                neg_lat_col,
                neg_lon_col,
            )
        )

    if frames:

        candidate = pd.concat(
            frames,
            ignore_index=True,
        )

    else:

        candidate = pd.DataFrame(
            columns=required_columns
        )

    candidate = candidate[
        required_columns
    ]

    print(
        f"Candidate rows: {len(candidate)}"
    )

    class_1 = int(
        (
            candidate[
                "sargassum_label"
            ]
            == 1
        ).sum()
    )

    class_0 = int(
        (
            candidate[
                "sargassum_label"
            ]
            == 0
        ).sum()
    )

    print(
        f"Candidate class-1 rows: {class_1}"
    )

    print(
        f"Candidate class-0 rows: {class_0}"
    )

    return candidate


# ======================================================================
# FINAL CANDIDATE VALIDATION
# ======================================================================

def validate_final_candidate(
    candidate,
):

    banner(
        "8. FINAL ML CANDIDATE VALIDATION"
    )

    checks = []

    labels = to_numeric(
        candidate[
            "sargassum_label"
        ]
    )

    class_1 = int(
        (labels == 1).sum()
    )

    class_0 = int(
        (labels == 0).sum()
    )

    invalid_labels = int(
        (~labels.isin([0, 1])).sum()
    )

    checks.append(
        {
            "check":
                "both_classes_present",
            "status":
                (
                    "PASS"
                    if class_1 > 0 and class_0 > 0
                    else "FAIL"
                ),
            "details":
                (
                    f"class1={class_1}, "
                    f"class0={class_0}"
                ),
        }
    )

    print(
        f"Class-1 rows: {class_1}"
    )

    print(
        f"Class-0 rows: {class_0}"
    )

    if class_1 > 0 and class_0 > 0:

        print(
            "[PASS] Both classes are represented."
        )

    else:

        print(
            "[FAIL] Both classes are NOT represented."
        )

    checks.append(
        {
            "check":
                "invalid_labels",
            "status":
                (
                    "PASS"
                    if invalid_labels == 0
                    else "FAIL"
                ),
            "details":
                f"invalid_labels={invalid_labels}",
        }
    )

    print(
        f"Invalid labels: {invalid_labels}"
    )

    all_finite = True

    for feature in FEATURES:

        values = finite_array(
            candidate[feature]
        )

        feature_finite = bool(
            np.isfinite(values).all()
        )

        if not feature_finite:
            all_finite = False

        checks.append(
            {
                "check":
                    f"finite_{feature}",
                "status":
                    (
                        "PASS"
                        if feature_finite
                        else "FAIL"
                    ),
                "details":
                    (
                        "all finite"
                        if feature_finite
                        else
                        "missing or non-finite values present"
                    ),
            }
        )

        print(
            f"{feature:<18}"
            f"finite="
            f"{feature_finite}"
        )

    duplicate_count = int(
        candidate.duplicated().sum()
    )

    checks.append(
        {
            "check":
                "duplicate_rows",
            "status":
                (
                    "PASS"
                    if duplicate_count == 0
                    else "WARNING"
                ),
            "details":
                f"duplicate_rows={duplicate_count}",
        }
    )

    print(
        f"Duplicate complete rows: "
        f"{duplicate_count}"
    )

    required_columns_ok = all(
        column in candidate.columns
        for column in REQUIRED_ML_COLUMNS
    )

    checks.append(
        {
            "check":
                "required_columns",
            "status":
                (
                    "PASS"
                    if required_columns_ok
                    else "FAIL"
                ),
            "details":
                str(
                    list(candidate.columns)
                ),
        }
    )

    print(
        "Required ML columns present: "
        f"{required_columns_ok}"
    )

    ready = (
        class_1 >= MIN_COMPLETE_POSITIVES
        and
        class_0 >= MIN_COMPLETE_NEGATIVES
        and
        invalid_labels == 0
        and
        all_finite
        and
        required_columns_ok
        and
        duplicate_count == 0
    )

    if ready:

        decision = "APPROVED"

        reason = (
            "The final candidate dataset contains complete "
            "finite real environmental features for both "
            "verified classes."
        )

    else:

        decision = "BLOCKED"

        reasons = []

        if class_1 < MIN_COMPLETE_POSITIVES:
            reasons.append(
                "no complete positive records"
            )

        if class_0 < MIN_COMPLETE_NEGATIVES:
            reasons.append(
                "no complete verified negative records"
            )

        if invalid_labels != 0:
            reasons.append(
                "invalid labels"
            )

        if not all_finite:
            reasons.append(
                "missing or non-finite environmental values"
            )

        if not required_columns_ok:
            reasons.append(
                "required ML columns missing"
            )

        if duplicate_count != 0:
            reasons.append(
                "duplicate rows present"
            )

        reason = "; ".join(
            reasons
        )

    print()
    print(
        f"FINAL DECISION: {decision}"
    )

    print(
        f"Reason: {reason}"
    )

    return (
        decision,
        reason,
        checks,
        {
            "class_1": class_1,
            "class_0": class_0,
            "invalid_labels": invalid_labels,
            "all_features_finite": all_finite,
            "required_columns_ok": required_columns_ok,
            "duplicate_rows": duplicate_count,
        },
    )


# ======================================================================
# SAVE OUTPUTS
# ======================================================================

def save_outputs(
    positive_complete,
    negative_complete,
    candidate,
    audit_df,
    report_df,
    status,
):

    banner(
        "9. SAVING STEP 45 OUTPUTS"
    )

    positive_complete.to_csv(
        OUTPUT_POSITIVE_FILE,
        index=False,
    )

    print(
        f"[SAVED] {OUTPUT_POSITIVE_FILE}"
    )

    negative_complete.to_csv(
        OUTPUT_NEGATIVE_FILE,
        index=False,
    )

    print(
        f"[SAVED] {OUTPUT_NEGATIVE_FILE}"
    )

    candidate.to_csv(
        OUTPUT_ML_FILE,
        index=False,
    )

    print(
        f"[SAVED] {OUTPUT_ML_FILE}"
    )

    audit_df.to_csv(
        OUTPUT_AUDIT_FILE,
        index=False,
    )

    print(
        f"[SAVED] {OUTPUT_AUDIT_FILE}"
    )

    report_df.to_csv(
        OUTPUT_REPORT_FILE,
        index=False,
    )

    print(
        f"[SAVED] {OUTPUT_REPORT_FILE}"
    )

    with open(
        OUTPUT_STATUS_FILE,
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            status,
            handle,
            indent=2,
            default=str,
        )

    print(
        f"[SAVED] {OUTPUT_STATUS_FILE}"
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 45\n"
        "FINAL NEGATIVE + ML DATASET ASSEMBLY"
    )

    print(
        f"""
SCIENTIFIC SAFETY MODE

  Verified negatives ONLY
  Existing labels preserved

  Real environmental values ONLY

  No labels created
  No negative labels created
  No missing -> negative
  No no-record -> negative

  No synthetic values
  No imputation
  No interpolation
  No spatial averaging
  No nearest-neighbour filling
  No random negatives
  No threshold negatives

  No distance expansion

  ML training is NOT performed in Step 45
"""
    )

    # ==================================================================
    # STEP 39 POSITIVES
    # ==================================================================

    positives = load_step39()

    # ==================================================================
    # STEP 42.3 NEGATIVES
    # ==================================================================

    negatives = load_step42_3_negatives()

    # ==================================================================
    # NEGATIVE RECOVERY CHAIN
    # ==================================================================

    negatives = build_negative_chain(
        negatives
    )

    # ==================================================================
    # NEGATIVE AUDIT
    # ==================================================================

    (
        negative_audit_df,
        complete_negative_count,
    ) = audit_negative_records(
        negatives
    )

    # ==================================================================
    # POSITIVE COMPLETENESS
    # ==================================================================

    positive_complete = (
        build_complete_positive_dataset(
            positives
        )
    )

    # ==================================================================
    # NEGATIVE COMPLETENESS
    # ==================================================================

    negative_complete = (
        build_complete_negative_dataset(
            negatives
        )
    )

    # ==================================================================
    # BUILD FINAL CANDIDATE
    # ==================================================================

    candidate = (
        build_ml_candidate_dataset(
            positive_complete,
            negative_complete,
        )
    )

    # ==================================================================
    # VALIDATE FINAL CANDIDATE
    # ==================================================================

    (
        decision,
        reason,
        validation_checks,
        candidate_stats,
    ) = validate_final_candidate(
        candidate
    )

    # ==================================================================
    # FINAL REPORT
    # ==================================================================

    banner(
        "10. STEP 45 FINAL SCIENTIFIC STATUS"
    )

    print(
        f"Positive source records          : "
        f"{len(positives)}"
    )

    print(
        f"Complete positive records        : "
        f"{len(positive_complete)}"
    )

    print(
        f"Verified negative source records : "
        f"{len(negatives)}"
    )

    print(
        f"Complete verified negatives      : "
        f"{len(negative_complete)}"
    )

    print(
        f"Final ML candidate rows          : "
        f"{len(candidate)}"
    )

    print(
        f"Candidate class-1 rows           : "
        f"{candidate_stats['class_1']}"
    )

    print(
        f"Candidate class-0 rows           : "
        f"{candidate_stats['class_0']}"
    )

    print()
    print(
        "Scientific safety:"
    )

    print(
        "  Existing labels preserved      : YES"
    )

    print(
        "  New labels created             : NO"
    )

    print(
        "  Negative labels created        : NO"
    )

    print(
        "  Synthetic environmental values : NO"
    )

    print(
        "  Imputation                     : NO"
    )

    print(
        "  Interpolation                  : NO"
    )

    print(
        "  Missing -> zero                : NO"
    )

    print(
        "  Random negatives               : NO"
    )

    print(
        "  Threshold negatives            : NO"
    )

    print(
        "  Distance expanded              : NO"
    )

    print(
        "  ML training performed          : NO"
    )

    # ==================================================================
    # REPORT ROWS
    # ==================================================================

    report_rows = [

        {
            "check":
                "complete_positive_records",

            "value":
                len(positive_complete),

            "status":
                (
                    "PASS"
                    if len(positive_complete) >= 1
                    else "FAIL"
                ),
        },

        {
            "check":
                "complete_verified_negative_records",

            "value":
                len(negative_complete),

            "status":
                (
                    "PASS"
                    if len(negative_complete) >= 1
                    else "FAIL"
                ),
        },

        {
            "check":
                "final_candidate_rows",

            "value":
                len(candidate),

            "status":
                (
                    "PASS"
                    if len(candidate) > 0
                    else "FAIL"
                ),
        },

        {
            "check":
                "candidate_class_1",

            "value":
                candidate_stats[
                    "class_1"
                ],

            "status":
                (
                    "PASS"
                    if candidate_stats[
                        "class_1"
                    ] > 0
                    else "FAIL"
                ),
        },

        {
            "check":
                "candidate_class_0",

            "value":
                candidate_stats[
                    "class_0"
                ],

            "status":
                (
                    "PASS"
                    if candidate_stats[
                        "class_0"
                    ] > 0
                    else "FAIL"
                ),
        },

        {
            "check":
                "final_ml_readiness",

            "value":
                decision,

            "status":
                decision,

            "reason":
                reason,
        },
    ]

    # ==================================================================
    # STATUS JSON
    # ==================================================================

    status = {

        "step":
            45,

        "step_name":
            "FINAL NEGATIVE + ML DATASET ASSEMBLY",

        "timestamp_utc":
            utc_now(),

        "source_records":
            {
                "positive_step39":
                    int(len(positives)),

                "verified_negative_step42_3":
                    int(len(negatives)),
            },

        "complete_records":
            {
                "positive":
                    int(len(positive_complete)),

                "verified_negative":
                    int(len(negative_complete)),
            },

        "final_candidate":
            {
                "rows":
                    int(len(candidate)),

                "class_1":
                    int(
                        candidate_stats[
                            "class_1"
                        ]
                    ),

                "class_0":
                    int(
                        candidate_stats[
                            "class_0"
                        ]
                    ),
            },

        "decision":
            decision,

        "decision_reason":
            reason,

        "validation":
            candidate_stats,

        "scientific_safety":
            {
                "labels_created":
                    False,

                "negative_labels_created":
                    False,

                "synthetic_values":
                    False,

                "random_negatives":
                    False,

                "threshold_negatives":
                    False,

                "missing_as_negative":
                    False,

                "no_record_as_negative":
                    False,

                "imputation":
                    False,

                "interpolation":
                    False,

                "nearest_neighbour_filling":
                    False,

                "spatial_averaging":
                    False,

                "distance_expanded":
                    False,

                "step39_modified":
                    False,

                "step42_3_modified":
                    False,

                "step43_modified":
                    False,

                "step43_1_modified":
                    False,

                "step43_3_modified":
                    False,

                "ml_training":
                    False,
            },

        "inputs":
            {
                "step39":
                    str(STEP39_FILE),

                "step42_3":
                    str(STEP42_3_FILE),

                "step43":
                    str(STEP43_FILE),

                "step43_1":
                    str(STEP43_1_FILE),

                "step43_3":
                    str(STEP43_3_FILE),
            },

        "outputs":
            {
                "ml_candidate":
                    str(OUTPUT_ML_FILE),

                "complete_positive":
                    str(OUTPUT_POSITIVE_FILE),

                "complete_negative":
                    str(OUTPUT_NEGATIVE_FILE),

                "negative_audit":
                    str(OUTPUT_AUDIT_FILE),

                "report":
                    str(OUTPUT_REPORT_FILE),

                "status":
                    str(OUTPUT_STATUS_FILE),
            },
    }

    audit_combined = negative_audit_df.copy()

    for row in validation_checks:

        audit_combined = pd.concat(
            [
                audit_combined,
                pd.DataFrame(
                    [
                        {
                            "negative_id":
                                "",
                            "label":
                                "",
                            "latitude":
                                "",
                            "longitude":
                                "",
                            "chlorophyll":
                                "",
                            "sst":
                                "",
                            "current_speed":
                                "",
                            "Kd_490":
                                "",
                            "coordinates_valid":
                                "",
                            "complete_for_ml":
                                "",
                            "validation_check":
                                row.get(
                                    "check",
                                    "",
                                ),
                            "validation_status":
                                row.get(
                                    "status",
                                    "",
                                ),
                            "validation_details":
                                row.get(
                                    "details",
                                    "",
                                ),
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

    # ==================================================================
    # SAVE
    # ==================================================================

    save_outputs(
        positive_complete,
        negative_complete,
        candidate,
        audit_combined,
        pd.DataFrame(report_rows),
        status,
    )

    # ==================================================================
    # FINAL MESSAGE
    # ==================================================================

    if decision == "APPROVED":

        print()
        print(
            "RESULT: FINAL ML CANDIDATE DATASET IS READY."
        )

        print(
            f"Class 1 = {candidate_stats['class_1']}"
        )

        print(
            f"Class 0 = {candidate_stats['class_0']}"
        )

        print()
        print(
            "NEXT STEP:"
        )

        print(
            "Run the dedicated ML training/evaluation script "
            "using step45_final_ml_candidate_dataset.csv."
        )

    else:

        print()
        print(
            "RESULT: ML DATASET IS STILL BLOCKED."
        )

        print(
            f"Reason: {reason}"
        )

        print()
        print(
            "This script intentionally does NOT manufacture "
            "missing negative features."
        )

        print(
            "The remaining blocker is real class-0 "
            "environmental completeness."
        )

    print()
    print("=" * 70)
    print(
        "STEP 45 COMPLETE"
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

        print()
        print(
            "[STOPPED] Step 45 interrupted."
        )

        sys.exit(1)

    except Exception as exc:

        print()
        print(
            "[ERROR] Step 45 failed:"
        )

        print(
            str(exc)
        )

        sys.exit(1)