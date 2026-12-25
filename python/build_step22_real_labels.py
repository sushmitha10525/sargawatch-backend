import os
import json
import pandas as pd
import numpy as np
from datetime import datetime, timezone


print("=" * 75)
print("SARGAWATCH STEP 22")
print("REAL-DATA SARGASSUM LABEL DATASET VALIDATION")
print("=" * 75)


# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "processed_data"
)

INPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "step21_ml_ready_dataset.csv"
)

STATUS_FILE = os.path.join(
    PROCESSED_DIR,
    "step21_ml_ready_dataset_status.json"
)

# ----------------------------------------------------------
# VERIFIED LABEL FILE
#
# This file MUST contain independently verified Sargassum
# evidence.
#
# It MUST NOT be generated using:
#
#   - chlorophyll thresholds
#   - SST thresholds
#   - current thresholds
#   - Kd_490 thresholds
#   - random labels
#   - ML predictions
#
# Expected:
#
#   target_id
#   bloom_label
#
# Plus at least one evidence/source column.
# ----------------------------------------------------------

VERIFIED_LABEL_FILE = os.path.join(
    PROCESSED_DIR,
    "step23_verified_sargassum_labels.csv"
)

OUTPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "step22_real_labeled_dataset.csv"
)

OUTPUT_STATUS = os.path.join(
    PROCESSED_DIR,
    "step22_real_labeled_dataset_status.json"
)


# ==========================================================
# CONSTANTS
# ==========================================================

EXPECTED_ROWS = 75

FEATURE_COLUMNS = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490"
]

REQUIRED_COLUMNS = [
    "target_id",
    "latitude",
    "longitude",
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
    "chlorophyll_available",
    "sst_available",
    "current_available",
    "kd490_available"
]

EVIDENCE_COLUMNS = [
    "label_source",
    "source",
    "observation_source",
    "source_id",
    "evidence_source",
    "evidence_url",
    "observation_id"
]


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def clean_text(value):
    """
    Convert a value into clean text.

    Empty, NaN and 'nan' become empty string.
    """

    if pd.isna(value):
        return ""

    value = str(value).strip()

    if value.lower() in [
        "",
        "nan",
        "none",
        "null"
    ]:
        return ""

    return value


def normalize_target_id(value):
    """
    Normalize target IDs so that Step 21 and Step 23
    IDs can be safely matched.

    Example:
        123
        123.0
        '123'
        ' 123 '

    all become:
        '123'
    """

    if pd.isna(value):
        return ""

    text = str(value).strip()

    if text == "":
        return ""

    try:
        number = float(text)

        if np.isfinite(number) and number.is_integer():
            return str(int(number))

    except Exception:
        pass

    return text


def has_evidence(row):
    """
    Return True if at least one independent evidence/source
    field contains an actual value.
    """

    for column in EVIDENCE_COLUMNS:

        if column in row.index:

            value = clean_text(row[column])

            if value != "":
                return True

    return False


def validate_label_value(value):
    """
    Only 0 and 1 are valid labels.
    """

    if pd.isna(value):
        return False

    try:
        number = float(value)
    except Exception:
        return False

    return number in [0, 1]


def count_real_features(row):
    """
    Count the number of real environmental features.
    """

    count = 0

    for column in FEATURE_COLUMNS:

        if column in row.index:

            if pd.notna(row[column]):
                count += 1

    return count


# ==========================================================
# ERROR / WARNING COLLECTION
# ==========================================================

errors = []
warnings = []
label_import_errors = []


# ==========================================================
# 1. CHECK STEP 21 OUTPUT
# ==========================================================

print("\n1. CHECKING STEP 21 OUTPUT")
print("=" * 75)

if not os.path.exists(INPUT_FILE):

    raise FileNotFoundError(
        f"\nStep 21 dataset not found:\n{INPUT_FILE}"
    )

if not os.path.exists(STATUS_FILE):

    raise FileNotFoundError(
        f"\nStep 21 status file not found:\n{STATUS_FILE}"
    )

print("PASS: Step 21 dataset found.")
print(INPUT_FILE)

print("PASS: Step 21 status file found.")
print(STATUS_FILE)


# ==========================================================
# 2. LOAD STEP 21
# ==========================================================

print("\n2. LOADING STEP 21 DATA")
print("=" * 75)

df = pd.read_csv(INPUT_FILE)

with open(
    STATUS_FILE,
    "r",
    encoding="utf-8"
) as f:

    step21_status = json.load(f)

print(f"Rows loaded: {len(df)}")
print(f"Columns loaded: {len(df.columns)}")


# ==========================================================
# 3. NORMALIZE TARGET IDS
# ==========================================================

print("\n3. NORMALIZING TARGET IDs")
print("=" * 75)

if "target_id" not in df.columns:

    errors.append(
        "target_id column is missing from Step 21 dataset."
    )

else:

    df["target_id"] = (
        df["target_id"]
        .apply(normalize_target_id)
    )

    empty_ids = int(
        (df["target_id"] == "").sum()
    )

    duplicate_count = int(
        df["target_id"].duplicated().sum()
    )

    print(
        f"Empty target IDs: {empty_ids}"
    )

    print(
        f"Duplicate target IDs: {duplicate_count}"
    )

    if empty_ids > 0:

        errors.append(
            "Empty target IDs detected."
        )

    if duplicate_count > 0:

        errors.append(
            "Duplicate target IDs detected."
        )

    if empty_ids == 0 and duplicate_count == 0:

        print(
            "PASS: Target IDs are unique and valid."
        )


# ==========================================================
# 4. ROW COUNT
# ==========================================================

print("\n4. CHECKING ROW COUNT")
print("=" * 75)

if len(df) != EXPECTED_ROWS:

    errors.append(
        f"Expected {EXPECTED_ROWS} rows but found {len(df)}."
    )

    print(
        f"FAIL: Expected {EXPECTED_ROWS}, found {len(df)}."
    )

else:

    print(
        f"PASS: Exactly {EXPECTED_ROWS} target rows found."
    )


# ==========================================================
# 5. REQUIRED COLUMNS
# ==========================================================

print("\n5. CHECKING REQUIRED COLUMNS")
print("=" * 75)

missing_columns = [
    column
    for column in REQUIRED_COLUMNS
    if column not in df.columns
]

if missing_columns:

    print("Missing columns:")

    for column in missing_columns:

        print(" -", column)

    errors.append(
        "Required columns are missing."
    )

else:

    print(
        "PASS: All required columns exist."
    )


# ==========================================================
# 6. CONVERT ENVIRONMENTAL FEATURES
# ==========================================================

print("\n6. CONVERTING ENVIRONMENTAL FEATURES")
print("=" * 75)

for column in FEATURE_COLUMNS:

    if column in df.columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

print(
    "PASS: Environmental features converted to numeric."
)


# ==========================================================
# 7. REAL-DATA AVAILABILITY
# ==========================================================

print("\n7. CHECKING REAL-DATA AVAILABILITY")
print("=" * 75)

availability = {}

for column in FEATURE_COLUMNS:

    if column in df.columns:

        count = int(
            df[column].notna().sum()
        )

        availability[column] = count

        print(
            f"{column}: "
            f"{count}/{len(df)} available"
        )


# ==========================================================
# 8. ENVIRONMENTAL VALUE VALIDATION
# ==========================================================

print("\n8. ENVIRONMENTAL VALUE VALIDATION")
print("=" * 75)

environmental_errors = []


# ----------------------------------------------------------
# Chlorophyll
# ----------------------------------------------------------

if "chlorophyll" in df.columns:

    values = df["chlorophyll"]

    invalid_count = int(
        (
            values.notna()
            &
            (
                ~np.isfinite(values)
                |
                (values < 0)
            )
        ).sum()
    )

    print(
        f"Invalid chlorophyll values: "
        f"{invalid_count}"
    )

    if invalid_count > 0:

        environmental_errors.append(
            "Invalid chlorophyll values detected."
        )


# ----------------------------------------------------------
# SST
# ----------------------------------------------------------

if "sst" in df.columns:

    values = df["sst"]

    invalid_count = int(
        (
            values.notna()
            &
            (
                ~np.isfinite(values)
                |
                (values < -5)
                |
                (values > 50)
            )
        ).sum()
    )

    print(
        f"Invalid SST values: "
        f"{invalid_count}"
    )

    if invalid_count > 0:

        environmental_errors.append(
            "Invalid SST values detected."
        )


# ----------------------------------------------------------
# Current speed
# ----------------------------------------------------------

if "current_speed" in df.columns:

    values = df["current_speed"]

    invalid_count = int(
        (
            values.notna()
            &
            (
                ~np.isfinite(values)
                |
                (values < 0)
            )
        ).sum()
    )

    print(
        f"Invalid current values: "
        f"{invalid_count}"
    )

    if invalid_count > 0:

        environmental_errors.append(
            "Invalid current speed values detected."
        )


# ----------------------------------------------------------
# Kd_490
# ----------------------------------------------------------

if "Kd_490" in df.columns:

    values = df["Kd_490"]

    invalid_count = int(
        (
            values.notna()
            &
            (
                ~np.isfinite(values)
                |
                (values <= 0)
            )
        ).sum()
    )

    print(
        f"Invalid Kd_490 values: "
        f"{invalid_count}"
    )

    if invalid_count > 0:

        environmental_errors.append(
            "Invalid Kd_490 values detected."
        )


if environmental_errors:

    errors.extend(
        environmental_errors
    )

    print(
        "FAIL: Environmental validation errors found."
    )

else:

    print(
        "PASS: Environmental values are valid."
    )


# ==========================================================
# 9. SYNTHETIC DATA SAFETY CHECK
# ==========================================================

print("\n9. REAL-DATA SAFETY CHECK")
print("=" * 75)

synthetic_columns = [
    column
    for column in df.columns
    if "synthetic" in column.lower()
]

synthetic_found = False
synthetic_counts = {}

for column in synthetic_columns:

    values = (
        df[column]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    count = int(
        values.isin(
            [
                "yes",
                "true",
                "1",
                "synthetic"
            ]
        ).sum()
    )

    synthetic_counts[column] = count

    print(
        f"{column}: "
        f"{count} synthetic records"
    )

    if count > 0:

        synthetic_found = True


if synthetic_found:

    errors.append(
        "Synthetic environmental data detected."
    )

    print(
        "FAIL: Synthetic environmental data detected."
    )

else:

    print(
        "PASS: No synthetic environmental data detected."
    )


# ==========================================================
# 10. REAL FEATURE FLAGS
# ==========================================================

print("\n10. CREATING REAL-DATA EVIDENCE FLAGS")
print("=" * 75)

df["real_chlorophyll"] = (
    df["chlorophyll"].notna()
)

df["real_sst"] = (
    df["sst"].notna()
)

df["real_current"] = (
    df["current_speed"].notna()
)

df["real_kd490"] = (
    df["Kd_490"].notna()
)

df["real_feature_count"] = (
    df[
        [
            "real_chlorophyll",
            "real_sst",
            "real_current",
            "real_kd490"
        ]
    ]
    .sum(axis=1)
)

print(
    "PASS: Real-data evidence flags created."
)


# ==========================================================
# 11. FEATURE STATUS
# ==========================================================

print("\n11. FEATURE AVAILABILITY STATUS")
print("=" * 75)

df["feature_status"] = np.select(

    [

        df["real_feature_count"] >= 4,

        df["real_feature_count"] == 3,

        df["real_feature_count"] == 2,

        df["real_feature_count"] == 1

    ],

    [

        "ALL_4_REAL_FEATURES",

        "3_REAL_FEATURES",

        "2_REAL_FEATURES",

        "1_REAL_FEATURE"

    ],

    default="NO_REAL_FEATURES"
)

print(
    df["feature_status"].value_counts()
)


# ==========================================================
# 12. LABEL SAFETY
# ==========================================================

print("\n12. LABEL SAFETY")
print("=" * 75)

print(
    "No synthetic bloom labels will be generated."
)

print(
    "No random labels will be generated."
)

print(
    "No environmental threshold will create a label."
)

print(
    "Missing environmental data will NOT mean no bloom."
)

print(
    "Only independently verified Sargassum evidence "
    "can create bloom labels."
)


# ==========================================================
# 13. INITIALIZE LABEL COLUMNS
# ==========================================================

print("\n13. INITIALIZING BLOOM LABELS")
print("=" * 75)

df["bloom_label"] = np.nan

df["bloom_label_status"] = (
    "UNVERIFIED"
)

# Optional evidence metadata columns
for column in EVIDENCE_COLUMNS:

    if column not in df.columns:

        df[column] = ""


print(
    "Bloom labels initialized as UNVERIFIED."
)


# ==========================================================
# 14. LOAD VERIFIED LABEL FILE
# ==========================================================

print("\n14. CHECKING VERIFIED SARGASSUM LABEL SOURCE")
print("=" * 75)

verified_label_file_found = os.path.exists(
    VERIFIED_LABEL_FILE
)

verified_label_source_columns = []

accepted_verified_rows = 0

positive_label_count = 0
negative_label_count = 0


if not verified_label_file_found:

    print(
        "WARNING: Verified label file not found."
    )

    print(
        VERIFIED_LABEL_FILE
    )

    warnings.append(
        "Verified label file does not exist."
    )

else:

    print(
        "Verified label file found:"
    )

    print(
        VERIFIED_LABEL_FILE
    )

    try:

        labels_df = pd.read_csv(
            VERIFIED_LABEL_FILE
        )

        print(
            f"Verified label rows: "
            f"{len(labels_df)}"
        )

        print(
            "Verified label columns:"
        )

        print(
            labels_df.columns.tolist()
        )


        # ==================================================
        # 14.1 REQUIRED LABEL COLUMNS
        # ==================================================

        required_label_columns = [
            "target_id",
            "bloom_label"
        ]

        missing_label_columns = [
            column
            for column in required_label_columns
            if column not in labels_df.columns
        ]

        if missing_label_columns:

            label_import_errors.append(
                "Missing required label columns: "
                +
                ", ".join(
                    missing_label_columns
                )
            )


        # ==================================================
        # 14.2 NORMALIZE LABEL TARGET IDs
        # ==================================================

        if "target_id" in labels_df.columns:

            labels_df["target_id"] = (
                labels_df["target_id"]
                .apply(normalize_target_id)
            )

            empty_label_ids = int(
                (
                    labels_df["target_id"] == ""
                ).sum()
            )

            if empty_label_ids > 0:

                label_import_errors.append(
                    "Empty target IDs found in "
                    "verified label file."
                )


        # ==================================================
        # 14.3 EVIDENCE COLUMNS
        # ==================================================

        available_evidence_columns = [
            column
            for column in EVIDENCE_COLUMNS
            if column in labels_df.columns
        ]

        verified_label_source_columns = (
            available_evidence_columns
        )

        if not available_evidence_columns:

            label_import_errors.append(
                "No independent evidence/source "
                "column exists in verified label file."
            )

            print(
                "FAIL: No evidence/source column found."
            )

        else:

            print(
                "Evidence/source columns found:"
            )

            for column in available_evidence_columns:

                print(
                    f" - {column}"
                )


        # ==================================================
        # 14.4 DUPLICATE TARGET IDs
        # ==================================================

        if "target_id" in labels_df.columns:

            duplicate_labels = int(
                labels_df[
                    "target_id"
                ]
                .duplicated()
                .sum()
            )

            print(
                f"Duplicate label target IDs: "
                f"{duplicate_labels}"
            )

            if duplicate_labels > 0:

                label_import_errors.append(
                    "Duplicate target IDs found "
                    "in verified label file."
                )


        # ==================================================
        # 14.5 CONVERT LABEL VALUES
        # ==================================================

        if "bloom_label" in labels_df.columns:

            labels_df["bloom_label"] = (
                pd.to_numeric(
                    labels_df["bloom_label"],
                    errors="coerce"
                )
            )

            invalid_label_mask = (

                labels_df["bloom_label"].notna()

                &

                ~labels_df[
                    "bloom_label"
                ].isin([0, 1])

            )

            invalid_label_count = int(
                invalid_label_mask.sum()
            )

            print(
                f"Invalid label values: "
                f"{invalid_label_count}"
            )

            if invalid_label_count > 0:

                label_import_errors.append(
                    "Verified label file contains "
                    "values other than 0 and 1."
                )


        # ==================================================
        # 14.6 CHECK UNKNOWN TARGET IDS
        # ==================================================

        if (
            "target_id" in labels_df.columns
            and
            "target_id" in df.columns
        ):

            dataset_ids = set(
                df["target_id"]
            )

            label_ids = set(
                labels_df["target_id"]
            )

            unknown_ids = (
                label_ids - dataset_ids
            )

            if unknown_ids:

                print(
                    f"Unknown target IDs: "
                    f"{len(unknown_ids)}"
                )

                label_import_errors.append(
                    "Verified label file contains "
                    "target IDs not present in Step 21."
                )


        # ==================================================
        # 14.7 EVIDENCE VALIDATION
        # ==================================================

        if not label_import_errors:

            labels_df["_has_evidence"] = (
                labels_df.apply(
                    has_evidence,
                    axis=1
                )
            )

            missing_evidence_count = int(
                (
                    ~labels_df["_has_evidence"]
                ).sum()
            )

            print(
                f"Labels without evidence: "
                f"{missing_evidence_count}"
            )

            if missing_evidence_count > 0:

                label_import_errors.append(
                    "Some verified labels do not "
                    "contain independent evidence."
                )


        # ==================================================
        # 14.8 ACCEPT VERIFIED RECORDS
        # ==================================================

        if not label_import_errors:

            valid_mask = (

                labels_df["bloom_label"]
                .isin([0, 1])

                &

                labels_df["_has_evidence"]

            )

            valid_labels = (
                labels_df[
                    valid_mask
                ]
                .copy()
            )

            valid_labels["bloom_label"] = (
                valid_labels[
                    "bloom_label"
                ]
                .astype(int)
            )

            print(
                f"Accepted verified labels: "
                f"{len(valid_labels)}"
            )


            # ==============================================
            # 14.9 LABEL DISTRIBUTION
            # ==============================================

            positive_label_count = int(
                (
                    valid_labels[
                        "bloom_label"
                    ] == 1
                ).sum()
            )

            negative_label_count = int(
                (
                    valid_labels[
                        "bloom_label"
                    ] == 0
                ).sum()
            )

            print(
                f"Verified positives (1): "
                f"{positive_label_count}"
            )

            print(
                f"Verified negatives (0): "
                f"{negative_label_count}"
            )


            # ==============================================
            # 14.10 MERGE
            # ==============================================

            if len(valid_labels) == 0:

                label_import_errors.append(
                    "No valid verified label records found."
                )

            else:

                original_rows = len(df)

                label_merge_columns = [
                    "target_id",
                    "bloom_label"
                ]

                # Preserve evidence metadata if available
                for column in available_evidence_columns:

                    if column not in label_merge_columns:

                        label_merge_columns.append(
                            column
                        )

                label_merge = (
                    valid_labels[
                        label_merge_columns
                    ]
                    .copy()
                )

                # Avoid collisions with Step 21 columns
                rename_map = {
                    "bloom_label": "verified_bloom_label"
                }

                for column in available_evidence_columns:

                    if column in df.columns:

                        rename_map[column] = (
                            f"verified_{column}"
                        )

                label_merge.rename(
                    columns=rename_map,
                    inplace=True
                )

                df = df.merge(
                    label_merge,
                    on="target_id",
                    how="left",
                    validate="one_to_one"
                )

                if len(df) != original_rows:

                    label_import_errors.append(
                        "Dataset row count changed "
                        "during verified-label merge."
                    )

                else:

                    verified_mask = (
                        df[
                            "verified_bloom_label"
                        ].notna()
                    )

                    # Apply verified labels
                    df.loc[
                        verified_mask,
                        "bloom_label"
                    ] = (
                        df.loc[
                            verified_mask,
                            "verified_bloom_label"
                        ]
                        .astype(int)
                    )

                    df.loc[
                        verified_mask,
                        "bloom_label_status"
                    ] = "VERIFIED"


                    # Preserve evidence metadata
                    for column in available_evidence_columns:

                        verified_column = (
                            f"verified_{column}"
                        )

                        if (
                            verified_column in df.columns
                        ):

                            df.loc[
                                verified_mask,
                                column
                            ] = df.loc[
                                verified_mask,
                                verified_column
                            ]

                            df.drop(
                                columns=[
                                    verified_column
                                ],
                                inplace=True
                            )


                    df.drop(
                        columns=[
                            "verified_bloom_label"
                        ],
                        inplace=True
                    )

                    accepted_verified_rows = int(
                        verified_mask.sum()
                    )

                    print(
                        "PASS: Verified labels merged safely."
                    )

                    print(
                        f"Verified labels applied: "
                        f"{accepted_verified_rows}"
                    )


    except Exception as exc:

        label_import_errors.append(
            "Failed to load verified label file: "
            + str(exc)
        )


# ==========================================================
# 15. VERIFIED LABEL VALIDATION
# ==========================================================

print("\n15. VERIFIED LABEL VALIDATION")
print("=" * 75)

if label_import_errors:

    print(
        "WARNING: Verified label import was NOT accepted."
    )

    for error in label_import_errors:

        print(
            " -",
            error
        )

    warnings.extend(
        label_import_errors
    )

    # Safety:
    # Never use questionable labels.
    df["bloom_label"] = np.nan

    df["bloom_label_status"] = (
        "UNVERIFIED"
    )

    positive_label_count = 0
    negative_label_count = 0
    accepted_verified_rows = 0

else:

    verified_mask = (
        df["bloom_label_status"].eq(
            "VERIFIED"
        )
        &
        df["bloom_label"].isin(
            [0, 1]
        )
    )

    verified_labels = int(
        verified_mask.sum()
    )

    positive_label_count = int(
        (
            df.loc[
                verified_mask,
                "bloom_label"
            ] == 1
        ).sum()
    )

    negative_label_count = int(
        (
            df.loc[
                verified_mask,
                "bloom_label"
            ] == 0
        ).sum()
    )

    print(
        f"Verified labels: "
        f"{verified_labels}/{len(df)}"
    )

    print(
        f"Verified positive labels: "
        f"{positive_label_count}"
    )

    print(
        f"Verified negative labels: "
        f"{negative_label_count}"
    )

    if verified_labels > 0:

        print(
            "PASS: Verified labels contain only 0 and 1."
        )

    else:

        print(
            "WARNING: No verified Sargassum labels available."
        )

        warnings.append(
            "No verified Sargassum labels available."
        )


# ==========================================================
# 16. LABEL DISTRIBUTION
# ==========================================================

print("\n16. LABEL DISTRIBUTION")
print("=" * 75)

verified_values = (
    pd.to_numeric(
        df.loc[
            df["bloom_label_status"].eq(
                "VERIFIED"
            ),
            "bloom_label"
        ],
        errors="coerce"
    )
    .dropna()
)

verified_labels = int(
    len(verified_values)
)

bloom_count = int(
    (
        verified_values == 1
    ).sum()
)

no_bloom_count = int(
    (
        verified_values == 0
    ).sum()
)

invalid_labels = int(
    (
        ~verified_values.isin(
            [0, 1]
        )
    ).sum()
)

print(
    f"Verified labels: {verified_labels}"
)

print(
    f"Bloom labels (1): {bloom_count}"
)

print(
    f"No-bloom labels (0): {no_bloom_count}"
)

print(
    f"Invalid labels: {invalid_labels}"
)


# ==========================================================
# 17. ML READINESS
# ==========================================================

print("\n17. ML READINESS")
print("=" * 75)

df["has_verified_bloom_label"] = (

    df["bloom_label_status"].eq(
        "VERIFIED"
    )

    &

    df["bloom_label"].isin(
        [0, 1]
    )
)


# Training requires:
#
#   1. Verified label
#   2. At least 2 real environmental features
#
df["training_record_ready"] = (

    df["has_verified_bloom_label"]

    &

    (
        df["real_feature_count"] >= 2
    )
)


training_ready_count = int(
    df[
        "training_record_ready"
    ].sum()
)

print(
    f"Training-ready records: "
    f"{training_ready_count}/{len(df)}"
)


# ==========================================================
# 18. DATASET-LEVEL ML READINESS
# ==========================================================

ml_training_ready = (

    verified_labels > 0

    and

    bloom_count > 0

    and

    no_bloom_count > 0

    and

    invalid_labels == 0

    and

    training_ready_count > 0

)


if ml_training_ready:

    print(
        "ML TRAINING STATUS: READY"
    )

    print(
        "Both verified positive and negative "
        "classes are available."
    )

else:

    print(
        "ML TRAINING STATUS: NOT READY"
    )

    if bloom_count == 0:

        print(
            "Reason: No verified positive labels."
        )

    if no_bloom_count == 0:

        print(
            "Reason: No verified negative labels."
        )

    if training_ready_count == 0:

        print(
            "Reason: No training-ready records."
        )


# ==========================================================
# 19. CLASS BALANCE CHECK
# ==========================================================

print("\n19. CLASS BALANCE CHECK")
print("=" * 75)

class_balance_status = "NOT_READY"

if (
    bloom_count > 0
    and
    no_bloom_count > 0
):

    total_verified = (
        bloom_count
        +
        no_bloom_count
    )

    positive_percentage = (
        bloom_count
        /
        total_verified
        *
        100
    )

    negative_percentage = (
        no_bloom_count
        /
        total_verified
        *
        100
    )

    print(
        f"Positive class: "
        f"{positive_percentage:.2f}%"
    )

    print(
        f"Negative class: "
        f"{negative_percentage:.2f}%"
    )

    class_balance_status = "BOTH_CLASSES_PRESENT"

else:

    print(
        "Class balance cannot be calculated."
    )

    print(
        "Both positive and negative verified "
        "labels are required."
    )


# ==========================================================
# 20. FINAL SYNTHETIC DATA CHECK
# ==========================================================

print("\n20. FINAL SYNTHETIC DATA CHECK")
print("=" * 75)

if synthetic_found:

    print(
        "FAIL: Synthetic environmental data exists."
    )

else:

    print(
        "PASS: Synthetic environmental data count = 0."
    )


# ==========================================================
# 21. FINAL COLUMN CREATION
# ==========================================================

print("\n21. FINAL COLUMN CREATION")
print("=" * 75)

final_columns = [

    "target_id",
    "obis_id",
    "latitude",
    "longitude",
    "priority",
    "coverage_category",
    "satellite_requirement",

    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",

    "chlorophyll_available",
    "sst_available",
    "current_available",
    "kd490_available",

    "real_chlorophyll",
    "real_sst",
    "real_current",
    "real_kd490",

    "real_feature_count",
    "feature_status",

    "chlorophyll_distance_km",
    "sst_distance_km",
    "current_distance_km",
    "turbidity_distance_km",

    "chlorophyll_status",
    "sst_status",
    "step18_overall_status",

    # Label
    "bloom_label",
    "bloom_label_status",

    # Evidence
    "label_source",
    "source",
    "observation_source",
    "source_id",
    "evidence_source",
    "evidence_url",
    "observation_id",

    # ML
    "has_verified_bloom_label",
    "training_record_ready"
]


final_columns = [
    column
    for column in final_columns
    if column in df.columns
]


df_final = df[
    final_columns
].copy()


print(
    f"Final columns: "
    f"{len(df_final.columns)}"
)

print(
    df_final.columns.tolist()
)


# ==========================================================
# 22. FINAL DATASET VALIDATION
# ==========================================================

print("\n22. FINAL DATASET VALIDATION")
print("=" * 75)

print(
    f"Final rows: {len(df_final)}"
)

print(
    f"Final columns: {len(df_final.columns)}"
)


if len(df_final) != EXPECTED_ROWS:

    errors.append(
        f"Final dataset does not contain "
        f"{EXPECTED_ROWS} rows."
    )


if (
    "target_id" in df_final.columns
    and
    df_final[
        "target_id"
    ].duplicated().sum() > 0
):

    errors.append(
        "Duplicate target IDs in final dataset."
    )


# ==========================================================
# 23. STEP 22 SAFETY DECISION
# ==========================================================

print("\n23. FINAL STEP 22 SAFETY DECISION")
print("=" * 75)

safety_validation_passed = (
    len(errors) == 0
)


if safety_validation_passed:

    print(
        "STEP 22 DATA SAFETY VALIDATION: PASSED"
    )

    print(
        "Real environmental data preserved."
    )

    print(
        "No synthetic environmental values created."
    )

    print(
        "No artificial bloom labels created."
    )

else:

    print(
        "STEP 22 DATA SAFETY VALIDATION: FAILED"
    )

    for error in errors:

        print(
            " -",
            error
        )


# ==========================================================
# 24. FINAL ML DECISION
# ==========================================================

print("\n24. FINAL ML DECISION")
print("=" * 75)

if ml_training_ready:

    print(
        "STEP 22 ML LABEL STATUS: READY"
    )

    print(
        "Positive and negative verified classes exist."
    )

else:

    print(
        "STEP 22 ML LABEL STATUS: NOT READY"
    )

    print(
        "This is intentional if one class is missing."
    )

    print(
        "Do NOT create artificial negative labels."
    )

    print(
        "Continue independent negative investigation."
    )


# ==========================================================
# 25. STEP 22 OVERALL STATUS
# ==========================================================

step22_complete = (
    safety_validation_passed
)

step22_label_validation_complete = (
    safety_validation_passed
    and
    verified_label_file_found
)

step22_ml_ready = (
    safety_validation_passed
    and
    ml_training_ready
)


# ==========================================================
# 26. SAVE STEP 22 DATASET
# ==========================================================

print("\n26. SAVING STEP 22 DATASET")
print("=" * 75)

df_final.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    "Saved:"
)

print(
    OUTPUT_FILE
)


# ==========================================================
# 27. SAVE STEP 22 STATUS
# ==========================================================

print("\n27. SAVING STEP 22 STATUS")
print("=" * 75)

status = {

    "step": 22,

    "step_name":
        "REAL_DATA_SARGASSUM_LABEL_VALIDATION",

    "input_file":
        INPUT_FILE,

    "verified_label_source":
        VERIFIED_LABEL_FILE
        if verified_label_file_found
        else None,

    "output_file":
        OUTPUT_FILE,

    "total_targets":
        int(
            len(df_final)
        ),

    # ------------------------------------------------------
    # Environmental coverage
    # ------------------------------------------------------

    "real_chlorophyll":
        int(
            df["chlorophyll"].notna().sum()
        ),

    "real_sst":
        int(
            df["sst"].notna().sum()
        ),

    "real_current":
        int(
            df["current_speed"].notna().sum()
        ),

    "real_kd490":
        int(
            df["Kd_490"].notna().sum()
        ),

    # ------------------------------------------------------
    # Labels
    # ------------------------------------------------------

    "verified_bloom_labels":
        int(
            verified_labels
        ),

    "bloom_labels_positive":
        int(
            bloom_count
        ),

    "bloom_labels_negative":
        int(
            no_bloom_count
        ),

    "invalid_bloom_labels":
        int(
            invalid_labels
        ),

    "unverified_records":
        int(
            (
                df[
                    "bloom_label_status"
                ]
                != "VERIFIED"
            ).sum()
        ),

    # ------------------------------------------------------
    # Training
    # ------------------------------------------------------

    "training_ready_records":
        int(
            training_ready_count
        ),

    "ml_training_ready":
        bool(
            ml_training_ready
        ),

    "class_balance_status":
        class_balance_status,

    # ------------------------------------------------------
    # Safety
    # ------------------------------------------------------

    "synthetic_data_created":
        bool(
            synthetic_found
        ),

    "artificial_labels_created":
        False,

    "safety_validation_passed":
        bool(
            safety_validation_passed
        ),

    # ------------------------------------------------------
    # Label source
    # ------------------------------------------------------

    "verified_label_file_found":
        bool(
            verified_label_file_found
        ),

    "verified_label_source_columns":
        verified_label_source_columns,

    "accepted_verified_label_rows":
        int(
            accepted_verified_rows
        ),

    # ------------------------------------------------------
    # Overall status
    # ------------------------------------------------------

    "step22_complete":
        bool(
            step22_complete
        ),

    "step22_label_validation_complete":
        bool(
            step22_label_validation_complete
        ),

    "step22_ml_ready":
        bool(
            step22_ml_ready
        ),

    # ------------------------------------------------------
    # Next action
    # ------------------------------------------------------

    "next_required_action":
        (
            "PROCEED_TO_ML_TRAINING"
            if ml_training_ready
            else
            "CONTINUE_INDEPENDENT_NEGATIVE_EVIDENCE_INVESTIGATION"
        ),

    "errors":
        errors,

    "warnings":
        warnings,

    "created_at":
        datetime.now(
            timezone.utc
        ).isoformat()
}


with open(
    OUTPUT_STATUS,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        status,
        f,
        indent=4
    )


print(
    "Saved:"
)

print(
    OUTPUT_STATUS
)


# ==========================================================
# 28. FINAL SUMMARY
# ==========================================================

print("\n")
print("=" * 75)
print("SARGAWATCH STEP 22 FINAL SUMMARY")
print("=" * 75)

print(
    f"Total targets: "
    f"{len(df_final)}"
)

print(
    f"Real chlorophyll: "
    f"{availability.get('chlorophyll', 0)}"
)

print(
    f"Real SST: "
    f"{availability.get('sst', 0)}"
)

print(
    f"Real current: "
    f"{availability.get('current_speed', 0)}"
)

print(
    f"Real Kd_490: "
    f"{availability.get('Kd_490', 0)}"
)

print(
    f"Verified labels: "
    f"{verified_labels}"
)

print(
    f"Bloom labels (1): "
    f"{bloom_count}"
)

print(
    f"No-bloom labels (0): "
    f"{no_bloom_count}"
)

print(
    f"Unverified records: "
    f"{len(df_final) - verified_labels}"
)

print(
    f"Training-ready records: "
    f"{training_ready_count}"
)

print(
    "Synthetic environmental data created: NO"
)

print(
    "Artificial labels created: NO"
)

print(
    "Safety validation passed: "
    +
    (
        "YES"
        if safety_validation_passed
        else "NO"
    )
)

print(
    "ML training ready: "
    +
    (
        "YES"
        if ml_training_ready
        else "NO"
    )
)

print("=" * 75)


# ==========================================================
# FINAL RESULT CODE
# ==========================================================

if not safety_validation_passed:

    print(
        "SARGAWATCH_RESULT="
        "STEP22_VALIDATION_FAILED"
    )

elif not ml_training_ready:

    print(
        "SARGAWATCH_RESULT="
        "STEP22_SAFE_BUT_NEGATIVE_LABELS_REQUIRED"
    )

else:

    print(
        "SARGAWATCH_RESULT="
        "STEP22_REAL_LABEL_DATASET_READY_FOR_ML"
    )

print("=" * 75)