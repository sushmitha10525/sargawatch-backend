
"""
======================================================================
SARGAWATCH STEP 52
FINAL ML READINESS GATE + SCIENTIFICALLY SAFE ML TRAINING
======================================================================

PURPOSE
-------
Perform the FINAL independent readiness check for machine-learning
training using the verified Sargassum dataset produced by Step 51.

STEP 52 IS THE FIRST STEP ALLOWED TO TRAIN ML.

IMPORTANT
---------
Step 51 was an observation-date provenance enrichment step.

Missing observation dates do NOT automatically block ML training.

ML training depends primarily on:

    1. Verified labels
    2. Valid environmental predictor features
    3. Both classes being represented
    4. No invalid/infinite feature values
    5. No synthetic/imputed values
    6. Sufficient samples for the requested evaluation
    7. Scientific separation of training and test data

SCIENTIFIC SAFETY RULES
-----------------------
1. Do NOT create labels.
2. Do NOT modify verified labels.
3. Do NOT create environmental values.
4. Do NOT impute missing environmental values.
5. Do NOT interpolate environmental values.
6. Do NOT extrapolate environmental values.
7. Do NOT use nearest environmental observations.
8. Do NOT use observation dates to create environmental values.
9. Do NOT use environmental timestamps as Sargassum dates.
10. Do NOT use today's date.
11. Do NOT use filename dates.
12. Do NOT use file modification dates.
13. Do NOT download additional data.
14. Do NOT use internet access.
15. Do NOT perform synthetic oversampling.
16. Do NOT duplicate rows to balance classes.
17. Do NOT train if only one class is available.
18. Do NOT silently drop the scientific provenance columns.
19. Preserve the original verified label source.
20. Training is performed only when the real dataset is actually
    trainable.

CURRENT STEP 51 INPUT
---------------------
processed_data/
    step51_verified_date_provenance_recovery.csv

PRIMARY FEATURES
----------------
    chlorophyll
    sst
    current_speed
    Kd_490

LABEL
-----
    source_class

    1 = verified positive Sargassum observation
    0 = verified explicit absence

IMPORTANT CURRENT DATASET EXPECTATION
-------------------------------------
The current Step 51 output contains:

    14 verified positives
    2 verified negatives

The negative records currently do not contain environmental feature
values.

Therefore a scientifically valid binary classifier may remain BLOCKED.

THIS SCRIPT WILL NOT FORCE TRAINING.

If the dataset becomes trainable later, the same script will
automatically proceed to model training.

OUTPUTS
-------
    processed_data/
        step52_ml_readiness_report.csv
        step52_training_dataset.csv
        step52_blocked_records.csv
        step52_feature_statistics.csv
        step52_test_predictions.csv
        step52_confusion_matrix.csv
        step52_classification_report.csv
        step52_model_metrics.csv

    models/
        sargawatch_step52_random_forest.joblib

NO LABELS ARE CREATED.
NO ENVIRONMENTAL VALUES ARE CREATED.
"""

from __future__ import annotations

import json
import math
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"
MODEL_DIR = BASE_DIR / "models"

INPUT_FILE = (
    PROCESSED_DIR
    / "step51_verified_date_provenance_recovery.csv"
)

READINESS_REPORT = (
    PROCESSED_DIR
    / "step52_ml_readiness_report.csv"
)

TRAINING_DATASET = (
    PROCESSED_DIR
    / "step52_training_dataset.csv"
)

BLOCKED_RECORDS = (
    PROCESSED_DIR
    / "step52_blocked_records.csv"
)

FEATURE_STATISTICS = (
    PROCESSED_DIR
    / "step52_feature_statistics.csv"
)

TEST_PREDICTIONS = (
    PROCESSED_DIR
    / "step52_test_predictions.csv"
)

CONFUSION_MATRIX = (
    PROCESSED_DIR
    / "step52_confusion_matrix.csv"
)

CLASSIFICATION_REPORT = (
    PROCESSED_DIR
    / "step52_classification_report.csv"
)

MODEL_METRICS = (
    PROCESSED_DIR
    / "step52_model_metrics.csv"
)

MODEL_FILE = (
    MODEL_DIR
    / "sargawatch_step52_random_forest.joblib"
)


# ======================================================================
# ML CONFIGURATION
# ======================================================================

FEATURE_COLUMNS = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
]

LABEL_COLUMN = "source_class"

RANDOM_STATE = 42

TEST_SIZE = 0.25

# Minimum number of complete real rows required.
MIN_TOTAL_ROWS = 8

# Minimum number of samples per class.
MIN_SAMPLES_PER_CLASS = 2

# A proper train/test split requires at least one sample of each class
# in both partitions.
MIN_TRAIN_SAMPLES_PER_CLASS = 1
MIN_TEST_SAMPLES_PER_CLASS = 1


# ======================================================================
# SAFETY
# ======================================================================

def print_header(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def safe_numeric(series: pd.Series) -> pd.Series:
    """
    Convert to numeric without creating values.

    Invalid values become NaN and are therefore excluded from
    complete-feature training.
    """

    return pd.to_numeric(
        series,
        errors="coerce",
    )


def finite_mask(df: pd.DataFrame, columns):
    """
    Return rows where every requested feature is finite.

    No imputation is performed.
    """

    mask = pd.Series(
        True,
        index=df.index,
    )

    for column in columns:

        values = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        mask &= values.notna()

        mask &= np.isfinite(
            values.to_numpy(
                dtype=float,
                na_value=np.nan,
            )
        )

    return mask


# ======================================================================
# LOAD STEP 51
# ======================================================================

def load_step51():
    print_header(
        "1. LOADING STEP 51 VERIFIED DATASET"
    )

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            "\nMissing Step 51 input:\n"
            f"{INPUT_FILE}\n\n"
            "Run Step 51 first."
        )

    df = pd.read_csv(
        INPUT_FILE,
        low_memory=False,
    )

    print(
        f"Input file:\n  {INPUT_FILE}"
    )

    print(
        f"Rows loaded: {len(df)}"
    )

    print(
        f"Columns loaded: {len(df.columns)}"
    )

    required = (
        FEATURE_COLUMNS
        + [
            LABEL_COLUMN,
        ]
    )

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:

        raise RuntimeError(
            "\nRequired columns missing from Step 51:\n"
            + "\n".join(
                f"  - {x}"
                for x in missing
            )
        )

    return df


# ======================================================================
# LABEL VALIDATION
# ======================================================================

def validate_labels(df):
    print_header(
        "2. VALIDATING VERIFIED LABELS"
    )

    labels = pd.to_numeric(
        df[LABEL_COLUMN],
        errors="coerce",
    )

    invalid_mask = ~labels.isin(
        [0, 1]
    )

    invalid_count = int(
        invalid_mask.sum()
    )

    print(
        f"Invalid/non-binary labels: "
        f"{invalid_count}"
    )

    if invalid_count > 0:

        print(
            "These records will NOT be used for ML."
        )

    df = df.copy()

    df["_validated_label"] = labels

    valid_label_mask = (
        ~invalid_mask
    )

    df["_valid_label"] = (
        valid_label_mask
    )

    class_counts = (
        df.loc[
            valid_label_mask,
            "_validated_label",
        ]
        .value_counts()
        .sort_index()
    )

    positives = int(
        class_counts.get(
            1,
            0,
        )
    )

    negatives = int(
        class_counts.get(
            0,
            0,
        )
    )

    print(
        f"Verified positive labels: {positives}"
    )

    print(
        f"Verified negative labels: {negatives}"
    )

    return df


# ======================================================================
# FEATURE VALIDATION
# ======================================================================

def validate_features(df):
    print_header(
        "3. VALIDATING REAL ENVIRONMENTAL FEATURES"
    )

    work = df.copy()

    for column in FEATURE_COLUMNS:

        work[column] = safe_numeric(
            work[column]
        )

    complete_mask = finite_mask(
        work,
        FEATURE_COLUMNS,
    )

    work["_all_features_valid"] = (
        complete_mask
    )

    for column in FEATURE_COLUMNS:

        count = int(
            work[column].notna().sum()
        )

        print(
            f"{column:20s}: "
            f"{count}/{len(work)} numeric values"
        )

    complete_count = int(
        complete_mask.sum()
    )

    print(
        "\nRows containing ALL FOUR valid "
        "environmental features:"
    )

    print(
        f"  {complete_count}/{len(work)}"
    )

    return work


# ======================================================================
# SCIENTIFIC COMPLETENESS CHECK
# ======================================================================

def build_training_candidates(df):
    print_header(
        "4. BUILDING REAL ML TRAINING CANDIDATES"
    )

    valid_label = (
        df["_valid_label"]
    )

    valid_features = (
        df["_all_features_valid"]
    )

    candidate_mask = (
        valid_label
        & valid_features
    )

    candidates = df.loc[
        candidate_mask
    ].copy()

    blocked = df.loc[
        ~candidate_mask
    ].copy()

    blocked["blocking_reason"] = ""

    for index in blocked.index:

        reasons = []

        if not bool(
            df.loc[
                index,
                "_valid_label",
            ]
        ):
            reasons.append(
                "INVALID_LABEL"
            )

        if not bool(
            df.loc[
                index,
                "_all_features_valid",
            ]
        ):

            missing_features = [
                column
                for column in FEATURE_COLUMNS
                if pd.isna(
                    df.loc[
                        index,
                        column,
                    ]
                )
                or not np.isfinite(
                    float(
                        df.loc[
                            index,
                            column,
                        ]
                    )
                )
            ]

            if missing_features:

                reasons.append(
                    "MISSING_OR_INVALID_FEATURES:"
                    + ",".join(
                        missing_features
                    )
                )

        blocked.loc[
            index,
            "blocking_reason",
        ] = ";".join(
            reasons
        )

    print(
        f"Potential complete training rows: "
        f"{len(candidates)}"
    )

    print(
        f"Blocked rows: {len(blocked)}"
    )

    if not candidates.empty:

        counts = (
            candidates[
                "_validated_label"
            ]
            .value_counts()
            .sort_index()
        )

        positive = int(
            counts.get(
                1,
                0,
            )
        )

        negative = int(
            counts.get(
                0,
                0,
            )
        )

    else:

        positive = 0
        negative = 0

    print(
        f"Complete positive rows: {positive}"
    )

    print(
        f"Complete negative rows: {negative}"
    )

    return (
        candidates,
        blocked,
        positive,
        negative,
    )


# ======================================================================
# READINESS GATE
# ======================================================================

def final_readiness_gate(
    candidates,
    positive_count,
    negative_count,
):
    print_header(
        "5. FINAL INDEPENDENT ML READINESS GATE"
    )

    checks = []

    # --------------------------------------------------------------
    # Check 1
    # --------------------------------------------------------------

    total = len(candidates)

    check_total = (
        total >= MIN_TOTAL_ROWS
    )

    checks.append(
        (
            "minimum_complete_rows",
            check_total,
        )
    )

    print(
        f"[{'PASS' if check_total else 'BLOCK'}] "
        f"Minimum complete rows: "
        f"{total} "
        f"(required >= {MIN_TOTAL_ROWS})"
    )

    # --------------------------------------------------------------
    # Check 2
    # --------------------------------------------------------------

    check_positive = (
        positive_count
        >= MIN_SAMPLES_PER_CLASS
    )

    checks.append(
        (
            "minimum_positive_samples",
            check_positive,
        )
    )

    print(
        f"[{'PASS' if check_positive else 'BLOCK'}] "
        f"Positive samples: "
        f"{positive_count} "
        f"(required >= {MIN_SAMPLES_PER_CLASS})"
    )

    # --------------------------------------------------------------
    # Check 3
    # --------------------------------------------------------------

    check_negative = (
        negative_count
        >= MIN_SAMPLES_PER_CLASS
    )

    checks.append(
        (
            "minimum_negative_samples",
            check_negative,
        )
    )

    print(
        f"[{'PASS' if check_negative else 'BLOCK'}] "
        f"Negative samples: "
        f"{negative_count} "
        f"(required >= {MIN_SAMPLES_PER_CLASS})"
    )

    # --------------------------------------------------------------
    # Check 4
    # --------------------------------------------------------------

    check_two_classes = (
        positive_count > 0
        and negative_count > 0
    )

    checks.append(
        (
            "both_classes_present",
            check_two_classes,
        )
    )

    print(
        f"[{'PASS' if check_two_classes else 'BLOCK'}] "
        "Both classes available"
    )

    # --------------------------------------------------------------
    # Check 5
    # --------------------------------------------------------------

    check_all_features = False

    if total > 0:

        check_all_features = (
            candidates[
                FEATURE_COLUMNS
            ]
            .notna()
            .all()
            .all()
        )

        values = candidates[
            FEATURE_COLUMNS
        ].to_numpy(
            dtype=float
        )

        check_all_features &= bool(
            np.isfinite(values).all()
        )

    checks.append(
        (
            "all_features_finite",
            check_all_features,
        )
    )

    print(
        f"[{'PASS' if check_all_features else 'BLOCK'}] "
        "All training features finite"
    )

    # --------------------------------------------------------------
    # Final
    # --------------------------------------------------------------

    ready = all(
        result
        for _, result in checks
    )

    print("\n" + "-" * 70)

    if ready:

        print(
            "FINAL ML READINESS: READY"
        )

        print(
            "The dataset contains real verified "
            "two-class complete-feature rows."
        )

    else:

        print(
            "FINAL ML READINESS: BLOCKED"
        )

        print(
            "The dataset does NOT currently satisfy "
            "the scientific requirements for binary ML."
        )

    return (
        ready,
        checks,
    )


# ======================================================================
# FEATURE STATISTICS
# ======================================================================

def write_feature_statistics(candidates):

    rows = []

    for column in FEATURE_COLUMNS:

        if column not in candidates.columns:

            continue

        values = pd.to_numeric(
            candidates[column],
            errors="coerce",
        ).dropna()

        if values.empty:

            rows.append(
                {
                    "feature": column,
                    "count": 0,
                    "minimum": np.nan,
                    "maximum": np.nan,
                    "mean": np.nan,
                    "median": np.nan,
                    "std": np.nan,
                }
            )

            continue

        rows.append(
            {
                "feature": column,
                "count": int(
                    len(values)
                ),
                "minimum": float(
                    values.min()
                ),
                "maximum": float(
                    values.max()
                ),
                "mean": float(
                    values.mean()
                ),
                "median": float(
                    values.median()
                ),
                "std": float(
                    values.std(
                        ddof=1
                    )
                    if len(values) > 1
                    else 0.0
                ),
            }
        )

    pd.DataFrame(
        rows
    ).to_csv(
        FEATURE_STATISTICS,
        index=False,
    )


# ======================================================================
# WRITE BLOCKED RECORDS
# ======================================================================

def write_blocked_records(blocked):

    output = blocked.copy()

    output.drop(
        columns=[
            "_validated_label",
            "_valid_label",
            "_all_features_valid",
        ],
        inplace=True,
        errors="ignore",
    )

    output.to_csv(
        BLOCKED_RECORDS,
        index=False,
    )


# ======================================================================
# WRITE TRAINING DATASET
# ======================================================================

def write_training_dataset(candidates):

    output = candidates.copy()

    output["ml_label"] = (
        output["_validated_label"]
        .astype(int)
    )

    output.drop(
        columns=[
            "_validated_label",
            "_valid_label",
            "_all_features_valid",
        ],
        inplace=True,
        errors="ignore",
    )

    output.to_csv(
        TRAINING_DATASET,
        index=False,
    )


# ======================================================================
# RANDOM FOREST TRAINING
# ======================================================================

def train_random_forest(
    candidates,
):
    print_header(
        "6. TRAINING RANDOM FOREST"
    )

    try:

        from sklearn.ensemble import (
            RandomForestClassifier,
        )

        from sklearn.metrics import (
            accuracy_score,
            balanced_accuracy_score,
            classification_report,
            confusion_matrix,
            precision_score,
            recall_score,
            f1_score,
        )

        from sklearn.model_selection import (
            train_test_split,
        )

        import joblib

    except ImportError as exc:

        raise RuntimeError(
            "\nRequired ML packages are missing.\n"
            "Install scikit-learn and joblib in "
            "the sargawatch environment.\n\n"
            f"Original error: {exc}"
        )

    X = candidates[
        FEATURE_COLUMNS
    ].copy()

    y = candidates[
        "_validated_label"
    ].astype(int)

    # --------------------------------------------------------------
    # Final safety check before actual training.
    # --------------------------------------------------------------

    values = X.to_numpy(
        dtype=float
    )

    if not np.isfinite(
        values
    ).all():

        raise RuntimeError(
            "Training aborted: "
            "non-finite feature detected."
        )

    if y.nunique() != 2:

        raise RuntimeError(
            "Training aborted: "
            "only one class is available."
        )

    class_counts = (
        y.value_counts()
    )

    if (
        class_counts.min()
        < MIN_SAMPLES_PER_CLASS
    ):

        raise RuntimeError(
            "Training aborted: "
            "one class has too few samples."
        )

    # --------------------------------------------------------------
    # Stratified split.
    # --------------------------------------------------------------

    test_count = max(
        2,
        int(
            math.ceil(
                len(candidates)
                * TEST_SIZE
            )
        ),
    )

    if test_count >= len(candidates):

        test_count = (
            len(candidates) - 2
        )

    if test_count < 2:

        raise RuntimeError(
            "Training aborted: "
            "not enough samples for a test set."
        )

    X_train, X_test, y_train, y_test, idx_train, idx_test = (
        train_test_split(
            X,
            y,
            candidates.index,
            test_size=test_count,
            random_state=RANDOM_STATE,
            stratify=y,
        )
    )

    # --------------------------------------------------------------
    # Ensure both classes exist in train/test.
    # --------------------------------------------------------------

    if y_train.nunique() != 2:

        raise RuntimeError(
            "Training aborted: training split "
            "contains only one class."
        )

    if y_test.nunique() != 2:

        raise RuntimeError(
            "Training aborted: test split "
            "contains only one class."
        )

    print(
        f"Training rows: {len(X_train)}"
    )

    print(
        f"Testing rows:  {len(X_test)}"
    )

    print(
        f"Training class counts:\n"
        f"{y_train.value_counts().sort_index()}"
    )

    print(
        f"Testing class counts:\n"
        f"{y_test.value_counts().sort_index()}"
    )

    # --------------------------------------------------------------
    # Model
    # --------------------------------------------------------------

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
        min_samples_leaf=1,
    )

    print(
        "\nFitting Random Forest..."
    )

    model.fit(
        X_train,
        y_train,
    )

    print(
        "Training completed."
    )

    # --------------------------------------------------------------
    # Prediction
    # --------------------------------------------------------------

    predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )

    class_to_probability = {
        int(class_value): index
        for index, class_value
        in enumerate(
            model.classes_
        )
    }

    positive_probability = (
        probabilities[
            :,
            class_to_probability[1],
        ]
    )

    # --------------------------------------------------------------
    # Metrics
    # --------------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_test,
            predictions,
        )
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    print("\nMODEL PERFORMANCE")
    print("-" * 70)

    print(
        f"Accuracy:           {accuracy:.4f}"
    )

    print(
        f"Balanced accuracy:  {balanced_accuracy:.4f}"
    )

    print(
        f"Precision:          {precision:.4f}"
    )

    print(
        f"Recall:             {recall:.4f}"
    )

    print(
        f"F1 score:           {f1:.4f}"
    )

    # --------------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    cm_df = pd.DataFrame(
        cm,
        index=[
            "actual_0",
            "actual_1",
        ],
        columns=[
            "predicted_0",
            "predicted_1",
        ],
    )

    cm_df.to_csv(
        CONFUSION_MATRIX
    )

    # --------------------------------------------------------------
    # Classification report
    # --------------------------------------------------------------

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=[
            "No_Sargassum",
            "Sargassum",
        ],
        output_dict=True,
        zero_division=0,
    )

    report_df = (
        pd.DataFrame(report)
        .transpose()
    )

    report_df.to_csv(
        CLASSIFICATION_REPORT
    )

    # --------------------------------------------------------------
    # Test prediction file
    # --------------------------------------------------------------

    test_output = candidates.loc[
        idx_test
    ].copy()

    test_output[
        "actual_label"
    ] = y_test.values

    test_output[
        "predicted_label"
    ] = predictions

    test_output[
        "bloom_probability"
    ] = positive_probability

    test_output.to_csv(
        TEST_PREDICTIONS,
        index=False,
    )

    # --------------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------------

    importance_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance": (
                model.feature_importances_
            ),
        }
    ).sort_values(
        "importance",
        ascending=False,
    )

    print("\nFEATURE IMPORTANCE")
    print("-" * 70)

    print(
        importance_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------------
    # Model metrics
    # --------------------------------------------------------------

    metrics = pd.DataFrame(
        [
            {
                "step": 52,
                "model": "RandomForestClassifier",
                "training_rows": len(X_train),
                "testing_rows": len(X_test),
                "positive_training_rows": int(
                    (y_train == 1).sum()
                ),
                "negative_training_rows": int(
                    (y_train == 0).sum()
                ),
                "positive_testing_rows": int(
                    (y_test == 1).sum()
                ),
                "negative_testing_rows": int(
                    (y_test == 0).sum()
                ),
                "accuracy": accuracy,
                "balanced_accuracy": (
                    balanced_accuracy
                ),
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "synthetic_data_used": 0,
                "imputation_used": 0,
                "interpolation_used": 0,
                "extrapolation_used": 0,
                "internet_used": 0,
            }
        ]
    )

    metrics.to_csv(
        MODEL_METRICS,
        index=False,
    )

    # --------------------------------------------------------------
    # Save model
    # --------------------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        MODEL_FILE,
    )

    print(
        f"\nModel saved:\n  {MODEL_FILE}"
    )

    return {
        "trained": True,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
    }


# ======================================================================
# READINESS REPORT
# ======================================================================

def write_readiness_report(
    original_df,
    candidates,
    blocked,
    positive_count,
    negative_count,
    ready,
    checks,
    training_result,
):

    check_dict = dict(
        checks
    )

    report = {
        "step": 52,

        "timestamp": datetime.now().isoformat(
            timespec="seconds"
        ),

        "input_file": str(
            INPUT_FILE
        ),

        "total_verified_records": int(
            len(original_df)
        ),

        "verified_positive_records": int(
            (
                pd.to_numeric(
                    original_df[
                        LABEL_COLUMN
                    ],
                    errors="coerce",
                )
                == 1
            ).sum()
        ),

        "verified_negative_records": int(
            (
                pd.to_numeric(
                    original_df[
                        LABEL_COLUMN
                    ],
                    errors="coerce",
                )
                == 0
            ).sum()
        ),

        "complete_real_feature_rows": int(
            len(candidates)
        ),

        "complete_positive_rows": int(
            positive_count
        ),

        "complete_negative_rows": int(
            negative_count
        ),

        "blocked_rows": int(
            len(blocked)
        ),

        "minimum_complete_rows_pass": int(
            check_dict[
                "minimum_complete_rows"
            ]
        ),

        "minimum_positive_samples_pass": int(
            check_dict[
                "minimum_positive_samples"
            ]
        ),

        "minimum_negative_samples_pass": int(
            check_dict[
                "minimum_negative_samples"
            ]
        ),

        "both_classes_present_pass": int(
            check_dict[
                "both_classes_present"
            ]
        ),

        "all_features_finite_pass": int(
            check_dict[
                "all_features_finite"
            ]
        ),

        "ML_READY": int(
            ready
        ),

        "ML_TRAINING_PERFORMED": int(
            training_result.get(
                "trained",
                False,
            )
        ),

        "synthetic_data_used": 0,
        "imputation_used": 0,
        "interpolation_used": 0,
        "extrapolation_used": 0,
        "nearest_data_used": 0,
        "internet_used": 0,
        "labels_created": 0,
        "labels_modified": 0,

        "scientific_status": (
            "READY_FOR_ML"
            if ready
            else "BLOCKED"
        ),

        "blocking_reason": (
            ""
            if ready
            else (
                "Verified dataset does not contain "
                "enough complete real environmental "
                "features across both classes."
            )
        ),
    }

    pd.DataFrame(
        [report]
    ).to_csv(
        READINESS_REPORT,
        index=False,
    )


# ======================================================================
# FINAL REPORT
# ======================================================================

def final_report(
    original_df,
    candidates,
    blocked,
    positive_count,
    negative_count,
    ready,
    training_result,
):

    print_header(
        "STEP 52 COMPLETE"
    )

    print(
        "\nVERIFIED DATASET"
    )

    print(
        "-" * 70
    )

    print(
        f"Total verified records:       "
        f"{len(original_df)}"
    )

    print(
        f"Complete real-feature rows:   "
        f"{len(candidates)}"
    )

    print(
        f"Complete positive rows:       "
        f"{positive_count}"
    )

    print(
        f"Complete negative rows:       "
        f"{negative_count}"
    )

    print(
        f"Blocked/incomplete rows:      "
        f"{len(blocked)}"
    )

    print(
        "\nSCIENTIFIC SAFETY"
    )

    print(
        "-" * 70
    )

    print(
        "Labels created:                0"
    )

    print(
        "Labels modified:               0"
    )

    print(
        "Synthetic data:                0"
    )

    print(
        "Imputation:                    0"
    )

    print(
        "Interpolation:                0"
    )

    print(
        "Extrapolation:                 0"
    )

    print(
        "Nearest-data selection:        0"
    )

    print(
        "Internet access:               0"
    )

    print(
        "\nML STATUS"
    )

    print(
        "-" * 70
    )

    if ready:

        print(
            "ML READY:                      YES"
        )

        print(
            "ML TRAINING:                  COMPLETED"
        )

        print(
            f"Training rows:                "
            f"{training_result['training_rows']}"
        )

        print(
            f"Testing rows:                 "
            f"{training_result['testing_rows']}"
        )

        print(
            f"Accuracy:                     "
            f"{training_result['accuracy']:.4f}"
        )

        print(
            f"Balanced accuracy:            "
            f"{training_result['balanced_accuracy']:.4f}"
        )

        print(
            f"Precision:                    "
            f"{training_result['precision']:.4f}"
        )

        print(
            f"Recall:                       "
            f"{training_result['recall']:.4f}"
        )

        print(
            f"F1 score:                     "
            f"{training_result['f1_score']:.4f}"
        )

    else:

        print(
            "ML READY:                      NO"
        )

        print(
            "ML TRAINING:                  BLOCKED"
        )

        print(
            "\nREASON:"
        )

        if positive_count == 0:

            print(
                "  No complete verified positive "
                "training rows."
            )

        if negative_count == 0:

            print(
                "  No complete verified negative "
                "training rows."
            )

        if (
            positive_count > 0
            and negative_count > 0
            and len(candidates)
            < MIN_TOTAL_ROWS
        ):

            print(
                "  Too few complete rows for "
                "scientifically meaningful training."
            )

        print(
            "\nIMPORTANT:"
        )

        print(
            "  Missing observation dates were NOT "
            "used as a global ML blocker."
        )

        print(
            "  Training was blocked because the "
            "environmental feature/class requirements "
            "were not satisfied."
        )

        print(
            "\nNO FAKE UNBLOCK WAS PERFORMED."
        )

    print(
        "\nOUTPUT FILES"
    )

    print(
        "-" * 70
    )

    print(
        f"Readiness report:\n  "
        f"{READINESS_REPORT}"
    )

    print(
        f"Training dataset:\n  "
        f"{TRAINING_DATASET}"
    )

    print(
        f"Blocked records:\n  "
        f"{BLOCKED_RECORDS}"
    )

    print(
        f"Feature statistics:\n  "
        f"{FEATURE_STATISTICS}"
    )

    if ready:

        print(
            f"Test predictions:\n  "
            f"{TEST_PREDICTIONS}"
        )

        print(
            f"Confusion matrix:\n  "
            f"{CONFUSION_MATRIX}"
        )

        print(
            f"Classification report:\n  "
            f"{CLASSIFICATION_REPORT}"
        )

        print(
            f"Model metrics:\n  "
            f"{MODEL_METRICS}"
        )

        print(
            f"Model:\n  "
            f"{MODEL_FILE}"
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    start = datetime.now()

    print_header(
        "SARGAWATCH STEP 52"
    )

    print(
        "FINAL ML READINESS GATE + "
        "SCIENTIFICALLY SAFE ML TRAINING"
    )

    print(
        "\nSCIENTIFIC SAFETY MODE"
    )

    print(
        "  Verified labels only"
    )

    print(
        "  Real environmental values only"
    )

    print(
        "  No synthetic data"
    )

    print(
        "  No imputation"
    )

    print(
        "  No interpolation"
    )

    print(
        "  No extrapolation"
    )

    print(
        "  No nearest-data matching"
    )

    print(
        "  No label creation"
    )

    print(
        "  No label modification"
    )

    print(
        "  No internet"
    )

    print(
        "  Training only when genuinely ready"
    )

    # --------------------------------------------------------------
    # Load
    # --------------------------------------------------------------

    original_df = load_step51()

    # --------------------------------------------------------------
    # Labels
    # --------------------------------------------------------------

    df = validate_labels(
        original_df
    )

    # --------------------------------------------------------------
    # Features
    # --------------------------------------------------------------

    df = validate_features(
        df
    )

    # --------------------------------------------------------------
    # Candidates
    # --------------------------------------------------------------

    (
        candidates,
        blocked,
        positive_count,
        negative_count,
    ) = build_training_candidates(
        df
    )

    # --------------------------------------------------------------
    # Write datasets
    # --------------------------------------------------------------

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_training_dataset(
        candidates
    )

    write_blocked_records(
        blocked
    )

    write_feature_statistics(
        candidates
    )

    # --------------------------------------------------------------
    # Readiness
    # --------------------------------------------------------------

    (
        ready,
        checks,
    ) = final_readiness_gate(
        candidates,
        positive_count,
        negative_count,
    )

    # --------------------------------------------------------------
    # Training
    # --------------------------------------------------------------

    training_result = {
        "trained": False
    }

    if ready:

        try:

            training_result = (
                train_random_forest(
                    candidates
                )
            )

        except Exception as exc:

            print(
                "\nTRAINING ERROR"
            )

            print(
                "-" * 70
            )

            print(
                str(exc)
            )

            print(
                "\nML training was NOT considered "
                "successful."
            )

            ready = False

    else:

        print(
            "\nTraining function was NOT called."
        )

        print(
            "This prevents invalid one-class or "
            "incomplete-feature training."
        )

    # --------------------------------------------------------------
    # Readiness report
    # --------------------------------------------------------------

    write_readiness_report(
        original_df,
        candidates,
        blocked,
        positive_count,
        negative_count,
        ready,
        checks,
        training_result,
    )

    # --------------------------------------------------------------
    # Final
    # --------------------------------------------------------------

    final_report(
        original_df,
        candidates,
        blocked,
        positive_count,
        negative_count,
        ready,
        training_result,
    )

    elapsed = (
        datetime.now()
        - start
    )

    print(
        f"\nElapsed time: {elapsed}"
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    main()
