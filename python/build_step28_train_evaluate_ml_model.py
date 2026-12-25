"""
======================================================================
SARGAWATCH STEP 28
TRAIN + EVALUATE ML MODEL
======================================================================

PURPOSE
-------
Attempt scientifically valid ML training using the Step 28 recovered
environmental dataset.

CRITICAL SCIENTIFIC RULE
------------------------
Step 28 currently contains:

    Verified positive labels = 75
    Verified negative labels = 0

A binary classifier requires BOTH classes.

Therefore:

    75 positives + 0 negatives
        =
    INVALID FOR BINARY CLASSIFICATION

THIS SCRIPT WILL NOT:
    - create negative labels
    - create pseudo-negatives
    - create random negatives
    - label missing environmental data as negative
    - use threshold labels
    - convert no-record into absence
    - fabricate training examples
    - train a binary model with one class

If both classes become available later, the script can train and
evaluate the Random Forest model.

INPUT
-----
processed_data/
    step28_environmental_feature_recovery.csv

OUTPUT
------
processed_data/
    step28_ml_training_summary.csv

If valid two-class data exists:

    processed_data/
        step28_random_forest_model.joblib
        step28_ml_evaluation.csv
        step28_feature_importance.csv

======================================================================
"""

from pathlib import Path
import sys
import pandas as pd
import numpy as np


# =====================================================================
# CONFIGURATION
# =====================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"

INPUT_FILE = (
    PROCESSED_DIR /
    "step28_environmental_feature_recovery.csv"
)

SUMMARY_FILE = (
    PROCESSED_DIR /
    "step28_ml_training_summary.csv"
)

MODEL_FILE = (
    PROCESSED_DIR /
    "step28_random_forest_model.joblib"
)

EVALUATION_FILE = (
    PROCESSED_DIR /
    "step28_ml_evaluation.csv"
)

IMPORTANCE_FILE = (
    PROCESSED_DIR /
    "step28_feature_importance.csv"
)


# =====================================================================
# FEATURES
# =====================================================================

FEATURE_CANDIDATES = {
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

    "salinity": [
        "salinity",
        "sss",
        "sea_surface_salinity",
    ],

    "Kd_490": [
        "Kd_490",
        "kd_490",
        "kd490",
    ],

    "turbidity": [
        "turbidity",
    ],

    "current_speed": [
        "current_speed",
        "speed",
        "current_magnitude",
        "ocean_current_speed",
    ],
}


LABEL_CANDIDATES = [
    "label",
    "sargassum_label",
    "target",
    "class",
    "presence",
    "presence_label",
    "bloom_label",
]


# =====================================================================
# FUNCTIONS
# =====================================================================

def find_column(df, candidates):

    normalized = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for candidate in candidates:

        key = candidate.lower()

        if key in normalized:
            return normalized[key]

    return None


def find_label(df):

    return find_column(
        df,
        LABEL_CANDIDATES
    )


def find_features(df):

    selected = {}

    for feature, candidates in FEATURE_CANDIDATES.items():

        col = find_column(
            df,
            candidates
        )

        if col is not None:
            selected[feature] = col

    return selected


def write_summary(
    status,
    reason,
    rows,
    positives,
    negatives,
    features,
):

    summary = pd.DataFrame([
        {
            "status": status,
            "reason": reason,
            "rows": rows,
            "positive_labels": positives,
            "negative_labels": negatives,
            "features_available": len(features),
            "features": ",".join(features),
            "synthetic_labels_created": 0,
            "pseudo_negatives_created": 0,
            "random_labels_created": 0,
            "missing_to_zero": 0,
        }
    ])

    summary.to_csv(
        SUMMARY_FILE,
        index=False
    )

    return summary


# =====================================================================
# MAIN
# =====================================================================

def main():

    print("=" * 70)
    print("SARGAWATCH STEP 28")
    print("TRAIN + EVALUATE ML MODEL")
    print("=" * 70)

    # -----------------------------------------------------------------
    # INPUT CHECK
    # -----------------------------------------------------------------

    if not INPUT_FILE.exists():

        print(
            "\n[ERROR] Step 28 environmental recovery file not found:"
        )

        print(
            INPUT_FILE
        )

        print(
            "\nRun:"
        )

        print(
            "python build_step28_environmental_feature_recovery.py"
        )

        return 1

    # -----------------------------------------------------------------
    # LOAD DATA
    # -----------------------------------------------------------------

    df = pd.read_csv(
        INPUT_FILE
    )

    print(
        f"\nRows: {len(df):,}"
    )

    # -----------------------------------------------------------------
    # FIND LABEL
    # -----------------------------------------------------------------

    label_col = find_label(df)

    if label_col is None:

        print(
            "\n[STOP] No verified label column exists."
        )

        print(
            "A supervised ML model cannot be trained."
        )

        write_summary(
            "NOT_TRAINED",
            "No verified label column found.",
            len(df),
            0,
            0,
            [],
        )

        return 0

    print(
        f"Label column: {label_col}"
    )

    # -----------------------------------------------------------------
    # LABEL COUNTS
    # -----------------------------------------------------------------

    labels = df[label_col]

    print(
        "\nLabel values:"
    )

    print(
        labels.value_counts(
            dropna=False
        )
    )

    # Remove missing labels ONLY for counting/training eligibility.
    # This does not convert missing labels into any class.
    labeled = df[
        labels.notna()
    ].copy()

    unique_labels = (
        labeled[label_col]
        .unique()
    )

    print(
        f"\nVerified labeled rows: {len(labeled):,}"
    )

    print(
        f"Unique labels: {list(unique_labels)}"
    )

    # -----------------------------------------------------------------
    # DETERMINE BINARY CLASSES
    # -----------------------------------------------------------------

    if len(unique_labels) < 2:

        positives = int(
            (labeled[label_col] == 1).sum()
        )

        negatives = int(
            (labeled[label_col] == 0).sum()
        )

        print(
            "\n" + "=" * 70
        )

        print(
            "ML TRAINING STOPPED"
        )

        print(
            "=" * 70
        )

        print(
            "\nReason:"
        )

        print(
            "A binary classifier requires at least two classes."
        )

        print(
            f"\nPositive labels: {positives}"
        )

        print(
            f"Negative labels: {negatives}"
        )

        print(
            "\nNo negative labels will be invented."
        )

        print(
            "No pseudo-negative samples will be created."
        )

        print(
            "No random samples will be created."
        )

        print(
            "No threshold-based negatives will be created."
        )

        print(
            "No-record will NOT be treated as absence."
        )

        write_summary(
            "NOT_TRAINED",
            (
                "Only one verified class exists. "
                "Binary classification requires both "
                "positive and negative labels."
            ),
            len(df),
            positives,
            negatives,
            [],
        )

        return 0

    # -----------------------------------------------------------------
    # FEATURES
    # -----------------------------------------------------------------

    features = find_features(
        df
    )

    print(
        "\nAvailable environmental features:"
    )

    for feature, column in features.items():

        print(
            f"  {feature} -> {column}"
        )

    if len(features) == 0:

        print(
            "\n[STOP] No environmental features available."
        )

        write_summary(
            "NOT_TRAINED",
            "No environmental features found.",
            len(df),
            0,
            0,
            [],
        )

        return 0

    # -----------------------------------------------------------------
    # BUILD TRAINING DATA
    # -----------------------------------------------------------------

    feature_columns = list(
        features.values()
    )

    model_df = labeled[
        feature_columns + [label_col]
    ].copy()

    # ---------------------------------------------------------------
    # IMPORTANT:
    # Only rows with REAL observed feature values can be used.
    #
    # We DO NOT fill missing values.
    # ---------------------------------------------------------------

    before_complete = len(
        model_df
    )

    model_df = model_df.dropna(
        subset=feature_columns
    )

    after_complete = len(
        model_df
    )

    print(
        f"\nComplete real-feature rows:"
        f" {after_complete:,}"
    )

    print(
        f"Rows excluded because of missing features:"
        f" {before_complete - after_complete:,}"
    )

    if after_complete == 0:

        print(
            "\n[STOP] No complete real environmental rows."
        )

        write_summary(
            "NOT_TRAINED",
            "No rows contain complete real environmental features.",
            len(df),
            0,
            0,
            list(features.keys()),
        )

        return 0

    # -----------------------------------------------------------------
    # X / y
    # -----------------------------------------------------------------

    X = model_df[
        feature_columns
    ]

    y = model_df[
        label_col
    ]

    # Convert feature columns to numeric.
    for column in feature_columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    valid_numeric = X.notna().all(
        axis=1
    )

    X = X[
        valid_numeric
    ]

    y = y[
        valid_numeric
    ]

    # -----------------------------------------------------------------
    # SECOND CLASS SAFETY CHECK
    # -----------------------------------------------------------------

    class_counts = y.value_counts()

    print(
        "\nTraining class counts:"
    )

    print(
        class_counts
    )

    if len(class_counts) < 2:

        print(
            "\n[STOP] Training data contains only one class."
        )

        write_summary(
            "NOT_TRAINED",
            "Complete training data contains only one verified class.",
            len(df),
            int((y == 1).sum()),
            int((y == 0).sum()),
            list(features.keys()),
        )

        return 0

    # -----------------------------------------------------------------
    # IMPORT ML LIBRARIES ONLY WHEN VALID TRAINING IS POSSIBLE
    # -----------------------------------------------------------------

    try:

        from sklearn.model_selection import (
            train_test_split
        )

        from sklearn.ensemble import (
            RandomForestClassifier
        )

        from sklearn.metrics import (
            accuracy_score,
            precision_score,
            recall_score,
            f1_score,
            confusion_matrix,
            classification_report,
        )

        import joblib

    except ImportError as exc:

        print(
            f"\n[ERROR] Required ML package missing: {exc}"
        )

        return 1

    # -----------------------------------------------------------------
    # TRAIN / TEST SPLIT
    # -----------------------------------------------------------------

    try:

        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=0.20,
                random_state=42,
                stratify=y,
            )
        )

    except ValueError as exc:

        print(
            "\n[STOP] Could not create a scientifically valid "
            "stratified train/test split."
        )

        print(
            f"Reason: {exc}"
        )

        write_summary(
            "NOT_TRAINED",
            str(exc),
            len(df),
            int((y == 1).sum()),
            int((y == 0).sum()),
            list(features.keys()),
        )

        return 0

    # -----------------------------------------------------------------
    # MODEL
    # -----------------------------------------------------------------

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )

    print(
        "\nTraining Random Forest..."
    )

    model.fit(
        X_train,
        y_train
    )

    print(
        "[PASS] Model training completed."
    )

    # -----------------------------------------------------------------
    # EVALUATION
    # -----------------------------------------------------------------

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        predictions
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "MODEL EVALUATION"
    )

    print(
        "=" * 70
    )

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"F1-score : {f1:.4f}"
    )

    print(
        "\nConfusion matrix:"
    )

    print(
        cm
    )

    # -----------------------------------------------------------------
    # SAVE MODEL
    # -----------------------------------------------------------------

    joblib.dump(
        model,
        MODEL_FILE
    )

    print(
        f"\n[SAVED] {MODEL_FILE}"
    )

    # -----------------------------------------------------------------
    # SAVE EVALUATION
    # -----------------------------------------------------------------

    evaluation = pd.DataFrame([
        {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "positive_total": int((y == 1).sum()),
            "negative_total": int((y == 0).sum()),
        }
    ])

    evaluation.to_csv(
        EVALUATION_FILE,
        index=False
    )

    print(
        f"[SAVED] {EVALUATION_FILE}"
    )

    # -----------------------------------------------------------------
    # FEATURE IMPORTANCE
    # -----------------------------------------------------------------

    importance = pd.DataFrame({
        "feature": list(features.keys()),
        "importance": model.feature_importances_,
    }).sort_values(
        "importance",
        ascending=False
    )

    importance.to_csv(
        IMPORTANCE_FILE,
        index=False
    )

    print(
        f"[SAVED] {IMPORTANCE_FILE}"
    )

    # -----------------------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------------------

    write_summary(
        "TRAINED",
        "Both verified classes were available and complete real "
        "environmental features were used.",
        len(df),
        int((y == 1).sum()),
        int((y == 0).sum()),
        list(features.keys()),
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "STEP 28 ML TRAINING + EVALUATION COMPLETE"
    )

    print(
        "=" * 70
    )

    return 0


if __name__ == "__main__":
    sys.exit(
        main()
    )