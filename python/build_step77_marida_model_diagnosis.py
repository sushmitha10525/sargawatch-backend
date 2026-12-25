
"""
==============================================================================
SARGAWATCH STEP 77
MARIDA MODEL FAILURE DIAGNOSIS
==============================================================================

PURPOSE
-------
Diagnose why the Step 75 MARIDA segmentation model achieved:

    High pixel accuracy
    BUT very low macro precision / recall / F1 / IoU / Dice

Step 76 independently evaluated the official MARIDA test split and reported:

    Pixel accuracy  : ~99%
    Macro F1        : ~6%

This indicates possible class collapse, minority-class failure,
class-weighting failure, or prediction-distribution imbalance.

IMPORTANT SCIENTIFIC RULES
---------------------------
1. NO TRAINING.
2. NO MODEL WEIGHT MODIFICATION.
3. NO MARIDA modification.
4. NO test-set training.
5. NO test-set model selection.
6. NO new labels.
7. NO synthetic data.
8. NO imputation.
9. NO interpolation.
10. NO augmentation.
11. Official MARIDA test results are READ ONLY.
12. Step 75 model is READ ONLY.
13. Step 76 results are READ ONLY.
14. Diagnosis only.
15. No claim that the model is fixed.

INPUTS
-------
Step 70:
    processed_data/step70_marida/
        step70_marida_real_ml_tensor_batch_loader.csv

Step 75:
    processed_data/step75_marida/
        step75_marida_corrected_segmentation_model.keras
        step75_marida_training_history.json
        step75_marida_training_summary.json
        step75_marida_training_audit.json
        step75_marida_class_weights.csv
        step75_marida_train_distribution.csv
        step75_marida_validation_distribution.csv

Step 76:
    processed_data/step76_marida/
        step76_marida_test_metrics.json
        step76_marida_test_class_metrics.csv
        step76_marida_test_predictions.csv
        step76_marida_test_audit.json
        step76_marida_test_audit.csv
        step76_marida_test_model_sha256.txt

OUTPUTS
-------
processed_data/step77_marida/

    step77_marida_model_diagnosis.json
    step77_marida_class_diagnosis.csv
    step77_marida_prediction_distribution.csv
    step77_marida_confusion_analysis.csv
    step77_marida_training_history_analysis.csv
    step77_marida_recommendation.txt

==============================================================================
"""

import os

# Reduce TensorFlow informational output.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf


# =============================================================================
# CONFIGURATION
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"

STEP70_DIR = PROCESSED_DIR / "step70_marida"
STEP75_DIR = PROCESSED_DIR / "step75_marida"
STEP76_DIR = PROCESSED_DIR / "step76_marida"
STEP77_DIR = PROCESSED_DIR / "step77_marida"


STEP70_MANIFEST = (
    STEP70_DIR /
    "step70_marida_real_ml_tensor_batch_loader.csv"
)


STEP75_MODEL = (
    STEP75_DIR /
    "step75_marida_corrected_segmentation_model.keras"
)

STEP75_HISTORY = (
    STEP75_DIR /
    "step75_marida_training_history.json"
)

STEP75_SUMMARY = (
    STEP75_DIR /
    "step75_marida_training_summary.json"
)

STEP75_AUDIT = (
    STEP75_DIR /
    "step75_marida_training_audit.json"
)

STEP75_CLASS_WEIGHTS = (
    STEP75_DIR /
    "step75_marida_class_weights.csv"
)

STEP75_TRAIN_DISTRIBUTION = (
    STEP75_DIR /
    "step75_marida_train_distribution.csv"
)

STEP75_VAL_DISTRIBUTION = (
    STEP75_DIR /
    "step75_marida_validation_distribution.csv"
)


STEP76_METRICS = (
    STEP76_DIR /
    "step76_marida_test_metrics.json"
)

STEP76_CLASS_METRICS = (
    STEP76_DIR /
    "step76_marida_test_class_metrics.csv"
)

STEP76_PREDICTIONS = (
    STEP76_DIR /
    "step76_marida_test_predictions.csv"
)

STEP76_AUDIT = (
    STEP76_DIR /
    "step76_marida_test_audit.json"
)

STEP76_AUDIT_CSV = (
    STEP76_DIR /
    "step76_marida_test_audit.csv"
)

STEP76_MODEL_HASH = (
    STEP76_DIR /
    "step76_marida_test_model_sha256.txt"
)


# =============================================================================
# OUTPUTS
# =============================================================================

OUTPUT_DIAGNOSIS = (
    STEP77_DIR /
    "step77_marida_model_diagnosis.json"
)

OUTPUT_CLASS_DIAGNOSIS = (
    STEP77_DIR /
    "step77_marida_class_diagnosis.csv"
)

OUTPUT_PREDICTION_DISTRIBUTION = (
    STEP77_DIR /
    "step77_marida_prediction_distribution.csv"
)

OUTPUT_CONFUSION_ANALYSIS = (
    STEP77_DIR /
    "step77_marida_confusion_analysis.csv"
)

OUTPUT_HISTORY_ANALYSIS = (
    STEP77_DIR /
    "step77_marida_training_history_analysis.csv"
)

OUTPUT_RECOMMENDATION = (
    STEP77_DIR /
    "step77_marida_recommendation.txt"
)


# =============================================================================
# EXPECTED MODEL CONFIGURATION
# =============================================================================

EXPECTED_IMAGE_SIZE = 256
EXPECTED_INPUT_CHANNELS = 11
EXPECTED_NUM_CLASSES = 16

DENSE_SARGASSUM_CLASS = 2
SPARSE_SARGASSUM_CLASS = 3

SARGASSUM_CLASSES = {
    DENSE_SARGASSUM_CLASS,
    SPARSE_SARGASSUM_CLASS,
}


# =============================================================================
# HELPERS
# =============================================================================

def section(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def fail(message):
    raise RuntimeError(message)


def save_json(path, data):
    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            data,
            f,
            indent=2,
            default=json_safe
        )


def json_safe(value):

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.bool_):
        return bool(value)

    return value


def sha256_file(path):

    sha = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            chunk = f.read(
                1024 * 1024
            )

            if not chunk:
                break

            sha.update(chunk)

    return sha.hexdigest()


def load_json(path):

    if not path.exists():
        return None

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:
        return json.load(f)


# =============================================================================
# FILE VALIDATION
# =============================================================================

def check_inputs():

    section(
        "1. CHECKING STEP 77 INPUTS"
    )

    required = [
        STEP70_MANIFEST,
        STEP75_MODEL,
        STEP75_HISTORY,
        STEP75_SUMMARY,
        STEP75_AUDIT,
        STEP75_CLASS_WEIGHTS,
        STEP75_TRAIN_DISTRIBUTION,
        STEP75_VAL_DISTRIBUTION,
        STEP76_METRICS,
        STEP76_CLASS_METRICS,
        STEP76_PREDICTIONS,
        STEP76_AUDIT,
        STEP76_AUDIT_CSV,
        STEP76_MODEL_HASH,
    ]

    missing = []

    for path in required:

        if path.exists():

            print(
                f"PASS: {path.name}"
            )

        else:

            print(
                f"MISSING: {path}"
            )

            missing.append(
                path
            )

    if missing:

        fail(
            "Required Step 75/76 input files are missing."
        )

    print()
    print(
        "PASS: All Step 77 diagnostic inputs found."
    )


# =============================================================================
# MODEL AUDIT
# =============================================================================

def inspect_model():

    section(
        "2. INSPECTING STEP 75 MODEL"
    )

    model = tf.keras.models.load_model(
        STEP75_MODEL,
        compile=False
    )

    print(
        f"Model input shape : {model.input_shape}"
    )

    print(
        f"Model output shape: {model.output_shape}"
    )

    input_shape = model.input_shape
    output_shape = model.output_shape

    if isinstance(
        input_shape,
        list
    ):
        fail(
            "Step 75 model has multiple inputs."
        )

    if isinstance(
        output_shape,
        list
    ):
        fail(
            "Step 75 model has multiple outputs."
        )

    input_channels = int(
        input_shape[-1]
    )

    num_classes = int(
        output_shape[-1]
    )

    if input_channels != EXPECTED_INPUT_CHANNELS:

        fail(
            "Unexpected model input channel count: "
            f"{input_channels}"
        )

    if num_classes != EXPECTED_NUM_CLASSES:

        fail(
            "Unexpected model class count: "
            f"{num_classes}"
        )

    model_hash = sha256_file(
        STEP75_MODEL
    )

    print(
        f"Model SHA256: {model_hash}"
    )

    print()
    print(
        "PASS: Model architecture matches Step 75 configuration."
    )

    return {
        "model_input_shape":
            str(model.input_shape),

        "model_output_shape":
            str(model.output_shape),

        "input_channels":
            input_channels,

        "num_classes":
            num_classes,

        "model_sha256":
            model_hash,
    }


# =============================================================================
# STEP 75 TRAINING SUMMARY
# =============================================================================

def inspect_training_summary():

    section(
        "3. INSPECTING STEP 75 TRAINING SUMMARY"
    )

    summary = load_json(
        STEP75_SUMMARY
    )

    if summary is None:

        fail(
            "Step 75 training summary could not be loaded."
        )

    fields = [
        "original_train_patches",
        "original_validation_patches",
        "valid_train_patches_used",
        "valid_validation_patches_used",
        "invalid_train_or_validation_patches_excluded",
        "epochs_requested",
        "epochs_completed",
        "best_validation_loss",
        "batch_size",
        "learning_rate",
        "num_classes",
        "input_channels",
        "dense_sargassum_class",
        "sparse_sargassum_class",
        "loss",
        "sargassum_weight_multiplier",
        "maximum_class_weight",
    ]

    result = {}

    for field in fields:

        value = summary.get(
            field
        )

        result[field] = value

        print(
            f"{field}: {value}"
        )

    return result


# =============================================================================
# TRAINING HISTORY
# =============================================================================

def inspect_training_history():

    section(
        "4. ANALYSING STEP 75 TRAINING HISTORY"
    )

    history = load_json(
        STEP75_HISTORY
    )

    if history is None:

        fail(
            "Step 75 training history could not be loaded."
        )

    loss = history.get(
        "loss",
        []
    )

    val_loss = history.get(
        "val_loss",
        []
    )

    pixel_accuracy = history.get(
        "pixel_accuracy",
        []
    )

    val_pixel_accuracy = history.get(
        "val_pixel_accuracy",
        []
    )

    epochs = max(
        len(loss),
        len(val_loss),
        len(pixel_accuracy),
        len(val_pixel_accuracy)
    )

    rows = []

    for i in range(epochs):

        row = {
            "epoch":
                i + 1,

            "loss":
                loss[i]
                if i < len(loss)
                else None,

            "val_loss":
                val_loss[i]
                if i < len(val_loss)
                else None,

            "pixel_accuracy":
                pixel_accuracy[i]
                if i < len(pixel_accuracy)
                else None,

            "val_pixel_accuracy":
                val_pixel_accuracy[i]
                if i < len(val_pixel_accuracy)
                else None,
        }

        rows.append(
            row
        )

    history_df = pd.DataFrame(
        rows
    )

    history_df.to_csv(
        OUTPUT_HISTORY_ANALYSIS,
        index=False
    )

    print(
        f"History epochs available: {epochs}"
    )

    if len(val_loss) > 0:

        best_epoch = int(
            np.argmin(
                np.asarray(val_loss)
            ) + 1
        )

        best_value = float(
            np.min(
                np.asarray(val_loss)
            )
        )

        print(
            f"Best validation loss: "
            f"{best_value:.8f}"
        )

        print(
            f"Best validation epoch: "
            f"{best_epoch}"
        )

    else:

        best_epoch = None
        best_value = None

    return {
        "epochs_available":
            epochs,

        "best_validation_epoch":
            best_epoch,

        "best_validation_loss":
            best_value,

        "history":
            history_df,
    }


# =============================================================================
# CLASS WEIGHTS
# =============================================================================

def inspect_class_weights():

    section(
        "5. ANALYSING STEP 75 CLASS WEIGHTS"
    )

    df = pd.read_csv(
        STEP75_CLASS_WEIGHTS
    )

    required = {
        "class",
        "train_pixel_count",
        "class_weight",
    }

    missing = required - set(
        df.columns
    )

    if missing:

        fail(
            "Step 75 class-weight file is missing columns: "
            f"{sorted(missing)}"
        )

    for _, row in df.iterrows():

        cls = int(
            row["class"]
        )

        count = int(
            row["train_pixel_count"]
        )

        weight = float(
            row["class_weight"]
        )

        tag = ""

        if cls in SARGASSUM_CLASSES:
            tag = "  <-- SARGASSUM"

        print(
            f"Class {cls:2d}: "
            f"pixels={count:,} "
            f"weight={weight:.6f}"
            f"{tag}"
        )

    return df


# =============================================================================
# TRAIN / VALIDATION DISTRIBUTIONS
# =============================================================================

def inspect_distribution(
    path,
    name
):

    section(
        f"6. ANALYSING {name.upper()} CLASS DISTRIBUTION"
    )

    df = pd.read_csv(
        path
    )

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Columns: {list(df.columns)}"
    )

    print()

    print(
        df.to_string(
            index=False
        )
    )

    return df


# =============================================================================
# STEP 76 TEST METRICS
# =============================================================================

def inspect_test_metrics():

    section(
        "7. READING STEP 76 INDEPENDENT TEST METRICS"
    )

    metrics = load_json(
        STEP76_METRICS
    )

    if metrics is None:

        fail(
            "Step 76 metrics JSON could not be loaded."
        )

    fields = [
        "official_test_patches",
        "evaluated_test_patches",
        "excluded_test_patches",
        "total_test_pixels",
        "correct_test_pixels",
        "pixel_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "macro_iou",
        "macro_dice",
        "model_input_shape",
        "model_output_shape",
        "expected_input_channels",
        "expected_output_classes",
    ]

    result = {}

    for field in fields:

        value = metrics.get(
            field
        )

        result[field] = value

        print(
            f"{field}: {value}"
        )

    return metrics


# =============================================================================
# TEST CLASS METRICS
# =============================================================================

def analyse_test_classes():

    section(
        "8. ANALYSING STEP 76 CLASS METRICS"
    )

    df = pd.read_csv(
        STEP76_CLASS_METRICS
    )

    required = {
        "class_id",
        "support_pixels",
        "true_positive",
        "false_positive",
        "false_negative",
        "precision",
        "recall",
        "f1",
        "iou",
        "dice",
    }

    missing = required - set(
        df.columns
    )

    if missing:

        fail(
            "Step 76 class metrics missing columns: "
            f"{sorted(missing)}"
        )

    diagnosis_rows = []

    for _, row in df.iterrows():

        cls = int(
            row["class_id"]
        )

        support = int(
            row["support_pixels"]
        )

        precision = float(
            row["precision"]
        )

        recall = float(
            row["recall"]
        )

        f1 = float(
            row["f1"]
        )

        iou = float(
            row["iou"]
        )

        dice = float(
            row["dice"]
        )

        tp = int(
            row["true_positive"]
        )

        fp = int(
            row["false_positive"]
        )

        fn = int(
            row["false_negative"]
        )

        if cls in SARGASSUM_CLASSES:

            class_type = (
                "SARGASSUM"
            )

        else:

            class_type = (
                "NON_SARGASSUM"
            )

        if support == 0:

            diagnosis = (
                "NO_TRUE_TEST_PIXELS"
            )

        elif recall == 0.0:

            diagnosis = (
                "COMPLETE_RECALL_FAILURE"
            )

        elif recall < 0.05:

            diagnosis = (
                "SEVERE_RECALL_FAILURE"
            )

        elif f1 < 0.10:

            diagnosis = (
                "VERY_LOW_F1"
            )

        elif f1 < 0.25:

            diagnosis = (
                "LOW_F1"
            )

        else:

            diagnosis = (
                "NONZERO_PERFORMANCE"
            )

        if cls in SARGASSUM_CLASSES:

            if recall == 0.0:

                diagnosis = (
                    "SARGASSUM_NOT_DETECTED"
                )

            elif recall < 0.10:

                diagnosis = (
                    "SARGASSUM_DETECTION_VERY_WEAK"
                )

        diagnosis_rows.append(
            {
                "class_id":
                    cls,

                "class_type":
                    class_type,

                "support_pixels":
                    support,

                "true_positive":
                    tp,

                "false_positive":
                    fp,

                "false_negative":
                    fn,

                "precision":
                    precision,

                "recall":
                    recall,

                "f1":
                    f1,

                "iou":
                    iou,

                "dice":
                    dice,

                "diagnosis":
                    diagnosis,
            }
        )

        tag = ""

        if cls in SARGASSUM_CLASSES:

            tag = "  <-- SARGASSUM"

        print(
            f"Class {cls:2d}"
            f"{tag}: "
            f"support={support:,} "
            f"precision={precision:.6f} "
            f"recall={recall:.6f} "
            f"F1={f1:.6f} "
            f"IoU={iou:.6f}"
        )

    result_df = pd.DataFrame(
        diagnosis_rows
    )

    result_df.to_csv(
        OUTPUT_CLASS_DIAGNOSIS,
        index=False
    )

    return result_df


# =============================================================================
# PREDICTION DISTRIBUTION
# =============================================================================

def analyse_prediction_distribution():

    section(
        "9. ANALYSING TEST PREDICTION DISTRIBUTION"
    )

    df = pd.read_csv(
        STEP76_PREDICTIONS
    )

    print(
        f"Prediction rows: {len(df):,}"
    )

    print(
        f"Columns: {list(df.columns)}"
    )

    distribution_rows = []

    if "pixels" in df.columns:

        total_pixels = int(
            df["pixels"].sum()
        )

    else:

        total_pixels = 0

    if total_pixels > 0:

        evaluated_patch_count = len(
            df
        )

        distribution_rows.append(
            {
                "source":
                    "step76_patch_predictions",

                "evaluated_patches":
                    evaluated_patch_count,

                "total_pixels":
                    total_pixels,
            }
        )

    # -----------------------------------------------------------------
    # Patch-level prediction information is available in Step 76,
    # but Step 76 intentionally did not store per-class prediction
    # histograms for each patch.
    #
    # Therefore this section reports what can safely be derived from
    # the immutable Step 76 prediction CSV.
    # -----------------------------------------------------------------

    if "pixel_accuracy" in df.columns:

        mean_patch_accuracy = float(
            df["pixel_accuracy"].mean()
        )

        median_patch_accuracy = float(
            df["pixel_accuracy"].median()
        )

        min_patch_accuracy = float(
            df["pixel_accuracy"].min()
        )

        max_patch_accuracy = float(
            df["pixel_accuracy"].max()
        )

        distribution_rows.append(
            {
                "source":
                    "step76_patch_predictions",

                "mean_patch_pixel_accuracy":
                    mean_patch_accuracy,

                "median_patch_pixel_accuracy":
                    median_patch_accuracy,

                "minimum_patch_pixel_accuracy":
                    min_patch_accuracy,

                "maximum_patch_pixel_accuracy":
                    max_patch_accuracy,
            }
        )

        print(
            f"Mean patch accuracy: "
            f"{mean_patch_accuracy:.6f}"
        )

        print(
            f"Median patch accuracy: "
            f"{median_patch_accuracy:.6f}"
        )

        print(
            f"Minimum patch accuracy: "
            f"{min_patch_accuracy:.6f}"
        )

        print(
            f"Maximum patch accuracy: "
            f"{max_patch_accuracy:.6f}"
        )

    result_df = pd.DataFrame(
        distribution_rows
    )

    result_df.to_csv(
        OUTPUT_PREDICTION_DISTRIBUTION,
        index=False
    )

    return result_df


# =============================================================================
# CONFUSION MATRIX ANALYSIS
# =============================================================================

def analyse_confusion_matrix(
    metrics
):

    section(
        "10. ANALYSING TEST CONFUSION MATRIX"
    )

    confusion = metrics.get(
        "confusion_matrix"
    )

    if confusion is None:

        print(
            "WARNING: Confusion matrix not present."
        )

        return None

    cm = np.asarray(
        confusion,
        dtype=np.int64
    )

    if cm.shape != (
        EXPECTED_NUM_CLASSES,
        EXPECTED_NUM_CLASSES
    ):

        fail(
            "Unexpected confusion matrix shape: "
            f"{cm.shape}"
        )

    rows = []

    for true_class in range(
        EXPECTED_NUM_CLASSES
    ):

        true_total = int(
            cm[
                true_class,
                :
            ].sum()
        )

        predicted_total = int(
            cm[
                :,
                true_class
            ].sum()
        )

        true_positive = int(
            cm[
                true_class,
                true_class
            ]
        )

        false_negative = (
            true_total -
            true_positive
        )

        false_positive = (
            predicted_total -
            true_positive
        )

        recall = (
            true_positive /
            true_total
            if true_total > 0
            else 0.0
        )

        precision = (
            true_positive /
            predicted_total
            if predicted_total > 0
            else 0.0
        )

        rows.append(
            {
                "true_class":
                    true_class,

                "true_class_type":
                    (
                        "SARGASSUM"
                        if true_class
                        in SARGASSUM_CLASSES
                        else "NON_SARGASSUM"
                    ),

                "true_pixels":
                    true_total,

                "predicted_pixels":
                    predicted_total,

                "true_positive":
                    true_positive,

                "false_positive":
                    false_positive,

                "false_negative":
                    false_negative,

                "recall":
                    recall,

                "precision":
                    precision,
            }
        )

    result_df = pd.DataFrame(
        rows
    )

    result_df.to_csv(
        OUTPUT_CONFUSION_ANALYSIS,
        index=False
    )

    print()

    for _, row in result_df.iterrows():

        cls = int(
            row["true_class"]
        )

        tag = ""

        if cls in SARGASSUM_CLASSES:

            tag = "  <-- SARGASSUM"

        print(
            f"Class {cls:2d}"
            f"{tag}: "
            f"true={int(row['true_pixels']):,} "
            f"predicted={int(row['predicted_pixels']):,} "
            f"recall={row['recall']:.6f}"
        )

    return result_df


# =============================================================================
# AUDIT EXCLUDED TEST PATCHES
# =============================================================================

def analyse_exclusions():

    section(
        "11. ANALYSING STEP 76 EXCLUDED PATCHES"
    )

    audit = pd.read_csv(
        STEP76_AUDIT_CSV
    )

    if "status" not in audit.columns:

        print(
            "WARNING: Step 76 audit has no status column."
        )

        return {}

    excluded_df = audit[
        audit["status"].astype(str).str.upper()
        == "EXCLUDED"
    ].copy()

    evaluated_df = audit[
        audit["status"].astype(str).str.upper()
        == "EVALUATED"
    ].copy()

    print(
        f"Evaluated: {len(evaluated_df)}"
    )

    print(
        f"Excluded : {len(excluded_df)}"
    )

    reasons = {}

    if (
        not excluded_df.empty
        and "reason" in excluded_df.columns
    ):

        reason_series = (
            excluded_df["reason"]
            .fillna("")
            .astype(str)
        )

        counts = (
            reason_series
            .value_counts()
        )

        print()

        print(
            "EXCLUSION REASONS:"
        )

        for reason, count in counts.items():

            print(
                f"  {count} : {reason}"
            )

            reasons[
                reason
            ] = int(count)

    return {
        "evaluated":
            len(evaluated_df),

        "excluded":
            len(excluded_df),

        "reasons":
            reasons,
    }


# =============================================================================
# DIAGNOSIS LOGIC
# =============================================================================

def determine_diagnosis(
    metrics,
    class_df,
    confusion_df,
    training_summary,
    history_info,
    class_weights
):

    section(
        "12. DETERMINING ROOT-CAUSE CATEGORY"
    )

    pixel_accuracy = float(
        metrics.get(
            "pixel_accuracy",
            0.0
        )
    )

    macro_f1 = float(
        metrics.get(
            "macro_f1",
            0.0
        )
    )

    macro_recall = float(
        metrics.get(
            "macro_recall",
            0.0
        )
    )

    macro_iou = float(
        metrics.get(
            "macro_iou",
            0.0
        )
    )

    sargassum_df = class_df[
        class_df["class_id"].isin(
            SARGASSUM_CLASSES
        )
    ].copy()

    sargassum_support = int(
        sargassum_df[
            "support_pixels"
        ].sum()
    )

    sargassum_tp = int(
        sargassum_df[
            "true_positive"
        ].sum()
    )

    sargassum_fn = int(
        sargassum_df[
            "false_negative"
        ].sum()
    )

    sargassum_recall = (
        sargassum_tp /
        (sargassum_tp + sargassum_fn)
        if (
            sargassum_tp +
            sargassum_fn
        ) > 0
        else 0.0
    )

    # -----------------------------------------------------------------
    # Main warning:
    # -----------------------------------------------------------------

    if (
        pixel_accuracy > 0.95
        and macro_f1 < 0.20
    ):

        diagnosis_category = (
            "SEVERE_CLASS_IMBALANCE_OR_CLASS_COLLAPSE"
        )

        diagnosis_text = (
            "The model has very high overall pixel accuracy "
            "but very poor macro F1. This means dominant classes "
            "are likely being predicted correctly while minority "
            "classes, especially Sargassum, are poorly detected."
        )

    else:

        diagnosis_category = (
            "GENERAL_SEGMENTATION_PERFORMANCE_PROBLEM"
        )

        diagnosis_text = (
            "The model does not show the expected segmentation "
            "performance. Additional training diagnosis is required."
        )

    # -----------------------------------------------------------------
    # Sargassum-specific diagnosis
    # -----------------------------------------------------------------

    if (
        sargassum_support > 0
        and sargassum_recall < 0.10
    ):

        sargassum_diagnosis = (
            "SARGASSUM_DETECTION_FAILURE"
        )

    elif (
        sargassum_support > 0
        and sargassum_recall < 0.25
    ):

        sargassum_diagnosis = (
            "SARGASSUM_DETECTION_WEAK"
        )

    else:

        sargassum_diagnosis = (
            "SARGASSUM_DETECTION_NONZERO"
        )

    # -----------------------------------------------------------------
    # Weight analysis
    # -----------------------------------------------------------------

    weight_info = {}

    for cls in SARGASSUM_CLASSES:

        row = class_weights[
            class_weights["class"]
            == cls
        ]

        if not row.empty:

            weight_info[
                str(cls)
            ] = float(
                row.iloc[0][
                    "class_weight"
                ]
            )

    # -----------------------------------------------------------------
    # Training duration
    # -----------------------------------------------------------------

    epochs_completed = (
        training_summary.get(
            "epochs_completed"
        )
    )

    best_val_loss = (
        training_summary.get(
            "best_validation_loss"
        )
    )

    best_epoch = (
        history_info.get(
            "best_validation_epoch"
        )
    )

    # -----------------------------------------------------------------
    # Determine whether current Step 75
    # was only partially trained.
    # -----------------------------------------------------------------

    if (
        epochs_completed is not None
        and int(epochs_completed) < 30
    ):

        training_duration_diagnosis = (
            "TRAINING_STOPPED_BEFORE_REQUESTED_30_EPOCHS"
        )

    else:

        training_duration_diagnosis = (
            "FULL_REQUESTED_EPOCH_RANGE_OR_EARLY_STOPPING"
        )

    print()
    print(
        f"Diagnosis category:"
        f" {diagnosis_category}"
    )

    print(
        f"Sargassum support:"
        f" {sargassum_support:,}"
    )

    print(
        f"Sargassum recall:"
        f" {sargassum_recall:.6f}"
    )

    print(
        f"Sargassum diagnosis:"
        f" {sargassum_diagnosis}"
    )

    print(
        f"Training diagnosis:"
        f" {training_duration_diagnosis}"
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "Step 77 is a diagnosis only."
    )

    print(
        "No model weights are changed."
    )

    return {
        "diagnosis_category":
            diagnosis_category,

        "diagnosis_text":
            diagnosis_text,

        "sargassum_diagnosis":
            sargassum_diagnosis,

        "sargassum_support_pixels":
            sargassum_support,

        "sargassum_true_positive":
            sargassum_tp,

        "sargassum_false_negative":
            sargassum_fn,

        "sargassum_recall":
            sargassum_recall,

        "pixel_accuracy":
            pixel_accuracy,

        "macro_f1":
            macro_f1,

        "macro_recall":
            macro_recall,

        "macro_iou":
            macro_iou,

        "sargassum_class_weights":
            weight_info,

        "epochs_completed":
            epochs_completed,

        "best_validation_loss":
            best_val_loss,

        "best_validation_epoch":
            best_epoch,

        "training_duration_diagnosis":
            training_duration_diagnosis,
    }


# =============================================================================
# RECOMMENDATION
# =============================================================================

def create_recommendation(
    diagnosis
):

    section(
        "13. STEP 77 RECOMMENDATION"
    )

    category = diagnosis[
        "diagnosis_category"
    ]

    sargassum = diagnosis[
        "sargassum_diagnosis"
    ]

    if category == (
        "SEVERE_CLASS_IMBALANCE_OR_CLASS_COLLAPSE"
    ):

        recommendation = """
STEP 77 DIAGNOSIS
=================

The Step 76 independent test result is NOT sufficient to declare
the MARIDA segmentation model successful.

Observed pattern:

    Very high pixel accuracy
    Very low macro F1
    Very low macro recall
    Very low macro IoU

This is consistent with dominant-class prediction and minority-class
failure.

Sargassum detection must be investigated before another model is
trained.

NEXT ACTION
-----------

Do NOT use the official MARIDA test split for another training run.

Do NOT modify MARIDA test images or masks.

Do NOT create synthetic Sargassum pixels.

Do NOT create artificial negative labels.

The next training step should be based only on the official MARIDA
TRAIN split, with the official VALIDATION split used for monitoring.

Before changing the loss function, inspect the Step 77 class diagnosis
and confusion analysis.

The likely next training correction is:

    1. Preserve all real MARIDA labels.
    2. Preserve the 16-class segmentation problem.
    3. Keep the official train/validation/test split.
    4. Increase minority/Sargassum learning signal only through
       a scientifically justified training objective.
    5. Evaluate the new model independently on the official test
       split only after training is completely finished.
    6. Compare Sargassum class recall/F1/IoU, not pixel accuracy alone.

CURRENT STATUS
--------------

ML TRAINING IS NOT YET SCIENTIFICALLY ACCEPTABLE AS A SUCCESS.

Step 76 is a valid independent evaluation,
but its metrics show that Step 75 has not solved the
Sargassum segmentation problem.

The next step should therefore be a NEW TRAINING EXPERIMENT,
not another test-only evaluation.
"""

    else:

        recommendation = """
STEP 77 DIAGNOSIS
=================

The current test metrics do not yet justify declaring the
segmentation model successful.

Further model diagnosis is required before changing the
training objective.

Do not use the official test split for training or tuning.
"""

    if sargassum == (
        "SARGASSUM_DETECTION_FAILURE"
    ):

        recommendation += """

SARGASSUM-SPECIFIC WARNING
--------------------------

The official test data contains Sargassum pixels, but the current
model has extremely weak Sargassum recall.

Therefore the main target for the next training experiment is:

    Sargassum recall
    Sargassum F1
    Sargassum IoU

A high overall pixel accuracy by itself must NOT be used as evidence
that Sargassum detection works.
"""

    with open(
        OUTPUT_RECOMMENDATION,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            recommendation.strip()
        )

    print(
        recommendation.strip()
    )

    return recommendation.strip()


# =============================================================================
# MAIN
# =============================================================================

def main():

    print()
    print("=" * 78)
    print("SARGAWATCH STEP 77")
    print("MARIDA MODEL FAILURE DIAGNOSIS")
    print("=" * 78)

    STEP77_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # -----------------------------------------------------------------
    # 1
    # -----------------------------------------------------------------

    check_inputs()

    # -----------------------------------------------------------------
    # 2
    # -----------------------------------------------------------------

    model_info = inspect_model()

    # -----------------------------------------------------------------
    # 3
    # -----------------------------------------------------------------

    training_summary = (
        inspect_training_summary()
    )

    # -----------------------------------------------------------------
    # 4
    # -----------------------------------------------------------------

    history_info = (
        inspect_training_history()
    )

    # -----------------------------------------------------------------
    # 5
    # -----------------------------------------------------------------

    class_weights = (
        inspect_class_weights()
    )

    # -----------------------------------------------------------------
    # 6
    # -----------------------------------------------------------------

    train_distribution = (
        inspect_distribution(
            STEP75_TRAIN_DISTRIBUTION,
            "Step 75 training"
        )
    )

    val_distribution = (
        inspect_distribution(
            STEP75_VAL_DISTRIBUTION,
            "Step 75 validation"
        )
    )

    # -----------------------------------------------------------------
    # 7
    # -----------------------------------------------------------------

    test_metrics = (
        inspect_test_metrics()
    )

    # -----------------------------------------------------------------
    # 8
    # -----------------------------------------------------------------

    class_diagnosis = (
        analyse_test_classes()
    )

    # -----------------------------------------------------------------
    # 9
    # -----------------------------------------------------------------

    prediction_distribution = (
        analyse_prediction_distribution()
    )

    # -----------------------------------------------------------------
    # 10
    # -----------------------------------------------------------------

    confusion_analysis = (
        analyse_confusion_matrix(
            test_metrics
        )
    )

    # -----------------------------------------------------------------
    # 11
    # -----------------------------------------------------------------

    exclusions = (
        analyse_exclusions()
    )

    # -----------------------------------------------------------------
    # 12
    # -----------------------------------------------------------------

    diagnosis = determine_diagnosis(
        test_metrics,
        class_diagnosis,
        confusion_analysis,
        training_summary,
        history_info,
        class_weights,
    )

    # -----------------------------------------------------------------
    # 13
    # -----------------------------------------------------------------

    recommendation = create_recommendation(
        diagnosis
    )

    # -----------------------------------------------------------------
    # FINAL JSON
    # -----------------------------------------------------------------

    diagnosis_document = {

        "step":
            77,

        "status":
            "DIAGNOSIS_COMPLETED",

        "purpose":
            "Diagnose Step 75 MARIDA model performance after independent Step 76 test evaluation.",

        "training_performed":
            False,

        "model_modified":
            False,

        "marida_modified":
            False,

        "test_split_used_for_training":
            False,

        "test_split_used_for_model_selection":
            False,

        "new_labels_created":
            False,

        "synthetic_data_created":
            False,

        "imputation_used":
            False,

        "interpolation_used":
            False,

        "augmentation_used":
            False,

        "model":
            model_info,

        "training_summary":
            training_summary,

        "test_metrics":
            test_metrics,

        "diagnosis":
            diagnosis,

        "test_exclusions":
            exclusions,

        "recommendation":
            recommendation,

        "input_files":
            {
                "step70_manifest":
                    str(STEP70_MANIFEST),

                "step75_model":
                    str(STEP75_MODEL),

                "step75_history":
                    str(STEP75_HISTORY),

                "step75_summary":
                    str(STEP75_SUMMARY),

                "step75_class_weights":
                    str(STEP75_CLASS_WEIGHTS),

                "step75_train_distribution":
                    str(STEP75_TRAIN_DISTRIBUTION),

                "step75_validation_distribution":
                    str(STEP75_VAL_DISTRIBUTION),

                "step76_metrics":
                    str(STEP76_METRICS),

                "step76_class_metrics":
                    str(STEP76_CLASS_METRICS),

                "step76_predictions":
                    str(STEP76_PREDICTIONS),

                "step76_audit":
                    str(STEP76_AUDIT_CSV),
            },

        "output_files":
            {
                "diagnosis":
                    str(OUTPUT_DIAGNOSIS),

                "class_diagnosis":
                    str(OUTPUT_CLASS_DIAGNOSIS),

                "prediction_distribution":
                    str(OUTPUT_PREDICTION_DISTRIBUTION),

                "confusion_analysis":
                    str(OUTPUT_CONFUSION_ANALYSIS),

                "training_history_analysis":
                    str(OUTPUT_HISTORY_ANALYSIS),

                "recommendation":
                    str(OUTPUT_RECOMMENDATION),
            },
    }

    save_json(
        OUTPUT_DIAGNOSIS,
        diagnosis_document
    )

    # -----------------------------------------------------------------
    # FINAL
    # -----------------------------------------------------------------

    print()
    print("=" * 78)
    print("STEP 77 COMPLETED")
    print("=" * 78)

    print()
    print(
        "DIAGNOSIS:"
    )

    print(
        diagnosis[
            "diagnosis_category"
        ]
    )

    print()
    print(
        "SARGASSUM:"
    )

    print(
        diagnosis[
            "sargassum_diagnosis"
        ]
    )

    print()
    print(
        "Sargassum recall:"
    )

    print(
        f"{diagnosis['sargassum_recall']:.6f}"
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "Step 77 did NOT train the model."
    )

    print(
        "Step 77 did NOT modify MARIDA."
    )

    print(
        "Step 77 did NOT modify the Step 75 model."
    )

    print()
    print(
        "Diagnosis file:"
    )

    print(
        OUTPUT_DIAGNOSIS
    )

    print()
    print(
        "Recommendation file:"
    )

    print(
        OUTPUT_RECOMMENDATION
    )

    print()
    print("=" * 78)


if __name__ == "__main__":
    main()