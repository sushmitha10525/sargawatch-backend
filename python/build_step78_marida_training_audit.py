
"""
========================================================================
SARGAWATCH STEP 78
MARIDA TRAINING AUDIT
========================================================================

PURPOSE
-------
Audit the official MARIDA TRAIN + VALIDATION training data and the
Step 75 training configuration before starting a corrected training
experiment.

STEP 77 FINDING
---------------
Step 75 model showed:

    Sargassum class 2 recall = 0
    Sargassum class 3 recall = 0
    Sargassum detection failure
    Severe class imbalance / class collapse
    Training stopped after 8 epochs instead of requested 30

STEP 78 DOES NOT:
    - train a model
    - modify MARIDA
    - modify images
    - modify masks
    - modify Step 75 model
    - modify the official test split
    - create labels
    - create synthetic pixels
    - impute values
    - interpolate values
    - augment images
    - resize images
    - remap bands

STEP 78 ONLY:
    - audits the official manifest
    - audits train/validation distributions
    - audits class weights
    - audits Step 75 configuration
    - audits Step 76 failure metrics
    - inspects the prepared tensor loader
    - calculates minority-class statistics
    - identifies training-collapse risk
    - creates a recommendation for Step 79

IMPORTANT
---------
The official MARIDA TEST split is NOT used for training decisions.
The test split is only referenced through Step 76's already-generated
metrics.

========================================================================
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# =========================================================================
# PATH CONFIGURATION
# =========================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = SCRIPT_DIR / "processed_data"

STEP70_DIR = PROCESSED_DIR / "step70_marida"
STEP75_DIR = PROCESSED_DIR / "step75_marida"
STEP76_DIR = PROCESSED_DIR / "step76_marida"
STEP78_DIR = PROCESSED_DIR / "step78_marida"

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

STEP75_TRAIN_DIST = (
    STEP75_DIR /
    "step75_marida_train_distribution.csv"
)

STEP75_VAL_DIST = (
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

# MARIDA archive
MARIDA_ZIP = (
    SCRIPT_DIR /
    "datasets" /
    "satellite_sargassum" /
    "downloads" /
    "MARIDA.zip"
)


# =========================================================================
# CONSTANTS
# =========================================================================

NUM_CLASSES = 16
SARGASSUM_CLASSES = [2, 3]

EXPECTED_CHANNELS = 11
EXPECTED_HEIGHT = 256
EXPECTED_WIDTH = 256

REQUESTED_EPOCHS_STEP75 = 30
BATCH_SIZE_STEP75 = 4
LEARNING_RATE_STEP75 = 0.0001

MINORITY_WARNING_PERCENT = 0.01
DOMINANT_CLASS_WARNING_PERCENT = 95.0

STEP78_VERSION = "1.0"


# =========================================================================
# HELPERS
# =========================================================================

def banner(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def pass_msg(message: str) -> None:
    print(f"PASS: {message}")


def warn_msg(message: str) -> None:
    print(f"WARNING: {message}")


def fail_msg(message: str) -> None:
    print(f"FAIL: {message}")


def ensure_output_dir() -> None:
    STEP78_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )


def safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None

        x = float(value)

        if not math.isfinite(x):
            return None

        return x

    except Exception:
        return None


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df.columns = [
        str(c).strip().lower()
        for c in df.columns
    ]

    return df


def find_column(
    df: pd.DataFrame,
    candidates: List[str]
) -> Optional[str]:

    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    return None


def load_csv_if_exists(path: Path) -> Optional[pd.DataFrame]:

    if not path.exists():
        return None

    try:
        df = pd.read_csv(path)
        return normalize_columns(df)

    except Exception as exc:
        warn_msg(
            f"Could not read {path.name}: {type(exc).__name__}: {exc}"
        )

        return None


# =========================================================================
# INPUT CHECK
# =========================================================================

def check_inputs() -> Dict[str, bool]:

    banner("1. CHECKING STEP 78 INPUTS")

    required = {
        "step70_manifest": STEP70_MANIFEST,
        "step75_model": STEP75_MODEL,
        "step75_history": STEP75_HISTORY,
        "step75_summary": STEP75_SUMMARY,
        "step75_audit": STEP75_AUDIT,
        "step75_class_weights": STEP75_CLASS_WEIGHTS,
        "step75_train_distribution": STEP75_TRAIN_DIST,
        "step75_validation_distribution": STEP75_VAL_DIST,
        "step76_metrics": STEP76_METRICS,
        "step76_class_metrics": STEP76_CLASS_METRICS,
        "step76_predictions": STEP76_PREDICTIONS,
        "step76_audit": STEP76_AUDIT,
        "step76_audit_csv": STEP76_AUDIT_CSV,
        "marida_zip": MARIDA_ZIP,
    }

    status = {}

    for name, path in required.items():

        exists = path.exists()

        status[name] = exists

        if exists:
            pass_msg(f"{path.name}")
        else:
            fail_msg(f"Missing: {path}")

    missing = [
        name
        for name, exists in status.items()
        if not exists
    ]

    if missing:
        raise FileNotFoundError(
            "Required Step 78 inputs are missing: "
            + ", ".join(missing)
        )

    pass_msg("All Step 78 diagnostic inputs found.")

    return status


# =========================================================================
# MANIFEST AUDIT
# =========================================================================

def audit_manifest() -> Dict[str, Any]:

    banner("2. AUDITING STEP 70 MARIDA MANIFEST")

    df = load_csv_if_exists(STEP70_MANIFEST)

    if df is None or df.empty:
        raise RuntimeError("Step 70 manifest is empty.")

    print(f"Manifest rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    split_col = find_column(
        df,
        ["split", "dataset_split", "set"]
    )

    if split_col is None:
        raise RuntimeError(
            "Could not find official split column in Step 70 manifest."
        )

    split_counts = (
        df[split_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .value_counts()
        .to_dict()
    )

    print()
    print("Official split distribution:")

    for key, value in split_counts.items():
        print(f"  {key}: {value}")

    train_count = int(split_counts.get("train", 0))
    validation_count = int(split_counts.get("validation", 0))
    test_count = int(split_counts.get("test", 0))

    if test_count > 0:
        pass_msg(
            "Official TEST split exists and is excluded from Step 78 training audit."
        )

    image_col = find_column(
        df,
        [
            "image_member",
            "image_reference",
            "image",
            "image_path"
        ]
    )

    mask_col = find_column(
        df,
        [
            "classification_member",
            "mask_member",
            "classification_reference",
            "mask",
            "mask_path"
        ]
    )

    result = {
        "manifest_rows": int(len(df)),
        "split_column": split_col,
        "image_column": image_col,
        "mask_column": mask_col,
        "split_counts": split_counts,
        "train_patches": train_count,
        "validation_patches": validation_count,
        "test_patches": test_count,
    }

    return result


# =========================================================================
# ZIP AUDIT
# =========================================================================

def audit_zip(
    manifest_info: Dict[str, Any]
) -> Dict[str, Any]:

    banner("3. CHECKING OFFICIAL MARIDA ZIP")

    df = load_csv_if_exists(STEP70_MANIFEST)

    if df is None:
        raise RuntimeError("Cannot reload Step 70 manifest.")

    split_col = manifest_info["split_column"]
    image_col = manifest_info["image_column"]
    mask_col = manifest_info["mask_column"]

    if image_col is None or mask_col is None:
        warn_msg(
            "Image/mask member columns unavailable; ZIP member resolution "
            "will be limited."
        )

        return {
            "zip_members": None,
            "train_resolvable_images": None,
            "train_resolvable_masks": None,
            "validation_resolvable_images": None,
            "validation_resolvable_masks": None,
        }

    with zipfile.ZipFile(MARIDA_ZIP, "r") as z:

        members = set(z.namelist())

    print(f"ZIP members: {len(members)}")

    result = {
        "zip_members": len(members),
    }

    for split_name in ["train", "validation"]:

        subset = df[
            df[split_col]
            .astype(str)
            .str.strip()
            .str.lower()
            == split_name
        ]

        image_hits = 0
        mask_hits = 0

        for _, row in subset.iterrows():

            image_ref = str(row[image_col]).strip()
            mask_ref = str(row[mask_col]).strip()

            if image_ref in members:
                image_hits += 1

            if mask_ref in members:
                mask_hits += 1

        result[f"{split_name}_patches"] = int(len(subset))
        result[f"{split_name}_resolvable_images"] = int(image_hits)
        result[f"{split_name}_resolvable_masks"] = int(mask_hits)

        print(
            f"{split_name.capitalize()} images resolvable: "
            f"{image_hits}/{len(subset)}"
        )

        print(
            f"{split_name.capitalize()} masks resolvable: "
            f"{mask_hits}/{len(subset)}"
        )

    return result


# =========================================================================
# STEP 75 MODEL AUDIT
# =========================================================================

def audit_step75_model() -> Dict[str, Any]:

    banner("4. AUDITING STEP 75 MODEL")

    try:
        import tensorflow as tf

    except Exception as exc:
        raise RuntimeError(
            "TensorFlow is required to inspect the Step 75 model."
        ) from exc

    model_sha = sha256_file(STEP75_MODEL)

    print(f"Model SHA256: {model_sha}")

    model = tf.keras.models.load_model(
        STEP75_MODEL,
        compile=False
    )

    input_shape = tuple(model.input_shape)
    output_shape = tuple(model.output_shape)

    print(f"Model input shape : {input_shape}")
    print(f"Model output shape: {output_shape}")

    input_channels = (
        input_shape[-1]
        if len(input_shape) >= 4
        else None
    )

    output_classes = (
        output_shape[-1]
        if len(output_shape) >= 4
        else None
    )

    architecture_ok = (
        input_channels == EXPECTED_CHANNELS
        and output_classes == NUM_CLASSES
    )

    if architecture_ok:
        pass_msg(
            "Step 75 model architecture is compatible with "
            "the expected 11-channel / 16-class configuration."
        )
    else:
        fail_msg(
            "Step 75 model architecture does not match expected configuration."
        )

    result = {
        "sha256": model_sha,
        "input_shape": list(input_shape),
        "output_shape": list(output_shape),
        "input_channels": input_channels,
        "output_classes": output_classes,
        "architecture_matches_expected": architecture_ok,
    }

    del model

    return result


# =========================================================================
# STEP 75 SUMMARY AUDIT
# =========================================================================

def audit_step75_training_summary() -> Dict[str, Any]:

    banner("5. AUDITING STEP 75 TRAINING SUMMARY")

    summary = load_json(STEP75_SUMMARY)

    important_keys = [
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

    for key in important_keys:

        if key in summary:
            print(f"{key}: {summary[key]}")

    epochs_completed = summary.get("epochs_completed")

    if isinstance(epochs_completed, (int, float)):

        if epochs_completed < REQUESTED_EPOCHS_STEP75:

            warn_msg(
                "Step 75 stopped before the requested 30 epochs."
            )

        else:

            pass_msg(
                "Step 75 completed the requested epoch count."
            )

    return summary


# =========================================================================
# TRAINING HISTORY AUDIT
# =========================================================================

def audit_training_history() -> Dict[str, Any]:

    banner("6. AUDITING STEP 75 TRAINING HISTORY")

    history = load_json(STEP75_HISTORY)

    if not isinstance(history, dict):
        raise RuntimeError("Step 75 history is not a JSON object.")

    history_lengths = {}

    for key, value in history.items():

        if isinstance(value, list):
            history_lengths[key] = len(value)

    max_epochs = max(
        history_lengths.values()
    ) if history_lengths else 0

    print(f"History epochs available: {max_epochs}")

    val_loss = history.get("val_loss", [])

    best_val_loss = None
    best_epoch = None

    if isinstance(val_loss, list) and val_loss:

        numeric = []

        for i, value in enumerate(val_loss):

            x = safe_float(value)

            if x is not None:
                numeric.append((i + 1, x))

        if numeric:

            best_epoch, best_val_loss = min(
                numeric,
                key=lambda item: item[1]
            )

            print(
                f"Best validation loss: {best_val_loss:.8f}"
            )

            print(
                f"Best validation epoch: {best_epoch}"
            )

    result = {
        "history_lengths": history_lengths,
        "epochs_available": max_epochs,
        "best_validation_loss": best_val_loss,
        "best_validation_epoch": best_epoch,
    }

    return result


# =========================================================================
# CLASS WEIGHTS AUDIT
# =========================================================================

def audit_class_weights() -> Dict[str, Any]:

    banner("7. AUDITING STEP 75 CLASS WEIGHTS")

    df = load_csv_if_exists(STEP75_CLASS_WEIGHTS)

    if df is None or df.empty:
        raise RuntimeError("Step 75 class weights file is empty.")

    print(
        f"Columns: {list(df.columns)}"
    )

    class_col = find_column(
        df,
        ["class", "class_id", "label"]
    )

    weight_col = find_column(
        df,
        ["weight", "class_weight"]
    )

    pixel_col = find_column(
        df,
        ["pixel_count", "pixels", "count", "support"]
    )

    if class_col is None or weight_col is None:
        raise RuntimeError(
            "Could not identify class and weight columns."
        )

    classes = {}

    for _, row in df.iterrows():

        try:
            class_id = int(float(row[class_col]))
        except Exception:
            continue

        weight = safe_float(row[weight_col])

        pixel_count = (
            safe_float(row[pixel_col])
            if pixel_col
            else None
        )

        classes[str(class_id)] = {
            "weight": weight,
            "pixel_count": pixel_count,
            "is_sargassum": class_id in SARGASSUM_CLASSES,
        }

        marker = ""

        if class_id in SARGASSUM_CLASSES:
            marker = " <-- SARGASSUM"

        print(
            f"Class {class_id:2d}: "
            f"pixels={pixel_count} "
            f"weight={weight}{marker}"
        )

    sargassum_weights = [
        item["weight"]
        for class_id, item in classes.items()
        if int(class_id) in SARGASSUM_CLASSES
        and item["weight"] is not None
    ]

    max_weight = max(
        [
            item["weight"]
            for item in classes.values()
            if item["weight"] is not None
        ],
        default=None
    )

    result = {
        "classes": classes,
        "sargassum_weights": sargassum_weights,
        "maximum_weight": max_weight,
    }

    return result


# =========================================================================
# DISTRIBUTION AUDIT
# =========================================================================

def audit_distribution(
    path: Path,
    name: str
) -> Dict[str, Any]:

    print()
    print(f"--- {name} ---")

    df = load_csv_if_exists(path)

    if df is None or df.empty:
        raise RuntimeError(
            f"{name} distribution file is empty."
        )

    class_col = find_column(
        df,
        ["class", "class_id", "label"]
    )

    count_col = find_column(
        df,
        [
            "pixel_count",
            "pixels",
            "count",
            "support"
        ]
    )

    percentage_col = find_column(
        df,
        [
            "percentage",
            "percent",
            "pixel_percentage"
        ]
    )

    if class_col is None or count_col is None:
        raise RuntimeError(
            f"Could not identify class/count columns in {name}."
        )

    records = []

    for _, row in df.iterrows():

        try:
            class_id = int(float(row[class_col]))
        except Exception:
            continue

        count = safe_float(row[count_col])

        percentage = (
            safe_float(row[percentage_col])
            if percentage_col
            else None
        )

        records.append(
            {
                "class": class_id,
                "pixel_count": count,
                "percentage": percentage,
                "is_sargassum": class_id in SARGASSUM_CLASSES,
            }
        )

    total_pixels = sum(
        r["pixel_count"]
        for r in records
        if r["pixel_count"] is not None
    )

    sargassum_pixels = sum(
        r["pixel_count"]
        for r in records
        if r["is_sargassum"]
        and r["pixel_count"] is not None
    )

    class0_pixels = sum(
        r["pixel_count"]
        for r in records
        if r["class"] == 0
        and r["pixel_count"] is not None
    )

    sargassum_percentage = (
        100.0 * sargassum_pixels / total_pixels
        if total_pixels > 0
        else None
    )

    class0_percentage = (
        100.0 * class0_pixels / total_pixels
        if total_pixels > 0
        else None
    )

    print(f"Total pixels: {total_pixels:,}")
    print(
        f"Sargassum pixels (classes 2+3): "
        f"{sargassum_pixels:,}"
    )

    if sargassum_percentage is not None:
        print(
            f"Sargassum percentage: "
            f"{sargassum_percentage:.6f}%"
        )

    if class0_percentage is not None:
        print(
            f"Class 0 percentage: "
            f"{class0_percentage:.6f}%"
        )

    if class0_percentage is not None:
        if class0_percentage >= DOMINANT_CLASS_WARNING_PERCENT:
            warn_msg(
                f"{name}: class 0 is overwhelmingly dominant."
            )

    if sargassum_percentage is not None:
        if sargassum_percentage < MINORITY_WARNING_PERCENT:
            warn_msg(
                f"{name}: Sargassum occupies less than "
                f"{MINORITY_WARNING_PERCENT}% of pixels."
            )

    print()
    print("Class distribution:")

    for r in records:

        marker = ""

        if r["is_sargassum"]:
            marker = " <-- SARGASSUM"

        pct_text = (
            f"{r['percentage']:.6f}%"
            if r["percentage"] is not None
            else "N/A"
        )

        print(
            f"Class {r['class']:2d}: "
            f"{r['pixel_count']:,.0f} pixels "
            f"({pct_text})"
            f"{marker}"
        )

    return {
        "file": str(path),
        "records": records,
        "total_pixels": total_pixels,
        "sargassum_pixels": sargassum_pixels,
        "sargassum_percentage": sargassum_percentage,
        "class0_pixels": class0_pixels,
        "class0_percentage": class0_percentage,
    }


# =========================================================================
# STEP 76 TEST METRICS AUDIT
# =========================================================================

def audit_step76() -> Dict[str, Any]:

    banner("8. READING STEP 76 INDEPENDENT TEST RESULT")

    metrics = load_json(STEP76_METRICS)

    important = [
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
    ]

    for key in important:

        if key in metrics:
            print(f"{key}: {metrics[key]}")

    class_metrics = load_csv_if_exists(STEP76_CLASS_METRICS)

    sargassum_rows = []

    if class_metrics is not None:

        class_col = find_column(
            class_metrics,
            ["class", "class_id", "label"]
        )

        recall_col = find_column(
            class_metrics,
            ["recall", "sensitivity", "tpr"]
        )

        f1_col = find_column(
            class_metrics,
            ["f1", "f1_score", "f1score"]
        )

        iou_col = find_column(
            class_metrics,
            ["iou", "intersection_over_union"]
        )

        if class_col:

            for _, row in class_metrics.iterrows():

                try:
                    class_id = int(float(row[class_col]))
                except Exception:
                    continue

                if class_id in SARGASSUM_CLASSES:

                    sargassum_rows.append(
                        {
                            "class": class_id,
                            "recall": (
                                safe_float(row[recall_col])
                                if recall_col
                                else None
                            ),
                            "f1": (
                                safe_float(row[f1_col])
                                if f1_col
                                else None
                            ),
                            "iou": (
                                safe_float(row[iou_col])
                                if iou_col
                                else None
                            ),
                        }
                    )

    print()
    print("Sargassum independent test metrics:")

    for row in sargassum_rows:

        print(
            f"Class {row['class']}: "
            f"recall={row['recall']} "
            f"F1={row['f1']} "
            f"IoU={row['iou']}"
        )

    sargassum_recall = []

    for row in sargassum_rows:

        if row["recall"] is not None:
            sargassum_recall.append(row["recall"])

    mean_sargassum_recall = (
        float(np.mean(sargassum_recall))
        if sargassum_recall
        else None
    )

    result = {
        "metrics": metrics,
        "sargassum_class_metrics": sargassum_rows,
        "mean_sargassum_recall": mean_sargassum_recall,
    }

    return result


# =========================================================================
# STEP 76 PREDICTION COLLAPSE AUDIT
# =========================================================================

def audit_prediction_distribution() -> Dict[str, Any]:

    banner("9. AUDITING STEP 76 PREDICTION DISTRIBUTION")

    df = load_csv_if_exists(STEP76_PREDICTIONS)

    if df is None or df.empty:
        raise RuntimeError(
            "Step 76 prediction file is empty."
        )

    print(f"Prediction rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    prediction_shape_col = find_column(
        df,
        [
            "prediction_shape",
            "prepared_prediction_shape"
        ]
    )

    accuracy_col = find_column(
        df,
        [
            "pixel_accuracy",
            "accuracy"
        ]
    )

    result = {
        "rows": int(len(df)),
        "columns": list(df.columns),
    }

    if prediction_shape_col:

        counts = (
            df[prediction_shape_col]
            .astype(str)
            .value_counts()
            .head(20)
            .to_dict()
        )

        result["prediction_shape_distribution"] = counts

    if accuracy_col:

        values = pd.to_numeric(
            df[accuracy_col],
            errors="coerce"
        ).dropna()

        if len(values):

            result["mean_patch_accuracy"] = float(values.mean())
            result["median_patch_accuracy"] = float(values.median())
            result["minimum_patch_accuracy"] = float(values.min())
            result["maximum_patch_accuracy"] = float(values.max())

            print(
                f"Mean patch accuracy: {values.mean():.6f}"
            )

            print(
                f"Median patch accuracy: {values.median():.6f}"
            )

            print(
                f"Minimum patch accuracy: {values.min():.6f}"
            )

            print(
                f"Maximum patch accuracy: {values.max():.6f}"
            )

    return result


# =========================================================================
# CONFUSION / COLLAPSE INTERPRETATION
# =========================================================================

def determine_failure_mode(
    train_dist: Dict[str, Any],
    validation_dist: Dict[str, Any],
    step76: Dict[str, Any],
) -> Dict[str, Any]:

    banner("10. DETERMINING TRAINING FAILURE MODE")

    test_metrics = step76["metrics"]

    test_accuracy = safe_float(
        test_metrics.get("pixel_accuracy")
    )

    macro_f1 = safe_float(
        test_metrics.get("macro_f1")
    )

    macro_recall = safe_float(
        test_metrics.get("macro_recall")
    )

    sargassum_recall = step76.get(
        "mean_sargassum_recall"
    )

    train_sarg_pct = train_dist.get(
        "sargassum_percentage"
    )

    val_sarg_pct = validation_dist.get(
        "sargassum_percentage"
    )

    train_class0_pct = train_dist.get(
        "class0_percentage"
    )

    val_class0_pct = validation_dist.get(
        "class0_percentage"
    )

    reasons = []

    if (
        train_class0_pct is not None
        and train_class0_pct >= DOMINANT_CLASS_WARNING_PERCENT
    ):
        reasons.append(
            "TRAIN_CLASS_0_DOMINANCE"
        )

    if (
        val_class0_pct is not None
        and val_class0_pct >= DOMINANT_CLASS_WARNING_PERCENT
    ):
        reasons.append(
            "VALIDATION_CLASS_0_DOMINANCE"
        )

    if (
        train_sarg_pct is not None
        and train_sarg_pct < MINORITY_WARNING_PERCENT
    ):
        reasons.append(
            "TRAIN_SARGASSUM_EXTREME_MINORITY"
        )

    if (
        val_sarg_pct is not None
        and val_sarg_pct < MINORITY_WARNING_PERCENT
    ):
        reasons.append(
            "VALIDATION_SARGASSUM_EXTREME_MINORITY"
        )

    if (
        sargassum_recall is not None
        and sargassum_recall <= 0.0
    ):
        reasons.append(
            "SARGASSUM_ZERO_RECALL"
        )

    if (
        macro_f1 is not None
        and macro_f1 < 0.10
    ):
        reasons.append(
            "VERY_LOW_MACRO_F1"
        )

    if (
        macro_recall is not None
        and macro_recall < 0.10
    ):
        reasons.append(
            "VERY_LOW_MACRO_RECALL"
        )

    if (
        test_accuracy is not None
        and test_accuracy > 0.95
        and macro_f1 is not None
        and macro_f1 < 0.10
    ):
        reasons.append(
            "HIGH_PIXEL_ACCURACY_WITH_LOW_MACRO_F1"
        )

    if reasons:
        category = (
            "SEVERE_CLASS_IMBALANCE_OR_CLASS_COLLAPSE"
        )
    else:
        category = (
            "TRAINING_FAILURE_REQUIRES_FURTHER_INVESTIGATION"
        )

    print(f"Diagnosis category: {category}")

    print()
    print("Evidence:")

    for reason in reasons:
        print(f"  - {reason}")

    return {
        "category": category,
        "reasons": reasons,
        "test_pixel_accuracy": test_accuracy,
        "test_macro_f1": macro_f1,
        "test_macro_recall": macro_recall,
        "sargassum_recall": sargassum_recall,
        "train_sargassum_percentage": train_sarg_pct,
        "validation_sargassum_percentage": val_sarg_pct,
        "train_class0_percentage": train_class0_pct,
        "validation_class0_percentage": val_class0_pct,
    }


# =========================================================================
# TRAINING EXPERIMENT DESIGN
# =========================================================================

def create_step79_training_recommendation(
    summary: Dict[str, Any],
    weights: Dict[str, Any],
    train_dist: Dict[str, Any],
    val_dist: Dict[str, Any],
    failure: Dict[str, Any],
) -> Dict[str, Any]:

    banner("11. PREPARING STEP 79 TRAINING RECOMMENDATION")

    recommendation = {
        "step": 78,
        "status": "AUDIT_COMPLETED",
        "next_step": 79,
        "training_required": True,
        "test_split_must_remain_untouched": True,
        "preserve_official_marida_labels": True,
        "preserve_16_class_segmentation": True,
        "preserve_11_input_channels": True,
        "preserve_official_train_validation_test_split": True,
        "do_not_create_synthetic_sargassum_pixels": True,
        "do_not_create_artificial_negative_labels": True,
        "do_not_train_on_test_split": True,
        "do_not_modify_test_images": True,
        "do_not_modify_test_masks": True,
        "primary_metrics": [
            "sargassum_class_2_recall",
            "sargassum_class_3_recall",
            "sargassum_class_2_f1",
            "sargassum_class_3_f1",
            "sargassum_class_2_iou",
            "sargassum_class_3_iou",
            "macro_f1",
            "macro_iou",
            "pixel_accuracy",
        ],
        "diagnosis": failure["category"],
        "diagnosis_reasons": failure["reasons"],
    }

    print()
    print("STEP 79 MUST:")
    print("  1. Use official MARIDA TRAIN only for optimization.")
    print("  2. Use official MARIDA VALIDATION only for monitoring.")
    print("  3. Keep official TEST completely untouched.")
    print("  4. Preserve all 16 official classes.")
    print("  5. Preserve the 11-channel input.")
    print("  6. Improve minority-class learning through the loss/training objective.")
    print("  7. Monitor Sargassum classes 2 and 3 explicitly.")
    print("  8. Save the new model separately from Step 75.")
    print("  9. Do not overwrite Step 75.")
    print(" 10. Run Step 80 only after training is completely finished.")

    print()
    print("STEP 79 MUST NOT:")
    print("  - train on TEST")
    print("  - copy TEST into TRAIN")
    print("  - create synthetic Sargassum")
    print("  - create artificial negatives")
    print("  - modify official labels")
    print("  - use interpolation to create pixels")
    print("  - use test metrics for optimization")

    return recommendation


# =========================================================================
# WRITE TEXT RECOMMENDATION
# =========================================================================

def write_recommendation_text(
    diagnosis: Dict[str, Any]
) -> None:

    path = (
        STEP78_DIR /
        "step78_marida_training_recommendation.txt"
    )

    lines = [
        "SARGAWATCH STEP 78",
        "MARIDA TRAINING AUDIT RECOMMENDATION",
        "",
        "STATUS",
        "------",
        "Step 75 model is NOT scientifically acceptable as the final",
        "Sargassum segmentation model.",
        "",
        "STEP 77 DIAGNOSIS",
        "-----------------",
        diagnosis["category"],
        "",
        "PRIMARY EVIDENCE",
        "----------------",
        "Sargassum classes 2 and 3 showed zero recall in the independent",
        "official MARIDA test evaluation.",
        "",
        "The model produced very high overall pixel accuracy while failing",
        "the minority classes. This is consistent with dominant-class",
        "prediction / class collapse.",
        "",
        "NEXT STEP",
        "---------",
        "Step 79 must perform a NEW TRAINING EXPERIMENT.",
        "",
        "TRAINING RULES",
        "--------------",
        "1. Use official MARIDA TRAIN split only for optimization.",
        "2. Use official MARIDA VALIDATION split only for monitoring.",
        "3. Never use the official TEST split during training.",
        "4. Preserve all 16 official classes.",
        "5. Preserve the official 11-channel input.",
        "6. Preserve the official labels.",
        "7. Do not create synthetic Sargassum pixels.",
        "8. Do not create artificial negative labels.",
        "9. Do not modify the official test images or masks.",
        "10. Save the corrected model as a new Step 79 artifact.",
        "",
        "PRIMARY ACCEPTANCE METRICS",
        "---------------------------",
        "Sargassum class 2 recall",
        "Sargassum class 3 recall",
        "Sargassum class 2 F1",
        "Sargassum class 3 F1",
        "Sargassum class 2 IoU",
        "Sargassum class 3 IoU",
        "Macro F1",
        "Macro IoU",
        "Pixel accuracy",
        "",
        "IMPORTANT",
        "---------",
        "High pixel accuracy alone is NOT sufficient.",
        "Sargassum detection must improve on the independent official",
        "test split before the ML model can be accepted.",
        "",
        "Step 78 itself does not train or modify any model.",
    ]

    path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


# =========================================================================
# SAVE SUMMARY
# =========================================================================

def save_outputs(
    manifest: Dict[str, Any],
    zip_info: Dict[str, Any],
    model: Dict[str, Any],
    summary: Dict[str, Any],
    history: Dict[str, Any],
    weights: Dict[str, Any],
    train_dist: Dict[str, Any],
    val_dist: Dict[str, Any],
    step76: Dict[str, Any],
    prediction: Dict[str, Any],
    diagnosis: Dict[str, Any],
    recommendation: Dict[str, Any],
) -> None:

    banner("12. SAVING STEP 78 RESULTS")

    summary_output = {
        "step": 78,
        "step_name": "MARIDA MODEL TRAINING AUDIT",
        "version": STEP78_VERSION,
        "status": "COMPLETED",
        "inputs": {
            "step70_manifest": str(STEP70_MANIFEST),
            "step75_model": str(STEP75_MODEL),
            "step76_metrics": str(STEP76_METRICS),
            "marida_zip": str(MARIDA_ZIP),
        },
        "manifest": manifest,
        "zip_audit": zip_info,
        "step75_model": model,
        "step75_training_summary": summary,
        "step75_history": history,
        "step75_class_weights": weights,
        "step75_train_distribution": train_dist,
        "step75_validation_distribution": val_dist,
        "step76_independent_test": step76,
        "step76_prediction_distribution": prediction,
        "diagnosis": diagnosis,
        "step79_recommendation": recommendation,
        "scientific_safety": {
            "step78_trained_model": False,
            "step78_modified_step75_model": False,
            "step78_modified_marida": False,
            "step78_modified_test_split": False,
            "step78_created_labels": False,
            "step78_created_synthetic_pixels": False,
            "step78_used_test_for_training": False,
        },
    }

    json_path = (
        STEP78_DIR /
        "step78_marida_training_audit_summary.json"
    )

    save_json(
        json_path,
        summary_output
    )

    print(json_path)

    # Compact risk table
    risk_rows = [
        {
            "risk": "Class 0 dominance",
            "train_value": train_dist["class0_percentage"],
            "validation_value": val_dist["class0_percentage"],
            "severity": (
                "HIGH"
                if (
                    train_dist["class0_percentage"] is not None
                    and train_dist["class0_percentage"] >= 95
                )
                else "NORMAL"
            ),
        },
        {
            "risk": "Sargassum pixel percentage",
            "train_value": train_dist["sargassum_percentage"],
            "validation_value": val_dist["sargassum_percentage"],
            "severity": (
                "HIGH"
                if (
                    train_dist["sargassum_percentage"] is not None
                    and train_dist["sargassum_percentage"] < 0.01
                )
                else "NORMAL"
            ),
        },
        {
            "risk": "Sargassum test recall",
            "train_value": None,
            "validation_value": step76["mean_sargassum_recall"],
            "severity": (
                "CRITICAL"
                if (
                    step76["mean_sargassum_recall"] is not None
                    and step76["mean_sargassum_recall"] <= 0
                )
                else "REVIEW"
            ),
        },
    ]

    risk_df = pd.DataFrame(risk_rows)

    risk_path = (
        STEP78_DIR /
        "step78_marida_training_risk_table.csv"
    )

    risk_df.to_csv(
        risk_path,
        index=False
    )

    print(risk_path)

    print(
        "Step 78 recommendation:"
    )

    recommendation_path = (
        STEP78_DIR /
        "step78_marida_training_recommendation.txt"
    )

    print(recommendation_path)


# =========================================================================
# MAIN
# =========================================================================

def main() -> None:

    banner("SARGAWATCH STEP 78")
    print("MARIDA TRAINING AUDIT")
    banner("SCIENTIFIC SAFETY MODE")

    print("Step 78 is READ-ONLY.")
    print("No training will occur.")
    print("No MARIDA data will be modified.")
    print("No Step 75 model weights will be changed.")
    print("The official TEST split will not be used for training.")

    ensure_output_dir()

    # ------------------------------------------------------------------
    # 1
    # ------------------------------------------------------------------

    check_inputs()

    # ------------------------------------------------------------------
    # 2
    # ------------------------------------------------------------------

    manifest_info = audit_manifest()

    # ------------------------------------------------------------------
    # 3
    # ------------------------------------------------------------------

    zip_info = audit_zip(
        manifest_info
    )

    # ------------------------------------------------------------------
    # 4
    # ------------------------------------------------------------------

    model_info = audit_step75_model()

    # ------------------------------------------------------------------
    # 5
    # ------------------------------------------------------------------

    step75_summary = (
        audit_step75_training_summary()
    )

    # ------------------------------------------------------------------
    # 6
    # ------------------------------------------------------------------

    history_info = (
        audit_training_history()
    )

    # ------------------------------------------------------------------
    # 7
    # ------------------------------------------------------------------

    weights_info = (
        audit_class_weights()
    )

    # ------------------------------------------------------------------
    # 8
    # ------------------------------------------------------------------

    train_dist = audit_distribution(
        STEP75_TRAIN_DIST,
        "STEP 75 TRAINING DISTRIBUTION"
    )

    val_dist = audit_distribution(
        STEP75_VAL_DIST,
        "STEP 75 VALIDATION DISTRIBUTION"
    )

    # ------------------------------------------------------------------
    # 9
    # ------------------------------------------------------------------

    step76_info = audit_step76()

    # ------------------------------------------------------------------
    # 10
    # ------------------------------------------------------------------

    prediction_info = (
        audit_prediction_distribution()
    )

    # ------------------------------------------------------------------
    # 11
    # ------------------------------------------------------------------

    diagnosis = determine_failure_mode(
        train_dist,
        val_dist,
        step76_info,
    )

    # ------------------------------------------------------------------
    # 12
    # ------------------------------------------------------------------

    recommendation = (
        create_step79_training_recommendation(
            step75_summary,
            weights_info,
            train_dist,
            val_dist,
            diagnosis,
        )
    )

    write_recommendation_text(
        diagnosis
    )

    # ------------------------------------------------------------------
    # 13
    # ------------------------------------------------------------------

    save_outputs(
        manifest_info,
        zip_info,
        model_info,
        step75_summary,
        history_info,
        weights_info,
        train_dist,
        val_dist,
        step76_info,
        prediction_info,
        diagnosis,
        recommendation,
    )

    # ------------------------------------------------------------------
    # FINAL
    # ------------------------------------------------------------------

    banner("STEP 78 COMPLETED")

    print()
    print("DIAGNOSIS:")
    print(diagnosis["category"])

    print()
    print("SARGASSUM TEST RECALL:")

    recall = diagnosis["sargassum_recall"]

    if recall is None:
        print("  unavailable")
    else:
        print(f"  {recall:.6f}")

    print()
    print("STEP 78 RESULT:")
    print("  Training audit completed.")
    print("  Step 75 model preserved.")
    print("  MARIDA preserved.")
    print("  Official test split preserved.")
    print("  No synthetic data created.")
    print("  No labels created.")
    print("  No model weights changed.")

    print()
    print("NEXT STEP:")
    print("  STEP 79 — CORRECTED MARIDA TRAINING EXPERIMENT")

    print()
    print(
        "Audit file:"
    )
    print(
        STEP78_DIR /
        "step78_marida_training_audit_summary.json"
    )

    print()
    print(
        "Recommendation file:"
    )
    print(
        STEP78_DIR /
        "step78_marida_training_recommendation.txt"
    )


if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:

        print()
        print("STEP 78 INTERRUPTED BY USER.")
        sys.exit(130)

    except Exception as exc:

        print()
        print("=" * 78)
        print("STEP 78 FAILED SAFELY")
        print("=" * 78)
        print(
            f"{type(exc).__name__}: {exc}"
        )

        print()
        print(
            "No training was performed."
        )

        print(
            "No model was modified."
        )

        print(
            "No MARIDA data was modified."
        )

        sys.exit(1)