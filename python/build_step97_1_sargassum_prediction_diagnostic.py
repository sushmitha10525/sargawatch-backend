"""
======================================================================
SARGAWATCH STEP 97.1
SARGASSUM PREDICTION DIAGNOSTIC
======================================================================

PURPOSE
-------
Diagnose why Step 97 produced:

    Sargassum Precision = 0
    Sargassum Recall    = 0
    Sargassum F1        = 0
    Sargassum IoU       = 0
    Sargassum Dice      = 0

This step is READ-ONLY.

SCIENTIFIC SAFETY MODE
----------------------
NO synthetic values
NO synthetic labels
NO imputation
NO interpolation
NO spatial averaging
NO temporal interpolation
NO environmental values created
NO label modification
NO MARIDA modification
NO model retraining

This step only:
    1. Reads Step 97 outputs
    2. Reads the MARIDA validation labels
    3. Loads the already-trained Step 97 model if available
    4. Runs inference on validation patches
    5. Counts true Sargassum pixels
    6. Counts predicted Sargassum pixels
    7. Counts true positives
    8. Calculates precision / recall / F1 / IoU / Dice
    9. Produces a prediction distribution
   10. Determines the most likely cause of zero Sargassum metrics

IMPORTANT
---------
This script does NOT train a model.
This script does NOT modify the MARIDA dataset.
This script does NOT overwrite Step 97 files.

======================================================================
"""

from __future__ import annotations

import os
import sys
import json
import csv
import math
import traceback
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np


# =====================================================================
# CONFIGURATION
# =====================================================================

STEP = "STEP 97.1"

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent

MARIDA_CANDIDATES = [
    BACKEND_DIR / "MARIDA",
    SCRIPT_DIR / "MARIDA",
    BACKEND_DIR.parent / "MARIDA",
    Path("C:/sargawatch/sargawatch-backend/MARIDA"),
]

PROCESSED_DIR = SCRIPT_DIR / "processed_data"

STEP97_DIR_CANDIDATES = [
    PROCESSED_DIR / "step97_corrected_marida",
    PROCESSED_DIR / "step97",
    PROCESSED_DIR / "step97_outputs",
]

OUTPUT_DIR = PROCESSED_DIR / "step97_1_sargassum_prediction_diagnostic"

# Step 97 used these classes as Sargassum.
SARGASSUM_CLASSES = [2, 3]

# Expected image size from Step 97.
PATCH_HEIGHT = 256
PATCH_WIDTH = 256
EXPECTED_BANDS = 11

# Safety limit.
# None means all validation patches.
MAX_VALIDATION_PATCHES = None

# =====================================================================
# SAFETY
# =====================================================================

SCIENTIFIC_SAFETY = {
    "synthetic_values": "NO",
    "synthetic_labels": "NO",
    "imputation": "NO",
    "interpolation": "NO",
    "spatial_averaging": "NO",
    "temporal_interpolation": "NO",
    "environmental_values_created": "NO",
    "labels_modified": "NO",
    "marida_modified": "NO",
    "model_retraining": "NO",
    "train_only_normalization": "READ_EXISTING_STEP97_CONFIGURATION",
    "operation_mode": "READ_ONLY_DIAGNOSTIC",
}


# =====================================================================
# PRINT HELPERS
# =====================================================================

def banner(title: str):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def info(message: str):
    print(f"[INFO] {message}")


def success(message: str):
    print(f"[PASS] {message}")


def warning(message: str):
    print(f"[WARNING] {message}")


def fail(message: str):
    print(f"[FAIL] {message}")


def safe_int(value):
    try:
        return int(value)
    except Exception:
        return None


# =====================================================================
# DIRECTORY DISCOVERY
# =====================================================================

def find_existing_directory(candidates):
    for path in candidates:
        if path.exists() and path.is_dir():
            return path
    return None


def find_step97_directory():
    directory = find_existing_directory(STEP97_DIR_CANDIDATES)

    if directory is not None:
        return directory

    # Search processed_data for a directory containing "step97".
    if PROCESSED_DIR.exists():
        matches = [
            p for p in PROCESSED_DIR.iterdir()
            if p.is_dir() and "step97" in p.name.lower()
        ]

        if matches:
            matches.sort()
            return matches[0]

    return None


def find_marida_directory():
    directory = find_existing_directory(MARIDA_CANDIDATES)

    if directory is not None:
        return directory

    # Search around the backend for MARIDA.
    search_roots = [
        BACKEND_DIR,
        BACKEND_DIR.parent,
        SCRIPT_DIR,
    ]

    for root in search_roots:
        if not root.exists():
            continue

        try:
            for p in root.rglob("MARIDA"):
                if p.is_dir():
                    return p
        except Exception:
            pass

    return None


# =====================================================================
# STEP 97 OUTPUT DISCOVERY
# =====================================================================

def discover_files(directory: Path):
    result = {}

    if directory is None or not directory.exists():
        return result

    for p in directory.rglob("*"):
        if not p.is_file():
            continue

        name = p.name.lower()

        if "class_distribution" in name and name.endswith(".json"):
            result.setdefault("class_distribution", p)

        elif "validation_metrics" in name and name.endswith(".json"):
            result.setdefault("validation_metrics", p)

        elif "validation_audit" in name and name.endswith(".json"):
            result.setdefault("validation_audit", p)

        elif "validation_patch_summary" in name and name.endswith(".csv"):
            result.setdefault("validation_patch_summary", p)

        elif "training_log" in name and name.endswith(".csv"):
            result.setdefault("training_log", p)

    return result


def print_discovered_step97_files(files):
    banner("STEP 97 OUTPUT DISCOVERY")

    if not files:
        warning("No Step 97 diagnostic output files were automatically found.")
        return

    for key, path in files.items():
        print(f"{key:30s}: {path}")


# =====================================================================
# JSON LOADING
# =====================================================================

def load_json(path: Path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        warning(f"Could not read JSON: {path}")
        warning(str(exc))
        return None


def print_step97_metrics(data):
    banner("STEP 97 EXISTING METRICS")

    if data is None:
        warning("Step 97 validation metrics could not be read.")
        return

    if isinstance(data, dict):
        # Print useful top-level values.
        keys_to_show = [
            "loss",
            "pixel_accuracy",
            "precision",
            "recall",
            "f1",
            "iou",
            "dice",
            "combined_sargassum_iou",
            "val_loss",
        ]

        found = False

        for key in keys_to_show:
            if key in data:
                print(f"{key:30s}: {data[key]}")
                found = True

        if not found:
            print(json.dumps(data, indent=2)[:10000])


# =====================================================================
# LABEL MAPPING
# =====================================================================

def find_labels_mapping(marida_dir: Path):
    candidates = [
        marida_dir / "labels_mapping.txt",
        marida_dir.parent / "labels_mapping.txt",
        SCRIPT_DIR / "labels_mapping.txt",
        BACKEND_DIR / "labels_mapping.txt",
    ]

    for path in candidates:
        if path.exists():
            return path

    try:
        for p in marida_dir.rglob("labels_mapping.txt"):
            return p
    except Exception:
        pass

    return None


def parse_labels_mapping(path: Path):
    mapping = {}

    if path is None:
        return mapping

    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for raw_line in f:
                line = raw_line.strip()

                if not line:
                    continue

                if line.startswith("#"):
                    continue

                # Try common separators.
                parts = None

                for separator in [",", "\t", "=", ":"]:
                    if separator in line:
                        candidate = [x.strip() for x in line.split(separator)]
                        if len(candidate) >= 2:
                            parts = candidate
                            break

                if parts is None:
                    parts = line.split()

                if len(parts) < 2:
                    continue

                numeric_positions = []

                for i, value in enumerate(parts):
                    try:
                        int(value)
                        numeric_positions.append(i)
                    except Exception:
                        pass

                if not numeric_positions:
                    continue

                idx = numeric_positions[0]

                try:
                    class_id = int(parts[idx])
                except Exception:
                    continue

                name_parts = [
                    x for i, x in enumerate(parts)
                    if i != idx
                ]

                class_name = " ".join(name_parts).strip()

                if class_name:
                    mapping[class_id] = class_name

    except Exception as exc:
        warning(f"Could not parse labels_mapping.txt: {exc}")

    return mapping


# =====================================================================
# MARIDA SPLIT DISCOVERY
# =====================================================================

def find_split_directory(marida_dir: Path):
    candidates = [
        marida_dir / "splits",
        marida_dir / "split",
        marida_dir / "Splits",
    ]

    for path in candidates:
        if path.exists() and path.is_dir():
            return path

    try:
        for p in marida_dir.rglob("*"):
            if p.is_dir() and p.name.lower() == "splits":
                return p
    except Exception:
        pass

    return None


def find_validation_split_file(split_dir: Path):
    if split_dir is None:
        return None

    preferred_names = [
        "validation.txt",
        "val.txt",
        "valid.txt",
        "validation.csv",
        "val.csv",
        "valid.csv",
    ]

    for name in preferred_names:
        path = split_dir / name
        if path.exists():
            return path

    for p in split_dir.iterdir():
        if not p.is_file():
            continue

        name = p.name.lower()

        if "validation" in name or name.startswith("val"):
            if p.suffix.lower() in [".txt", ".csv"]:
                return p

    return None


def read_split_ids(path: Path):
    ids = []

    if path is None:
        return ids

    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for raw_line in f:
                line = raw_line.strip()

                if not line:
                    continue

                if line.startswith("#"):
                    continue

                # CSV support.
                if "," in line:
                    first = line.split(",")[0].strip()
                else:
                    first = line.split()[0].strip()

                # Ignore possible header.
                lower = first.lower()

                if lower in {
                    "patch",
                    "patch_id",
                    "id",
                    "validation",
                    "validation_id",
                }:
                    continue

                ids.append(first)

    except Exception as exc:
        warning(f"Could not read validation split: {exc}")

    return ids


# =====================================================================
# PATCH INDEX
# =====================================================================

def build_patch_index(marida_dir: Path):
    """
    Actual MARIDA structure:

        MARIDA/
            patches/
                S2_7-3-20_18QYG/
                    S2_7-3-20_18QYG_11.tif
                    S2_7-3-20_18QYG_11_cl.tif
                    S2_7-3-20_18QYG_11_conf.tif

    Split IDs may be:

        7-3-20_18QYG_11
    """

    patches_dir = marida_dir / "patches"

    if not patches_dir.exists():
        # Search for patches directory.
        for p in marida_dir.rglob("patches"):
            if p.is_dir():
                patches_dir = p
                break

    index = {}

    if not patches_dir.exists():
        warning("MARIDA patches directory was not found.")
        return index

    tif_files = list(patches_dir.rglob("*.tif"))

    info(f"Found {len(tif_files):,} TIFF files under MARIDA patches.")

    for tif in tif_files:
        name = tif.name

        if not name.startswith("S2_"):
            continue

        if name.endswith("_cl.tif"):
            continue

        if name.endswith("_conf.tif"):
            continue

        if not name.endswith(".tif"):
            continue

        stem = name[:-4]

        # Remove S2_ prefix.
        if stem.startswith("S2_"):
            patch_id = stem[3:]
        else:
            patch_id = stem

        label_file = tif.with_name(name[:-4] + "_cl.tif")
        conf_file = tif.with_name(name[:-4] + "_conf.tif")

        if not label_file.exists():
            continue

        index[patch_id] = {
            "patch_id": patch_id,
            "image": tif,
            "label": label_file,
            "confidence": conf_file if conf_file.exists() else None,
            "scene_dir": tif.parent,
        }

    return index


# =====================================================================
# TIFF READING
# =====================================================================

def load_raster(path: Path):
    """
    Uses rasterio if available.
    """

    try:
        import rasterio
    except ImportError:
        raise RuntimeError(
            "rasterio is required. Install with:\n"
            "pip install rasterio"
        )

    with rasterio.open(path) as src:
        array = src.read()

    return array


def normalize_image_shape(array):
    """
    Convert rasterio output:

        (bands, height, width)

    to:

        (height, width, bands)
    """

    if array.ndim != 3:
        raise ValueError(
            f"Expected 3D image array, received shape {array.shape}"
        )

    return np.transpose(array, (1, 2, 0))


def normalize_label_shape(array):
    """
    Label raster normally has:

        (1, height, width)

    Convert to:

        (height, width)
    """

    if array.ndim == 3:
        if array.shape[0] == 1:
            return array[0]

        # If multiple bands exist, use first band.
        return array[0]

    if array.ndim == 2:
        return array

    raise ValueError(
        f"Unexpected label shape: {array.shape}"
    )


# =====================================================================
# TRAIN NORMALIZATION DISCOVERY
# =====================================================================

def find_normalization_file(step97_dir: Path):
    candidates = []

    if step97_dir is not None:
        for p in step97_dir.rglob("*"):
            if not p.is_file():
                continue

            name = p.name.lower()

            if any(
                word in name
                for word in [
                    "normalization",
                    "normalizer",
                    "train_min",
                    "train_max",
                    "minmax",
                    "normalisation",
                ]
            ):
                if p.suffix.lower() == ".json":
                    candidates.append(p)

    return candidates[0] if candidates else None


def extract_minmax_from_json(data):
    """
    Attempts to recognize several possible Step 97 JSON formats.

    Does not create any values.
    """

    if not isinstance(data, dict):
        return None, None

    min_keys = [
        "train_min",
        "min",
        "mins",
        "minimum",
        "minimums",
    ]

    max_keys = [
        "train_max",
        "max",
        "maxs",
        "maximum",
        "maximums",
    ]

    min_values = None
    max_values = None

    for key in min_keys:
        if key in data:
            min_values = data[key]
            break

    for key in max_keys:
        if key in data:
            max_values = data[key]
            break

    return min_values, max_values


def apply_existing_normalization(image, min_values, max_values):
    """
    Apply ONLY existing Step 97 train normalization.

    If no saved normalization parameters exist, this function returns
    the original image unchanged.

    It does NOT calculate new normalization parameters.
    """

    if min_values is None or max_values is None:
        return image.astype(np.float32)

    try:
        mins = np.asarray(min_values, dtype=np.float32)
        maxs = np.asarray(max_values, dtype=np.float32)

        if mins.size != image.shape[-1]:
            warning(
                "Saved normalization parameter count does not match "
                f"image bands ({mins.size} vs {image.shape[-1]})."
            )
            return image.astype(np.float32)

        if maxs.size != image.shape[-1]:
            warning(
                "Saved maximum parameter count does not match "
                f"image bands ({maxs.size} vs {image.shape[-1]})."
            )
            return image.astype(np.float32)

        mins = mins.reshape(1, 1, -1)
        maxs = maxs.reshape(1, 1, -1)

        denominator = maxs - mins

        safe_denominator = denominator.copy()

        # This does not create data; it only avoids divide-by-zero.
        safe_denominator[safe_denominator == 0] = 1.0

        normalized = (image.astype(np.float32) - mins) / safe_denominator

        return np.clip(normalized, 0.0, 1.0)

    except Exception as exc:
        warning(
            "Existing normalization could not be applied: "
            f"{exc}"
        )

        return image.astype(np.float32)


# =====================================================================
# MODEL DISCOVERY
# =====================================================================

def find_model_file(step97_dir: Path):
    """
    Find the already-trained Step 97 model.

    No model is created or retrained.
    """

    candidates = []

    search_roots = []

    if step97_dir is not None:
        search_roots.append(step97_dir)

    search_roots.append(PROCESSED_DIR)

    for root in search_roots:
        if not root.exists():
            continue

        try:
            for p in root.rglob("*"):
                if not p.is_file():
                    continue

                suffix = p.suffix.lower()
                name = p.name.lower()

                if suffix in [".keras", ".h5", ".hdf5"]:
                    score = 0

                    if "97" in name:
                        score += 10

                    if "model" in name:
                        score += 5

                    if "unet" in name:
                        score += 3

                    candidates.append((score, p))
        except Exception:
            pass

    if not candidates:
        return None

    candidates.sort(
        key=lambda x: (
            x[0],
            x[1].stat().st_mtime,
        ),
        reverse=True,
    )

    return candidates[0][1]


# =====================================================================
# TENSORFLOW MODEL LOADING
# =====================================================================

def load_existing_model(model_path: Path):
    """
    Load an existing Step 97 model.

    Custom objects are deliberately handled permissively.
    """

    try:
        import tensorflow as tf
    except ImportError:
        raise RuntimeError(
            "TensorFlow is required to run inference.\n"
            "Install the same TensorFlow environment used for Step 97."
        )

    custom_objects = {}

    # Try importing custom objects from Step 97 Python files.
    candidate_scripts = [
        SCRIPT_DIR / "build_step97_corrected_marida.py",
        SCRIPT_DIR / "build_step97_marida.py",
    ]

    for script in candidate_scripts:
        if not script.exists():
            continue

        try:
            import importlib.util

            spec = importlib.util.spec_from_file_location(
                "step97_module",
                script,
            )

            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            for name in [
                "SargassumFocusedLoss",
                "CombinedSargassumIoU",
            ]:
                if hasattr(module, name):
                    custom_objects[name] = getattr(module, name)

        except Exception as exc:
            warning(
                f"Could not import custom objects from {script.name}: "
                f"{exc}"
            )

    info(f"Loading existing model: {model_path}")

    try:
        model = tf.keras.models.load_model(
            model_path,
            custom_objects=custom_objects,
            compile=False,
        )

        success("Existing Step 97 model loaded.")
        return model

    except Exception as exc:
        fail(f"Could not load Step 97 model: {exc}")

        warning(
            "The diagnostic can still inspect TRUE MARIDA class "
            "distribution, but prediction counts cannot be calculated "
            "without the trained model."
        )

        return None


# =====================================================================
# PREDICTION
# =====================================================================

def predict_patch(model, image):
    """
    Run inference on ONE patch.

    No training occurs.
    """

    input_array = image.astype(np.float32)

    if input_array.ndim != 3:
        raise ValueError(
            f"Expected image shape (H,W,C), got {input_array.shape}"
        )

    batch = np.expand_dims(input_array, axis=0)

    prediction = model.predict(
        batch,
        verbose=0,
    )

    prediction = np.asarray(prediction)

    # Expected:
    # (1, H, W, classes)
    if prediction.ndim != 4:
        raise ValueError(
            f"Unexpected model output shape: {prediction.shape}"
        )

    class_prediction = np.argmax(
        prediction[0],
        axis=-1,
    )

    return class_prediction.astype(np.int32)


# =====================================================================
# METRICS
# =====================================================================

def calculate_binary_metrics(true_mask, pred_mask):
    true_mask = true_mask.astype(bool)
    pred_mask = pred_mask.astype(bool)

    tp = int(np.logical_and(true_mask, pred_mask).sum())
    fp = int(np.logical_and(~true_mask, pred_mask).sum())
    fn = int(np.logical_and(true_mask, ~pred_mask).sum())
    tn = int(np.logical_and(~true_mask, ~pred_mask).sum())

    precision_denominator = tp + fp
    recall_denominator = tp + fn

    precision = (
        tp / precision_denominator
        if precision_denominator > 0
        else 0.0
    )

    recall = (
        tp / recall_denominator
        if recall_denominator > 0
        else 0.0
    )

    if precision + recall > 0:
        f1 = (
            2.0 * precision * recall
            / (precision + recall)
        )
    else:
        f1 = 0.0

    iou_denominator = tp + fp + fn

    iou = (
        tp / iou_denominator
        if iou_denominator > 0
        else 0.0
    )

    dice_denominator = 2 * tp + fp + fn

    dice = (
        2.0 * tp / dice_denominator
        if dice_denominator > 0
        else 0.0
    )

    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "dice": dice,
    }


# =====================================================================
# CONFUSION MATRIX
# =====================================================================

def update_confusion_matrix(
    matrix,
    true_labels,
    predicted_labels,
    num_classes,
):
    """
    Update a standard multiclass confusion matrix.

    matrix[true][pred]
    """

    true_flat = true_labels.reshape(-1)
    pred_flat = predicted_labels.reshape(-1)

    valid = (
        (true_flat >= 0)
        & (true_flat < num_classes)
        & (pred_flat >= 0)
        & (pred_flat < num_classes)
    )

    true_flat = true_flat[valid]
    pred_flat = pred_flat[valid]

    for t, p in zip(true_flat, pred_flat):
        matrix[int(t), int(p)] += 1


# =====================================================================
# CLASS COUNTS
# =====================================================================

def class_counts(array):
    values, counts = np.unique(
        array.astype(np.int64),
        return_counts=True,
    )

    return {
        str(int(v)): int(c)
        for v, c in zip(values, counts)
    }


def merge_counts(total, current):
    for key, value in current.items():
        total[key] += int(value)


# =====================================================================
# DIAGNOSTIC LOGIC
# =====================================================================

def diagnose(
    true_sargassum_pixels,
    predicted_sargassum_pixels,
    true_positive,
    validation_patches,
    model_loaded,
    mapping,
):
    reasons = []

    if not model_loaded:
        reasons.append(
            "The trained Step 97 model could not be loaded, so "
            "prediction behaviour could not be tested."
        )

    if true_sargassum_pixels == 0:
        reasons.append(
            "No validation pixels were found for the selected "
            "Sargassum classes 2 and 3."
        )

    if (
        model_loaded
        and true_sargassum_pixels > 0
        and predicted_sargassum_pixels == 0
    ):
        reasons.append(
            "The model predicts ZERO pixels as Sargassum classes "
            "2 and 3. This indicates prediction collapse toward "
            "non-Sargassum classes."
        )

    if (
        model_loaded
        and predicted_sargassum_pixels > 0
        and true_positive == 0
    ):
        reasons.append(
            "The model predicts Sargassum pixels, but none overlap "
            "the true Sargassum pixels. This may indicate class "
            "mapping mismatch or severe localization failure."
        )

    if (
        model_loaded
        and true_sargassum_pixels > 0
        and true_positive > 0
    ):
        reasons.append(
            "True-positive Sargassum pixels were detected. "
            "The zero Step 97 metric may have originated from "
            "the previous metric calculation, class selection, "
            "or aggregation rather than complete prediction collapse."
        )

    # Mapping information.
    names = []

    for class_id in SARGASSUM_CLASSES:
        if class_id in mapping:
            names.append(
                f"class {class_id} = {mapping[class_id]}"
            )

    if names:
        reasons.append(
            "MARIDA mapping information: " + "; ".join(names)
        )
    else:
        reasons.append(
            "labels_mapping.txt did not provide a readable mapping "
            "for classes 2 and 3."
        )

    if not reasons:
        reasons.append(
            "No conclusive diagnostic condition was detected."
        )

    return reasons


# =====================================================================
# CSV WRITER
# =====================================================================

def write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(row)


# =====================================================================
# MAIN
# =====================================================================

def main():

    start_time = __import__("datetime").datetime.now()

    banner("SARGAWATCH STEP 97.1")
    print("SARGASSUM PREDICTION DIAGNOSTIC")
    print()
    print("READ-ONLY SCIENTIFIC DIAGNOSTIC")
    print()

    banner("SCIENTIFIC SAFETY MODE")

    for key, value in SCIENTIFIC_SAFETY.items():
        print(f"{key:35s}: {value}")

    # ---------------------------------------------------------------
    # OUTPUT DIRECTORY
    # ---------------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ---------------------------------------------------------------
    # DISCOVER STEP 97
    # ---------------------------------------------------------------

    step97_dir = find_step97_directory()

    banner("STEP 97 DIRECTORY")

    if step97_dir is None:
        warning(
            "Step 97 output directory was not automatically found."
        )
        warning(
            "The script will continue searching other project folders."
        )
    else:
        success(f"Step 97 directory: {step97_dir}")

    step97_files = discover_files(step97_dir)

    print_discovered_step97_files(step97_files)

    # ---------------------------------------------------------------
    # EXISTING STEP 97 METRICS
    # ---------------------------------------------------------------

    existing_metrics = None

    if "validation_metrics" in step97_files:
        existing_metrics = load_json(
            step97_files["validation_metrics"]
        )

    print_step97_metrics(existing_metrics)

    # ---------------------------------------------------------------
    # MARIDA
    # ---------------------------------------------------------------

    banner("MARIDA DISCOVERY")

    marida_dir = find_marida_directory()

    if marida_dir is None:
        fail("MARIDA directory was not found.")
        print()
        print(
            "Expected location similar to:"
        )
        print(
            r"C:\sargawatch\sargawatch-backend\MARIDA"
        )
        sys.exit(1)

    success(f"MARIDA directory: {marida_dir}")

    # ---------------------------------------------------------------
    # LABEL MAPPING
    # ---------------------------------------------------------------

    banner("MARIDA LABEL MAPPING")

    mapping_file = find_labels_mapping(marida_dir)

    mapping = {}

    if mapping_file is not None:
        success(f"Mapping file: {mapping_file}")
        mapping = parse_labels_mapping(mapping_file)
    else:
        warning(
            "labels_mapping.txt was not automatically found."
        )

    print()

    for class_id in sorted(mapping):
        print(
            f"class {class_id:2d} -> {mapping[class_id]}"
        )

    print()
    print(
        "Sargassum classes selected for this diagnostic:",
        SARGASSUM_CLASSES,
    )

    # ---------------------------------------------------------------
    # SPLIT
    # ---------------------------------------------------------------

    banner("VALIDATION SPLIT")

    split_dir = find_split_directory(marida_dir)

    if split_dir is None:
        fail("MARIDA splits directory was not found.")
        sys.exit(1)

    success(f"Split directory: {split_dir}")

    validation_split = find_validation_split_file(split_dir)

    if validation_split is None:
        fail(
            "Validation split file was not found."
        )
        sys.exit(1)

    success(
        f"Validation split: {validation_split}"
    )

    validation_ids = read_split_ids(
        validation_split
    )

    if MAX_VALIDATION_PATCHES is not None:
        validation_ids = validation_ids[
            :MAX_VALIDATION_PATCHES
        ]

    info(
        f"Validation split IDs: {len(validation_ids):,}"
    )

    # ---------------------------------------------------------------
    # PATCH INDEX
    # ---------------------------------------------------------------

    banner("MARIDA PATCH INDEX")

    patch_index = build_patch_index(
        marida_dir
    )

    success(
        f"Indexed patches with labels: {len(patch_index):,}"
    )

    # ---------------------------------------------------------------
    # MATCH VALIDATION IDS
    # ---------------------------------------------------------------

    validation_patches = []

    missing_ids = []

    for patch_id in validation_ids:

        record = patch_index.get(patch_id)

        if record is None:
            # Try exact S2 form.
            alternate = patch_index.get(
                patch_id.replace("S2_", "")
            )

            if alternate is not None:
                record = alternate

        if record is None:
            missing_ids.append(patch_id)
        else:
            validation_patches.append(record)

    info(
        f"Validation patches matched: "
        f"{len(validation_patches):,}"
    )

    if missing_ids:
        warning(
            f"Validation IDs missing from patch index: "
            f"{len(missing_ids):,}"
        )

    # ---------------------------------------------------------------
    # MODEL
    # ---------------------------------------------------------------

    banner("EXISTING STEP 97 MODEL")

    model_path = find_model_file(
        step97_dir
    )

    model = None

    if model_path is None:
        warning(
            "No Step 97 .keras/.h5 model was automatically found."
        )
    else:
        success(
            f"Candidate model: {model_path}"
        )

        model = load_existing_model(
            model_path
        )

    model_loaded = model is not None

    # ---------------------------------------------------------------
    # NORMALIZATION
    # ---------------------------------------------------------------

    banner("EXISTING TRAIN-ONLY NORMALIZATION")

    min_values = None
    max_values = None
    normalization_file = None

    if step97_dir is not None:
        normalization_file = find_normalization_file(
            step97_dir
        )

    if normalization_file is not None:
        success(
            f"Normalization file found: "
            f"{normalization_file}"
        )

        normalization_data = load_json(
            normalization_file
        )

        min_values, max_values = (
            extract_minmax_from_json(
                normalization_data
            )
        )

        if (
            min_values is not None
            and max_values is not None
        ):
            success(
                "Existing normalization parameters loaded."
            )
        else:
            warning(
                "Normalization file exists, but recognizable "
                "train min/max parameters were not found."
            )
    else:
        warning(
            "No saved normalization parameter file was found."
        )

        warning(
            "Images will therefore be passed without creating "
            "new normalization parameters."
        )

    # ---------------------------------------------------------------
    # GLOBAL COUNTS
    # ---------------------------------------------------------------

    total_true_class_counts = Counter()
    total_pred_class_counts = Counter()

    total_true_sargassum = 0
    total_pred_sargassum = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    total_pixels = 0

    num_classes = 16

    confusion_matrix = np.zeros(
        (num_classes, num_classes),
        dtype=np.int64,
    )

    patch_rows = []

    # ---------------------------------------------------------------
    # PATCH LOOP
    # ---------------------------------------------------------------

    banner("VALIDATION DIAGNOSTIC")

    if not validation_patches:
        fail(
            "No validation patches are available for diagnostic."
        )
        sys.exit(1)

    processed = 0

    for record in validation_patches:

        patch_id = record["patch_id"]

        try:

            image_raw = load_raster(
                record["image"]
            )

            label_raw = load_raster(
                record["label"]
            )

            image = normalize_image_shape(
                image_raw
            )

            label = normalize_label_shape(
                label_raw
            )

            if (
                image.shape[0] != PATCH_HEIGHT
                or image.shape[1] != PATCH_WIDTH
            ):
                warning(
                    f"{patch_id}: image shape "
                    f"{image.shape}"
                )

            if (
                label.shape[0] != PATCH_HEIGHT
                or label.shape[1] != PATCH_WIDTH
            ):
                warning(
                    f"{patch_id}: label shape "
                    f"{label.shape}"
                )

            # -------------------------------------------------------
            # TRUE LABEL COUNTS
            # -------------------------------------------------------

            true_counts = class_counts(
                label
            )

            merge_counts(
                total_true_class_counts,
                true_counts,
            )

            true_mask = np.isin(
                label,
                SARGASSUM_CLASSES,
            )

            true_sargassum = int(
                true_mask.sum()
            )

            # -------------------------------------------------------
            # PREDICTION
            # -------------------------------------------------------

            pred = None

            if model_loaded:

                normalized_image = (
                    apply_existing_normalization(
                        image,
                        min_values,
                        max_values,
                    )
                )

                pred = predict_patch(
                    model,
                    normalized_image,
                )

                pred_counts = class_counts(
                    pred
                )

                merge_counts(
                    total_pred_class_counts,
                    pred_counts,
                )

                pred_mask = np.isin(
                    pred,
                    SARGASSUM_CLASSES,
                )

                pred_sargassum = int(
                    pred_mask.sum()
                )

                metrics = calculate_binary_metrics(
                    true_mask,
                    pred_mask,
                )

                tp = metrics["true_positive"]
                fp = metrics["false_positive"]
                fn = metrics["false_negative"]
                tn = metrics["true_negative"]

                total_pred_sargassum += (
                    pred_sargassum
                )

                total_tp += tp
                total_fp += fp
                total_fn += fn
                total_tn += tn

                update_confusion_matrix(
                    confusion_matrix,
                    label,
                    pred,
                    num_classes,
                )

            else:

                pred_sargassum = 0
                tp = 0
                fp = 0
                fn = 0
                tn = 0

                pred_counts = {}

            total_true_sargassum += (
                true_sargassum
            )

            total_pixels += label.size

            processed += 1

            patch_rows.append(
                {
                    "patch_id": patch_id,
                    "true_sargassum_pixels":
                        true_sargassum,
                    "predicted_sargassum_pixels":
                        pred_sargassum,
                    "true_positive":
                        tp,
                    "false_positive":
                        fp,
                    "false_negative":
                        fn,
                    "false_negative_only":
                        max(
                            true_sargassum - tp,
                            0,
                        ),
                    "image_shape":
                        str(tuple(image.shape)),
                    "label_shape":
                        str(tuple(label.shape)),
                    "image_bands":
                        image.shape[-1],
                    "true_class_distribution":
                        json.dumps(
                            true_counts,
                            sort_keys=True,
                        ),
                    "predicted_class_distribution":
                        json.dumps(
                            pred_counts,
                            sort_keys=True,
                        ),
                }
            )

            if processed % 25 == 0:
                print(
                    f"Processed validation patches: "
                    f"{processed:,}/"
                    f"{len(validation_patches):,}"
                )

        except Exception as exc:

            warning(
                f"Patch failed: {patch_id}"
            )

            warning(
                str(exc)
            )

            patch_rows.append(
                {
                    "patch_id": patch_id,
                    "true_sargassum_pixels": "ERROR",
                    "predicted_sargassum_pixels": "ERROR",
                    "true_positive": "ERROR",
                    "false_positive": "ERROR",
                    "false_negative": "ERROR",
                    "false_negative_only": "ERROR",
                    "image_shape": "ERROR",
                    "label_shape": "ERROR",
                    "image_bands": "ERROR",
                    "true_class_distribution": "",
                    "predicted_class_distribution": "",
                }
            )

    # ---------------------------------------------------------------
    # GLOBAL METRICS
    # ---------------------------------------------------------------

    banner("GLOBAL SARGASSUM DIAGNOSTIC")

    if model_loaded:

        denominator_precision = (
            total_tp + total_fp
        )

        denominator_recall = (
            total_tp + total_fn
        )

        denominator_iou = (
            total_tp
            + total_fp
            + total_fn
        )

        denominator_dice = (
            2 * total_tp
            + total_fp
            + total_fn
        )

        precision = (
            total_tp / denominator_precision
            if denominator_precision > 0
            else 0.0
        )

        recall = (
            total_tp / denominator_recall
            if denominator_recall > 0
            else 0.0
        )

        if precision + recall > 0:
            f1 = (
                2
                * precision
                * recall
                / (precision + recall)
            )
        else:
            f1 = 0.0

        iou = (
            total_tp / denominator_iou
            if denominator_iou > 0
            else 0.0
        )

        dice = (
            2 * total_tp
            / denominator_dice
            if denominator_dice > 0
            else 0.0
        )

    else:

        precision = 0.0
        recall = 0.0
        f1 = 0.0
        iou = 0.0
        dice = 0.0

    print(
        f"Validation patches processed       : "
        f"{processed:,}"
    )

    print(
        f"Validation pixels                   : "
        f"{total_pixels:,}"
    )

    print(
        f"True Sargassum pixels               : "
        f"{total_true_sargassum:,}"
    )

    print(
        f"Predicted Sargassum pixels          : "
        f"{total_pred_sargassum:,}"
    )

    print(
        f"True Positive                       : "
        f"{total_tp:,}"
    )

    print(
        f"False Positive                      : "
        f"{total_fp:,}"
    )

    print(
        f"False Negative                      : "
        f"{total_fn:,}"
    )

    print()

    print(
        f"Sargassum Precision                 : "
        f"{precision:.8f}"
    )

    print(
        f"Sargassum Recall                    : "
        f"{recall:.8f}"
    )

    print(
        f"Sargassum F1                        : "
        f"{f1:.8f}"
    )

    print(
        f"Sargassum IoU                       : "
        f"{iou:.8f}"
    )

    print(
        f"Sargassum Dice                      : "
        f"{dice:.8f}"
    )

    # ---------------------------------------------------------------
    # CLASS DISTRIBUTION
    # ---------------------------------------------------------------

    banner("TRUE VALIDATION CLASS DISTRIBUTION")

    for class_id in sorted(
        total_true_class_counts,
        key=lambda x: int(x),
    ):

        count = total_true_class_counts[
            class_id
        ]

        percentage = (
            100.0 * count / total_pixels
            if total_pixels > 0
            else 0.0
        )

        name = mapping.get(
            int(class_id),
            "UNKNOWN",
        )

        print(
            f"class {class_id:>2s} "
            f"{name:30s} "
            f"{count:>12,} pixels "
            f"({percentage:.8f}%)"
        )

    # ---------------------------------------------------------------
    # PREDICTED DISTRIBUTION
    # ---------------------------------------------------------------

    banner("PREDICTED VALIDATION CLASS DISTRIBUTION")

    if model_loaded:

        for class_id in sorted(
            total_pred_class_counts,
            key=lambda x: int(x),
        ):

            count = total_pred_class_counts[
                class_id
            ]

            percentage = (
                100.0
                * count
                / total_pixels
                if total_pixels > 0
                else 0.0
            )

            name = mapping.get(
                int(class_id),
                "UNKNOWN",
            )

            print(
                f"class {class_id:>2s} "
                f"{name:30s} "
                f"{count:>12,} pixels "
                f"({percentage:.8f}%)"
            )

    else:

        warning(
            "Prediction distribution unavailable because "
            "the Step 97 model was not loaded."
        )

    # ---------------------------------------------------------------
    # SARGASSUM-SPECIFIC COUNTS
    # ---------------------------------------------------------------

    banner("SARGASSUM CLASS COUNTS")

    for class_id in SARGASSUM_CLASSES:

        true_count = total_true_class_counts.get(
            str(class_id),
            0,
        )

        pred_count = total_pred_class_counts.get(
            str(class_id),
            0,
        )

        name = mapping.get(
            class_id,
            "UNKNOWN",
        )

        print(
            f"class {class_id} "
            f"{name:30s} "
            f"TRUE={true_count:,} "
            f"PREDICTED={pred_count:,}"
        )

    # ---------------------------------------------------------------
    # CONFUSION MATRIX
    # ---------------------------------------------------------------

    banner("SARGASSUM CONFUSION MATRIX")

    if model_loaded:

        print(
            "Rows = TRUE CLASS"
        )

        print(
            "Columns = PREDICTED CLASS"
        )

        header = "true\\pred"

        for class_id in range(num_classes):
            header += f",{class_id}"

        print(header)

        for true_class in range(num_classes):

            row = str(true_class)

            for pred_class in range(num_classes):
                row += ","
                row += str(
                    int(
                        confusion_matrix[
                            true_class,
                            pred_class,
                        ]
                    )
                )

            print(row)

    else:

        warning(
            "Confusion matrix unavailable because "
            "the trained model was not loaded."
        )

    # ---------------------------------------------------------------
    # DIAGNOSIS
    # ---------------------------------------------------------------

    banner("DIAGNOSTIC CONCLUSION")

    reasons = diagnose(
        true_sargassum_pixels=total_true_sargassum,
        predicted_sargassum_pixels=total_pred_sargassum,
        true_positive=total_tp,
        validation_patches=processed,
        model_loaded=model_loaded,
        mapping=mapping,
    )

    for number, reason in enumerate(
        reasons,
        start=1,
    ):
        print(
            f"{number}. {reason}"
        )

    print()

    if (
        model_loaded
        and total_true_sargassum > 0
        and total_pred_sargassum == 0
    ):

        fail(
            "PRIMARY DIAGNOSIS: "
            "MODEL COLLAPSE / ZERO SARGASSUM PREDICTIONS"
        )

    elif (
        model_loaded
        and total_pred_sargassum > 0
        and total_tp == 0
    ):

        fail(
            "PRIMARY DIAGNOSIS: "
            "SARGASSUM PREDICTIONS EXIST BUT DO NOT OVERLAP "
            "TRUE SARGASSUM PIXELS"
        )

    elif (
        model_loaded
        and total_tp > 0
    ):

        success(
            "PRIMARY DIAGNOSIS: "
            "THE MODEL DETECTED SOME TRUE SARGASSUM PIXELS"
        )

    elif (
        total_true_sargassum == 0
    ):

        fail(
            "PRIMARY DIAGNOSIS: "
            "NO TRUE SARGASSUM PIXELS FOUND FOR CLASSES 2/3"
        )

    else:

        warning(
            "PRIMARY DIAGNOSIS: "
            "INCONCLUSIVE WITHOUT MODEL PREDICTIONS"
        )

    # ---------------------------------------------------------------
    # WRITE PATCH SUMMARY
    # ---------------------------------------------------------------

    banner("WRITING DIAGNOSTIC FILES")

    patch_summary_path = (
        OUTPUT_DIR
        / "step97_1_validation_patch_diagnostic.csv"
    )

    write_csv(
        patch_summary_path,
        patch_rows,
        [
            "patch_id",
            "true_sargassum_pixels",
            "predicted_sargassum_pixels",
            "true_positive",
            "false_positive",
            "false_negative",
            "false_negative_only",
            "image_shape",
            "label_shape",
            "image_bands",
            "true_class_distribution",
            "predicted_class_distribution",
        ],
    )

    success(
        f"Patch diagnostic saved: "
        f"{patch_summary_path}"
    )

    # ---------------------------------------------------------------
    # WRITE CLASS DISTRIBUTION JSON
    # ---------------------------------------------------------------

    class_distribution_path = (
        OUTPUT_DIR
        / "step97_1_class_distribution.json"
    )

    class_distribution_output = {
        "scientific_safety": SCIENTIFIC_SAFETY,
        "sargassum_classes": SARGASSUM_CLASSES,
        "labels_mapping_file": (
            str(mapping_file)
            if mapping_file is not None
            else None
        ),
        "label_mapping": {
            str(k): v
            for k, v in mapping.items()
        },
        "true_validation_class_distribution": dict(
            total_true_class_counts
        ),
        "predicted_validation_class_distribution": dict(
            total_pred_class_counts
        ),
        "true_sargassum_pixels": (
            total_true_sargassum
        ),
        "predicted_sargassum_pixels": (
            total_pred_sargassum
        ),
        "true_positive": total_tp,
        "false_positive": total_fp,
        "false_negative": total_fn,
        "metrics": {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
            "dice": dice,
        },
        "model_loaded": model_loaded,
        "model_path": (
            str(model_path)
            if model_path is not None
            else None
        ),
        "validation_patches": len(
            validation_patches
        ),
        "processed_patches": processed,
        "missing_validation_ids": missing_ids,
        "diagnostic_reasons": reasons,
    }

    with open(
        class_distribution_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            class_distribution_output,
            f,
            indent=2,
        )

    success(
        f"Class distribution saved: "
        f"{class_distribution_path}"
    )

    # ---------------------------------------------------------------
    # WRITE CONFUSION MATRIX
    # ---------------------------------------------------------------

    confusion_path = (
        OUTPUT_DIR
        / "step97_1_confusion_matrix.csv"
    )

    confusion_rows = []

    for true_class in range(num_classes):

        row = {
            "true_class": true_class,
            "true_class_name": mapping.get(
                true_class,
                "UNKNOWN",
            ),
        }

        for pred_class in range(num_classes):

            row[
                f"pred_{pred_class}"
            ] = int(
                confusion_matrix[
                    true_class,
                    pred_class,
                ]
            )

        confusion_rows.append(row)

    fieldnames = [
        "true_class",
        "true_class_name",
    ]

    fieldnames.extend(
        [
            f"pred_{i}"
            for i in range(num_classes)
        ]
    )

    write_csv(
        confusion_path,
        confusion_rows,
        fieldnames,
    )

    success(
        f"Confusion matrix saved: "
        f"{confusion_path}"
    )

    # ---------------------------------------------------------------
    # WRITE FINAL REPORT
    # ---------------------------------------------------------------

    report_path = (
        OUTPUT_DIR
        / "step97_1_diagnostic_report.json"
    )

    end_time = __import__("datetime").datetime.now()

    report = {
        "step": STEP,
        "status": "DIAGNOSTIC_COMPLETE",
        "start_time": start_time.isoformat(),
        "end_time": end_time.isoformat(),
        "scientific_safety": SCIENTIFIC_SAFETY,
        "marida_directory": str(marida_dir),
        "step97_directory": (
            str(step97_dir)
            if step97_dir is not None
            else None
        ),
        "validation_split": str(
            validation_split
        ),
        "validation_patch_count": len(
            validation_patches
        ),
        "processed_patch_count": processed,
        "missing_validation_ids": missing_ids,
        "sargassum_classes": SARGASSUM_CLASSES,
        "label_mapping": {
            str(k): v
            for k, v in mapping.items()
        },
        "model": {
            "loaded": model_loaded,
            "path": (
                str(model_path)
                if model_path is not None
                else None
            ),
        },
        "normalization": {
            "existing_file": (
                str(normalization_file)
                if normalization_file is not None
                else None
            ),
            "existing_parameters_used": (
                min_values is not None
                and max_values is not None
            ),
        },
        "counts": {
            "total_pixels": total_pixels,
            "true_sargassum_pixels":
                total_true_sargassum,
            "predicted_sargassum_pixels":
                total_pred_sargassum,
            "true_positive": total_tp,
            "false_positive": total_fp,
            "false_negative": total_fn,
            "true_negative": total_tn,
        },
        "metrics": {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
            "dice": dice,
        },
        "true_class_distribution":
            dict(total_true_class_counts),
        "predicted_class_distribution":
            dict(total_pred_class_counts),
        "diagnostic_conclusion": reasons,
        "output_files": {
            "patch_diagnostic":
                str(patch_summary_path),
            "class_distribution":
                str(class_distribution_path),
            "confusion_matrix":
                str(confusion_path),
            "report":
                str(report_path),
        },
    }

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
        )

    success(
        f"Final diagnostic report saved: "
        f"{report_path}"
    )

    # ---------------------------------------------------------------
    # FINAL SUMMARY
    # ---------------------------------------------------------------

    banner("STEP 97.1 FINAL SUMMARY")

    print(
        f"Validation patches processed : "
        f"{processed:,}"
    )

    print(
        f"Validation pixels            : "
        f"{total_pixels:,}"
    )

    print(
        f"TRUE Sargassum pixels        : "
        f"{total_true_sargassum:,}"
    )

    print(
        f"PREDICTED Sargassum pixels   : "
        f"{total_pred_sargassum:,}"
    )

    print(
        f"TRUE POSITIVE                : "
        f"{total_tp:,}"
    )

    print(
        f"PRECISION                    : "
        f"{precision:.8f}"
    )

    print(
        f"RECALL                       : "
        f"{recall:.8f}"
    )

    print(
        f"F1                           : "
        f"{f1:.8f}"
    )

    print(
        f"IoU                          : "
        f"{iou:.8f}"
    )

    print(
        f"DICE                         : "
        f"{dice:.8f}"
    )

    print()

    print(
        "MODEL LOADED                : "
        f"{'YES' if model_loaded else 'NO'}"
    )

    print()

    print(
        "STEP 97.1 STATUS             : "
        "DIAGNOSTIC COMPLETE"
    )

    print()
    print(
        "IMPORTANT:"
    )
    print(
        "Do NOT retrain Step 97 yet."
    )
    print(
        "Use the diagnostic result to determine "
        "the scientifically valid next step."
    )

    print()
    print(
        f"Output directory:"
    )
    print(
        OUTPUT_DIR
    )

    banner("SCIENTIFIC SAFEGUARDS CONFIRMED")

    print(
        "NO synthetic values"
    )
    print(
        "NO synthetic labels"
    )
    print(
        "NO imputation"
    )
    print(
        "NO interpolation"
    )
    print(
        "NO spatial averaging"
    )
    print(
        "NO temporal interpolation"
    )
    print(
        "NO environmental values created"
    )
    print(
        "NO labels modified"
    )
    print(
        "NO MARIDA modified"
    )
    print(
        "NO model retraining"
    )
    print(
        "READ-ONLY diagnostic"
    )


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print()
        warning(
            "Diagnostic interrupted by user."
        )
        sys.exit(130)

    except Exception as exc:

        banner("STEP 97.1 FAILED")

        print(
            f"ERROR: {exc}"
        )

        print()
        traceback.print_exc()

        sys.exit(1)