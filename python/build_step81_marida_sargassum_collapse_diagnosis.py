"""
======================================================================
SARGAWATCH STEP 81
MARIDA SARGASSUM CLASS COLLAPSE DIAGNOSIS
======================================================================

PURPOSE
-------
Diagnose why the Step 79 MARIDA segmentation model predicts almost
everything as Class 0 and produces:

    Class 2 Dense Sargassum -> 0 recall
    Class 3 Sparse Sargassum -> 0 recall

SCIENTIFIC SAFETY MODE
----------------------
READ-ONLY DIAGNOSTIC STEP

This script:

    - DOES NOT train
    - DOES NOT fine-tune
    - DOES NOT modify model weights
    - DOES NOT modify MARIDA
    - DOES NOT modify Step 70 manifest
    - DOES NOT use the official TEST split
    - DOES NOT create synthetic data
    - DOES NOT create labels
    - DOES NOT alter masks
    - DOES NOT interpolate
    - DOES NOT impute
    - DOES NOT perform augmentation

INPUTS
------
Step 70 manifest:
    processed_data/step70_marida/
        step70_marida_real_ml_tensor_batch_loader.csv

MARIDA:
    datasets/satellite_sargassum/downloads/MARIDA.zip

Step 79 model:
    processed_data/step79_marida/
        step79_marida_corrected_segmentation_model.keras

Step 79 summary:
    processed_data/step79_marida/
        step79_marida_training_summary.json

OUTPUT
------
ONLY ONE FILE IS CREATED:

    processed_data/step81_marida/
        step81_marida_sargassum_collapse_diagnosis.json

The same file is overwritten on every run.

NO EXTRA CSV FILES.
NO EXTRA LOG FILES.
NO EXTRA MODEL FILES.
NO EXTRA NPZ/NPY FILES.

======================================================================
"""

from __future__ import annotations

import json
import os
import sys
import hashlib
import zipfile
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import tensorflow as tf
import tifffile


# =====================================================================
# CONFIGURATION
# =====================================================================

BASE_DIR = Path(__file__).resolve().parent

MANIFEST_PATH = (
    BASE_DIR
    / "processed_data"
    / "step70_marida"
    / "step70_marida_real_ml_tensor_batch_loader.csv"
)

MARIDA_ZIP_PATH = (
    BASE_DIR
    / "datasets"
    / "satellite_sargassum"
    / "downloads"
    / "MARIDA.zip"
)

MODEL_PATH = (
    BASE_DIR
    / "processed_data"
    / "step79_marida"
    / "step79_marida_corrected_segmentation_model.keras"
)

TRAINING_SUMMARY_PATH = (
    BASE_DIR
    / "processed_data"
    / "step79_marida"
    / "step79_marida_training_summary.json"
)

OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "step81_marida"
)

OUTPUT_PATH = (
    OUTPUT_DIR
    / "step81_marida_sargassum_collapse_diagnosis.json"
)

# IMPORTANT:
# We diagnose only TRAIN + VALIDATION.
ALLOWED_SPLITS = {"train", "validation"}

# MARIDA expected segmentation architecture.
EXPECTED_INPUT_CHANNELS = 11
EXPECTED_OUTPUT_CLASSES = 16

# Sargassum classes.
DENSE_SARGASSUM_CLASS = 2
SPARSE_SARGASSUM_CLASS = 3

# Maximum number of patches used for actual model prediction.
#
# The complete mask distribution is inspected for ALL train/validation
# patches. Prediction diagnosis is sampled deterministically so that
# Step 81 remains practical on CPU.
MAX_PREDICTION_PATCHES = 120

# Fixed deterministic selection.
RANDOM_SEED = 81

# Numerical safety.
EPS = 1e-12


# =====================================================================
# UTILITIES
# =====================================================================

def print_header(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)

    return h.hexdigest()


def json_safe(value):
    """
    Convert NumPy/Python values into JSON-safe values.
    """
    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return float(value)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, Path):
        return str(value)

    return value


def normalize_split(value) -> str:
    if pd.isna(value):
        return ""

    text = str(value).strip().lower()

    aliases = {
        "training": "train",
        "train": "train",
        "valid": "validation",
        "validation": "validation",
        "val": "validation",
        "testing": "test",
        "test": "test",
    }

    return aliases.get(text, text)


def find_column(df: pd.DataFrame, candidates):
    lower_map = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for candidate in candidates:
        key = candidate.strip().lower()

        if key in lower_map:
            return lower_map[key]

    return None


def decode_zip_member(zf: zipfile.ZipFile, member_name: str):
    """
    Decode MARIDA image/mask member.

    Supported:
        TIFF / TIF
        NPY
        NPZ
    """

    raw = zf.read(member_name)

    suffix = Path(member_name).suffix.lower()

    if suffix in {".tif", ".tiff"}:
        array = tifffile.imread(raw)
        return np.asarray(array)

    if suffix == ".npy":
        import io

        array = np.load(
            io.BytesIO(raw),
            allow_pickle=False,
        )
        return np.asarray(array)

    if suffix == ".npz":
        import io

        loaded = np.load(
            io.BytesIO(raw),
            allow_pickle=False,
        )

        keys = list(loaded.keys())

        if not keys:
            raise ValueError(
                f"NPZ member contains no arrays: {member_name}"
            )

        array = loaded[keys[0]]
        return np.asarray(array)

    raise ValueError(
        f"Unsupported MARIDA member format: {member_name}"
    )


def clean_member_name(value) -> str:
    """
    Normalize archive member references.

    Handles:
        ./path/file.tif
        /path/file.tif
        path/file.tif
        backslashes
    """

    text = str(value).strip().replace("\\", "/")

    while text.startswith("./"):
        text = text[2:]

    while text.startswith("/"):
        text = text[1:]

    return text


def build_zip_lookup(zf: zipfile.ZipFile):
    """
    Create normalized archive lookup.

    No files are extracted.
    """

    lookup = {}

    for name in zf.namelist():
        normalized = clean_member_name(name)

        if normalized:
            lookup[normalized] = name

    return lookup


def resolve_member(reference, lookup):
    """
    Resolve a manifest member against MARIDA ZIP contents.
    """

    normalized = clean_member_name(reference)

    if normalized in lookup:
        return lookup[normalized]

    # Try basename fallback only when unique.
    basename = Path(normalized).name

    matches = [
        archive_name
        for normalized_name, archive_name in lookup.items()
        if Path(normalized_name).name == basename
    ]

    if len(matches) == 1:
        return matches[0]

    return None


def convert_mask_to_integer(mask):
    """
    Convert a mask into integer class IDs without changing labels.

    This function does NOT:
        - interpolate
        - impute
        - remap classes
        - create labels
        - threshold classes

    It only converts numeric dtype safely.
    """

    arr = np.asarray(mask)

    if arr.ndim > 2:
        # Some mask files can contain singleton dimensions.
        arr = np.squeeze(arr)

    if arr.ndim != 2:
        raise ValueError(
            f"Expected 2-D segmentation mask, got shape {arr.shape}"
        )

    if not np.all(np.isfinite(arr)):
        raise ValueError(
            "Mask contains non-finite values."
        )

    rounded = np.rint(arr)

    if not np.allclose(arr, rounded):
        raise ValueError(
            "Mask contains non-integer class values."
        )

    return rounded.astype(np.int64, copy=False)


def prepare_image(image):
    """
    Convert an image to float32 while preserving channel values.

    IMPORTANT:
    This does not invent missing values.

    Normalization is deliberately conservative because Step 81 is
    primarily a diagnosis step. The image is only converted to float32.

    If the model itself contains preprocessing layers, they remain active.
    """

    arr = np.asarray(image)

    if arr.ndim != 3:
        raise ValueError(
            f"Expected 3-D image, got shape {arr.shape}"
        )

    # Accept either:
    #   H x W x C
    # or
    #   C x H x W
    if arr.shape[-1] == EXPECTED_INPUT_CHANNELS:
        output = arr

    elif arr.shape[0] == EXPECTED_INPUT_CHANNELS:
        output = np.moveaxis(arr, 0, -1)

    else:
        raise ValueError(
            f"Could not identify {EXPECTED_INPUT_CHANNELS} channels "
            f"in image shape {arr.shape}"
        )

    return output.astype(np.float32, copy=False)


def mask_class_counts(mask):
    """
    Exact class counts for one mask.
    """

    unique, counts = np.unique(
        mask,
        return_counts=True,
    )

    result = {
        int(cls): int(count)
        for cls, count in zip(unique, counts)
    }

    return result


def calculate_metrics_from_counts(confusion):
    """
    Calculate macro precision/recall/F1/IoU from a confusion matrix.
    """

    num_classes = confusion.shape[0]

    precision_values = []
    recall_values = []
    f1_values = []
    iou_values = []

    for cls in range(num_classes):

        tp = float(confusion[cls, cls])

        predicted = float(confusion[:, cls].sum())
        actual = float(confusion[cls, :].sum())

        fp = predicted - tp
        fn = actual - tp

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0.0
        )

        f1 = (
            2.0 * precision * recall
            / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        union = tp + fp + fn

        iou = (
            tp / union
            if union > 0
            else 0.0
        )

        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)
        iou_values.append(iou)

    return {
        "macro_precision": float(np.mean(precision_values)),
        "macro_recall": float(np.mean(recall_values)),
        "macro_f1": float(np.mean(f1_values)),
        "macro_iou": float(np.mean(iou_values)),
        "per_class_precision": precision_values,
        "per_class_recall": recall_values,
        "per_class_f1": f1_values,
        "per_class_iou": iou_values,
    }


# =====================================================================
# MAIN DIAGNOSTIC
# =====================================================================

def main():

    print_header(
        "SARGAWATCH STEP 81\n"
        "MARIDA SARGASSUM CLASS COLLAPSE DIAGNOSIS"
    )

    print()
    print("SCIENTIFIC SAFETY MODE")
    print()
    print("  READ-ONLY DIAGNOSTIC")
    print("  NO TRAINING")
    print("  NO FINE-TUNING")
    print("  NO MODEL WEIGHT CHANGES")
    print("  NO MARIDA MODIFICATION")
    print("  NO LABEL CREATION")
    print("  NO SYNTHETIC VALUES")
    print("  NO IMPUTATION")
    print("  NO INTERPOLATION")
    print("  NO TEST SPLIT")
    print()

    # ---------------------------------------------------------------
    # Prepare output directory.
    # Only the single JSON result is written.
    # ---------------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ---------------------------------------------------------------
    # Check inputs.
    # ---------------------------------------------------------------

    print_header("1. CHECKING STEP 81 INPUTS")

    required_files = {
        "Step 70 manifest": MANIFEST_PATH,
        "MARIDA archive": MARIDA_ZIP_PATH,
        "Step 79 model": MODEL_PATH,
        "Step 79 training summary": TRAINING_SUMMARY_PATH,
    }

    missing = []

    for label, path in required_files.items():

        if path.exists():
            print(f"PASS: {path}")
        else:
            print(f"FAIL: {path}")
            missing.append(label)

    if missing:
        raise FileNotFoundError(
            "Missing required inputs: "
            + ", ".join(missing)
        )

    print()
    print("PASS: All Step 81 inputs found.")

    # ---------------------------------------------------------------
    # Load manifest.
    # ---------------------------------------------------------------

    print_header("2. LOADING STEP 70 MARIDA MANIFEST")

    manifest = pd.read_csv(MANIFEST_PATH)

    print(f"Manifest rows: {len(manifest)}")

    split_col = find_column(
        manifest,
        [
            "_normalized_split",
            "normalized_split",
            "split",
            "dataset_split",
        ],
    )

    image_col = find_column(
        manifest,
        [
            "image_member",
            "image",
            "image_path",
            "image_file",
        ],
    )

    mask_col = find_column(
        manifest,
        [
            "classification_member",
            "mask_member",
            "classification",
            "mask",
            "mask_path",
        ],
    )

    patch_col = find_column(
        manifest,
        [
            "patch_id",
            "id",
            "image_id",
            "tile_id",
        ],
    )

    if split_col is None:
        raise ValueError(
            "Could not identify the manifest split column."
        )

    if image_col is None:
        raise ValueError(
            "Could not identify the manifest image column."
        )

    if mask_col is None:
        raise ValueError(
            "Could not identify the manifest classification/mask column."
        )

    manifest["_step81_split"] = manifest[split_col].map(
        normalize_split
    )

    split_distribution = (
        manifest["_step81_split"]
        .value_counts()
        .to_dict()
    )

    print()
    print("Split distribution:")

    for split, count in split_distribution.items():
        print(f"  {split}: {count}")

    train_df = manifest[
        manifest["_step81_split"] == "train"
    ].copy()

    validation_df = manifest[
        manifest["_step81_split"] == "validation"
    ].copy()

    test_df = manifest[
        manifest["_step81_split"] == "test"
    ].copy()

    print()
    print(f"TRAIN patches       : {len(train_df)}")
    print(f"VALIDATION patches  : {len(validation_df)}")
    print(f"TEST patches        : {len(test_df)}")

    if len(test_df) > 0:
        print()
        print(
            "SAFETY: Step 81 will NOT load or evaluate "
            "any TEST patch."
        )

    # ---------------------------------------------------------------
    # Check train/validation/test disjointness.
    # ---------------------------------------------------------------

    print_header("3. SPLIT SAFETY CHECK")

    def get_patch_ids(frame):
        if patch_col is not None:
            return set(
                frame[patch_col]
                .astype(str)
                .tolist()
            )

        return set(
            frame[image_col]
            .astype(str)
            .tolist()
        )

    train_ids = get_patch_ids(train_df)
    validation_ids = get_patch_ids(validation_df)
    test_ids = get_patch_ids(test_df)

    overlap_train_val = train_ids & validation_ids
    overlap_train_test = train_ids & test_ids
    overlap_val_test = validation_ids & test_ids

    print(
        f"TRAIN/VALIDATION overlap: "
        f"{len(overlap_train_val)}"
    )

    print(
        f"TRAIN/TEST overlap: "
        f"{len(overlap_train_test)}"
    )

    print(
        f"VALIDATION/TEST overlap: "
        f"{len(overlap_val_test)}"
    )

    if overlap_train_val:
        raise RuntimeError(
            "TRAIN and VALIDATION patch IDs overlap."
        )

    if overlap_train_test:
        raise RuntimeError(
            "TRAIN and TEST patch IDs overlap."
        )

    if overlap_val_test:
        raise RuntimeError(
            "VALIDATION and TEST patch IDs overlap."
        )

    print()
    print("PASS: TRAIN / VALIDATION / TEST are disjoint.")

    # ---------------------------------------------------------------
    # Load Step 79 training summary.
    # ---------------------------------------------------------------

    print_header("4. READING STEP 79 TRAINING SUMMARY")

    with TRAINING_SUMMARY_PATH.open(
        "r",
        encoding="utf-8",
    ) as f:
        training_summary = json.load(f)

    print(
        "PASS: Step 79 training summary loaded."
    )

    # Extract useful training information without assuming a fixed
    # JSON schema.
    summary_text = json.dumps(
        training_summary,
        ensure_ascii=False,
        indent=2,
    ).lower()

    possible_weight_terms = [
        "class_weight",
        "class_weights",
        "weighted",
        "focal",
        "dice",
        "loss",
        "sparse_categorical_crossentropy",
        "categorical_crossentropy",
    ]

    detected_training_terms = {
        term: (term in summary_text)
        for term in possible_weight_terms
    }

    print()
    print("Training configuration evidence:")

    for term, found in detected_training_terms.items():
        print(
            f"  {term}: "
            f"{'FOUND' if found else 'not found'}"
        )

    # ---------------------------------------------------------------
    # Open MARIDA archive.
    # ---------------------------------------------------------------

    print_header("5. OPENING MARIDA ARCHIVE")

    zf = zipfile.ZipFile(
        MARIDA_ZIP_PATH,
        "r",
    )

    archive_lookup = build_zip_lookup(zf)

    print(
        f"MARIDA archive members: "
        f"{len(archive_lookup)}"
    )

    # ---------------------------------------------------------------
    # Diagnose labels for ALL TRAIN + VALIDATION patches.
    # ---------------------------------------------------------------

    print_header(
        "6. COMPLETE TRAIN + VALIDATION LABEL DIAGNOSIS"
    )

    all_eval_df = pd.concat(
        [
            train_df,
            validation_df,
        ],
        ignore_index=True,
    )

    global_class_pixel_counts = Counter()

    train_class_pixel_counts = Counter()
    validation_class_pixel_counts = Counter()

    train_patch_presence = Counter()
    validation_patch_presence = Counter()

    invalid_train = []
    invalid_validation = []

    shape_mismatch_train = []
    shape_mismatch_validation = []

    total_valid_train_patches = 0
    total_valid_validation_patches = 0

    sargassum_train_pixels = 0
    sargassum_validation_pixels = 0

    dense_train_pixels = 0
    sparse_train_pixels = 0

    dense_validation_pixels = 0
    sparse_validation_pixels = 0

    for index, row in all_eval_df.iterrows():

        split = row["_step81_split"]

        image_reference = row[image_col]
        mask_reference = row[mask_col]

        image_member = resolve_member(
            image_reference,
            archive_lookup,
        )

        mask_member = resolve_member(
            mask_reference,
            archive_lookup,
        )

        if image_member is None or mask_member is None:

            record = {
                "manifest_index": int(index),
                "split": split,
                "image_reference": str(image_reference),
                "mask_reference": str(mask_reference),
                "image_found": image_member is not None,
                "mask_found": mask_member is not None,
            }

            if split == "train":
                invalid_train.append(record)
            else:
                invalid_validation.append(record)

            continue

        try:
            mask_raw = decode_zip_member(
                zf,
                mask_member,
            )

            mask = convert_mask_to_integer(
                mask_raw
            )

        except Exception as exc:

            record = {
                "manifest_index": int(index),
                "split": split,
                "image_reference": str(image_reference),
                "mask_reference": str(mask_reference),
                "error": str(exc),
            }

            if split == "train":
                invalid_train.append(record)
            else:
                invalid_validation.append(record)

            continue

        # -----------------------------------------------------------
        # Inspect label IDs.
        # -----------------------------------------------------------

        counts = mask_class_counts(mask)

        for cls, count in counts.items():

            global_class_pixel_counts[cls] += count

            if split == "train":
                train_class_pixel_counts[cls] += count
            else:
                validation_class_pixel_counts[cls] += count

        if split == "train":
            total_valid_train_patches += 1

            if DENSE_SARGASSUM_CLASS in counts:
                train_patch_presence[
                    DENSE_SARGASSUM_CLASS
                ] += 1

            if SPARSE_SARGASSUM_CLASS in counts:
                train_patch_presence[
                    SPARSE_SARGASSUM_CLASS
                ] += 1

            dense_train_pixels += counts.get(
                DENSE_SARGASSUM_CLASS,
                0,
            )

            sparse_train_pixels += counts.get(
                SPARSE_SARGASSUM_CLASS,
                0,
            )

        else:
            total_valid_validation_patches += 1

            if DENSE_SARGASSUM_CLASS in counts:
                validation_patch_presence[
                    DENSE_SARGASSUM_CLASS
                ] += 1

            if SPARSE_SARGASSUM_CLASS in counts:
                validation_patch_presence[
                    SPARSE_SARGASSUM_CLASS
                ] += 1

            dense_validation_pixels += counts.get(
                DENSE_SARGASSUM_CLASS,
                0,
            )

            sparse_validation_pixels += counts.get(
                SPARSE_SARGASSUM_CLASS,
                0,
            )

    zf.close()

    sargassum_train_pixels = (
        dense_train_pixels
        + sparse_train_pixels
    )

    sargassum_validation_pixels = (
        dense_validation_pixels
        + sparse_validation_pixels
    )

    print()
    print(
        f"Valid TRAIN masks       : "
        f"{total_valid_train_patches}"
    )

    print(
        f"Invalid TRAIN masks     : "
        f"{len(invalid_train)}"
    )

    print(
        f"Valid VALIDATION masks  : "
        f"{total_valid_validation_patches}"
    )

    print(
        f"Invalid VALIDATION masks: "
        f"{len(invalid_validation)}"
    )

    print()
    print("TRAIN Sargassum pixels:")
    print(
        f"  Class 2 Dense : "
        f"{dense_train_pixels:,}"
    )
    print(
        f"  Class 3 Sparse: "
        f"{sparse_train_pixels:,}"
    )
    print(
        f"  Combined      : "
        f"{sargassum_train_pixels:,}"
    )

    print()
    print("VALIDATION Sargassum pixels:")
    print(
        f"  Class 2 Dense : "
        f"{dense_validation_pixels:,}"
    )
    print(
        f"  Class 3 Sparse: "
        f"{sparse_validation_pixels:,}"
    )
    print(
        f"  Combined      : "
        f"{sargassum_validation_pixels:,}"
    )

    # ---------------------------------------------------------------
    # Class distributions.
    # ---------------------------------------------------------------

    print_header("7. CLASS DISTRIBUTION")

    class_distribution = {}

    for cls in range(EXPECTED_OUTPUT_CLASSES):

        total = global_class_pixel_counts.get(
            cls,
            0,
        )

        train_count = train_class_pixel_counts.get(
            cls,
            0,
        )

        validation_count = validation_class_pixel_counts.get(
            cls,
            0,
        )

        class_distribution[str(cls)] = {
            "total_pixels": int(total),
            "train_pixels": int(train_count),
            "validation_pixels": int(
                validation_count
            ),
            "present_in_train": bool(
                train_count > 0
            ),
            "present_in_validation": bool(
                validation_count > 0
            ),
        }

        print(
            f"Class {cls:2d}: "
            f"total={total:,} "
            f"train={train_count:,} "
            f"validation={validation_count:,}"
        )

    # ---------------------------------------------------------------
    # Diagnose mask classes outside expected range.
    # ---------------------------------------------------------------

    unexpected_classes = sorted(
        cls
        for cls in global_class_pixel_counts
        if cls < 0 or cls >= EXPECTED_OUTPUT_CLASSES
    )

    print()
    print(
        "Unexpected class IDs: "
        f"{unexpected_classes}"
    )

    # ---------------------------------------------------------------
    # Load model.
    # ---------------------------------------------------------------

    print_header("8. LOADING STEP 79 MODEL")

    model_hash = sha256_file(
        MODEL_PATH
    )

    print(
        f"Step 79 model SHA256: "
        f"{model_hash}"
    )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
    )

    print(
        f"Model input shape : "
        f"{model.input_shape}"
    )

    print(
        f"Model output shape: "
        f"{model.output_shape}"
    )

    # Validate architecture.
    input_shape = model.input_shape
    output_shape = model.output_shape

    if len(input_shape) != 4:
        raise RuntimeError(
            f"Unexpected model input rank: {input_shape}"
        )

    if len(output_shape) != 4:
        raise RuntimeError(
            f"Unexpected model output rank: {output_shape}"
        )

    model_input_channels = int(
        input_shape[-1]
    )

    model_output_classes = int(
        output_shape[-1]
    )

    if model_input_channels != EXPECTED_INPUT_CHANNELS:
        raise RuntimeError(
            "Step 79 model does not have the expected "
            f"{EXPECTED_INPUT_CHANNELS} input channels."
        )

    if model_output_classes != EXPECTED_OUTPUT_CLASSES:
        raise RuntimeError(
            "Step 79 model does not have the expected "
            f"{EXPECTED_OUTPUT_CLASSES} output classes."
        )

    print()
    print(
        "PASS: Step 79 architecture is "
        "11-channel / 16-class."
    )

    # ---------------------------------------------------------------
    # Select deterministic TRAIN + VALIDATION prediction patches.
    # ---------------------------------------------------------------

    print_header(
        "9. DETERMINISTIC TRAIN + VALIDATION "
        "PREDICTION DIAGNOSIS"
    )

    prediction_candidates = all_eval_df.copy()

    # Deterministic selection:
    # evenly spaced rows rather than random behavior.
    if len(prediction_candidates) > MAX_PREDICTION_PATCHES:

        selected_indices = np.linspace(
            0,
            len(prediction_candidates) - 1,
            MAX_PREDICTION_PATCHES,
            dtype=int,
        )

        prediction_df = (
            prediction_candidates
            .iloc[selected_indices]
            .copy()
        )

    else:
        prediction_df = prediction_candidates

    print(
        f"Prediction patches selected: "
        f"{len(prediction_df)}"
    )

    print(
        "Only TRAIN + VALIDATION patches are used."
    )

    # ---------------------------------------------------------------
    # Re-open archive for prediction.
    # ---------------------------------------------------------------

    zf = zipfile.ZipFile(
        MARIDA_ZIP_PATH,
        "r",
    )

    archive_lookup = build_zip_lookup(zf)

    prediction_confusion = np.zeros(
        (
            EXPECTED_OUTPUT_CLASSES,
            EXPECTED_OUTPUT_CLASSES,
        ),
        dtype=np.int64,
    )

    predicted_class_pixel_counts = Counter()
    actual_class_pixel_counts = Counter()

    predicted_dense_pixels = 0
    predicted_sparse_pixels = 0

    prediction_valid_count = 0
    prediction_invalid = []

    prediction_input_ranges = []

    for index, row in prediction_df.iterrows():

        split = row["_step81_split"]

        image_reference = row[image_col]
        mask_reference = row[mask_col]

        image_member = resolve_member(
            image_reference,
            archive_lookup,
        )

        mask_member = resolve_member(
            mask_reference,
            archive_lookup,
        )

        if image_member is None or mask_member is None:

            prediction_invalid.append(
                {
                    "manifest_index": int(index),
                    "split": split,
                    "reason": "archive_member_not_found",
                }
            )

            continue

        try:

            image_raw = decode_zip_member(
                zf,
                image_member,
            )

            mask_raw = decode_zip_member(
                zf,
                mask_member,
            )

            image = prepare_image(
                image_raw
            )

            mask = convert_mask_to_integer(
                mask_raw
            )

        except Exception as exc:

            prediction_invalid.append(
                {
                    "manifest_index": int(index),
                    "split": split,
                    "reason": str(exc),
                }
            )

            continue

        if image.shape[:2] != mask.shape[:2]:

            prediction_invalid.append(
                {
                    "manifest_index": int(index),
                    "split": split,
                    "reason": "image_mask_shape_mismatch",
                    "image_shape": list(
                        image.shape
                    ),
                    "mask_shape": list(
                        mask.shape
                    ),
                }
            )

            continue

        if image.shape[-1] != EXPECTED_INPUT_CHANNELS:

            prediction_invalid.append(
                {
                    "manifest_index": int(index),
                    "split": split,
                    "reason": "wrong_channel_count",
                    "image_shape": list(
                        image.shape
                    ),
                }
            )

            continue

        # -----------------------------------------------------------
        # Record raw input finite/range information.
        # -----------------------------------------------------------

        finite_mask = np.isfinite(image)

        if not np.all(finite_mask):

            prediction_invalid.append(
                {
                    "manifest_index": int(index),
                    "split": split,
                    "reason": "non_finite_image_values",
                }
            )

            continue

        prediction_input_ranges.append(
            {
                "split": split,
                "min": float(np.min(image)),
                "max": float(np.max(image)),
                "mean": float(np.mean(image)),
                "std": float(np.std(image)),
            }
        )

        # -----------------------------------------------------------
        # Predict.
        # -----------------------------------------------------------

        prediction = model.predict(
            image[None, ...],
            verbose=0,
        )

        if isinstance(prediction, (list, tuple)):
            prediction = prediction[0]

        prediction = np.asarray(
            prediction
        )

        if prediction.ndim != 4:
            raise RuntimeError(
                "Unexpected model prediction shape: "
                f"{prediction.shape}"
            )

        probabilities = prediction[0]

        predicted_mask = np.argmax(
            probabilities,
            axis=-1,
        ).astype(np.int64)

        # -----------------------------------------------------------
        # Check shape.
        # -----------------------------------------------------------

        if predicted_mask.shape != mask.shape:

            prediction_invalid.append(
                {
                    "manifest_index": int(index),
                    "split": split,
                    "reason": "prediction_mask_shape_mismatch",
                    "actual_shape": list(
                        mask.shape
                    ),
                    "predicted_shape": list(
                        predicted_mask.shape
                    ),
                }
            )

            continue

        # -----------------------------------------------------------
        # Update counts.
        # -----------------------------------------------------------

        actual_flat = mask.ravel()
        predicted_flat = predicted_mask.ravel()

        valid_label_range = (
            (actual_flat >= 0)
            & (
                actual_flat
                < EXPECTED_OUTPUT_CLASSES
            )
        )

        if not np.all(valid_label_range):

            prediction_invalid.append(
                {
                    "manifest_index": int(index),
                    "split": split,
                    "reason": "unexpected_mask_class_id",
                }
            )

            continue

        for actual_class, predicted_class in zip(
            actual_flat,
            predicted_flat,
        ):
            prediction_confusion[
                actual_class,
                predicted_class,
            ] += 1

        actual_unique, actual_counts = np.unique(
            actual_flat,
            return_counts=True,
        )

        for cls, count in zip(
            actual_unique,
            actual_counts,
        ):
            actual_class_pixel_counts[
                int(cls)
            ] += int(count)

        predicted_unique, predicted_counts = np.unique(
            predicted_flat,
            return_counts=True,
        )

        for cls, count in zip(
            predicted_unique,
            predicted_counts,
        ):
            predicted_class_pixel_counts[
                int(cls)
            ] += int(count)

        predicted_dense_pixels += int(
            np.sum(
                predicted_flat
                == DENSE_SARGASSUM_CLASS
            )
        )

        predicted_sparse_pixels += int(
            np.sum(
                predicted_flat
                == SPARSE_SARGASSUM_CLASS
            )
        )

        prediction_valid_count += 1

    zf.close()

    print()
    print(
        f"Prediction patches evaluated: "
        f"{prediction_valid_count}"
    )

    print(
        f"Prediction patches excluded : "
        f"{len(prediction_invalid)}"
    )

    # ---------------------------------------------------------------
    # Prediction distribution.
    # ---------------------------------------------------------------

    print_header(
        "10. MODEL PREDICTION DISTRIBUTION"
    )

    predicted_distribution = {}

    for cls in range(EXPECTED_OUTPUT_CLASSES):

        count = predicted_class_pixel_counts.get(
            cls,
            0,
        )

        predicted_distribution[str(cls)] = int(
            count
        )

        print(
            f"Class {cls:2d}: "
            f"{count:,} predicted pixels"
        )

    total_predicted_pixels = sum(
        predicted_class_pixel_counts.values()
    )

    class0_predictions = predicted_class_pixel_counts.get(
        0,
        0,
    )

    class0_prediction_fraction = (
        class0_predictions
        / total_predicted_pixels
        if total_predicted_pixels > 0
        else 0.0
    )

    # ---------------------------------------------------------------
    # Prediction metrics.
    # ---------------------------------------------------------------

    print_header(
        "11. TRAIN + VALIDATION DIAGNOSTIC METRICS"
    )

    if prediction_valid_count > 0:

        diagnostic_metrics = calculate_metrics_from_counts(
            prediction_confusion
        )

        print(
            f"Macro precision: "
            f"{diagnostic_metrics['macro_precision']:.6f}"
        )

        print(
            f"Macro recall   : "
            f"{diagnostic_metrics['macro_recall']:.6f}"
        )

        print(
            f"Macro F1       : "
            f"{diagnostic_metrics['macro_f1']:.6f}"
        )

        print(
            f"Macro IoU      : "
            f"{diagnostic_metrics['macro_iou']:.6f}"
        )

    else:

        diagnostic_metrics = {
            "macro_precision": None,
            "macro_recall": None,
            "macro_f1": None,
            "macro_iou": None,
            "per_class_precision": [],
            "per_class_recall": [],
            "per_class_f1": [],
            "per_class_iou": [],
        }

    # ---------------------------------------------------------------
    # Sargassum-specific prediction metrics.
    # ---------------------------------------------------------------

    print_header(
        "12. SARGASSUM-SPECIFIC COLLAPSE DIAGNOSIS"
    )

    per_class_precision = (
        diagnostic_metrics["per_class_precision"]
    )

    per_class_recall = (
        diagnostic_metrics["per_class_recall"]
    )

    per_class_f1 = (
        diagnostic_metrics["per_class_f1"]
    )

    per_class_iou = (
        diagnostic_metrics["per_class_iou"]
    )

    def get_metric(values, cls):
        if len(values) > cls:
            return float(values[cls])
        return 0.0

    dense_metrics = {
        "support_pixels": int(
            actual_class_pixel_counts.get(
                DENSE_SARGASSUM_CLASS,
                0,
            )
        ),
        "predicted_pixels": int(
            predicted_class_pixel_counts.get(
                DENSE_SARGASSUM_CLASS,
                0,
            )
        ),
        "precision": get_metric(
            per_class_precision,
            DENSE_SARGASSUM_CLASS,
        ),
        "recall": get_metric(
            per_class_recall,
            DENSE_SARGASSUM_CLASS,
        ),
        "f1": get_metric(
            per_class_f1,
            DENSE_SARGASSUM_CLASS,
        ),
        "iou": get_metric(
            per_class_iou,
            DENSE_SARGASSUM_CLASS,
        ),
    }

    sparse_metrics = {
        "support_pixels": int(
            actual_class_pixel_counts.get(
                SPARSE_SARGASSUM_CLASS,
                0,
            )
        ),
        "predicted_pixels": int(
            predicted_class_pixel_counts.get(
                SPARSE_SARGASSUM_CLASS,
                0,
            )
        ),
        "precision": get_metric(
            per_class_precision,
            SPARSE_SARGASSUM_CLASS,
        ),
        "recall": get_metric(
            per_class_recall,
            SPARSE_SARGASSUM_CLASS,
        ),
        "f1": get_metric(
            per_class_f1,
            SPARSE_SARGASSUM_CLASS,
        ),
        "iou": get_metric(
            per_class_iou,
            SPARSE_SARGASSUM_CLASS,
        ),
    }

    print()
    print("Class 2 — Dense Sargassum")
    print(
        f"  Actual pixels    : "
        f"{dense_metrics['support_pixels']:,}"
    )
    print(
        f"  Predicted pixels : "
        f"{dense_metrics['predicted_pixels']:,}"
    )
    print(
        f"  Precision        : "
        f"{dense_metrics['precision']:.6f}"
    )
    print(
        f"  Recall           : "
        f"{dense_metrics['recall']:.6f}"
    )
    print(
        f"  F1               : "
        f"{dense_metrics['f1']:.6f}"
    )
    print(
        f"  IoU              : "
        f"{dense_metrics['iou']:.6f}"
    )

    print()
    print("Class 3 — Sparse Sargassum")
    print(
        f"  Actual pixels    : "
        f"{sparse_metrics['support_pixels']:,}"
    )
    print(
        f"  Predicted pixels : "
        f"{sparse_metrics['predicted_pixels']:,}"
    )
    print(
        f"  Precision        : "
        f"{sparse_metrics['precision']:.6f}"
    )
    print(
        f"  Recall           : "
        f"{sparse_metrics['recall']:.6f}"
    )
    print(
        f"  F1               : "
        f"{sparse_metrics['f1']:.6f}"
    )
    print(
        f"  IoU              : "
        f"{sparse_metrics['iou']:.6f}"
    )

    # ---------------------------------------------------------------
    # Determine likely diagnosis.
    # ---------------------------------------------------------------

    print_header(
        "13. STEP 81 DIAGNOSIS"
    )

    findings = []

    # Label presence.
    if dense_train_pixels == 0:
        findings.append(
            "TRAIN_CLASS_2_ABSENT"
        )

    if sparse_train_pixels == 0:
        findings.append(
            "TRAIN_CLASS_3_ABSENT"
        )

    if dense_train_pixels > 0:
        findings.append(
            "TRAIN_CLASS_2_PRESENT"
        )

    if sparse_train_pixels > 0:
        findings.append(
            "TRAIN_CLASS_3_PRESENT"
        )

    # Prediction collapse.
    if (
        total_predicted_pixels > 0
        and class0_prediction_fraction >= 0.99
    ):
        findings.append(
            "PREDICTION_COLLAPSE_TO_CLASS_0"
        )

    if predicted_dense_pixels == 0:
        findings.append(
            "MODEL_NEVER_PREDICTED_CLASS_2"
        )

    if predicted_sparse_pixels == 0:
        findings.append(
            "MODEL_NEVER_PREDICTED_CLASS_3"
        )

    # Invalid patches.
    if invalid_train:
        findings.append(
            "INVALID_TRAIN_PATCHES_PRESENT"
        )

    if invalid_validation:
        findings.append(
            "INVALID_VALIDATION_PATCHES_PRESENT"
        )

    if prediction_invalid:
        findings.append(
            "INVALID_PREDICTION_PATCHES_PRESENT"
        )

    # Unexpected classes.
    if unexpected_classes:
        findings.append(
            "UNEXPECTED_CLASS_IDS_PRESENT"
        )

    # Training-weight evidence.
    if not (
        detected_training_terms.get(
            "class_weight",
            False,
        )
        or detected_training_terms.get(
            "class_weights",
            False,
        )
        or detected_training_terms.get(
            "focal",
            False,
        )
        or detected_training_terms.get(
            "dice",
            False,
        )
    ):
        findings.append(
            "NO_CLEAR_CLASS_IMBALANCE_LOSS_EVIDENCE"
        )

    if (
        dense_train_pixels > 0
        and sparse_train_pixels > 0
        and predicted_dense_pixels == 0
        and predicted_sparse_pixels == 0
    ):
        primary_diagnosis = (
            "MODEL_CLASS_COLLAPSE_DESPITE_SARGASSUM_LABEL_PRESENCE"
        )

    elif (
        dense_train_pixels == 0
        or sparse_train_pixels == 0
    ):
        primary_diagnosis = (
            "TRAINING_LABEL_AVAILABILITY_PROBLEM"
        )

    elif invalid_train:
        primary_diagnosis = (
            "TRAINING_INPUT_VALIDITY_PROBLEM"
        )

    else:
        primary_diagnosis = (
            "FURTHER_TRAINING_PIPELINE_DIAGNOSIS_REQUIRED"
        )

    print()
    print(
        f"PRIMARY DIAGNOSIS:\n"
        f"  {primary_diagnosis}"
    )

    print()
    print("FINDINGS:")

    for finding in findings:
        print(f"  - {finding}")

    # ---------------------------------------------------------------
    # Important interpretation.
    # ---------------------------------------------------------------

    if (
        dense_train_pixels > 0
        and sparse_train_pixels > 0
        and predicted_dense_pixels == 0
        and predicted_sparse_pixels == 0
    ):
        interpretation = (
            "Classes 2 and 3 exist in the real TRAIN labels, "
            "but the Step 79 model does not predict them in "
            "the deterministic TRAIN/VALIDATION diagnostic sample. "
            "This is consistent with a model-side class collapse "
            "rather than simply an absence of Sargassum labels."
        )

    elif (
        dense_train_pixels == 0
        or sparse_train_pixels == 0
    ):
        interpretation = (
            "At least one Sargassum class is absent from the "
            "real TRAIN masks inspected by Step 81. "
            "Training cannot learn a class that is not represented."
        )

    else:
        interpretation = (
            "Step 81 did not establish a single definitive cause. "
            "The saved diagnostic contains the measurements required "
            "for the next correction step."
        )

    print()
    print("INTERPRETATION:")
    print(f"  {interpretation}")

    # ---------------------------------------------------------------
    # Build single output JSON.
    # ---------------------------------------------------------------

    print_header(
        "14. SAVING STEP 81 DIAGNOSIS"
    )

    result = {
        "step": 81,
        "name": "MARIDA Sargassum Class Collapse Diagnosis",
        "status": "COMPLETED",
        "scientific_safety_mode": True,

        "rules": {
            "training_performed": False,
            "model_weights_changed": False,
            "marida_modified": False,
            "labels_created": False,
            "synthetic_values_created": False,
            "imputation_performed": False,
            "interpolation_performed": False,
            "test_split_used": False,
        },

        "inputs": {
            "manifest": str(MANIFEST_PATH),
            "marida_zip": str(MARIDA_ZIP_PATH),
            "step79_model": str(MODEL_PATH),
            "step79_model_sha256": model_hash,
            "step79_training_summary": str(
                TRAINING_SUMMARY_PATH
            ),
        },

        "manifest": {
            "rows": int(len(manifest)),
            "split_column": str(split_col),
            "image_column": str(image_col),
            "mask_column": str(mask_col),
            "patch_id_column": (
                str(patch_col)
                if patch_col is not None
                else None
            ),
            "split_distribution": {
                str(k): int(v)
                for k, v in split_distribution.items()
            },
            "train_patches": int(len(train_df)),
            "validation_patches": int(
                len(validation_df)
            ),
            "test_patches": int(len(test_df)),
            "train_validation_overlap": int(
                len(overlap_train_val)
            ),
            "train_test_overlap": int(
                len(overlap_train_test)
            ),
            "validation_test_overlap": int(
                len(overlap_val_test)
            ),
        },

        "training_summary_evidence": {
            "detected_terms": detected_training_terms,
        },

        "label_diagnosis": {
            "valid_train_patches": int(
                total_valid_train_patches
            ),
            "invalid_train_patches": int(
                len(invalid_train)
            ),
            "valid_validation_patches": int(
                total_valid_validation_patches
            ),
            "invalid_validation_patches": int(
                len(invalid_validation)
            ),

            "train_class_2_dense_pixels": int(
                dense_train_pixels
            ),
            "train_class_3_sparse_pixels": int(
                sparse_train_pixels
            ),
            "train_combined_sargassum_pixels": int(
                sargassum_train_pixels
            ),

            "validation_class_2_dense_pixels": int(
                dense_validation_pixels
            ),
            "validation_class_3_sparse_pixels": int(
                sparse_validation_pixels
            ),
            "validation_combined_sargassum_pixels": int(
                sargassum_validation_pixels
            ),

            "train_class_2_patch_presence": int(
                train_patch_presence.get(
                    DENSE_SARGASSUM_CLASS,
                    0,
                )
            ),

            "train_class_3_patch_presence": int(
                train_patch_presence.get(
                    SPARSE_SARGASSUM_CLASS,
                    0,
                )
            ),

            "validation_class_2_patch_presence": int(
                validation_patch_presence.get(
                    DENSE_SARGASSUM_CLASS,
                    0,
                )
            ),

            "validation_class_3_patch_presence": int(
                validation_patch_presence.get(
                    SPARSE_SARGASSUM_CLASS,
                    0,
                )
            ),

            "class_distribution": class_distribution,

            "unexpected_class_ids": [
                int(x)
                for x in unexpected_classes
            ],
        },

        "model": {
            "input_shape": json_safe(
                model.input_shape
            ),
            "output_shape": json_safe(
                model.output_shape
            ),
            "input_channels": int(
                model_input_channels
            ),
            "output_classes": int(
                model_output_classes
            ),
        },

        "prediction_diagnosis": {
            "selection_method": (
                "deterministic evenly-spaced "
                "TRAIN + VALIDATION sample"
            ),
            "maximum_prediction_patches": int(
                MAX_PREDICTION_PATCHES
            ),
            "selected_patches": int(
                len(prediction_df)
            ),
            "evaluated_patches": int(
                prediction_valid_count
            ),
            "excluded_patches": int(
                len(prediction_invalid)
            ),

            "predicted_class_pixel_counts": (
                predicted_distribution
            ),

            "class_0_prediction_fraction": float(
                class0_prediction_fraction
            ),

            "predicted_dense_sargassum_pixels": int(
                predicted_dense_pixels
            ),

            "predicted_sparse_sargassum_pixels": int(
                predicted_sparse_pixels
            ),

            "metrics": diagnostic_metrics,

            "dense_sargassum": dense_metrics,
            "sparse_sargassum": sparse_metrics,
        },

        "input_range_diagnosis": {
            "sample_count": int(
                len(prediction_input_ranges)
            ),
            "samples": prediction_input_ranges,
        },

        "primary_diagnosis": primary_diagnosis,
        "findings": findings,
        "interpretation": interpretation,

        "invalid_train_patches": invalid_train,
        "invalid_validation_patches": invalid_validation,
        "invalid_prediction_patches": prediction_invalid,

        "output": {
            "single_output_file": str(
                OUTPUT_PATH
            ),
            "extra_files_created": False,
            "output_overwritten_on_rerun": True,
        },
    }

    result = json_safe(result)

    # IMPORTANT:
    # Write exactly ONE Step 81 result file.
    # "w" overwrites the existing file.
    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"PASS: Step 81 diagnosis saved:"
    )

    print(
        f"  {OUTPUT_PATH}"
    )

    print()
    print("=" * 70)
    print("STEP 81 COMPLETED")
    print("=" * 70)

    print()
    print("FINAL DIAGNOSIS:")
    print(f"  {primary_diagnosis}")

    print()
    print("SARGASSUM:")
    print(
        f"  Class 2 predicted pixels: "
        f"{predicted_dense_pixels:,}"
    )
    print(
        f"  Class 3 predicted pixels: "
        f"{predicted_sparse_pixels:,}"
    )

    print()
    print("IMPORTANT:")
    print(
        "  Step 81 is diagnostic only."
    )
    print(
        "  No model training was performed."
    )
    print(
        "  No TEST data was used."
    )
    print(
        "  No additional Step 81 files were created."
    )

    return 0


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    try:
        sys.exit(main())

    except KeyboardInterrupt:
        print()
        print("Step 81 interrupted by user.")
        sys.exit(1)

    except Exception as exc:
        print()
        print("=" * 70)
        print("STEP 81 FAILED")
        print("=" * 70)
        print()
        print(type(exc).__name__ + ":")
        print(str(exc))
        print()
        sys.exit(1)