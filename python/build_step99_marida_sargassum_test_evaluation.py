"""
======================================================================
SARGAWATCH STEP 99
MARIDA SARGASSUM OFFICIAL TEST EVALUATION
======================================================================

PURPOSE
-------
Evaluate the Step 98 Sargassum segmentation model on the OFFICIAL
MARIDA TEST split.

SCIENTIFIC SAFETY MODE
----------------------
READ-ONLY evaluation

NO retraining
NO synthetic values
NO synthetic labels
NO imputation
NO interpolation
NO spatial averaging
NO temporal interpolation
NO environmental values created
NO MARIDA modification
NO test normalization calculation
NO test-data leakage

IMPORTANT
---------
Normalization MUST come from Step 98 TRAIN-ONLY statistics.

This script NEVER calculates normalization statistics from TEST data.

MARIDA split IDs do not contain "S2_".

Example split ID:
    12-12-20_16PCC_0

Actual image filename:
    S2_12-12-20_16PCC_0.tif

Actual label filename:
    S2_12-12-20_16PCC_0_cl.tif

Expected Step 98 normalization:
    channel_min
    channel_max
======================================================================
"""

# =====================================================================
# 0. ENVIRONMENT SETTINGS
# =====================================================================

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

# =====================================================================
# IMPORTS
# =====================================================================

from pathlib import Path
import json
import csv
import sys
import traceback

import numpy as np


# =====================================================================
# BASE DIRECTORIES
# =====================================================================

BASE_DIR = Path(__file__).resolve().parent

MARIDA_DIR = (
    BASE_DIR
    / "datasets"
    / "satellite_sargassum"
    / "MARIDA"
)

STEP98_DIR = (
    BASE_DIR
    / "processed_data"
    / "step98_marida_sargassum_retraining"
)

MODEL_PATH = (
    STEP98_DIR
    / "step98_marida_sargassum_model.keras"
)

NORMALIZATION_PATH = (
    STEP98_DIR
    / "step98_train_normalization.json"
)

OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "step99_marida_sargassum_test_evaluation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================================================
# MARIDA / MODEL CONSTANTS
# =====================================================================

IMAGE_SIZE = 256
INPUT_CHANNELS = 11
NUM_CLASSES = 16

SARGASSUM_CLASSES = (2, 3)

EXPECTED_TEST_COUNT = 359


# =====================================================================
# OUTPUT FILES
# =====================================================================

PATCH_METRICS_CSV = (
    OUTPUT_DIR
    / "step99_test_patch_metrics.csv"
)

CONFUSION_MATRIX_CSV = (
    OUTPUT_DIR
    / "step99_confusion_matrix.csv"
)

CLASS_DISTRIBUTION_JSON = (
    OUTPUT_DIR
    / "step99_test_class_distribution.json"
)

EVALUATION_REPORT_JSON = (
    OUTPUT_DIR
    / "step99_test_evaluation_report.json"
)

MISSING_TEST_IDS_TXT = (
    OUTPUT_DIR
    / "step99_missing_test_ids.txt"
)

INVALID_TEST_PATCHES_TXT = (
    OUTPUT_DIR
    / "step99_invalid_test_patches.txt"
)


# =====================================================================
# UTILITY PRINT
# =====================================================================

def banner(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


# =====================================================================
# SAFE FLOAT
# =====================================================================

def safe_float(value):
    try:
        value = float(value)

        if not np.isfinite(value):
            return None

        return value

    except Exception:
        return None


# =====================================================================
# STEP 1
# CHECK MARIDA DIRECTORY
# =====================================================================

def check_marida_directory():

    banner("1. CHECKING REQUIRED FILES")

    if not MARIDA_DIR.exists():

        raise FileNotFoundError(
            f"\nMARIDA directory not found:\n"
            f"  {MARIDA_DIR}"
        )

    if not MARIDA_DIR.is_dir():

        raise NotADirectoryError(
            f"\nMARIDA path is not a directory:\n"
            f"  {MARIDA_DIR}"
        )

    print("PASS: MARIDA directory found:")
    print(f"  {MARIDA_DIR}")

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"\nStep 98 model not found:\n"
            f"  {MODEL_PATH}"
        )

    print()
    print("PASS: Step 98 model found:")
    print(f"  {MODEL_PATH}")


# =====================================================================
# STEP 2
# LOCATE OFFICIAL TEST SPLIT
# =====================================================================

def locate_test_split():

    banner("2. LOCATING OFFICIAL MARIDA TEST SPLIT")

    candidates = []

    direct_path = MARIDA_DIR / "splits" / "test_X.txt"

    if direct_path.exists():
        candidates.append(direct_path)

    root_path = MARIDA_DIR / "test_X.txt"

    if root_path.exists():
        candidates.append(root_path)

    if not candidates:

        recursive_matches = list(
            MARIDA_DIR.rglob("test_X.txt")
        )

        candidates.extend(recursive_matches)

    if not candidates:

        raise FileNotFoundError(
            "\nOfficial MARIDA test split not found.\n"
            f"Searched under:\n"
            f"  {MARIDA_DIR}\n"
            "\nExpected file:\n"
            "  test_X.txt"
        )

    # Remove duplicates while preserving order.
    unique_candidates = []

    for path in candidates:

        if path not in unique_candidates:
            unique_candidates.append(path)

    if len(unique_candidates) > 1:

        print(
            "WARNING: Multiple test_X.txt files found."
        )

        for path in unique_candidates:
            print(f"  {path}")

        # Prefer the standard splits location.
        standard = [
            p
            for p in unique_candidates
            if p.parent.name.lower() == "splits"
        ]

        if standard:
            test_split_path = standard[0]
        else:
            test_split_path = unique_candidates[0]

    else:

        test_split_path = unique_candidates[0]

    print("PASS: Official MARIDA test split found:")
    print(f"  {test_split_path}")

    return test_split_path


# =====================================================================
# READ TEST IDS
# =====================================================================

def read_test_ids(test_split_path):

    test_ids = []

    with open(
        test_split_path,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            patch_id = line.strip()

            if not patch_id:
                continue

            test_ids.append(patch_id)

    # Remove accidental duplicate IDs while preserving order.
    unique_ids = []

    seen = set()

    for patch_id in test_ids:

        if patch_id not in seen:

            unique_ids.append(patch_id)
            seen.add(patch_id)

    test_ids = unique_ids

    print()
    print(
        f"Official TEST IDs found: {len(test_ids)}"
    )

    if len(test_ids) != EXPECTED_TEST_COUNT:

        print(
            "WARNING:"
        )

        print(
            f"Expected official TEST count: "
            f"{EXPECTED_TEST_COUNT}"
        )

        print(
            f"Actual TEST count: {len(test_ids)}"
        )

    return test_ids


# =====================================================================
# STEP 3
# BUILD MARIDA PATCH INDEX
# =====================================================================

def build_patch_index():

    banner("3. BUILDING MARIDA PATCH INDEX")

    try:
        import rasterio
    except ImportError:

        raise ImportError(
            "\nrasterio is required for Step 99.\n"
            "Install it in the sargawatch environment."
        )

    patch_index = {}

    directories = 0

    tif_count = 0

    for scene_dir in sorted(
        MARIDA_DIR.rglob("*")
    ):

        if not scene_dir.is_dir():
            continue

        directories += 1

        for image_path in sorted(
            scene_dir.glob("*.tif")
        ):

            name = image_path.name

            # ---------------------------------------------------------
            # Only original image patches.
            #
            # Exclude:
            #   *_cl.tif
            #   *_conf.tif
            # ---------------------------------------------------------

            if name.endswith("_cl.tif"):
                continue

            if name.endswith("_conf.tif"):
                continue

            if not name.lower().endswith(".tif"):
                continue

            tif_count += 1

            raw_stem = image_path.stem

            # ---------------------------------------------------------
            # MARIDA actual filename:
            #
            # S2_7-3-20_18QYG_11.tif
            #
            # Official split ID:
            #
            # 7-3-20_18QYG_11
            #
            # Therefore remove ONLY S2_ for matching.
            # ---------------------------------------------------------

            if raw_stem.startswith("S2_"):

                patch_id = raw_stem[3:]

            else:

                patch_id = raw_stem

            label_path = (
                scene_dir
                / f"{raw_stem}_cl.tif"
            )

            conf_path = (
                scene_dir
                / f"{raw_stem}_conf.tif"
            )

            if not label_path.exists():

                # Image without corresponding label.
                continue

            if patch_id in patch_index:

                # Keep first valid occurrence.
                continue

            patch_index[patch_id] = {
                "patch_id": patch_id,
                "raw_stem": raw_stem,
                "image_path": image_path,
                "label_path": label_path,
                "confidence_path": (
                    conf_path
                    if conf_path.exists()
                    else None
                ),
                "scene_dir": scene_dir,
            }

    print(
        f"Directories inspected: {directories}"
    )

    print(
        f"Image TIFF files inspected: {tif_count}"
    )

    print(
        f"Indexed MARIDA image/label patches: "
        f"{len(patch_index)}"
    )

    if not patch_index:

        raise RuntimeError(
            "\nNo MARIDA image/label patches were indexed."
        )

    return patch_index


# =====================================================================
# STEP 4
# RESOLVE TEST PATCHES
# =====================================================================

def resolve_test_patches(
    test_ids,
    patch_index
):

    banner("4. RESOLVING OFFICIAL TEST PATCHES")

    resolved = []

    missing = []

    for patch_id in test_ids:

        record = patch_index.get(
            patch_id
        )

        if record is None:

            missing.append(patch_id)

        else:

            resolved.append(record)

    print(
        f"IDs in official TEST split: "
        f"{len(test_ids)}"
    )

    print(
        f"Resolved TEST patches:       "
        f"{len(resolved)}"
    )

    print(
        f"Missing TEST patches:        "
        f"{len(missing)}"
    )

    if missing:

        with open(
            MISSING_TEST_IDS_TXT,
            "w",
            encoding="utf-8"
        ) as f:

            for patch_id in missing:
                f.write(
                    patch_id + "\n"
                )

        print()
        print(
            "WARNING: Missing TEST IDs written to:"
        )
        print(
            f"  {MISSING_TEST_IDS_TXT}"
        )

    else:

        if MISSING_TEST_IDS_TXT.exists():
            MISSING_TEST_IDS_TXT.unlink()

    return resolved, missing


# =====================================================================
# STEP 5
# LOCATE TRAIN-ONLY NORMALIZATION
# =====================================================================

def locate_normalization():

    banner(
        "5. LOCATING STEP 98 TRAIN-ONLY NORMALIZATION"
    )

    candidates = []

    # ---------------------------------------------------------
    # Preferred exact Step 98 output.
    # ---------------------------------------------------------

    if NORMALIZATION_PATH.exists():

        candidates.append(
            NORMALIZATION_PATH
        )

    # ---------------------------------------------------------
    # Fallback known names.
    # ---------------------------------------------------------

    fallback_names = [
        "step98_train_normalization.json",
        "train_normalization.json",
        "normalization_stats.json",
        "step98_normalization_stats.json",
    ]

    for name in fallback_names:

        path = STEP98_DIR / name

        if path.exists() and path not in candidates:

            candidates.append(path)

    # ---------------------------------------------------------
    # Recursive search only inside Step 98 output.
    # ---------------------------------------------------------

    if not candidates:

        for name in fallback_names:

            for path in STEP98_DIR.rglob(name):

                if path not in candidates:

                    candidates.append(path)

    if not candidates:

        raise FileNotFoundError(
            "\nStep 98 TRAIN-only normalization JSON "
            "was not found.\n\n"
            "Step 99 will NOT calculate normalization "
            "from TEST data.\n\n"
            "Expected location:\n"
            f"  {NORMALIZATION_PATH}"
        )

    normalization_path = candidates[0]

    print(
        "PASS: TRAIN-only normalization found:"
    )

    print(
        f"  {normalization_path}"
    )

    return normalization_path


# =====================================================================
# STEP 5.1
# EXTRACT TRAIN MIN/MAX
# =====================================================================

def extract_min_max(data):

    """
    Read the actual Step 98 normalization format.

    Preferred keys:

        channel_min
        channel_max

    Fallback keys are supported only for compatibility.
    """

    # ---------------------------------------------------------
    # ACTUAL STEP 98 FORMAT
    # ---------------------------------------------------------

    if (
        "channel_min" in data
        and
        "channel_max" in data
    ):

        train_min = data[
            "channel_min"
        ]

        train_max = data[
            "channel_max"
        ]

        source_format = (
            "channel_min/channel_max"
        )

    # ---------------------------------------------------------
    # COMPATIBILITY FORMAT
    # ---------------------------------------------------------

    elif (
        "min" in data
        and
        "max" in data
    ):

        train_min = data["min"]
        train_max = data["max"]

        source_format = "min/max"

    # ---------------------------------------------------------
    # COMPATIBILITY FORMAT
    # ---------------------------------------------------------

    elif (
        "train_min" in data
        and
        "train_max" in data
    ):

        train_min = data["train_min"]
        train_max = data["train_max"]

        source_format = (
            "train_min/train_max"
        )

    else:

        raise ValueError(
            "\nNormalization file does not contain "
            "recognized TRAIN min/max arrays.\n\n"
            f"Available keys:\n"
            f"  {list(data.keys())}"
        )

    train_min = np.asarray(
        train_min,
        dtype=np.float32
    )

    train_max = np.asarray(
        train_max,
        dtype=np.float32
    )

    if train_min.ndim != 1:

        raise ValueError(
            "\nTRAIN channel_min must be a 1-D array."
        )

    if train_max.ndim != 1:

        raise ValueError(
            "\nTRAIN channel_max must be a 1-D array."
        )

    if train_min.shape != train_max.shape:

        raise ValueError(
            "\nTRAIN min/max shape mismatch.\n"
            f"channel_min shape: {train_min.shape}\n"
            f"channel_max shape: {train_max.shape}"
        )

    if len(train_min) != INPUT_CHANNELS:

        raise ValueError(
            "\nTRAIN normalization channel count mismatch.\n"
            f"Expected: {INPUT_CHANNELS}\n"
            f"Found: {len(train_min)}"
        )

    if not np.all(
        np.isfinite(train_min)
    ):

        raise ValueError(
            "\nTRAIN min array contains non-finite values."
        )

    if not np.all(
        np.isfinite(train_max)
    ):

        raise ValueError(
            "\nTRAIN max array contains non-finite values."
        )

    if np.any(
        train_max < train_min
    ):

        raise ValueError(
            "\nTRAIN max is smaller than TRAIN min."
        )

    print()
    print(
        "PASS: TRAIN normalization format:"
    )

    print(
        f"  {source_format}"
    )

    print(
        f"PASS: TRAIN normalization has "
        f"{len(train_min)} channels."
    )

    return train_min, train_max


# =====================================================================
# LOAD NORMALIZATION
# =====================================================================

def load_train_normalization(
    normalization_path
):

    try:

        with open(
            normalization_path,
            "r",
            encoding="utf-8"
        ) as f:

            data = json.load(f)

    except Exception as e:

        raise RuntimeError(
            "\nCould not read Step 98 "
            "normalization JSON.\n"
            f"File: {normalization_path}\n"
            f"Error: {e}"
        )

    train_min, train_max = (
        extract_min_max(data)
    )

    return train_min, train_max


# =====================================================================
# NORMALIZE IMAGE
# =====================================================================

def normalize_using_train_stats(
    image,
    train_min,
    train_max
):

    """
    Apply ONLY Step 98 TRAIN min/max.

    No statistics are calculated from test data.

    Non-finite values are rejected BEFORE this function.
    """

    image = np.asarray(
        image,
        dtype=np.float32
    )

    if image.ndim != 3:

        raise ValueError(
            f"Expected 3-D image, got "
            f"{image.shape}"
        )

    if image.shape[2] != INPUT_CHANNELS:

        raise ValueError(
            f"Expected {INPUT_CHANNELS} channels, "
            f"got {image.shape[2]}"
        )

    output = np.empty_like(
        image,
        dtype=np.float32
    )

    for channel in range(
        INPUT_CHANNELS
    ):

        channel_min = train_min[
            channel
        ]

        channel_max = train_max[
            channel
        ]

        denominator = (
            channel_max
            - channel_min
        )

        # Constant training channel.
        if denominator == 0:

            # If the training range itself is constant,
            # the scientifically safe normalized value
            # is zero for that channel.
            output[:, :, channel] = 0.0

        else:

            output[:, :, channel] = (
                (
                    image[:, :, channel]
                    - channel_min
                )
                / denominator
            )

    # ---------------------------------------------------------
    # Do NOT silently repair non-finite values.
    # ---------------------------------------------------------

    if not np.all(
        np.isfinite(output)
    ):

        raise ValueError(
            "Normalization produced non-finite values."
        )

    # Match Step 98 training normalization.
    output = np.clip(
        output,
        0.0,
        1.0
    )

    return output


# =====================================================================
# STEP 6
# LOAD TENSORFLOW MODEL
# =====================================================================

def load_model():

    banner("6. LOADING STEP 98 MODEL")

    # TensorFlow imported only here.
    import tensorflow as tf

    # ---------------------------------------------------------
    # Conservative CPU configuration.
    # ---------------------------------------------------------

    try:

        tf.config.threading.set_intra_op_parallelism_threads(
            1
        )

        tf.config.threading.set_inter_op_parallelism_threads(
            1
        )

    except Exception:
        pass

    print(
        "Loading model:"
    )

    print(
        f"  {MODEL_PATH}"
    )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print()
    print(
        "PASS: Step 98 model loaded."
    )

    # ---------------------------------------------------------
    # Input validation.
    # ---------------------------------------------------------

    input_shape = (
        model.input_shape
    )

    output_shape = (
        model.output_shape
    )

    print()
    print(
        "Model input shape:"
    )

    print(
        f"  {input_shape}"
    )

    print(
        "Model output shape:"
    )

    print(
        f"  {output_shape}"
    )

    expected_input = (
        IMAGE_SIZE,
        IMAGE_SIZE,
        INPUT_CHANNELS
    )

    expected_output = (
        IMAGE_SIZE,
        IMAGE_SIZE,
        NUM_CLASSES
    )

    # ---------------------------------------------------------
    # Input shape validation.
    # ---------------------------------------------------------

    if len(input_shape) != 4:

        raise ValueError(
            "\nUnexpected model input shape:\n"
            f"  {input_shape}"
        )

    if (
        input_shape[1] != IMAGE_SIZE
        or
        input_shape[2] != IMAGE_SIZE
        or
        input_shape[3] != INPUT_CHANNELS
    ):

        raise ValueError(
            "\nStep 98 model input shape mismatch.\n"
            f"Expected spatial/channels: "
            f"{expected_input}\n"
            f"Found: {input_shape}"
        )

    # ---------------------------------------------------------
    # Output shape validation.
    # ---------------------------------------------------------

    if len(output_shape) != 4:

        raise ValueError(
            "\nUnexpected model output shape:\n"
            f"  {output_shape}"
        )

    if (
        output_shape[1] != IMAGE_SIZE
        or
        output_shape[2] != IMAGE_SIZE
        or
        output_shape[3] != NUM_CLASSES
    ):

        raise ValueError(
            "\nStep 98 model output shape mismatch.\n"
            f"Expected spatial/classes: "
            f"{expected_output}\n"
            f"Found: {output_shape}"
        )

    print()
    print(
        "PASS: Model input/output shapes verified."
    )

    return model


# =====================================================================
# RASTERIO READ
# =====================================================================

def read_patch(
    record
):

    import rasterio

    image_path = record[
        "image_path"
    ]

    label_path = record[
        "label_path"
    ]

    # ---------------------------------------------------------
    # IMAGE
    # ---------------------------------------------------------

    with rasterio.open(
        image_path
    ) as src:

        image = src.read()

    # Rasterio returns:
    #
    # (channels, height, width)
    #
    # Convert to:
    #
    # (height, width, channels)
    #

    image = np.transpose(
        image,
        (1, 2, 0)
    )

    # ---------------------------------------------------------
    # LABEL
    # ---------------------------------------------------------

    with rasterio.open(
        label_path
    ) as src:

        label = src.read(1)

    return image, label


# =====================================================================
# VALIDATE PATCH
# =====================================================================

def validate_patch(
    image,
    label,
    patch_id
):

    # ---------------------------------------------------------
    # IMAGE SHAPE
    # ---------------------------------------------------------

    expected_image_shape = (
        IMAGE_SIZE,
        IMAGE_SIZE,
        INPUT_CHANNELS
    )

    if image.shape != expected_image_shape:

        raise ValueError(
            f"Invalid image shape "
            f"{image.shape}; expected "
            f"{expected_image_shape}"
        )

    # ---------------------------------------------------------
    # LABEL SHAPE
    # ---------------------------------------------------------

    expected_label_shape = (
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    if label.shape != expected_label_shape:

        raise ValueError(
            f"Invalid label shape "
            f"{label.shape}; expected "
            f"{expected_label_shape}"
        )

    # ---------------------------------------------------------
    # NO NON-FINITE IMAGE VALUES
    #
    # NEVER replace with zero.
    # NEVER impute.
    # NEVER interpolate.
    # ---------------------------------------------------------

    if not np.all(
        np.isfinite(image)
    ):

        raise ValueError(
            "Image contains NaN/Inf values."
        )

    # ---------------------------------------------------------
    # LABEL MUST BE FINITE
    # ---------------------------------------------------------

    if not np.all(
        np.isfinite(label)
    ):

        raise ValueError(
            "Label contains NaN/Inf values."
        )

    # ---------------------------------------------------------
    # LABEL INTEGER-LIKE
    # ---------------------------------------------------------

    label_float = np.asarray(
        label,
        dtype=np.float32
    )

    if not np.all(
        np.equal(
            label_float,
            np.round(label_float)
        )
    ):

        raise ValueError(
            "Label contains non-integer values."
        )

    label_int = label_float.astype(
        np.int32
    )

    # ---------------------------------------------------------
    # LABEL RANGE
    # ---------------------------------------------------------

    min_label = int(
        label_int.min()
    )

    max_label = int(
        label_int.max()
    )

    if min_label < 0:

        raise ValueError(
            f"Label contains negative class "
            f"value {min_label}."
        )

    if max_label >= NUM_CLASSES:

        raise ValueError(
            f"Label contains class {max_label}; "
            f"expected classes 0-{NUM_CLASSES - 1}."
        )

    return (
        np.asarray(
            image,
            dtype=np.float32
        ),
        label_int
    )


# =====================================================================
# SARGASSUM MASK
# =====================================================================

def sargassum_mask(
    labels
):

    return (
        (labels == SARGASSUM_CLASSES[0])
        |
        (labels == SARGASSUM_CLASSES[1])
    )


# =====================================================================
# PATCH METRICS
# =====================================================================

def calculate_binary_metrics(
    true_mask,
    predicted_mask
):

    true_mask = np.asarray(
        true_mask,
        dtype=bool
    )

    predicted_mask = np.asarray(
        predicted_mask,
        dtype=bool
    )

    tp = int(
        np.logical_and(
            true_mask,
            predicted_mask
        ).sum()
    )

    fp = int(
        np.logical_and(
            ~true_mask,
            predicted_mask
        ).sum()
    )

    fn = int(
        np.logical_and(
            true_mask,
            ~predicted_mask
        ).sum()
    )

    tn = int(
        np.logical_and(
            ~true_mask,
            ~predicted_mask
        ).sum()
    )

    precision_denominator = (
        tp + fp
    )

    recall_denominator = (
        tp + fn
    )

    f1_denominator = (
        2 * tp
        + fp
        + fn
    )

    iou_denominator = (
        tp
        + fp
        + fn
    )

    if precision_denominator > 0:

        precision = (
            tp
            / precision_denominator
        )

    else:

        precision = 0.0

    if recall_denominator > 0:

        recall = (
            tp
            / recall_denominator
        )

    else:

        recall = 0.0

    if f1_denominator > 0:

        f1 = (
            2.0 * tp
            / f1_denominator
        )

    else:

        f1 = 0.0

    if iou_denominator > 0:

        iou = (
            tp
            / iou_denominator
        )

    else:

        iou = 0.0

    dice = f1

    total = (
        tp + fp + fn + tn
    )

    if total > 0:

        accuracy = (
            tp + tn
        ) / total

    else:

        accuracy = 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
        "dice": float(dice),
        "accuracy": float(accuracy),
    }


# =====================================================================
# STEP 7
# EVALUATE OFFICIAL TEST
# =====================================================================

def evaluate_test(
    model,
    resolved_test,
    train_min,
    train_max
):

    banner(
        "7. EVALUATING OFFICIAL MARIDA TEST SET"
    )

    # ---------------------------------------------------------
    # Confusion matrix.
    #
    # Rows = TRUE
    # Columns = PREDICTED
    # ---------------------------------------------------------

    confusion_matrix = np.zeros(
        (
            NUM_CLASSES,
            NUM_CLASSES
        ),
        dtype=np.int64
    )

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    total_pixels = 0
    correct_pixels = 0

    total_true_sargassum = 0
    total_predicted_sargassum = 0

    total_true_class_2 = 0
    total_true_class_3 = 0

    total_predicted_class_2 = 0
    total_predicted_class_3 = 0

    patch_rows = []

    invalid_records = []

    processed = 0

    # ---------------------------------------------------------
    # One patch at a time.
    # ---------------------------------------------------------

    for index, record in enumerate(
        resolved_test,
        start=1
    ):

        patch_id = record[
            "patch_id"
        ]

        print(
            f"\rEvaluating TEST patch "
            f"{index}/{len(resolved_test)}: "
            f"{patch_id}",
            end="",
            flush=True
        )

        try:

            # -------------------------------------------------
            # READ
            # -------------------------------------------------

            image, label = read_patch(
                record
            )

            # -------------------------------------------------
            # VALIDATE
            # -------------------------------------------------

            image, label = (
                validate_patch(
                    image,
                    label,
                    patch_id
                )
            )

            # -------------------------------------------------
            # TRAIN-ONLY NORMALIZATION
            # -------------------------------------------------

            normalized = (
                normalize_using_train_stats(
                    image,
                    train_min,
                    train_max
                )
            )

            # -------------------------------------------------
            # MODEL INPUT
            # -------------------------------------------------

            batch = normalized[
                np.newaxis,
                ...
            ]

            # -------------------------------------------------
            # PREDICTION
            #
            # No retraining.
            # -------------------------------------------------

            prediction = model.predict(
                batch,
                verbose=0
            )

            prediction = np.asarray(
                prediction
            )

            # -------------------------------------------------
            # Validate model prediction shape.
            # -------------------------------------------------

            expected_prediction_shape = (
                1,
                IMAGE_SIZE,
                IMAGE_SIZE,
                NUM_CLASSES
            )

            if prediction.shape != (
                expected_prediction_shape
            ):

                raise ValueError(
                    "Unexpected prediction shape: "
                    f"{prediction.shape}; "
                    f"expected "
                    f"{expected_prediction_shape}"
                )

            # -------------------------------------------------
            # Argmax class.
            # -------------------------------------------------

            predicted_labels = np.argmax(
                prediction[0],
                axis=-1
            ).astype(
                np.int32
            )

            # -------------------------------------------------
            # Prediction validation.
            # -------------------------------------------------

            if not np.all(
                np.isfinite(prediction)
            ):

                raise ValueError(
                    "Model prediction contains "
                    "NaN/Inf values."
                )

            # -------------------------------------------------
            # Pixel-level confusion matrix.
            # -------------------------------------------------

            true_flat = (
                label.ravel()
            )

            pred_flat = (
                predicted_labels.ravel()
            )

            # Fast confusion matrix accumulation.
            encoded = (
                true_flat
                * NUM_CLASSES
                + pred_flat
            )

            bincount = np.bincount(
                encoded,
                minlength=(
                    NUM_CLASSES
                    * NUM_CLASSES
                )
            )

            confusion_matrix += (
                bincount.reshape(
                    NUM_CLASSES,
                    NUM_CLASSES
                )
            )

            # -------------------------------------------------
            # Overall pixel accuracy.
            # -------------------------------------------------

            patch_correct = int(
                np.sum(
                    true_flat
                    == pred_flat
                )
            )

            patch_pixels = int(
                true_flat.size
            )

            correct_pixels += (
                patch_correct
            )

            total_pixels += (
                patch_pixels
            )

            # -------------------------------------------------
            # Sargassum binary masks.
            # -------------------------------------------------

            true_sargassum = (
                sargassum_mask(
                    label
                )
            )

            predicted_sargassum = (
                sargassum_mask(
                    predicted_labels
                )
            )

            binary_metrics = (
                calculate_binary_metrics(
                    true_sargassum,
                    predicted_sargassum
                )
            )

            total_tp += (
                binary_metrics["tp"]
            )

            total_fp += (
                binary_metrics["fp"]
            )

            total_fn += (
                binary_metrics["fn"]
            )

            total_tn += (
                binary_metrics["tn"]
            )

            # -------------------------------------------------
            # Class 2 / Class 3 counts.
            # -------------------------------------------------

            true_class_2 = int(
                np.sum(
                    label == 2
                )
            )

            true_class_3 = int(
                np.sum(
                    label == 3
                )
            )

            predicted_class_2 = int(
                np.sum(
                    predicted_labels == 2
                )
            )

            predicted_class_3 = int(
                np.sum(
                    predicted_labels == 3
                )
            )

            total_true_class_2 += (
                true_class_2
            )

            total_true_class_3 += (
                true_class_3
            )

            total_predicted_class_2 += (
                predicted_class_2
            )

            total_predicted_class_3 += (
                predicted_class_3
            )

            true_sargassum_pixels = int(
                true_sargassum.sum()
            )

            predicted_sargassum_pixels = int(
                predicted_sargassum.sum()
            )

            total_true_sargassum += (
                true_sargassum_pixels
            )

            total_predicted_sargassum += (
                predicted_sargassum_pixels
            )

            # -------------------------------------------------
            # Store patch-level metrics.
            # -------------------------------------------------

            patch_rows.append(
                {
                    "patch_id": patch_id,
                    "true_class_2": true_class_2,
                    "true_class_3": true_class_3,
                    "true_sargassum": (
                        true_sargassum_pixels
                    ),
                    "predicted_class_2": (
                        predicted_class_2
                    ),
                    "predicted_class_3": (
                        predicted_class_3
                    ),
                    "predicted_sargassum": (
                        predicted_sargassum_pixels
                    ),
                    "tp": binary_metrics["tp"],
                    "fp": binary_metrics["fp"],
                    "fn": binary_metrics["fn"],
                    "tn": binary_metrics["tn"],
                    "precision": (
                        binary_metrics["precision"]
                    ),
                    "recall": (
                        binary_metrics["recall"]
                    ),
                    "f1": (
                        binary_metrics["f1"]
                    ),
                    "iou": (
                        binary_metrics["iou"]
                    ),
                    "dice": (
                        binary_metrics["dice"]
                    ),
                    "pixel_accuracy": (
                        binary_metrics["accuracy"]
                    ),
                    "image_path": str(
                        record["image_path"]
                    ),
                    "label_path": str(
                        record["label_path"]
                    ),
                }
            )

            processed += 1

        except Exception as e:

            invalid_records.append(
                (
                    patch_id,
                    str(e)
                )
            )

    print()

    # ---------------------------------------------------------
    # INVALID TEST PATCH REPORT
    # ---------------------------------------------------------

    if invalid_records:

        with open(
            INVALID_TEST_PATCHES_TXT,
            "w",
            encoding="utf-8"
        ) as f:

            for patch_id, reason in (
                invalid_records
            ):

                f.write(
                    f"{patch_id}\t{reason}\n"
                )

        print()
        print(
            "WARNING: Invalid TEST patches:"
        )

        print(
            f"  {len(invalid_records)}"
        )

        print(
            "Written to:"
        )

        print(
            f"  {INVALID_TEST_PATCHES_TXT}"
        )

    else:

        if INVALID_TEST_PATCHES_TXT.exists():

            INVALID_TEST_PATCHES_TXT.unlink()

    return {
        "confusion_matrix": confusion_matrix,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "total_tn": total_tn,
        "total_pixels": total_pixels,
        "correct_pixels": correct_pixels,
        "total_true_sargassum": (
            total_true_sargassum
        ),
        "total_predicted_sargassum": (
            total_predicted_sargassum
        ),
        "total_true_class_2": (
            total_true_class_2
        ),
        "total_true_class_3": (
            total_true_class_3
        ),
        "total_predicted_class_2": (
            total_predicted_class_2
        ),
        "total_predicted_class_3": (
            total_predicted_class_3
        ),
        "patch_rows": patch_rows,
        "invalid_records": invalid_records,
        "processed": processed,
    }


# =====================================================================
# GLOBAL METRICS
# =====================================================================

def calculate_global_metrics(
    results
):

    tp = results[
        "total_tp"
    ]

    fp = results[
        "total_fp"
    ]

    fn = results[
        "total_fn"
    ]

    tn = results[
        "total_tn"
    ]

    precision_denominator = (
        tp + fp
    )

    recall_denominator = (
        tp + fn
    )

    f1_denominator = (
        2 * tp
        + fp
        + fn
    )

    iou_denominator = (
        tp
        + fp
        + fn
    )

    if precision_denominator > 0:

        precision = (
            tp
            / precision_denominator
        )

    else:

        precision = 0.0

    if recall_denominator > 0:

        recall = (
            tp
            / recall_denominator
        )

    else:

        recall = 0.0

    if f1_denominator > 0:

        f1 = (
            2.0 * tp
            / f1_denominator
        )

    else:

        f1 = 0.0

    if iou_denominator > 0:

        iou = (
            tp
            / iou_denominator
        )

    else:

        iou = 0.0

    dice = f1

    if results["total_pixels"] > 0:

        pixel_accuracy = (
            results["correct_pixels"]
            /
            results["total_pixels"]
        )

    else:

        pixel_accuracy = 0.0

    return {
        "true_positive": int(tp),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_negative": int(tn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
        "dice": float(dice),
        "pixel_accuracy": float(
            pixel_accuracy
        ),
    }


# =====================================================================
# SAVE PATCH METRICS
# =====================================================================

def save_patch_metrics(
    patch_rows
):

    fieldnames = [
        "patch_id",
        "true_class_2",
        "true_class_3",
        "true_sargassum",
        "predicted_class_2",
        "predicted_class_3",
        "predicted_sargassum",
        "tp",
        "fp",
        "fn",
        "tn",
        "precision",
        "recall",
        "f1",
        "iou",
        "dice",
        "pixel_accuracy",
        "image_path",
        "label_path",
    ]

    with open(
        PATCH_METRICS_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for row in patch_rows:

            writer.writerow(row)

    print()
    print(
        "PATCH METRICS SAVED:"
    )

    print(
        f"  {PATCH_METRICS_CSV}"
    )


# =====================================================================
# SAVE CONFUSION MATRIX
# =====================================================================

def save_confusion_matrix(
    confusion_matrix
):

    with open(
        CONFUSION_MATRIX_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        header = [
            "true\\pred"
        ]

        header.extend(
            [
                str(i)
                for i in range(
                    NUM_CLASSES
                )
            ]
        )

        writer.writerow(header)

        for true_class in range(
            NUM_CLASSES
        ):

            row = [
                str(true_class)
            ]

            row.extend(
                [
                    int(
                        confusion_matrix[
                            true_class,
                            predicted_class
                        ]
                    )
                    for predicted_class
                    in range(NUM_CLASSES)
                ]
            )

            writer.writerow(row)

    print()
    print(
        "CONFUSION MATRIX SAVED:"
    )

    print(
        f"  {CONFUSION_MATRIX_CSV}"
    )


# =====================================================================
# CLASS DISTRIBUTION
# =====================================================================

def build_class_distribution(
    confusion_matrix
):

    true_distribution = {}

    predicted_distribution = {}

    for class_id in range(
        NUM_CLASSES
    ):

        true_distribution[
            str(class_id)
        ] = int(
            confusion_matrix[
                class_id,
                :
            ].sum()
        )

        predicted_distribution[
            str(class_id)
        ] = int(
            confusion_matrix[
                :,
                class_id
            ].sum()
        )

    return {
        "true_class_pixel_counts": (
            true_distribution
        ),
        "predicted_class_pixel_counts": (
            predicted_distribution
        ),
        "true_sargassum_pixels": int(
            true_distribution["2"]
            +
            true_distribution["3"]
        ),
        "predicted_sargassum_pixels": int(
            predicted_distribution["2"]
            +
            predicted_distribution["3"]
        ),
    }


# =====================================================================
# SAVE CLASS DISTRIBUTION
# =====================================================================

def save_class_distribution(
    distribution
):

    with open(
        CLASS_DISTRIBUTION_JSON,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            distribution,
            f,
            indent=2
        )

    print()
    print(
        "CLASS DISTRIBUTION SAVED:"
    )

    print(
        f"  {CLASS_DISTRIBUTION_JSON}"
    )


# =====================================================================
# SAVE FINAL REPORT
# =====================================================================

def save_final_report(
    test_split_path,
    test_ids,
    resolved_test,
    missing,
    normalization_path,
    results,
    metrics,
    distribution
):

    report = {

        "step": 99,

        "title": (
            "MARIDA Sargassum Official "
            "Test Evaluation"
        ),

        "status": (
            "COMPLETE"
            if results["processed"] > 0
            else "FAILED_NO_VALID_TEST_PATCHES"
        ),

        "scientific_safety": {

            "read_only": True,

            "retraining": False,

            "synthetic_values": False,

            "synthetic_labels": False,

            "imputation": False,

            "interpolation": False,

            "spatial_averaging": False,

            "temporal_interpolation": False,

            "environmental_values_created": False,

            "marida_modified": False,

            "test_normalization_calculation": False,

            "test_data_leakage": False,

            "normalization_source": (
                "Step 98 TRAIN-only "
                "normalization statistics"
            ),
        },

        "paths": {

            "marida_directory": str(
                MARIDA_DIR
            ),

            "official_test_split": str(
                test_split_path
            ),

            "step98_model": str(
                MODEL_PATH
            ),

            "train_only_normalization": str(
                normalization_path
            ),

            "output_directory": str(
                OUTPUT_DIR
            ),
        },

        "test_split": {

            "official_test_ids": len(
                test_ids
            ),

            "resolved_test_patches": len(
                resolved_test
            ),

            "missing_test_patches": len(
                missing
            ),

            "invalid_test_patches": len(
                results["invalid_records"]
            ),

            "successfully_evaluated": int(
                results["processed"]
            ),
        },

        "model": {

            "image_size": IMAGE_SIZE,

            "input_channels": INPUT_CHANNELS,

            "num_classes": NUM_CLASSES,

            "sargassum_classes": list(
                SARGASSUM_CLASSES
            ),
        },

        "pixel_counts": {

            "total_test_pixels": int(
                results["total_pixels"]
            ),

            "correct_pixels": int(
                results["correct_pixels"]
            ),

            "true_class_2": int(
                results["total_true_class_2"]
            ),

            "true_class_3": int(
                results["total_true_class_3"]
            ),

            "true_sargassum": int(
                results[
                    "total_true_sargassum"
                ]
            ),

            "predicted_class_2": int(
                results[
                    "total_predicted_class_2"
                ]
            ),

            "predicted_class_3": int(
                results[
                    "total_predicted_class_3"
                ]
            ),

            "predicted_sargassum": int(
                results[
                    "total_predicted_sargassum"
                ]
            ),
        },

        "sargassum_metrics": metrics,

        "class_distribution": distribution,

        "confusion_matrix": (
            results[
                "confusion_matrix"
            ].astype(int).tolist()
        ),
    }

    with open(
        EVALUATION_REPORT_JSON,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=2
        )

    print()
    print(
        "FINAL EVALUATION REPORT SAVED:"
    )

    print(
        f"  {EVALUATION_REPORT_JSON}"
    )

    return report


# =====================================================================
# PRINT FINAL RESULTS
# =====================================================================

def print_final_results(
    results,
    metrics,
    distribution
):

    banner(
        "8. OFFICIAL MARIDA TEST RESULTS"
    )

    print(
        "TEST PATCHES"
    )

    print(
        f"  Successfully evaluated: "
        f"{results['processed']}"
    )

    print(
        f"  Invalid: "
        f"{len(results['invalid_records'])}"
    )

    print()

    print(
        "SARGASSUM CLASSES"
    )

    print(
        f"  True class 2: "
        f"{results['total_true_class_2']}"
    )

    print(
        f"  True class 3: "
        f"{results['total_true_class_3']}"
    )

    print(
        f"  True Sargassum: "
        f"{results['total_true_sargassum']}"
    )

    print()

    print(
        f"  Predicted class 2: "
        f"{results['total_predicted_class_2']}"
    )

    print(
        f"  Predicted class 3: "
        f"{results['total_predicted_class_3']}"
    )

    print(
        f"  Predicted Sargassum: "
        f"{results['total_predicted_sargassum']}"
    )

    print()

    print(
        "SARGASSUM SEGMENTATION METRICS"
    )

    print(
        f"  True Positive : "
        f"{metrics['true_positive']}"
    )

    print(
        f"  False Positive: "
        f"{metrics['false_positive']}"
    )

    print(
        f"  False Negative: "
        f"{metrics['false_negative']}"
    )

    print(
        f"  Precision     : "
        f"{metrics['precision']:.6f}"
    )

    print(
        f"  Recall        : "
        f"{metrics['recall']:.6f}"
    )

    print(
        f"  F1 / Dice     : "
        f"{metrics['f1']:.6f}"
    )

    print(
        f"  IoU           : "
        f"{metrics['iou']:.6f}"
    )

    print(
        f"  Pixel Accuracy: "
        f"{metrics['pixel_accuracy']:.6f}"
    )

    print()

    print(
        "SARGASSUM CLASS DISTRIBUTION"
    )

    print(
        f"  True Sargassum pixels: "
        f"{distribution['true_sargassum_pixels']}"
    )

    print(
        f"  Predicted Sargassum pixels: "
        f"{distribution['predicted_sargassum_pixels']}"
    )


# =====================================================================
# MAIN
# =====================================================================

def main():

    banner(
        "SARGAWATCH STEP 99\n"
        "MARIDA SARGASSUM OFFICIAL TEST EVALUATION"
    )

    print()
    print(
        "SCIENTIFIC SAFETY MODE"
    )

    print()
    print(
        "  READ-ONLY evaluation"
    )

    print(
        "  NO retraining"
    )

    print(
        "  NO synthetic values"
    )

    print(
        "  NO synthetic labels"
    )

    print(
        "  NO imputation"
    )

    print(
        "  NO interpolation"
    )

    print(
        "  NO spatial averaging"
    )

    print(
        "  NO temporal interpolation"
    )

    print(
        "  NO environmental values created"
    )

    print(
        "  NO MARIDA modification"
    )

    print(
        "  NO test normalization calculation"
    )

    print(
        "  NO test-data leakage"
    )

    # ---------------------------------------------------------
    # Required files.
    # ---------------------------------------------------------

    check_marida_directory()

    # ---------------------------------------------------------
    # Official test split.
    # ---------------------------------------------------------

    test_split_path = (
        locate_test_split()
    )

    test_ids = read_test_ids(
        test_split_path
    )

    # ---------------------------------------------------------
    # Patch index.
    # ---------------------------------------------------------

    patch_index = (
        build_patch_index()
    )

    # ---------------------------------------------------------
    # Resolve official test IDs.
    # ---------------------------------------------------------

    resolved_test, missing = (
        resolve_test_patches(
            test_ids,
            patch_index
        )
    )

    # ---------------------------------------------------------
    # TRAIN-only normalization.
    # ---------------------------------------------------------

    normalization_path = (
        locate_normalization()
    )

    train_min, train_max = (
        load_train_normalization(
            normalization_path
        )
    )

    # ---------------------------------------------------------
    # Load Step 98 model.
    # ---------------------------------------------------------

    model = load_model()

    # ---------------------------------------------------------
    # Evaluate.
    # ---------------------------------------------------------

    results = evaluate_test(
        model,
        resolved_test,
        train_min,
        train_max
    )

    # ---------------------------------------------------------
    # Stop if no valid patches.
    # ---------------------------------------------------------

    if results["processed"] == 0:

        raise RuntimeError(
            "\nNo TEST patches were successfully "
            "evaluated."
        )

    # ---------------------------------------------------------
    # Global metrics.
    # ---------------------------------------------------------

    metrics = (
        calculate_global_metrics(
            results
        )
    )

    # ---------------------------------------------------------
    # Class distribution.
    # ---------------------------------------------------------

    distribution = (
        build_class_distribution(
            results[
                "confusion_matrix"
            ]
        )
    )

    # ---------------------------------------------------------
    # Save outputs.
    # ---------------------------------------------------------

    save_patch_metrics(
        results["patch_rows"]
    )

    save_confusion_matrix(
        results["confusion_matrix"]
    )

    save_class_distribution(
        distribution
    )

    save_final_report(
        test_split_path,
        test_ids,
        resolved_test,
        missing,
        normalization_path,
        results,
        metrics,
        distribution
    )

    # ---------------------------------------------------------
    # Print results.
    # ---------------------------------------------------------

    print_final_results(
        results,
        metrics,
        distribution
    )

    # ---------------------------------------------------------
    # Final status.
    # ---------------------------------------------------------

    banner(
        "9. STEP 99 STATUS"
    )

    if (
        metrics["true_positive"] > 0
        and
        metrics["recall"] > 0
    ):

        print(
            "STATUS: SARGASSUM DETECTION "
            "CONFIRMED ON OFFICIAL TEST SET"
        )

    elif (
        results["total_predicted_sargassum"]
        == 0
    ):

        print(
            "STATUS: ZERO SARGASSUM "
            "PREDICTIONS ON OFFICIAL TEST SET"
        )

    else:

        print(
            "STATUS: TEST EVALUATION COMPLETE"
        )

    print()

    print(
        "Scientific safeguards:"
    )

    print(
        "  READ-ONLY evaluation       YES"
    )

    print(
        "  Retraining                NO"
    )

    print(
        "  Synthetic values          NO"
    )

    print(
        "  Synthetic labels          NO"
    )

    print(
        "  Imputation                NO"
    )

    print(
        "  Interpolation             NO"
    )

    print(
        "  Spatial averaging         NO"
    )

    print(
        "  Temporal interpolation    NO"
    )

    print(
        "  Environmental values      NO"
    )

    print(
        "  MARIDA modified           NO"
    )

    print(
        "  Test normalization        NO"
    )

    print(
        "  Test-data leakage         NO"
    )

    print()

    print(
        "Step 99 outputs:"
    )

    print(
        f"  {PATCH_METRICS_CSV}"
    )

    print(
        f"  {CONFUSION_MATRIX_CSV}"
    )

    print(
        f"  {CLASS_DISTRIBUTION_JSON}"
    )

    print(
        f"  {EVALUATION_REPORT_JSON}"
    )

    print()

    print(
        "STEP 99 COMPLETE"
    )


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print()
        print(
            "\nSTEP 99 INTERRUPTED BY USER."
        )

        sys.exit(1)

    except Exception as e:

        print()
        print(
            "=" * 78
        )

        print(
            "STEP 99 FAILED"
        )

        print(
            "=" * 78
        )

        print()
        print(
            f"ERROR: {e}"
        )

        print()
        print(
            "TRACEBACK:"
        )

        traceback.print_exc()

        sys.exit(1)