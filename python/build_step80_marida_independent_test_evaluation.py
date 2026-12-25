"""
========================================================================
SARGAWATCH STEP 80
INDEPENDENT MARIDA TEST EVALUATION
========================================================================

PURPOSE
-------
Evaluate the Step 79 MARIDA segmentation model on the OFFICIAL
MARIDA TEST split only.

STEP 80 IS EVALUATION ONLY.

It does NOT:
    - train the model
    - modify model weights
    - optimize the model
    - use the TEST set for training
    - modify MARIDA
    - create labels
    - create synthetic pixels
    - interpolate
    - impute
    - spatially average
    - perform temporal interpolation
    - perform test-time training

IMPORTANT TIFF CORRECTION
-------------------------
MARIDA contains TIFF/TIF members.

Therefore:

    TIFF/TIF -> tifffile
    NPY      -> numpy.load
    NPZ      -> numpy.load

The previous Step 80 result:

    TEST = 359
    EVALUATED = 0
    EXCLUDED = 359

must NOT be interpreted as model performance.

That was an INPUT/DECODING failure.

This corrected version stops with an explicit failure if zero
TEST patches can be evaluated.

SCIENTIFIC SAFETY
-----------------
- Official TEST split only.
- TEST data never used for training.
- TEST data never used for optimization.
- Step 79 model weights are unchanged.
- Step 75 model is unchanged.
- MARIDA is unchanged.
- No synthetic data.
- No artificial labels.
- No interpolation.
- No imputation.
- No spatial averaging.
- No temporal interpolation.
- All 16 MARIDA classes preserved.
- 11 input channels preserved.
- Real MARIDA image values are used.
- Real MARIDA classification masks are used.

========================================================================
"""

import io
import json
import hashlib
import traceback
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

try:
    import tifffile
except ImportError as exc:
    raise RuntimeError(
        "Step 80 requires tifffile.\n\n"
        "Install it with:\n"
        "python -m pip install tifffile"
    ) from exc


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"

STEP70_DIR = PROCESSED_DIR / "step70_marida"
STEP79_DIR = PROCESSED_DIR / "step79_marida"
STEP80_DIR = PROCESSED_DIR / "step80_marida"

MANIFEST_PATH = (
    STEP70_DIR /
    "step70_marida_real_ml_tensor_batch_loader.csv"
)

MARIDA_ZIP = (
    BASE_DIR /
    "datasets" /
    "satellite_sargassum" /
    "downloads" /
    "MARIDA.zip"
)

STEP79_MODEL = (
    STEP79_DIR /
    "step79_marida_corrected_segmentation_model.keras"
)

STEP79_SUMMARY = (
    STEP79_DIR /
    "step79_marida_training_summary.json"
)

STEP79_HISTORY = (
    STEP79_DIR /
    "step79_marida_training_history.json"
)

OUTPUT_METRICS = (
    STEP80_DIR /
    "step80_marida_test_metrics.json"
)

OUTPUT_CLASS_METRICS = (
    STEP80_DIR /
    "step80_marida_test_class_metrics.csv"
)

OUTPUT_CONFUSION = (
    STEP80_DIR /
    "step80_marida_test_confusion_matrix.csv"
)

OUTPUT_PREDICTIONS = (
    STEP80_DIR /
    "step80_marida_test_predictions.csv"
)

OUTPUT_AUDIT = (
    STEP80_DIR /
    "step80_marida_test_audit.json"
)

OUTPUT_EXCLUDED = (
    STEP80_DIR /
    "step80_marida_excluded_invalid_images.csv"
)

OUTPUT_MODEL_HASH = (
    STEP80_DIR /
    "step80_marida_tested_model_sha256.txt"
)

OUTPUT_SPLIT_AUDIT = (
    STEP80_DIR /
    "step80_marida_split_audit.json"
)


# ======================================================================
# SCIENTIFIC CONSTANTS
# ======================================================================

NUM_CLASSES = 16

INPUT_CHANNELS = 11

IMAGE_SIZE = 256

DENSE_SARGASSUM_CLASS = 2

SPARSE_SARGASSUM_CLASS = 3


# ======================================================================
# PRINTING
# ======================================================================

def header(title):

    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


# ======================================================================
# SHA256
# ======================================================================

def sha256_file(path):

    sha = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            sha.update(chunk)

    return sha.hexdigest()


# ======================================================================
# JSON
# ======================================================================

def save_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )


# ======================================================================
# INPUT CHECK
# ======================================================================

def check_inputs():

    header("1. CHECKING STEP 80 INPUTS")

    required = [
        MANIFEST_PATH,
        MARIDA_ZIP,
        STEP79_MODEL,
        STEP79_SUMMARY,
        STEP79_HISTORY,
    ]

    failed = False

    for path in required:

        if path.exists():

            print(f"PASS: {path}")

        else:

            print(f"FAIL: {path}")

            failed = True

    if failed:

        raise FileNotFoundError(
            "One or more Step 80 inputs are missing."
        )

    print()
    print("PASS: All Step 80 inputs found.")


# ======================================================================
# MANIFEST COLUMN RESOLUTION
# ======================================================================

def resolve_manifest_columns(df):

    image_candidates = [
        "image_member",
        "real_image_reference",
        "image_name",
        "image_file",
        "image_path",
    ]

    mask_candidates = [
        "classification_member",
        "real_classification_reference",
        "classification_mask_path",
        "classification_mask",
        "mask_path",
        "mask",
        "mask_file",
    ]

    lower_map = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    image_column = None
    mask_column = None

    for candidate in image_candidates:

        if candidate.lower() in lower_map:

            image_column = lower_map[
                candidate.lower()
            ]

            break

    for candidate in mask_candidates:

        if candidate.lower() in lower_map:

            mask_column = lower_map[
                candidate.lower()
            ]

            break

    if image_column is None:

        raise ValueError(
            "Could not identify MARIDA image reference column.\n"
            f"Columns: {list(df.columns)}"
        )

    if mask_column is None:

        raise ValueError(
            "Could not identify MARIDA classification reference column.\n"
            f"Columns: {list(df.columns)}"
        )

    return image_column, mask_column


# ======================================================================
# SPLIT NORMALIZATION
# ======================================================================

def normalize_split(value):

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    aliases = {
        "train": "train",
        "training": "train",

        "validation": "validation",
        "valid": "validation",
        "val": "validation",

        "test": "test",
        "testing": "test",
    }

    return aliases.get(
        value,
        value
    )


# ======================================================================
# MANIFEST LOADING
# ======================================================================

def load_manifest():

    header("2. LOADING STEP 70 MARIDA MANIFEST")

    df = pd.read_csv(
        MANIFEST_PATH
    )

    print(
        f"Manifest rows: {len(df)}"
    )

    required = [
        "patch_id",
        "split",
    ]

    for column in required:

        if column not in df.columns:

            raise ValueError(
                f"Required column missing: {column}"
            )

    image_column, mask_column = (
        resolve_manifest_columns(df)
    )

    print()
    print(
        f"Image reference column : {image_column}"
    )

    print(
        f"Classification column  : {mask_column}"
    )

    df["_normalized_split"] = (
        df["split"]
        .apply(normalize_split)
    )

    print()
    print("Official split distribution:")

    print(
        df["_normalized_split"]
        .value_counts()
        .sort_index()
    )

    train_df = df[
        df["_normalized_split"] == "train"
    ]

    validation_df = df[
        df["_normalized_split"] == "validation"
    ]

    test_df = df[
        df["_normalized_split"] == "test"
    ].copy()

    print()
    print(
        f"TRAIN patches      : {len(train_df)}"
    )

    print(
        f"VALIDATION patches : {len(validation_df)}"
    )

    print(
        f"TEST patches       : {len(test_df)}"
    )

    if len(test_df) == 0:

        raise ValueError(
            "Official MARIDA TEST split is empty."
        )

    # ------------------------------------------------------------------
    # Duplicate patch ID audit.
    # ------------------------------------------------------------------

    duplicate_patch_ids = (
        df["patch_id"]
        .astype(str)
        .duplicated(keep=False)
    )

    duplicate_count = int(
        duplicate_patch_ids.sum()
    )

    if duplicate_count > 0:

        duplicate_ids = sorted(
            df.loc[
                duplicate_patch_ids,
                "patch_id"
            ]
            .astype(str)
            .unique()
            .tolist()
        )

        raise ValueError(
            "Duplicate patch_id values detected in MARIDA manifest.\n"
            f"Duplicate rows: {duplicate_count}\n"
            f"Duplicate IDs: {duplicate_ids[:20]}"
        )

    print()
    print(
        "PASS: No duplicate patch IDs detected."
    )

    # ------------------------------------------------------------------
    # Train/validation/test overlap audit.
    # ------------------------------------------------------------------

    train_ids = set(
        train_df["patch_id"]
        .astype(str)
    )

    validation_ids = set(
        validation_df["patch_id"]
        .astype(str)
    )

    test_ids = set(
        test_df["patch_id"]
        .astype(str)
    )

    train_test_overlap = (
        train_ids.intersection(
            test_ids
        )
    )

    validation_test_overlap = (
        validation_ids.intersection(
            test_ids
        )
    )

    train_validation_overlap = (
        train_ids.intersection(
            validation_ids
        )
    )

    split_audit = {
        "train_patch_count": len(train_ids),
        "validation_patch_count": len(validation_ids),
        "test_patch_count": len(test_ids),

        "train_test_overlap_count": len(
            train_test_overlap
        ),

        "validation_test_overlap_count": len(
            validation_test_overlap
        ),

        "train_validation_overlap_count": len(
            train_validation_overlap
        ),

        "test_patch_ids_unique": True,

        "test_disjoint_from_train": (
            len(train_test_overlap) == 0
        ),

        "test_disjoint_from_validation": (
            len(validation_test_overlap) == 0
        ),

        "train_disjoint_from_validation": (
            len(train_validation_overlap) == 0
        ),
    }

    save_json(
        OUTPUT_SPLIT_AUDIT,
        split_audit
    )

    if train_test_overlap:

        raise ValueError(
            "TEST/TRAIN patch overlap detected.\n"
            f"Overlap: {sorted(train_test_overlap)[:20]}"
        )

    if validation_test_overlap:

        raise ValueError(
            "TEST/VALIDATION patch overlap detected.\n"
            f"Overlap: {sorted(validation_test_overlap)[:20]}"
        )

    if train_validation_overlap:

        raise ValueError(
            "TRAIN/VALIDATION patch overlap detected.\n"
            f"Overlap: {sorted(train_validation_overlap)[:20]}"
        )

    print(
        "PASS: TRAIN / VALIDATION / TEST patch IDs are disjoint."
    )

    print()
    print(
        "PASS: Official TEST split identified."
    )

    print()
    print("SAFETY:")
    print(
        "  TRAIN patches used by Step 80       : 0"
    )
    print(
        "  VALIDATION patches used by Step 80  : 0"
    )
    print(
        f"  TEST patches evaluated               : {len(test_df)}"
    )

    return (
        test_df,
        image_column,
        mask_column
    )


# ======================================================================
# ZIP LOOKUP
# ======================================================================

def build_zip_lookup(zf):

    lookup = {}

    for name in zf.namelist():

        normalized = (
            name
            .replace("\\", "/")
            .strip()
            .lower()
        )

        lookup[normalized] = name

        lookup[
            normalized.lstrip("/")
        ] = name

    return lookup


# ======================================================================
# ZIP MEMBER RESOLUTION
# ======================================================================

def resolve_zip_member(
    reference,
    member_lookup
):

    if reference is None:
        return None

    if pd.isna(reference):
        return None

    reference = str(
        reference
    ).strip()

    if not reference:
        return None

    normalized = (
        reference
        .replace("\\", "/")
        .strip()
        .lower()
        .lstrip("/")
    )

    # Exact match.
    if normalized in member_lookup:

        return member_lookup[
            normalized
        ]

    # Suffix match.
    matches = []

    for key, real_name in member_lookup.items():

        key_clean = key.lstrip("/")

        if (
            key_clean == normalized
            or
            key_clean.endswith(
                "/" + normalized
            )
        ):

            matches.append(
                real_name
            )

    matches = list(
        dict.fromkeys(matches)
    )

    if len(matches) == 1:

        return matches[0]

    return None


# ======================================================================
# MARIDA ARRAY READER
# ======================================================================

def load_member_array(
    zf,
    member_name
):

    if member_name is None:

        raise FileNotFoundError(
            "MARIDA member could not be resolved."
        )

    lower_name = (
        member_name
        .lower()
    )

    # ------------------------------------------------------------------
    # TIFF / TIF
    # ------------------------------------------------------------------

    if lower_name.endswith(
        (".tif", ".tiff")
    ):

        with zf.open(
            member_name,
            "r"
        ) as source:

            raw = source.read()

        try:

            array = tifffile.imread(
                io.BytesIO(raw)
            )

        except Exception as exc:

            raise ValueError(
                "Could not decode TIFF member:\n"
                f"{member_name}\n"
                f"Error: {exc}"
            ) from exc

        return np.asarray(array)

    # ------------------------------------------------------------------
    # NPY
    # ------------------------------------------------------------------

    if lower_name.endswith(
        ".npy"
    ):

        with zf.open(
            member_name,
            "r"
        ) as source:

            raw = source.read()

        try:

            return np.asarray(
                np.load(
                    io.BytesIO(raw),
                    allow_pickle=False
                )
            )

        except Exception as exc:

            raise ValueError(
                "Could not decode NPY member:\n"
                f"{member_name}\n"
                f"Error: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # NPZ
    # ------------------------------------------------------------------

    if lower_name.endswith(
        ".npz"
    ):

        with zf.open(
            member_name,
            "r"
        ) as source:

            raw = source.read()

        try:

            with np.load(
                io.BytesIO(raw),
                allow_pickle=False
            ) as data:

                keys = list(
                    data.keys()
                )

                if not keys:

                    raise ValueError(
                        "NPZ contains no arrays."
                    )

                return np.asarray(
                    data[keys[0]]
                )

        except Exception as exc:

            raise ValueError(
                "Could not decode NPZ member:\n"
                f"{member_name}\n"
                f"Error: {exc}"
            ) from exc

    raise ValueError(
        "Unsupported MARIDA file format:\n"
        f"{member_name}"
    )


# ======================================================================
# ARRAY EXTRACTION
# ======================================================================

def extract_array(
    reference,
    zf,
    member_lookup
):

    member = resolve_zip_member(
        reference,
        member_lookup
    )

    if member is None:

        raise FileNotFoundError(
            "Could not resolve MARIDA reference:\n"
            f"{reference}"
        )

    return load_member_array(
        zf,
        member
    )


# ======================================================================
# IMAGE NORMALIZATION
# ======================================================================

def normalize_image(
    image,
    patch_id,
    reference
):

    image = np.asarray(
        image
    )

    # HWC
    if image.shape == (
        IMAGE_SIZE,
        IMAGE_SIZE,
        INPUT_CHANNELS
    ):

        result = image

    # CHW
    elif image.shape == (
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE
    ):

        result = np.transpose(
            image,
            (1, 2, 0)
        )

    # H C W
    elif image.shape == (
        IMAGE_SIZE,
        INPUT_CHANNELS,
        IMAGE_SIZE
    ):

        result = np.transpose(
            image,
            (0, 2, 1)
        )

    else:

        raise ValueError(
            "Unexpected MARIDA image shape.\n"
            f"Patch: {patch_id}\n"
            f"Reference: {reference}\n"
            f"Received: {image.shape}\n"
            f"Expected HWC: "
            f"{(IMAGE_SIZE, IMAGE_SIZE, INPUT_CHANNELS)}\n"
            f"Expected CHW: "
            f"{(INPUT_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)}"
        )

    result = np.asarray(
        result,
        dtype=np.float32
    )

    # No scaling or normalization is invented here.
    # Step 80 must use the same real decoded representation
    # expected by the Step 79 model.

    if not np.isfinite(
        result
    ).all():

        nan_count = int(
            np.isnan(result).sum()
        )

        inf_count = int(
            np.isinf(result).sum()
        )

        raise ValueError(
            "MARIDA image contains NaN/Inf.\n"
            f"Patch: {patch_id}\n"
            f"NaN count: {nan_count}\n"
            f"Inf count: {inf_count}"
        )

    return result


# ======================================================================
# MASK NORMALIZATION
# ======================================================================

def normalize_mask(
    mask,
    patch_id,
    reference
):

    mask = np.asarray(
        mask
    )

    if mask.shape == (
        IMAGE_SIZE,
        IMAGE_SIZE
    ):

        result = mask

    elif mask.shape == (
        IMAGE_SIZE,
        IMAGE_SIZE,
        1
    ):

        result = mask[
            ...,
            0
        ]

    elif mask.shape == (
        1,
        IMAGE_SIZE,
        IMAGE_SIZE
    ):

        result = mask[
            0,
            ...
        ]

    else:

        raise ValueError(
            "Unexpected MARIDA classification mask shape.\n"
            f"Patch: {patch_id}\n"
            f"Reference: {reference}\n"
            f"Received: {mask.shape}\n"
            f"Expected: "
            f"{(IMAGE_SIZE, IMAGE_SIZE)}"
        )

    mask_float = np.asarray(
        result,
        dtype=np.float64
    )

    if not np.isfinite(
        mask_float
    ).all():

        raise ValueError(
            "Classification mask contains NaN/Inf.\n"
            f"Patch: {patch_id}\n"
            f"Reference: {reference}"
        )

    rounded = np.rint(
        mask_float
    )

    if not np.array_equal(
        mask_float,
        rounded
    ):

        raise ValueError(
            "Classification mask contains "
            "non-integer class values.\n"
            f"Patch: {patch_id}\n"
            f"Reference: {reference}"
        )

    mask_int = np.asarray(
        rounded,
        dtype=np.int32
    )

    invalid = np.unique(
        mask_int[
            (mask_int < 0) |
            (mask_int >= NUM_CLASSES)
        ]
    )

    if len(invalid) > 0:

        raise ValueError(
            "Classification mask contains "
            f"invalid class IDs: {invalid.tolist()}\n"
            f"Patch: {patch_id}\n"
            f"Reference: {reference}"
        )

    return mask_int


# ======================================================================
# MODEL LOADING
# ======================================================================

def load_model():

    header("3. LOADING STEP 79 MODEL")

    model_hash = sha256_file(
        STEP79_MODEL
    )

    print(
        f"Step 79 model SHA256: {model_hash}"
    )

    model = keras.models.load_model(
        STEP79_MODEL,
        compile=False
    )

    print(
        f"Model input shape : "
        f"{model.input_shape}"
    )

    print(
        f"Model output shape: "
        f"{model.output_shape}"
    )

    expected_input = (
        None,
        IMAGE_SIZE,
        IMAGE_SIZE,
        INPUT_CHANNELS
    )

    expected_output = (
        None,
        IMAGE_SIZE,
        IMAGE_SIZE,
        NUM_CLASSES
    )

    if tuple(
        model.input_shape
    ) != expected_input:

        raise ValueError(
            "Step 79 model input shape mismatch.\n"
            f"Expected: {expected_input}\n"
            f"Found: {model.input_shape}"
        )

    if tuple(
        model.output_shape
    ) != expected_output:

        raise ValueError(
            "Step 79 model output shape mismatch.\n"
            f"Expected: {expected_output}\n"
            f"Found: {model.output_shape}"
        )

    print()
    print(
        "PASS: Step 79 model has the expected "
        "11-channel / 16-class architecture."
    )

    return (
        model,
        model_hash
    )


# ======================================================================
# CONFUSION MATRIX
# ======================================================================

def update_confusion(
    confusion,
    true_mask,
    predicted_mask
):

    true_flat = true_mask.reshape(
        -1
    )

    pred_flat = predicted_mask.reshape(
        -1
    )

    if true_flat.shape != pred_flat.shape:

        raise ValueError(
            "True and predicted masks have "
            "different flattened sizes."
        )

    if np.any(
        (true_flat < 0) |
        (true_flat >= NUM_CLASSES)
    ):

        raise ValueError(
            "True mask contains invalid class IDs."
        )

    if np.any(
        (pred_flat < 0) |
        (pred_flat >= NUM_CLASSES)
    ):

        raise ValueError(
            "Predicted mask contains invalid class IDs."
        )

    encoded = (
        true_flat * NUM_CLASSES
        + pred_flat
    )

    counts = np.bincount(
        encoded,
        minlength=NUM_CLASSES * NUM_CLASSES
    )

    confusion += counts.reshape(
        NUM_CLASSES,
        NUM_CLASSES
    )


# ======================================================================
# METRICS
# ======================================================================

def calculate_metrics(
    confusion
):

    total_pixels = int(
        confusion.sum()
    )

    correct_pixels = int(
        np.trace(confusion)
    )

    pixel_accuracy = (
        correct_pixels / total_pixels
        if total_pixels > 0
        else 0.0
    )

    class_metrics = {}

    precision_values_supported = []
    recall_values_supported = []
    f1_values_supported = []
    iou_values_supported = []
    dice_values_supported = []

    for class_id in range(
        NUM_CLASSES
    ):

        tp = int(
            confusion[
                class_id,
                class_id
            ]
        )

        actual = int(
            confusion[
                class_id,
                :
            ].sum()
        )

        predicted = int(
            confusion[
                :,
                class_id
            ].sum()
        )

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
            2 * precision * recall /
            (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        iou = (
            tp / (tp + fp + fn)
            if tp + fp + fn > 0
            else 0.0
        )

        dice = (
            2 * tp /
            (2 * tp + fp + fn)
            if 2 * tp + fp + fn > 0
            else 0.0
        )

        supported = (
            actual > 0
        )

        class_metrics[
            class_id
        ] = {
            "class": class_id,
            "support": actual,
            "predicted_pixels": predicted,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "supported_in_test_set": supported,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
            "dice": dice,
        }

        # --------------------------------------------------------------
        # Macro metrics should only average classes that actually
        # occur in the official TEST ground truth.
        # --------------------------------------------------------------

        if supported:

            precision_values_supported.append(
                precision
            )

            recall_values_supported.append(
                recall
            )

            f1_values_supported.append(
                f1
            )

            iou_values_supported.append(
                iou
            )

            dice_values_supported.append(
                dice
            )

    def safe_mean(values):

        if not values:
            return 0.0

        return float(
            np.mean(values)
        )

    summary = {

        "total_pixels": total_pixels,

        "correct_pixels": correct_pixels,

        "pixel_accuracy": pixel_accuracy,

        "supported_class_count": len(
            f1_values_supported
        ),

        "macro_precision_supported_classes":
            safe_mean(
                precision_values_supported
            ),

        "macro_recall_supported_classes":
            safe_mean(
                recall_values_supported
            ),

        "macro_f1_supported_classes":
            safe_mean(
                f1_values_supported
            ),

        "macro_iou_supported_classes":
            safe_mean(
                iou_values_supported
            ),

        "macro_dice_supported_classes":
            safe_mean(
                dice_values_supported
            ),

        "all_16_classes_preserved": True,
    }

    return (
        summary,
        class_metrics
    )


# ======================================================================
# TEST EVALUATION
# ======================================================================

def evaluate_test(
    model,
    test_df,
    image_column,
    mask_column
):

    header(
        "4. INDEPENDENT OFFICIAL TEST EVALUATION"
    )

    print(
        "IMPORTANT:"
    )

    print(
        "  Step 79 model weights will NOT be changed."
    )

    print(
        "  No optimizer will be run."
    )

    print(
        "  No training will occur."
    )

    print(
        "  No validation optimization will occur."
    )

    print(
        "  Only official TEST images and masks are evaluated."
    )

    confusion = np.zeros(
        (
            NUM_CLASSES,
            NUM_CLASSES
        ),
        dtype=np.int64
    )

    prediction_rows = []

    excluded_rows = []

    evaluated = 0

    with zipfile.ZipFile(
        MARIDA_ZIP,
        "r"
    ) as zf:

        member_lookup = build_zip_lookup(
            zf
        )

        total = len(
            test_df
        )

        for position, (_, row) in enumerate(
            test_df.iterrows(),
            start=1
        ):

            if (
                position == 1
                or position % 25 == 0
                or position == total
            ):

                print(
                    f"Test evaluation: "
                    f"{position}/{total}"
                )

            patch_id = row[
                "patch_id"
            ]

            image_reference = row[
                image_column
            ]

            mask_reference = row[
                mask_column
            ]

            try:

                # ------------------------------------------------------
                # Resolve official MARIDA members.
                # ------------------------------------------------------

                image_member = (
                    resolve_zip_member(
                        image_reference,
                        member_lookup
                    )
                )

                mask_member = (
                    resolve_zip_member(
                        mask_reference,
                        member_lookup
                    )
                )

                if image_member is None:

                    raise FileNotFoundError(
                        "IMAGE_REFERENCE_NOT_RESOLVED: "
                        f"{image_reference}"
                    )

                if mask_member is None:

                    raise FileNotFoundError(
                        "MASK_REFERENCE_NOT_RESOLVED: "
                        f"{mask_reference}"
                    )

                # ------------------------------------------------------
                # Read real MARIDA arrays.
                # ------------------------------------------------------

                image = extract_array(
                    image_reference,
                    zf,
                    member_lookup
                )

                mask = extract_array(
                    mask_reference,
                    zf,
                    member_lookup
                )

                # ------------------------------------------------------
                # Normalize axes only.
                # ------------------------------------------------------

                image = normalize_image(
                    image,
                    patch_id,
                    image_reference
                )

                mask = normalize_mask(
                    mask,
                    patch_id,
                    mask_reference
                )

                # ------------------------------------------------------
                # Strict shape verification.
                # ------------------------------------------------------

                expected_image_shape = (
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                    INPUT_CHANNELS
                )

                expected_mask_shape = (
                    IMAGE_SIZE,
                    IMAGE_SIZE
                )

                if image.shape != expected_image_shape:

                    raise ValueError(
                        "IMAGE_SHAPE_MISMATCH: "
                        f"{image.shape}"
                    )

                if mask.shape != expected_mask_shape:

                    raise ValueError(
                        "MASK_SHAPE_MISMATCH: "
                        f"{mask.shape}"
                    )

                # ------------------------------------------------------
                # Model inference ONLY.
                # ------------------------------------------------------

                prediction = model.predict(
                    image[None, ...],
                    verbose=0
                )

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
                        "MODEL_OUTPUT_SHAPE_MISMATCH: "
                        f"{prediction.shape}"
                    )

                if not np.isfinite(
                    prediction
                ).all():

                    raise ValueError(
                        "MODEL_OUTPUT_CONTAINS_NAN_OR_INF"
                    )

                # ------------------------------------------------------
                # Convert class probabilities to predicted class.
                # ------------------------------------------------------

                predicted_mask = np.argmax(
                    prediction[0],
                    axis=-1
                ).astype(
                    np.int32
                )

                # ------------------------------------------------------
                # Confusion matrix.
                # ------------------------------------------------------

                update_confusion(
                    confusion,
                    mask,
                    predicted_mask
                )

                # ------------------------------------------------------
                # Pixel accuracy.
                # ------------------------------------------------------

                true_flat = mask.reshape(
                    -1
                )

                pred_flat = predicted_mask.reshape(
                    -1
                )

                correct = int(
                    np.sum(
                        true_flat ==
                        pred_flat
                    )
                )

                pixels = int(
                    true_flat.size
                )

                patch_accuracy = (
                    correct / pixels
                    if pixels > 0
                    else 0.0
                )

                # ------------------------------------------------------
                # Sargassum pixel counts.
                # ------------------------------------------------------

                true_dense = int(
                    np.sum(
                        true_flat ==
                        DENSE_SARGASSUM_CLASS
                    )
                )

                true_sparse = int(
                    np.sum(
                        true_flat ==
                        SPARSE_SARGASSUM_CLASS
                    )
                )

                pred_dense = int(
                    np.sum(
                        pred_flat ==
                        DENSE_SARGASSUM_CLASS
                    )
                )

                pred_sparse = int(
                    np.sum(
                        pred_flat ==
                        SPARSE_SARGASSUM_CLASS
                    )
                )

                prediction_rows.append({

                    "patch_id": patch_id,

                    "manifest_index": position,

                    "image_reference":
                        image_reference,

                    "classification_reference":
                        mask_reference,

                    "resolved_image_member":
                        image_member,

                    "resolved_mask_member":
                        mask_member,

                    "pixels":
                        pixels,

                    "correct_pixels":
                        correct,

                    "pixel_accuracy":
                        patch_accuracy,

                    "true_dense_sargassum_pixels":
                        true_dense,

                    "true_sparse_sargassum_pixels":
                        true_sparse,

                    "predicted_dense_sargassum_pixels":
                        pred_dense,

                    "predicted_sparse_sargassum_pixels":
                        pred_sparse,

                    "status":
                        "evaluated",
                })

                evaluated += 1

            except Exception as exc:

                excluded_rows.append({

                    "patch_id":
                        patch_id,

                    "manifest_index":
                        position,

                    "image_reference":
                        image_reference,

                    "classification_reference":
                        mask_reference,

                    "status":
                        "excluded",

                    "reason":
                        str(exc),
                })

    print()

    print(
        f"Official TEST patches : {len(test_df)}"
    )

    print(
        f"Evaluated              : {evaluated}"
    )

    print(
        f"Excluded               : {len(excluded_rows)}"
    )

    # ------------------------------------------------------------------
    # ZERO-EVALUATION SAFETY CHECK.
    # ------------------------------------------------------------------

    if evaluated == 0:

        reason_counts = {}

        for row in excluded_rows:

            reason = row[
                "reason"
            ]

            reason_counts[
                reason
            ] = (
                reason_counts.get(
                    reason,
                    0
                ) + 1
            )

        raise RuntimeError(
            "ZERO TEST PATCHES WERE EVALUATED.\n\n"
            "This is an INPUT/DECODING failure, not a model "
            "performance result.\n\n"
            "Exclusion reasons:\n"
            f"{json.dumps(reason_counts, indent=2)}"
        )

    return (
        confusion,
        prediction_rows,
        excluded_rows
    )


# ======================================================================
# RESULT PRINTING
# ======================================================================

def print_results(
    summary,
    class_metrics
):

    header(
        "5. STEP 80 INDEPENDENT TEST RESULTS"
    )

    print(
        f"Total test pixels : "
        f"{summary['total_pixels']:,}"
    )

    print(
        f"Correct pixels    : "
        f"{summary['correct_pixels']:,}"
    )

    print(
        f"Pixel accuracy    : "
        f"{summary['pixel_accuracy']:.6f}"
    )

    print()

    print(
        f"Supported classes : "
        f"{summary['supported_class_count']}/"
        f"{NUM_CLASSES}"
    )

    print(
        f"Macro precision   : "
        f"{summary['macro_precision_supported_classes']:.6f}"
    )

    print(
        f"Macro recall      : "
        f"{summary['macro_recall_supported_classes']:.6f}"
    )

    print(
        f"Macro F1          : "
        f"{summary['macro_f1_supported_classes']:.6f}"
    )

    print(
        f"Macro IoU         : "
        f"{summary['macro_iou_supported_classes']:.6f}"
    )

    print(
        f"Macro Dice        : "
        f"{summary['macro_dice_supported_classes']:.6f}"
    )

    print()

    print(
        "CLASS METRICS"
    )

    print("-" * 78)

    for class_id in range(
        NUM_CLASSES
    ):

        m = class_metrics[
            class_id
        ]

        label = ""

        if class_id == (
            DENSE_SARGASSUM_CLASS
        ):

            label = (
                " <-- DENSE SARGASSUM"
            )

        elif class_id == (
            SPARSE_SARGASSUM_CLASS
        ):

            label = (
                " <-- SPARSE SARGASSUM"
            )

        support_status = (
            "supported"
            if m["supported_in_test_set"]
            else "NO TEST SUPPORT"
        )

        print(
            f"Class {class_id:2d}: "
            f"support={m['support']:,} "
            f"precision={m['precision']:.6f} "
            f"recall={m['recall']:.6f} "
            f"F1={m['f1']:.6f} "
            f"IoU={m['iou']:.6f} "
            f"[{support_status}]"
            f"{label}"
        )

    print()

    print(
        "=" * 78
    )

    print(
        "SARGASSUM-SPECIFIC RESULTS"
    )

    print(
        "=" * 78
    )

    dense = class_metrics[
        DENSE_SARGASSUM_CLASS
    ]

    sparse = class_metrics[
        SPARSE_SARGASSUM_CLASS
    ]

    for class_id, m in [
        (
            DENSE_SARGASSUM_CLASS,
            dense
        ),
        (
            SPARSE_SARGASSUM_CLASS,
            sparse
        )
    ]:

        print()
        print(
            f"Class {class_id}"
        )

        print(
            f"  Support    : "
            f"{m['support']:,}"
        )

        print(
            f"  Precision  : "
            f"{m['precision']:.6f}"
        )

        print(
            f"  Recall     : "
            f"{m['recall']:.6f}"
        )

        print(
            f"  F1         : "
            f"{m['f1']:.6f}"
        )

        print(
            f"  IoU        : "
            f"{m['iou']:.6f}"
        )

        print(
            f"  Dice       : "
            f"{m['dice']:.6f}"
        )


# ======================================================================
# CONFUSION MATRIX PRINT
# ======================================================================

def print_confusion(
    confusion
):

    header(
        "6. TEST CONFUSION MATRIX SUMMARY"
    )

    for class_id in range(
        NUM_CLASSES
    ):

        true_count = int(
            confusion[
                class_id,
                :
            ].sum()
        )

        predicted_count = int(
            confusion[
                :,
                class_id
            ].sum()
        )

        tp = int(
            confusion[
                class_id,
                class_id
            ]
        )

        recall = (
            tp / true_count
            if true_count > 0
            else 0.0
        )

        label = ""

        if class_id == (
            DENSE_SARGASSUM_CLASS
        ):

            label = (
                " <-- DENSE SARGASSUM"
            )

        elif class_id == (
            SPARSE_SARGASSUM_CLASS
        ):

            label = (
                " <-- SPARSE SARGASSUM"
            )

        print(
            f"Class {class_id:2d}: "
            f"true={true_count:,} "
            f"predicted={predicted_count:,} "
            f"TP={tp:,} "
            f"recall={recall:.6f}"
            f"{label}"
        )


# ======================================================================
# SCIENTIFIC INTERPRETATION
# ======================================================================

def determine_result(
    class_metrics,
    evaluated_count,
    excluded_count
):

    dense = class_metrics[
        DENSE_SARGASSUM_CLASS
    ]

    sparse = class_metrics[
        SPARSE_SARGASSUM_CLASS
    ]

    support = (
        dense["support"]
        +
        sparse["support"]
    )

    true_positive = (
        dense["true_positive"]
        +
        sparse["true_positive"]
    )

    combined_recall = (
        true_positive / support
        if support > 0
        else 0.0
    )

    predicted_sargassum = (
        dense["predicted_pixels"]
        +
        sparse["predicted_pixels"]
    )

    combined_precision = (
        true_positive /
        predicted_sargassum
        if predicted_sargassum > 0
        else 0.0
    )

    combined_f1 = (
        2 *
        combined_precision *
        combined_recall /
        (
            combined_precision +
            combined_recall
        )
        if (
            combined_precision +
            combined_recall
        ) > 0
        else 0.0
    )

    # --------------------------------------------------------------
    # Scientific interpretation.
    #
    # Step 80 does not invent an "acceptable" threshold.
    # It reports whether Sargassum pixels were detected and leaves
    # threshold-based scientific validation to the project criteria.
    # --------------------------------------------------------------

    if support == 0:

        decision = (
            "NO_SARGASSUM_TEST_SUPPORT"
        )

        diagnosis = (
            "OFFICIAL_TEST_SET_CONTAINS_NO "
            "DENSE_OR_SPARSE_SARGASSUM_PIXELS"
        )

        category = (
            "CANNOT_EVALUATE_SARGASSUM_DETECTION"
        )

    elif true_positive == 0:

        decision = "FAIL"

        diagnosis = (
            "SARGASSUM_DETECTION_FAILURE"
        )

        category = (
            "PERSISTENT_SARGASSUM_CLASS_COLLAPSE"
        )

    else:

        decision = (
            "SARGASSUM_SIGNAL_DETECTED"
        )

        diagnosis = (
            "SARGASSUM_PIXELS_DETECTED_ON_INDEPENDENT_TEST"
        )

        category = (
            "MODEL_SHOWS_MEASURABLE_SARGASSUM_SIGNAL"
        )

    return {

        "decision":
            decision,

        "diagnosis":
            diagnosis,

        "diagnosis_category":
            category,

        "sargassum_support":
            int(support),

        "sargassum_true_positive":
            int(true_positive),

        "sargassum_recall":
            float(combined_recall),

        "sargassum_precision":
            float(combined_precision),

        "sargassum_f1":
            float(combined_f1),

        "dense_sargassum_recall":
            float(dense["recall"]),

        "dense_sargassum_f1":
            float(dense["f1"]),

        "dense_sargassum_iou":
            float(dense["iou"]),

        "sparse_sargassum_recall":
            float(sparse["recall"]),

        "sparse_sargassum_f1":
            float(sparse["f1"]),

        "sparse_sargassum_iou":
            float(sparse["iou"]),

        "evaluated_test_patches":
            int(evaluated_count),

        "excluded_test_patches":
            int(excluded_count),

        "warning":
            (
                "Pixel accuracy alone is NOT evidence "
                "of successful Sargassum detection."
            ),

        "scientific_note":
            (
                "A measurable Sargassum signal does not by itself "
                "establish scientific validation. Review recall, "
                "precision, F1, IoU, support, class balance, and "
                "project-defined acceptance criteria."
            ),
    }


# ======================================================================
# SAVE OUTPUTS
# ======================================================================

def save_outputs(
    summary,
    class_metrics,
    confusion,
    prediction_rows,
    excluded_rows,
    interpretation,
    model_hash,
    test_count
):

    header(
        "7. SAVING STEP 80 RESULTS"
    )

    STEP80_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    complete_metrics = {

        "step": 80,

        "status": "COMPLETED",

        "evaluation_type":
            "INDEPENDENT_OFFICIAL_MARIDA_TEST_EVALUATION",

        "model":
            "Step 79 corrected MARIDA model",

        "model_sha256":
            model_hash,

        "official_test_patches":
            int(test_count),

        "evaluated_test_patches":
            int(len(prediction_rows)),

        "excluded_test_patches":
            int(len(excluded_rows)),

        "num_classes":
            NUM_CLASSES,

        "input_channels":
            INPUT_CHANNELS,

        "image_size":
            IMAGE_SIZE,

        "dense_sargassum_class":
            DENSE_SARGASSUM_CLASS,

        "sparse_sargassum_class":
            SPARSE_SARGASSUM_CLASS,

        "summary_metrics":
            summary,

        "interpretation":
            interpretation,

        "scientific_safety": {

            "test_used_for_training":
                False,

            "test_used_for_optimization":
                False,

            "synthetic_data_created":
                False,

            "artificial_labels_created":
                False,

            "interpolation_used":
                False,

            "imputation_used":
                False,

            "spatial_averaging_used":
                False,

            "temporal_interpolation_used":
                False,

            "test_time_training":
                False,

            "model_modified":
                False,

            "marida_modified":
                False,

            "all_16_classes_preserved":
                True,

            "input_channels_preserved":
                True,
        },
    }

    # ------------------------------------------------------------------
    # Main metrics JSON.
    # ------------------------------------------------------------------

    save_json(
        OUTPUT_METRICS,
        complete_metrics
    )

    # ------------------------------------------------------------------
    # Class metrics.
    # ------------------------------------------------------------------

    class_rows = [
        class_metrics[i]
        for i in range(NUM_CLASSES)
    ]

    pd.DataFrame(
        class_rows
    ).to_csv(
        OUTPUT_CLASS_METRICS,
        index=False
    )

    # ------------------------------------------------------------------
    # Confusion matrix.
    # ------------------------------------------------------------------

    pd.DataFrame(
        confusion,
        index=[
            f"true_class_{i}"
            for i in range(NUM_CLASSES)
        ],
        columns=[
            f"predicted_class_{i}"
            for i in range(NUM_CLASSES)
        ]
    ).to_csv(
        OUTPUT_CONFUSION
    )

    # ------------------------------------------------------------------
    # Per-patch predictions.
    # ------------------------------------------------------------------

    pd.DataFrame(
        prediction_rows
    ).to_csv(
        OUTPUT_PREDICTIONS,
        index=False
    )

    # ------------------------------------------------------------------
    # Excluded patches.
    # ------------------------------------------------------------------

    pd.DataFrame(
        excluded_rows
    ).to_csv(
        OUTPUT_EXCLUDED,
        index=False
    )

    # ------------------------------------------------------------------
    # Audit.
    # ------------------------------------------------------------------

    audit = {

        "step": 80,

        "status": "COMPLETED",

        "evaluation_type":
            "INDEPENDENT_OFFICIAL_MARIDA_TEST_EVALUATION",

        "model":
            str(STEP79_MODEL),

        "model_sha256":
            model_hash,

        "official_test_patches":
            int(test_count),

        "evaluated_test_patches":
            int(len(prediction_rows)),

        "excluded_test_patches":
            int(len(excluded_rows)),

        "test_used_for_training":
            False,

        "test_used_for_optimization":
            False,

        "model_weights_changed":
            False,

        "step75_model_changed":
            False,

        "step79_model_changed":
            False,

        "marida_modified":
            False,

        "synthetic_data":
            False,

        "artificial_labels":
            False,

        "interpolation":
            False,

        "imputation":
            False,

        "spatial_averaging":
            False,

        "temporal_interpolation":
            False,

        "test_time_training":
            False,

        "all_16_classes_preserved":
            True,

        "input_channels":
            INPUT_CHANNELS,

        "image_size":
            IMAGE_SIZE,

        "interpretation":
            interpretation,
    }

    save_json(
        OUTPUT_AUDIT,
        audit
    )

    # ------------------------------------------------------------------
    # Model hash.
    # ------------------------------------------------------------------

    with open(
        OUTPUT_MODEL_HASH,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            model_hash +
            "\n"
        )

    print()
    print(
        f"Metrics:\n{OUTPUT_METRICS}"
    )

    print()
    print(
        f"Class metrics:\n{OUTPUT_CLASS_METRICS}"
    )

    print()
    print(
        f"Confusion matrix:\n{OUTPUT_CONFUSION}"
    )

    print()
    print(
        f"Predictions:\n{OUTPUT_PREDICTIONS}"
    )

    print()
    print(
        f"Excluded audit:\n{OUTPUT_EXCLUDED}"
    )

    print()
    print(
        f"Audit:\n{OUTPUT_AUDIT}"
    )

    print()
    print(
        f"Model SHA256:\n{OUTPUT_MODEL_HASH}"
    )

    print()
    print(
        f"Split audit:\n{OUTPUT_SPLIT_AUDIT}"
    )


# ======================================================================
# FINAL REPORT
# ======================================================================

def final_report(
    summary,
    interpretation,
    evaluated,
    excluded,
    official_test_count
):

    header(
        "STEP 80 COMPLETED"
    )

    print(
        "INDEPENDENT TEST EVALUATION:"
    )

    print(
        "  PASS: Official TEST patches were decoded "
        "and evaluated."
    )

    print()
    print(
        f"Official TEST patches : "
        f"{official_test_count}"
    )

    print(
        f"Actually evaluated    : "
        f"{evaluated}"
    )

    print(
        f"Excluded              : "
        f"{excluded}"
    )

    print()

    print(
        f"Pixel accuracy : "
        f"{summary['pixel_accuracy']:.6f}"
    )

    print(
        f"Macro F1      : "
        f"{summary['macro_f1_supported_classes']:.6f}"
    )

    print(
        f"Macro IoU     : "
        f"{summary['macro_iou_supported_classes']:.6f}"
    )

    print()

    print(
        "=" * 78
    )

    print(
        "SARGASSUM DECISION"
    )

    print(
        "=" * 78
    )

    print(
        f"Decision category : "
        f"{interpretation['decision']}"
    )

    print(
        f"Diagnosis         : "
        f"{interpretation['diagnosis']}"
    )

    print(
        f"Diagnosis category: "
        f"{interpretation['diagnosis_category']}"
    )

    print()

    print(
        f"Dense Sargassum recall : "
        f"{interpretation['dense_sargassum_recall']:.6f}"
    )

    print(
        f"Dense Sargassum F1     : "
        f"{interpretation['dense_sargassum_f1']:.6f}"
    )

    print(
        f"Dense Sargassum IoU    : "
        f"{interpretation['dense_sargassum_iou']:.6f}"
    )

    print()

    print(
        f"Sparse Sargassum recall: "
        f"{interpretation['sparse_sargassum_recall']:.6f}"
    )

    print(
        f"Sparse Sargassum F1    : "
        f"{interpretation['sparse_sargassum_f1']:.6f}"
    )

    print(
        f"Sparse Sargassum IoU   : "
        f"{interpretation['sparse_sargassum_iou']:.6f}"
    )

    print()

    print(
        f"Combined Sargassum recall: "
        f"{interpretation['sargassum_recall']:.6f}"
    )

    print(
        f"Combined Sargassum precision: "
        f"{interpretation['sargassum_precision']:.6f}"
    )

    print(
        f"Combined Sargassum F1: "
        f"{interpretation['sargassum_f1']:.6f}"
    )

    print()

    print(
        "=" * 78
    )

    print(
        "IMPORTANT"
    )

    print(
        "=" * 78
    )

    print(
        "Pixel accuracy alone is NOT evidence of successful "
        "Sargassum detection."
    )

    print(
        "Sargassum recall, precision, F1 and IoU are the "
        "important detection metrics."
    )

    print(
        "A measurable Sargassum signal does not automatically "
        "mean the model is scientifically validated."
    )

    print()

    if (
        interpretation["decision"]
        == "FAIL"
    ):

        print(
            "RESULT: The Step 79 model produced zero true-positive "
            "Sargassum pixels on the independent official TEST set."
        )

        print(
            "This indicates persistent Sargassum class collapse "
            "on the evaluated TEST data."
        )

    elif (
        interpretation["decision"]
        == "NO_SARGASSUM_TEST_SUPPORT"
    ):

        print(
            "RESULT: The official TEST set contains no dense or "
            "sparse Sargassum pixels, so Sargassum detection "
            "performance cannot be evaluated from this TEST set."
        )

    else:

        print(
            "RESULT: The Step 79 model produced a measurable "
            "Sargassum signal on the independent official TEST set."
        )

        print()

        print(
            "Review the complete class metrics and project-defined "
            "acceptance criteria before declaring scientific validation."
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    header(
        "SARGAWATCH STEP 80\n"
        "INDEPENDENT MARIDA TEST EVALUATION"
    )

    header(
        "SCIENTIFIC SAFETY MODE"
    )

    print(
        "Step 80 is EVALUATION ONLY."
    )

    print(
        "No training will occur."
    )

    print(
        "No model weights will be changed."
    )

    print(
        "Official MARIDA TEST split only."
    )

    print(
        "MARIDA data will remain unchanged."
    )

    print()

    print(
        "CORRECTION:"
    )

    print(
        "  MARIDA TIFF/TIF files are decoded with tifffile."
    )

    print(
        "  NPY/NPZ members are decoded with NumPy."
    )

    print(
        "  Step 80 does not assume every MARIDA member is NPY."
    )

    print()

    try:

        # --------------------------------------------------------------
        # 1. Inputs.
        # --------------------------------------------------------------

        check_inputs()

        # --------------------------------------------------------------
        # 2. Manifest and official TEST split.
        # --------------------------------------------------------------

        (
            test_df,
            image_column,
            mask_column
        ) = load_manifest()

        # --------------------------------------------------------------
        # 3. Load frozen Step 79 model.
        # --------------------------------------------------------------

        (
            model,
            model_hash
        ) = load_model()

        # --------------------------------------------------------------
        # 4. Independent TEST evaluation.
        # --------------------------------------------------------------

        (
            confusion,
            prediction_rows,
            excluded_rows
        ) = evaluate_test(
            model,
            test_df,
            image_column,
            mask_column
        )

        # --------------------------------------------------------------
        # 5. Calculate metrics.
        # --------------------------------------------------------------

        (
            summary,
            class_metrics
        ) = calculate_metrics(
            confusion
        )

        # --------------------------------------------------------------
        # 6. Print results.
        # --------------------------------------------------------------

        print_results(
            summary,
            class_metrics
        )

        print_confusion(
            confusion
        )

        # --------------------------------------------------------------
        # 7. Scientific interpretation.
        # --------------------------------------------------------------

        interpretation = determine_result(
            class_metrics,
            len(prediction_rows),
            len(excluded_rows)
        )

        # --------------------------------------------------------------
        # 8. Save results.
        # --------------------------------------------------------------

        save_outputs(
            summary,
            class_metrics,
            confusion,
            prediction_rows,
            excluded_rows,
            interpretation,
            model_hash,
            len(test_df)
        )

        # --------------------------------------------------------------
        # 9. Final report.
        # --------------------------------------------------------------

        final_report(
            summary,
            interpretation,
            len(prediction_rows),
            len(excluded_rows),
            len(test_df)
        )

        print()

        print(
            "=" * 78
        )

        print(
            "STEP 80 FINISHED SUCCESSFULLY"
        )

        print(
            "=" * 78
        )

    except Exception as exc:

        print()

        print(
            "=" * 78
        )

        print(
            "STEP 80 FAILED"
        )

        print(
            "=" * 78
        )

        print(
            f"ERROR: {exc}"
        )

        traceback.print_exc()

        raise


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    main()