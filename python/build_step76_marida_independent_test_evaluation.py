
"""
======================================================================
SARGAWATCH STEP 76
INDEPENDENT MARIDA TEST EVALUATION
======================================================================

PURPOSE
-------
Evaluate the Step 75 corrected MARIDA segmentation model on the
UNTOUCHED official MARIDA TEST split.

IMPORTANT SCIENTIFIC RULES
---------------------------
1. Step 75 model is loaded only.
2. NO training.
3. NO validation-set evaluation.
4. NO modification of test images.
5. NO modification of test masks.
6. NO imputation.
7. NO interpolation.
8. NO synthetic values.
9. NO augmentation.
10. Official MARIDA test split only.
11. Test metrics are calculated independently.
12. Step 75 model file is never overwritten.
13. ZIP members are read without modifying the MARIDA archive.
14. Temporary extraction is Windows-safe.
15. Temporary files are deleted after reading.
16. Input channel count must match the Step 75 model.
17. Output class count is taken from the Step 75 model.
18. No automatic band selection/remapping is performed.

OUTPUT
------
processed_data/
    step76_marida/
        step76_marida_test_evaluation_summary.json
        step76_marida_test_metrics.json
        step76_marida_test_class_metrics.csv
        step76_marida_test_predictions.csv
        step76_marida_test_audit.json
        step76_marida_test_audit.csv
        step76_marida_test_model_sha256.txt
"""

import os

# Reduce TensorFlow informational logging.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

import csv
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import tensorflow as tf


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"

STEP70_DIR = PROCESSED_DIR / "step70_marida"
STEP75_DIR = PROCESSED_DIR / "step75_marida"
STEP76_DIR = PROCESSED_DIR / "step76_marida"

STEP70_MANIFEST = (
    STEP70_DIR /
    "step70_marida_real_ml_tensor_batch_loader.csv"
)

STEP75_MODEL = (
    STEP75_DIR /
    "step75_marida_corrected_segmentation_model.keras"
)

MARIDA_ZIP = (
    BASE_DIR /
    "datasets" /
    "satellite_sargassum" /
    "downloads" /
    "MARIDA.zip"
)

OUTPUT_SUMMARY = (
    STEP76_DIR /
    "step76_marida_test_evaluation_summary.json"
)

OUTPUT_METRICS = (
    STEP76_DIR /
    "step76_marida_test_metrics.json"
)

OUTPUT_CLASS_METRICS = (
    STEP76_DIR /
    "step76_marida_test_class_metrics.csv"
)

OUTPUT_PREDICTIONS = (
    STEP76_DIR /
    "step76_marida_test_predictions.csv"
)

OUTPUT_AUDIT = (
    STEP76_DIR /
    "step76_marida_test_audit.json"
)

OUTPUT_AUDIT_CSV = (
    STEP76_DIR /
    "step76_marida_test_audit.csv"
)

OUTPUT_MODEL_HASH = (
    STEP76_DIR /
    "step76_marida_test_model_sha256.txt"
)


# ======================================================================
# CONSTANTS
# ======================================================================

EPS = 1e-7


# ======================================================================
# UTILITY FUNCTIONS
# ======================================================================

def sha256_file(path):
    """
    Calculate SHA256 without modifying the source file.
    """

    h = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def json_safe(value):
    """
    Convert NumPy values to JSON-safe Python values.
    """

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.bool_):
        return bool(value)

    return value


def save_json(path, data):
    """
    Save JSON safely.
    """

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


# ======================================================================
# WINDOWS-SAFE TIFF READING FROM ZIP
# ======================================================================

def read_tiff_from_zip(zf, member):
    """
    Read a TIFF member from MARIDA.zip.

    IMPORTANT
    ---------
    The original implementation used:

        NamedTemporaryFile(delete=True)

    while tifffile attempted to reopen the still-open file.

    That can fail on Windows with:

        PermissionError: [Errno 13] Permission denied

    This implementation uses delete=False, closes the file first,
    reads it with tifffile, and then explicitly removes it.

    The MARIDA ZIP itself is never modified.
    """

    if member is None:
        raise ValueError(
            "ZIP member reference is None."
        )

    member = str(member).strip()

    if not member:
        raise ValueError(
            "Empty ZIP member reference."
        )

    if member not in zf.namelist():
        raise FileNotFoundError(
            f"ZIP member not found: {member}"
        )

    tmp_path = None

    try:

        # --------------------------------------------------------------
        # Create temporary file.
        #
        # delete=False is required for Windows because tifffile must
        # reopen the file after Python closes the temporary handle.
        # --------------------------------------------------------------

        with tempfile.NamedTemporaryFile(
            suffix=".tif",
            delete=False
        ) as tmp:

            tmp_path = tmp.name

            with zf.open(
                member,
                "r"
            ) as src:

                while True:

                    chunk = src.read(
                        1024 * 1024
                    )

                    if not chunk:
                        break

                    tmp.write(chunk)

        # --------------------------------------------------------------
        # The temporary file is CLOSED here.
        #
        # Windows can now safely allow tifffile to open it.
        # --------------------------------------------------------------

        array = tifffile.imread(
            tmp_path
        )

        return np.asarray(array)

    finally:

        # --------------------------------------------------------------
        # Always remove temporary file.
        # --------------------------------------------------------------

        if tmp_path is not None:

            try:

                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

            except PermissionError:

                # Do not hide the actual TIFF error if cleanup itself
                # happens to fail.
                pass


# ======================================================================
# MANIFEST COLUMN DETECTION
# ======================================================================

def find_column(df, candidates):
    """
    Find a manifest column case-insensitively.
    """

    lower_map = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for candidate in candidates:

        key = candidate.strip().lower()

        if key in lower_map:
            return lower_map[key]

    return None


def identify_split_column(df):

    candidates = [
        "split",
        "dataset_split",
        "subset",
        "partition",
        "set",
        "usage",
        "group"
    ]

    return find_column(
        df,
        candidates
    )


def identify_image_column(df):

    candidates = [
        "image_member",
        "image_reference",
        "real_image_reference",
        "image",
        "image_path",
        "image_file",
        "filename",
        "file"
    ]

    return find_column(
        df,
        candidates
    )


def identify_mask_column(df):

    candidates = [
        "classification_member",
        "classification_reference",
        "real_classification_reference",
        "classification",
        "classification_path",
        "mask",
        "mask_path",
        "label",
        "label_path"
    ]

    return find_column(
        df,
        candidates
    )


# ======================================================================
# TEST SPLIT DETECTION
# ======================================================================

def is_test_value(value):

    if pd.isna(value):
        return False

    text = str(value).strip().lower()

    return text in {
        "test",
        "testing",
        "official_test",
        "official test",
        "test_set",
        "test set"
    }


# ======================================================================
# IMAGE PREPARATION
# ======================================================================

def prepare_image(image):
    """
    Prepare the raw MARIDA image only for TensorFlow input.

    IMPORTANT:
    ----------
    This function does NOT:
        - impute values
        - interpolate values
        - normalize values
        - clip values
        - create bands
        - remove bands
        - reorder bands

    It only converts the dtype and verifies dimensionality.

    The model's expected channel count is checked separately.
    """

    image = np.asarray(image)

    if image.size == 0:
        raise ValueError(
            "Test image is empty."
        )

    if not np.all(
        np.isfinite(image)
    ):
        raise ValueError(
            "Test image contains NaN or infinite values."
        )

    if image.ndim == 2:

        image = image[
            ...,
            np.newaxis
        ]

    if image.ndim != 3:

        raise ValueError(
            "Unsupported test image shape: "
            f"{image.shape}"
        )

    return image.astype(
        np.float32,
        copy=False
    )


# ======================================================================
# MASK PREPARATION
# ======================================================================

def prepare_mask(mask):
    """
    Prepare the official MARIDA classification mask.

    No labels are changed, remapped, interpolated, or synthesized.
    """

    mask = np.asarray(mask)

    if mask.size == 0:
        raise ValueError(
            "Test classification mask is empty."
        )

    if not np.all(
        np.isfinite(mask)
    ):
        raise ValueError(
            "Test classification mask contains NaN or infinite values."
        )

    if not np.all(
        np.equal(
            mask,
            np.floor(mask)
        )
    ):
        raise ValueError(
            "Test classification mask contains non-integer values."
        )

    mask = mask.astype(
        np.int32,
        copy=False
    )

    if (
        mask.ndim == 3 and
        mask.shape[-1] == 1
    ):
        mask = mask[..., 0]

    if mask.ndim != 2:

        raise ValueError(
            "Unsupported test mask shape: "
            f"{mask.shape}"
        )

    if np.min(mask) < 0:

        raise ValueError(
            "Test classification mask contains negative class IDs."
        )

    return mask


# ======================================================================
# MODEL OUTPUT
# ======================================================================

def prediction_to_class_map(
    prediction,
    expected_num_classes
):
    """
    Convert model probability/logit output into class IDs.

    No thresholding or class remapping is performed.
    """

    prediction = np.asarray(
        prediction
    )

    if prediction.ndim != 3:

        raise ValueError(
            "Unexpected model output shape: "
            f"{prediction.shape}"
        )

    if prediction.shape[-1] != expected_num_classes:

        raise ValueError(
            "Model output class count mismatch: "
            f"actual={prediction.shape[-1]}, "
            f"expected={expected_num_classes}"
        )

    return np.argmax(
        prediction,
        axis=-1
    ).astype(
        np.int32
    )


# ======================================================================
# CONFUSION MATRIX
# ======================================================================

def calculate_confusion_matrix(
    y_true,
    y_pred,
    num_classes
):

    y_true = np.asarray(
        y_true
    ).reshape(-1)

    y_pred = np.asarray(
        y_pred
    ).reshape(-1)

    valid = (
        (y_true >= 0) &
        (y_true < num_classes) &
        (y_pred >= 0) &
        (y_pred < num_classes)
    )

    y_true = y_true[
        valid
    ]

    y_pred = y_pred[
        valid
    ]

    cm = np.zeros(
        (
            num_classes,
            num_classes
        ),
        dtype=np.int64
    )

    np.add.at(
        cm,
        (
            y_true,
            y_pred
        ),
        1
    )

    return cm


# ======================================================================
# CLASS METRICS
# ======================================================================

def calculate_class_metrics(cm):

    results = []

    num_classes = cm.shape[0]

    for class_id in range(
        num_classes
    ):

        tp = int(
            cm[
                class_id,
                class_id
            ]
        )

        fp = int(
            cm[
                :,
                class_id
            ].sum() - tp
        )

        fn = int(
            cm[
                class_id,
                :
            ].sum() - tp
        )

        support = int(
            cm[
                class_id,
                :
            ].sum()
        )

        precision = (
            tp /
            (tp + fp)
            if (tp + fp) > 0
            else 0.0
        )

        recall = (
            tp /
            (tp + fn)
            if (tp + fn) > 0
            else 0.0
        )

        f1 = (
            2.0 *
            precision *
            recall /
            (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        iou = (
            tp /
            (tp + fp + fn)
            if (tp + fp + fn) > 0
            else 0.0
        )

        dice = (
            2.0 *
            tp /
            (
                2.0 * tp +
                fp +
                fn
            )
            if (
                2.0 * tp +
                fp +
                fn
            ) > 0
            else 0.0
        )

        results.append({

            "class_id": class_id,

            "support_pixels": support,

            "true_positive": tp,

            "false_positive": fp,

            "false_negative": fn,

            "precision": precision,

            "recall": recall,

            "f1": f1,

            "iou": iou,

            "dice": dice
        })

    return results


# ======================================================================
# MODEL SHAPE INFORMATION
# ======================================================================

def get_model_input_channels(model):
    """
    Determine the model's expected input channel count.
    """

    input_shape = model.input_shape

    if isinstance(
        input_shape,
        list
    ):

        if len(input_shape) != 1:

            raise ValueError(
                "Step 75 model has multiple inputs. "
                "Step 76 requires a single image input."
            )

        input_shape = input_shape[0]

    if len(input_shape) != 4:

        raise ValueError(
            "Unsupported Step 75 model input shape: "
            f"{input_shape}"
        )

    channels = input_shape[-1]

    if channels is None:

        raise ValueError(
            "Step 75 model input channel count is undefined."
        )

    return int(channels)


def get_model_output_classes(model):
    """
    Determine the model's output class count.
    """

    output_shape = model.output_shape

    if isinstance(
        output_shape,
        list
    ):

        if len(output_shape) != 1:

            raise ValueError(
                "Step 75 model has multiple outputs. "
                "Step 76 requires a single segmentation output."
            )

        output_shape = output_shape[0]

    if len(output_shape) != 4:

        raise ValueError(
            "Unsupported Step 75 model output shape: "
            f"{output_shape}"
        )

    classes = output_shape[-1]

    if classes is None:

        raise ValueError(
            "Step 75 model output class count is undefined."
        )

    return int(classes)


# ======================================================================
# MAIN
# ======================================================================

def main():

    print()
    print("=" * 78)
    print("SARGAWATCH STEP 76")
    print("INDEPENDENT MARIDA TEST EVALUATION")
    print("=" * 78)
    print()

    STEP76_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ==================================================================
    # 1. CHECK INPUTS
    # ==================================================================

    print("1. CHECKING STEP 76 INPUTS")
    print("=" * 78)

    if not STEP75_MODEL.exists():

        raise FileNotFoundError(
            "Step 75 model not found:\n"
            f"{STEP75_MODEL}"
        )

    print("PASS: Step 75 model found.")
    print(STEP75_MODEL)
    print()

    if not MARIDA_ZIP.exists():

        raise FileNotFoundError(
            "MARIDA dataset not found:\n"
            f"{MARIDA_ZIP}"
        )

    print("PASS: MARIDA dataset found.")
    print(MARIDA_ZIP)
    print()

    if not STEP70_MANIFEST.exists():

        raise FileNotFoundError(
            "Step 70 manifest not found:\n"
            f"{STEP70_MANIFEST}"
        )

    print("PASS: Step 70 manifest found.")
    print(STEP70_MANIFEST)
    print()

    # ==================================================================
    # 2. MODEL HASH
    # ==================================================================

    print("2. HASHING STEP 75 MODEL")
    print("=" * 78)

    model_hash = sha256_file(
        STEP75_MODEL
    )

    OUTPUT_MODEL_HASH.write_text(
        model_hash,
        encoding="utf-8"
    )

    print("SHA256:")
    print(model_hash)
    print()

    # ==================================================================
    # 3. LOAD MANIFEST
    # ==================================================================

    print("3. LOADING OFFICIAL MARIDA MANIFEST")
    print("=" * 78)

    manifest = pd.read_csv(
        STEP70_MANIFEST
    )

    print(
        f"Manifest rows: {len(manifest)}"
    )

    split_col = identify_split_column(
        manifest
    )

    image_col = identify_image_column(
        manifest
    )

    mask_col = identify_mask_column(
        manifest
    )

    print(
        f"Split column: {split_col}"
    )

    print(
        f"Image column: {image_col}"
    )

    print(
        f"Mask column: {mask_col}"
    )

    if split_col is None:

        raise RuntimeError(
            "Could not identify official split column."
        )

    if image_col is None:

        raise RuntimeError(
            "Could not identify official image reference column."
        )

    if mask_col is None:

        raise RuntimeError(
            "Could not identify official classification reference column."
        )

    # ==================================================================
    # 4. ISOLATE OFFICIAL TEST SPLIT
    # ==================================================================

    print()
    print("4. ISOLATING OFFICIAL TEST SPLIT")
    print("=" * 78)

    test_df = manifest[
        manifest[
            split_col
        ].apply(
            is_test_value
        )
    ].copy()

    if len(test_df) == 0:

        print(
            "Available split values:"
        )

        print(
            manifest[
                split_col
            ].value_counts(
                dropna=False
            )
        )

        raise RuntimeError(
            "Official MARIDA test split could not be identified safely."
        )

    print(
        f"Official test patches found: {len(test_df)}"
    )

    # ==================================================================
    # 5. CHECK ZIP MEMBERS
    # ==================================================================

    print()
    print("5. CHECKING OFFICIAL MARIDA ZIP MEMBERS")
    print("=" * 78)

    with zipfile.ZipFile(
        MARIDA_ZIP,
        "r"
    ) as zf:

        zip_members = set(
            zf.namelist()
        )

    print(
        f"ZIP members: {len(zip_members)}"
    )

    image_resolvable = 0
    mask_resolvable = 0

    missing_images = []
    missing_masks = []

    for _, row in test_df.iterrows():

        image_member = str(
            row[image_col]
        ).strip()

        mask_member = str(
            row[mask_col]
        ).strip()

        if image_member in zip_members:

            image_resolvable += 1

        else:

            missing_images.append(
                image_member
            )

        if mask_member in zip_members:

            mask_resolvable += 1

        else:

            missing_masks.append(
                mask_member
            )

    print(
        "Test images resolvable: "
        f"{image_resolvable}/{len(test_df)}"
    )

    print(
        "Test masks resolvable: "
        f"{mask_resolvable}/{len(test_df)}"
    )

    if missing_images:

        print()
        print(
            "First missing image member:"
        )

        print(
            missing_images[0]
        )

    if missing_masks:

        print()
        print(
            "First missing mask member:"
        )

        print(
            missing_masks[0]
        )

    if (
        image_resolvable != len(test_df) or
        mask_resolvable != len(test_df)
    ):

        raise RuntimeError(
            "Official test references cannot all be resolved "
            "inside MARIDA.zip. Evaluation stopped safely."
        )

    # ==================================================================
    # 6. LOAD STEP 75 MODEL
    # ==================================================================

    print()
    print("6. LOADING STEP 75 MODEL")
    print("=" * 78)

    model = tf.keras.models.load_model(
        STEP75_MODEL,
        compile=False
    )

    expected_input_channels = (
        get_model_input_channels(
            model
        )
    )

    expected_num_classes = (
        get_model_output_classes(
            model
        )
    )

    print(
        "PASS: Step 75 model loaded."
    )

    print(
        "Model input shape: "
        f"{model.input_shape}"
    )

    print(
        "Model output shape: "
        f"{model.output_shape}"
    )

    print(
        "Expected input channels: "
        f"{expected_input_channels}"
    )

    print(
        "Expected output classes: "
        f"{expected_num_classes}"
    )

    # ==================================================================
    # 7. INDEPENDENT TEST EVALUATION
    # ==================================================================

    print()
    print("7. RUNNING INDEPENDENT TEST EVALUATION")
    print("=" * 78)

    confusion = np.zeros(
        (
            expected_num_classes,
            expected_num_classes
        ),
        dtype=np.int64
    )

    evaluated = 0
    excluded = 0

    prediction_rows = []
    audit_rows = []

    # --------------------------------------------------------------
    # Open official MARIDA ZIP read-only.
    # --------------------------------------------------------------

    with zipfile.ZipFile(
        MARIDA_ZIP,
        "r"
    ) as zf:

        total_test = len(
            test_df
        )

        for processed_number, (
            index,
            row
        ) in enumerate(
            test_df.iterrows(),
            start=1
        ):

            image_member = str(
                row[image_col]
            ).strip()

            mask_member = str(
                row[mask_col]
            ).strip()

            try:

                # --------------------------------------------------
                # Read official image.
                # --------------------------------------------------

                image = read_tiff_from_zip(
                    zf,
                    image_member
                )

                original_image_shape = (
                    tuple(
                        image.shape
                    )
                )

                # --------------------------------------------------
                # Read official classification mask.
                # --------------------------------------------------

                mask = read_tiff_from_zip(
                    zf,
                    mask_member
                )

                original_mask_shape = (
                    tuple(
                        mask.shape
                    )
                )

                # --------------------------------------------------
                # Prepare without changing scientific values.
                # --------------------------------------------------

                image = prepare_image(
                    image
                )

                mask = prepare_mask(
                    mask
                )

                # --------------------------------------------------
                # Strict model input-channel check.
                #
                # DO NOT add/remove/reorder channels.
                # --------------------------------------------------

                actual_channels = (
                    image.shape[-1]
                )

                if actual_channels != expected_input_channels:

                    raise ValueError(
                        "Test image channel count does not match "
                        "Step 75 model: "
                        f"image_channels={actual_channels}, "
                        f"model_channels={expected_input_channels}. "
                        "No automatic band selection/remapping was performed."
                    )

                # --------------------------------------------------
                # Spatial dimensions.
                #
                # Do not resize the official test image.
                # --------------------------------------------------

                input_height = (
                    model.input_shape[1]
                )

                input_width = (
                    model.input_shape[2]
                )

                if (
                    input_height is not None and
                    image.shape[0] != int(input_height)
                ):

                    raise ValueError(
                        "Test image height does not match Step 75 "
                        "model input: "
                        f"image_height={image.shape[0]}, "
                        f"model_height={input_height}. "
                        "No resizing performed."
                    )

                if (
                    input_width is not None and
                    image.shape[1] != int(input_width)
                ):

                    raise ValueError(
                        "Test image width does not match Step 75 "
                        "model input: "
                        f"image_width={image.shape[1]}, "
                        f"model_width={input_width}. "
                        "No resizing performed."
                    )

                # --------------------------------------------------
                # Verify image and mask spatial dimensions.
                # --------------------------------------------------

                if (
                    image.shape[0] != mask.shape[0] or
                    image.shape[1] != mask.shape[1]
                ):

                    raise ValueError(
                        "Image/mask spatial shape mismatch: "
                        f"{image.shape} vs {mask.shape}"
                    )

                # --------------------------------------------------
                # Verify mask classes are compatible with model.
                # --------------------------------------------------

                max_true_class = int(
                    np.max(mask)
                )

                if max_true_class >= expected_num_classes:

                    raise ValueError(
                        "Official test mask contains a class ID "
                        "outside the Step 75 model output range: "
                        f"max_true_class={max_true_class}, "
                        f"model_classes={expected_num_classes}"
                    )

                # --------------------------------------------------
                # Batch dimension only.
                #
                # This does not modify the test image.
                # --------------------------------------------------

                x = image[
                    np.newaxis,
                    ...
                ]

                # --------------------------------------------------
                # Independent inference.
                #
                # No training.
                # No validation.
                # No augmentation.
                # --------------------------------------------------

                prediction = model.predict(
                    x,
                    verbose=0
                )

                if prediction.ndim != 4:

                    raise ValueError(
                        "Unexpected batched model output shape: "
                        f"{prediction.shape}"
                    )

                prediction = prediction[
                    0
                ]

                prediction_shape = (
                    tuple(
                        prediction.shape
                    )
                )

                # --------------------------------------------------
                # Convert output to class map.
                # --------------------------------------------------

                pred_class = (
                    prediction_to_class_map(
                        prediction,
                        expected_num_classes
                    )
                )

                # --------------------------------------------------
                # Strict prediction/mask shape check.
                # --------------------------------------------------

                if pred_class.shape != mask.shape:

                    raise ValueError(
                        "Prediction/mask shape mismatch: "
                        f"{pred_class.shape} vs {mask.shape}"
                    )

                # --------------------------------------------------
                # Confusion matrix.
                # --------------------------------------------------

                local_cm = (
                    calculate_confusion_matrix(
                        mask,
                        pred_class,
                        expected_num_classes
                    )
                )

                confusion += local_cm

                # --------------------------------------------------
                # Patch-level accuracy.
                # --------------------------------------------------

                true_pixels = int(
                    mask.size
                )

                correct_pixels = int(
                    np.sum(
                        mask == pred_class
                    )
                )

                pixel_accuracy = (
                    correct_pixels /
                    true_pixels
                    if true_pixels > 0
                    else 0.0
                )

                evaluated += 1

                prediction_rows.append({

                    "manifest_index":
                        int(index),

                    "image_reference":
                        image_member,

                    "classification_reference":
                        mask_member,

                    "status":
                        "EVALUATED",

                    "image_shape":
                        str(original_image_shape),

                    "prepared_image_shape":
                        str(tuple(image.shape)),

                    "mask_shape":
                        str(original_mask_shape),

                    "prepared_mask_shape":
                        str(tuple(mask.shape)),

                    "prediction_shape":
                        str(prediction_shape),

                    "pixels":
                        true_pixels,

                    "correct_pixels":
                        correct_pixels,

                    "pixel_accuracy":
                        pixel_accuracy
                })

                audit_rows.append({

                    "manifest_index":
                        int(index),

                    "image_reference":
                        image_member,

                    "classification_reference":
                        mask_member,

                    "status":
                        "EVALUATED",

                    "resolved_image_member":
                        image_member,

                    "resolved_mask_member":
                        mask_member,

                    "image_shape":
                        str(original_image_shape),

                    "mask_shape":
                        str(original_mask_shape),

                    "prediction_shape":
                        str(prediction_shape),

                    "reason":
                        ""
                })

            except Exception as exc:

                excluded += 1

                audit_rows.append({

                    "manifest_index":
                        int(index),

                    "image_reference":
                        image_member,

                    "classification_reference":
                        mask_member,

                    "status":
                        "EXCLUDED",

                    "resolved_image_member":
                        image_member,

                    "resolved_mask_member":
                        mask_member,

                    "image_shape":
                        "",

                    "mask_shape":
                        "",

                    "prediction_shape":
                        "",

                    "reason":
                        f"{type(exc).__name__}: {exc}"
                })

            print(
                f"Processed {processed_number}/{total_test} "
                f"| evaluated={evaluated} "
                f"| excluded={excluded}"
            )

    # ==================================================================
    # 8. TEST EVALUATION SAFETY CHECK
    # ==================================================================

    print()
    print("8. TEST EVALUATION SAFETY CHECK")
    print("=" * 78)

    print(
        f"Official test patches: {len(test_df)}"
    )

    print(
        f"Successfully evaluated: {evaluated}"
    )

    print(
        f"Excluded due to errors: {excluded}"
    )

    # Save audit CSV even when evaluation fails.
    pd.DataFrame(
        audit_rows
    ).to_csv(
        OUTPUT_AUDIT_CSV,
        index=False
    )

    if evaluated == 0:

        audit_failure = {

            "step": 76,

            "status":
                "FAILED_SAFELY",

            "reason":
                "No official MARIDA test patches were evaluated.",

            "official_test_patches":
                int(len(test_df)),

            "evaluated_test_patches":
                int(evaluated),

            "excluded_test_patches":
                int(excluded),

            "audit_csv":
                str(OUTPUT_AUDIT_CSV),

            "model_sha256":
                model_hash
        }

        save_json(
            OUTPUT_AUDIT,
            audit_failure
        )

        print()
        print(
            "STEP 76 FAILED SAFELY."
        )

        print()
        print(
            "The audit file contains the exact reason for every "
            "excluded test patch:"
        )

        print(
            OUTPUT_AUDIT_CSV
        )

        raise RuntimeError(
            "No official MARIDA test patches were evaluated. "
            "Read step76_marida_test_audit.csv."
        )

    # ==================================================================
    # 9. CALCULATE METRICS
    # ==================================================================

    print()
    print("9. CALCULATING TEST METRICS")
    print("=" * 78)

    class_metrics = (
        calculate_class_metrics(
            confusion
        )
    )

    total_pixels = int(
        confusion.sum()
    )

    correct_pixels = int(
        np.trace(confusion)
    )

    pixel_accuracy = (
        correct_pixels /
        total_pixels
        if total_pixels > 0
        else 0.0
    )

    # --------------------------------------------------------------
    # Only classes with actual true-pixel support are included in
    # macro metrics.
    # --------------------------------------------------------------

    valid_classes = [

        x
        for x in class_metrics

        if x[
            "support_pixels"
        ] > 0
    ]

    if valid_classes:

        macro_precision = float(
            np.mean([
                x["precision"]
                for x in valid_classes
            ])
        )

        macro_recall = float(
            np.mean([
                x["recall"]
                for x in valid_classes
            ])
        )

        macro_f1 = float(
            np.mean([
                x["f1"]
                for x in valid_classes
            ])
        )

        macro_iou = float(
            np.mean([
                x["iou"]
                for x in valid_classes
            ])
        )

        macro_dice = float(
            np.mean([
                x["dice"]
                for x in valid_classes
            ])
        )

    else:

        macro_precision = 0.0
        macro_recall = 0.0
        macro_f1 = 0.0
        macro_iou = 0.0
        macro_dice = 0.0

    # ==================================================================
    # 10. SAVE RESULTS
    # ==================================================================

    print()
    print("10. SAVING STEP 76 RESULTS")
    print("=" * 78)

    # --------------------------------------------------------------
    # Class metrics
    # --------------------------------------------------------------

    pd.DataFrame(
        class_metrics
    ).to_csv(
        OUTPUT_CLASS_METRICS,
        index=False
    )

    # --------------------------------------------------------------
    # Patch predictions
    # --------------------------------------------------------------

    pd.DataFrame(
        prediction_rows
    ).to_csv(
        OUTPUT_PREDICTIONS,
        index=False
    )

    # --------------------------------------------------------------
    # Audit CSV
    # --------------------------------------------------------------

    pd.DataFrame(
        audit_rows
    ).to_csv(
        OUTPUT_AUDIT_CSV,
        index=False
    )

    # --------------------------------------------------------------
    # Metrics JSON
    # --------------------------------------------------------------

    metrics = {

        "step":
            76,

        "evaluation":
            "Independent official MARIDA test evaluation",

        "official_test_patches":
            int(len(test_df)),

        "evaluated_test_patches":
            int(evaluated),

        "excluded_test_patches":
            int(excluded),

        "total_test_pixels":
            total_pixels,

        "correct_test_pixels":
            correct_pixels,

        "pixel_accuracy":
            pixel_accuracy,

        "macro_precision":
            macro_precision,

        "macro_recall":
            macro_recall,

        "macro_f1":
            macro_f1,

        "macro_iou":
            macro_iou,

        "macro_dice":
            macro_dice,

        "model_input_shape":
            str(model.input_shape),

        "model_output_shape":
            str(model.output_shape),

        "expected_input_channels":
            int(expected_input_channels),

        "expected_output_classes":
            int(expected_num_classes),

        "confusion_matrix":
            confusion.tolist()
    }

    save_json(
        OUTPUT_METRICS,
        metrics
    )

    # ==================================================================
    # 11. FINAL AUDIT
    # ==================================================================

    audit = {

        "step":
            76,

        "status":
            "PASS",

        "purpose":
            "Independent official MARIDA test evaluation",

        "model":
            str(STEP75_MODEL),

        "model_sha256":
            model_hash,

        "dataset":
            str(MARIDA_ZIP),

        "manifest":
            str(STEP70_MANIFEST),

        "test_split_only":
            True,

        "training_performed":
            False,

        "validation_used":
            False,

        "test_masks_modified":
            False,

        "test_images_modified":
            False,

        "nan_replacement":
            False,

        "infinite_replacement":
            False,

        "imputation":
            False,

        "interpolation":
            False,

        "augmentation":
            False,

        "synthetic_values":
            False,

        "band_selection":
            False,

        "band_remapping":
            False,

        "test_image_resizing":
            False,

        "official_test_patches":
            int(len(test_df)),

        "evaluated_test_patches":
            int(evaluated),

        "excluded_test_patches":
            int(excluded),

        "model_input_shape":
            str(model.input_shape),

        "model_output_shape":
            str(model.output_shape),

        "expected_input_channels":
            int(expected_input_channels),

        "expected_output_classes":
            int(expected_num_classes),

        "audit_csv":
            str(OUTPUT_AUDIT_CSV)
    }

    save_json(
        OUTPUT_AUDIT,
        audit
    )

    # ==================================================================
    # 12. FINAL SUMMARY
    # ==================================================================

    summary = {

        "step":
            76,

        "status":
            "PASS",

        "evaluation":
            "Independent official MARIDA test evaluation",

        "official_test_split_used":
            True,

        "training_performed":
            False,

        "validation_performed":
            False,

        "test_images_modified":
            False,

        "test_masks_modified":
            False,

        "official_test_patches":
            int(len(test_df)),

        "evaluated_test_patches":
            int(evaluated),

        "excluded_test_patches":
            int(excluded),

        "pixel_accuracy":
            pixel_accuracy,

        "macro_precision":
            macro_precision,

        "macro_recall":
            macro_recall,

        "macro_f1":
            macro_f1,

        "macro_iou":
            macro_iou,

        "macro_dice":
            macro_dice,

        "model_sha256":
            model_hash
    }

    save_json(
        OUTPUT_SUMMARY,
        summary
    )

    # ==================================================================
    # 13. FINAL REPORT
    # ==================================================================

    print()
    print("=" * 78)
    print("STEP 76 COMPLETED")
    print("=" * 78)

    print()
    print("OFFICIAL TEST PATCHES:")
    print(
        f"  {len(test_df)}"
    )

    print()
    print("EVALUATED TEST PATCHES:")
    print(
        f"  {evaluated}"
    )

    print()
    print("EXCLUDED TEST PATCHES:")
    print(
        f"  {excluded}"
    )

    print()
    print("PIXEL ACCURACY:")
    print(
        f"  {pixel_accuracy:.6f}"
    )

    print()
    print("MACRO PRECISION:")
    print(
        f"  {macro_precision:.6f}"
    )

    print()
    print("MACRO RECALL:")
    print(
        f"  {macro_recall:.6f}"
    )

    print()
    print("MACRO F1:")
    print(
        f"  {macro_f1:.6f}"
    )

    print()
    print("MACRO IoU:")
    print(
        f"  {macro_iou:.6f}"
    )

    print()
    print("MACRO DICE:")
    print(
        f"  {macro_dice:.6f}"
    )

    print()
    print("RESULT FILES:")
    print(
        f"  {OUTPUT_SUMMARY}"
    )

    print(
        f"  {OUTPUT_METRICS}"
    )

    print(
        f"  {OUTPUT_CLASS_METRICS}"
    )

    print(
        f"  {OUTPUT_PREDICTIONS}"
    )

    print(
        f"  {OUTPUT_AUDIT}"
    )

    print(
        f"  {OUTPUT_AUDIT_CSV}"
    )

    print(
        f"  {OUTPUT_MODEL_HASH}"
    )

    print()
    print("=" * 78)
    print("STEP 76 PASS")
    print("=" * 78)

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "Step 76 evaluated the official MARIDA test split only."
    )

    print(
        "No training or validation evaluation was performed."
    )

    print(
        "The official MARIDA test images and masks were not modified."
    )

    print(
        "No imputation, interpolation, augmentation, resizing, "
        "band selection, or band remapping was performed."
    )

    print(
        "The Step 75 model was loaded only and was not overwritten."
    )

    print(
        "Do NOT declare the complete SARGAWATCH model pipeline finished "
        "until these independent test metrics have been reviewed."
    )

    print()


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    main()
