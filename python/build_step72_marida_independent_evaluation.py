"""
======================================================================
SARGAWATCH STEP 72
======================================================================

MARIDA INDEPENDENT TEST EVALUATION

PURPOSE
-------
Perform INDEPENDENT evaluation of the trained MARIDA segmentation
model from Step 71 using ONLY the official MARIDA TEST split.

IMPORTANT
---------
Step 72 DOES NOT TRAIN the model.

It only:

    - loads the trained Step 71 model
    - loads the official 359-patch MARIDA test split
    - loads original MARIDA classification masks
    - performs deterministic inference
    - calculates independent test metrics
    - calculates confusion matrix
    - calculates per-class IoU
    - calculates Dice/F1
    - calculates precision and recall
    - saves predictions/statistics
    - saves a complete evaluation audit

SCIENTIFIC SAFETY MODE
----------------------

    NO new scientific labels
    NO negative labels created
    NO modification of original masks
    NO synthetic values
    NO imputation
    NO interpolation
    NO spatial averaging
    NO temporal interpolation
    NO augmentation
    NO shuffling
    NO modification of official splits
    NO training
    NO validation data used
    NO test data used for training

OFFICIAL MARIDA SPLITS
----------------------

Train       : 694
Validation  : 328
Test        : 359

STEP 71 MODEL
-------------

processed_data/
    step71_marida/
        step71_marida_real_segmentation_model.keras

STEP 72 OUTPUT
--------------

processed_data/
    step72_marida/
        step72_marida_independent_evaluation.json
        step72_marida_confusion_matrix.csv
        step72_marida_per_class_metrics.csv
        step72_marida_patch_results.csv
        step72_marida_evaluation_audit.json
        step72_marida_evaluation_summary.json

MARIDA CLASSES
--------------

Class 0 = background / other class according to original MARIDA mask
Class 1 = original MARIDA class
Class 2 = Dense Sargassum
Class 3 = Sparse Sargassum

IMPORTANT
---------

The script does NOT redefine the scientific meaning of classes 0/1.

Classes 2 and 3 are reported specifically because they are the
Sargassum classes identified by Step 71.

The official test masks remain untouched.
"""


from __future__ import annotations

import csv
import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


# ======================================================================
# DEPENDENCY CHECK
# ======================================================================

try:
    import tensorflow as tf
except ImportError:
    print("=" * 78)
    print("FATAL ERROR")
    print("=" * 78)
    print("TensorFlow is not installed.")
    print()
    print("Install with:")
    print("    pip install tensorflow")
    sys.exit(1)


try:
    import rasterio
    from rasterio.io import MemoryFile
except ImportError:
    print("=" * 78)
    print("FATAL ERROR")
    print("=" * 78)
    print("rasterio is not installed.")
    print()
    print("Install with:")
    print("    pip install rasterio")
    sys.exit(1)


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent


# ----------------------------------------------------------------------
# STEP 70
# ----------------------------------------------------------------------

STEP70_DIR = (
    BASE_DIR
    / "processed_data"
    / "step70_marida"
)

STEP70_CSV = (
    STEP70_DIR
    / "step70_marida_real_ml_tensor_batch_loader.csv"
)

STEP70_JSON = (
    STEP70_DIR
    / "step70_marida_real_ml_tensor_batch_loader.json"
)


# ----------------------------------------------------------------------
# STEP 71 MODEL
# ----------------------------------------------------------------------

STEP71_DIR = (
    BASE_DIR
    / "processed_data"
    / "step71_marida"
)

MODEL_PATH = (
    STEP71_DIR
    / "step71_marida_real_segmentation_model.keras"
)


# ----------------------------------------------------------------------
# ORIGINAL MARIDA DATASET
# ----------------------------------------------------------------------

MARIDA_ZIP = (
    BASE_DIR
    / "datasets"
    / "satellite_sargassum"
    / "downloads"
    / "MARIDA.zip"
)


# ----------------------------------------------------------------------
# STEP 72 OUTPUT
# ----------------------------------------------------------------------

OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "step72_marida"
)

EVALUATION_PATH = (
    OUTPUT_DIR
    / "step72_marida_independent_evaluation.json"
)

CONFUSION_MATRIX_PATH = (
    OUTPUT_DIR
    / "step72_marida_confusion_matrix.csv"
)

PER_CLASS_METRICS_PATH = (
    OUTPUT_DIR
    / "step72_marida_per_class_metrics.csv"
)

PATCH_RESULTS_PATH = (
    OUTPUT_DIR
    / "step72_marida_patch_results.csv"
)

AUDIT_PATH = (
    OUTPUT_DIR
    / "step72_marida_evaluation_audit.json"
)

SUMMARY_PATH = (
    OUTPUT_DIR
    / "step72_marida_evaluation_summary.json"
)


# ======================================================================
# OFFICIAL MARIDA SPLITS
# ======================================================================

EXPECTED_SPLITS = {
    "train": 694,
    "validation": 328,
    "test": 359,
}


# ======================================================================
# EVALUATION CONFIGURATION
# ======================================================================

BATCH_SIZE = 4

RANDOM_SEED = 42

DENSE_SARGASSUM_CLASS = 2

SPARSE_SARGASSUM_CLASS = 3


# ======================================================================
# DISPLAY HELPERS
# ======================================================================

def banner(title: str) -> None:

    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def fail(message: str) -> None:

    print()
    print("=" * 78)
    print("FATAL ERROR")
    print("=" * 78)
    print(message)
    print()

    sys.exit(1)


# ======================================================================
# CHECK INPUT FILES
# ======================================================================

def validate_required_files() -> None:

    if not STEP70_CSV.exists():

        fail(
            "Step 70 CSV was not found:\n"
            f"{STEP70_CSV}"
        )

    if not STEP70_JSON.exists():

        fail(
            "Step 70 JSON was not found:\n"
            f"{STEP70_JSON}"
        )

    if not MODEL_PATH.exists():

        fail(
            "Step 71 trained model was not found:\n"
            f"{MODEL_PATH}"
        )

    if not MARIDA_ZIP.exists():

        fail(
            "MARIDA.zip was not found:\n"
            f"{MARIDA_ZIP}"
        )


# ======================================================================
# LOAD STEP 70 MANIFEST
# ======================================================================

def load_step70() -> List[Dict[str, str]]:

    banner("1. LOADING STEP 70 MANIFEST")

    rows: List[Dict[str, str]] = []

    with STEP70_CSV.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        if reader.fieldnames is None:

            fail(
                "Step 70 CSV has no header."
            )

        for row in reader:

            rows.append(dict(row))

    print(
        f"Step 70 rows loaded: {len(rows):,}"
    )

    if len(rows) != 1381:

        fail(
            "Unexpected Step 70 row count.\n"
            "Expected: 1,381\n"
            f"Found:    {len(rows):,}"
        )

    return rows


# ======================================================================
# VALIDATE STEP 70 MANIFEST
# ======================================================================

def validate_step70(
    rows: List[Dict[str, str]]
) -> None:

    banner("2. VALIDATING STEP 70 MANIFEST")

    required_fields = [

        "patch_id",
        "image_name",
        "image_member",
        "classification_member",
        "confidence_member",
        "split",
        "dense_sargassum_class",
        "sparse_sargassum_class",
        "real_image_reference",
        "real_classification_reference",
        "real_confidence_reference",
        "step69_verified",
    ]

    actual_fields = set(rows[0].keys())

    missing = [
        field
        for field in required_fields
        if field not in actual_fields
    ]

    if missing:

        fail(
            "Missing required Step 70 fields:\n"
            + "\n".join(
                f"  - {field}"
                for field in missing
            )
        )

    for row_number, row in enumerate(
        rows,
        start=2
    ):

        for field in required_fields:

            value = row.get(field)

            if (
                value is None
                or str(value).strip() == ""
            ):

                fail(
                    f"Step 70 row {row_number} "
                    f"has empty field: {field}"
                )

    # --------------------------------------------------------------
    # Validate official split counts
    # --------------------------------------------------------------

    split_counts: Dict[str, int] = {}

    for row in rows:

        split = (
            str(row["split"])
            .strip()
            .lower()
        )

        if split not in EXPECTED_SPLITS:

            fail(
                f"Unexpected split: {split}"
            )

        split_counts[split] = (
            split_counts.get(split, 0) + 1
        )

    print()
    print("Official MARIDA split counts:")

    for split in (
        "train",
        "validation",
        "test"
    ):

        actual = split_counts.get(
            split,
            0
        )

        expected = EXPECTED_SPLITS[split]

        print(
            f"  {split:<12}: "
            f"{actual:>6}"
        )

        if actual != expected:

            fail(
                f"Official split mismatch for "
                f"{split}.\n"
                f"Expected: {expected}\n"
                f"Found:    {actual}"
            )

    # --------------------------------------------------------------
    # Class semantics
    # --------------------------------------------------------------

    dense_classes = {
        str(row["dense_sargassum_class"]).strip()
        for row in rows
    }

    sparse_classes = {
        str(row["sparse_sargassum_class"]).strip()
        for row in rows
    }

    if dense_classes != {"2"}:

        fail(
            "Dense Sargassum class is not 2.\n"
            f"Found: {dense_classes}"
        )

    if sparse_classes != {"3"}:

        fail(
            "Sparse Sargassum class is not 3.\n"
            f"Found: {sparse_classes}"
        )

    print()
    print(
        "PASS: Official MARIDA splits preserved."
    )

    print(
        "PASS: Dense Sargassum class = 2."
    )

    print(
        "PASS: Sparse Sargassum class = 3."
    )


# ======================================================================
# INDEX MARIDA ZIP
# ======================================================================

def index_marida_zip() -> Dict[str, zipfile.ZipInfo]:

    banner("3. INDEXING ORIGINAL MARIDA DATASET")

    members: Dict[str, zipfile.ZipInfo] = {}

    with zipfile.ZipFile(
        MARIDA_ZIP,
        "r"
    ) as z:

        for info in z.infolist():

            if not info.is_dir():

                members[info.filename] = info

    print(
        f"ZIP members indexed: {len(members):,}"
    )

    if not members:

        fail(
            "MARIDA.zip contains no files."
        )

    print(
        "PASS: MARIDA.zip indexed read-only."
    )

    return members


# ======================================================================
# VALIDATE TEST MEMBERS
# ======================================================================

def validate_test_members(
    test_rows: List[Dict[str, str]],
    members: Dict[str, zipfile.ZipInfo]
) -> None:

    banner(
        "4. VERIFYING OFFICIAL TEST REFERENCES"
    )

    for row_number, row in enumerate(
        test_rows,
        start=1
    ):

        image_member = row[
            "image_member"
        ]

        classification_member = row[
            "classification_member"
        ]

        confidence_member = row[
            "confidence_member"
        ]

        if image_member not in members:

            fail(
                "Test image not found:\n"
                f"{image_member}\n"
                f"Test row: {row_number}"
            )

        if classification_member not in members:

            fail(
                "Test classification mask not found:\n"
                f"{classification_member}\n"
                f"Test row: {row_number}"
            )

        if confidence_member not in members:

            fail(
                "Test confidence mask not found:\n"
                f"{confidence_member}\n"
                f"Test row: {row_number}"
            )

    print(
        f"PASS: All {len(test_rows):,} "
        "official test image references verified."
    )

    print(
        f"PASS: All {len(test_rows):,} "
        "official test classification masks verified."
    )

    print(
        f"PASS: All {len(test_rows):,} "
        "official test confidence masks verified."
    )

    print(
        "PASS: No alternate files substituted."
    )


# ======================================================================
# READ RASTER FROM ZIP
# ======================================================================

def read_raster_from_zip(
    z: zipfile.ZipFile,
    member: str
) -> np.ndarray:

    raw = z.read(member)

    with MemoryFile(raw) as memfile:

        with memfile.open() as dataset:

            array = dataset.read()

    return array


# ======================================================================
# NORMALIZE IMAGE
# ======================================================================

def normalize_image(
    image: np.ndarray
) -> np.ndarray:

    image = np.asarray(image)

    if image.ndim != 3:

        raise ValueError(
            "Expected image shape "
            "(bands,height,width), "
            f"got {image.shape}"
        )

    image = image.astype(
        np.float32
    )

    bands = []

    for band_index in range(
        image.shape[0]
    ):

        band = image[band_index]

        finite = np.isfinite(band)

        if not np.any(finite):

            normalized = np.zeros_like(
                band,
                dtype=np.float32
            )

        else:

            values = band[finite]

            minimum = np.min(values)

            maximum = np.max(values)

            if maximum > minimum:

                normalized = (
                    (band - minimum)
                    / (maximum - minimum)
                )

            else:

                normalized = np.zeros_like(
                    band,
                    dtype=np.float32
                )

            normalized = np.nan_to_num(
                normalized,
                nan=0.0,
                posinf=1.0,
                neginf=0.0
            )

        bands.append(normalized)

    result = np.stack(
        bands,
        axis=0
    )

    result = np.transpose(
        result,
        (1, 2, 0)
    )

    return result.astype(
        np.float32
    )


# ======================================================================
# READ CLASSIFICATION MASK
# ======================================================================

def read_classification_mask(
    z: zipfile.ZipFile,
    member: str
) -> np.ndarray:

    mask = read_raster_from_zip(
        z,
        member
    )

    if mask.ndim == 3:

        if mask.shape[0] != 1:

            raise ValueError(
                "Classification mask has "
                f"unexpected shape: {mask.shape}"
            )

        mask = mask[0]

    elif mask.ndim != 2:

        raise ValueError(
            "Classification mask must be "
            "2D or single-band 3D."
        )

    return mask.astype(
        np.int32
    )


# ======================================================================
# BUILD TEST BATCH
# ======================================================================

def load_test_batch(
    z: zipfile.ZipFile,
    rows: List[Dict[str, str]]
) -> Tuple[np.ndarray, np.ndarray]:

    images = []

    masks = []

    for row in rows:

        image = read_raster_from_zip(
            z,
            row["image_member"]
        )

        mask = read_classification_mask(
            z,
            row["classification_member"]
        )

        image = normalize_image(
            image
        )

        if image.shape[:2] != mask.shape:

            raise ValueError(
                "Image/mask dimension mismatch.\n"
                f"Patch: {row['patch_id']}\n"
                f"Image: {image.shape}\n"
                f"Mask: {mask.shape}"
            )

        images.append(image)

        masks.append(mask)

    return (
        np.stack(images).astype(
            np.float32
        ),
        np.stack(masks).astype(
            np.int32
        )
    )


# ======================================================================
# DETERMINE MODEL CLASSES
# ======================================================================

def get_number_of_classes(
    model: tf.keras.Model
) -> int:

    output_shape = model.output_shape

    if isinstance(output_shape, list):

        output_shape = output_shape[0]

    number_of_classes = int(
        output_shape[-1]
    )

    if number_of_classes <= 1:

        fail(
            "The Step 71 model has an invalid "
            "number of output classes:\n"
            f"{number_of_classes}"
        )

    return number_of_classes


# ======================================================================
# CONFUSION MATRIX UPDATE
# ======================================================================

def update_confusion_matrix(
    confusion: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    number_of_classes: int
) -> None:

    truth = truth.reshape(-1)

    prediction = prediction.reshape(-1)

    valid = (
        (truth >= 0)
        & (truth < number_of_classes)
        & (prediction >= 0)
        & (prediction < number_of_classes)
    )

    truth = truth[valid]

    prediction = prediction[valid]

    encoded = (
        truth * number_of_classes
        + prediction
    )

    counts = np.bincount(
        encoded,
        minlength=(
            number_of_classes
            * number_of_classes
        )
    )

    confusion += counts.reshape(
        number_of_classes,
        number_of_classes
    )


# ======================================================================
# CALCULATE CLASS METRICS
# ======================================================================

def calculate_class_metrics(
    confusion: np.ndarray
) -> List[Dict[str, object]]:

    number_of_classes = confusion.shape[0]

    results = []

    total_pixels = int(
        np.sum(confusion)
    )

    for class_id in range(
        number_of_classes
    ):

        true_positive = int(
            confusion[class_id, class_id]
        )

        false_positive = int(
            np.sum(confusion[:, class_id])
            - true_positive
        )

        false_negative = int(
            np.sum(confusion[class_id, :])
            - true_positive
        )

        true_negative = int(
            total_pixels
            - true_positive
            - false_positive
            - false_negative
        )

        denominator_iou = (
            true_positive
            + false_positive
            + false_negative
        )

        denominator_precision = (
            true_positive
            + false_positive
        )

        denominator_recall = (
            true_positive
            + false_negative
        )

        denominator_dice = (
            2 * true_positive
            + false_positive
            + false_negative
        )

        if denominator_iou > 0:

            iou = (
                true_positive
                / denominator_iou
            )

        else:

            iou = None

        if denominator_precision > 0:

            precision = (
                true_positive
                / denominator_precision
            )

        else:

            precision = None

        if denominator_recall > 0:

            recall = (
                true_positive
                / denominator_recall
            )

        else:

            recall = None

        if denominator_dice > 0:

            dice = (
                2 * true_positive
                / denominator_dice
            )

        else:

            dice = None

        accuracy_denominator = (
            true_positive
            + true_negative
            + false_positive
            + false_negative
        )

        if accuracy_denominator > 0:

            accuracy = (
                true_positive
                + true_negative
            ) / accuracy_denominator

        else:

            accuracy = None

        results.append(
            {
                "class_id": class_id,
                "true_positive": true_positive,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "true_negative": true_negative,
                "precision": precision,
                "recall": recall,
                "iou": iou,
                "dice_f1": dice,
                "accuracy": accuracy,
            }
        )

    return results


# ======================================================================
# SAVE CONFUSION MATRIX
# ======================================================================

def save_confusion_matrix(
    confusion: np.ndarray
) -> None:

    number_of_classes = confusion.shape[0]

    with CONFUSION_MATRIX_PATH.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.writer(f)

        header = [
            "true_class"
        ] + [
            f"predicted_class_{i}"
            for i in range(number_of_classes)
        ]

        writer.writerow(header)

        for class_id in range(
            number_of_classes
        ):

            writer.writerow(
                [
                    class_id
                ]
                + [
                    int(
                        confusion[
                            class_id,
                            predicted_id
                        ]
                    )
                    for predicted_id in range(
                        number_of_classes
                    )
                ]
            )

    print(
        "Confusion matrix written:"
    )

    print(
        CONFUSION_MATRIX_PATH
    )


# ======================================================================
# SAVE CLASS METRICS
# ======================================================================

def save_class_metrics(
    metrics: List[Dict[str, object]]
) -> None:

    fields = [
        "class_id",
        "true_positive",
        "false_positive",
        "false_negative",
        "true_negative",
        "precision",
        "recall",
        "iou",
        "dice_f1",
        "accuracy",
    ]

    with PER_CLASS_METRICS_PATH.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        for row in metrics:

            writer.writerow(row)

    print(
        "Per-class metrics written:"
    )

    print(
        PER_CLASS_METRICS_PATH
    )


# ======================================================================
# SAVE PATCH RESULTS
# ======================================================================

def save_patch_results(
    patch_results: List[Dict[str, object]]
) -> None:

    fields = [
        "patch_id",
        "split",
        "height",
        "width",
        "bands",
        "ground_truth_pixels",
        "predicted_pixels",
        "correct_pixels",
        "pixel_accuracy",
        "dense_sargassum_true_pixels",
        "dense_sargassum_predicted_pixels",
        "sparse_sargassum_true_pixels",
        "sparse_sargassum_predicted_pixels",
    ]

    with PATCH_RESULTS_PATH.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        for row in patch_results:

            writer.writerow(row)

    print(
        "Patch-level results written:"
    )

    print(
        PATCH_RESULTS_PATH
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner("SARGAWATCH STEP 72")

    print(
        "MARIDA INDEPENDENT TEST EVALUATION"
    )

    print()
    print(
        "SCIENTIFIC SAFETY MODE"
    )

    print()

    print(
        "  OFFICIAL MARIDA TEST SPLIT ONLY"
    )

    print(
        "  REAL MARIDA IMAGES"
    )

    print(
        "  ORIGINAL CLASSIFICATION MASKS"
    )

    print(
        "  TRAINED STEP 71 MODEL"
    )

    print(
        "  NO TRAINING"
    )

    print(
        "  NO NEW LABELS"
    )

    print(
        "  NO NEGATIVE LABEL CREATION"
    )

    print(
        "  NO SYNTHETIC DATA"
    )

    print(
        "  NO IMPUTATION"
    )

    print(
        "  NO INTERPOLATION"
    )

    print(
        "  NO SPATIAL AVERAGING"
    )

    print(
        "  NO TEMPORAL INTERPOLATION"
    )

    print(
        "  NO AUGMENTATION"
    )

    print(
        "  NO SHUFFLING"
    )

    print(
        "  NO SPLIT MODIFICATION"
    )

    print()

    np.random.seed(
        RANDOM_SEED
    )

    tf.random.set_seed(
        RANDOM_SEED
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ==================================================================
    # INPUT CHECK
    # ==================================================================

    banner(
        "0. CHECKING INPUT FILES"
    )

    validate_required_files()

    print(
        "PASS: Step 70 manifest found."
    )

    print(
        "PASS: Step 71 trained model found."
    )

    print(
        "PASS: Original MARIDA.zip found."
    )

    # ==================================================================
    # LOAD MANIFEST
    # ==================================================================

    rows = load_step70()

    validate_step70(
        rows
    )

    # ==================================================================
    # EXTRACT TEST SPLIT
    # ==================================================================

    banner(
        "5. SELECTING OFFICIAL TEST SPLIT"
    )

    test_rows = [
        row
        for row in rows
        if row["split"]
        .strip()
        .lower()
        == "test"
    ]

    train_rows = [
        row
        for row in rows
        if row["split"]
        .strip()
        .lower()
        == "train"
    ]

    validation_rows = [
        row
        for row in rows
        if row["split"]
        .strip()
        .lower()
        == "validation"
    ]

    print(
        f"Training rows available:     "
        f"{len(train_rows):,}"
    )

    print(
        f"Validation rows available:   "
        f"{len(validation_rows):,}"
    )

    print(
        f"Official test rows selected: "
        f"{len(test_rows):,}"
    )

    if len(test_rows) != 359:

        fail(
            "Official test split must contain "
            "exactly 359 patches.\n"
            f"Found: {len(test_rows):,}"
        )

    print()
    print(
        "PASS: Exactly 359 official MARIDA "
        "test patches selected."
    )

    print(
        "PASS: Training split will NOT be used."
    )

    print(
        "PASS: Validation split will NOT be used."
    )

    # ==================================================================
    # ZIP INDEX
    # ==================================================================

    members = index_marida_zip()

    validate_test_members(
        test_rows,
        members
    )

    # ==================================================================
    # LOAD TRAINED MODEL
    # ==================================================================

    banner(
        "6. LOADING TRAINED STEP 71 MODEL"
    )

    print(
        "Loading:"
    )

    print(
        MODEL_PATH
    )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print()
    print(
        "PASS: Step 71 trained model loaded."
    )

    number_of_classes = get_number_of_classes(
        model
    )

    print(
        f"Model output classes: "
        f"{number_of_classes}"
    )

    if number_of_classes <= SPARSE_SARGASSUM_CLASS:

        fail(
            "Model does not contain the required "
            "MARIDA Sargassum class IDs 2 and 3."
        )

    # ==================================================================
    # EVALUATION
    # ==================================================================

    banner(
        "7. INDEPENDENT TEST EVALUATION"
    )

    print(
        "Official test patches:"
        f" {len(test_rows):,}"
    )

    print(
        "Batch size:"
        f" {BATCH_SIZE}"
    )

    print()
    print(
        "Starting independent inference..."
    )

    confusion_matrix = np.zeros(
        (
            number_of_classes,
            number_of_classes
        ),
        dtype=np.int64
    )

    patch_results = []

    total_pixels = 0

    total_correct = 0

    test_batch_count = int(
        np.ceil(
            len(test_rows)
            / BATCH_SIZE
        )
    )

    with zipfile.ZipFile(
        MARIDA_ZIP,
        "r"
    ) as z:

        for batch_start in range(
            0,
            len(test_rows),
            BATCH_SIZE
        ):

            batch_end = min(
                batch_start + BATCH_SIZE,
                len(test_rows)
            )

            batch_rows = test_rows[
                batch_start:batch_end
            ]

            images, masks = load_test_batch(
                z,
                batch_rows
            )

            predictions = model.predict(
                images,
                verbose=0
            )

            predicted_masks = np.argmax(
                predictions,
                axis=-1
            ).astype(
                np.int32
            )

            update_confusion_matrix(
                confusion=confusion_matrix,
                truth=masks,
                prediction=predicted_masks,
                number_of_classes=number_of_classes
            )

            # ----------------------------------------------------------
            # PATCH METRICS
            # ----------------------------------------------------------

            for local_index, row in enumerate(
                batch_rows
            ):

                truth = masks[
                    local_index
                ]

                prediction = predicted_masks[
                    local_index
                ]

                pixels = truth.size

                correct = int(
                    np.sum(
                        truth == prediction
                    )
                )

                pixel_accuracy = (
                    correct / pixels
                    if pixels > 0
                    else None
                )

                dense_true = int(
                    np.sum(
                        truth
                        == DENSE_SARGASSUM_CLASS
                    )
                )

                dense_predicted = int(
                    np.sum(
                        prediction
                        == DENSE_SARGASSUM_CLASS
                    )
                )

                sparse_true = int(
                    np.sum(
                        truth
                        == SPARSE_SARGASSUM_CLASS
                    )
                )

                sparse_predicted = int(
                    np.sum(
                        prediction
                        == SPARSE_SARGASSUM_CLASS
                    )
                )

                patch_results.append(
                    {
                        "patch_id":
                            row["patch_id"],

                        "split":
                            row["split"],

                        "height":
                            int(truth.shape[0]),

                        "width":
                            int(truth.shape[1]),

                        "bands":
                            int(images.shape[3]),

                        "ground_truth_pixels":
                            int(pixels),

                        "predicted_pixels":
                            int(pixels),

                        "correct_pixels":
                            int(correct),

                        "pixel_accuracy":
                            pixel_accuracy,

                        "dense_sargassum_true_pixels":
                            dense_true,

                        "dense_sargassum_predicted_pixels":
                            dense_predicted,

                        "sparse_sargassum_true_pixels":
                            sparse_true,

                        "sparse_sargassum_predicted_pixels":
                            sparse_predicted,
                    }
                )

                total_pixels += pixels

                total_correct += correct

            completed_batches = (
                batch_start // BATCH_SIZE
                + 1
            )

            if (
                completed_batches % 10 == 0
                or completed_batches
                == test_batch_count
            ):

                print(
                    f"Evaluated test batches: "
                    f"{completed_batches:,}/"
                    f"{test_batch_count:,}"
                )

    print()
    print(
        "PASS: Independent inference completed."
    )

    print(
        f"Evaluated test patches: "
        f"{len(patch_results):,}"
    )

    # ==================================================================
    # METRICS
    # ==================================================================

    banner(
        "8. CALCULATING INDEPENDENT TEST METRICS"
    )

    class_metrics = calculate_class_metrics(
        confusion_matrix
    )

    if total_pixels > 0:

        overall_pixel_accuracy = (
            total_correct
            / total_pixels
        )

    else:

        overall_pixel_accuracy = None

    valid_ious = [
        row["iou"]
        for row in class_metrics
        if row["iou"] is not None
    ]

    valid_dice = [
        row["dice_f1"]
        for row in class_metrics
        if row["dice_f1"] is not None
    ]

    macro_iou = (
        float(np.mean(valid_ious))
        if valid_ious
        else None
    )

    macro_dice = (
        float(np.mean(valid_dice))
        if valid_dice
        else None
    )

    print()
    print(
        f"Overall test pixel accuracy: "
        f"{overall_pixel_accuracy:.6f}"
    )

    if macro_iou is not None:

        print(
            f"Macro IoU: "
            f"{macro_iou:.6f}"
        )

    if macro_dice is not None:

        print(
            f"Macro Dice/F1: "
            f"{macro_dice:.6f}"
        )

    print()
    print(
        "Sargassum class metrics:"
    )

    for class_id in (
        DENSE_SARGASSUM_CLASS,
        SPARSE_SARGASSUM_CLASS
    ):

        row = class_metrics[
            class_id
        ]

        print()

        print(
            f"Class {class_id}"
        )

        print(
            f"  Precision: "
            f"{row['precision']}"
        )

        print(
            f"  Recall:    "
            f"{row['recall']}"
        )

        print(
            f"  IoU:       "
            f"{row['iou']}"
        )

        print(
            f"  Dice/F1:   "
            f"{row['dice_f1']}"
        )

    # ==================================================================
    # SAVE RESULTS
    # ==================================================================

    banner(
        "9. SAVING INDEPENDENT EVALUATION RESULTS"
    )

    save_confusion_matrix(
        confusion_matrix
    )

    save_class_metrics(
        class_metrics
    )

    save_patch_results(
        patch_results
    )

    # ==================================================================
    # BUILD EVALUATION JSON
    # ==================================================================

    evaluation = {

        "step": 72,

        "status":
            "COMPLETED",

        "purpose":
            "Independent evaluation of the "
            "trained MARIDA segmentation model",

        "input_step":
            71,

        "model_path":
            str(MODEL_PATH),

        "source":
            "Original MARIDA.zip",

        "official_test_split":
            True,

        "test_patches":
            len(test_rows),

        "expected_test_patches":
            359,

        "training_used":
            False,

        "validation_used":
            False,

        "new_labels_created":
            False,

        "negative_labels_created":
            False,

        "synthetic_data":
            False,

        "imputation":
            False,

        "interpolation":
            False,

        "spatial_averaging":
            False,

        "temporal_interpolation":
            False,

        "augmentation":
            False,

        "shuffling":
            False,

        "split_modified":
            False,

        "test_used_for_training":
            False,

        "test_used_for_validation":
            False,

        "number_of_model_classes":
            number_of_classes,

        "dense_sargassum_class":
            DENSE_SARGASSUM_CLASS,

        "sparse_sargassum_class":
            SPARSE_SARGASSUM_CLASS,

        "total_test_pixels":
            int(total_pixels),

        "total_correct_pixels":
            int(total_correct),

        "overall_pixel_accuracy":
            overall_pixel_accuracy,

        "macro_iou":
            macro_iou,

        "macro_dice_f1":
            macro_dice,

        "per_class_metrics":
            class_metrics,

        "confusion_matrix":
            confusion_matrix.tolist(),

        "evaluation_completed":
            True,
    }

    with EVALUATION_PATH.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            evaluation,
            f,
            indent=2
        )

    print()
    print(
        "Independent evaluation JSON written:"
    )

    print(
        EVALUATION_PATH
    )

    # ==================================================================
    # AUDIT
    # ==================================================================

    audit = {

        "step": 72,

        "status":
            "COMPLETED",

        "evaluation_type":
            "Independent official MARIDA test evaluation",

        "input_step":
            71,

        "source":
            "Original MARIDA.zip",

        "model_source":
            "Step 71 trained model",

        "model_path":
            str(MODEL_PATH),

        "official_train_split":
            694,

        "official_validation_split":
            328,

        "official_test_split":
            359,

        "test_patches_evaluated":
            len(test_rows),

        "training_performed":
            False,

        "validation_performed":
            False,

        "test_used_for_training":
            False,

        "test_used_for_validation":
            False,

        "new_labels_created":
            False,

        "negative_labels_created":
            False,

        "synthetic_values":
            False,

        "imputation":
            False,

        "interpolation":
            False,

        "spatial_averaging":
            False,

        "temporal_interpolation":
            False,

        "augmentation":
            False,

        "shuffling":
            False,

        "official_split_modified":
            False,

        "original_masks_modified":
            False,

        "overall_pixel_accuracy":
            overall_pixel_accuracy,

        "macro_iou":
            macro_iou,

        "macro_dice_f1":
            macro_dice,

        "confusion_matrix_path":
            str(CONFUSION_MATRIX_PATH),

        "per_class_metrics_path":
            str(PER_CLASS_METRICS_PATH),

        "patch_results_path":
            str(PATCH_RESULTS_PATH),

        "evaluation_path":
            str(EVALUATION_PATH),

        "independent_evaluation_completed":
            True,
    }

    with AUDIT_PATH.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            audit,
            f,
            indent=2
        )

    print()
    print(
        "Evaluation audit written:"
    )

    print(
        AUDIT_PATH
    )

    # ==================================================================
    # SUMMARY
    # ==================================================================

    summary = {

        "step": 72,

        "status":
            "COMPLETED",

        "purpose":
            "Independent MARIDA test evaluation",

        "model":
            "SARGAWATCH_MARIDA_UNet",

        "model_path":
            str(MODEL_PATH),

        "official_test_patches":
            359,

        "evaluated_test_patches":
            len(test_rows),

        "overall_pixel_accuracy":
            overall_pixel_accuracy,

        "macro_iou":
            macro_iou,

        "macro_dice_f1":
            macro_dice,

        "dense_sargassum_class":
            DENSE_SARGASSUM_CLASS,

        "sparse_sargassum_class":
            SPARSE_SARGASSUM_CLASS,

        "test_used_for_training":
            False,

        "test_used_for_validation":
            False,

        "training_performed":
            False,

        "new_labels_created":
            False,

        "synthetic_data":
            False,

        "evaluation_completed":
            True,

        "next_step":
            "Review independent test metrics before "
            "integrating the MARIDA model into the "
            "SARGAWATCH inference pipeline."
    }

    with SUMMARY_PATH.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )

    print()
    print(
        "Evaluation summary written:"
    )

    print(
        SUMMARY_PATH
    )

    # ==================================================================
    # FINAL
    # ==================================================================

    banner(
        "STEP 72 COMPLETED SUCCESSFULLY"
    )

    print(
        "INDEPENDENT MARIDA TEST EVALUATION COMPLETED"
    )

    print()

    print(
        f"Official test patches: "
        f"{len(test_rows):,}"
    )

    print(
        f"Test patches evaluated: "
        f"{len(patch_results):,}"
    )

    print()

    print(
        f"Overall pixel accuracy: "
        f"{overall_pixel_accuracy:.6f}"
    )

    if macro_iou is not None:

        print(
            f"Macro IoU: "
            f"{macro_iou:.6f}"
        )

    if macro_dice is not None:

        print(
            f"Macro Dice/F1: "
            f"{macro_dice:.6f}"
        )

    print()

    print(
        "TRAINED MODEL:"
    )

    print(
        MODEL_PATH
    )

    print()

    print(
        "EVALUATION:"
    )

    print(
        EVALUATION_PATH
    )

    print()

    print(
        "CONFUSION MATRIX:"
    )

    print(
        CONFUSION_MATRIX_PATH
    )

    print()

    print(
        "PER-CLASS METRICS:"
    )

    print(
        PER_CLASS_METRICS_PATH
    )

    print()

    print(
        "PATCH RESULTS:"
    )

    print(
        PATCH_RESULTS_PATH
    )

    print()

    print(
        "EVALUATION AUDIT:"
    )

    print(
        AUDIT_PATH
    )

    print()

    print(
        "EVALUATION SUMMARY:"
    )

    print(
        SUMMARY_PATH
    )

    print()

    print(
        "SCIENTIFIC SAFETY:"
    )

    print(
        "  Original MARIDA masks preserved."
    )

    print(
        "  Official test split preserved."
    )

    print(
        "  Test set was not used for training."
    )

    print(
        "  Test set was not used for validation."
    )

    print(
        "  No new labels created."
    )

    print(
        "  No synthetic data created."
    )

    print(
        "  No augmentation performed."
    )

    print(
        "  No shuffling performed."
    )

    print()

    print(
        "NEXT STEP:"
    )

    print(
        "Review the independent MARIDA test "
        "metrics before model integration."
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    main()