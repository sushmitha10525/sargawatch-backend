
"""
======================================================================
SARGAWATCH STEP 73
======================================================================

MARIDA MODEL DIAGNOSTIC

PURPOSE
-------
Diagnose why the Step 71 MARIDA segmentation model achieved very high
overall pixel accuracy but zero recall for:

    Class 2 = Dense Sargassum
    Class 3 = Sparse Sargassum

This step is READ-ONLY with respect to the original MARIDA dataset.

INPUTS
------
Step 70:
    processed_data/step70_marida/
        step70_marida_real_ml_tensor_batch_loader.csv

Step 71:
    processed_data/step71_marida/
        step71_marida_real_segmentation_model.keras

Step 72:
    processed_data/step72_marida/
        step72_marida_confusion_matrix.csv
        step72_marida_per_class_metrics.csv
        step72_marida_patch_results.csv
        step72_marida_independent_evaluation.json

Original:
    datasets/satellite_sargassum/downloads/MARIDA.zip

OFFICIAL TEST SET
-----------------
359 patches only.

This step does NOT:

    - train
    - retrain
    - modify the model
    - modify MARIDA.zip
    - create labels
    - create negative labels
    - create synthetic data
    - impute
    - interpolate
    - spatially average
    - temporally interpolate
    - augment
    - shuffle
    - modify official splits

This step DOES:

    - inspect the official test masks
    - run inference using the already-trained Step 71 model
    - compare true versus predicted class distributions
    - calculate confusion statistics
    - calculate Sargassum presence statistics
    - diagnose background/class imbalance behavior
    - identify whether the model is collapsing toward dominant classes
    - save a complete diagnostic audit

IMPORTANT
---------
A high pixel accuracy alone is NOT considered sufficient evidence
that the model detects Sargassum successfully.

Class 2 and Class 3 detection are specifically inspected.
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
    print("Run:")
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
    print("Run:")
    print("    pip install rasterio")
    sys.exit(1)


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

STEP70_DIR = (
    BASE_DIR
    / "processed_data"
    / "step70_marida"
)

STEP70_CSV = (
    STEP70_DIR
    / "step70_marida_real_ml_tensor_batch_loader.csv"
)

STEP71_DIR = (
    BASE_DIR
    / "processed_data"
    / "step71_marida"
)

MODEL_PATH = (
    STEP71_DIR
    / "step71_marida_real_segmentation_model.keras"
)

STEP72_DIR = (
    BASE_DIR
    / "processed_data"
    / "step72_marida"
)

STEP72_CONFUSION = (
    STEP72_DIR
    / "step72_marida_confusion_matrix.csv"
)

STEP72_METRICS = (
    STEP72_DIR
    / "step72_marida_per_class_metrics.csv"
)

STEP72_PATCHES = (
    STEP72_DIR
    / "step72_marida_patch_results.csv"
)

STEP72_EVALUATION = (
    STEP72_DIR
    / "step72_marida_independent_evaluation.json"
)

MARIDA_ZIP = (
    BASE_DIR
    / "datasets"
    / "satellite_sargassum"
    / "downloads"
    / "MARIDA.zip"
)

OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "step73_marida"
)

DIAGNOSTIC_JSON = (
    OUTPUT_DIR
    / "step73_marida_model_diagnostic.json"
)

CLASS_DISTRIBUTION_CSV = (
    OUTPUT_DIR
    / "step73_marida_class_distribution.csv"
)

PATCH_DIAGNOSTIC_CSV = (
    OUTPUT_DIR
    / "step73_marida_patch_diagnostic.csv"
)

CONFUSION_SUMMARY_CSV = (
    OUTPUT_DIR
    / "step73_marida_confusion_summary.csv"
)

AUDIT_JSON = (
    OUTPUT_DIR
    / "step73_marida_diagnostic_audit.json"
)

SUMMARY_JSON = (
    OUTPUT_DIR
    / "step73_marida_diagnostic_summary.json"
)

TEST_EXPECTED = 359
BATCH_SIZE = 4

DENSE_CLASS = 2
SPARSE_CLASS = 3

SARGASSUM_CLASSES = (
    DENSE_CLASS,
    SPARSE_CLASS,
)


# ======================================================================
# HELPERS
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


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        reader = csv.DictReader(f)

        if reader.fieldnames is None:
            fail(f"CSV has no header:\n{path}")

        return [dict(row) for row in reader]


# ======================================================================
# CHECK INPUT FILES
# ======================================================================

def validate_files() -> None:

    banner("0. CHECKING INPUT FILES")

    required = [
        STEP70_CSV,
        MODEL_PATH,
        STEP72_CONFUSION,
        STEP72_METRICS,
        STEP72_PATCHES,
        STEP72_EVALUATION,
        MARIDA_ZIP,
    ]

    for path in required:

        if not path.exists():
            fail(
                "Required file not found:\n"
                f"{path}"
            )

        print(
            f"PASS: {path.name}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ======================================================================
# LOAD STEP 70
# ======================================================================

def load_manifest() -> List[Dict[str, str]]:

    banner("1. LOADING STEP 70 MANIFEST")

    rows = read_csv(STEP70_CSV)

    print(
        f"Manifest rows: {len(rows):,}"
    )

    if len(rows) != 1381:
        fail(
            "Unexpected Step 70 row count.\n"
            "Expected: 1381\n"
            f"Found:    {len(rows)}"
        )

    return rows


# ======================================================================
# SELECT TEST SPLIT
# ======================================================================

def select_test_rows(
    rows: List[Dict[str, str]]
) -> List[Dict[str, str]]:

    banner("2. SELECTING OFFICIAL TEST SPLIT")

    train = [
        row for row in rows
        if row["split"].strip().lower() == "train"
    ]

    validation = [
        row for row in rows
        if row["split"].strip().lower() == "validation"
    ]

    test = [
        row for row in rows
        if row["split"].strip().lower() == "test"
    ]

    print(
        f"Training rows available:     {len(train):,}"
    )

    print(
        f"Validation rows available:   {len(validation):,}"
    )

    print(
        f"Official test rows selected: {len(test):,}"
    )

    if len(test) != TEST_EXPECTED:
        fail(
            "Official test split count mismatch.\n"
            f"Expected: {TEST_EXPECTED}\n"
            f"Found:    {len(test)}"
        )

    print(
        "PASS: Exactly 359 official test patches selected."
    )

    print(
        "PASS: Training and validation rows excluded."
    )

    return test


# ======================================================================
# ZIP INDEX
# ======================================================================

def index_zip() -> Dict[str, zipfile.ZipInfo]:

    banner("3. INDEXING ORIGINAL MARIDA DATASET")

    members = {}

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
            "MARIDA.zip contains no readable members."
        )

    print(
        "PASS: Original MARIDA.zip indexed read-only."
    )

    return members


# ======================================================================
# RASTER READER
# ======================================================================

def read_raster(
    z: zipfile.ZipFile,
    member: str
) -> np.ndarray:

    raw = z.read(member)

    with MemoryFile(raw) as memfile:

        with memfile.open() as dataset:

            return dataset.read()


# ======================================================================
# IMAGE NORMALIZATION
# ======================================================================

def normalize_image(
    image: np.ndarray
) -> np.ndarray:

    image = np.asarray(image).astype(
        np.float32
    )

    if image.ndim != 3:
        raise ValueError(
            f"Unexpected image shape: {image.shape}"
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
# MASK READER
# ======================================================================

def read_mask(
    z: zipfile.ZipFile,
    member: str
) -> np.ndarray:

    mask = read_raster(
        z,
        member
    )

    if mask.ndim == 3:

        if mask.shape[0] != 1:
            raise ValueError(
                f"Unexpected mask shape: {mask.shape}"
            )

        mask = mask[0]

    elif mask.ndim != 2:

        raise ValueError(
            f"Unexpected mask shape: {mask.shape}"
        )

    return mask.astype(
        np.int32
    )


# ======================================================================
# CLASS DISTRIBUTION
# ======================================================================

def analyze_true_distribution(
    test_rows: List[Dict[str, str]]
) -> Tuple[Dict[int, int], Dict[str, Dict[str, int]]]:

    banner(
        "4. ANALYZING TRUE TEST-SET CLASS DISTRIBUTION"
    )

    class_pixels: Dict[int, int] = {}

    patch_stats: Dict[str, Dict[str, int]] = {}

    with zipfile.ZipFile(
        MARIDA_ZIP,
        "r"
    ) as z:

        for index, row in enumerate(
            test_rows,
            start=1
        ):

            mask = read_mask(
                z,
                row["classification_member"]
            )

            values, counts = np.unique(
                mask,
                return_counts=True
            )

            local = {
                "total_pixels": int(mask.size),
                "dense_pixels": int(
                    np.sum(mask == DENSE_CLASS)
                ),
                "sparse_pixels": int(
                    np.sum(mask == SPARSE_CLASS)
                ),
            }

            local["sargassum_pixels"] = (
                local["dense_pixels"]
                + local["sparse_pixels"]
            )

            local["has_dense"] = int(
                local["dense_pixels"] > 0
            )

            local["has_sparse"] = int(
                local["sparse_pixels"] > 0
            )

            local["has_sargassum"] = int(
                local["sargassum_pixels"] > 0
            )

            patch_stats[
                row["patch_id"]
            ] = local

            for value, count in zip(
                values,
                counts
            ):

                value = int(value)
                count = int(count)

                class_pixels[value] = (
                    class_pixels.get(value, 0)
                    + count
                )

            if index % 50 == 0 or index == len(test_rows):

                print(
                    f"Analyzed true masks: "
                    f"{index:,}/{len(test_rows):,}"
                )

    print()
    print("TRUE TEST CLASS DISTRIBUTION")

    total = sum(class_pixels.values())

    for class_id in sorted(class_pixels):

        count = class_pixels[class_id]

        percentage = (
            100.0 * count / total
            if total
            else 0.0
        )

        print(
            f"Class {class_id:<3}: "
            f"{count:,} pixels "
            f"({percentage:.4f}%)"
        )

    dense_patches = sum(
        item["has_dense"]
        for item in patch_stats.values()
    )

    sparse_patches = sum(
        item["has_sparse"]
        for item in patch_stats.values()
    )

    sargassum_patches = sum(
        item["has_sargassum"]
        for item in patch_stats.values()
    )

    print()
    print(
        f"Test patches containing Dense Sargassum: "
        f"{dense_patches:,}"
    )

    print(
        f"Test patches containing Sparse Sargassum: "
        f"{sparse_patches:,}"
    )

    print(
        f"Test patches containing any Sargassum: "
        f"{sargassum_patches:,}"
    )

    return (
        class_pixels,
        patch_stats
    )


# ======================================================================
# MODEL PREDICTION
# ======================================================================

def run_predictions(
    test_rows: List[Dict[str, str]],
    model: tf.keras.Model
) -> Tuple[
    Dict[int, int],
    Dict[int, int],
    Dict[int, Dict[int, int]],
    List[Dict[str, object]]
]:

    banner(
        "5. RUNNING READ-ONLY TEST INFERENCE"
    )

    true_pixels: Dict[int, int] = {}

    predicted_pixels: Dict[int, int] = {}

    confusion: Dict[int, Dict[int, int]] = {}

    patch_results: List[Dict[str, object]] = []

    total_batches = int(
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

            batch_rows = test_rows[
                batch_start:
                batch_start + BATCH_SIZE
            ]

            images = []
            masks = []

            for row in batch_rows:

                image = read_raster(
                    z,
                    row["image_member"]
                )

                mask = read_mask(
                    z,
                    row["classification_member"]
                )

                image = normalize_image(
                    image
                )

                if image.shape[:2] != mask.shape:

                    fail(
                        "Image/mask dimension mismatch.\n"
                        f"Patch: {row['patch_id']}\n"
                        f"Image: {image.shape}\n"
                        f"Mask: {mask.shape}"
                    )

                images.append(image)
                masks.append(mask)

            image_batch = np.stack(
                images
            ).astype(np.float32)

            mask_batch = np.stack(
                masks
            ).astype(np.int32)

            probabilities = model.predict(
                image_batch,
                verbose=0
            )

            predictions = np.argmax(
                probabilities,
                axis=-1
            ).astype(np.int32)

            for local_index, row in enumerate(
                batch_rows
            ):

                true_mask = mask_batch[
                    local_index
                ]

                predicted_mask = predictions[
                    local_index
                ]

                true_values, true_counts = np.unique(
                    true_mask,
                    return_counts=True
                )

                for value, count in zip(
                    true_values,
                    true_counts
                ):

                    class_id = int(value)

                    true_pixels[class_id] = (
                        true_pixels.get(class_id, 0)
                        + int(count)
                    )

                pred_values, pred_counts = np.unique(
                    predicted_mask,
                    return_counts=True
                )

                for value, count in zip(
                    pred_values,
                    pred_counts
                ):

                    class_id = int(value)

                    predicted_pixels[class_id] = (
                        predicted_pixels.get(class_id, 0)
                        + int(count)
                    )

                true_flat = true_mask.reshape(-1)
                pred_flat = predicted_mask.reshape(-1)

                for true_class, pred_class in zip(
                    true_flat,
                    pred_flat
                ):

                    true_class = int(true_class)
                    pred_class = int(pred_class)

                    if true_class not in confusion:
                        confusion[true_class] = {}

                    confusion[true_class][pred_class] = (
                        confusion[true_class].get(
                            pred_class,
                            0
                        )
                        + 1
                    )

                dense_true = int(
                    np.sum(true_mask == DENSE_CLASS)
                )

                sparse_true = int(
                    np.sum(true_mask == SPARSE_CLASS)
                )

                dense_pred = int(
                    np.sum(predicted_mask == DENSE_CLASS)
                )

                sparse_pred = int(
                    np.sum(predicted_mask == SPARSE_CLASS)
                )

                patch_results.append({

                    "patch_id":
                        row["patch_id"],

                    "true_dense_pixels":
                        dense_true,

                    "true_sparse_pixels":
                        sparse_true,

                    "true_sargassum_pixels":
                        dense_true + sparse_true,

                    "predicted_dense_pixels":
                        dense_pred,

                    "predicted_sparse_pixels":
                        sparse_pred,

                    "predicted_sargassum_pixels":
                        dense_pred + sparse_pred,

                    "true_has_sargassum":
                        int(
                            dense_true + sparse_true > 0
                        ),

                    "predicted_has_sargassum":
                        int(
                            dense_pred + sparse_pred > 0
                        ),

                    "sargassum_detected_in_patch":
                        int(
                            (
                                dense_true
                                + sparse_true
                            ) > 0
                            and
                            (
                                dense_pred
                                + sparse_pred
                            ) > 0
                        ),

                    "false_negative_patch":
                        int(
                            (
                                dense_true
                                + sparse_true
                            ) > 0
                            and
                            (
                                dense_pred
                                + sparse_pred
                            ) == 0
                        ),

                    "false_positive_patch":
                        int(
                            (
                                dense_true
                                + sparse_true
                            ) == 0
                            and
                            (
                                dense_pred
                                + sparse_pred
                            ) > 0
                        ),
                })

            completed = (
                batch_start // BATCH_SIZE
            ) + 1

            if (
                completed % 10 == 0
                or completed == total_batches
            ):

                print(
                    f"Evaluated batches: "
                    f"{completed:,}/"
                    f"{total_batches:,}"
                )

    print()
    print(
        "PASS: Read-only inference completed."
    )

    return (
        true_pixels,
        predicted_pixels,
        confusion,
        patch_results
    )


# ======================================================================
# SAVE CLASS DISTRIBUTION
# ======================================================================

def save_class_distribution(
    true_pixels: Dict[int, int],
    predicted_pixels: Dict[int, int]
) -> None:

    all_classes = sorted(
        set(true_pixels)
        | set(predicted_pixels)
    )

    total_true = sum(
        true_pixels.values()
    )

    total_pred = sum(
        predicted_pixels.values()
    )

    with CLASS_DISTRIBUTION_CSV.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "class_id",
            "true_pixel_count",
            "true_percentage",
            "predicted_pixel_count",
            "predicted_percentage",
        ])

        for class_id in all_classes:

            true_count = true_pixels.get(
                class_id,
                0
            )

            pred_count = predicted_pixels.get(
                class_id,
                0
            )

            writer.writerow([
                class_id,
                true_count,
                (
                    100.0 * true_count / total_true
                    if total_true
                    else 0.0
                ),
                pred_count,
                (
                    100.0 * pred_count / total_pred
                    if total_pred
                    else 0.0
                ),
            ])

    print(
        "Class distribution written:"
    )

    print(
        CLASS_DISTRIBUTION_CSV
    )


# ======================================================================
# SAVE PATCH DIAGNOSTIC
# ======================================================================

def save_patch_diagnostic(
    patch_results: List[Dict[str, object]]
) -> None:

    if not patch_results:
        fail("No patch diagnostic results were generated.")

    fields = list(
        patch_results[0].keys()
    )

    with PATCH_DIAGNOSTIC_CSV.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(
            patch_results
        )

    print(
        "Patch diagnostic written:"
    )

    print(
        PATCH_DIAGNOSTIC_CSV
    )


# ======================================================================
# SAVE CONFUSION SUMMARY
# ======================================================================

def save_confusion_summary(
    confusion: Dict[int, Dict[int, int]]
) -> None:

    all_classes = sorted(
        set(confusion.keys())
        | {
            pred
            for row in confusion.values()
            for pred in row.keys()
        }
    )

    with CONFUSION_SUMMARY_CSV.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "true_class",
            "predicted_class",
            "pixel_count"
        ])

        for true_class in sorted(confusion):

            for predicted_class in sorted(
                confusion[true_class]
            ):

                writer.writerow([
                    true_class,
                    predicted_class,
                    confusion[true_class][
                        predicted_class
                    ]
                ])

    print(
        "Confusion summary written:"
    )

    print(
        CONFUSION_SUMMARY_CSV
    )


# ======================================================================
# DIAGNOSIS
# ======================================================================

def calculate_diagnosis(
    true_pixels: Dict[int, int],
    predicted_pixels: Dict[int, int],
    patch_results: List[Dict[str, object]]
) -> Dict[str, object]:

    banner(
        "6. MODEL DIAGNOSIS"
    )

    true_dense = true_pixels.get(
        DENSE_CLASS,
        0
    )

    true_sparse = true_pixels.get(
        SPARSE_CLASS,
        0
    )

    pred_dense = predicted_pixels.get(
        DENSE_CLASS,
        0
    )

    pred_sparse = predicted_pixels.get(
        SPARSE_CLASS,
        0
    )

    true_sargassum = (
        true_dense
        + true_sparse
    )

    pred_sargassum = (
        pred_dense
        + pred_sparse
    )

    total_true = sum(
        true_pixels.values()
    )

    true_sargassum_percentage = (
        100.0 * true_sargassum / total_true
        if total_true
        else 0.0
    )

    pred_sargassum_percentage = (
        100.0 * pred_sargassum / total_true
        if total_true
        else 0.0
    )

    true_presence = sum(
        int(
            item["true_has_sargassum"]
        )
        for item in patch_results
    )

    predicted_presence = sum(
        int(
            item["predicted_has_sargassum"]
        )
        for item in patch_results
    )

    detected_presence = sum(
        int(
            item["sargassum_detected_in_patch"]
        )
        for item in patch_results
    )

    false_negative_patches = sum(
        int(
            item["false_negative_patch"]
        )
        for item in patch_results
    )

    false_positive_patches = sum(
        int(
            item["false_positive_patch"]
        )
        for item in patch_results
    )

    print()
    print(
        "TRUE SARGASSUM PIXELS:"
    )

    print(
        f"  Dense Class 2 : {true_dense:,}"
    )

    print(
        f"  Sparse Class 3: {true_sparse:,}"
    )

    print(
        f"  Total         : {true_sargassum:,}"
    )

    print()
    print(
        "PREDICTED SARGASSUM PIXELS:"
    )

    print(
        f"  Dense Class 2 : {pred_dense:,}"
    )

    print(
        f"  Sparse Class 3: {pred_sparse:,}"
    )

    print(
        f"  Total         : {pred_sargassum:,}"
    )

    print()
    print(
        f"True Sargassum pixel percentage: "
        f"{true_sargassum_percentage:.6f}%"
    )

    print(
        f"Predicted Sargassum pixel percentage: "
        f"{pred_sargassum_percentage:.6f}%"
    )

    print()
    print(
        "PATCH-LEVEL SARGASSUM PRESENCE:"
    )

    print(
        f"  True Sargassum patches: "
        f"{true_presence:,}"
    )

    print(
        f"  Predicted Sargassum patches: "
        f"{predicted_presence:,}"
    )

    print(
        f"  Correctly detected patches: "
        f"{detected_presence:,}"
    )

    print(
        f"  False-negative patches: "
        f"{false_negative_patches:,}"
    )

    print(
        f"  False-positive patches: "
        f"{false_positive_patches:,}"
    )

    # --------------------------------------------------------------
    # Main diagnostic flags
    # --------------------------------------------------------------

    class2_zero = (
        true_dense > 0
        and pred_dense == 0
    )

    class3_zero = (
        true_sparse > 0
        and pred_sparse == 0
    )

    sargassum_zero_prediction = (
        true_sargassum > 0
        and pred_sargassum == 0
    )

    if sargassum_zero_prediction:

        diagnosis = (
            "MODEL_COLLAPSE_TO_NON_SARGASSUM_CLASSES"
        )

    elif class2_zero or class3_zero:

        diagnosis = (
            "SARGASSUM_CLASS_UNDERDETECTION"
        )

    else:

        diagnosis = (
            "SARGASSUM_CLASSES_PREDICTED"
        )

    print()
    print(
        "PRIMARY DIAGNOSTIC RESULT:"
    )

    print(
        f"  {diagnosis}"
    )

    return {

        "diagnosis":
            diagnosis,

        "true_dense_pixels":
            true_dense,

        "true_sparse_pixels":
            true_sparse,

        "true_sargassum_pixels":
            true_sargassum,

        "predicted_dense_pixels":
            pred_dense,

        "predicted_sparse_pixels":
            pred_sparse,

        "predicted_sargassum_pixels":
            pred_sargassum,

        "true_sargassum_percentage":
            true_sargassum_percentage,

        "predicted_sargassum_percentage":
            pred_sargassum_percentage,

        "true_sargassum_patch_count":
            true_presence,

        "predicted_sargassum_patch_count":
            predicted_presence,

        "correctly_detected_sargassum_patch_count":
            detected_presence,

        "false_negative_patch_count":
            false_negative_patches,

        "false_positive_patch_count":
            false_positive_patches,

        "class_2_predicted":
            pred_dense > 0,

        "class_3_predicted":
            pred_sparse > 0,
    }


# ======================================================================
# SAVE DIAGNOSTIC JSON
# ======================================================================

def save_diagnostic(
    diagnosis: Dict[str, object],
    true_pixels: Dict[int, int],
    predicted_pixels: Dict[int, int],
    patch_results: List[Dict[str, object]]
) -> None:

    diagnostic = {

        "step":
            73,

        "status":
            "COMPLETED",

        "purpose":
            "Diagnose Step 71 MARIDA model "
            "Sargassum detection behavior",

        "source":
            "Original MARIDA.zip",

        "official_test_patches":
            TEST_EXPECTED,

        "evaluated_test_patches":
            len(patch_results),

        "model":
            str(MODEL_PATH),

        "training_performed":
            False,

        "model_modified":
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

        "official_split_modified":
            False,

        "test_used_for_training":
            False,

        "test_used_for_validation":
            False,

        "true_class_distribution":
            {
                str(k): int(v)
                for k, v in true_pixels.items()
            },

        "predicted_class_distribution":
            {
                str(k): int(v)
                for k, v in predicted_pixels.items()
            },

        "diagnosis":
            diagnosis,
    }

    with DIAGNOSTIC_JSON.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            diagnostic,
            f,
            indent=2
        )

    print(
        "Diagnostic JSON written:"
    )

    print(
        DIAGNOSTIC_JSON
    )


# ======================================================================
# SAVE AUDIT
# ======================================================================

def save_audit(
    diagnosis: Dict[str, object],
    evaluated_patches: int
) -> None:

    audit = {

        "step":
            73,

        "status":
            "COMPLETED",

        "operation":
            "Read-only MARIDA model diagnostic",

        "model_source":
            "Step 71 trained model",

        "test_source":
            "Official MARIDA test split",

        "official_test_patches":
            TEST_EXPECTED,

        "evaluated_test_patches":
            evaluated_patches,

        "training_performed":
            False,

        "retraining_performed":
            False,

        "model_modified":
            False,

        "new_labels_created":
            False,

        "negative_labels_created":
            False,

        "synthetic_data_created":
            False,

        "augmentation":
            False,

        "shuffling":
            False,

        "split_modified":
            False,

        "original_marida_preserved":
            True,

        "diagnosis":
            diagnosis,
    }

    with AUDIT_JSON.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            audit,
            f,
            indent=2
        )

    print(
        "Diagnostic audit written:"
    )

    print(
        AUDIT_JSON
    )


# ======================================================================
# SAVE SUMMARY
# ======================================================================

def save_summary(
    diagnosis: Dict[str, object]
) -> None:

    summary = {

        "step":
            73,

        "status":
            "COMPLETED",

        "purpose":
            "MARIDA Step 71 model diagnostic",

        "official_test_patches":
            TEST_EXPECTED,

        "training_performed":
            False,

        "retraining_required":
            (
                diagnosis["diagnosis"]
                != "SARGASSUM_CLASSES_PREDICTED"
            ),

        "diagnosis":
            diagnosis["diagnosis"],

        "dense_class_2_true_pixels":
            diagnosis["true_dense_pixels"],

        "dense_class_2_predicted_pixels":
            diagnosis["predicted_dense_pixels"],

        "sparse_class_3_true_pixels":
            diagnosis["true_sparse_pixels"],

        "sparse_class_3_predicted_pixels":
            diagnosis["predicted_sparse_pixels"],

        "true_sargassum_patch_count":
            diagnosis["true_sargassum_patch_count"],

        "predicted_sargassum_patch_count":
            diagnosis["predicted_sargassum_patch_count"],

        "correctly_detected_sargassum_patch_count":
            diagnosis[
                "correctly_detected_sargassum_patch_count"
            ],

        "false_negative_patch_count":
            diagnosis[
                "false_negative_patch_count"
            ],

        "false_positive_patch_count":
            diagnosis[
                "false_positive_patch_count"
            ],

        "next_action":
            (
                "Review class imbalance and model "
                "training behavior before any "
                "retraining or integration."
            ),
    }

    with SUMMARY_JSON.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )

    print(
        "Diagnostic summary written:"
    )

    print(
        SUMMARY_JSON
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner("SARGAWATCH STEP 73")

    print(
        "MARIDA MODEL DIAGNOSTIC"
    )

    print()
    print(
        "SCIENTIFIC SAFETY MODE"
    )

    print()
    print(
        "  OFFICIAL MARIDA TEST SPLIT"
    )
    print(
        "  READ-ONLY DIAGNOSTIC"
    )
    print(
        "  EXISTING STEP 71 MODEL"
    )
    print(
        "  NO TRAINING"
    )
    print(
        "  NO RETRAINING"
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
        "  NO AUGMENTATION"
    )
    print(
        "  NO SHUFFLING"
    )
    print(
        "  NO SPLIT MODIFICATION"
    )

    validate_files()

    rows = load_manifest()

    test_rows = select_test_rows(
        rows
    )

    members = index_zip()

    banner(
        "4. VERIFYING TEST REFERENCES"
    )

    with zipfile.ZipFile(
        MARIDA_ZIP,
        "r"
    ) as z:

        for index, row in enumerate(
            test_rows,
            start=1
        ):

            for field in (
                "image_member",
                "classification_member",
                "confidence_member",
            ):

                member = row[field]

                if member not in members:

                    fail(
                        "MARIDA member not found:\n"
                        f"{member}\n"
                        f"Patch: {row['patch_id']}"
                    )

            if index % 50 == 0 or index == len(test_rows):

                print(
                    f"Verified references: "
                    f"{index:,}/"
                    f"{len(test_rows):,}"
                )

    print()
    print(
        "PASS: All official test references verified."
    )

    banner(
        "5. LOADING STEP 71 MODEL"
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
        "PASS: Step 71 model loaded."
    )

    print(
        f"Model output shape: "
        f"{model.output_shape}"
    )

    true_pixels, true_patch_stats = (
        analyze_true_distribution(
            test_rows
        )
    )

    (
        predicted_pixels,
        predicted_class_pixels_unused,
        confusion_unused,
        patch_results
    ) = (
        None,
        None,
        None,
        None
    )

    (
        true_pixels_from_prediction,
        predicted_pixels,
        confusion,
        patch_results
    ) = run_predictions(
        test_rows,
        model
    )

    # The true distribution from the direct mask scan and the
    # inference scan must agree exactly.

    if true_pixels != true_pixels_from_prediction:

        fail(
            "True class distribution changed between "
            "diagnostic passes. This indicates an "
            "unexpected data inconsistency."
        )

    diagnosis = calculate_diagnosis(
        true_pixels=true_pixels,
        predicted_pixels=predicted_pixels,
        patch_results=patch_results
    )

    banner(
        "7. SAVING DIAGNOSTIC RESULTS"
    )

    save_class_distribution(
        true_pixels,
        predicted_pixels
    )

    save_patch_diagnostic(
        patch_results
    )

    save_confusion_summary(
        confusion
    )

    save_diagnostic(
        diagnosis,
        true_pixels,
        predicted_pixels,
        patch_results
    )

    save_audit(
        diagnosis,
        len(patch_results)
    )

    save_summary(
        diagnosis
    )

    banner(
        "STEP 73 COMPLETED SUCCESSFULLY"
    )

    print(
        "MARIDA MODEL DIAGNOSTIC COMPLETED"
    )

    print()
    print(
        f"Official test patches: "
        f"{TEST_EXPECTED:,}"
    )

    print(
        f"Evaluated test patches: "
        f"{len(patch_results):,}"
    )

    print()
    print(
        "DIAGNOSIS:"
    )

    print(
        diagnosis["diagnosis"]
    )

    print()
    print(
        "Dense Sargassum true pixels:"
    )

    print(
        f"  {diagnosis['true_dense_pixels']:,}"
    )

    print(
        "Dense Sargassum predicted pixels:"
    )

    print(
        f"  {diagnosis['predicted_dense_pixels']:,}"
    )

    print()
    print(
        "Sparse Sargassum true pixels:"
    )

    print(
        f"  {diagnosis['true_sparse_pixels']:,}"
    )

    print(
        "Sparse Sargassum predicted pixels:"
    )

    print(
        f"  {diagnosis['predicted_sparse_pixels']:,}"
    )

    print()
    print(
        "True Sargassum-containing patches:"
    )

    print(
        f"  {diagnosis['true_sargassum_patch_count']:,}"
    )

    print(
        "Predicted Sargassum-containing patches:"
    )

    print(
        f"  {diagnosis['predicted_sargassum_patch_count']:,}"
    )

    print()
    print(
        "RESULT FILES:"
    )

    print(
        DIAGNOSTIC_JSON
    )

    print(
        CLASS_DISTRIBUTION_CSV
    )

    print(
        PATCH_DIAGNOSTIC_CSV
    )

    print(
        CONFUSION_SUMMARY_CSV
    )

    print(
        AUDIT_JSON
    )

    print(
        SUMMARY_JSON
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "Do NOT retrain or integrate the model until "
        "this diagnostic result has been reviewed."
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    main()
