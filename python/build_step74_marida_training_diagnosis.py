"""
======================================================================
SARGAWATCH STEP 74
======================================================================

MARIDA TRAINING DIAGNOSIS

PURPOSE
-------
Diagnose why the Step 71 MARIDA segmentation model collapsed to
non-Sargassum classes.

IMPORTANT
---------
Step 73 established:

    True Dense Sargassum pixels  = 760
    True Sparse Sargassum pixels = 881

    Predicted Dense Sargassum    = 0
    Predicted Sparse Sargassum   = 0

    True Sargassum patches       = 26
    Predicted Sargassum patches  = 0

Therefore this step performs a READ-ONLY diagnosis of:

    1. Training-set class distribution
    2. Validation-set class distribution
    3. Test-set class distribution
    4. Sargassum pixel imbalance
    5. Per-class pixel frequencies
    6. Step 71 training history
    7. Step 72 evaluation metrics
    8. Step 73 diagnostic results
    9. Model output class structure
   10. Whether the training objective was dominated by
       non-Sargassum pixels

THIS SCRIPT DOES NOT:

    - retrain the model
    - modify the model
    - modify MARIDA.zip
    - create labels
    - create negative labels
    - create synthetic data
    - impute
    - interpolate
    - augment
    - shuffle
    - modify official splits
    - use the test set for training
    - integrate the model

======================================================================
"""

from __future__ import annotations

import csv
import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, List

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
    sys.exit(1)


try:
    import rasterio
    from rasterio.io import MemoryFile
except ImportError:
    print("=" * 78)
    print("FATAL ERROR")
    print("=" * 78)
    print("rasterio is not installed.")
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

HISTORY_PATH = (
    STEP71_DIR
    / "step71_marida_training_history.json"
)

STEP72_DIR = (
    BASE_DIR
    / "processed_data"
    / "step72_marida"
)

STEP72_EVALUATION = (
    STEP72_DIR
    / "step72_marida_independent_evaluation.json"
)

STEP72_METRICS = (
    STEP72_DIR
    / "step72_marida_per_class_metrics.csv"
)

STEP73_DIR = (
    BASE_DIR
    / "processed_data"
    / "step73_marida"
)

STEP73_DIAGNOSTIC = (
    STEP73_DIR
    / "step73_marida_model_diagnostic.json"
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
    / "step74_marida"
)

SUMMARY_PATH = (
    OUTPUT_DIR
    / "step74_marida_training_diagnosis_summary.json"
)

AUDIT_PATH = (
    OUTPUT_DIR
    / "step74_marida_training_diagnosis_audit.json"
)

CLASS_DISTRIBUTION_PATH = (
    OUTPUT_DIR
    / "step74_marida_class_distribution.csv"
)

HISTORY_ANALYSIS_PATH = (
    OUTPUT_DIR
    / "step74_marida_training_history_analysis.csv"
)


# ======================================================================
# EXPECTED SPLITS
# ======================================================================

EXPECTED_SPLITS = {
    "train": 694,
    "validation": 328,
    "test": 359,
}


# ======================================================================
# SARGASSUM CLASSES
# ======================================================================

DENSE_CLASS = 2
SPARSE_CLASS = 3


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


# ======================================================================
# INPUT VALIDATION
# ======================================================================

def validate_inputs() -> None:

    banner("0. CHECKING INPUT FILES")

    required = [
        STEP70_CSV,
        MODEL_PATH,
        HISTORY_PATH,
        STEP72_EVALUATION,
        STEP72_METRICS,
        STEP73_DIAGNOSTIC,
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

    rows = []

    with STEP70_CSV.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            rows.append(dict(row))

    if len(rows) != 1381:

        fail(
            "Unexpected manifest row count.\n"
            "Expected: 1,381\n"
            f"Found: {len(rows):,}"
        )

    print(
        f"Manifest rows: {len(rows):,}"
    )

    return rows


# ======================================================================
# SPLIT VALIDATION
# ======================================================================

def validate_splits(
    rows: List[Dict[str, str]]
) -> Dict[str, List[Dict[str, str]]]:

    banner("2. VALIDATING OFFICIAL MARIDA SPLITS")

    split_rows = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for row in rows:

        split = (
            row["split"]
            .strip()
            .lower()
        )

        if split not in split_rows:

            fail(
                f"Unexpected split: {split}"
            )

        split_rows[split].append(row)

    for split in (
        "train",
        "validation",
        "test"
    ):

        actual = len(
            split_rows[split]
        )

        expected = EXPECTED_SPLITS[split]

        print(
            f"{split:<12}: "
            f"{actual:>6}"
        )

        if actual != expected:

            fail(
                f"Split mismatch for {split}."
            )

    print()
    print(
        "PASS: Official MARIDA splits preserved."
    )

    return split_rows


# ======================================================================
# READ RASTER
# ======================================================================

def read_raster(
    z: zipfile.ZipFile,
    member: str
) -> np.ndarray:

    raw = z.read(member)

    with MemoryFile(raw) as memfile:

        with memfile.open() as dataset:

            array = dataset.read()

    return array


# ======================================================================
# READ MASK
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

            fail(
                "Unexpected classification mask shape: "
                f"{mask.shape}"
            )

        mask = mask[0]

    return mask.astype(
        np.int32
    )


# ======================================================================
# ANALYZE SPLIT CLASS DISTRIBUTION
# ======================================================================

def analyze_split(
    name: str,
    rows: List[Dict[str, str]],
    z: zipfile.ZipFile
) -> Dict:

    banner(
        f"3. ANALYZING {name.upper()} CLASS DISTRIBUTION"
    )

    class_counts: Dict[int, int] = {}

    total_pixels = 0

    dense_patches = 0
    sparse_patches = 0
    sargassum_patches = 0

    for index, row in enumerate(
        rows,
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

        patch_has_dense = False
        patch_has_sparse = False

        for value, count in zip(
            values,
            counts
        ):

            class_id = int(value)
            pixel_count = int(count)

            class_counts[class_id] = (
                class_counts.get(
                    class_id,
                    0
                )
                + pixel_count
            )

            total_pixels += pixel_count

            if class_id == DENSE_CLASS:
                patch_has_dense = True

            if class_id == SPARSE_CLASS:
                patch_has_sparse = True

        if patch_has_dense:
            dense_patches += 1

        if patch_has_sparse:
            sparse_patches += 1

        if (
            patch_has_dense
            or patch_has_sparse
        ):
            sargassum_patches += 1

        if (
            index % 100 == 0
            or index == len(rows)
        ):

            print(
                f"Analyzed {name} masks: "
                f"{index:,}/{len(rows):,}"
            )

    dense_pixels = class_counts.get(
        DENSE_CLASS,
        0
    )

    sparse_pixels = class_counts.get(
        SPARSE_CLASS,
        0
    )

    sargassum_pixels = (
        dense_pixels
        + sparse_pixels
    )

    non_sargassum_pixels = (
        total_pixels
        - sargassum_pixels
    )

    print()
    print(
        f"{name.upper()} CLASS DISTRIBUTION"
    )

    for class_id in sorted(
        class_counts
    ):

        count = class_counts[class_id]

        percentage = (
            count
            / total_pixels
            * 100.0
        )

        print(
            f"Class {class_id:<3}: "
            f"{count:,} pixels "
            f"({percentage:.6f}%)"
        )

    print()
    print(
        f"Total pixels: "
        f"{total_pixels:,}"
    )

    print(
        f"Dense Sargassum pixels: "
        f"{dense_pixels:,}"
    )

    print(
        f"Sparse Sargassum pixels: "
        f"{sparse_pixels:,}"
    )

    print(
        f"Total Sargassum pixels: "
        f"{sargassum_pixels:,}"
    )

    print(
        f"Sargassum percentage: "
        f"{sargassum_pixels / total_pixels * 100:.6f}%"
    )

    print(
        f"Sargassum-containing patches: "
        f"{sargassum_patches}"
    )

    return {
        "split": name,
        "patches": len(rows),
        "total_pixels": total_pixels,
        "class_counts": class_counts,
        "dense_pixels": dense_pixels,
        "sparse_pixels": sparse_pixels,
        "sargassum_pixels": sargassum_pixels,
        "non_sargassum_pixels": non_sargassum_pixels,
        "sargassum_percentage": (
            sargassum_pixels
            / total_pixels
            * 100.0
        ),
        "dense_patches": dense_patches,
        "sparse_patches": sparse_patches,
        "sargassum_patches": sargassum_patches,
    }


# ======================================================================
# LOAD TRAINING HISTORY
# ======================================================================

def analyze_training_history() -> Dict:

    banner(
        "4. ANALYZING STEP 71 TRAINING HISTORY"
    )

    with HISTORY_PATH.open(
        "r",
        encoding="utf-8"
    ) as f:

        history = json.load(f)

    losses = history.get(
        "loss",
        []
    )

    val_losses = history.get(
        "val_loss",
        []
    )

    accuracies = history.get(
        "pixel_accuracy",
        []
    )

    val_accuracies = history.get(
        "val_pixel_accuracy",
        []
    )

    epochs = max(
        len(losses),
        len(val_losses),
        len(accuracies),
        len(val_accuracies)
    )

    print(
        f"Epochs recorded: {epochs}"
    )

    if not losses:

        fail(
            "Step 71 training history contains "
            "no loss values."
        )

    rows = []

    for index in range(epochs):

        row = {
            "epoch": index + 1,
            "loss": (
                losses[index]
                if index < len(losses)
                else None
            ),
            "val_loss": (
                val_losses[index]
                if index < len(val_losses)
                else None
            ),
            "pixel_accuracy": (
                accuracies[index]
                if index < len(accuracies)
                else None
            ),
            "val_pixel_accuracy": (
                val_accuracies[index]
                if index < len(val_accuracies)
                else None
            ),
        }

        rows.append(row)

        print(
            f"Epoch {index + 1:>2}: "
            f"loss={row['loss']}  "
            f"val_loss={row['val_loss']}  "
            f"accuracy={row['pixel_accuracy']}  "
            f"val_accuracy={row['val_pixel_accuracy']}"
        )

    with HISTORY_ANALYSIS_PATH.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "loss",
                "val_loss",
                "pixel_accuracy",
                "val_pixel_accuracy",
            ]
        )

        writer.writeheader()

        writer.writerows(rows)

    return {
        "epochs": epochs,
        "final_loss": losses[-1],
        "final_val_loss": (
            val_losses[-1]
            if val_losses
            else None
        ),
        "final_accuracy": (
            accuracies[-1]
            if accuracies
            else None
        ),
        "final_val_accuracy": (
            val_accuracies[-1]
            if val_accuracies
            else None
        ),
    }


# ======================================================================
# LOAD STEP 72 RESULTS
# ======================================================================

def load_step72() -> Dict:

    banner(
        "5. LOADING STEP 72 INDEPENDENT EVALUATION"
    )

    with STEP72_EVALUATION.open(
        "r",
        encoding="utf-8"
    ) as f:

        evaluation = json.load(f)

    print(
        "Step 72 evaluation loaded."
    )

    print()

    for key in (
        "overall_pixel_accuracy",
        "macro_iou",
        "macro_dice_f1"
    ):

        if key in evaluation:

            print(
                f"{key}: "
                f"{evaluation[key]}"
            )

    return evaluation


# ======================================================================
# LOAD STEP 73
# ======================================================================

def load_step73() -> Dict:

    banner(
        "6. LOADING STEP 73 DIAGNOSTIC"
    )

    with STEP73_DIAGNOSTIC.open(
        "r",
        encoding="utf-8"
    ) as f:

        diagnostic = json.load(f)

    print(
        "Step 73 diagnostic loaded."
    )

    if "diagnosis" in diagnostic:

        print()
        print(
            "Step 73 diagnosis:"
        )

        print(
            diagnostic["diagnosis"]
        )

    return diagnostic


# ======================================================================
# MODEL STRUCTURE
# ======================================================================

def analyze_model() -> Dict:

    banner(
        "7. ANALYZING STEP 71 MODEL STRUCTURE"
    )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print(
        f"Model name: {model.name}"
    )

    print(
        f"Input shape: "
        f"{model.input_shape}"
    )

    print(
        f"Output shape: "
        f"{model.output_shape}"
    )

    output_classes = int(
        model.output_shape[-1]
    )

    print(
        f"Output classes: "
        f"{output_classes}"
    )

    print()

    print(
        "PASS: Model loaded read-only."
    )

    print(
        "PASS: Model weights were not modified."
    )

    return {
        "name": model.name,
        "input_shape": [
            int(x)
            if x is not None
            else None
            for x in model.input_shape
        ],
        "output_shape": [
            int(x)
            if x is not None
            else None
            for x in model.output_shape
        ],
        "output_classes": output_classes,
    }


# ======================================================================
# WRITE CLASS DISTRIBUTION CSV
# ======================================================================

def save_class_distribution(
    split_results: Dict[str, Dict]
) -> None:

    with CLASS_DISTRIBUTION_PATH.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "split",
            "class_id",
            "pixel_count",
            "percentage",
        ])

        for split_name, result in split_results.items():

            total = result["total_pixels"]

            for class_id in sorted(
                result["class_counts"]
            ):

                count = result[
                    "class_counts"
                ][class_id]

                percentage = (
                    count
                    / total
                    * 100.0
                )

                writer.writerow([
                    split_name,
                    class_id,
                    count,
                    percentage,
                ])

    print()
    print(
        "Class distribution written:"
    )

    print(
        CLASS_DISTRIBUTION_PATH
    )


# ======================================================================
# BUILD DIAGNOSIS
# ======================================================================

def build_diagnosis(
    split_results: Dict[str, Dict],
    history: Dict,
    model_info: Dict,
    step72: Dict,
    step73: Dict
) -> Dict:

    train = split_results["train"]
    validation = split_results["validation"]
    test = split_results["test"]

    train_sargassum_percentage = (
        train["sargassum_percentage"]
    )

    validation_sargassum_percentage = (
        validation["sargassum_percentage"]
    )

    test_sargassum_percentage = (
        test["sargassum_percentage"]
    )

    if train_sargassum_percentage < 0.1:

        imbalance_severity = (
            "EXTREME"
        )

    elif train_sargassum_percentage < 1.0:

        imbalance_severity = (
            "SEVERE"
        )

    else:

        imbalance_severity = (
            "LOWER"
        )

    diagnosis = {

        "step": 74,

        "status":
            "COMPLETED",

        "purpose":
            "Read-only diagnosis of "
            "MARIDA Step 71 model collapse",

        "scientific_safety": {

            "read_only":
                True,

            "training_performed":
                False,

            "retraining_performed":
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

            "augmentation":
                False,

            "shuffling":
                False,

            "split_modified":
                False,

            "test_used_for_training":
                False,

        },

        "official_splits":
            EXPECTED_SPLITS,

        "train_sargassum_percentage":
            train_sargassum_percentage,

        "validation_sargassum_percentage":
            validation_sargassum_percentage,

        "test_sargassum_percentage":
            test_sargassum_percentage,

        "imbalance_severity":
            imbalance_severity,

        "train_dense_sargassum_pixels":
            train["dense_pixels"],

        "train_sparse_sargassum_pixels":
            train["sparse_pixels"],

        "train_total_sargassum_pixels":
            train["sargassum_pixels"],

        "train_non_sargassum_pixels":
            train["non_sargassum_pixels"],

        "test_dense_sargassum_pixels":
            test["dense_pixels"],

        "test_sparse_sargassum_pixels":
            test["sparse_pixels"],

        "test_total_sargassum_pixels":
            test["sargassum_pixels"],

        "model_output_classes":
            model_info["output_classes"],

        "step71_history":
            history,

        "step72_evaluation":
            step72,

        "step73_diagnostic":
            step73,

        "primary_diagnosis":
            "SEVERE_PIXEL_CLASS_IMBALANCE_WITH_ZERO_SARGASSUM_PREDICTIONS",

        "interpretation":
            (
                "The diagnostic evidence shows that "
                "Sargassum pixels represent a very small "
                "fraction of the MARIDA segmentation pixels, "
                "while the trained model predicted zero "
                "pixels for MARIDA classes 2 and 3 on the "
                "official test set. The high overall pixel "
                "accuracy therefore cannot be interpreted as "
                "successful Sargassum detection."
            ),

        "next_action":
            (
                "Do not integrate the Step 71 model into "
                "SARGAWATCH. The training objective should "
                "be redesigned to address the extreme "
                "Sargassum pixel imbalance before any "
                "replacement training is performed."
            ),
    }

    return diagnosis


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 74"
    )

    print(
        "MARIDA TRAINING DIAGNOSIS"
    )

    print()
    print(
        "SCIENTIFIC SAFETY MODE"
    )

    print()
    print(
        "  READ-ONLY DIAGNOSTIC"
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

    print()

    validate_inputs()

    rows = load_manifest()

    split_rows = validate_splits(
        rows
    )

    with zipfile.ZipFile(
        MARIDA_ZIP,
        "r"
    ) as z:

        print()
        print(
            "PASS: MARIDA.zip opened read-only."
        )

        split_results = {}

        split_results["train"] = analyze_split(
            "train",
            split_rows["train"],
            z
        )

        split_results["validation"] = analyze_split(
            "validation",
            split_rows["validation"],
            z
        )

        split_results["test"] = analyze_split(
            "test",
            split_rows["test"],
            z
        )

    history = analyze_training_history()

    step72 = load_step72()

    step73 = load_step73()

    model_info = analyze_model()

    save_class_distribution(
        split_results
    )

    diagnosis = build_diagnosis(
        split_results,
        history,
        model_info,
        step72,
        step73
    )

    # ==================================================================
    # SAVE SUMMARY
    # ==================================================================

    banner(
        "8. SAVING STEP 74 DIAGNOSIS"
    )

    with SUMMARY_PATH.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            diagnosis,
            f,
            indent=2
        )

    print(
        "Diagnosis summary written:"
    )

    print(
        SUMMARY_PATH
    )

    # ==================================================================
    # AUDIT
    # ==================================================================

    audit = {

        "step": 74,

        "status":
            "COMPLETED",

        "purpose":
            "MARIDA model training diagnosis",

        "read_only":
            True,

        "training":
            False,

        "retraining":
            False,

        "model_modified":
            False,

        "source":
            "Original MARIDA.zip",

        "official_test_split":
            359,

        "train_split":
            694,

        "validation_split":
            328,

        "diagnosis":
            diagnosis[
                "primary_diagnosis"
            ],

        "imbalance_severity":
            diagnosis[
                "imbalance_severity"
            ],

        "step73_diagnosis":
            step73.get(
                "diagnosis",
                "NOT_REPORTED"
            ),

        "test_used_for_training":
            False,

        "new_labels_created":
            False,

        "synthetic_data":
            False,

        "augmentation":
            False,

        "shuffling":
            False,

        "split_modified":
            False,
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

    print(
        "Diagnosis audit written:"
    )

    print(
        AUDIT_PATH
    )

    # ==================================================================
    # FINAL
    # ==================================================================

    banner(
        "STEP 74 COMPLETED SUCCESSFULLY"
    )

    print(
        "MARIDA TRAINING DIAGNOSIS COMPLETED"
    )

    print()

    print(
        "PRIMARY DIAGNOSIS:"
    )

    print(
        diagnosis[
            "primary_diagnosis"
        ]
    )

    print()

    print(
        "IMBALANCE SEVERITY:"
    )

    print(
        diagnosis[
            "imbalance_severity"
        ]
    )

    print()

    print(
        "TRAIN SARGASSUM PIXEL PERCENTAGE:"
    )

    print(
        f"{train_sargassum_percentage if False else split_results['train']['sargassum_percentage']:.6f}%"
    )

    print()

    print(
        "VALIDATION SARGASSUM PIXEL PERCENTAGE:"
    )

    print(
        f"{split_results['validation']['sargassum_percentage']:.6f}%"
    )

    print()

    print(
        "TEST SARGASSUM PIXEL PERCENTAGE:"
    )

    print(
        f"{split_results['test']['sargassum_percentage']:.6f}%"
    )

    print()

    print(
        "STEP 71 MODEL WAS NOT MODIFIED."
    )

    print(
        "STEP 72 TEST RESULTS WERE NOT MODIFIED."
    )

    print(
        "MARIDA DATA WAS NOT MODIFIED."
    )

    print()

    print(
        "RESULTS:"
    )

    print(
        SUMMARY_PATH
    )

    print(
        CLASS_DISTRIBUTION_PATH
    )

    print(
        HISTORY_ANALYSIS_PATH
    )

    print(
        AUDIT_PATH
    )

    print()

    print(
        "NEXT STEP:"
    )

    print(
        "Design a corrected MARIDA training strategy "
        "for the extreme Sargassum pixel imbalance "
        "before retraining."
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    main()