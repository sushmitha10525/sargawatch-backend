"""
======================================================================
SARGAWATCH STEP 71
======================================================================

MARIDA REAL ML TRAINING

PURPOSE
-------
Perform the ACTUAL machine-learning training stage using the verified
real MARIDA image + original classification-mask dataset.

INPUT
-----
Step 70:

    processed_data/step70_marida/
        step70_marida_real_ml_tensor_batch_loader.csv
        step70_marida_real_ml_tensor_batch_loader.json

ORIGINAL DATA
-------------
MARIDA.zip is accessed READ-ONLY.

EXPECTED MARIDA CLASSES
-----------------------
Class 2 = Dense Sargassum
Class 3 = Sparse Sargassum

IMPORTANT SCIENTIFIC RULE
-------------------------
Original MARIDA classification mask values are preserved.

This script does NOT:

    - create new scientific labels
    - create verified negative labels
    - modify original masks
    - interpolate
    - impute
    - spatially average
    - temporally interpolate
    - augment
    - shuffle
    - modify official splits

This script DOES:

    - load real MARIDA images
    - load real MARIDA classification masks
    - convert image arrays into model tensors
    - use original mask class IDs as training targets
    - train a segmentation model
    - validate on the official validation split
    - save the trained model
    - save training history
    - save a complete training audit

OFFICIAL MARIDA SPLITS
----------------------
Train       : 694
Validation  : 328
Test        : 359

IMPORTANT
---------
The official TEST split is NOT used for training or validation.

The test split is reserved for the next independent evaluation step.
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
    print("TensorFlow is not installed in the active environment.")
    print()
    print("Install TensorFlow with:")
    print("    pip install tensorflow")
    sys.exit(1)


try:
    import rasterio
    from rasterio.io import MemoryFile
except ImportError:
    print("=" * 78)
    print("FATAL ERROR")
    print("=" * 78)
    print("rasterio is not installed in the active environment.")
    print()
    print("Install rasterio with:")
    print("    pip install rasterio")
    sys.exit(1)


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent


# ----------------------------------------------------------------------
# STEP 70 INPUT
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
# STEP 71 OUTPUT
# ----------------------------------------------------------------------

OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "step71_marida"
)

MODEL_PATH = (
    OUTPUT_DIR
    / "step71_marida_real_segmentation_model.keras"
)

HISTORY_PATH = (
    OUTPUT_DIR
    / "step71_marida_training_history.json"
)

AUDIT_PATH = (
    OUTPUT_DIR
    / "step71_marida_training_audit.json"
)

SUMMARY_PATH = (
    OUTPUT_DIR
    / "step71_marida_training_summary.json"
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
# TRAINING CONFIGURATION
# ======================================================================

EPOCHS = 20

BATCH_SIZE = 4

LEARNING_RATE = 1e-4

RANDOM_SEED = 42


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
# STEP 70 FILE VALIDATION
# ======================================================================

def validate_required_files() -> None:

    if not STEP70_CSV.exists():

        fail(
            "Step 70 CSV was not found:\n"
            f"{STEP70_CSV}"
        )

    if not STEP70_JSON.exists():

        fail(
            "Step 70 audit JSON was not found:\n"
            f"{STEP70_JSON}"
        )

    if not MARIDA_ZIP.exists():

        fail(
            "MARIDA.zip was not found:\n"
            f"{MARIDA_ZIP}"
        )


# ======================================================================
# LOAD STEP 70
# ======================================================================

def load_step70() -> List[Dict[str, str]]:

    banner("1. LOADING STEP 70")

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
        f"Step 70 ML tensor loader rows: "
        f"{len(rows):,}"
    )

    if len(rows) != 1381:

        fail(
            "Unexpected Step 70 row count.\n"
            "Expected: 1,381\n"
            f"Found:    {len(rows):,}"
        )

    return rows


# ======================================================================
# VALIDATE STEP 70
# ======================================================================

def validate_step70(
    rows: List[Dict[str, str]]
) -> None:

    banner("2. VALIDATING STEP 70")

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
            "Step 70 is missing required fields:\n"
            + "\n".join(
                f"  - {field}"
                for field in missing
            )
        )

    print(
        "PASS: Step 70 contains the required "
        "real image/mask references."
    )

    # --------------------------------------------------------------
    # Validate every row
    # --------------------------------------------------------------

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
                    f"has an empty required field: "
                    f"{field}"
                )

    print(
        "PASS: All 1,381 Step 70 image/mask "
        "references are populated."
    )

    # --------------------------------------------------------------
    # Validate splits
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
                f"Unexpected MARIDA split: {split}"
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
                f"Official split count mismatch "
                f"for {split}.\n"
                f"Expected: {expected}\n"
                f"Found:    {actual}"
            )

    print()
    print(
        "PASS: Official MARIDA splits "
        "are preserved exactly."
    )

    # --------------------------------------------------------------
    # Verify class semantics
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
            "Unexpected Dense Sargassum class "
            f"value(s): {dense_classes}"
        )

    if sparse_classes != {"3"}:

        fail(
            "Unexpected Sparse Sargassum class "
            f"value(s): {sparse_classes}"
        )

    print(
        "PASS: Class 2 = Dense Sargassum preserved."
    )

    print(
        "PASS: Class 3 = Sparse Sargassum preserved."
    )

    print(
        "PASS: Step 70 verified data accepted "
        "for ML training."
    )


# ======================================================================
# INDEX MARIDA ZIP
# ======================================================================

def index_marida_zip() -> Dict[str, zipfile.ZipInfo]:

    banner("3. INDEXING ORIGINAL MARIDA DATASET")

    print("MARIDA ZIP:")
    print(MARIDA_ZIP)

    members: Dict[str, zipfile.ZipInfo] = {}

    with zipfile.ZipFile(
        MARIDA_ZIP,
        "r"
    ) as z:

        for info in z.infolist():

            if not info.is_dir():

                members[info.filename] = info

    print(
        f"ZIP members indexed: "
        f"{len(members):,}"
    )

    if len(members) == 0:

        fail(
            "MARIDA.zip contains no readable "
            "file members."
        )

    print(
        "PASS: Original MARIDA.zip indexed "
        "read-only."
    )

    return members


# ======================================================================
# VALIDATE ZIP MEMBERS
# ======================================================================

def validate_zip_members(
    rows: List[Dict[str, str]],
    members: Dict[str, zipfile.ZipInfo]
) -> None:

    banner(
        "4. VERIFYING REAL MARIDA "
        "TRAINING REFERENCES"
    )

    for row_number, row in enumerate(
        rows,
        start=2
    ):

        image_member = (
            row["image_member"]
        )

        classification_member = (
            row["classification_member"]
        )

        confidence_member = (
            row["confidence_member"]
        )

        if image_member not in members:

            fail(
                "Image member not found "
                "in MARIDA.zip:\n"
                f"{image_member}\n"
                f"Step 70 row: {row_number}"
            )

        if classification_member not in members:

            fail(
                "Classification mask member "
                "not found in MARIDA.zip:\n"
                f"{classification_member}\n"
                f"Step 70 row: {row_number}"
            )

        if confidence_member not in members:

            fail(
                "Confidence mask member "
                "not found in MARIDA.zip:\n"
                f"{confidence_member}\n"
                f"Step 70 row: {row_number}"
            )

    print(
        f"PASS: Verified {len(rows):,} "
        "real image references."
    )

    print(
        f"PASS: Verified {len(rows):,} "
        "real classification-mask references."
    )

    print(
        f"PASS: Verified {len(rows):,} "
        "real confidence-mask references."
    )

    print(
        "PASS: No alternate files were substituted."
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
    """
    Convert the real MARIDA raster to float32
    model input.

    The original raster inside MARIDA.zip
    is never modified.

    Normalization happens only in memory.

    No interpolation.
    No augmentation.
    No spatial averaging.
    """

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
# READ ORIGINAL CLASSIFICATION MASK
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
            "2D or single-band 3D. "
            f"Got {mask.shape}"
        )

    return mask.astype(
        np.int32
    )


# ======================================================================
# INSPECT ORIGINAL MASK CLASSES
# ======================================================================

def inspect_mask_classes(
    rows: List[Dict[str, str]]
) -> Tuple[int, Dict[int, int]]:

    banner(
        "5. INSPECTING ORIGINAL "
        "MARIDA MASK CLASSES"
    )

    class_counts: Dict[int, int] = {}

    inspected = 0

    with zipfile.ZipFile(
        MARIDA_ZIP,
        "r"
    ) as z:

        for row in rows:

            mask = read_classification_mask(
                z,
                row["classification_member"]
            )

            values, counts = np.unique(
                mask,
                return_counts=True
            )

            for value, count in zip(
                values,
                counts
            ):

                value = int(value)

                count = int(count)

                class_counts[value] = (
                    class_counts.get(
                        value,
                        0
                    )
                    + count
                )

            inspected += 1

            if inspected % 100 == 0:

                print(
                    f"Inspected masks: "
                    f"{inspected:,}/"
                    f"{len(rows):,}"
                )

    if not class_counts:

        fail(
            "No classification-mask class "
            "values were found."
        )

    print()
    print(
        "Original MARIDA class values found:"
    )

    for class_id in sorted(
        class_counts
    ):

        print(
            f"  Class {class_id:<3}: "
            f"{class_counts[class_id]:,} pixels"
        )

    maximum_class = max(
        class_counts
    )

    number_of_classes = (
        maximum_class + 1
    )

    print()

    print(
        f"Model output classes: "
        f"{number_of_classes}"
    )

    print(
        "PASS: Original MARIDA mask values inspected."
    )

    print(
        "PASS: Class IDs are preserved "
        "as segmentation targets."
    )

    return (
        number_of_classes,
        class_counts
    )


# ======================================================================
# REAL MARIDA SEQUENCE
# ======================================================================

class MaridaSequence(
    tf.keras.utils.Sequence
):
    """
    Deterministic real-data MARIDA loader.

    Rows are consumed in manifest order.

    No augmentation.
    No shuffling.
    No synthetic samples.
    """

    def __init__(
        self,
        rows: List[Dict[str, str]],
        batch_size: int,
        zip_path: Path
    ):

        self.rows = rows

        self.batch_size = batch_size

        self.zip_path = zip_path

        self._zip = None

    def __len__(self) -> int:

        return int(
            np.ceil(
                len(self.rows)
                / self.batch_size
            )
        )

    def _get_zip(self):

        if self._zip is None:

            self._zip = zipfile.ZipFile(
                self.zip_path,
                "r"
            )

        return self._zip

    def __getitem__(
        self,
        index: int
    ) -> Tuple[np.ndarray, np.ndarray]:

        start = (
            index
            * self.batch_size
        )

        end = min(
            start + self.batch_size,
            len(self.rows)
        )

        batch_rows = self.rows[
            start:end
        ]

        images = []

        masks = []

        z = self._get_zip()

        for row in batch_rows:

            # ----------------------------------------------------------
            # REAL ORIGINAL IMAGE
            # ----------------------------------------------------------

            image = read_raster_from_zip(
                z,
                row["image_member"]
            )

            # ----------------------------------------------------------
            # ORIGINAL CLASSIFICATION MASK
            # ----------------------------------------------------------

            mask = read_classification_mask(
                z,
                row["classification_member"]
            )

            # ----------------------------------------------------------
            # IN-MEMORY MODEL NORMALIZATION
            # ----------------------------------------------------------

            image = normalize_image(
                image
            )

            # ----------------------------------------------------------
            # DIMENSION VALIDATION
            # ----------------------------------------------------------

            if image.shape[:2] != mask.shape:

                raise ValueError(
                    "Image/mask dimension mismatch.\n"
                    f"Patch: {row['patch_id']}\n"
                    f"Image: {image.shape}\n"
                    f"Mask:  {mask.shape}"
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

    def on_epoch_end(self):

        # --------------------------------------------------------------
        # INTENTIONALLY EMPTY
        # --------------------------------------------------------------
        # No shuffling is performed.
        # --------------------------------------------------------------

        pass


# ======================================================================
# BUILD U-NET
# ======================================================================

def conv_block(
    x,
    filters: int
):

    x = tf.keras.layers.Conv2D(
        filters,
        3,
        padding="same",
        activation="relu"
    )(x)

    x = tf.keras.layers.Conv2D(
        filters,
        3,
        padding="same",
        activation="relu"
    )(x)

    return x


def build_unet(
    height: int,
    width: int,
    bands: int,
    number_of_classes: int
) -> tf.keras.Model:

    inputs = tf.keras.Input(
        shape=(
            height,
            width,
            bands
        ),
        name="marida_image"
    )

    # ==============================================================
    # ENCODER
    # ==============================================================

    c1 = conv_block(
        inputs,
        32
    )

    p1 = tf.keras.layers.MaxPooling2D(
        pool_size=(2, 2)
    )(c1)

    c2 = conv_block(
        p1,
        64
    )

    p2 = tf.keras.layers.MaxPooling2D(
        pool_size=(2, 2)
    )(c2)

    c3 = conv_block(
        p2,
        128
    )

    p3 = tf.keras.layers.MaxPooling2D(
        pool_size=(2, 2)
    )(c3)

    # ==============================================================
    # BOTTLENECK
    # ==============================================================

    bottleneck = conv_block(
        p3,
        256
    )

    # ==============================================================
    # DECODER
    # ==============================================================

    u3 = tf.keras.layers.UpSampling2D(
        size=(2, 2)
    )(bottleneck)

    u3 = tf.keras.layers.Concatenate()(
        [u3, c3]
    )

    c4 = conv_block(
        u3,
        128
    )

    u2 = tf.keras.layers.UpSampling2D(
        size=(2, 2)
    )(c4)

    u2 = tf.keras.layers.Concatenate()(
        [u2, c2]
    )

    c5 = conv_block(
        u2,
        64
    )

    u1 = tf.keras.layers.UpSampling2D(
        size=(2, 2)
    )(c5)

    u1 = tf.keras.layers.Concatenate()(
        [u1, c1]
    )

    c6 = conv_block(
        u1,
        32
    )

    outputs = tf.keras.layers.Conv2D(
        number_of_classes,
        kernel_size=1,
        padding="same",
        activation="softmax",
        name="marida_classification"
    )(c6)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="SARGAWATCH_MARIDA_UNet"
    )

    return model


# ======================================================================
# VALIDATE FIRST BATCH
# ======================================================================

def validate_first_batch(
    sequence: MaridaSequence
) -> Tuple[int, int, int]:

    banner(
        "6. VALIDATING REAL ML TENSOR BATCH"
    )

    images, masks = sequence[0]

    print(
        "First batch image tensor shape: "
        f"{images.shape}"
    )

    print(
        "First batch mask tensor shape: "
        f"{masks.shape}"
    )

    print(
        "Image tensor dtype: "
        f"{images.dtype}"
    )

    print(
        "Mask tensor dtype: "
        f"{masks.dtype}"
    )

    if images.ndim != 4:

        fail(
            "Expected image tensor rank 4, "
            f"got {images.ndim}"
        )

    if masks.ndim != 3:

        fail(
            "Expected mask tensor rank 3, "
            f"got {masks.ndim}"
        )

    if images.shape[0] != masks.shape[0]:

        fail(
            "Image/mask batch size mismatch."
        )

    if images.shape[1] != masks.shape[1]:

        fail(
            "Image/mask height mismatch."
        )

    if images.shape[2] != masks.shape[2]:

        fail(
            "Image/mask width mismatch."
        )

    height = int(
        images.shape[1]
    )

    width = int(
        images.shape[2]
    )

    bands = int(
        images.shape[3]
    )

    print()
    print(
        "PASS: Real image tensors loaded."
    )

    print(
        "PASS: Original classification "
        "masks loaded."
    )

    print(
        "PASS: Image/mask dimensions are aligned."
    )

    return (
        height,
        width,
        bands
    )


# ======================================================================
# VALIDATE ALL LOADER BATCHES
# ======================================================================

def validate_loader(
    sequence: MaridaSequence,
    number_of_classes: int,
    loader_name: str
) -> None:

    banner(
        f"7. VALIDATING {loader_name.upper()} LOADER"
    )

    total_samples = 0

    for batch_index in range(
        len(sequence)
    ):

        images, masks = sequence[
            batch_index
        ]

        if images.shape[0] != masks.shape[0]:

            fail(
                f"{loader_name} batch "
                f"{batch_index} image/mask "
                "count mismatch."
            )

        if images.shape[1] != masks.shape[1]:

            fail(
                f"{loader_name} batch "
                f"{batch_index} height mismatch."
            )

        if images.shape[2] != masks.shape[2]:

            fail(
                f"{loader_name} batch "
                f"{batch_index} width mismatch."
            )

        minimum = int(
            np.min(masks)
        )

        maximum = int(
            np.max(masks)
        )

        if minimum < 0:

            fail(
                f"Negative mask value found "
                f"in {loader_name} batch "
                f"{batch_index}: {minimum}"
            )

        if maximum >= number_of_classes:

            fail(
                f"Mask class {maximum} exceeds "
                f"model class range 0.."
                f"{number_of_classes - 1}"
            )

        total_samples += images.shape[0]

        if (
            (batch_index + 1) % 100 == 0
            or batch_index
            == len(sequence) - 1
        ):

            print(
                f"Validated {loader_name} batches: "
                f"{batch_index + 1:,}/"
                f"{len(sequence):,}"
            )

    print()

    print(
        f"Validated real {loader_name} samples: "
        f"{total_samples:,}"
    )

    print(
        f"PASS: All real {loader_name} "
        "loader batches are valid."
    )

    print(
        "PASS: Original mask class values "
        "remain unchanged."
    )


# ======================================================================
# SAVE TRAINING HISTORY
# ======================================================================

def save_history(
    history: tf.keras.callbacks.History
) -> None:

    history_data = {}

    for key, values in history.history.items():

        history_data[key] = [
            float(value)
            for value in values
        ]

    with HISTORY_PATH.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            history_data,
            f,
            indent=2
        )

    print(
        "Training history written:"
    )

    print(
        HISTORY_PATH
    )


# ======================================================================
# SAVE TRAINING AUDIT
# ======================================================================

def save_audit(
    rows: List[Dict[str, str]],
    number_of_classes: int,
    height: int,
    width: int,
    bands: int,
    history: tf.keras.callbacks.History
) -> None:

    split_counts: Dict[str, int] = {}

    for row in rows:

        split = (
            row["split"]
            .strip()
            .lower()
        )

        split_counts[split] = (
            split_counts.get(split, 0)
            + 1
        )

    losses = history.history.get(
        "loss",
        []
    )

    val_losses = history.history.get(
        "val_loss",
        []
    )

    accuracies = history.history.get(
        "pixel_accuracy",
        []
    )

    val_accuracies = history.history.get(
        "val_pixel_accuracy",
        []
    )

    audit = {

        "step": 71,

        "status":
            "COMPLETED",

        "purpose":
            "Actual real MARIDA ML "
            "segmentation training",

        "input_step":
            70,

        "source":
            "Original MARIDA.zip",

        "source_read_only":
            True,

        "real_patches":
            len(rows),

        "official_splits":
            split_counts,

        "training_samples":
            split_counts.get(
                "train",
                0
            ),

        "validation_samples":
            split_counts.get(
                "validation",
                0
            ),

        "test_samples_reserved":
            split_counts.get(
                "test",
                0
            ),

        "image_height":
            height,

        "image_width":
            width,

        "image_bands":
            bands,

        "number_of_model_classes":
            number_of_classes,

        "dense_sargassum_class":
            2,

        "sparse_sargassum_class":
            3,

        "target_semantics":
            "Original MARIDA "
            "classification mask values",

        "scientific_negative":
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

        "split_modified":
            False,

        "test_used_for_training":
            False,

        "test_used_for_validation":
            False,

        "epochs_requested":
            EPOCHS,

        "epochs_completed":
            len(losses),

        "batch_size":
            BATCH_SIZE,

        "learning_rate":
            LEARNING_RATE,

        "model":
            "SARGAWATCH_MARIDA_UNet",

        "final_training_loss":
            float(losses[-1])
            if losses else None,

        "final_validation_loss":
            float(val_losses[-1])
            if val_losses else None,

        "final_training_pixel_accuracy":
            float(accuracies[-1])
            if accuracies else None,

        "final_validation_pixel_accuracy":
            float(val_accuracies[-1])
            if val_accuracies else None,

        "training_completed":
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

    print(
        "Training audit written:"
    )

    print(
        AUDIT_PATH
    )


# ======================================================================
# SAVE SUMMARY
# ======================================================================

def save_summary(
    rows: List[Dict[str, str]],
    train_rows: List[Dict[str, str]],
    validation_rows: List[Dict[str, str]],
    test_rows: List[Dict[str, str]],
    height: int,
    width: int,
    bands: int,
    number_of_classes: int,
    history: tf.keras.callbacks.History
) -> None:

    losses = history.history.get(
        "loss",
        []
    )

    val_losses = history.history.get(
        "val_loss",
        []
    )

    accuracies = history.history.get(
        "pixel_accuracy",
        []
    )

    val_accuracies = history.history.get(
        "val_pixel_accuracy",
        []
    )

    summary = {

        "step": 71,

        "status":
            "COMPLETED",

        "training_performed":
            True,

        "input_step":
            70,

        "real_marida_patches":
            len(rows),

        "train_patches":
            len(train_rows),

        "validation_patches":
            len(validation_rows),

        "test_patches_reserved":
            len(test_rows),

        "image_height":
            height,

        "image_width":
            width,

        "image_bands":
            bands,

        "number_of_classes":
            number_of_classes,

        "dense_sargassum_class":
            2,

        "sparse_sargassum_class":
            3,

        "epochs_requested":
            EPOCHS,

        "epochs_completed":
            len(losses),

        "batch_size":
            BATCH_SIZE,

        "learning_rate":
            LEARNING_RATE,

        "final_training_loss":
            float(losses[-1])
            if losses else None,

        "final_validation_loss":
            float(val_losses[-1])
            if val_losses else None,

        "final_training_pixel_accuracy":
            float(accuracies[-1])
            if accuracies else None,

        "final_validation_pixel_accuracy":
            float(val_accuracies[-1])
            if val_accuracies else None,

        "model_path":
            str(MODEL_PATH),

        "history_path":
            str(HISTORY_PATH),

        "audit_path":
            str(AUDIT_PATH),

        "test_used_for_training":
            False,

        "test_used_for_validation":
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


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner("SARGAWATCH STEP 71")

    print(
        "MARIDA REAL ML TRAINING"
    )

    print()
    print(
        "SCIENTIFIC SAFETY MODE"
    )

    print()

    print(
        "  REAL MARIDA SOURCE DATA"
    )

    print(
        "  ORIGINAL CLASSIFICATION MASKS"
    )

    print(
        "  NO NEW SCIENTIFIC LABELS"
    )

    print(
        "  NO NEGATIVE LABEL CREATION"
    )

    print(
        "  NO LABEL MODIFICATION"
    )

    print(
        "  NO SYNTHETIC VALUES"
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

    print(
        "  ACTUAL ML TRAINING"
    )

    print()

    print(
        "MARIDA classes:"
    )

    print(
        "  Class 2 = Dense Sargassum"
    )

    print(
        "  Class 3 = Sparse Sargassum"
    )

    # ==================================================================
    # REPRODUCIBILITY
    # ==================================================================

    np.random.seed(
        RANDOM_SEED
    )

    tf.random.set_seed(
        RANDOM_SEED
    )

    # ==================================================================
    # OUTPUT DIRECTORY
    # ==================================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ==================================================================
    # INPUT FILES
    # ==================================================================

    banner(
        "0. CHECKING INPUT FILES"
    )

    validate_required_files()

    print(
        "PASS: Step 70 input files found."
    )

    print(
        "PASS: Original MARIDA.zip found."
    )

    # ==================================================================
    # STEP 70
    # ==================================================================

    rows = load_step70()

    validate_step70(
        rows
    )

    # ==================================================================
    # MARIDA ZIP
    # ==================================================================

    members = index_marida_zip()

    validate_zip_members(
        rows,
        members
    )

    # ==================================================================
    # INSPECT ORIGINAL MASKS
    # ==================================================================

    (
        number_of_classes,
        class_counts
    ) = inspect_mask_classes(
        rows
    )

    # ==================================================================
    # SPLIT ROWS
    # ==================================================================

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

    test_rows = [
        row
        for row in rows
        if row["split"]
        .strip()
        .lower()
        == "test"
    ]

    # ==================================================================
    # BUILD REAL LOADERS
    # ==================================================================

    banner(
        "8. BUILDING REAL MARIDA ML LOADERS"
    )

    train_sequence = MaridaSequence(
        train_rows,
        BATCH_SIZE,
        MARIDA_ZIP
    )

    validation_sequence = MaridaSequence(
        validation_rows,
        BATCH_SIZE,
        MARIDA_ZIP
    )

    print(
        f"Train batches: "
        f"{len(train_sequence):,}"
    )

    print(
        f"Validation batches: "
        f"{len(validation_sequence):,}"
    )

    print(
        "Test split is reserved for "
        "independent evaluation."
    )

    # ==================================================================
    # FIRST BATCH
    # ==================================================================

    (
        height,
        width,
        bands
    ) = validate_first_batch(
        train_sequence
    )

    # ==================================================================
    # VALIDATE TRAIN LOADER
    # ==================================================================

    validate_loader(
        train_sequence,
        number_of_classes,
        "training"
    )

    # ==================================================================
    # VALIDATE VALIDATION LOADER
    # ==================================================================

    validate_loader(
        validation_sequence,
        number_of_classes,
        "validation"
    )

    # ==================================================================
    # BUILD MODEL
    # ==================================================================

    banner(
        "9. BUILDING ACTUAL ML MODEL"
    )

    model = build_unet(
        height=height,
        width=width,
        bands=bands,
        number_of_classes=number_of_classes
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    )

    model.compile(
        optimizer=optimizer,
        loss=(
            tf.keras.losses
            .SparseCategoricalCrossentropy()
        ),
        metrics=[
            tf.keras.metrics
            .SparseCategoricalAccuracy(
                name="pixel_accuracy"
            )
        ]
    )

    model.summary()

    print()

    print(
        "PASS: ML segmentation model built."
    )

    print(
        f"Input shape: "
        f"({height}, {width}, {bands})"
    )

    print(
        f"Output classes: "
        f"{number_of_classes}"
    )

    # ==================================================================
    # CALLBACKS
    # ==================================================================

    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(
                MODEL_PATH
            ),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        )
    ]

    # ==================================================================
    # ACTUAL TRAINING
    # ==================================================================

    banner(
        "10. ACTUAL MARIDA ML TRAINING"
    )

    print()

    print(
        "THIS IS THE ACTUAL ML TRAINING STAGE."
    )

    print()

    print(
        f"Training patches:     "
        f"{len(train_rows):,}"
    )

    print(
        f"Validation patches:   "
        f"{len(validation_rows):,}"
    )

    print(
        f"Test patches:         "
        f"{len(test_rows):,}"
    )

    print()

    print(
        f"Maximum epochs:       "
        f"{EPOCHS}"
    )

    print(
        f"Batch size:           "
        f"{BATCH_SIZE}"
    )

    print(
        f"Learning rate:        "
        f"{LEARNING_RATE}"
    )

    print()

    print(
        "No shuffling is performed."
    )

    print(
        "No augmentation is performed."
    )

    print(
        "The official test set is NOT "
        "used for training."
    )

    print()

    print(
        "Starting actual ML training..."
    )

    # ==================================================================
    # ACTUAL MODEL FIT
    # ==================================================================

    history = model.fit(

        train_sequence,

        validation_data=(
            validation_sequence
        ),

        epochs=EPOCHS,

        shuffle=False,

        callbacks=callbacks,

        verbose=1
    )

    # ==================================================================
    # SAVE FINAL MODEL
    # ==================================================================

    banner(
        "11. SAVING TRAINED MODEL"
    )

    model.save(
        MODEL_PATH
    )

    print(
        "PASS: Trained MARIDA ML model saved:"
    )

    print(
        MODEL_PATH
    )

    # ==================================================================
    # SAVE HISTORY
    # ==================================================================

    save_history(
        history
    )

    # ==================================================================
    # FINAL TRAINING RESULTS
    # ==================================================================

    banner(
        "12. FINAL TRAINING RESULTS"
    )

    losses = history.history.get(
        "loss",
        []
    )

    val_losses = history.history.get(
        "val_loss",
        []
    )

    accuracies = history.history.get(
        "pixel_accuracy",
        []
    )

    val_accuracies = history.history.get(
        "val_pixel_accuracy",
        []
    )

    epochs_completed = len(
        losses
    )

    print(
        f"Epochs completed: "
        f"{epochs_completed}"
    )

    if losses:

        print(
            f"Final training loss: "
            f"{losses[-1]:.6f}"
        )

    if val_losses:

        print(
            f"Final validation loss: "
            f"{val_losses[-1]:.6f}"
        )

    if accuracies:

        print(
            f"Final training pixel accuracy: "
            f"{accuracies[-1]:.6f}"
        )

    if val_accuracies:

        print(
            f"Final validation pixel accuracy: "
            f"{val_accuracies[-1]:.6f}"
        )

    # ==================================================================
    # AUDIT
    # ==================================================================

    save_audit(
        rows=rows,
        number_of_classes=number_of_classes,
        height=height,
        width=width,
        bands=bands,
        history=history
    )

    # ==================================================================
    # SUMMARY
    # ==================================================================

    save_summary(
        rows=rows,
        train_rows=train_rows,
        validation_rows=validation_rows,
        test_rows=test_rows,
        height=height,
        width=width,
        bands=bands,
        number_of_classes=number_of_classes,
        history=history
    )

    print()
    print(
        "Training summary written:"
    )

    print(
        SUMMARY_PATH
    )

    # ==================================================================
    # FINAL
    # ==================================================================

    banner(
        "STEP 71 COMPLETED SUCCESSFULLY"
    )

    print(
        "ACTUAL MARIDA ML TRAINING COMPLETED"
    )

    print()

    print(
        f"Real MARIDA patches: "
        f"{len(rows):,}"
    )

    print(
        f"Train:              "
        f"{len(train_rows):,}"
    )

    print(
        f"Validation:         "
        f"{len(validation_rows):,}"
    )

    print(
        f"Test reserved:      "
        f"{len(test_rows):,}"
    )

    print()

    print(
        "Original MARIDA classification "
        "masks preserved."
    )

    print(
        "No scientific-negative labels created."
    )

    print(
        "No synthetic values created."
    )

    print(
        "No augmentation performed."
    )

    print(
        "No shuffling performed."
    )

    print(
        "Official splits were not modified."
    )

    print(
        "Official test set was not used "
        "for training or validation."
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
        "TRAINING HISTORY:"
    )

    print(
        HISTORY_PATH
    )

    print()

    print(
        "TRAINING AUDIT:"
    )

    print(
        AUDIT_PATH
    )

    print()

    print(
        "TRAINING SUMMARY:"
    )

    print(
        SUMMARY_PATH
    )

    print()

    print(
        "NEXT STEP:"
    )

    print(
        "Step 72 should perform independent "
        "evaluation on the official 359-patch "
        "MARIDA test split."
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    main()