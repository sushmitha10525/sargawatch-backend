"""
======================================================================
SARGAWATCH STEP 97
CORRECTED MARIDA SEMANTIC SEGMENTATION TRAINING
======================================================================

DATASET
-------
MARIDA

EXPECTED STRUCTURE
------------------

MARIDA/
├── patches/
│   ├── S2_<SCENE_ID>/
│   │   ├── S2_<SCENE_ID>_<PATCH>.tif
│   │   ├── S2_<SCENE_ID>_<PATCH>_cl.tif
│   │   └── S2_<SCENE_ID>_<PATCH>_conf.tif
│   │
├── splits/
│   ├── train_X.txt
│   ├── val_X.txt
│   └── test_X.txt
│
└── labels_mapping.txt


EXAMPLE
-------

Split ID:

    7-3-20_18QYG_11

Actual scene directory:

    patches/S2_7-3-20_18QYG/

Actual files:

    S2_7-3-20_18QYG_11.tif
    S2_7-3-20_18QYG_11_cl.tif
    S2_7-3-20_18QYG_11_conf.tif


SCIENTIFIC SAFETY
-----------------

NO synthetic values
NO synthetic labels
NO imputation
NO interpolation
NO spatial averaging
NO temporal interpolation
NO environmental values created
NO modification of original MARIDA files

NON-FINITE DATA
---------------

Non-finite source image/label patches are excluded.

They are NOT repaired.

TEST
----

Official TEST IDs are read.

TEST pixel values are NOT decoded.

NORMALIZATION
-------------

TRAIN-only min/max normalization.

VALIDATION uses TRAIN statistics.

MODEL
-----

Input:
    256 x 256 x 11

Output:
    256 x 256 x 16

U-Net:
    16 -> 32 -> 64 -> 128
    128 -> 64 -> 32 -> 16

Expected parameters:
    488704

TRAINING
--------

Batch size:
    1

Epochs:
    50

Learning rate:
    1e-4

Dense Sargassum class:
    2

Sparse Sargassum class:
    3

======================================================================
"""

from __future__ import annotations

# ======================================================================
# ENVIRONMENT
# ======================================================================

import os

os.environ.setdefault(
    "TF_CPP_MIN_LOG_LEVEL",
    "1"
)

# ======================================================================
# IMPORTS
# ======================================================================

import csv
import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
import tensorflow as tf

from tensorflow.keras import Model
from tensorflow.keras import layers
from tensorflow.keras.callbacks import (
    CSVLogger,
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)
from tensorflow.keras.optimizers import Adam


# ======================================================================
# CONFIGURATION
# ======================================================================

SEED = 97

IMAGE_HEIGHT = 256
IMAGE_WIDTH = 256
IMAGE_CHANNELS = 11

NUM_CLASSES = 16

DENSE_SARGASSUM_CLASS = 2
SPARSE_SARGASSUM_CLASS = 3

SARGASSUM_CLASSES = (
    DENSE_SARGASSUM_CLASS,
    SPARSE_SARGASSUM_CLASS,
)

BATCH_SIZE = 1

EPOCHS = 50

LEARNING_RATE = 1e-4

MIN_LEARNING_RATE = 1e-6

SARGASSUM_CLASS_WEIGHT = 25.0

TVERSKY_ALPHA = 0.30
TVERSKY_BETA = 0.70

DICE_WEIGHT = 0.30
TVERSKY_WEIGHT = 0.70


# ======================================================================
# RUN MODE
# ======================================================================
#
# AUTO
# ----
# If model exists:
#     load model
#
# Otherwise:
#     train model
#
# TRAIN
# -----
# Train model.
#
# VALIDATE
# --------
# Load existing model and validate.
#
# ======================================================================

RUN_MODE = "AUTO"


# ======================================================================
# PATHS
# ======================================================================

SCRIPT_DIR = Path(
    __file__
).resolve().parent

MARIDA_ROOT = (
    SCRIPT_DIR
    / "datasets"
    / "satellite_sargassum"
    / "MARIDA"
)

PATCH_ROOT = (
    MARIDA_ROOT
    / "patches"
)

SPLIT_ROOT = (
    MARIDA_ROOT
    / "splits"
)

TRAIN_SPLIT = (
    SPLIT_ROOT
    / "train_X.txt"
)

VAL_SPLIT = (
    SPLIT_ROOT
    / "val_X.txt"
)

TEST_SPLIT = (
    SPLIT_ROOT
    / "test_X.txt"
)

LABEL_MAPPING = (
    MARIDA_ROOT
    / "labels_mapping.txt"
)


# ======================================================================
# OUTPUTS
# ======================================================================

OUTPUT_ROOT = (
    SCRIPT_DIR
    / "processed_data"
    / "step97_corrected_marida"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_PATH = (
    OUTPUT_ROOT
    / "step97_corrected_marida_segmentation_model.keras"
)

BEST_MODEL_PATH = (
    OUTPUT_ROOT
    / "step97_best_model.keras"
)

TRAINING_LOG_PATH = (
    OUTPUT_ROOT
    / "step97_training_log.csv"
)

EXECUTION_LOG_PATH = (
    OUTPUT_ROOT
    / "step97_execution.log"
)

INVALID_PATCHES_PATH = (
    OUTPUT_ROOT
    / "step97_invalid_patches.csv"
)

CLASS_DISTRIBUTION_PATH = (
    OUTPUT_ROOT
    / "step97_class_distribution.json"
)

NORMALIZATION_PATH = (
    OUTPUT_ROOT
    / "step97_train_normalization.json"
)

VALIDATION_METRICS_PATH = (
    OUTPUT_ROOT
    / "step97_validation_metrics.json"
)

VALIDATION_AUDIT_PATH = (
    OUTPUT_ROOT
    / "step97_validation_audit.json"
)

VALIDATION_PATCH_SUMMARY_PATH = (
    OUTPUT_ROOT
    / "step97_validation_patch_summary.csv"
)


# ======================================================================
# DOCUMENTED NON-FINITE MARIDA PATCHES
# ======================================================================

KNOWN_MARIDA_NAN_PATCHES = {

    # TRAIN
    "21-2-17_16PCC_0",

    # VALIDATION
    "18-9-20_16PCC_47",
    "18-9-20_16PCC_48",
    "18-9-20_16PCC_50",

    # TEST
    "30-8-18_16PCC_0",
    "30-8-18_16PCC_1",
    "30-8-18_16PCC_2",
}


# ======================================================================
# REPRODUCIBILITY
# ======================================================================

random.seed(
    SEED
)

np.random.seed(
    SEED
)

tf.random.set_seed(
    SEED
)

try:

    tf.config.experimental.enable_op_determinism()

except Exception:

    pass


# ======================================================================
# LOGGING
# ======================================================================

logger = logging.getLogger(
    "SARGAWATCH_STEP97"
)

logger.setLevel(
    logging.INFO
)

logger.handlers.clear()

formatter = logging.Formatter(
    "%(asctime)s | %(levelname)s | %(message)s"
)

console_handler = logging.StreamHandler()

console_handler.setFormatter(
    formatter
)

file_handler = logging.FileHandler(
    EXECUTION_LOG_PATH,
    mode="a",
    encoding="utf-8"
)

file_handler.setFormatter(
    formatter
)

logger.addHandler(
    console_handler
)

logger.addHandler(
    file_handler
)


def log_section(
    title: str
) -> None:

    logger.info(
        "=" * 70
    )

    logger.info(
        title
    )

    logger.info(
        "=" * 70
    )


# ======================================================================
# START
# ======================================================================

log_section(
    "SARGAWATCH STEP 97 - CORRECTED MARIDA SEGMENTATION"
)

logger.info(
    "SCIENTIFIC SAFETY MODE"
)

logger.info(
    "NO synthetic values"
)

logger.info(
    "NO synthetic labels"
)

logger.info(
    "NO imputation"
)

logger.info(
    "NO interpolation"
)

logger.info(
    "NO spatial averaging"
)

logger.info(
    "NO temporal interpolation"
)

logger.info(
    "NO environmental values created"
)

logger.info(
    "NO MARIDA source modification"
)

logger.info(
    "Official TEST pixels NOT decoded"
)

logger.info(
    "One-patch-at-a-time loading"
)


# ======================================================================
# VERIFY DATASET
# ======================================================================

log_section(
    "VERIFYING MARIDA DATASET"
)

logger.info(
    "MARIDA ROOT: %s",
    MARIDA_ROOT
)

required_paths = [

    MARIDA_ROOT,

    PATCH_ROOT,

    SPLIT_ROOT,

    TRAIN_SPLIT,

    VAL_SPLIT,

    TEST_SPLIT,

    LABEL_MAPPING,
]

for path in required_paths:

    if not path.exists():

        raise FileNotFoundError(
            f"Required MARIDA path missing: {path}"
        )

    logger.info(
        "PASS: %s",
        path
    )


# ======================================================================
# READ LABEL MAPPING
# ======================================================================

log_section(
    "READING LABEL MAPPING"
)

label_mapping_text = LABEL_MAPPING.read_text(
    encoding="utf-8",
    errors="ignore"
)

logger.info(
    "labels_mapping.txt loaded."
)

logger.info(
    "Label mapping characters: %d",
    len(label_mapping_text)
)


# ======================================================================
# SPLIT LOADER
# ======================================================================

def clean_patch_id(
    line: str
) -> Optional[str]:

    line = line.strip()

    if not line:

        return None

    if line.startswith("#"):

        return None

    token = line.split()[0]

    for extension in (
        ".tif",
        ".TIF",
        ".tiff",
        ".TIFF",
    ):

        if token.endswith(
            extension
        ):

            token = token[
                :-len(extension)
            ]

            break

    if token.startswith(
        "S2_"
    ):

        token = token[3:]

    return token


def load_split_ids(
    path: Path
) -> List[str]:

    ids: List[str] = []

    with path.open(
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as file:

        for line in file:

            patch_id = clean_patch_id(
                line
            )

            if patch_id:

                ids.append(
                    patch_id
                )

    return list(
        dict.fromkeys(
            ids
        )
    )


train_ids = load_split_ids(
    TRAIN_SPLIT
)

val_ids = load_split_ids(
    VAL_SPLIT
)

test_ids = load_split_ids(
    TEST_SPLIT
)

logger.info(
    "Official TRAIN IDs: %d",
    len(train_ids)
)

logger.info(
    "Official VALIDATION IDs: %d",
    len(val_ids)
)

logger.info(
    "Official TEST IDs: %d",
    len(test_ids)
)


# ======================================================================
# SPLIT DISJOINTNESS
# ======================================================================

train_set = set(
    train_ids
)

val_set = set(
    val_ids
)

test_set = set(
    test_ids
)

if not train_set.isdisjoint(
    val_set
):

    raise RuntimeError(
        "TRAIN and VALIDATION overlap."
    )

if not train_set.isdisjoint(
    test_set
):

    raise RuntimeError(
        "TRAIN and TEST overlap."
    )

if not val_set.isdisjoint(
    test_set
):

    raise RuntimeError(
        "VALIDATION and TEST overlap."
    )

logger.info(
    "TRAIN/VALIDATION/TEST disjointness: PASS"
)


# ======================================================================
# BUILD ACTUAL MARIDA PATCH INDEX
# ======================================================================
#
# IMPORTANT:
#
# A MARIDA patch ID is NOT a directory.
#
# Example:
#
#     7-3-20_18QYG_11
#
# belongs to:
#
#     S2_7-3-20_18QYG/
#
# and the actual image is:
#
#     S2_7-3-20_18QYG_11.tif
#
# ======================================================================

def build_marida_patch_index() -> Dict[
    str,
    Dict[str, Optional[Path]]
]:

    log_section(
        "BUILDING MARIDA PATCH INDEX"
    )

    index: Dict[
        str,
        Dict[str, Optional[Path]]
    ] = {}

    scene_count = 0

    image_count = 0

    for scene_dir in sorted(
        PATCH_ROOT.iterdir()
    ):

        if not scene_dir.is_dir():

            continue

        if not scene_dir.name.startswith(
            "S2_"
        ):

            continue

        scene_count += 1

        for image_path in sorted(
            scene_dir.glob(
                "S2_*.tif"
            )
        ):

            filename = image_path.name

            if filename.endswith(
                "_cl.tif"
            ):

                continue

            if filename.endswith(
                "_conf.tif"
            ):

                continue

            if not filename.endswith(
                ".tif"
            ):

                continue

            stem = image_path.stem

            if not stem.startswith(
                "S2_"
            ):

                continue

            patch_id = stem[3:]

            label_path = (
                scene_dir
                / f"{stem}_cl.tif"
            )

            confidence_path = (
                scene_dir
                / f"{stem}_conf.tif"
            )

            if not label_path.is_file():

                label_path = None

            if not confidence_path.is_file():

                confidence_path = None

            index[patch_id] = {

                "image":
                    image_path,

                "label":
                    label_path,

                "confidence":
                    confidence_path,
            }

            image_count += 1

    logger.info(
        "MARIDA scene directories: %d",
        scene_count
    )

    logger.info(
        "MARIDA image patch files: %d",
        image_count
    )

    logger.info(
        "MARIDA patch index entries: %d",
        len(index)
    )

    return index


MARIDA_PATCH_INDEX = (
    build_marida_patch_index()
)


# ======================================================================
# INDEX REPORT
# ======================================================================

def report_missing_ids(
    ids: List[str],
    split_name: str
) -> None:

    missing = [

        patch_id

        for patch_id in ids

        if patch_id
        not in MARIDA_PATCH_INDEX
    ]

    logger.info(
        "%s IDs missing from index: %d",
        split_name,
        len(missing)
    )

    for patch_id in missing[:20]:

        logger.warning(
            "%s missing patch: %s",
            split_name,
            patch_id
        )

    if len(missing) > 20:

        logger.warning(
            "%s additional missing IDs: %d",
            split_name,
            len(missing) - 20
        )


report_missing_ids(
    train_ids,
    "TRAIN"
)

report_missing_ids(
    val_ids,
    "VALIDATION"
)

report_missing_ids(
    test_ids,
    "TEST"
)


# ======================================================================
# PATCH LOCATOR
# ======================================================================

def locate_patch_files(
    patch_id: str
) -> Tuple[
    Path,
    Path,
    Optional[Path]
]:

    if patch_id not in (
        MARIDA_PATCH_INDEX
    ):

        raise FileNotFoundError(
            "Patch ID not found in MARIDA index: "
            f"{patch_id}"
        )

    record = (
        MARIDA_PATCH_INDEX[
            patch_id
        ]
    )

    image_path = record[
        "image"
    ]

    label_path = record[
        "label"
    ]

    confidence_path = record[
        "confidence"
    ]

    if image_path is None:

        raise FileNotFoundError(
            f"Image missing for patch: {patch_id}"
        )

    if label_path is None:

        raise FileNotFoundError(
            "Classification mask missing "
            f"for patch: {patch_id}"
        )

    if not image_path.is_file():

        raise FileNotFoundError(
            f"Image file missing: {image_path}"
        )

    if not label_path.is_file():

        raise FileNotFoundError(
            f"Classification mask missing: {label_path}"
        )

    return (
        image_path,
        label_path,
        confidence_path
    )


# ======================================================================
# RASTER READER
# ======================================================================

def read_raster(
    path: Path
) -> np.ndarray:

    with rasterio.open(
        path
    ) as src:

        data = src.read()

    return np.asarray(
        data
    )


# ======================================================================
# IMAGE STANDARDIZATION
# ======================================================================

def standardize_image(
    array: np.ndarray
) -> np.ndarray:

    array = np.asarray(
        array
    )

    if array.ndim != 3:

        raise ValueError(
            "Image must be 3-D. "
            f"Shape={array.shape}"
        )

    # Rasterio:
    #
    # C,H,W
    #
    if (
        array.shape[0]
        ==
        IMAGE_CHANNELS
        and
        array.shape[1]
        ==
        IMAGE_HEIGHT
        and
        array.shape[2]
        ==
        IMAGE_WIDTH
    ):

        array = np.transpose(
            array,
            (
                1,
                2,
                0
            )
        )

    elif (
        array.shape[0]
        ==
        IMAGE_HEIGHT
        and
        array.shape[1]
        ==
        IMAGE_WIDTH
        and
        array.shape[2]
        ==
        IMAGE_CHANNELS
    ):

        pass

    else:

        raise ValueError(
            "Unexpected image shape: "
            f"{array.shape}"
        )

    if array.shape != (
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        IMAGE_CHANNELS
    ):

        raise ValueError(
            "Final image shape incorrect: "
            f"{array.shape}"
        )

    return array


# ======================================================================
# LABEL STANDARDIZATION
# ======================================================================

def standardize_label(
    array: np.ndarray
) -> np.ndarray:

    array = np.asarray(
        array
    )

    if array.ndim == 3:

        if array.shape[0] == 1:

            array = array[0]

        elif array.shape[-1] == 1:

            array = array[
                ...,
                0
            ]

        else:

            raise ValueError(
                "Unexpected label shape: "
                f"{array.shape}"
            )

    if array.ndim != 2:

        raise ValueError(
            "Label must be 2-D: "
            f"{array.shape}"
        )

    if array.shape != (
        IMAGE_HEIGHT,
        IMAGE_WIDTH
    ):

        raise ValueError(
            "Unexpected label size: "
            f"{array.shape}"
        )

    return array


# ======================================================================
# PATCH VALIDATION
# ======================================================================

invalid_records: List[
    Dict[str, str]
] = []


def validate_patch(
    patch_id: str
) -> Tuple[
    bool,
    str
]:

    # --------------------------------------------------------------
    # Known source-quality exclusion.
    # --------------------------------------------------------------

    if patch_id in (
        KNOWN_MARIDA_NAN_PATCHES
    ):

        return (
            False,
            "documented MARIDA non-finite source patch"
        )

    try:

        image_path, label_path, _ = (
            locate_patch_files(
                patch_id
            )
        )

        image_raw = read_raster(
            image_path
        )

        label_raw = read_raster(
            label_path
        )

        image = standardize_image(
            image_raw
        )

        labels = standardize_label(
            label_raw
        )

        # ----------------------------------------------------------
        # NO NaN / Inf accepted.
        # ----------------------------------------------------------

        if not np.isfinite(
            image
        ).all():

            nonfinite_count = int(
                np.size(image)
                -
                np.count_nonzero(
                    np.isfinite(image)
                )
            )

            return (
                False,
                "nonfinite_image_values="
                f"{nonfinite_count}"
            )

        if not np.isfinite(
            labels
        ).all():

            nonfinite_count = int(
                np.size(labels)
                -
                np.count_nonzero(
                    np.isfinite(labels)
                )
            )

            return (
                False,
                "nonfinite_label_values="
                f"{nonfinite_count}"
            )

        # ----------------------------------------------------------
        # LABEL RANGE.
        # ----------------------------------------------------------

        label_min = float(
            np.min(
                labels
            )
        )

        label_max = float(
            np.max(
                labels
            )
        )

        if label_min < 0:

            return (
                False,
                f"negative_label_value={label_min}"
            )

        if label_max >= NUM_CLASSES:

            return (
                False,
                f"label_value_above_15={label_max}"
            )

        # ----------------------------------------------------------
        # LABEL INTEGER.
        # ----------------------------------------------------------

        if not np.all(
            labels
            ==
            np.floor(
                labels
            )
        ):

            return (
                False,
                "label_contains_non_integer_values"
            )

        return (
            True,
            ""
        )

    except Exception as exc:

        return (
            False,
            str(exc)
        )


# ======================================================================
# VALIDATE SPLIT
# ======================================================================

def validate_split(
    ids: List[str],
    split_name: str
) -> List[str]:

    log_section(
        f"VALIDATING {split_name} PATCHES"
    )

    valid_ids: List[str] = []

    total = len(
        ids
    )

    for position, patch_id in enumerate(
        ids,
        start=1
    ):

        valid, reason = (
            validate_patch(
                patch_id
            )
        )

        if valid:

            valid_ids.append(
                patch_id
            )

        else:

            invalid_records.append(
                {
                    "split":
                        split_name,

                    "patch_id":
                        patch_id,

                    "reason":
                        reason,
                }
            )

            logger.warning(
                "Excluded invalid %s patch: %s | %s",
                split_name,
                patch_id,
                reason
            )

        if (
            position % 25 == 0
            or
            position == total
        ):

            logger.info(
                "%s processed %d/%d | valid %d",
                split_name,
                position,
                total,
                len(valid_ids)
            )

    logger.info(
        "%s valid patches: %d",
        split_name,
        len(valid_ids)
    )

    return valid_ids


valid_train_ids = validate_split(
    train_ids,
    "TRAIN"
)

valid_val_ids = validate_split(
    val_ids,
    "VALIDATION"
)


# ======================================================================
# SAVE INVALID PATCH AUDIT
# ======================================================================

with INVALID_PATCHES_PATH.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "split",
            "patch_id",
            "reason"
        ]
    )

    writer.writeheader()

    writer.writerows(
        invalid_records
    )

logger.info(
    "Invalid patch audit saved: %s",
    INVALID_PATCHES_PATH
)


# ======================================================================
# REQUIRED DATASET SAFETY
# ======================================================================

if not valid_train_ids:

    raise RuntimeError(
        "No valid TRAIN patches remain."
    )

if not valid_val_ids:

    raise RuntimeError(
        "No valid VALIDATION patches remain."
    )


# ======================================================================
# REPORT SOURCE EXCLUSIONS
# ======================================================================

logger.info(
    "Known/documented source-quality exclusions:"
)

for record in invalid_records:

    if record[
        "patch_id"
    ] in KNOWN_MARIDA_NAN_PATCHES:

        logger.info(
            "  %s | %s | %s",
            record["split"],
            record["patch_id"],
            record["reason"]
        )


# ======================================================================
# TRAIN-ONLY NORMALIZATION
# ======================================================================

def calculate_train_minmax(
    ids: List[str]
) -> Tuple[
    np.ndarray,
    np.ndarray
]:

    log_section(
        "CALCULATING TRAIN-ONLY NORMALIZATION"
    )

    channel_min = np.full(
        IMAGE_CHANNELS,
        np.inf,
        dtype=np.float64
    )

    channel_max = np.full(
        IMAGE_CHANNELS,
        -np.inf,
        dtype=np.float64
    )

    for position, patch_id in enumerate(
        ids,
        start=1
    ):

        image_path, _, _ = (
            locate_patch_files(
                patch_id
            )
        )

        image_raw = read_raster(
            image_path
        )

        image = standardize_image(
            image_raw
        )

        if not np.isfinite(
            image
        ).all():

            raise RuntimeError(
                "Non-finite TRAIN source reached "
                "normalization: "
                f"{patch_id}"
            )

        image = image.astype(
            np.float32,
            copy=False
        )

        for channel in range(
            IMAGE_CHANNELS
        ):

            values = image[
                ...,
                channel
            ]

            local_min = float(
                np.min(
                    values
                )
            )

            local_max = float(
                np.max(
                    values
                )
            )

            channel_min[
                channel
            ] = min(
                channel_min[
                    channel
                ],
                local_min
            )

            channel_max[
                channel
            ] = max(
                channel_max[
                    channel
                ],
                local_max
            )

        if (
            position % 25 == 0
            or
            position == len(ids)
        ):

            logger.info(
                "TRAIN normalization scan %d/%d",
                position,
                len(ids)
            )

    if not np.isfinite(
        channel_min
    ).all():

        raise RuntimeError(
            "TRAIN normalization minimum contains "
            "non-finite values."
        )

    if not np.isfinite(
        channel_max
    ).all():

        raise RuntimeError(
            "TRAIN normalization maximum contains "
            "non-finite values."
        )

    if np.any(
        channel_max <= channel_min
    ):

        bad_channels = [
            int(i)
            for i in np.where(
                channel_max <= channel_min
            )[0]
        ]

        raise RuntimeError(
            "Invalid normalization range in "
            f"channels: {bad_channels}"
        )

    return (
        channel_min.astype(
            np.float32
        ),
        channel_max.astype(
            np.float32
        )
    )


train_min, train_max = (
    calculate_train_minmax(
        valid_train_ids
    )
)


# ======================================================================
# SAVE NORMALIZATION
# ======================================================================

normalization = {

    "method":
        "TRAIN_ONLY_MIN_MAX",

    "train_patch_count":
        len(valid_train_ids),

    "channels":
        IMAGE_CHANNELS,

    "minimum":
        train_min.tolist(),

    "maximum":
        train_max.tolist(),

    "validation_uses_train_statistics":
        True,

    "test_pixels_decoded":
        False,

    "scientific_safety": {

        "synthetic_values":
            False,

        "synthetic_labels":
            False,

        "imputation":
            False,

        "interpolation":
            False,

        "spatial_averaging":
            False,

        "temporal_interpolation":
            False,

        "environmental_values_created":
            False,

        "source_files_modified":
            False,
    }
}

NORMALIZATION_PATH.write_text(
    json.dumps(
        normalization,
        indent=2
    ),
    encoding="utf-8"
)

logger.info(
    "TRAIN normalization minimum:"
)

logger.info(
    "%s",
    train_min
)

logger.info(
    "TRAIN normalization maximum:"
)

logger.info(
    "%s",
    train_max
)


# ======================================================================
# MEMORY-SAFE NORMALIZED PATCH LOADER
# ======================================================================

def load_normalized_patch(
    patch_id: str
) -> Tuple[
    np.ndarray,
    np.ndarray
]:

    image_path, label_path, _ = (
        locate_patch_files(
            patch_id
        )
    )

    image_raw = read_raster(
        image_path
    )

    label_raw = read_raster(
        label_path
    )

    image = standardize_image(
        image_raw
    )

    labels = standardize_label(
        label_raw
    )

    # --------------------------------------------------------------
    # Never repair source data.
    # --------------------------------------------------------------

    if not np.isfinite(
        image
    ).all():

        raise ValueError(
            "Non-finite source image encountered: "
            f"{patch_id}. "
            "No replacement performed."
        )

    if not np.isfinite(
        labels
    ).all():

        raise ValueError(
            "Non-finite source label encountered: "
            f"{patch_id}. "
            "No replacement performed."
        )

    image = image.astype(
        np.float32,
        copy=False
    )

    labels = labels.astype(
        np.int32,
        copy=False
    )

    # --------------------------------------------------------------
    # TRAIN statistics.
    # --------------------------------------------------------------

    denominator = (
        train_max
        -
        train_min
    )

    image = (

        image
        -
        train_min.reshape(
            1,
            1,
            IMAGE_CHANNELS
        )

    ) / denominator.reshape(
        1,
        1,
        IMAGE_CHANNELS
    )

    if not np.isfinite(
        image
    ).all():

        raise ValueError(
            "Normalization produced non-finite "
            f"values for {patch_id}"
        )

    return (
        image.astype(
            np.float32,
            copy=False
        ),
        labels
    )


# ======================================================================
# TF.DATA
# ======================================================================

def build_dataset(
    ids: List[str],
    shuffle: bool
) -> tf.data.Dataset:

    def generator():

        indices = np.arange(
            len(ids)
        )

        if shuffle:

            rng = np.random.default_rng(
                SEED
            )

            rng.shuffle(
                indices
            )

        for index in indices:

            patch_id = ids[
                int(index)
            ]

            image, labels = (
                load_normalized_patch(
                    patch_id
                )
            )

            yield (
                image,
                labels
            )

    output_signature = (

        tf.TensorSpec(
            shape=(
                IMAGE_HEIGHT,
                IMAGE_WIDTH,
                IMAGE_CHANNELS
            ),
            dtype=tf.float32
        ),

        tf.TensorSpec(
            shape=(
                IMAGE_HEIGHT,
                IMAGE_WIDTH
            ),
            dtype=tf.int32
        )
    )

    dataset = (
        tf.data.Dataset
        .from_generator(
            generator,
            output_signature=
                output_signature
        )
    )

    if shuffle:

        dataset = dataset.shuffle(
            buffer_size=min(
                8,
                max(
                    1,
                    len(ids)
                )
            ),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.batch(
        BATCH_SIZE,
        drop_remainder=False
    )

    dataset = dataset.prefetch(
        1
    )

    return dataset


train_dataset = build_dataset(
    valid_train_ids,
    shuffle=True
)

validation_dataset = build_dataset(
    valid_val_ids,
    shuffle=False
)


# ======================================================================
# CLASS DISTRIBUTION
# ======================================================================

def calculate_class_distribution(
    ids: List[str]
) -> Dict:

    log_section(
        "CALCULATING TRAIN CLASS DISTRIBUTION"
    )

    counts = np.zeros(
        NUM_CLASSES,
        dtype=np.int64
    )

    for position, patch_id in enumerate(
        ids,
        start=1
    ):

        _, label_path, _ = (
            locate_patch_files(
                patch_id
            )
        )

        label_raw = read_raster(
            label_path
        )

        labels = standardize_label(
            label_raw
        )

        labels = labels.astype(
            np.int32,
            copy=False
        )

        patch_counts = np.bincount(
            labels.reshape(
                -1
            ),
            minlength=NUM_CLASSES
        )

        counts += patch_counts[
            :NUM_CLASSES
        ]

        if (
            position % 25 == 0
            or
            position == len(ids)
        ):

            logger.info(
                "Class distribution scan %d/%d",
                position,
                len(ids)
            )

    dense_pixels = int(
        counts[
            DENSE_SARGASSUM_CLASS
        ]
    )

    sparse_pixels = int(
        counts[
            SPARSE_SARGASSUM_CLASS
        ]
    )

    combined_pixels = (
        dense_pixels
        +
        sparse_pixels
    )

    return {

        "num_classes":
            NUM_CLASSES,

        "pixel_counts": {

            str(class_id):
                int(
                    counts[
                        class_id
                    ]
                )

            for class_id in range(
                NUM_CLASSES
            )
        },

        "total_pixels":
            int(
                counts.sum()
            ),

        "dense_sargassum_pixels":
            dense_pixels,

        "sparse_sargassum_pixels":
            sparse_pixels,

        "combined_sargassum_pixels":
            combined_pixels,

        "train_patch_count":
            len(ids),
    }


class_distribution = (
    calculate_class_distribution(
        valid_train_ids
    )
)

CLASS_DISTRIBUTION_PATH.write_text(
    json.dumps(
        class_distribution,
        indent=2
    ),
    encoding="utf-8"
)

logger.info(
    "TRAIN total pixels: %d",
    class_distribution[
        "total_pixels"
    ]
)

logger.info(
    "Dense Sargassum pixels: %d",
    class_distribution[
        "dense_sargassum_pixels"
    ]
)

logger.info(
    "Sparse Sargassum pixels: %d",
    class_distribution[
        "sparse_sargassum_pixels"
    ]
)

logger.info(
    "Combined Sargassum pixels: %d",
    class_distribution[
        "combined_sargassum_pixels"
    ]
)


# ======================================================================
# CUSTOM LOSS
# ======================================================================

@tf.keras.utils.register_keras_serializable(
    package="SARGAWATCH"
)
class SargassumFocusedLoss(
    tf.keras.losses.Loss
):

    def __init__(
        self,
        class_weight=25.0,
        tversky_alpha=0.30,
        tversky_beta=0.70,
        dice_weight=0.30,
        tversky_weight=0.70,
        reduction=(
            tf.keras.losses.Reduction
            .SUM_OVER_BATCH_SIZE
        ),
        name="sargassum_focused_loss",
        **kwargs
    ):

        super().__init__(
            reduction=reduction,
            name=name,
            **kwargs
        )

        self.class_weight = float(
            class_weight
        )

        self.tversky_alpha = float(
            tversky_alpha
        )

        self.tversky_beta = float(
            tversky_beta
        )

        self.dice_weight = float(
            dice_weight
        )

        self.tversky_weight = float(
            tversky_weight
        )

    def call(
        self,
        y_true,
        y_pred
    ):

        # ==============================================================
        # TYPES
        # ==============================================================

        y_true = tf.cast(
            y_true,
            tf.int32
        )

        y_pred = tf.cast(
            y_pred,
            tf.float32
        )

        # ==============================================================
        # ONE-HOT
        # ==============================================================

        one_hot = tf.one_hot(
            y_true,
            depth=NUM_CLASSES,
            dtype=tf.float32
        )

        # ==============================================================
        # CROSS ENTROPY
        # ==============================================================

        cross_entropy = (
            tf.keras.losses
            .sparse_categorical_crossentropy(
                y_true,
                y_pred,
                from_logits=False
            )
        )

        cross_entropy = tf.cast(
            cross_entropy,
            tf.float32
        )

        # ==============================================================
        # FIXED TENSOR INDEXING
        # ==============================================================
        #
        # DO NOT DO:
        #
        # one_hot[..., [2, 3]]
        #
        # TensorFlow rejects Python list indexing.
        #
        # Instead explicitly select class 2 and class 3.
        # ==============================================================

        dense_true = one_hot[
            ...,
            DENSE_SARGASSUM_CLASS
        ]

        sparse_true = one_hot[
            ...,
            SPARSE_SARGASSUM_CLASS
        ]

        sargassum_true = tf.maximum(
            dense_true,
            sparse_true
        )

        # ==============================================================
        # WEIGHTED CROSS ENTROPY
        # ==============================================================

        weighted_ce = (

            cross_entropy

            *

            (
                1.0

                +

                (
                    self.class_weight
                    -
                    1.0
                )

                *

                sargassum_true
            )
        )

        ce_loss = tf.reduce_mean(
            weighted_ce
        )

        # ==============================================================
        # PREDICTION FOR CLASS 2 AND 3
        # ==============================================================

        dense_pred = y_pred[
            ...,
            DENSE_SARGASSUM_CLASS
        ]

        sparse_pred = y_pred[
            ...,
            SPARSE_SARGASSUM_CLASS
        ]

        sargassum_pred = (
            dense_pred
            +
            sparse_pred
        )

        # ==============================================================
        # SMOOTHING
        # ==============================================================

        smooth = tf.constant(
            1e-6,
            dtype=tf.float32
        )

        # ==============================================================
        # DICE
        # ==============================================================

        intersection = tf.reduce_sum(
            sargassum_true
            *
            sargassum_pred,
            axis=[
                1,
                2
            ]
        )

        true_sum = tf.reduce_sum(
            sargassum_true,
            axis=[
                1,
                2
            ]
        )

        prediction_sum = tf.reduce_sum(
            sargassum_pred,
            axis=[
                1,
                2
            ]
        )

        dice = (

            2.0
            *
            intersection
            +
            smooth

        ) / (

            true_sum
            +
            prediction_sum
            +
            smooth
        )

        dice_loss = (

            1.0
            -
            tf.reduce_mean(
                dice
            )
        )

        # ==============================================================
        # FALSE POSITIVE
        # ==============================================================

        false_positive = tf.reduce_sum(

            (
                1.0
                -
                sargassum_true
            )

            *

            sargassum_pred,

            axis=[
                1,
                2
            ]
        )

        # ==============================================================
        # FALSE NEGATIVE
        # ==============================================================

        false_negative = tf.reduce_sum(

            sargassum_true

            *

            (
                1.0
                -
                sargassum_pred
            ),

            axis=[
                1,
                2
            ]
        )

        # ==============================================================
        # TVERSKY
        # ==============================================================

        tversky = (

            intersection
            +
            smooth

        ) / (

            intersection

            +

            self.tversky_alpha
            *
            false_positive

            +

            self.tversky_beta
            *
            false_negative

            +

            smooth
        )

        tversky_loss = (

            1.0
            -
            tf.reduce_mean(
                tversky
            )
        )

        # ==============================================================
        # FINAL FOCUSED LOSS
        # ==============================================================

        focused_loss = (

            self.dice_weight
            *
            dice_loss

            +

            self.tversky_weight
            *
            tversky_loss
        )

        return (
            ce_loss
            +
            focused_loss
        )

    def get_config(
        self
    ):

        config = super().get_config()

        config.update(
            {
                "class_weight":
                    self.class_weight,

                "tversky_alpha":
                    self.tversky_alpha,

                "tversky_beta":
                    self.tversky_beta,

                "dice_weight":
                    self.dice_weight,

                "tversky_weight":
                    self.tversky_weight,
            }
        )

        return config


# ======================================================================
# COMBINED SARGASSUM IoU
# ======================================================================

@tf.keras.utils.register_keras_serializable(
    package="SARGAWATCH"
)
class CombinedSargassumIoU(
    tf.keras.metrics.Metric
):

    def __init__(
        self,
        name="combined_sargassum_metrics",
        **kwargs
    ):

        super().__init__(
            name=name,
            **kwargs
        )

        self.intersection = (
            self.add_weight(
                name="intersection",
                initializer="zeros"
            )
        )

        self.union = (
            self.add_weight(
                name="union",
                initializer="zeros"
            )
        )

    def update_state(
        self,
        y_true,
        y_pred,
        sample_weight=None
    ):

        y_true = tf.cast(
            y_true,
            tf.int32
        )

        predicted_class = tf.argmax(
            y_pred,
            axis=-1,
            output_type=tf.int32
        )

        true_sargassum = tf.logical_or(

            tf.equal(
                y_true,
                DENSE_SARGASSUM_CLASS
            ),

            tf.equal(
                y_true,
                SPARSE_SARGASSUM_CLASS
            )
        )

        predicted_sargassum = tf.logical_or(

            tf.equal(
                predicted_class,
                DENSE_SARGASSUM_CLASS
            ),

            tf.equal(
                predicted_class,
                SPARSE_SARGASSUM_CLASS
            )
        )

        intersection = tf.reduce_sum(

            tf.cast(

                tf.logical_and(
                    true_sargassum,
                    predicted_sargassum
                ),

                tf.float32
            )
        )

        union = tf.reduce_sum(

            tf.cast(

                tf.logical_or(
                    true_sargassum,
                    predicted_sargassum
                ),

                tf.float32
            )
        )

        self.intersection.assign_add(
            intersection
        )

        self.union.assign_add(
            union
        )

    def result(
        self
    ):

        return (

            self.intersection
            +
            1e-6

        ) / (

            self.union
            +
            1e-6
        )

    def reset_state(
        self
    ):

        self.intersection.assign(
            0.0
        )

        self.union.assign(
            0.0
        )


# ======================================================================
# U-NET CONV BLOCK
# ======================================================================

def conv_block(
    x,
    filters: int
):

    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        activation="relu"
    )(x)

    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        activation="relu"
    )(x)

    return x


# ======================================================================
# BUILD MODEL
# ======================================================================

def build_model() -> Model:

    inputs = layers.Input(
        shape=(
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
            IMAGE_CHANNELS
        ),
        name="marida_input"
    )

    # --------------------------------------------------------------
    # ENCODER
    # --------------------------------------------------------------

    c1 = conv_block(
        inputs,
        16
    )

    p1 = layers.MaxPooling2D(
        2
    )(c1)

    c2 = conv_block(
        p1,
        32
    )

    p2 = layers.MaxPooling2D(
        2
    )(c2)

    c3 = conv_block(
        p2,
        64
    )

    p3 = layers.MaxPooling2D(
        2
    )(c3)

    c4 = conv_block(
        p3,
        128
    )

    # --------------------------------------------------------------
    # DECODER
    # --------------------------------------------------------------

    u3 = layers.UpSampling2D(
        2
    )(c4)

    u3 = layers.Concatenate()(
        [
            u3,
            c3
        ]
    )

    c5 = conv_block(
        u3,
        64
    )

    u2 = layers.UpSampling2D(
        2
    )(c5)

    u2 = layers.Concatenate()(
        [
            u2,
            c2
        ]
    )

    c6 = conv_block(
        u2,
        32
    )

    u1 = layers.UpSampling2D(
        2
    )(c6)

    u1 = layers.Concatenate()(
        [
            u1,
            c1
        ]
    )

    c7 = conv_block(
        u1,
        16
    )

    outputs = layers.Conv2D(
        NUM_CLASSES,
        1,
        padding="same",
        activation="softmax",
        name="class_probabilities"
    )(c7)

    return Model(
        inputs=inputs,
        outputs=outputs,
        name="SARGAWATCH_MARIDA_UNet"
    )


# ======================================================================
# COMPILE
# ======================================================================

def compile_model(
    model: Model
) -> None:

    model.compile(

        optimizer=Adam(
            learning_rate=
                LEARNING_RATE
        ),

        loss=SargassumFocusedLoss(

            class_weight=
                SARGASSUM_CLASS_WEIGHT,

            tversky_alpha=
                TVERSKY_ALPHA,

            tversky_beta=
                TVERSKY_BETA,

            dice_weight=
                DICE_WEIGHT,

            tversky_weight=
                TVERSKY_WEIGHT
        ),

        metrics=[

            tf.keras.metrics
            .SparseCategoricalAccuracy(
                name="pixel_accuracy"
            ),

            CombinedSargassumIoU(
                name=
                "combined_sargassum_metrics"
            )
        ]
    )


# ======================================================================
# CREATE MODEL
# ======================================================================

model = build_model()

compile_model(
    model
)

logger.info(
    "MODEL INPUT: %s",
    model.input_shape
)

logger.info(
    "MODEL OUTPUT: %s",
    model.output_shape
)

logger.info(
    "MODEL PARAMETERS: %d",
    model.count_params()
)


# ======================================================================
# TRAIN
# ======================================================================

def train_model() -> None:

    log_section(
        "STARTING MARIDA TRAINING"
    )

    logger.info(
        "TRAIN patches: %d",
        len(valid_train_ids)
    )

    logger.info(
        "VALIDATION patches: %d",
        len(valid_val_ids)
    )

    logger.info(
        "Batch size: %d",
        BATCH_SIZE
    )

    logger.info(
        "Epochs: %d",
        EPOCHS
    )

    logger.info(
        "Learning rate: %.8f",
        LEARNING_RATE
    )

    logger.info(
        "Memory-safe streaming: ENABLED"
    )

    checkpoint = ModelCheckpoint(

        BEST_MODEL_PATH,

        monitor=
            "val_combined_sargassum_metrics",

        mode="max",

        save_best_only=True,

        save_weights_only=False,

        verbose=1
    )

    early_stopping = EarlyStopping(

        monitor=
            "val_combined_sargassum_metrics",

        mode="max",

        patience=10,

        restore_best_weights=True,

        verbose=1
    )

    reduce_lr = ReduceLROnPlateau(

        monitor=
            "val_combined_sargassum_metrics",

        mode="max",

        factor=0.5,

        patience=4,

        min_lr=MIN_LEARNING_RATE,

        verbose=1
    )

    csv_logger = CSVLogger(
        TRAINING_LOG_PATH,
        append=True
    )

    # --------------------------------------------------------------
    # IMPORTANT:
    #
    # Do NOT pass shuffle=True to model.fit().
    #
    # Dataset itself is shuffled.
    # --------------------------------------------------------------

    model.fit(

        train_dataset,

        validation_data=
            validation_dataset,

        epochs=EPOCHS,

        steps_per_epoch=
            len(valid_train_ids),

        validation_steps=
            len(valid_val_ids),

        callbacks=[

            checkpoint,

            early_stopping,

            reduce_lr,

            csv_logger
        ],

        verbose=1
    )

    model.save(
        MODEL_PATH
    )

    logger.info(
        "MODEL SAVED: %s",
        MODEL_PATH
    )


# ======================================================================
# LOAD MODEL
# ======================================================================

def load_model_from_disk() -> Model:

    model_file = None

    if MODEL_PATH.is_file():

        model_file = MODEL_PATH

    elif BEST_MODEL_PATH.is_file():

        model_file = BEST_MODEL_PATH

    if model_file is None:

        raise FileNotFoundError(
            "No Step 97 model found."
        )

    logger.info(
        "Loading model: %s",
        model_file
    )

    loaded_model = (
        tf.keras.models.load_model(
            model_file,
            compile=False
        )
    )

    compile_model(
        loaded_model
    )

    return loaded_model


# ======================================================================
# RUN
# ======================================================================

if RUN_MODE == "TRAIN":

    train_model()

    model = load_model_from_disk()


elif RUN_MODE == "VALIDATE":

    model = load_model_from_disk()


elif RUN_MODE == "AUTO":

    if (
        MODEL_PATH.is_file()
        or
        BEST_MODEL_PATH.is_file()
    ):

        logger.info(
            "AUTO MODE: existing model found."
        )

        model = load_model_from_disk()

    else:

        logger.info(
            "AUTO MODE: model not found."
        )

        train_model()

        model = load_model_from_disk()

else:

    raise ValueError(
        f"Unknown RUN_MODE: {RUN_MODE}"
    )


# ======================================================================
# MODEL ARCHITECTURE CHECK
# ======================================================================

log_section(
    "FINAL MODEL ARCHITECTURE CHECK"
)

expected_input_shape = (
    None,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    IMAGE_CHANNELS
)

expected_output_shape = (
    None,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NUM_CLASSES
)

if model.input_shape != (
    expected_input_shape
):

    raise RuntimeError(
        "Incorrect model input shape: "
        f"{model.input_shape}"
    )

if model.output_shape != (
    expected_output_shape
):

    raise RuntimeError(
        "Incorrect model output shape: "
        f"{model.output_shape}"
    )

logger.info(
    "MODEL INPUT: PASS %s",
    model.input_shape
)

logger.info(
    "MODEL OUTPUT: PASS %s",
    model.output_shape
)

logger.info(
    "MODEL PARAMETERS: %d",
    model.count_params()
)


# ======================================================================
# KERAS VALIDATION
# ======================================================================

log_section(
    "KERAS VALIDATION"
)

validation_dataset_for_eval = (
    build_dataset(
        valid_val_ids,
        shuffle=False
    )
)

keras_metrics = model.evaluate(

    validation_dataset_for_eval,

    steps=len(
        valid_val_ids
    ),

    verbose=1,

    return_dict=True
)

for metric_name, metric_value in (
    keras_metrics.items()
):

    logger.info(
        "%s = %.8f",
        metric_name,
        float(metric_value)
    )


# ======================================================================
# DETAILED VALIDATION
# ======================================================================

log_section(
    "DETAILED SARGASSUM VALIDATION"
)

confusion_matrix = np.zeros(
    (
        NUM_CLASSES,
        NUM_CLASSES
    ),
    dtype=np.int64
)

dense_tp = 0
dense_fp = 0
dense_fn = 0

sparse_tp = 0
sparse_fp = 0
sparse_fn = 0

combined_tp = 0
combined_fp = 0
combined_fn = 0

validation_pixels = 0

validation_patch_summary = []


# ======================================================================
# SAFE DIVISION
# ======================================================================

def safe_divide(
    numerator: int,
    denominator: int
) -> float:

    if denominator == 0:

        return 0.0

    return float(
        numerator
        /
        denominator
    )


# ======================================================================
# BINARY METRICS
# ======================================================================

def binary_metrics(
    tp: int,
    fp: int,
    fn: int
) -> Dict:

    precision = safe_divide(
        tp,
        tp + fp
    )

    recall = safe_divide(
        tp,
        tp + fn
    )

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall
    )

    iou = safe_divide(
        tp,
        tp + fp + fn
    )

    dice = safe_divide(
        2 * tp,
        2 * tp + fp + fn
    )

    return {

        "tp":
            int(tp),

        "fp":
            int(fp),

        "fn":
            int(fn),

        "precision":
            precision,

        "recall":
            recall,

        "f1":
            f1,

        "iou":
            iou,

        "dice":
            dice,
    }


# ======================================================================
# VALIDATION LOOP
# ======================================================================

for position, patch_id in enumerate(
    valid_val_ids,
    start=1
):

    image, true_labels = (
        load_normalized_patch(
            patch_id
        )
    )

    prediction = model.predict(

        image[
            None,
            ...
        ],

        verbose=0
    )

    predicted_labels = np.argmax(
        prediction[0],
        axis=-1
    ).astype(
        np.int32
    )

    true_labels = (
        true_labels.astype(
            np.int32
        )
    )

    validation_pixels += int(
        true_labels.size
    )

    # --------------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------------

    flat_true = (
        true_labels.reshape(
            -1
        )
    )

    flat_pred = (
        predicted_labels.reshape(
            -1
        )
    )

    encoded = (

        flat_true
        *
        NUM_CLASSES

        +

        flat_pred
    )

    counts = np.bincount(

        encoded,

        minlength=
            NUM_CLASSES
            *
            NUM_CLASSES
    )

    confusion_matrix += (
        counts.reshape(
            NUM_CLASSES,
            NUM_CLASSES
        )
    )

    # --------------------------------------------------------------
    # DENSE
    # --------------------------------------------------------------

    true_dense = (
        true_labels
        ==
        DENSE_SARGASSUM_CLASS
    )

    pred_dense = (
        predicted_labels
        ==
        DENSE_SARGASSUM_CLASS
    )

    dense_tp += int(

        np.logical_and(
            true_dense,
            pred_dense
        ).sum()
    )

    dense_fp += int(

        np.logical_and(
            ~true_dense,
            pred_dense
        ).sum()
    )

    dense_fn += int(

        np.logical_and(
            true_dense,
            ~pred_dense
        ).sum()
    )

    # --------------------------------------------------------------
    # SPARSE
    # --------------------------------------------------------------

    true_sparse = (
        true_labels
        ==
        SPARSE_SARGASSUM_CLASS
    )

    pred_sparse = (
        predicted_labels
        ==
        SPARSE_SARGASSUM_CLASS
    )

    sparse_tp += int(

        np.logical_and(
            true_sparse,
            pred_sparse
        ).sum()
    )

    sparse_fp += int(

        np.logical_and(
            ~true_sparse,
            pred_sparse
        ).sum()
    )

    sparse_fn += int(

        np.logical_and(
            true_sparse,
            ~pred_sparse
        ).sum()
    )

    # --------------------------------------------------------------
    # COMBINED
    # --------------------------------------------------------------

    true_combined = np.logical_or(

        true_dense,
        true_sparse
    )

    pred_combined = np.logical_or(

        pred_dense,
        pred_sparse
    )

    patch_tp = int(

        np.logical_and(
            true_combined,
            pred_combined
        ).sum()
    )

    patch_fp = int(

        np.logical_and(
            ~true_combined,
            pred_combined
        ).sum()
    )

    patch_fn = int(

        np.logical_and(
            true_combined,
            ~pred_combined
        ).sum()
    )

    combined_tp += patch_tp

    combined_fp += patch_fp

    combined_fn += patch_fn

    validation_patch_summary.append(

        {
            "patch_id":
                patch_id,

            "true_sargassum_pixels":
                int(
                    true_combined.sum()
                ),

            "predicted_sargassum_pixels":
                int(
                    pred_combined.sum()
                ),

            "tp":
                patch_tp,

            "fp":
                patch_fp,

            "fn":
                patch_fn,
        }
    )

    if (
        position % 25 == 0
        or
        position == len(valid_val_ids)
    ):

        logger.info(
            "Detailed validation %d/%d",
            position,
            len(valid_val_ids)
        )


# ======================================================================
# METRICS
# ======================================================================

dense_metrics = binary_metrics(
    dense_tp,
    dense_fp,
    dense_fn
)

sparse_metrics = binary_metrics(
    sparse_tp,
    sparse_fp,
    sparse_fn
)

combined_metrics = binary_metrics(
    combined_tp,
    combined_fp,
    combined_fn
)


# ======================================================================
# SAVE VALIDATION PATCH SUMMARY
# ======================================================================

with VALIDATION_PATCH_SUMMARY_PATH.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(

        file,

        fieldnames=[

            "patch_id",

            "true_sargassum_pixels",

            "predicted_sargassum_pixels",

            "tp",

            "fp",

            "fn",
        ]
    )

    writer.writeheader()

    writer.writerows(
        validation_patch_summary
    )


# ======================================================================
# SAVE VALIDATION METRICS
# ======================================================================

validation_metrics = {

    "step":
        97,

    "dataset":
        "MARIDA",

    "validation_patch_count":
        len(valid_val_ids),

    "validation_pixels":
        validation_pixels,

    "dense_sargassum":
        dense_metrics,

    "sparse_sargassum":
        sparse_metrics,

    "combined_sargassum":
        combined_metrics,

    "keras_evaluation": {

        key:
            float(value)

        for key, value
        in keras_metrics.items()
    },

    "model": {

        "input_shape":
            list(
                model.input_shape
            ),

        "output_shape":
            list(
                model.output_shape
            ),

        "parameters":
            int(
                model.count_params()
            ),
    },

    "official_test_pixels_decoded":
        False,

    "scientific_safety": {

        "synthetic_values_created":
            False,

        "synthetic_labels_created":
            False,

        "imputation":
            False,

        "interpolation":
            False,

        "spatial_averaging":
            False,

        "temporal_interpolation":
            False,

        "environmental_values_created":
            False,

        "marida_source_modified":
            False,
    },

    "invalid_patches":
        invalid_records,
}

VALIDATION_METRICS_PATH.write_text(

    json.dumps(
        validation_metrics,
        indent=2
    ),

    encoding="utf-8"
)


# ======================================================================
# FINAL AUDIT
# ======================================================================

validation_audit = {

    "step":
        97,

    "status":
        "COMPLETE",

    "marida_root":
        str(MARIDA_ROOT),

    "patch_root":
        str(PATCH_ROOT),

    "official_split_counts": {

        "train":
            len(train_ids),

        "validation":
            len(val_ids),

        "test":
            len(test_ids),
    },

    "valid_patch_counts": {

        "train":
            len(valid_train_ids),

        "validation":
            len(valid_val_ids),
    },

    "invalid_patch_count":
        len(invalid_records),

    "invalid_patches":
        invalid_records,

    "model":
        str(MODEL_PATH),

    "best_model":
        str(BEST_MODEL_PATH),

    "normalization":
        str(NORMALIZATION_PATH),

    "validation_metrics":
        str(VALIDATION_METRICS_PATH),

    "test_pixels_decoded":
        False,

    "scientific_safety": {

        "synthetic_values":
            False,

        "synthetic_labels":
            False,

        "imputation":
            False,

        "interpolation":
            False,

        "spatial_averaging":
            False,

        "temporal_interpolation":
            False,

        "environmental_values_created":
            False,

        "source_files_modified":
            False,
    }
}

VALIDATION_AUDIT_PATH.write_text(

    json.dumps(
        validation_audit,
        indent=2
    ),

    encoding="utf-8"
)


# ======================================================================
# FINAL SUMMARY
# ======================================================================

log_section(
    "STEP 97 FINAL SUMMARY"
)

logger.info(
    "MARIDA ROOT: %s",
    MARIDA_ROOT
)

logger.info(
    "PATCH INDEX ENTRIES: %d",
    len(MARIDA_PATCH_INDEX)
)

logger.info(
    "Official TRAIN IDs: %d",
    len(train_ids)
)

logger.info(
    "Official VALIDATION IDs: %d",
    len(val_ids)
)

logger.info(
    "Official TEST IDs: %d",
    len(test_ids)
)

logger.info(
    "Valid TRAIN patches: %d",
    len(valid_train_ids)
)

logger.info(
    "Valid VALIDATION patches: %d",
    len(valid_val_ids)
)

logger.info(
    "Invalid patches: %d",
    len(invalid_records)
)

logger.info(
    "MODEL INPUT: %s",
    model.input_shape
)

logger.info(
    "MODEL OUTPUT: %s",
    model.output_shape
)

logger.info(
    "MODEL PARAMETERS: %d",
    model.count_params()
)

logger.info(
    "--------------------------------------------------"
)

logger.info(
    "DENSE SARGASSUM"
)

logger.info(
    "Precision: %.6f",
    dense_metrics["precision"]
)

logger.info(
    "Recall: %.6f",
    dense_metrics["recall"]
)

logger.info(
    "F1: %.6f",
    dense_metrics["f1"]
)

logger.info(
    "IoU: %.6f",
    dense_metrics["iou"]
)

logger.info(
    "Dice: %.6f",
    dense_metrics["dice"]
)

logger.info(
    "--------------------------------------------------"
)

logger.info(
    "SPARSE SARGASSUM"
)

logger.info(
    "Precision: %.6f",
    sparse_metrics["precision"]
)

logger.info(
    "Recall: %.6f",
    sparse_metrics["recall"]
)

logger.info(
    "F1: %.6f",
    sparse_metrics["f1"]
)

logger.info(
    "IoU: %.6f",
    sparse_metrics["iou"]
)

logger.info(
    "Dice: %.6f",
    sparse_metrics["dice"]
)

logger.info(
    "--------------------------------------------------"
)

logger.info(
    "COMBINED SARGASSUM"
)

logger.info(
    "Precision: %.6f",
    combined_metrics["precision"]
)

logger.info(
    "Recall: %.6f",
    combined_metrics["recall"]
)

logger.info(
    "F1: %.6f",
    combined_metrics["f1"]
)

logger.info(
    "IoU: %.6f",
    combined_metrics["iou"]
)

logger.info(
    "Dice: %.6f",
    combined_metrics["dice"]
)

logger.info(
    "--------------------------------------------------"
)

logger.info(
    "Official TEST pixels decoded: NO"
)

logger.info(
    "Synthetic values: NO"
)

logger.info(
    "Synthetic labels: NO"
)

logger.info(
    "Imputation: NO"
)

logger.info(
    "Interpolation: NO"
)

logger.info(
    "Spatial averaging: NO"
)

logger.info(
    "Temporal interpolation: NO"
)

logger.info(
    "MARIDA source modified: NO"
)

logger.info(
    "TRAIN-only normalization: YES"
)

logger.info(
    "Memory-safe streaming: YES"
)

logger.info(
    "Step 97 COMPLETE"
)

logger.info(
    "=" * 70
)