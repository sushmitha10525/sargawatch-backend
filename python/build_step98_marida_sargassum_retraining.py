
"""
===============================================================================
SARGAWATCH STEP 98
MARIDA SARGASSUM-FOCUSED SEGMENTATION RETRAINING
MEMORY-SAFE VERSION
===============================================================================

PURPOSE
-------
Retrain the MARIDA semantic-segmentation model after Step 97.1 confirmed
complete prediction collapse toward non-Sargassum classes.

STEP 97.1
---------
The previous model predicted:

    class 2 = 0 pixels
    class 3 = 0 pixels

Step 98 is therefore focused on learning the EXISTING MARIDA Sargassum
classes 2 and 3.

IMPORTANT SCIENTIFIC RULES
--------------------------
NO synthetic values
NO synthetic labels
NO imputation
NO interpolation
NO spatial averaging
NO temporal interpolation
NO environmental values created
NO fabricated observations
NO MARIDA labels modified
NO augmentation
NO label clipping

ONLY REAL MARIDA DATA.

-------------------------------------------------------------------------------
WHY THIS VERSION IS DIFFERENT
-------------------------------------------------------------------------------

The previous Step 98 run reached:

    Epoch 7
    train Sargassum Dice = 0.1620
    train Sargassum IoU  = 0.0881
    val Sargassum Dice   = 0.0086
    val Sargassum IoU    = 0.0043

Therefore the model was learning Sargassum signal.

The crash was NOT a zero-learning collapse.

The crash was:

    could not create a memory object

inside:

    mkl_conv_grad_filter_ops.cc

during:

    Conv2DBackpropFilter

This indicates CPU / oneDNN / MKL convolution memory exhaustion.

Therefore this version:

    1. disables oneDNN before importing TensorFlow
    2. limits TensorFlow CPU threads
    3. removes BatchNormalization
    4. uses a much smaller U-Net
    5. keeps 256x256 spatial resolution
    6. keeps all 11 input channels
    7. keeps all 16 MARIDA classes
    8. keeps classes 2 and 3 as Sargassum
    9. uses explicit repeat + steps_per_epoch
   10. rejects non-finite image patches
   11. never replaces invalid values
   12. never modifies labels

-------------------------------------------------------------------------------
ACTUAL MARIDA LOCATION
-------------------------------------------------------------------------------

C:\sargawatch\sargawatch-backend\python\datasets\satellite_sargassum\MARIDA

-------------------------------------------------------------------------------
ACTUAL SPLIT FILES
-------------------------------------------------------------------------------

train_X.txt
val_X.txt
test_X.txt

-------------------------------------------------------------------------------
PATCH ID FORMAT
-------------------------------------------------------------------------------

MARIDA image:

    S2_7-3-20_18QYG_11.tif

MARIDA split:

    7-3-20_18QYG_11

The S2_ prefix is removed only for internal patch-ID matching.

The original TIFF files are NEVER modified.

===============================================================================
"""

# =============================================================================
# IMPORTANT:
# These environment settings MUST be made before importing TensorFlow.
# =============================================================================

import os

# Disable oneDNN/MKL optimized CPU kernels that caused the memory-object crash.
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# Prevent excessive CPU thread allocation.
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
os.environ["TF_NUM_INTEROP_THREADS"] = "2"

# Disable Intel MKL threading explosion.
os.environ["MKL_NUM_THREADS"] = "2"


# =============================================================================
# IMPORTS
# =============================================================================

import json
import random
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras import Model

from tensorflow.keras.optimizers import Adam

from tensorflow.keras.callbacks import (
    CSVLogger,
    ModelCheckpoint,
    ReduceLROnPlateau,
    EarlyStopping,
)


# =============================================================================
# TENSORFLOW THREAD LIMITS
# =============================================================================

try:

    tf.config.threading.set_intra_op_parallelism_threads(2)

    tf.config.threading.set_inter_op_parallelism_threads(2)

except RuntimeError:

    pass


# =============================================================================
# CONFIGURATION
# =============================================================================

SEED = 98

BASE_DIR = Path(
    r"C:\sargawatch\sargawatch-backend\python"
)

MARIDA_DIR = (
    BASE_DIR
    / "datasets"
    / "satellite_sargassum"
    / "MARIDA"
)

PATCH_DIR = (
    MARIDA_DIR
    / "patches"
)

SPLIT_DIR = (
    MARIDA_DIR
    / "splits"
)

OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "step98_marida_sargassum_retraining"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =============================================================================
# OUTPUT FILES
# =============================================================================

MODEL_PATH = (
    OUTPUT_DIR
    / "step98_marida_sargassum_model.keras"
)

BEST_MODEL_PATH = (
    OUTPUT_DIR
    / "step98_best_marida_sargassum_model.keras"
)

TRAIN_LOG_PATH = (
    OUTPUT_DIR
    / "step98_training_log.csv"
)

METRICS_PATH = (
    OUTPUT_DIR
    / "step98_validation_metrics.json"
)

DISTRIBUTION_PATH = (
    OUTPUT_DIR
    / "step98_class_distribution.json"
)

AUDIT_PATH = (
    OUTPUT_DIR
    / "step98_training_audit.json"
)

PATCH_SUMMARY_PATH = (
    OUTPUT_DIR
    / "step98_patch_summary.csv"
)

NORMALIZATION_PATH = (
    OUTPUT_DIR
    / "step98_train_normalization.json"
)


# =============================================================================
# DATA CONFIGURATION
# =============================================================================

NUM_CLASSES = 16

INPUT_HEIGHT = 256
INPUT_WIDTH = 256
INPUT_CHANNELS = 11

BATCH_SIZE = 1

EPOCHS = 30

LEARNING_RATE = 1e-4

MIN_LEARNING_RATE = 1e-6


# =============================================================================
# CONFIRMED SARGASSUM CLASSES
# =============================================================================

SARGASSUM_CLASSES = (
    2,
    3
)


# =============================================================================
# MEMORY-SAFE MODEL SIZE
# =============================================================================

# The previous model used much larger feature maps.
#
# This model deliberately uses:
#
#     16
#     32
#     64
#     96
#
# instead of a 512-channel bottleneck.
#
# This dramatically reduces convolution-gradient memory.

FILTERS_1 = 16
FILTERS_2 = 32
FILTERS_3 = 64
FILTERS_4 = 96


# =============================================================================
# LOSS PARAMETERS
# =============================================================================

CLASS_WEIGHT_BACKGROUND = 0.05

CLASS_WEIGHT_FOREGROUND = 0.50

CLASS_WEIGHT_SARGASSUM = 100.0

CLASS_WEIGHT_OTHER = 1.0

FOCAL_GAMMA = 2.0

SARGASSUM_BINARY_WEIGHT = 5.0

TVERSKY_ALPHA = 0.20

TVERSKY_BETA = 0.80

TVERSKY_WEIGHT = 1.0


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

os.environ[
    "PYTHONHASHSEED"
] = str(SEED)

random.seed(
    SEED
)

np.random.seed(
    SEED
)

tf.random.set_seed(
    SEED
)


# =============================================================================
# STARTUP
# =============================================================================

print()
print("=" * 78)
print("SARGAWATCH STEP 98")
print("MARIDA SARGASSUM-FOCUSED SEGMENTATION")
print("MEMORY-SAFE VERSION")
print("=" * 78)
print()

print("SCIENTIFIC SAFETY MODE")
print()

print("  NO synthetic values")
print("  NO synthetic labels")
print("  NO imputation")
print("  NO interpolation")
print("  NO spatial averaging")
print("  NO temporal interpolation")
print("  NO environmental values created")
print("  NO fabricated observations")
print("  NO MARIDA labels modified")
print("  NO augmentation")
print("  REAL MARIDA DATA ONLY")
print()

print("MEMORY SAFETY")
print()

print("  oneDNN disabled")
print("  MKL/OMP threads limited")
print("  BatchNormalization removed")
print("  Lightweight U-Net")
print("  Batch size:", BATCH_SIZE)
print()


# =============================================================================
# GPU
# =============================================================================

gpus = tf.config.list_physical_devices(
    "GPU"
)

if gpus:

    print(
        "GPU detected:",
        len(gpus)
    )

    for gpu in gpus:

        try:

            tf.config.experimental.set_memory_growth(
                gpu,
                True
            )

        except Exception:

            pass

else:

    print(
        "GPU not detected."
    )

    print(
        "Using CPU with limited threads."
    )

print()


# =============================================================================
# SHA256
# =============================================================================

def sha256_file(path):

    sha = hashlib.sha256()

    with open(
        path,
        "rb"
    ) as f:

        while True:

            chunk = f.read(
                1024 * 1024
            )

            if not chunk:

                break

            sha.update(
                chunk
            )

    return sha.hexdigest()


# =============================================================================
# SPLIT FILES
# =============================================================================

SPLIT_FILES = {

    "train":
        SPLIT_DIR
        / "train_X.txt",

    "validation":
        SPLIT_DIR
        / "val_X.txt",

    "test":
        SPLIT_DIR
        / "test_X.txt"
}


# =============================================================================
# LOAD SPLIT
# =============================================================================

def load_split_ids(
    split_name
):

    if split_name not in SPLIT_FILES:

        raise ValueError(
            f"Unknown split: {split_name}"
        )

    split_path = SPLIT_FILES[
        split_name
    ]

    if not split_path.exists():

        raise FileNotFoundError(
            "\nMARIDA split file not found:\n"
            f"{split_path}\n"
        )

    print(
        f"{split_name.upper()} split:",
        split_path
    )

    with open(
        split_path,
        "r",
        encoding="utf-8"
    ) as f:

        ids = [
            line.strip()
            for line in f
            if line.strip()
        ]

    # Remove possible headers only.
    ids = [
        x
        for x in ids
        if x.lower()
        not in {
            "patch_id",
            "id",
            "nan"
        }
    ]

    print(
        f"  IDs:",
        len(ids)
    )

    return ids


# =============================================================================
# BUILD PATCH INDEX
# =============================================================================

def build_patch_index():

    print()
    print("=" * 78)
    print("BUILDING MARIDA PATCH INDEX")
    print("=" * 78)
    print()

    if not PATCH_DIR.exists():

        raise FileNotFoundError(
            f"MARIDA patches directory not found:\n"
            f"{PATCH_DIR}"
        )

    index = {}

    scene_dirs = sorted(
        [
            p
            for p in PATCH_DIR.iterdir()
            if p.is_dir()
        ],
        key=lambda p: p.name
    )

    print(
        "Scene directories found:",
        len(scene_dirs)
    )

    for scene_dir in scene_dirs:

        for image_path in sorted(
            scene_dir.glob("*.tif")
        ):

            raw_stem = image_path.stem

            # --------------------------------------------------------------
            # Ignore label TIFFs
            # --------------------------------------------------------------

            if raw_stem.endswith(
                "_cl"
            ):

                continue

            # --------------------------------------------------------------
            # Ignore confidence TIFFs
            # --------------------------------------------------------------

            if raw_stem.endswith(
                "_conf"
            ):

                continue

            # --------------------------------------------------------------
            # Only S2 image files
            # --------------------------------------------------------------

            if not raw_stem.startswith(
                "S2_"
            ):

                continue

            # --------------------------------------------------------------
            # IMPORTANT PATCH-ID FIX
            #
            # S2_7-3-20_18QYG_11
            #
            # becomes:
            #
            # 7-3-20_18QYG_11
            # --------------------------------------------------------------

            patch_id = raw_stem[
                3:
            ]

            label_path = (
                scene_dir
                / f"{raw_stem}_cl.tif"
            )

            confidence_path = (
                scene_dir
                / f"{raw_stem}_conf.tif"
            )

            if not label_path.exists():

                continue

            index[
                patch_id
            ] = {

                "patch_id":
                    patch_id,

                "image":
                    image_path,

                "label":
                    label_path,

                "confidence":
                    (
                        confidence_path
                        if confidence_path.exists()
                        else None
                    )
            }

    print(
        "Indexed patches:",
        len(index)
    )

    if not index:

        raise RuntimeError(
            "No MARIDA image patches were indexed."
        )

    return index


# =============================================================================
# RESOLVE PATCH IDS
# =============================================================================

def resolve_split_ids(
    ids,
    patch_index,
    split_name
):

    records = []

    missing = []

    for patch_id in ids:

        normalized = patch_id

        if normalized.startswith(
            "S2_"
        ):

            normalized = normalized[
                3:
            ]

        if normalized in patch_index:

            records.append(
                patch_index[
                    normalized
                ]
            )

        else:

            missing.append(
                patch_id
            )

    print()
    print(
        f"{split_name.upper()} resolved:",
        len(records)
    )

    print(
        f"{split_name.upper()} missing:",
        len(missing)
    )

    if missing:

        print()

        print(
            "First missing IDs:"
        )

        for item in missing[:10]:

            print(
                " ",
                item
            )

    return records


# =============================================================================
# READ TIFF
# =============================================================================

def read_tiff(
    path
):

    import rasterio

    with rasterio.open(
        path
    ) as src:

        arr = src.read()

    return arr


# =============================================================================
# LOAD IMAGE
# =============================================================================

def load_image(
    path
):

    arr = read_tiff(
        path
    )

    arr = arr.astype(
        np.float32,
        copy=False
    )

    if arr.ndim != 3:

        raise ValueError(
            f"Unexpected image dimensions: "
            f"{arr.shape}"
        )

    if arr.shape[0] != INPUT_CHANNELS:

        raise ValueError(
            f"Expected {INPUT_CHANNELS} channels "
            f"but found {arr.shape[0]}."
        )

    arr = np.transpose(
        arr,
        (
            1,
            2,
            0
        )
    )

    return arr


# =============================================================================
# LOAD LABEL
# =============================================================================

def load_label(
    path
):

    arr = read_tiff(
        path
    )

    if arr.ndim == 3:

        if arr.shape[0] == 1:

            arr = arr[0]

        else:

            raise ValueError(
                f"Unexpected label shape: "
                f"{arr.shape}"
            )

    arr = arr.astype(
        np.int32,
        copy=False
    )

    return arr


# =============================================================================
# VALIDATE LABEL
# =============================================================================

def validate_label(
    label,
    path
):

    expected_shape = (
        INPUT_HEIGHT,
        INPUT_WIDTH
    )

    if label.shape != expected_shape:

        raise ValueError(
            f"Invalid label shape "
            f"{label.shape}; "
            f"expected {expected_shape}.\n"
            f"{path}"
        )

    if not np.isfinite(
        label
    ).all():

        raise ValueError(
            f"Non-finite label encountered.\n"
            f"{path}"
        )

    if np.any(
        label < 0
    ):

        raise ValueError(
            f"Negative MARIDA label encountered.\n"
            f"{path}"
        )

    if np.any(
        label >= NUM_CLASSES
    ):

        raise ValueError(
            f"Label outside 0-{NUM_CLASSES - 1}.\n"
            f"{path}"
        )

    return True


# =============================================================================
# VALIDATE RECORD
# =============================================================================

def validate_record(
    record
):

    image = load_image(
        record["image"]
    )

    label = load_label(
        record["label"]
    )

    expected_image_shape = (
        INPUT_HEIGHT,
        INPUT_WIDTH,
        INPUT_CHANNELS
    )

    if image.shape != expected_image_shape:

        raise ValueError(
            f"Invalid image shape: "
            f"{image.shape}"
        )

    validate_label(
        label,
        record["label"]
    )

    # --------------------------------------------------------------
    # IMPORTANT:
    #
    # Do NOT replace NaN/Inf with zero.
    #
    # Reject the complete patch.
    # --------------------------------------------------------------

    if not np.isfinite(
        image
    ).all():

        raise ValueError(
            "Image contains NaN/Inf values."
        )

    return image, label


# =============================================================================
# FILTER VALID RECORDS
# =============================================================================

def filter_valid_records(
    records,
    split_name
):

    print()
    print("=" * 78)
    print(
        f"VALIDATING {split_name.upper()} PATCHES"
    )
    print("=" * 78)
    print()

    valid_records = []

    rejected_records = []

    for i, record in enumerate(
        records,
        start=1
    ):

        try:

            validate_record(
                record
            )

            valid_records.append(
                record
            )

        except Exception as exc:

            rejected_records.append(
                {
                    "patch_id":
                        record["patch_id"],

                    "reason":
                        str(exc)
                }
            )

        if i % 50 == 0:

            print(
                f"  checked "
                f"{i}/{len(records)}"
            )

    print()

    print(
        "Valid:",
        len(valid_records)
    )

    print(
        "Rejected:",
        len(rejected_records)
    )

    if rejected_records:

        print()

        print(
            "Rejected patches:"
        )

        for item in rejected_records:

            print(
                " ",
                item["patch_id"],
                "->",
                item["reason"]
            )

    return (
        valid_records,
        rejected_records
    )


# =============================================================================
# TRAIN NORMALIZATION
# =============================================================================

def calculate_train_statistics(
    train_records
):

    print()
    print("=" * 78)
    print("CALCULATING TRAIN-ONLY NORMALIZATION")
    print("=" * 78)
    print()

    channel_min = np.full(
        INPUT_CHANNELS,
        np.inf,
        dtype=np.float64
    )

    channel_max = np.full(
        INPUT_CHANNELS,
        -np.inf,
        dtype=np.float64
    )

    processed = 0

    for i, record in enumerate(
        train_records,
        start=1
    ):

        image = load_image(
            record["image"]
        )

        if not np.isfinite(
            image
        ).all():

            raise RuntimeError(
                "A non-finite TRAIN patch reached "
                "normalization."
            )

        for c in range(
            INPUT_CHANNELS
        ):

            channel = image[
                :,
                :,
                c
            ]

            mn = np.min(
                channel
            )

            mx = np.max(
                channel
            )

            if mn < channel_min[c]:

                channel_min[c] = mn

            if mx > channel_max[c]:

                channel_max[c] = mx

        processed += 1

        if i % 50 == 0:

            print(
                f"  processed "
                f"{i}/{len(train_records)}"
            )

    if processed == 0:

        raise RuntimeError(
            "No TRAIN records available."
        )

    for c in range(
        INPUT_CHANNELS
    ):

        if not np.isfinite(
            channel_min[c]
        ):

            raise RuntimeError(
                f"Channel {c + 1} "
                "has no finite minimum."
            )

        if not np.isfinite(
            channel_max[c]
        ):

            raise RuntimeError(
                f"Channel {c + 1} "
                "has no finite maximum."
            )

        if channel_max[c] <= channel_min[c]:

            raise RuntimeError(
                f"Channel {c + 1} "
                "has invalid range."
            )

    print()

    for c in range(
        INPUT_CHANNELS
    ):

        print(
            f"Channel {c + 1:02d}: "
            f"{channel_min[c]:.8g} -> "
            f"{channel_max[c]:.8g}"
        )

    normalization = {

        "source":
            "TRAIN_ONLY",

        "train_records":
            int(processed),

        "channel_min":
            [
                float(x)
                for x in channel_min
            ],

        "channel_max":
            [
                float(x)
                for x in channel_max
            ]
    }

    with open(
        NORMALIZATION_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            normalization,
            f,
            indent=2
        )

    return (
        channel_min.astype(
            np.float32
        ),
        channel_max.astype(
            np.float32
        )
    )


# =============================================================================
# NORMALIZE IMAGE
# =============================================================================

def normalize_image(
    image,
    channel_min,
    channel_max
):

    if not np.isfinite(
        image
    ).all():

        raise ValueError(
            "Non-finite image reached normalization."
        )

    normalized = np.empty_like(
        image,
        dtype=np.float32
    )

    for c in range(
        INPUT_CHANNELS
    ):

        mn = channel_min[c]

        mx = channel_max[c]

        normalized[
            :,
            :,
            c
        ] = (
            image[
                :,
                :,
                c
            ]
            - mn
        ) / (
            mx - mn
        )

    normalized = np.clip(
        normalized,
        0.0,
        1.0
    )

    return normalized


# =============================================================================
# ONE-HOT LABEL
# =============================================================================

def label_to_one_hot(
    label
):

    validate_label(
        label,
        "MARIDA label"
    )

    return tf.one_hot(
        label,
        depth=NUM_CLASSES,
        dtype=tf.float32
    ).numpy()


# =============================================================================
# CLASS WEIGHTS
# =============================================================================

def build_class_weights():

    weights = [

        CLASS_WEIGHT_BACKGROUND,

        CLASS_WEIGHT_FOREGROUND,

        CLASS_WEIGHT_SARGASSUM,

        CLASS_WEIGHT_SARGASSUM
    ]

    weights.extend(
        [
            CLASS_WEIGHT_OTHER
        ]
        *
        (
            NUM_CLASSES - 4
        )
    )

    return tf.constant(
        weights,
        dtype=tf.float32
    )


CLASS_WEIGHTS = build_class_weights()


# =============================================================================
# FOCAL + SARGASSUM LOSS
# =============================================================================

def sargassum_focused_loss(
    y_true,
    y_pred
):

    y_pred = tf.clip_by_value(
        y_pred,
        1e-7,
        1.0 - 1e-7
    )

    # --------------------------------------------------------------
    # Categorical focal component
    # --------------------------------------------------------------

    log_pred = tf.math.log(
        y_pred
    )

    cross_entropy = (
        -y_true
        * log_pred
    )

    pt = (
        y_true
        * y_pred
    )

    focal_factor = tf.pow(
        1.0 - pt,
        FOCAL_GAMMA
    )

    weighted = (
        cross_entropy
        *
        focal_factor
        *
        CLASS_WEIGHTS
    )

    categorical_loss = tf.reduce_sum(
        weighted,
        axis=-1
    )

    categorical_loss = tf.reduce_mean(
        categorical_loss
    )

    # --------------------------------------------------------------
    # Combined Sargassum probability
    # --------------------------------------------------------------

    true_sarg = (
        y_true[:, :, :, 2]
        +
        y_true[:, :, :, 3]
    )

    pred_sarg = (
        y_pred[:, :, :, 2]
        +
        y_pred[:, :, :, 3]
    )

    pred_sarg = tf.clip_by_value(
        pred_sarg,
        1e-7,
        1.0 - 1e-7
    )

    # --------------------------------------------------------------
    # Positive focal term
    # --------------------------------------------------------------

    positive = (
        true_sarg
        *
        tf.pow(
            1.0 - pred_sarg,
            FOCAL_GAMMA
        )
        *
        (
            -tf.math.log(
                pred_sarg
            )
        )
    )

    # --------------------------------------------------------------
    # Negative focal term
    # --------------------------------------------------------------

    negative = (
        (
            1.0 - true_sarg
        )
        *
        tf.pow(
            pred_sarg,
            FOCAL_GAMMA
        )
        *
        (
            -tf.math.log(
                1.0 - pred_sarg
            )
        )
    )

    binary_loss = (
        positive
        +
        negative
    )

    binary_loss = tf.reduce_mean(
        binary_loss
    )

    return (
        categorical_loss
        +
        SARGASSUM_BINARY_WEIGHT
        *
        binary_loss
    )


# =============================================================================
# TVERSKY LOSS
# =============================================================================

def sargassum_tversky_loss(
    y_true,
    y_pred
):

    y_pred = tf.clip_by_value(
        y_pred,
        1e-7,
        1.0 - 1e-7
    )

    true_sarg = (
        y_true[:, :, :, 2]
        +
        y_true[:, :, :, 3]
    )

    pred_sarg = (
        y_pred[:, :, :, 2]
        +
        y_pred[:, :, :, 3]
    )

    tp = tf.reduce_sum(
        true_sarg
        *
        pred_sarg
    )

    fp = tf.reduce_sum(
        (
            1.0
            -
            true_sarg
        )
        *
        pred_sarg
    )

    fn = tf.reduce_sum(
        true_sarg
        *
        (
            1.0
            -
            pred_sarg
        )
    )

    denominator = (
        tp
        +
        TVERSKY_ALPHA
        *
        fp
        +
        TVERSKY_BETA
        *
        fn
        +
        1e-7
    )

    score = (
        tp
        +
        1e-7
    ) / denominator

    return (
        1.0
        -
        score
    )


# =============================================================================
# COMBINED LOSS
# =============================================================================

def combined_loss(
    y_true,
    y_pred
):

    focal_loss = (
        sargassum_focused_loss(
            y_true,
            y_pred
        )
    )

    tversky_loss = (
        sargassum_tversky_loss(
            y_true,
            y_pred
        )
    )

    return (
        focal_loss
        +
        TVERSKY_WEIGHT
        *
        tversky_loss
    )


# =============================================================================
# SARGASSUM IOU
# =============================================================================

class CombinedSargassumIoU(
    tf.keras.metrics.Metric
):

    def __init__(
        self,
        name="sargassum_iou",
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

        true_class = tf.argmax(
            y_true,
            axis=-1
        )

        pred_class = tf.argmax(
            y_pred,
            axis=-1
        )

        true_sarg = tf.logical_or(
            tf.equal(
                true_class,
                2
            ),
            tf.equal(
                true_class,
                3
            )
        )

        pred_sarg = tf.logical_or(
            tf.equal(
                pred_class,
                2
            ),
            tf.equal(
                pred_class,
                3
            )
        )

        intersection = tf.reduce_sum(
            tf.cast(
                tf.logical_and(
                    true_sarg,
                    pred_sarg
                ),
                tf.float32
            )
        )

        union = tf.reduce_sum(
            tf.cast(
                tf.logical_or(
                    true_sarg,
                    pred_sarg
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

    def result(self):

        return (
            self.intersection
            +
            1e-7
        ) / (
            self.union
            +
            1e-7
        )

    def reset_state(self):

        self.intersection.assign(
            0.0
        )

        self.union.assign(
            0.0
        )


# =============================================================================
# SARGASSUM DICE
# =============================================================================

class CombinedSargassumDice(
    tf.keras.metrics.Metric
):

    def __init__(
        self,
        name="sargassum_dice",
        **kwargs
    ):

        super().__init__(
            name=name,
            **kwargs
        )

        self.tp = self.add_weight(
            name="tp",
            initializer="zeros"
        )

        self.fp = self.add_weight(
            name="fp",
            initializer="zeros"
        )

        self.fn = self.add_weight(
            name="fn",
            initializer="zeros"
        )

    def update_state(
        self,
        y_true,
        y_pred,
        sample_weight=None
    ):

        true_class = tf.argmax(
            y_true,
            axis=-1
        )

        pred_class = tf.argmax(
            y_pred,
            axis=-1
        )

        true_sarg = tf.logical_or(
            tf.equal(
                true_class,
                2
            ),
            tf.equal(
                true_class,
                3
            )
        )

        pred_sarg = tf.logical_or(
            tf.equal(
                pred_class,
                2
            ),
            tf.equal(
                pred_class,
                3
            )
        )

        tp = tf.reduce_sum(
            tf.cast(
                tf.logical_and(
                    true_sarg,
                    pred_sarg
                ),
                tf.float32
            )
        )

        fp = tf.reduce_sum(
            tf.cast(
                tf.logical_and(
                    tf.logical_not(
                        true_sarg
                    ),
                    pred_sarg
                ),
                tf.float32
            )
        )

        fn = tf.reduce_sum(
            tf.cast(
                tf.logical_and(
                    true_sarg,
                    tf.logical_not(
                        pred_sarg
                    )
                ),
                tf.float32
            )
        )

        self.tp.assign_add(
            tp
        )

        self.fp.assign_add(
            fp
        )

        self.fn.assign_add(
            fn
        )

    def result(self):

        return (
            2.0
            *
            self.tp
            +
            1e-7
        ) / (
            2.0
            *
            self.tp
            +
            self.fp
            +
            self.fn
            +
            1e-7
        )

    def reset_state(self):

        self.tp.assign(
            0.0
        )

        self.fp.assign(
            0.0
        )

        self.fn.assign(
            0.0
        )


# =============================================================================
# MEMORY-SAFE CONV BLOCK
# =============================================================================

def conv_block(
    x,
    filters
):

    # --------------------------------------------------------------
    # No BatchNormalization.
    #
    # This substantially reduces activation and gradient memory.
    # --------------------------------------------------------------

    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        kernel_initializer="he_normal",
        use_bias=True
    )(x)

    x = layers.ReLU()(
        x
    )

    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        kernel_initializer="he_normal",
        use_bias=True
    )(x)

    x = layers.ReLU()(
        x
    )

    return x


# =============================================================================
# MEMORY-SAFE U-NET
# =============================================================================

def build_model():

    inputs = layers.Input(
        shape=(
            INPUT_HEIGHT,
            INPUT_WIDTH,
            INPUT_CHANNELS
        ),
        name="marida_input"
    )

    # -------------------------------------------------------------------------
    # Encoder
    # -------------------------------------------------------------------------

    c1 = conv_block(
        inputs,
        FILTERS_1
    )

    p1 = layers.MaxPooling2D(
        pool_size=2
    )(c1)

    c2 = conv_block(
        p1,
        FILTERS_2
    )

    p2 = layers.MaxPooling2D(
        pool_size=2
    )(c2)

    c3 = conv_block(
        p2,
        FILTERS_3
    )

    p3 = layers.MaxPooling2D(
        pool_size=2
    )(c3)

    c4 = conv_block(
        p3,
        FILTERS_4
    )

    # -------------------------------------------------------------------------
    # Decoder
    # -------------------------------------------------------------------------

    u3 = layers.UpSampling2D(
        size=2,
        interpolation="nearest"
    )(c4)

    u3 = layers.Concatenate()(
        [
            u3,
            c3
        ]
    )

    c5 = conv_block(
        u3,
        FILTERS_3
    )

    u2 = layers.UpSampling2D(
        size=2,
        interpolation="nearest"
    )(c5)

    u2 = layers.Concatenate()(
        [
            u2,
            c2
        ]
    )

    c6 = conv_block(
        u2,
        FILTERS_2
    )

    u1 = layers.UpSampling2D(
        size=2,
        interpolation="nearest"
    )(c6)

    u1 = layers.Concatenate()(
        [
            u1,
            c1
        ]
    )

    c7 = conv_block(
        u1,
        FILTERS_1
    )

    outputs = layers.Conv2D(
        NUM_CLASSES,
        kernel_size=1,
        activation="softmax",
        name="marida_class_output"
    )(c7)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="SARGAWATCH_STEP98_MARIDA_UNET"
    )

    return model


# =============================================================================
# GENERATOR
# =============================================================================

def create_generator(
    records,
    channel_min,
    channel_max
):

    def generator():

        for record in records:

            image = load_image(
                record["image"]
            )

            label = load_label(
                record["label"]
            )

            # --------------------------------------------------------------
            # These records have already been validated.
            # --------------------------------------------------------------

            if not np.isfinite(
                image
            ).all():

                raise RuntimeError(
                    "Non-finite image encountered "
                    "after validation."
                )

            validate_label(
                label,
                record["label"]
            )

            image = normalize_image(
                image,
                channel_min,
                channel_max
            )

            y = label_to_one_hot(
                label
            )

            yield (
                image.astype(
                    np.float32
                ),
                y.astype(
                    np.float32
                )
            )

    return generator


# =============================================================================
# DATASET
# =============================================================================

def make_dataset(
    records,
    channel_min,
    channel_max,
    training=False
):

    output_signature = (

        tf.TensorSpec(
            shape=(
                INPUT_HEIGHT,
                INPUT_WIDTH,
                INPUT_CHANNELS
            ),
            dtype=tf.float32
        ),

        tf.TensorSpec(
            shape=(
                INPUT_HEIGHT,
                INPUT_WIDTH,
                NUM_CLASSES
            ),
            dtype=tf.float32
        )
    )

    dataset = tf.data.Dataset.from_generator(

        create_generator(
            records,
            channel_min,
            channel_max
        ),

        output_signature=
            output_signature
    )

    if training:

        dataset = dataset.shuffle(

            buffer_size=min(
                64,
                max(
                    1,
                    len(records)
                )
            ),

            seed=SEED,

            reshuffle_each_iteration=True
        )

        # --------------------------------------------------------------
        # IMPORTANT:
        #
        # Prevent "input ran out of data" on the next epoch.
        # --------------------------------------------------------------

        dataset = dataset.repeat()

    dataset = dataset.batch(
        BATCH_SIZE,
        drop_remainder=False
    )

    dataset = dataset.prefetch(
        1
    )

    return dataset


# =============================================================================
# CLASS DISTRIBUTION
# =============================================================================

def calculate_distribution(
    records,
    split_name
):

    counts = np.zeros(
        NUM_CLASSES,
        dtype=np.int64
    )

    valid = 0

    rejected = 0

    for record in records:

        try:

            label = load_label(
                record["label"]
            )

            validate_label(
                label,
                record["label"]
            )

        except Exception:

            rejected += 1

            continue

        values, frequencies = np.unique(
            label,
            return_counts=True
        )

        for value, frequency in zip(
            values,
            frequencies
        ):

            counts[
                int(value)
            ] += int(
                frequency
            )

        valid += 1

    return {

        "split":
            split_name,

        "valid_patches":
            int(valid),

        "rejected_patches":
            int(rejected),

        "class_pixel_counts":
            [
                int(x)
                for x in counts
            ],

        "class_2_pixels":
            int(
                counts[2]
            ),

        "class_3_pixels":
            int(
                counts[3]
            ),

        "combined_sargassum_pixels":
            int(
                counts[2]
                +
                counts[3]
            ),

        "total_pixels":
            int(
                np.sum(counts)
            )
    }


# =============================================================================
# DETAILED VALIDATION
# =============================================================================

def evaluate_sargassum(
    model,
    records,
    channel_min,
    channel_max
):

    print()
    print("=" * 78)
    print("DETAILED STEP 98 SARGASSUM VALIDATION")
    print("=" * 78)
    print()

    true_counts = np.zeros(
        NUM_CLASSES,
        dtype=np.int64
    )

    pred_counts = np.zeros(
        NUM_CLASSES,
        dtype=np.int64
    )

    tp = 0

    fp = 0

    fn = 0

    total_pixels = 0

    processed = 0

    skipped = 0

    patch_rows = []

    for i, record in enumerate(
        records,
        start=1
    ):

        try:

            image, label = validate_record(
                record
            )

            normalized = normalize_image(
                image,
                channel_min,
                channel_max
            )

            prediction = model.predict(
                normalized[
                    np.newaxis,
                    ...
                ],
                verbose=0
            )[0]

            predicted_class = np.argmax(
                prediction,
                axis=-1
            )

            true_class = label

            true_sarg = np.logical_or(
                true_class == 2,
                true_class == 3
            )

            pred_sarg = np.logical_or(
                predicted_class == 2,
                predicted_class == 3
            )

            patch_tp = int(
                np.sum(
                    true_sarg
                    &
                    pred_sarg
                )
            )

            patch_fp = int(
                np.sum(
                    (~true_sarg)
                    &
                    pred_sarg
                )
            )

            patch_fn = int(
                np.sum(
                    true_sarg
                    &
                    (~pred_sarg)
                )
            )

            tp += patch_tp

            fp += patch_fp

            fn += patch_fn

            total_pixels += int(
                true_class.size
            )

            true_values, true_freq = (
                np.unique(
                    true_class,
                    return_counts=True
                )
            )

            pred_values, pred_freq = (
                np.unique(
                    predicted_class,
                    return_counts=True
                )
            )

            for value, frequency in zip(
                true_values,
                true_freq
            ):

                true_counts[
                    int(value)
                ] += int(
                    frequency
                )

            for value, frequency in zip(
                pred_values,
                pred_freq
            ):

                pred_counts[
                    int(value)
                ] += int(
                    frequency
                )

            patch_rows.append(

                {

                    "patch_id":
                        record["patch_id"],

                    "true_class_2":
                        int(
                            np.sum(
                                true_class == 2
                            )
                        ),

                    "true_class_3":
                        int(
                            np.sum(
                                true_class == 3
                            )
                        ),

                    "true_sargassum":
                        int(
                            np.sum(
                                true_sarg
                            )
                        ),

                    "pred_class_2":
                        int(
                            np.sum(
                                predicted_class == 2
                            )
                        ),

                    "pred_class_3":
                        int(
                            np.sum(
                                predicted_class == 3
                            )
                        ),

                    "pred_sargassum":
                        int(
                            np.sum(
                                pred_sarg
                            )
                        ),

                    "true_positive":
                        patch_tp,

                    "false_positive":
                        patch_fp,

                    "false_negative":
                        patch_fn
                }
            )

            processed += 1

            if i % 25 == 0:

                print(
                    f"  validation "
                    f"{i}/{len(records)}"
                )

        except Exception as exc:

            skipped += 1

            print(
                "WARNING:",
                record["patch_id"],
                "skipped:",
                exc
            )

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

        2.0
        *
        precision
        *
        recall
        /
        (
            precision
            +
            recall
        )

        if precision + recall > 0

        else 0.0
    )

    iou = (

        tp
        /
        (
            tp
            +
            fp
            +
            fn
        )

        if tp + fp + fn > 0

        else 0.0
    )

    dice = (

        2.0
        *
        tp
        /
        (
            2.0
            *
            tp
            +
            fp
            +
            fn
        )

        if (
            2.0
            *
            tp
            +
            fp
            +
            fn
        ) > 0

        else 0.0
    )

    result = {

        "validation_patches_processed":
            int(processed),

        "validation_patches_skipped":
            int(skipped),

        "validation_pixels":
            int(total_pixels),

        "true_class_2_pixels":
            int(
                true_counts[2]
            ),

        "true_class_3_pixels":
            int(
                true_counts[3]
            ),

        "true_sargassum_pixels":
            int(
                true_counts[2]
                +
                true_counts[3]
            ),

        "predicted_class_2_pixels":
            int(
                pred_counts[2]
            ),

        "predicted_class_3_pixels":
            int(
                pred_counts[3]
            ),

        "predicted_sargassum_pixels":
            int(
                pred_counts[2]
                +
                pred_counts[3]
            ),

        "true_positive":
            int(tp),

        "false_positive":
            int(fp),

        "false_negative":
            int(fn),

        "precision":
            float(precision),

        "recall":
            float(recall),

        "f1":
            float(f1),

        "iou":
            float(iou),

        "dice":
            float(dice),

        "predicted_class_pixel_counts":
            [
                int(x)
                for x in pred_counts
            ],

        "true_class_pixel_counts":
            [
                int(x)
                for x in true_counts
            ]
    }

    pd.DataFrame(
        patch_rows
    ).to_csv(
        PATCH_SUMMARY_PATH,
        index=False
    )

    return result


# =============================================================================
# MAIN
# =============================================================================

def main():

    # -------------------------------------------------------------------------
    # CHECK MARIDA
    # -------------------------------------------------------------------------

    print()
    print("=" * 78)
    print("1. CHECKING MARIDA")
    print("=" * 78)
    print()

    if not MARIDA_DIR.exists():

        raise FileNotFoundError(
            "\nMARIDA directory not found:\n"
            f"{MARIDA_DIR}"
        )

    print(
        "MARIDA found:"
    )

    print(
        MARIDA_DIR
    )

    print()

    # -------------------------------------------------------------------------
    # BUILD INDEX
    # -------------------------------------------------------------------------

    patch_index = build_patch_index()

    # -------------------------------------------------------------------------
    # LOAD SPLITS
    # -------------------------------------------------------------------------

    print()
    print("=" * 78)
    print("2. LOADING MARIDA SPLITS")
    print("=" * 78)
    print()

    train_ids = load_split_ids(
        "train"
    )

    validation_ids = load_split_ids(
        "validation"
    )

    test_ids = load_split_ids(
        "test"
    )

    # -------------------------------------------------------------------------
    # RESOLVE
    # -------------------------------------------------------------------------

    train_records = resolve_split_ids(
        train_ids,
        patch_index,
        "train"
    )

    validation_records = resolve_split_ids(
        validation_ids,
        patch_index,
        "validation"
    )

    test_records = resolve_split_ids(
        test_ids,
        patch_index,
        "test"
    )

    if not train_records:

        raise RuntimeError(
            "No TRAIN patches resolved."
        )

    if not validation_records:

        raise RuntimeError(
            "No VALIDATION patches resolved."
        )

    # -------------------------------------------------------------------------
    # VALIDATE TRAIN
    # -------------------------------------------------------------------------

    (
        train_valid,
        rejected_train
    ) = filter_valid_records(
        train_records,
        "train"
    )

    # -------------------------------------------------------------------------
    # VALIDATE VALIDATION
    # -------------------------------------------------------------------------

    (
        validation_valid,
        rejected_validation
    ) = filter_valid_records(
        validation_records,
        "validation"
    )

    # -------------------------------------------------------------------------
    # VALIDATE TEST
    # -------------------------------------------------------------------------

    (
        test_valid,
        rejected_test
    ) = filter_valid_records(
        test_records,
        "test"
    )

    if not train_valid:

        raise RuntimeError(
            "No valid TRAIN patches remain."
        )

    if not validation_valid:

        raise RuntimeError(
            "No valid VALIDATION patches remain."
        )

    # -------------------------------------------------------------------------
    # COUNTS
    # -------------------------------------------------------------------------

    print()
    print("=" * 78)
    print("3. VALID DATA COUNTS")
    print("=" * 78)
    print()

    print(
        "TRAIN:",
        len(train_valid)
    )

    print(
        "VALIDATION:",
        len(validation_valid)
    )

    print(
        "TEST:",
        len(test_valid)
    )

    print()

    # -------------------------------------------------------------------------
    # DISTRIBUTION
    # -------------------------------------------------------------------------

    print("=" * 78)
    print("4. REAL MARIDA LABEL DISTRIBUTION")
    print("=" * 78)
    print()

    distributions = {

        "train":
            calculate_distribution(
                train_valid,
                "train"
            ),

        "validation":
            calculate_distribution(
                validation_valid,
                "validation"
            ),

        "test":
            calculate_distribution(
                test_valid,
                "test"
            )
    }

    with open(
        DISTRIBUTION_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            distributions,
            f,
            indent=2
        )

    print(
        "TRAIN Sargassum pixels:",
        distributions[
            "train"
        ][
            "combined_sargassum_pixels"
        ]
    )

    print(
        "VALIDATION Sargassum pixels:",
        distributions[
            "validation"
        ][
            "combined_sargassum_pixels"
        ]
    )

    print(
        "TEST Sargassum pixels:",
        distributions[
            "test"
        ][
            "combined_sargassum_pixels"
        ]
    )

    # -------------------------------------------------------------------------
    # TRAIN NORMALIZATION
    # -------------------------------------------------------------------------

    channel_min, channel_max = (
        calculate_train_statistics(
            train_valid
        )
    )

    # -------------------------------------------------------------------------
    # DATASETS
    # -------------------------------------------------------------------------

    print()
    print("=" * 78)
    print("5. CREATING MEMORY-SAFE DATASETS")
    print("=" * 78)
    print()

    train_ds = make_dataset(

        train_valid,

        channel_min,

        channel_max,

        training=True
    )

    validation_ds = make_dataset(

        validation_valid,

        channel_min,

        channel_max,

        training=False
    )

    # -------------------------------------------------------------------------
    # BUILD MODEL
    # -------------------------------------------------------------------------

    print()
    print("=" * 78)
    print("6. BUILDING MEMORY-SAFE U-NET")
    print("=" * 78)
    print()

    model = build_model()

    model.compile(

        optimizer=Adam(
            learning_rate=
                LEARNING_RATE
        ),

        loss=combined_loss,

        metrics=[

            "accuracy",

            CombinedSargassumIoU(),

            CombinedSargassumDice()
        ],

        # Explicitly disable XLA compilation.
        jit_compile=False,

        # Keep one dataset step per execution.
        steps_per_execution=1
    )

    model.summary()

    # -------------------------------------------------------------------------
    # MODEL PARAMETER COUNT
    # -------------------------------------------------------------------------

    parameter_count = (
        model.count_params()
    )

    print()
    print(
        "Model parameters:",
        f"{parameter_count:,}"
    )

    print()

    # -------------------------------------------------------------------------
    # STEPS
    # -------------------------------------------------------------------------

    train_steps = len(
        train_valid
    )

    validation_steps = len(
        validation_valid
    )

    print(
        "Training steps per epoch:",
        train_steps
    )

    print(
        "Validation steps:",
        validation_steps
    )

    # -------------------------------------------------------------------------
    # CALLBACKS
    # -------------------------------------------------------------------------

    callbacks = [

        CSVLogger(
            str(
                TRAIN_LOG_PATH
            ),
            append=True
        ),

        ModelCheckpoint(

            filepath=str(
                BEST_MODEL_PATH
            ),

            monitor=
                "val_sargassum_iou",

            mode="max",

            save_best_only=True,

            verbose=1
        ),

        ReduceLROnPlateau(

            monitor=
                "val_sargassum_iou",

            mode="max",

            factor=0.5,

            patience=4,

            min_lr=
                MIN_LEARNING_RATE,

            verbose=1
        ),

        EarlyStopping(

            monitor=
                "val_sargassum_iou",

            mode="max",

            patience=8,

            restore_best_weights=True,

            verbose=1
        )
    ]

    # -------------------------------------------------------------------------
    # TRAIN
    # -------------------------------------------------------------------------

    print()
    print("=" * 78)
    print("7. STARTING STEP 98 TRAINING")
    print("=" * 78)
    print()

    print(
        "Memory-safe model:",
        "YES"
    )

    print(
        "oneDNN disabled:",
        os.environ.get(
            "TF_ENABLE_ONEDNN_OPTS"
        )
    )

    print(
        "CPU threads:",
        2
    )

    print()

    history = model.fit(

        train_ds,

        validation_data=
            validation_ds,

        epochs=EPOCHS,

        steps_per_epoch=
            train_steps,

        validation_steps=
            validation_steps,

        callbacks=
            callbacks,

        verbose=1
    )

    # -------------------------------------------------------------------------
    # SAVE MODEL
    # -------------------------------------------------------------------------

    model.save(
        MODEL_PATH
    )

    print()
    print(
        "Final model saved:"
    )

    print(
        MODEL_PATH
    )

    # -------------------------------------------------------------------------
    # DETAILED VALIDATION
    # -------------------------------------------------------------------------

    validation_result = (
        evaluate_sargassum(

            model,

            validation_valid,

            channel_min,

            channel_max
        )
    )

    # -------------------------------------------------------------------------
    # SAVE METRICS
    # -------------------------------------------------------------------------

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            validation_result,
            f,
            indent=2
        )

    # -------------------------------------------------------------------------
    # AUDIT
    # -------------------------------------------------------------------------

    audit = {

        "step":
            "98",

        "description":
            "Memory-safe MARIDA Sargassum-focused retraining",

        "seed":
            SEED,

        "marida_directory":
            str(
                MARIDA_DIR
            ),

        "patch_directory":
            str(
                PATCH_DIR
            ),

        "split_directory":
            str(
                SPLIT_DIR
            ),

        "split_files":
            {

                "train":
                    "train_X.txt",

                "validation":
                    "val_X.txt",

                "test":
                    "test_X.txt"
            },

        "indexed_patches":
            int(
                len(patch_index)
            ),

        "train_original":
            int(
                len(train_records)
            ),

        "train_valid":
            int(
                len(train_valid)
            ),

        "validation_original":
            int(
                len(validation_records)
            ),

        "validation_valid":
            int(
                len(validation_valid)
            ),

        "test_original":
            int(
                len(test_records)
            ),

        "test_valid":
            int(
                len(test_valid)
            ),

        "num_classes":
            NUM_CLASSES,

        "input_height":
            INPUT_HEIGHT,

        "input_width":
            INPUT_WIDTH,

        "input_channels":
            INPUT_CHANNELS,

        "batch_size":
            BATCH_SIZE,

        "epochs":
            EPOCHS,

        "learning_rate":
            LEARNING_RATE,

        "sargassum_classes":
            [
                2,
                3
            ],

        "model_parameters":
            int(
                parameter_count
            ),

        "model_filters":
            [
                FILTERS_1,
                FILTERS_2,
                FILTERS_3,
                FILTERS_4
            ],

        "memory_safety":
            {

                "oneDNN_disabled":
                    True,

                "MKL_threads_limited":
                    True,

                "OMP_threads_limited":
                    True,

                "TensorFlow_threads_limited":
                    True,

                "batch_normalization":
                    False,

                "large_512_channel_bottleneck":
                    False,

                "jit_compile":
                    False,

                "steps_per_execution":
                    1
            },

        "dataset_safety":
            {

                "training_repeat":
                    True,

                "explicit_steps":
                    True,

                "nonfinite_values_replaced":
                    False,

                "invalid_patches_rejected":
                    True
            },

        "scientific_safeguards":
            {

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

                "fabricated_observations":
                    False,

                "labels_modified":
                    False,

                "marida_modified":
                    False,

                "augmentation":
                    False,

                "train_only_normalization":
                    True
            },

        "model_sha256":
            (
                sha256_file(
                    MODEL_PATH
                )
                if MODEL_PATH.exists()
                else None
            ),

        "best_model_sha256":
            (
                sha256_file(
                    BEST_MODEL_PATH
                )
                if BEST_MODEL_PATH.exists()
                else None
            ),

        "validation_result":
            validation_result
    }

    with open(
        AUDIT_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            audit,
            f,
            indent=2
        )

    # -------------------------------------------------------------------------
    # FINAL RESULTS
    # -------------------------------------------------------------------------

    print()
    print("=" * 78)
    print("STEP 98 FINAL RESULT")
    print("=" * 78)
    print()

    print(
        "True class 2:",
        validation_result[
            "true_class_2_pixels"
        ]
    )

    print(
        "True class 3:",
        validation_result[
            "true_class_3_pixels"
        ]
    )

    print(
        "True Sargassum:",
        validation_result[
            "true_sargassum_pixels"
        ]
    )

    print(
        "Predicted class 2:",
        validation_result[
            "predicted_class_2_pixels"
        ]
    )

    print(
        "Predicted class 3:",
        validation_result[
            "predicted_class_3_pixels"
        ]
    )

    print(
        "Predicted Sargassum:",
        validation_result[
            "predicted_sargassum_pixels"
        ]
    )

    print()

    print(
        "True positive:",
        validation_result[
            "true_positive"
        ]
    )

    print(
        "False positive:",
        validation_result[
            "false_positive"
        ]
    )

    print(
        "False negative:",
        validation_result[
            "false_negative"
        ]
    )

    print()

    print(
        f"Precision: "
        f"{validation_result['precision']:.8f}"
    )

    print(
        f"Recall: "
        f"{validation_result['recall']:.8f}"
    )

    print(
        f"F1: "
        f"{validation_result['f1']:.8f}"
    )

    print(
        f"IoU: "
        f"{validation_result['iou']:.8f}"
    )

    print(
        f"Dice: "
        f"{validation_result['dice']:.8f}"
    )

    print()

    # -------------------------------------------------------------------------
    # FINAL INTERPRETATION
    # -------------------------------------------------------------------------

    predicted_sargassum = (
        validation_result[
            "predicted_sargassum_pixels"
        ]
    )

    if predicted_sargassum > 0:

        print(
            "STEP 98 STATUS:"
        )

        print(
            "SARGASSUM PREDICTIONS DETECTED"
        )

        print()

        print(
            "The model is no longer "
            "completely collapsed."
        )

    else:

        print(
            "STEP 98 STATUS:"
        )

        print(
            "ZERO SARGASSUM PREDICTIONS"
        )

    print()

    print(
        "Output directory:"
    )

    print(
        OUTPUT_DIR
    )

    print()

    print(
        "STEP 98 COMPLETE"
    )

    print("=" * 78)
    print()


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":

    main()
