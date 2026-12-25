"""
======================================================================
SARGAWATCH STEP 86
MEMORY-SAFE CORRECTED MARIDA SEGMENTATION TRAINING
======================================================================

PURPOSE
-------
Train a 16-class MARIDA semantic-segmentation model using ONLY:

    OFFICIAL TRAIN SPLIT
    OFFICIAL VALIDATION SPLIT

The official TEST PATCH FILES are never opened, decoded, or used
for training/model selection.

SCIENTIFIC SAFETY MODE
----------------------
    REAL MARIDA DATA ONLY
    NO SYNTHETIC VALUES
    NO IMPUTATION
    NO INTERPOLATION
    NO SPATIAL AVERAGING
    NO TEMPORAL INTERPOLATION
    NO MARIDA MODIFICATION
    NO TEST DATA LEAKAGE
    NON-FINITE REAL IMAGE PATCHES ARE REJECTED
    NON-INTEGER MASK CLASS VALUES ARE REJECTED

IMPORTANT
---------
Keras 3 compatible.

Removed:
    workers=1
    use_multiprocessing=False

These arguments are not accepted by Keras 3 TensorFlowTrainer.fit().

MARIDA TARGET
-------------
Class 2 = Dense Sargassum
Class 3 = Sparse Sargassum

Combined Sargassum = class 2 OR class 3

INPUT
-----
256 x 256 x 11

OUTPUT
------
256 x 256 x 16

OFFICIAL SPLITS
---------------
TRAIN       = 694 official patches
VALIDATION  = 328 official patches
TEST        = 359 official patches

TEST PATCH FILES ARE NEVER DECODED.

MEMORY SAFETY
-------------
Batch size = 1
Small U-Net = 8/16/32/64 filters
No full dataset loaded into RAM
No extra validation prediction pass

======================================================================
"""

# ======================================================================
# IMPORTS
# ======================================================================

import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import gc
import io
import json
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

MANIFEST_PATH = (
    BASE_DIR
    / "processed_data"
    / "step70_marida"
    / "step70_marida_real_ml_tensor_batch_loader.csv"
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
    / "step86_marida"
)

MODEL_PATH = (
    OUTPUT_DIR
    / "step86_marida_corrected_segmentation_model.keras"
)

HISTORY_PATH = (
    OUTPUT_DIR
    / "step86_marida_training_history.json"
)

SUMMARY_PATH = (
    OUTPUT_DIR
    / "step86_marida_training_summary.json"
)

AUDIT_PATH = (
    OUTPUT_DIR
    / "step86_marida_image_validity_audit.json"
)

CLASS_DISTRIBUTION_PATH = (
    OUTPUT_DIR
    / "step86_marida_class_distribution.csv"
)

VALIDATION_METRICS_PATH = (
    OUTPUT_DIR
    / "step86_marida_validation_metrics.csv"
)

CHECKPOINT_WEIGHTS_PATH = (
    OUTPUT_DIR
    / "step86_best_sargassum.weights.h5"
)

TRAINING_LOG_PATH = (
    OUTPUT_DIR
    / "step86_training_log.csv"
)


# ======================================================================
# CONFIGURATION
# ======================================================================

IMAGE_HEIGHT = 256
IMAGE_WIDTH = 256

INPUT_CHANNELS = 11
NUM_CLASSES = 16

BATCH_SIZE = 1

EPOCHS = 50

SEED = 86

DENSE_SARGASSUM_CLASS = 2
SPARSE_SARGASSUM_CLASS = 3

INITIAL_LEARNING_RATE = 1e-4
MIN_LEARNING_RATE = 1e-6

FILTERS_1 = 8
FILTERS_2 = 16
FILTERS_3 = 32
BOTTLENECK_FILTERS = 64

DICE_WEIGHT = 0.50

SARGASSUM_CLASS_WEIGHT = 10.0

EPS = 1e-7

MAX_REJECTED_TRAIN_FRACTION = 0.10
MAX_REJECTED_VALIDATION_FRACTION = 0.10


# ======================================================================
# REPRODUCIBILITY
# ======================================================================

np.random.seed(SEED)

tf.random.set_seed(SEED)

try:
    tf.keras.utils.set_random_seed(SEED)
except Exception:
    pass


# ======================================================================
# CPU THREAD SETTINGS
# ======================================================================

try:

    tf.config.threading.set_intra_op_parallelism_threads(2)

    tf.config.threading.set_inter_op_parallelism_threads(2)

except Exception:

    pass


# ======================================================================
# HELPERS
# ======================================================================

def banner(title):

    print()

    print("=" * 70)

    print(title)

    print("=" * 70)


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):

            h.update(chunk)

    return h.hexdigest()


def safe_divide(a, b):

    return tf.math.divide_no_nan(
        tf.cast(a, tf.float32),
        tf.cast(b, tf.float32),
    )


# ======================================================================
# IMAGE DECODER
# ======================================================================

def decode_image_from_zip(
    zf,
    member_name,
):

    member_name = str(
        member_name
    )

    if member_name not in zf.namelist():

        raise FileNotFoundError(
            f"Image member missing: {member_name}"
        )

    raw_bytes = zf.read(
        member_name
    )

    lower = member_name.lower()

    if lower.endswith(
        (".tif", ".tiff")
    ):

        with tifffile.TiffFile(
            io.BytesIO(raw_bytes)
        ) as tif:

            if len(tif.pages) < 1:

                raise ValueError(
                    f"No TIFF pages: {member_name}"
                )

            image = (
                tif.pages[0].asarray()
            )

    elif lower.endswith(".npy"):

        image = np.load(
            io.BytesIO(raw_bytes),
            allow_pickle=False,
        )

    elif lower.endswith(".npz"):

        with np.load(
            io.BytesIO(raw_bytes),
            allow_pickle=False,
        ) as data:

            if not data.files:

                raise ValueError(
                    f"Empty NPZ: {member_name}"
                )

            image = data[
                data.files[0]
            ]

    else:

        raise ValueError(
            f"Unsupported image member type: "
            f"{member_name}"
        )

    image = np.asarray(
        image
    )

    if image.ndim != 3:

        raise ValueError(
            f"Expected 3-D image, "
            f"got {image.shape}: "
            f"{member_name}"
        )

    if image.shape == (
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        INPUT_CHANNELS,
    ):

        pass

    elif image.shape == (
        INPUT_CHANNELS,
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
    ):

        image = np.transpose(
            image,
            (1, 2, 0),
        )

    else:

        raise ValueError(
            f"Unexpected image shape "
            f"{image.shape}: "
            f"{member_name}"
        )

    image = image.astype(
        np.float32,
        copy=False,
    )

    if not np.all(
        np.isfinite(image)
    ):

        raise ValueError(
            "NON_FINITE_REAL_IMAGE_VALUES: "
            f"{member_name}"
        )

    return image


# ======================================================================
# MASK DECODER
# ======================================================================

def decode_mask_from_zip(
    zf,
    member_name,
):

    member_name = str(
        member_name
    )

    if member_name not in zf.namelist():

        raise FileNotFoundError(
            f"Mask member missing: "
            f"{member_name}"
        )

    raw_bytes = zf.read(
        member_name
    )

    with tifffile.TiffFile(
        io.BytesIO(raw_bytes)
    ) as tif:

        if len(tif.pages) < 1:

            raise ValueError(
                f"No TIFF pages: "
                f"{member_name}"
            )

        mask = (
            tif.pages[0].asarray()
        )

    mask = np.asarray(
        mask
    )

    if mask.ndim != 2:

        raise ValueError(
            f"Expected 2-D mask, "
            f"got {mask.shape}: "
            f"{member_name}"
        )

    if mask.shape != (
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
    ):

        raise ValueError(
            f"Unexpected mask shape "
            f"{mask.shape}: "
            f"{member_name}"
        )

    if not np.all(
        np.isfinite(mask)
    ):

        raise ValueError(
            "NON_FINITE_REAL_MASK_VALUES: "
            f"{member_name}"
        )

    # --------------------------------------------------------------
    # IMPORTANT CORRECTION
    #
    # Never silently convert fractional class values.
    #
    # Example:
    #
    #     2.5 -> int32 -> 2
    #
    # That would silently modify the real mask.
    #
    # Therefore every mask value must already represent an integer
    # class ID before conversion.
    # --------------------------------------------------------------

    if not np.all(
        np.equal(
            mask,
            np.rint(mask),
        )
    ):

        raise ValueError(
            "NON_INTEGER_REAL_MASK_CLASS_VALUES: "
            f"{member_name}"
        )

    mask = mask.astype(
        np.int32,
        copy=False,
    )

    unique_values = np.unique(
        mask
    )

    invalid = unique_values[
        (unique_values < 0)
        |
        (unique_values >= NUM_CLASSES)
    ]

    if len(invalid) > 0:

        raise ValueError(
            "Unexpected class IDs "
            f"{invalid.tolist()}: "
            f"{member_name}"
        )

    return mask


# ======================================================================
# TRAIN-ONLY NORMALIZER
# ======================================================================

class GlobalChannelNormalizer:

    """
    Train-only global min/max normalization.

    Statistics are calculated ONLY from TRAIN.

    Validation uses TRAIN statistics.

    TEST is never decoded.
    """

    def __init__(self):

        self.minimum = None

        self.maximum = None

    def fit(
        self,
        dataframe,
    ):

        banner(
            "TRAIN-ONLY CHANNEL NORMALIZATION"
        )

        minimum = np.full(
            INPUT_CHANNELS,
            np.inf,
            dtype=np.float64,
        )

        maximum = np.full(
            INPUT_CHANNELS,
            -np.inf,
            dtype=np.float64,
        )

        with zipfile.ZipFile(
            MARIDA_ZIP,
            "r",
        ) as zf:

            total = len(
                dataframe
            )

            for i, (
                _,
                row,
            ) in enumerate(
                dataframe.iterrows(),
                start=1,
            ):

                image = (
                    decode_image_from_zip(
                        zf,
                        row[
                            "image_member"
                        ],
                    )
                )

                for c in range(
                    INPUT_CHANNELS
                ):

                    band = (
                        image[:, :, c]
                    )

                    band_min = float(
                        np.min(
                            band
                        )
                    )

                    band_max = float(
                        np.max(
                            band
                        )
                    )

                    minimum[c] = min(
                        minimum[c],
                        band_min,
                    )

                    maximum[c] = max(
                        maximum[c],
                        band_max,
                    )

                del image

                if (
                    i == 1
                    or i % 50 == 0
                    or i == total
                ):

                    print(
                        f"  TRAIN statistics: "
                        f"{i}/{total}"
                    )

        if not np.all(
            np.isfinite(
                minimum
            )
        ):

            raise RuntimeError(
                "Non-finite TRAIN "
                "normalization minimum."
            )

        if not np.all(
            np.isfinite(
                maximum
            )
        ):

            raise RuntimeError(
                "Non-finite TRAIN "
                "normalization maximum."
            )

        if np.any(
            maximum < minimum
        ):

            raise RuntimeError(
                "TRAIN normalization "
                "maximum is below minimum."
            )

        self.minimum = minimum

        self.maximum = maximum

        print()

        for c in range(
            INPUT_CHANNELS
        ):

            print(
                f"  Channel {c:02d}: "
                f"min={minimum[c]:.8g} "
                f"max={maximum[c]:.8g}"
            )

    def transform(
        self,
        image,
    ):

        if self.minimum is None:

            raise RuntimeError(
                "Normalizer has not been fitted."
            )

        output = np.empty_like(
            image,
            dtype=np.float32,
        )

        for c in range(
            INPUT_CHANNELS
        ):

            lo = self.minimum[c]

            hi = self.maximum[c]

            band = image[:, :, c]

            if hi > lo:

                output[:, :, c] = (
                    (band - lo)
                    /
                    (hi - lo)
                )

            else:

                output[:, :, c] = 0.0

        if not np.all(
            np.isfinite(output)
        ):

            raise ValueError(
                "Normalization produced "
                "non-finite values."
            )

        return output


# ======================================================================
# STEP 86 START
# ======================================================================

banner(
    "SARGAWATCH STEP 86"
)

print(
    "MEMORY-SAFE CORRECTED "
    "MARIDA SEGMENTATION TRAINING"
)


# ======================================================================
# SCIENTIFIC SAFETY
# ======================================================================

banner(
    "SCIENTIFIC SAFETY MODE"
)

print(
    "  REAL MARIDA DATA ONLY"
)

print(
    "  OFFICIAL TRAIN SPLIT ONLY"
)

print(
    "  OFFICIAL VALIDATION SPLIT ONLY"
)

print(
    "  TEST PATCH FILES NEVER DECODED"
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
    "  NO MARIDA MODIFICATION"
)

print(
    "  NO TEST DATA LEAKAGE"
)

print(
    "  NON-FINITE REAL PATCHES REJECTED"
)

print(
    "  NON-INTEGER MASK CLASS VALUES REJECTED"
)

print(
    "  KERAS 3 COMPATIBLE TRAINING"
)


# ======================================================================
# CHECK INPUT FILES
# ======================================================================

banner(
    "CHECKING STEP 86 INPUTS"
)

if not MANIFEST_PATH.exists():

    raise FileNotFoundError(
        f"Missing manifest:\n"
        f"{MANIFEST_PATH}"
    )

print(
    f"PASS: Manifest found:\n"
    f"{MANIFEST_PATH}"
)


if not MARIDA_ZIP.exists():

    raise FileNotFoundError(
        f"Missing MARIDA archive:\n"
        f"{MARIDA_ZIP}"
    )

print(
    f"PASS: MARIDA archive found:\n"
    f"{MARIDA_ZIP}"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

print(
    f"PASS: Output directory:\n"
    f"{OUTPUT_DIR}"
)


# ======================================================================
# LOAD MANIFEST
# ======================================================================

manifest = pd.read_csv(
    MANIFEST_PATH
)

required_columns = [
    "patch_id",
    "image_member",
    "classification_member",
]

missing = [
    c
    for c in required_columns
    if c not in manifest.columns
]

if missing:

    raise RuntimeError(
        f"Manifest missing columns: "
        f"{missing}"
    )


# ======================================================================
# NORMALIZE SPLIT COLUMN
# ======================================================================

if "split" in manifest.columns:

    manifest["split"] = (
        manifest["split"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

elif "_normalized_split" in manifest.columns:

    manifest["split"] = (
        manifest["_normalized_split"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

else:

    raise RuntimeError(
        "Manifest has neither split "
        "nor _normalized_split."
    )


# ======================================================================
# CHECK SPLIT COUNTS
# ======================================================================

split_counts = (
    manifest["split"]
    .value_counts()
    .to_dict()
)

train_count = int(
    split_counts.get(
        "train",
        0,
    )
)

validation_count = int(
    split_counts.get(
        "validation",
        0,
    )
)

test_count = int(
    split_counts.get(
        "test",
        0,
    )
)


print()

print(
    f"Official TRAIN      : "
    f"{train_count}"
)

print(
    f"Official VALIDATION : "
    f"{validation_count}"
)

print(
    f"Official TEST       : "
    f"{test_count}"
)


# ======================================================================
# OFFICIAL SPLIT SAFETY CHECKS
# ======================================================================

if train_count != 694:

    raise RuntimeError(
        f"Expected official TRAIN=694, "
        f"found {train_count}"
    )


if validation_count != 328:

    raise RuntimeError(
        f"Expected official VALIDATION=328, "
        f"found {validation_count}"
    )


if test_count != 359:

    raise RuntimeError(
        f"Expected official TEST=359, "
        f"found {test_count}"
    )


# ======================================================================
# CREATE ONLY TRAIN + VALIDATION WORKING DATAFRAMES
# ======================================================================
#
# IMPORTANT:
#
# TEST patch records are NOT copied into a working dataframe.
#
# The manifest contains TEST metadata because the manifest itself
# contains the official split definition.
#
# No TEST image or TEST classification member is decoded.
#
# ======================================================================

train_df = manifest[
    manifest["split"] == "train"
].copy()

validation_df = manifest[
    manifest["split"] == "validation"
].copy()


print()

print(
    "PASS: TRAIN and VALIDATION "
    "working splits created."
)

print(
    "PASS: TEST patch dataframe "
    "not created."
)


# ======================================================================
# PATCH ID SAFETY
# ======================================================================

train_ids = set(
    train_df[
        "patch_id"
    ].astype(str)
)

validation_ids = set(
    validation_df[
        "patch_id"
    ].astype(str)
)


if train_ids & validation_ids:

    raise RuntimeError(
        "TRAIN and VALIDATION "
        "patch IDs overlap."
    )


# ======================================================================
# CHECK TEST PATCH ID OVERLAP WITHOUT CREATING TEST WORKING DATAFRAME
# ======================================================================

test_patch_ids = set(
    manifest.loc[
        manifest["split"] == "test",
        "patch_id",
    ].astype(str)
)


if train_ids & test_patch_ids:

    raise RuntimeError(
        "TRAIN and TEST "
        "patch IDs overlap."
    )


if validation_ids & test_patch_ids:

    raise RuntimeError(
        "VALIDATION and TEST "
        "patch IDs overlap."
    )


del test_patch_ids


print(
    "PASS: Official split "
    "patch IDs are disjoint."
)


# ======================================================================
# REAL PATCH VALIDATION
# ======================================================================

def validate_split(
    dataframe,
    split_name,
):

    valid_rows = []

    rejected_rows = []

    banner(
        f"VALIDATING REAL "
        f"{split_name.upper()} PATCHES"
    )

    with zipfile.ZipFile(
        MARIDA_ZIP,
        "r",
    ) as zf:

        total = len(
            dataframe
        )

        for i, (
            _,
            row,
        ) in enumerate(
            dataframe.iterrows(),
            start=1,
        ):

            try:

                image = (
                    decode_image_from_zip(
                        zf,
                        row[
                            "image_member"
                        ],
                    )
                )

                mask = (
                    decode_mask_from_zip(
                        zf,
                        row[
                            "classification_member"
                        ],
                    )
                )

                if image.shape != (
                    IMAGE_HEIGHT,
                    IMAGE_WIDTH,
                    INPUT_CHANNELS,
                ):

                    raise ValueError(
                        f"Unexpected image shape: "
                        f"{image.shape}"
                    )

                if mask.shape != (
                    IMAGE_HEIGHT,
                    IMAGE_WIDTH,
                ):

                    raise ValueError(
                        f"Unexpected mask shape: "
                        f"{mask.shape}"
                    )

                valid_rows.append(
                    {
                        "patch_id":
                            row["patch_id"],

                        "image_member":
                            row["image_member"],

                        "classification_member":
                            row[
                                "classification_member"
                            ],
                    }
                )

                del image

                del mask

            except Exception as exc:

                rejected_rows.append(
                    {
                        "patch_id":
                            row["patch_id"],

                        "reason":
                            str(exc),
                    }
                )

            if (
                i == 1
                or i % 50 == 0
                or i == total
            ):

                print(
                    f"  {split_name}: "
                    f"{i}/{total}"
                )

    rejection_fraction = (
        len(rejected_rows)
        /
        max(
            len(dataframe),
            1,
        )
    )

    print()

    print(
        f"{split_name} valid    : "
        f"{len(valid_rows)}"
    )

    print(
        f"{split_name} rejected : "
        f"{len(rejected_rows)}"
    )

    print(
        f"{split_name} rejection fraction : "
        f"{rejection_fraction:.4f}"
    )

    if split_name.upper() == "TRAIN":

        limit = (
            MAX_REJECTED_TRAIN_FRACTION
        )

    else:

        limit = (
            MAX_REJECTED_VALIDATION_FRACTION
        )

    if rejection_fraction > limit:

        raise RuntimeError(
            f"{split_name} rejection fraction "
            f"{rejection_fraction:.4f} "
            f"exceeds safety limit "
            f"{limit:.4f}"
        )

    return (
        pd.DataFrame(valid_rows),
        rejected_rows,
    )


# ======================================================================
# VALIDATE TRAIN
# ======================================================================

(
    train_working_df,
    train_rejected_rows,
) = validate_split(
    train_df,
    "TRAIN",
)


# ======================================================================
# VALIDATE VALIDATION
# ======================================================================

(
    validation_working_df,
    validation_rejected_rows,
) = validate_split(
    validation_df,
    "VALIDATION",
)


# ======================================================================
# VALID WORKING DATA CHECK
# ======================================================================

if len(train_working_df) == 0:

    raise RuntimeError(
        "No valid TRAIN patches."
    )


if len(validation_working_df) == 0:

    raise RuntimeError(
        "No valid VALIDATION patches."
    )


# ======================================================================
# CLASS DISTRIBUTION
# ======================================================================

def calculate_class_distribution(
    dataframe,
):

    counts = np.zeros(
        NUM_CLASSES,
        dtype=np.int64,
    )

    with zipfile.ZipFile(
        MARIDA_ZIP,
        "r",
    ) as zf:

        for _, row in (
            dataframe.iterrows()
        ):

            mask = (
                decode_mask_from_zip(
                    zf,
                    row[
                        "classification_member"
                    ],
                )
            )

            values, value_counts = (
                np.unique(
                    mask,
                    return_counts=True,
                )
            )

            for (
                value,
                count,
            ) in zip(
                values,
                value_counts,
            ):

                counts[
                    int(value)
                ] += int(count)

            del mask

    return counts


banner(
    "REAL MARIDA CLASS DISTRIBUTION"
)


train_class_counts = (
    calculate_class_distribution(
        train_working_df
    )
)


class_distribution_df = pd.DataFrame(
    {
        "class_id":
            np.arange(
                NUM_CLASSES
            ),

        "train_pixel_count":
            train_class_counts,
    }
)


class_distribution_df.to_csv(
    CLASS_DISTRIBUTION_PATH,
    index=False,
)


print(
    class_distribution_df.to_string(
        index=False
    )
)


# ======================================================================
# REAL SARGASSUM PIXEL CHECK
# ======================================================================

true_sargassum_pixels = int(
    train_class_counts[
        DENSE_SARGASSUM_CLASS
    ]
    +
    train_class_counts[
        SPARSE_SARGASSUM_CLASS
    ]
)


print()

print(
    f"TRAIN Sargassum pixels: "
    f"{true_sargassum_pixels:,}"
)


if true_sargassum_pixels <= 0:

    raise RuntimeError(
        "TRAIN contains zero real "
        "Sargassum pixels. "
        "Training cannot learn "
        "the requested target."
    )


# ======================================================================
# TRAIN-ONLY NORMALIZATION
# ======================================================================

normalizer = (
    GlobalChannelNormalizer()
)

normalizer.fit(
    train_working_df
)


# ======================================================================
# LOSS
# ======================================================================

class SargassumAwareLoss(
    keras.losses.Loss
):

    """
    Weighted multiclass sparse CE
    plus differentiable Dice losses.

    Target classes:

        2 = Dense Sargassum
        3 = Sparse Sargassum

    Labels are never modified.
    """

    def __init__(
        self,
        class_weights,
        dice_weight=0.5,
        name="sargassum_aware_loss",
    ):

        super().__init__(
            name=name
        )

        self.class_weights = (
            tf.constant(
                class_weights,
                dtype=tf.float32,
            )
        )

        self.dice_weight = float(
            dice_weight
        )

    def call(
        self,
        y_true,
        y_pred,
    ):

        y_true = tf.cast(
            y_true,
            tf.int32,
        )

        ce = (
            keras.losses
            .sparse_categorical_crossentropy(
                y_true,
                y_pred,
            )
        )

        pixel_weights = tf.gather(
            self.class_weights,
            y_true,
        )

        weighted_ce = tf.reduce_mean(
            ce * pixel_weights
        )

        dense_true = tf.cast(
            tf.equal(
                y_true,
                DENSE_SARGASSUM_CLASS,
            ),
            tf.float32,
        )

        sparse_true = tf.cast(
            tf.equal(
                y_true,
                SPARSE_SARGASSUM_CLASS,
            ),
            tf.float32,
        )

        combined_true = tf.maximum(
            dense_true,
            sparse_true,
        )

        dense_prob = y_pred[
            :,
            :,
            :,
            DENSE_SARGASSUM_CLASS,
        ]

        sparse_prob = y_pred[
            :,
            :,
            :,
            SPARSE_SARGASSUM_CLASS,
        ]

        combined_prob = (
            dense_prob
            +
            sparse_prob
        )

        combined_prob = tf.clip_by_value(
            combined_prob,
            0.0,
            1.0,
        )

        def dice_loss(
            target,
            prediction,
        ):

            target = tf.reshape(
                target,
                [
                    tf.shape(target)[0],
                    -1,
                ],
            )

            prediction = tf.reshape(
                prediction,
                [
                    tf.shape(prediction)[0],
                    -1,
                ],
            )

            intersection = tf.reduce_sum(
                target * prediction,
                axis=1,
            )

            denominator = (
                tf.reduce_sum(
                    target,
                    axis=1,
                )
                +
                tf.reduce_sum(
                    prediction,
                    axis=1,
                )
            )

            dice = (
                (
                    2.0
                    * intersection
                    + EPS
                )
                /
                (
                    denominator
                    + EPS
                )
            )

            return (
                1.0
                -
                tf.reduce_mean(
                    dice
                )
            )

        dense_loss = dice_loss(
            dense_true,
            dense_prob,
        )

        sparse_loss = dice_loss(
            sparse_true,
            sparse_prob,
        )

        combined_loss = dice_loss(
            combined_true,
            combined_prob,
        )

        dice_total = (
            dense_loss
            +
            sparse_loss
            +
            combined_loss
        ) / 3.0

        return (
            weighted_ce
            +
            self.dice_weight
            * dice_total
        )


# ======================================================================
# CLASS WEIGHTS
# ======================================================================

class_weights = np.ones(
    NUM_CLASSES,
    dtype=np.float32,
)

class_weights[
    DENSE_SARGASSUM_CLASS
] = SARGASSUM_CLASS_WEIGHT

class_weights[
    SPARSE_SARGASSUM_CLASS
] = SARGASSUM_CLASS_WEIGHT


print()

print(
    "CLASS WEIGHTS"
)

for (
    i,
    value,
) in enumerate(
    class_weights
):

    print(
        f"  Class {i:02d}: "
        f"{value:g}"
    )


# ======================================================================
# KERAS SARGASSUM METRICS
# ======================================================================

class BinaryOverlapMetric(
    keras.metrics.Metric
):

    def __init__(
        self,
        class_ids,
        name="sargassum_metric",
        **kwargs,
    ):

        super().__init__(
            name=name,
            **kwargs,
        )

        if isinstance(
            class_ids,
            int,
        ):

            class_ids = (
                class_ids,
            )

        self.class_ids = tuple(
            int(x)
            for x in class_ids
        )

        self.tp = self.add_weight(
            name="tp",
            initializer="zeros",
            dtype=tf.float32,
        )

        self.fp = self.add_weight(
            name="fp",
            initializer="zeros",
            dtype=tf.float32,
        )

        self.fn = self.add_weight(
            name="fn",
            initializer="zeros",
            dtype=tf.float32,
        )

    def update_state(
        self,
        y_true,
        y_pred,
        sample_weight=None,
    ):

        y_true = tf.cast(
            y_true,
            tf.int32,
        )

        y_pred = tf.argmax(
            y_pred,
            axis=-1,
            output_type=tf.int32,
        )

        true_mask = tf.zeros_like(
            y_true,
            dtype=tf.bool,
        )

        pred_mask = tf.zeros_like(
            y_pred,
            dtype=tf.bool,
        )

        for class_id in (
            self.class_ids
        ):

            true_mask = tf.logical_or(
                true_mask,
                tf.equal(
                    y_true,
                    class_id,
                ),
            )

            pred_mask = tf.logical_or(
                pred_mask,
                tf.equal(
                    y_pred,
                    class_id,
                ),
            )

        tp = tf.reduce_sum(
            tf.cast(
                tf.logical_and(
                    true_mask,
                    pred_mask,
                ),
                tf.float32,
            )
        )

        fp = tf.reduce_sum(
            tf.cast(
                tf.logical_and(
                    tf.logical_not(
                        true_mask
                    ),
                    pred_mask,
                ),
                tf.float32,
            )
        )

        fn = tf.reduce_sum(
            tf.cast(
                tf.logical_and(
                    true_mask,
                    tf.logical_not(
                        pred_mask
                    ),
                ),
                tf.float32,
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

        precision = safe_divide(
            self.tp,
            self.tp + self.fp,
        )

        recall = safe_divide(
            self.tp,
            self.tp + self.fn,
        )

        return safe_divide(
            2.0
            * precision
            * recall,
            precision + recall,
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


class BinaryPrecisionMetric(
    BinaryOverlapMetric
):

    def result(self):

        return safe_divide(
            self.tp,
            self.tp + self.fp,
        )


class BinaryRecallMetric(
    BinaryOverlapMetric
):

    def result(self):

        return safe_divide(
            self.tp,
            self.tp + self.fn,
        )


class BinaryIoUMetric(
    BinaryOverlapMetric
):

    def result(self):

        return safe_divide(
            self.tp,
            self.tp
            + self.fp
            + self.fn,
        )


# ======================================================================
# MODEL
# ======================================================================

def conv_block(
    x,
    filters,
):

    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        use_bias=False,
    )(x)

    x = layers.BatchNormalization()(
        x
    )

    x = layers.ReLU()(x)

    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        use_bias=False,
    )(x)

    x = layers.BatchNormalization()(
        x
    )

    x = layers.ReLU()(x)

    return x


def build_model():

    inputs = keras.Input(
        shape=(
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
            INPUT_CHANNELS,
        ),
        name="marida_11_channel_input",
    )

    # --------------------------------------------------------------
    # Encoder
    # --------------------------------------------------------------

    c1 = conv_block(
        inputs,
        FILTERS_1,
    )

    p1 = layers.MaxPooling2D(
        pool_size=2,
    )(c1)

    c2 = conv_block(
        p1,
        FILTERS_2,
    )

    p2 = layers.MaxPooling2D(
        pool_size=2,
    )(c2)

    c3 = conv_block(
        p2,
        FILTERS_3,
    )

    p3 = layers.MaxPooling2D(
        pool_size=2,
    )(c3)

    # --------------------------------------------------------------
    # Bottleneck
    # --------------------------------------------------------------

    b = conv_block(
        p3,
        BOTTLENECK_FILTERS,
    )

    # --------------------------------------------------------------
    # Decoder
    # --------------------------------------------------------------

    u3 = layers.UpSampling2D(
        size=2,
        interpolation="bilinear",
    )(b)

    u3 = layers.Concatenate()(
        [u3, c3]
    )

    d3 = conv_block(
        u3,
        FILTERS_3,
    )

    u2 = layers.UpSampling2D(
        size=2,
        interpolation="bilinear",
    )(d3)

    u2 = layers.Concatenate()(
        [u2, c2]
    )

    d2 = conv_block(
        u2,
        FILTERS_2,
    )

    u1 = layers.UpSampling2D(
        size=2,
        interpolation="bilinear",
    )(d2)

    u1 = layers.Concatenate()(
        [u1, c1]
    )

    d1 = conv_block(
        u1,
        FILTERS_1,
    )

    outputs = layers.Conv2D(
        NUM_CLASSES,
        1,
        padding="same",
        activation="softmax",
        name="marida_16_class_output",
    )(d1)

    return keras.Model(
        inputs=inputs,
        outputs=outputs,
        name=(
            "sargawatch_step86_"
            "memory_safe_marida"
        ),
    )


model = build_model()


# ======================================================================
# MODEL SHAPE CHECK
# ======================================================================

print()

print(
    "MODEL"
)

print(
    f"  Input  : "
    f"{model.input_shape}"
)

print(
    f"  Output : "
    f"{model.output_shape}"
)

print(
    f"  Parameters : "
    f"{model.count_params():,}"
)


expected_input_shape = (
    None,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    INPUT_CHANNELS,
)

expected_output_shape = (
    None,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NUM_CLASSES,
)


if model.input_shape != (
    expected_input_shape
):

    raise RuntimeError(
        f"Unexpected input shape: "
        f"{model.input_shape}"
    )


if model.output_shape != (
    expected_output_shape
):

    raise RuntimeError(
        f"Unexpected output shape: "
        f"{model.output_shape}"
    )


# ======================================================================
# COMPILE
# ======================================================================

loss_function = (
    SargassumAwareLoss(
        class_weights=class_weights,
        dice_weight=DICE_WEIGHT,
    )
)


combined_f1 = BinaryOverlapMetric(
    (
        DENSE_SARGASSUM_CLASS,
        SPARSE_SARGASSUM_CLASS,
    ),
    name="combined_sargassum_f1",
)


combined_precision = BinaryPrecisionMetric(
    (
        DENSE_SARGASSUM_CLASS,
        SPARSE_SARGASSUM_CLASS,
    ),
    name="combined_sargassum_precision",
)


combined_recall = BinaryRecallMetric(
    (
        DENSE_SARGASSUM_CLASS,
        SPARSE_SARGASSUM_CLASS,
    ),
    name="combined_sargassum_recall",
)


combined_iou = BinaryIoUMetric(
    (
        DENSE_SARGASSUM_CLASS,
        SPARSE_SARGASSUM_CLASS,
    ),
    name="combined_sargassum_iou",
)


dense_f1 = BinaryOverlapMetric(
    DENSE_SARGASSUM_CLASS,
    name="dense_f1",
)


sparse_f1 = BinaryOverlapMetric(
    SPARSE_SARGASSUM_CLASS,
    name="sparse_f1",
)


model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=INITIAL_LEARNING_RATE,
    ),
    loss=loss_function,
    metrics=[
        keras.metrics.SparseCategoricalAccuracy(
            name="pixel_accuracy",
        ),
        combined_precision,
        combined_recall,
        combined_f1,
        combined_iou,
        dense_f1,
        sparse_f1,
    ],
)


# ======================================================================
# REAL DATA BATCH SEQUENCE
# ======================================================================

class MaridaSequence(
    keras.utils.Sequence
):

    def __init__(
        self,
        dataframe,
        batch_size,
        shuffle,
        seed,
        normalizer,
    ):

        super().__init__()

        self.dataframe = (
            dataframe
            .reset_index(drop=True)
        )

        self.batch_size = int(
            batch_size
        )

        self.shuffle = bool(
            shuffle
        )

        self.normalizer = (
            normalizer
        )

        self.rng = np.random.default_rng(
            seed
        )

        self.indices = np.arange(
            len(self.dataframe)
        )

        self.on_epoch_end()

    def __len__(self):

        return int(
            np.ceil(
                len(self.dataframe)
                /
                self.batch_size
            )
        )

    def __getitem__(
        self,
        batch_index,
    ):

        start = (
            batch_index
            *
            self.batch_size
        )

        stop = min(
            start
            +
            self.batch_size,
            len(self.indices),
        )

        batch_indices = (
            self.indices[
                start:stop
            ]
        )

        current_batch_size = len(
            batch_indices
        )

        X = np.empty(
            (
                current_batch_size,
                IMAGE_HEIGHT,
                IMAGE_WIDTH,
                INPUT_CHANNELS,
            ),
            dtype=np.float32,
        )

        y = np.empty(
            (
                current_batch_size,
                IMAGE_HEIGHT,
                IMAGE_WIDTH,
            ),
            dtype=np.int32,
        )

        with zipfile.ZipFile(
            MARIDA_ZIP,
            "r",
        ) as zf:

            for (
                position,
                row_index,
            ) in enumerate(
                batch_indices
            ):

                row = (
                    self.dataframe
                    .iloc[row_index]
                )

                image = (
                    decode_image_from_zip(
                        zf,
                        row[
                            "image_member"
                        ],
                    )
                )

                mask = (
                    decode_mask_from_zip(
                        zf,
                        row[
                            "classification_member"
                        ],
                    )
                )

                image = (
                    self.normalizer
                    .transform(
                        image
                    )
                )

                if not np.all(
                    np.isfinite(image)
                ):

                    raise ValueError(
                        "NON_FINITE_NORMALIZED_IMAGE"
                    )

                X[position] = (
                    image
                )

                y[position] = (
                    mask
                )

                del image

                del mask

        return X, y

    def on_epoch_end(self):

        if self.shuffle:

            self.rng.shuffle(
                self.indices
            )


# ======================================================================
# DATA LOADERS
# ======================================================================

train_sequence = MaridaSequence(
    train_working_df,
    BATCH_SIZE,
    True,
    SEED,
    normalizer,
)


validation_sequence = MaridaSequence(
    validation_working_df,
    BATCH_SIZE,
    False,
    SEED,
    normalizer,
)


print()

print(
    "DATA LOADERS"
)

print(
    f"  TRAIN batches      : "
    f"{len(train_sequence)}"
)

print(
    f"  VALIDATION batches : "
    f"{len(validation_sequence)}"
)

print(
    f"  Batch size         : "
    f"{BATCH_SIZE}"
)

print(
    "  Full TRAIN in RAM  : NO"
)

print(
    "  Full VALID in RAM  : NO"
)

print(
    "  TEST patches decoded : NO"
)


# ======================================================================
# CALLBACKS
# ======================================================================

checkpoint = (
    keras.callbacks.ModelCheckpoint(
        filepath=str(
            CHECKPOINT_WEIGHTS_PATH
        ),
        monitor=(
            "val_combined_sargassum_f1"
        ),
        mode="max",
        save_best_only=True,
        save_weights_only=True,
        verbose=1,
    )
)


reduce_lr = (
    keras.callbacks.ReduceLROnPlateau(
        monitor=(
            "val_combined_sargassum_f1"
        ),
        mode="max",
        factor=0.5,
        patience=4,
        min_lr=MIN_LEARNING_RATE,
        verbose=1,
    )
)


early_stopping = (
    keras.callbacks.EarlyStopping(
        monitor=(
            "val_combined_sargassum_f1"
        ),
        mode="max",
        patience=8,
        min_delta=1e-4,
        restore_best_weights=True,
        verbose=1,
    )
)


csv_logger = (
    keras.callbacks.CSVLogger(
        TRAINING_LOG_PATH,
        append=False,
    )
)


# ======================================================================
# TRAINING
# ======================================================================

banner(
    "STEP 86 MEMORY-SAFE TRAINING"
)


print()

print(
    "OFFICIAL SPLITS"
)

print(
    f"  TRAIN       : "
    f"{train_count}"
)

print(
    f"  VALIDATION  : "
    f"{validation_count}"
)

print(
    f"  TEST USED   : 0"
)


print()

print(
    "WORKING SPLITS"
)

print(
    f"  TRAIN valid       : "
    f"{len(train_working_df)}"
)

print(
    f"  TRAIN rejected    : "
    f"{len(train_rejected_rows)}"
)

print(
    f"  VALIDATION valid  : "
    f"{len(validation_working_df)}"
)

print(
    f"  VALIDATION rejected : "
    f"{len(validation_rejected_rows)}"
)


print()

print(
    "MODEL SAFETY"
)

print(
    f"  Batch size        : "
    f"{BATCH_SIZE}"
)

print(
    f"  Filters           : "
    f"{FILTERS_1}/"
    f"{FILTERS_2}/"
    f"{FILTERS_3}/"
    f"{BOTTLENECK_FILTERS}"
)

print(
    f"  Epochs maximum    : "
    f"{EPOCHS}"
)

print(
    f"  Learning rate     : "
    f"{INITIAL_LEARNING_RATE}"
)

print(
    "  Checkpoint metric : "
    "val_combined_sargassum_f1"
)

print(
    "  Extra validation "
    "predict pass : NO"
)

print(
    "  Keras 3 workers "
    "argument : NOT USED"
)

print(
    "  Keras 3 multiprocessing "
    "argument : NOT USED"
)


# ======================================================================
# IMPORTANT:
#
# KERAS 3 COMPATIBLE MODEL.FIT()
#
# DO NOT ADD:
#
#     workers=1
#     use_multiprocessing=False
#
# ======================================================================

training_completed = False

history = None


try:

    history = model.fit(
        train_sequence,
        validation_data=validation_sequence,
        epochs=EPOCHS,
        callbacks=[
            checkpoint,
            reduce_lr,
            early_stopping,
            csv_logger,
        ],
        verbose=1,
    )

    training_completed = True


except KeyboardInterrupt:

    print()

    print("=" * 70)

    print(
        "TRAINING INTERRUPTED BY USER"
    )

    print("=" * 70)

    print()

    print(
        "STEP 86 IS NOT MARKED COMPLETED."
    )

    print(
        "Do not use this interrupted run "
        "as the final Step 86 model."
    )

    raise


except Exception as exc:

    print()

    print("=" * 70)

    print(
        "STEP 86 TRAINING FAILED"
    )

    print("=" * 70)

    print()

    print(
        f"ERROR TYPE : "
        f"{type(exc).__name__}"
    )

    print(
        f"ERROR      : "
        f"{exc}"
    )

    print()

    print(
        "STEP 86 output model will NOT "
        "be declared scientifically complete."
    )

    raise


# ======================================================================
# VERIFY TRAINING
# ======================================================================

if not training_completed:

    raise RuntimeError(
        "Training did not complete."
    )


if history is None:

    raise RuntimeError(
        "Training returned no history."
    )


history_data = {
    key: [
        float(v)
        for v in values
    ]
    for key, values
    in history.history.items()
}


epochs_completed = len(
    history_data.get(
        "loss",
        [],
    )
)


if epochs_completed <= 0:

    raise RuntimeError(
        "Zero epochs were completed."
    )


print()

print(
    f"TRAINING COMPLETED: "
    f"{epochs_completed} epoch(s)"
)


# ======================================================================
# VERIFY CHECKPOINT
# ======================================================================

if not CHECKPOINT_WEIGHTS_PATH.exists():

    raise RuntimeError(
        "Best Sargassum checkpoint "
        "was not created."
    )


checkpoint_size = (
    CHECKPOINT_WEIGHTS_PATH.stat().st_size
)


if checkpoint_size <= 0:

    raise RuntimeError(
        "Checkpoint file is empty."
    )


print()

print(
    "PASS: Best Sargassum "
    "checkpoint exists."
)

print(
    f"  Size : "
    f"{checkpoint_size:,} bytes"
)


# ======================================================================
# LOAD BEST CHECKPOINT
# ======================================================================

model.load_weights(
    CHECKPOINT_WEIGHTS_PATH
)


print(
    "PASS: Best checkpoint "
    "weights loaded."
)


# ======================================================================
# SAVE FINAL MODEL
# ======================================================================

model.save(
    MODEL_PATH
)


if not MODEL_PATH.exists():

    raise RuntimeError(
        "Final Step 86 model "
        "was not created."
    )


model_size = (
    MODEL_PATH.stat().st_size
)


if model_size <= 0:

    raise RuntimeError(
        "Final model file is empty."
    )


print(
    "PASS: Final Step 86 "
    "model saved."
)

print(
    f"  Model size : "
    f"{model_size:,} bytes"
)


# ======================================================================
# SAVE HISTORY
# ======================================================================

with open(
    HISTORY_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        history_data,
        f,
        indent=2,
    )


# ======================================================================
# VALIDATION METRICS TABLE
# ======================================================================

records = []

for i in range(
    epochs_completed
):

    record = {
        "epoch": i + 1,
    }

    for (
        key,
        values,
    ) in history_data.items():

        if i < len(values):

            record[key] = (
                values[i]
            )

    records.append(
        record
    )


validation_metrics_df = (
    pd.DataFrame(
        records
    )
)


validation_metrics_df.to_csv(
    VALIDATION_METRICS_PATH,
    index=False,
)


# ======================================================================
# BEST SARGASSUM EPOCH
# ======================================================================

if (
    "val_combined_sargassum_f1"
    in history_data
    and
    len(
        history_data[
            "val_combined_sargassum_f1"
        ]
    ) > 0
):

    f1_values = np.asarray(
        history_data[
            "val_combined_sargassum_f1"
        ],
        dtype=np.float64,
    )

    best_index = int(
        np.argmax(
            f1_values
        )
    )

    best_epoch = (
        best_index + 1
    )

    best_sargassum_f1 = float(
        f1_values[
            best_index
        ]
    )

    best_sargassum_precision = float(
        history_data[
            "val_combined_sargassum_precision"
        ][best_index]
    )

    best_sargassum_recall = float(
        history_data[
            "val_combined_sargassum_recall"
        ][best_index]
    )

    best_sargassum_iou = float(
        history_data[
            "val_combined_sargassum_iou"
        ][best_index]
    )

else:

    best_epoch = 0

    best_sargassum_f1 = 0.0

    best_sargassum_precision = 0.0

    best_sargassum_recall = 0.0

    best_sargassum_iou = 0.0


# ======================================================================
# BEST VALIDATION LOSS
# ======================================================================

val_loss_values = (
    history_data.get(
        "val_loss",
        [],
    )
)


if len(
    val_loss_values
) > 0:

    best_val_loss = float(
        np.min(
            np.asarray(
                val_loss_values,
                dtype=np.float64,
            )
        )
    )

else:

    best_val_loss = float(
        "nan"
    )


# ======================================================================
# MODEL HASH
# ======================================================================

model_sha256 = (
    sha256_file(
        MODEL_PATH
    )
)


# ======================================================================
# AUDIT
# ======================================================================

audit = {

    "step": 86,

    "status": "COMPLETED",

    "scientific_safety_mode": True,

    "synthetic_values_created": False,

    "imputation_used": False,

    "interpolation_used": False,

    "spatial_averaging_used": False,

    "temporal_interpolation_used": False,

    "marida_modified": False,

    "test_data_used": False,

    "test_patch_files_decoded": False,

    "test_patch_files_loaded_for_training": False,

    "test_patch_files_used_for_model_selection": False,

    "nonfinite_real_patches_rejected": True,

    "noninteger_real_mask_classes_rejected": True,

    "official_train_count":
        int(train_count),

    "official_validation_count":
        int(validation_count),

    "official_test_count":
        int(test_count),

    "train_valid_count":
        int(len(
            train_working_df
        )),

    "train_rejected_count":
        int(len(
            train_rejected_rows
        )),

    "validation_valid_count":
        int(len(
            validation_working_df
        )),

    "validation_rejected_count":
        int(len(
            validation_rejected_rows
        )),

    "batch_size":
        int(BATCH_SIZE),

    "epochs_completed":
        int(epochs_completed),

    "input_shape": [
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        INPUT_CHANNELS,
    ],

    "output_classes":
        NUM_CLASSES,

    "dense_sargassum_class":
        DENSE_SARGASSUM_CLASS,

    "sparse_sargassum_class":
        SPARSE_SARGASSUM_CLASS,

    "train_sargassum_pixel_count":
        int(true_sargassum_pixels),

    "model_parameters":
        int(model.count_params()),

    "filters": [
        FILTERS_1,
        FILTERS_2,
        FILTERS_3,
        BOTTLENECK_FILTERS,
    ],

    "train_only_normalization":
        True,

    "validation_uses_train_normalization":
        True,

    "keras3_workers_argument_used":
        False,

    "keras3_multiprocessing_argument_used":
        False,

    "checkpoint_metric":
        "val_combined_sargassum_f1",

    "best_sargassum_epoch":
        int(best_epoch),

    "best_sargassum_f1":
        best_sargassum_f1,

    "best_sargassum_precision":
        best_sargassum_precision,

    "best_sargassum_recall":
        best_sargassum_recall,

    "best_sargassum_iou":
        best_sargassum_iou,

    "model_sha256":
        model_sha256,
}


with open(
    AUDIT_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        audit,
        f,
        indent=2,
    )


# ======================================================================
# FINAL SUMMARY
# ======================================================================

summary = {

    "step": 86,

    "status": "COMPLETED",

    "scientific_validation_status":
        "NOT_YET_INDEPENDENTLY_VALIDATED",

    "official_train":
        int(train_count),

    "official_validation":
        int(validation_count),

    "official_test":
        int(test_count),

    "official_test_used":
        0,

    "test_patch_files_decoded":
        False,

    "test_patch_files_used_for_training":
        False,

    "test_patch_files_used_for_model_selection":
        False,

    "epochs_completed":
        int(epochs_completed),

    "best_sargassum_epoch":
        int(best_epoch),

    "best_sargassum_f1":
        best_sargassum_f1,

    "best_sargassum_precision":
        best_sargassum_precision,

    "best_sargassum_recall":
        best_sargassum_recall,

    "best_sargassum_iou":
        best_sargassum_iou,

    "best_val_loss":
        best_val_loss,

    "model_sha256":
        model_sha256,

    "model_parameters":
        int(model.count_params()),

    "batch_size":
        int(BATCH_SIZE),

    "filters": [
        FILTERS_1,
        FILTERS_2,
        FILTERS_3,
        BOTTLENECK_FILTERS,
    ],

    "input_shape": [
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        INPUT_CHANNELS,
    ],

    "output_classes":
        NUM_CLASSES,

    "outputs": {

        "model":
            str(MODEL_PATH),

        "weights":
            str(
                CHECKPOINT_WEIGHTS_PATH
            ),

        "history":
            str(HISTORY_PATH),

        "summary":
            str(SUMMARY_PATH),

        "audit":
            str(AUDIT_PATH),

        "class_distribution":
            str(
                CLASS_DISTRIBUTION_PATH
            ),

        "validation_metrics":
            str(
                VALIDATION_METRICS_PATH
            ),

        "training_log":
            str(
                TRAINING_LOG_PATH
            ),
    },

    "next_step":
        "STEP 87 — "
        "INDEPENDENT TRAIN/VALIDATION "
        "SARGASSUM LEARNING CHECK",
}


with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
    )


# ======================================================================
# MEMORY CLEANUP
# ======================================================================

gc.collect()


# ======================================================================
# FINAL OUTPUT
# ======================================================================

banner(
    "STEP 86 COMPLETED"
)


print()

print(
    "TRAINING STATUS"
)

print(
    "  COMPLETED"
)


print()

print(
    "LEARNING STATUS"
)

print(
    "  NOT YET SCIENTIFICALLY VALIDATED"
)

print(
    "  STEP 87 MUST PERFORM THE "
    "INDEPENDENT SARGASSUM LEARNING CHECK"
)


print()

print(
    "OFFICIAL SPLITS"
)

print(
    f"  TRAIN       : "
    f"{train_count}"
)

print(
    f"  VALIDATION  : "
    f"{validation_count}"
)

print(
    f"  TEST        : "
    f"{test_count}"
)

print(
    "  TEST USED   : 0"
)

print(
    "  TEST PATCH FILES DECODED : NO"
)


print()

print(
    "WORKING DATA"
)

print(
    f"  TRAIN valid        : "
    f"{len(train_working_df)}"
)

print(
    f"  TRAIN rejected     : "
    f"{len(train_rejected_rows)}"
)

print(
    f"  VALIDATION valid   : "
    f"{len(validation_working_df)}"
)

print(
    f"  VALIDATION rejected: "
    f"{len(validation_rejected_rows)}"
)


print()

print(
    "REAL SARGASSUM DATA"
)

print(
    f"  TRAIN Sargassum pixels : "
    f"{true_sargassum_pixels:,}"
)


print()

print(
    "MEMORY-SAFE CONFIGURATION"
)

print(
    f"  Batch size : "
    f"{BATCH_SIZE}"
)

print(
    f"  Filters    : "
    f"{FILTERS_1}/"
    f"{FILTERS_2}/"
    f"{FILTERS_3}/"
    f"{BOTTLENECK_FILTERS}"
)

print(
    f"  Parameters : "
    f"{model.count_params():,}"
)


print()

print(
    "TRAINING"
)

print(
    f"  Epochs completed : "
    f"{epochs_completed}"
)

print(
    f"  Maximum epochs   : "
    f"{EPOCHS}"
)


print()

print(
    "BEST SARGASSUM VALIDATION RESULT"
)

print(
    f"  Epoch     : "
    f"{best_epoch}"
)

print(
    f"  Precision : "
    f"{best_sargassum_precision:.6f}"
)

print(
    f"  Recall    : "
    f"{best_sargassum_recall:.6f}"
)

print(
    f"  F1        : "
    f"{best_sargassum_f1:.6f}"
)

print(
    f"  IoU       : "
    f"{best_sargassum_iou:.6f}"
)


print()

print(
    "SCIENTIFIC SAFETY"
)

print(
    "  No synthetic values."
)

print(
    "  No imputation."
)

print(
    "  No interpolation."
)

print(
    "  No spatial averaging."
)

print(
    "  No temporal interpolation."
)

print(
    "  No MARIDA modification."
)

print(
    "  No TEST data leakage."
)

print(
    "  TEST patch files never decoded."
)

print(
    "  Non-finite real patches rejected."
)

print(
    "  Non-integer real mask classes rejected."
)


print()

print(
    "NORMALIZATION SAFETY"
)

print(
    "  Statistics fitted from TRAIN only."
)

print(
    "  VALIDATION uses TRAIN statistics."
)

print(
    "  TEST is not decoded."
)


print()

print(
    "KERAS 3 COMPATIBILITY"
)

print(
    "  workers argument             : NOT USED"
)

print(
    "  use_multiprocessing argument : NOT USED"
)


print()

print(
    "MODEL"
)

print(
    f"  {MODEL_PATH}"
)


print()

print(
    "MODEL SHA256"
)

print(
    f"  {model_sha256}"
)


print()

print(
    "NEXT"
)

print(
    "  STEP 87 — "
    "INDEPENDENT TRAIN/VALIDATION "
    "SARGASSUM LEARNING CHECK"
)


print()

print(
    "=" * 70
)