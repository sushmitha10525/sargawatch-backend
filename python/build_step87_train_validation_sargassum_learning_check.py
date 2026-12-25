"""
======================================================================
SARGAWATCH STEP 87
INDEPENDENT TRAIN/VALIDATION SARGASSUM LEARNING CHECK
======================================================================

PURPOSE
-------
Independently verify whether the Step 86 MARIDA segmentation model
actually learned Sargassum from REAL MARIDA TRAIN/VALIDATION data.

IMPORTANT
---------
Step 87 DOES NOT RETRAIN the model.

It loads the already-trained Step 86 model and performs an
independent TRAIN/VALIDATION learning check.

SCIENTIFIC SAFETY
-----------------
    REAL MARIDA DATA ONLY
    OFFICIAL TRAIN SPLIT ONLY
    OFFICIAL VALIDATION SPLIT ONLY
    TEST SPLIT COUNT CHECK ONLY
    TEST IMAGE MEMBERS NEVER READ
    TEST MASK MEMBERS NEVER READ
    TEST NEVER PREDICTED
    NO SYNTHETIC VALUES
    NO IMPUTATION
    NO INTERPOLATION
    NO SPATIAL AVERAGING
    NO TEMPORAL INTERPOLATION
    NO MARIDA MODIFICATION
    NON-FINITE REAL PATCHES REJECTED
    NON-INTEGER REAL MASK CLASSES REJECTED

IMPORTANT CORRECTION
--------------------
Step 87 validates TRAIN/VALIDATION patches BEFORE calculating
normalization statistics.

Therefore a real MARIDA patch containing NaN/Inf values is
REJECTED rather than causing normalization to fail.

Normalization statistics are calculated ONLY from valid TRAIN
patches.

MODEL
-----
Input:
    256 x 256 x 11

Output:
    256 x 256 x 16

Sargassum:
    Class 2 = Dense Sargassum
    Class 3 = Sparse Sargassum

Combined:
    Class 2 OR Class 3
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


STEP86_MODEL_PATH = (
    BASE_DIR
    / "processed_data"
    / "step86_marida"
    / "step86_marida_corrected_segmentation_model.keras"
)


OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "step87_marida"
)


SUMMARY_PATH = (
    OUTPUT_DIR
    / "step87_learning_check_summary.json"
)


AUDIT_PATH = (
    OUTPUT_DIR
    / "step87_learning_check_audit.json"
)


REJECTION_PATH = (
    OUTPUT_DIR
    / "step87_rejected_patches.csv"
)


RESULTS_PATH = (
    OUTPUT_DIR
    / "step87_patch_results.csv"
)


CLASS_DISTRIBUTION_PATH = (
    OUTPUT_DIR
    / "step87_class_distribution.csv"
)


# ======================================================================
# CONFIGURATION
# ======================================================================

IMAGE_HEIGHT = 256
IMAGE_WIDTH = 256

INPUT_CHANNELS = 11

NUM_CLASSES = 16

DENSE_SARGASSUM_CLASS = 2

SPARSE_SARGASSUM_CLASS = 3

SEED = 87

MAX_REJECTED_TRAIN_FRACTION = 0.10

MAX_REJECTED_VALIDATION_FRACTION = 0.10

EPS = 1e-7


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


# ----------------------------------------------------------------------
# SHA256
# ----------------------------------------------------------------------

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):

            h.update(chunk)

    return h.hexdigest()


# ----------------------------------------------------------------------
# SAFE DIVISION
# ----------------------------------------------------------------------

def safe_divide(a, b):

    a = float(a)

    b = float(b)

    if b == 0.0:

        return 0.0

    return float(a / b)


# ======================================================================
# IMAGE DECODER
# ======================================================================

def decode_image_from_zip(
    zf,
    member_name,
):

    member_name = str(member_name)

    if member_name not in zf.namelist():

        raise FileNotFoundError(
            f"Image member missing: {member_name}"
        )


    raw_bytes = zf.read(member_name)

    lower = member_name.lower()


    # ------------------------------------------------------------------
    # TIFF
    # ------------------------------------------------------------------

    if lower.endswith(
        (
            ".tif",
            ".tiff",
        )
    ):

        with tifffile.TiffFile(
            io.BytesIO(raw_bytes)
        ) as tif:

            if len(tif.pages) < 1:

                raise ValueError(
                    f"No TIFF pages: {member_name}"
                )

            image = tif.pages[0].asarray()


    # ------------------------------------------------------------------
    # NPY
    # ------------------------------------------------------------------

    elif lower.endswith(".npy"):

        image = np.load(
            io.BytesIO(raw_bytes),
            allow_pickle=False,
        )


    # ------------------------------------------------------------------
    # NPZ
    # ------------------------------------------------------------------

    elif lower.endswith(".npz"):

        with np.load(
            io.BytesIO(raw_bytes),
            allow_pickle=False,
        ) as data:

            if not data.files:

                raise ValueError(
                    f"Empty NPZ: {member_name}"
                )

            image = data[data.files[0]]


    else:

        raise ValueError(
            f"Unsupported image member type: "
            f"{member_name}"
        )


    image = np.asarray(image)


    # ------------------------------------------------------------------
    # DIMENSION CHECK
    # ------------------------------------------------------------------

    if image.ndim != 3:

        raise ValueError(
            f"Expected 3-D image, "
            f"got {image.shape}: "
            f"{member_name}"
        )


    # ------------------------------------------------------------------
    # CHANNEL-FIRST -> CHANNEL-LAST
    # ------------------------------------------------------------------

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


    # ------------------------------------------------------------------
    # FLOAT32
    # ------------------------------------------------------------------

    image = image.astype(
        np.float32,
        copy=False,
    )


    # ------------------------------------------------------------------
    # FINITE CHECK
    #
    # IMPORTANT:
    # No NaN/Inf repair.
    # ------------------------------------------------------------------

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

    member_name = str(member_name)

    if member_name not in zf.namelist():

        raise FileNotFoundError(
            f"Mask member missing: {member_name}"
        )


    raw_bytes = zf.read(member_name)


    # ------------------------------------------------------------------
    # MARIDA MASK IS TIFF
    # ------------------------------------------------------------------

    with tifffile.TiffFile(
        io.BytesIO(raw_bytes)
    ) as tif:

        if len(tif.pages) < 1:

            raise ValueError(
                f"No TIFF pages: "
                f"{member_name}"
            )

        mask = tif.pages[0].asarray()


    mask = np.asarray(mask)


    # ------------------------------------------------------------------
    # DIMENSION CHECK
    # ------------------------------------------------------------------

    if mask.ndim != 2:

        raise ValueError(
            f"Expected 2-D mask, "
            f"got {mask.shape}: "
            f"{member_name}"
        )


    # ------------------------------------------------------------------
    # SIZE CHECK
    # ------------------------------------------------------------------

    if mask.shape != (
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
    ):

        raise ValueError(
            f"Unexpected mask shape "
            f"{mask.shape}: "
            f"{member_name}"
        )


    # ------------------------------------------------------------------
    # FINITE CHECK
    # ------------------------------------------------------------------

    if not np.all(
        np.isfinite(mask)
    ):

        raise ValueError(
            "NON_FINITE_REAL_MASK_VALUES: "
            f"{member_name}"
        )


    # ------------------------------------------------------------------
    # CRITICAL CORRECTION:
    #
    # Verify that mask values are actually integers BEFORE
    # converting them to int32.
    #
    # This prevents values such as:
    #
    #     2.5
    #
    # from silently becoming:
    #
    #     2
    #
    # ------------------------------------------------------------------

    rounded_mask = np.rint(mask)


    if not np.all(
        mask == rounded_mask
    ):

        raise ValueError(
            "NON_INTEGER_REAL_MASK_CLASSES: "
            f"{member_name}"
        )


    # ------------------------------------------------------------------
    # SAFE INTEGER CONVERSION
    # ------------------------------------------------------------------

    mask = rounded_mask.astype(
        np.int32,
        copy=False,
    )


    # ------------------------------------------------------------------
    # CLASS RANGE CHECK
    # ------------------------------------------------------------------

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
            f"Unexpected class IDs "
            f"{invalid.tolist()}: "
            f"{member_name}"
        )


    return mask


# ======================================================================
# SPLIT VALIDATION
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

        total = len(dataframe)


        for i, (_, row) in enumerate(
            dataframe.iterrows(),
            start=1,
        ):

            try:

                # ------------------------------------------------------
                # REAL IMAGE
                # ------------------------------------------------------

                image = decode_image_from_zip(
                    zf,
                    row["image_member"],
                )


                # ------------------------------------------------------
                # REAL MASK
                # ------------------------------------------------------

                mask = decode_mask_from_zip(
                    zf,
                    row["classification_member"],
                )


                # ------------------------------------------------------
                # VALID
                # ------------------------------------------------------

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

                        "image_member":
                            row["image_member"],

                        "classification_member":
                            row[
                                "classification_member"
                            ],

                        "split":
                            split_name,

                        "reason":
                            str(exc),
                    }
                )


            # ----------------------------------------------------------
            # PROGRESS
            # ----------------------------------------------------------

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
        f"{split_name} official : "
        f"{len(dataframe)}"
    )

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
        f"{rejection_fraction:.6f}"
    )


    # ------------------------------------------------------------------
    # SAFETY LIMIT
    # ------------------------------------------------------------------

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
            f"{rejection_fraction:.6f} exceeds "
            f"safety limit {limit:.6f}"
        )


    return (
        pd.DataFrame(valid_rows),
        rejected_rows,
    )


# ======================================================================
# TRAIN-ONLY NORMALIZER
# ======================================================================

class GlobalChannelNormalizer:

    def __init__(self):

        self.minimum = None

        self.maximum = None


    # ------------------------------------------------------------------
    # FIT
    # ------------------------------------------------------------------

    def fit(self, dataframe):

        banner(
            "STEP 87 — TRAIN-ONLY NORMALIZATION"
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

            total = len(dataframe)


            for i, (_, row) in enumerate(
                dataframe.iterrows(),
                start=1,
            ):

                image = decode_image_from_zip(
                    zf,
                    row["image_member"],
                )


                # ------------------------------------------------------
                # CHANNEL-WISE TRAIN STATISTICS
                # ------------------------------------------------------

                for c in range(
                    INPUT_CHANNELS
                ):

                    band = image[:, :, c]


                    minimum[c] = min(
                        minimum[c],
                        float(
                            np.min(band)
                        ),
                    )


                    maximum[c] = max(
                        maximum[c],
                        float(
                            np.max(band)
                        ),
                    )


                del image


                if (
                    i == 1
                    or i % 50 == 0
                    or i == total
                ):

                    print(
                        f"  TRAIN normalization: "
                        f"{i}/{total}"
                    )


        # --------------------------------------------------------------
        # FINAL STATISTICS SAFETY
        # --------------------------------------------------------------

        if not np.all(
            np.isfinite(minimum)
        ):

            raise RuntimeError(
                "TRAIN normalization minimum "
                "contains non-finite values."
            )


        if not np.all(
            np.isfinite(maximum)
        ):

            raise RuntimeError(
                "TRAIN normalization maximum "
                "contains non-finite values."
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


    # ------------------------------------------------------------------
    # TRANSFORM
    # ------------------------------------------------------------------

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
                    (
                        band
                        -
                        lo
                    )
                    /
                    (
                        hi
                        -
                        lo
                    )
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
# PATCH LEARNING CHECK
# ======================================================================

def evaluate_split(
    model,
    dataframe,
    split_name,
    normalizer,
):

    banner(
        f"STEP 87 — "
        f"INDEPENDENT {split_name.upper()} "
        f"LEARNING CHECK"
    )


    records = []


    total_true_sargassum = 0

    total_pred_sargassum = 0

    total_tp = 0

    total_fp = 0

    total_fn = 0


    with zipfile.ZipFile(
        MARIDA_ZIP,
        "r",
    ) as zf:

        total = len(dataframe)


        for i, (_, row) in enumerate(
            dataframe.iterrows(),
            start=1,
        ):

            # ----------------------------------------------------------
            # REAL IMAGE
            # ----------------------------------------------------------

            image = decode_image_from_zip(
                zf,
                row["image_member"],
            )


            # ----------------------------------------------------------
            # REAL MASK
            # ----------------------------------------------------------

            mask = decode_mask_from_zip(
                zf,
                row["classification_member"],
            )


            # ----------------------------------------------------------
            # TRAIN-FITTED NORMALIZATION
            # ----------------------------------------------------------

            image = normalizer.transform(
                image
            )


            # ----------------------------------------------------------
            # MODEL PREDICTION
            #
            # IMPORTANT:
            # This is inference only.
            # No training.
            # ----------------------------------------------------------

            prediction = model.predict(
                image[None, ...],
                verbose=0,
            )


            # ----------------------------------------------------------
            # PREDICTED CLASS
            # ----------------------------------------------------------

            predicted_mask = np.argmax(
                prediction[0],
                axis=-1,
            ).astype(
                np.int32
            )


            # ----------------------------------------------------------
            # TRUE SARGASSUM
            #
            # Class 2 OR Class 3
            # ----------------------------------------------------------

            true_sargassum = (
                (
                    mask
                    ==
                    DENSE_SARGASSUM_CLASS
                )
                |
                (
                    mask
                    ==
                    SPARSE_SARGASSUM_CLASS
                )
            )


            # ----------------------------------------------------------
            # PREDICTED SARGASSUM
            # ----------------------------------------------------------

            predicted_sargassum = (
                (
                    predicted_mask
                    ==
                    DENSE_SARGASSUM_CLASS
                )
                |
                (
                    predicted_mask
                    ==
                    SPARSE_SARGASSUM_CLASS
                )
            )


            # ----------------------------------------------------------
            # CONFUSION COUNTS
            # ----------------------------------------------------------

            tp = int(
                np.sum(
                    true_sargassum
                    &
                    predicted_sargassum
                )
            )


            fp = int(
                np.sum(
                    (
                        ~true_sargassum
                    )
                    &
                    predicted_sargassum
                )
            )


            fn = int(
                np.sum(
                    true_sargassum
                    &
                    (
                        ~predicted_sargassum
                    )
                )
            )


            # ----------------------------------------------------------
            # PIXEL COUNTS
            # ----------------------------------------------------------

            true_count = int(
                np.sum(
                    true_sargassum
                )
            )


            predicted_count = int(
                np.sum(
                    predicted_sargassum
                )
            )


            # ----------------------------------------------------------
            # ACCUMULATE
            # ----------------------------------------------------------

            total_true_sargassum += (
                true_count
            )


            total_pred_sargassum += (
                predicted_count
            )


            total_tp += tp

            total_fp += fp

            total_fn += fn


            # ----------------------------------------------------------
            # PATCH-LEVEL RESULT
            # ----------------------------------------------------------

            records.append(
                {
                    "split":
                        split_name,

                    "patch_id":
                        row["patch_id"],

                    "true_sargassum_pixels":
                        true_count,

                    "predicted_sargassum_pixels":
                        predicted_count,

                    "tp":
                        tp,

                    "fp":
                        fp,

                    "fn":
                        fn,
                }
            )


            # ----------------------------------------------------------
            # CLEANUP
            # ----------------------------------------------------------

            del image

            del mask

            del prediction

            del predicted_mask

            del true_sargassum

            del predicted_sargassum


            # ----------------------------------------------------------
            # PROGRESS
            # ----------------------------------------------------------

            if (
                i == 1
                or i % 25 == 0
                or i == total
            ):

                print(
                    f"  {split_name}: "
                    f"{i}/{total}"
                )


            gc.collect()


    # ==================================================================
    # METRICS
    # ==================================================================

    precision = safe_divide(
        total_tp,
        total_tp + total_fp,
    )


    recall = safe_divide(
        total_tp,
        total_tp + total_fn,
    )


    f1 = safe_divide(
        2.0
        *
        precision
        *
        recall,
        precision
        +
        recall,
    )


    iou = safe_divide(
        total_tp,
        total_tp
        +
        total_fp
        +
        total_fn,
    )


    # ==================================================================
    # OUTPUT
    # ==================================================================

    print()

    print(
        f"{split_name} TRUE Sargassum pixels : "
        f"{total_true_sargassum:,}"
    )


    print(
        f"{split_name} PREDICTED Sargassum pixels : "
        f"{total_pred_sargassum:,}"
    )


    print(
        f"{split_name} TP : "
        f"{total_tp:,}"
    )


    print(
        f"{split_name} FP : "
        f"{total_fp:,}"
    )


    print(
        f"{split_name} FN : "
        f"{total_fn:,}"
    )


    print(
        f"{split_name} Precision : "
        f"{precision:.6f}"
    )


    print(
        f"{split_name} Recall    : "
        f"{recall:.6f}"
    )


    print(
        f"{split_name} F1        : "
        f"{f1:.6f}"
    )


    print(
        f"{split_name} IoU       : "
        f"{iou:.6f}"
    )


    # ==================================================================
    # ALL-ZERO PREDICTION DETECTION
    # ==================================================================

    if (
        total_pred_sargassum
        ==
        0
    ):

        zero_prediction = True

    else:

        zero_prediction = False


    print()

    print(
        f"{split_name} "
        f"ZERO SARGASSUM PREDICTION : "
        f"{zero_prediction}"
    )


    return {

        "split":
            split_name,

        "patch_count":
            int(
                len(dataframe)
            ),

        "true_sargassum_pixels":
            int(
                total_true_sargassum
            ),

        "predicted_sargassum_pixels":
            int(
                total_pred_sargassum
            ),

        "tp":
            int(
                total_tp
            ),

        "fp":
            int(
                total_fp
            ),

        "fn":
            int(
                total_fn
            ),

        "precision":
            precision,

        "recall":
            recall,

        "f1":
            f1,

        "iou":
            iou,

        "zero_sargassum_prediction":
            zero_prediction,

        "patch_results":
            records,
    }


# ======================================================================
# STEP 87 START
# ======================================================================

banner(
    "SARGAWATCH STEP 87"
)


print(
    "INDEPENDENT TRAIN/VALIDATION "
    "SARGASSUM LEARNING CHECK"
)


# ======================================================================
# CHECK INPUTS
# ======================================================================

banner(
    "CHECKING STEP 87 INPUTS"
)


# ----------------------------------------------------------------------
# MANIFEST
# ----------------------------------------------------------------------

if not MANIFEST_PATH.exists():

    raise FileNotFoundError(
        f"Missing manifest:\n"
        f"{MANIFEST_PATH}"
    )


print(
    "PASS: Manifest found:"
)

print(
    MANIFEST_PATH
)


# ----------------------------------------------------------------------
# MARIDA
# ----------------------------------------------------------------------

if not MARIDA_ZIP.exists():

    raise FileNotFoundError(
        f"Missing MARIDA archive:\n"
        f"{MARIDA_ZIP}"
    )


print(
    "PASS: MARIDA archive found:"
)

print(
    MARIDA_ZIP
)


# ----------------------------------------------------------------------
# STEP 86 MODEL
# ----------------------------------------------------------------------

if not STEP86_MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Missing Step 86 model:\n"
        f"{STEP86_MODEL_PATH}"
    )


print(
    "PASS: Step 86 model found:"
)

print(
    STEP86_MODEL_PATH
)


# ----------------------------------------------------------------------
# OUTPUT DIRECTORY
# ----------------------------------------------------------------------

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ======================================================================
# LOAD MANIFEST
# ======================================================================

banner(
    "LOADING STEP 70 MANIFEST"
)


manifest = pd.read_csv(
    MANIFEST_PATH
)


required_columns = [

    "patch_id",

    "image_member",

    "classification_member",
]


missing_columns = [

    c

    for c in required_columns

    if c not in manifest.columns

]


if missing_columns:

    raise RuntimeError(
        f"Manifest missing columns: "
        f"{missing_columns}"
    )


print(
    "PASS: Required manifest columns found."
)


# ======================================================================
# NORMALIZE SPLIT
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
# OFFICIAL SPLITS
# ======================================================================

train_df = manifest[
    manifest["split"]
    ==
    "train"
].copy()


validation_df = manifest[
    manifest["split"]
    ==
    "validation"
].copy()


test_df = manifest[
    manifest["split"]
    ==
    "test"
].copy()


banner(
    "OFFICIAL SPLIT VERIFICATION"
)


print(
    f"Official TRAIN       : "
    f"{len(train_df)}"
)


print(
    f"Official VALIDATION  : "
    f"{len(validation_df)}"
)


print(
    f"Official TEST        : "
    f"{len(test_df)}"
)


# ======================================================================
# OFFICIAL COUNTS
# ======================================================================

if len(train_df) != 694:

    raise RuntimeError(
        f"Expected TRAIN=694, "
        f"found {len(train_df)}"
    )


if len(validation_df) != 328:

    raise RuntimeError(
        f"Expected VALIDATION=328, "
        f"found {len(validation_df)}"
    )


if len(test_df) != 359:

    raise RuntimeError(
        f"Expected TEST=359, "
        f"found {len(test_df)}"
    )


print(
    "PASS: Official split counts are correct."
)


# ======================================================================
# SPLIT ID DISJOINTNESS
# ======================================================================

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


if train_ids & validation_ids:

    raise RuntimeError(
        "TRAIN and VALIDATION patch IDs overlap."
    )


if train_ids & test_ids:

    raise RuntimeError(
        "TRAIN and TEST patch IDs overlap."
    )


if validation_ids & test_ids:

    raise RuntimeError(
        "VALIDATION and TEST patch IDs overlap."
    )


print(
    "PASS: TRAIN / VALIDATION / TEST "
    "patch IDs are disjoint."
)


# ======================================================================
# TEST SAFETY
# ======================================================================

banner(
    "TEST SAFETY"
)


print(
    "TEST dataframe exists only "
    "for official COUNT CHECK."
)


print(
    "TEST IMAGE MEMBERS WILL NOT BE READ."
)


print(
    "TEST MASK MEMBERS WILL NOT BE READ."
)


print(
    "TEST WILL NOT BE PREDICTED."
)


print(
    "TEST WILL NOT BE USED FOR METRICS."
)


# ======================================================================
# LOAD STEP 86 MODEL
# ======================================================================

banner(
    "LOADING STEP 86 MODEL"
)


print(
    "Loading model with compile=False."
)


print(
    "No retraining will occur."
)


model = keras.models.load_model(
    STEP86_MODEL_PATH,
    compile=False,
)


print(
    "PASS: Step 86 model loaded."
)


# ======================================================================
# MODEL INFORMATION
# ======================================================================

print()

print(
    "MODEL"
)


print(
    f"  Input shape  : "
    f"{model.input_shape}"
)


print(
    f"  Output shape : "
    f"{model.output_shape}"
)


print(
    f"  Parameters   : "
    f"{model.count_params():,}"
)


expected_input = (
    None,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    INPUT_CHANNELS,
)


expected_output = (
    None,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NUM_CLASSES,
)


if model.input_shape != expected_input:

    raise RuntimeError(
        f"Unexpected model input shape: "
        f"{model.input_shape}"
    )


if model.output_shape != expected_output:

    raise RuntimeError(
        f"Unexpected model output shape: "
        f"{model.output_shape}"
    )


print(
    "PASS: Model architecture shape is correct."
)


# ======================================================================
# VALIDATE REAL PATCHES BEFORE NORMALIZATION
# ======================================================================

banner(
    "STEP 87 — REAL PATCH VALIDATION "
    "BEFORE NORMALIZATION"
)


print(
    "IMPORTANT:"
)


print(
    "Non-finite real patches are REJECTED."
)


print(
    "Non-integer real mask classes are REJECTED."
)


print(
    "No invalid real data is repaired."
)


print(
    "No imputation."
)


print(
    "No interpolation."
)


print(
    "No replacement."
)


# ----------------------------------------------------------------------
# TRAIN VALIDATION
# ----------------------------------------------------------------------

(
    train_working_df,
    train_rejected_rows,
) = validate_split(
    train_df,
    "TRAIN",
)


# ----------------------------------------------------------------------
# VALIDATION VALIDATION
# ----------------------------------------------------------------------

(
    validation_working_df,
    validation_rejected_rows,
) = validate_split(
    validation_df,
    "VALIDATION",
)


# ======================================================================
# SAVE REJECTIONS
# ======================================================================

all_rejections = (
    train_rejected_rows
    +
    validation_rejected_rows
)


if all_rejections:

    pd.DataFrame(
        all_rejections
    ).to_csv(
        REJECTION_PATH,
        index=False,
    )


    print()

    print(
        "Rejected patch report saved:"
    )

    print(
        REJECTION_PATH
    )


else:

    print()

    print(
        "PASS: No TRAIN/VALIDATION patches rejected."
    )


# ======================================================================
# VALID WORKING DATA CHECK
# ======================================================================

if len(train_working_df) == 0:

    raise RuntimeError(
        "No valid TRAIN patches remain "
        "after scientific validation."
    )


if len(validation_working_df) == 0:

    raise RuntimeError(
        "No valid VALIDATION patches remain "
        "after scientific validation."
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
# CLASS DISTRIBUTION
# ======================================================================

banner(
    "REAL MARIDA TRAIN SARGASSUM "
    "CLASS CHECK"
)


class_counts = np.zeros(
    NUM_CLASSES,
    dtype=np.int64,
)


with zipfile.ZipFile(
    MARIDA_ZIP,
    "r",
) as zf:

    total = len(
        train_working_df
    )


    for i, (_, row) in enumerate(
        train_working_df.iterrows(),
        start=1,
    ):

        mask = decode_mask_from_zip(
            zf,
            row["classification_member"],
        )


        values, counts = np.unique(
            mask,
            return_counts=True,
        )


        for value, count in zip(
            values,
            counts,
        ):

            class_counts[
                int(value)
            ] += int(count)


        del mask


        if (
            i == 1
            or i % 50 == 0
            or i == total
        ):

            print(
                f"  Class distribution: "
                f"{i}/{total}"
            )


# ======================================================================
# CLASS DISTRIBUTION TABLE
# ======================================================================

class_distribution_df = pd.DataFrame(
    {
        "class_id":
            np.arange(NUM_CLASSES),

        "train_pixel_count":
            class_counts,
    }
)


class_distribution_df.to_csv(
    CLASS_DISTRIBUTION_PATH,
    index=False,
)


print()

print(
    class_distribution_df.to_string(
        index=False
    )
)


# ======================================================================
# SARGASSUM CLASS COUNTS
# ======================================================================

train_dense_pixels = int(
    class_counts[
        DENSE_SARGASSUM_CLASS
    ]
)


train_sparse_pixels = int(
    class_counts[
        SPARSE_SARGASSUM_CLASS
    ]
)


train_sargassum_pixels = (
    train_dense_pixels
    +
    train_sparse_pixels
)


print()

print(
    f"TRAIN Dense Sargassum pixels : "
    f"{train_dense_pixels:,}"
)


print(
    f"TRAIN Sparse Sargassum pixels : "
    f"{train_sparse_pixels:,}"
)


print(
    f"TRAIN Combined Sargassum pixels : "
    f"{train_sargassum_pixels:,}"
)


if train_sargassum_pixels <= 0:

    raise RuntimeError(
        "No real Sargassum pixels exist "
        "in valid TRAIN patches."
    )


# ======================================================================
# INDEPENDENT TRAIN CHECK
# ======================================================================

train_result = evaluate_split(
    model,
    train_working_df,
    "TRAIN",
    normalizer,
)


# ======================================================================
# INDEPENDENT VALIDATION CHECK
# ======================================================================

validation_result = evaluate_split(
    model,
    validation_working_df,
    "VALIDATION",
    normalizer,
)


# ======================================================================
# SAVE PATCH RESULTS
# ======================================================================

patch_results = (
    train_result["patch_results"]
    +
    validation_result["patch_results"]
)


pd.DataFrame(
    patch_results
).to_csv(
    RESULTS_PATH,
    index=False,
)


print()

print(
    "Patch-level learning results saved:"
)

print(
    RESULTS_PATH
)


# ======================================================================
# LEARNING INTERPRETATION
# ======================================================================

banner(
    "STEP 87 — LEARNING INTERPRETATION"
)


train_f1 = float(
    train_result["f1"]
)


validation_f1 = float(
    validation_result["f1"]
)


train_iou = float(
    train_result["iou"]
)


validation_iou = float(
    validation_result["iou"]
)


train_precision = float(
    train_result["precision"]
)


validation_precision = float(
    validation_result["precision"]
)


train_recall = float(
    train_result["recall"]
)


validation_recall = float(
    validation_result["recall"]
)


print(
    f"TRAIN F1       : "
    f"{train_f1:.6f}"
)


print(
    f"VALIDATION F1  : "
    f"{validation_f1:.6f}"
)


print(
    f"TRAIN IoU      : "
    f"{train_iou:.6f}"
)


print(
    f"VALIDATION IoU : "
    f"{validation_iou:.6f}"
)


print(
    f"TRAIN Precision       : "
    f"{train_precision:.6f}"
)


print(
    f"VALIDATION Precision  : "
    f"{validation_precision:.6f}"
)


print(
    f"TRAIN Recall       : "
    f"{train_recall:.6f}"
)


print(
    f"VALIDATION Recall  : "
    f"{validation_recall:.6f}"
)


# ======================================================================
# LEARNING SIGNAL INTERPRETATION
# ======================================================================

validation_true_pixels = int(
    validation_result[
        "true_sargassum_pixels"
    ]
)


validation_predicted_pixels = int(
    validation_result[
        "predicted_sargassum_pixels"
    ]
)


validation_tp = int(
    validation_result[
        "tp"
    ]
)


# ----------------------------------------------------------------------
# CASE 1:
# No real Sargassum exists in validation
# ----------------------------------------------------------------------

if validation_true_pixels == 0:

    learning_signal = (
        "VALIDATION_HAS_NO_REAL_SARGASSUM_PIXELS"
    )

    scientific_interpretation = (
        "Validation learning cannot be assessed "
        "for Sargassum because the valid validation "
        "patches contain no real Sargassum pixels."
    )


# ----------------------------------------------------------------------
# CASE 2:
# Real Sargassum exists but model predicts none
# ----------------------------------------------------------------------

elif validation_predicted_pixels == 0:

    learning_signal = (
        "NO_POSITIVE_VALIDATION_SARGASSUM_SIGNAL"
    )

    scientific_interpretation = (
        "Real validation Sargassum pixels exist, "
        "but the Step 86 model predicted zero "
        "Sargassum pixels. The model therefore "
        "does not demonstrate Sargassum detection "
        "on the independent validation data."
    )


# ----------------------------------------------------------------------
# CASE 3:
# Predictions exist but no true positives
# ----------------------------------------------------------------------

elif validation_tp == 0:

    learning_signal = (
        "NO_CORRECT_VALIDATION_SARGASSUM_DETECTION"
    )

    scientific_interpretation = (
        "The model produced Sargassum predictions "
        "on validation data, but none overlapped "
        "real Sargassum pixels."
    )


# ----------------------------------------------------------------------
# CASE 4:
# Positive overlap exists
# ----------------------------------------------------------------------

else:

    learning_signal = (
        "VALIDATION_SARGASSUM_PREDICTION_SIGNAL_DETECTED"
    )

    scientific_interpretation = (
        "The model produced at least one "
        "correct Sargassum prediction on "
        "independent validation data. This "
        "constitutes a positive prediction signal, "
        "but the measured F1/IoU must be considered "
        "before claiming scientifically adequate "
        "learning."
    )


print()

print(
    f"LEARNING SIGNAL : "
    f"{learning_signal}"
)


print()

print(
    "SCIENTIFIC INTERPRETATION:"
)


print(
    scientific_interpretation
)


# ======================================================================
# STRONG ZERO-PREDICTION WARNING
# ======================================================================

if (
    train_result[
        "zero_sargassum_prediction"
    ]
    and
    validation_result[
        "zero_sargassum_prediction"
    ]
):

    model_behavior = (
        "ALL_ZERO_SARGASSUM_PREDICTION_BEHAVIOR"
    )

else:

    model_behavior = (
        "NONZERO_SARGASSUM_PREDICTION_BEHAVIOR"
    )


print()

print(
    f"MODEL SARGASSUM BEHAVIOR : "
    f"{model_behavior}"
)


# ======================================================================
# FINAL SCIENTIFIC STATUS
# ======================================================================

if (
    validation_true_pixels > 0
    and
    validation_f1 > 0.0
):

    scientific_validation_status = (
        "POSITIVE_VALIDATION_SIGNAL_DETECTED"
    )

else:

    scientific_validation_status = (
        "SARGASSUM_LEARNING_NOT_DEMONSTRATED"
    )


print()

print(
    f"SCIENTIFIC VALIDATION STATUS : "
    f"{scientific_validation_status}"
)


# ======================================================================
# MODEL HASH
# ======================================================================

model_sha256 = sha256_file(
    STEP86_MODEL_PATH
)


# ======================================================================
# AUDIT
# ======================================================================

audit = {

    "step":
        87,

    "status":
        "COMPLETED",

    "scientific_safety_mode":
        True,

    "step86_model_retrained":
        False,

    "step86_model_modified":
        False,

    "synthetic_values_created":
        False,

    "imputation_used":
        False,

    "interpolation_used":
        False,

    "spatial_averaging_used":
        False,

    "temporal_interpolation_used":
        False,

    "marida_modified":
        False,

    "test_data_loaded":
        False,

    "test_data_used":
        False,

    "test_data_decoded":
        False,

    "test_data_predicted":
        False,

    "test_data_used_for_metrics":
        False,

    "nonfinite_real_patches_rejected":
        True,

    "noninteger_real_mask_classes_rejected":
        True,

    "official_train_count":
        int(
            len(train_df)
        ),

    "official_validation_count":
        int(
            len(validation_df)
        ),

    "official_test_count":
        int(
            len(test_df)
        ),

    "train_valid_count":
        int(
            len(train_working_df)
        ),

    "train_rejected_count":
        int(
            len(train_rejected_rows)
        ),

    "validation_valid_count":
        int(
            len(validation_working_df)
        ),

    "validation_rejected_count":
        int(
            len(validation_rejected_rows)
        ),

    "normalization_source":
        "VALID_REAL_TRAIN_PATCHES_ONLY",

    "input_shape":
        [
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

    "train_true_sargassum_pixels":
        int(
            train_result[
                "true_sargassum_pixels"
            ]
        ),

    "train_predicted_sargassum_pixels":
        int(
            train_result[
                "predicted_sargassum_pixels"
            ]
        ),

    "train_tp":
        int(
            train_result[
                "tp"
            ]
        ),

    "train_fp":
        int(
            train_result[
                "fp"
            ]
        ),

    "train_fn":
        int(
            train_result[
                "fn"
            ]
        ),

    "train_precision":
        train_precision,

    "train_recall":
        train_recall,

    "train_f1":
        train_f1,

    "train_iou":
        train_iou,

    "train_zero_sargassum_prediction":
        bool(
            train_result[
                "zero_sargassum_prediction"
            ]
        ),

    "validation_true_sargassum_pixels":
        int(
            validation_result[
                "true_sargassum_pixels"
            ]
        ),

    "validation_predicted_sargassum_pixels":
        int(
            validation_result[
                "predicted_sargassum_pixels"
            ]
        ),

    "validation_tp":
        int(
            validation_result[
                "tp"
            ]
        ),

    "validation_fp":
        int(
            validation_result[
                "fp"
            ]
        ),

    "validation_fn":
        int(
            validation_result[
                "fn"
            ]
        ),

    "validation_precision":
        validation_precision,

    "validation_recall":
        validation_recall,

    "validation_f1":
        validation_f1,

    "validation_iou":
        validation_iou,

    "validation_zero_sargassum_prediction":
        bool(
            validation_result[
                "zero_sargassum_prediction"
            ]
        ),

    "learning_signal":
        learning_signal,

    "scientific_validation_status":
        scientific_validation_status,

    "scientific_interpretation":
        scientific_interpretation,

    "model_sargassum_behavior":
        model_behavior,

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
# SUMMARY
# ======================================================================

summary = {

    "step":
        87,

    "status":
        "COMPLETED",

    "scientific_validation_status":
        scientific_validation_status,

    "retraining":
        False,

    "official_train":
        int(
            len(train_df)
        ),

    "official_validation":
        int(
            len(validation_df)
        ),

    "official_test":
        int(
            len(test_df)
        ),

    "official_test_used":
        0,

    "train_valid":
        int(
            len(train_working_df)
        ),

    "train_rejected":
        int(
            len(train_rejected_rows)
        ),

    "validation_valid":
        int(
            len(validation_working_df)
        ),

    "validation_rejected":
        int(
            len(validation_rejected_rows)
        ),

    "train_f1":
        train_f1,

    "train_iou":
        train_iou,

    "train_precision":
        train_precision,

    "train_recall":
        train_recall,

    "validation_f1":
        validation_f1,

    "validation_iou":
        validation_iou,

    "validation_precision":
        validation_precision,

    "validation_recall":
        validation_recall,

    "train_true_sargassum_pixels":
        int(
            train_result[
                "true_sargassum_pixels"
            ]
        ),

    "validation_true_sargassum_pixels":
        int(
            validation_result[
                "true_sargassum_pixels"
            ]
        ),

    "train_predicted_sargassum_pixels":
        int(
            train_result[
                "predicted_sargassum_pixels"
            ]
        ),

    "validation_predicted_sargassum_pixels":
        int(
            validation_result[
                "predicted_sargassum_pixels"
            ]
        ),

    "train_tp":
        int(
            train_result[
                "tp"
            ]
        ),

    "validation_tp":
        int(
            validation_result[
                "tp"
            ]
        ),

    "train_fp":
        int(
            train_result[
                "fp"
            ]
        ),

    "validation_fp":
        int(
            validation_result[
                "fp"
            ]
        ),

    "train_fn":
        int(
            train_result[
                "fn"
            ]
        ),

    "validation_fn":
        int(
            validation_result[
                "fn"
            ]
        ),

    "train_zero_sargassum_prediction":
        bool(
            train_result[
                "zero_sargassum_prediction"
            ]
        ),

    "validation_zero_sargassum_prediction":
        bool(
            validation_result[
                "zero_sargassum_prediction"
            ]
        ),

    "learning_signal":
        learning_signal,

    "scientific_interpretation":
        scientific_interpretation,

    "model_sargassum_behavior":
        model_behavior,

    "model_sha256":
        model_sha256,

    "outputs":
        {

            "summary":
                str(
                    SUMMARY_PATH
                ),

            "audit":
                str(
                    AUDIT_PATH
                ),

            "rejected_patches":
                str(
                    REJECTION_PATH
                ),

            "patch_results":
                str(
                    RESULTS_PATH
                ),

            "class_distribution":
                str(
                    CLASS_DISTRIBUTION_PATH
                ),
        },

    "next_step":
        (
            "Do NOT retrain or modify the model "
            "until Step 87 results are reviewed."
        ),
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
    "STEP 87 COMPLETED"
)


print()

print(
    "STATUS"
)

print(
    "  COMPLETED"
)


# ======================================================================
# OFFICIAL SPLITS
# ======================================================================

print()

print(
    "OFFICIAL SPLITS"
)


print(
    f"  TRAIN       : "
    f"{len(train_df)}"
)


print(
    f"  VALIDATION  : "
    f"{len(validation_df)}"
)


print(
    f"  TEST        : "
    f"{len(test_df)}"
)


print(
    "  TEST USED   : 0"
)


# ======================================================================
# VALID REAL DATA
# ======================================================================

print()

print(
    "VALID REAL DATA"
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


# ======================================================================
# SARGASSUM LEARNING CHECK
# ======================================================================

print()

print(
    "INDEPENDENT LEARNING CHECK"
)


print(
    f"  TRAIN F1       : "
    f"{train_f1:.6f}"
)


print(
    f"  VALIDATION F1  : "
    f"{validation_f1:.6f}"
)


print(
    f"  TRAIN IoU      : "
    f"{train_iou:.6f}"
)


print(
    f"  VALIDATION IoU : "
    f"{validation_iou:.6f}"
)


print(
    f"  TRAIN Precision : "
    f"{train_precision:.6f}"
)


print(
    f"  VALIDATION Precision : "
    f"{validation_precision:.6f}"
)


print(
    f"  TRAIN Recall : "
    f"{train_recall:.6f}"
)


print(
    f"  VALIDATION Recall : "
    f"{validation_recall:.6f}"
)


# ======================================================================
# PIXEL COUNTS
# ======================================================================

print()

print(
    "SARGASSUM PIXEL COUNTS"
)


print(
    f"  TRAIN TRUE       : "
    f"{train_result['true_sargassum_pixels']:,}"
)


print(
    f"  TRAIN PREDICTED  : "
    f"{train_result['predicted_sargassum_pixels']:,}"
)


print(
    f"  VALIDATION TRUE  : "
    f"{validation_result['true_sargassum_pixels']:,}"
)


print(
    f"  VALIDATION PREDICTED : "
    f"{validation_result['predicted_sargassum_pixels']:,}"
)


# ======================================================================
# CONFUSION COUNTS
# ======================================================================

print()

print(
    "CONFUSION COUNTS"
)


print(
    f"  TRAIN TP : "
    f"{train_result['tp']:,}"
)


print(
    f"  TRAIN FP : "
    f"{train_result['fp']:,}"
)


print(
    f"  TRAIN FN : "
    f"{train_result['fn']:,}"
)


print(
    f"  VALIDATION TP : "
    f"{validation_result['tp']:,}"
)


print(
    f"  VALIDATION FP : "
    f"{validation_result['fp']:,}"
)


print(
    f"  VALIDATION FN : "
    f"{validation_result['fn']:,}"
)


# ======================================================================
# LEARNING SIGNAL
# ======================================================================

print()

print(
    "LEARNING SIGNAL"
)


print(
    f"  {learning_signal}"
)


print()

print(
    "SCIENTIFIC VALIDATION STATUS"
)


print(
    f"  {scientific_validation_status}"
)


print()

print(
    "MODEL SARGASSUM BEHAVIOR"
)


print(
    f"  {model_behavior}"
)


print()

print(
    "SCIENTIFIC INTERPRETATION"
)


print(
    f"  {scientific_interpretation}"
)


# ======================================================================
# SCIENTIFIC SAFETY
# ======================================================================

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
    "  No TEST decoding."
)


print(
    "  No TEST prediction."
)


print(
    "  No TEST metrics."
)


print(
    "  Non-finite real patches rejected."
)


print(
    "  Non-integer real mask classes rejected."
)


# ======================================================================
# NORMALIZATION
# ======================================================================

print()

print(
    "NORMALIZATION"
)


print(
    "  Source: VALID REAL TRAIN PATCHES ONLY"
)


# ======================================================================
# MODEL
# ======================================================================

print()

print(
    "MODEL"
)


print(
    f"  {STEP86_MODEL_PATH}"
)


# ======================================================================
# HASH
# ======================================================================

print()

print(
    "MODEL SHA256"
)


print(
    f"  {model_sha256}"
)


# ======================================================================
# OUTPUTS
# ======================================================================

print()

print(
    "OUTPUTS"
)


print(
    f"  Summary : "
    f"{SUMMARY_PATH}"
)


print(
    f"  Audit : "
    f"{AUDIT_PATH}"
)


print(
    f"  Rejections : "
    f"{REJECTION_PATH}"
)


print(
    f"  Patch results : "
    f"{RESULTS_PATH}"
)


print(
    f"  Class distribution : "
    f"{CLASS_DISTRIBUTION_PATH}"
)


print()

print("=" * 70)

print(
    "STEP 87 END"
)

print("=" * 70)