
"""
======================================================================
SARGAWATCH STEP 96
TRAINING-SIGNAL DIAGNOSIS
======================================================================

PURPOSE
-------
Diagnose the learning/prediction behavior of the FIXED Step 86 MARIDA
segmentation model using REAL MARIDA TRAIN and VALIDATION data.

IMPORTANT
---------
This script is DIAGNOSTIC ONLY.

It does NOT:
    - retrain the model
    - modify the model
    - modify MARIDA
    - modify labels
    - modify TRAIN data
    - modify VALIDATION data
    - decode TEST images
    - decode TEST masks
    - predict TEST
    - calculate TEST metrics
    - tune a threshold
    - change the Step 87 threshold
    - create synthetic values
    - create synthetic labels
    - impute values
    - interpolate values
    - spatially average values
    - temporally interpolate values

SCIENTIFIC SAFETY
-----------------
    REAL DATA ONLY
    READ-ONLY DIAGNOSTIC
    TRAIN / VALIDATION ONLY
    OFFICIAL TEST COUNT ONLY

MARIDA
------
Official manifest:
    TRAIN       = 694
    VALIDATION  = 328
    TEST        = 359

SARGASSUM CLASSES
-----------------
    Dense Sargassum  = class 2
    Sparse Sargassum = class 3

Combined Sargassum:
    class 2 OR class 3

NORMALIZATION
-------------
TRAIN-only global per-channel min/max normalization.

The normalization statistics are calculated from TRAIN only and are
then applied unchanged to TRAIN and VALIDATION.

STEP 86 MODEL
-------------
Input:
    256 x 256 x 11

Output:
    256 x 256 x 16

Step 96 does NOT use the Step 87 CSV schema.

This is intentional.

======================================================================
"""

# ======================================================================
# IMPORTS
# ======================================================================

import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import gc
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

import tensorflow as tf
from tensorflow import keras


# ======================================================================
# BASE DIRECTORY
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent


# ======================================================================
# INPUT PATHS
# ======================================================================

STEP70_MANIFEST = (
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


STEP86_MODEL = (
    BASE_DIR
    / "processed_data"
    / "step86_marida"
    / "step86_marida_corrected_segmentation_model.keras"
)


# ======================================================================
# OUTPUT DIRECTORY
# ======================================================================

OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "step96_training_signal_diagnosis"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ======================================================================
# OUTPUT FILES
# ======================================================================

SUMMARY_FILE = (
    OUTPUT_DIR
    / "step96_training_signal_diagnosis_summary.json"
)


AUDIT_FILE = (
    OUTPUT_DIR
    / "step96_training_signal_diagnosis_audit.json"
)


PATCH_FILE = (
    OUTPUT_DIR
    / "step96_patch_level_diagnostics.csv"
)


CLASS_FILE = (
    OUTPUT_DIR
    / "step96_class_distribution.csv"
)


PROBABILITY_FILE = (
    OUTPUT_DIR
    / "step96_probability_diagnostics.csv"
)


CHANNEL_FILE = (
    OUTPUT_DIR
    / "step96_train_normalization_statistics.csv"
)


REJECTION_FILE = (
    OUTPUT_DIR
    / "step96_rejected_patches.csv"
)


# ======================================================================
# MARIDA CONFIGURATION
# ======================================================================

HEIGHT = 256
WIDTH = 256
CHANNELS = 11
NUM_CLASSES = 16

DENSE_CLASS = 2
SPARSE_CLASS = 3


# ======================================================================
# EXPECTED OFFICIAL SPLITS
# ======================================================================

EXPECTED_TRAIN = 694
EXPECTED_VALIDATION = 328
EXPECTED_TEST = 359


# ======================================================================
# REPRODUCIBILITY
# ======================================================================

SEED = 96

np.random.seed(SEED)

tf.random.set_seed(SEED)

try:
    tf.keras.utils.set_random_seed(SEED)
except Exception:
    pass


# ======================================================================
# HELPER
# ======================================================================


def print_section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ======================================================================
# SHA256
# ======================================================================


def sha256_file(path):

    digest = hashlib.sha256()

    with open(
        path,
        "rb",
    ) as f:

        while True:

            chunk = f.read(
                1024 * 1024
            )

            if not chunk:
                break

            digest.update(
                chunk
            )

    return digest.hexdigest()


# ======================================================================
# SAFE DIVISION
# ======================================================================


def safe_divide(
    numerator,
    denominator,
):

    numerator = float(
        numerator
    )

    denominator = float(
        denominator
    )

    if denominator == 0:

        return 0.0

    return numerator / denominator


# ======================================================================
# REAL IMAGE DECODER
# ======================================================================


def load_real_image(
    zf,
    member_name,
):

    member_name = str(
        member_name
    )

    if member_name not in zf.namelist():

        raise FileNotFoundError(
            "Image member not found: "
            + member_name
        )


    raw = zf.read(
        member_name
    )


    lower = member_name.lower()


    # --------------------------------------------------------------
    # TIFF
    # --------------------------------------------------------------

    if lower.endswith(
        ".tif"
    ) or lower.endswith(
        ".tiff"
    ):

        with tifffile.TiffFile(
            io.BytesIO(raw)
        ) as tif:

            if len(tif.pages) == 0:

                raise ValueError(
                    "TIFF contains no pages: "
                    + member_name
                )

            image = tif.pages[0].asarray()


    # --------------------------------------------------------------
    # NPY
    # --------------------------------------------------------------

    elif lower.endswith(
        ".npy"
    ):

        image = np.load(
            io.BytesIO(raw),
            allow_pickle=False,
        )


    # --------------------------------------------------------------
    # NPZ
    # --------------------------------------------------------------

    elif lower.endswith(
        ".npz"
    ):

        with np.load(
            io.BytesIO(raw),
            allow_pickle=False,
        ) as data:

            if len(data.files) == 0:

                raise ValueError(
                    "Empty NPZ: "
                    + member_name
                )

            image = data[
                data.files[0]
            ]


    else:

        raise ValueError(
            "Unsupported image format: "
            + member_name
        )


    image = np.asarray(
        image
    )


    # --------------------------------------------------------------
    # EXPECT CHANNEL-LAST
    # --------------------------------------------------------------

    expected_last = (
        HEIGHT,
        WIDTH,
        CHANNELS,
    )

    expected_first = (
        CHANNELS,
        HEIGHT,
        WIDTH,
    )


    if image.shape == expected_last:

        pass


    elif image.shape == expected_first:

        image = np.transpose(
            image,
            (1, 2, 0),
        )


    else:

        raise ValueError(
            "Unexpected image shape "
            + str(image.shape)
            + " for "
            + member_name
        )


    image = image.astype(
        np.float32,
        copy=False,
    )


    # --------------------------------------------------------------
    # REAL DATA FINITE CHECK
    #
    # NO REPAIR
    # --------------------------------------------------------------

    if not np.all(
        np.isfinite(image)
    ):

        raise ValueError(
            "Image contains non-finite "
            "values: "
            + member_name
        )


    return image


# ======================================================================
# REAL MASK DECODER
# ======================================================================


def load_real_mask(
    zf,
    member_name,
):

    member_name = str(
        member_name
    )


    if member_name not in zf.namelist():

        raise FileNotFoundError(
            "Mask member not found: "
            + member_name
        )


    raw = zf.read(
        member_name
    )


    with tifffile.TiffFile(
        io.BytesIO(raw)
    ) as tif:

        if len(tif.pages) == 0:

            raise ValueError(
                "Mask TIFF contains no pages: "
                + member_name
            )

        mask = tif.pages[0].asarray()


    mask = np.asarray(
        mask
    )


    # --------------------------------------------------------------
    # DIMENSION
    # --------------------------------------------------------------

    if mask.ndim != 2:

        raise ValueError(
            "Mask is not 2-D: "
            + str(mask.shape)
        )


    # --------------------------------------------------------------
    # SIZE
    # --------------------------------------------------------------

    if mask.shape != (
        HEIGHT,
        WIDTH,
    ):

        raise ValueError(
            "Unexpected mask shape: "
            + str(mask.shape)
        )


    # --------------------------------------------------------------
    # FINITE
    # --------------------------------------------------------------

    if not np.all(
        np.isfinite(mask)
    ):

        raise ValueError(
            "Mask contains non-finite values: "
            + member_name
        )


    # --------------------------------------------------------------
    # INTEGER CHECK
    # --------------------------------------------------------------

    rounded = np.rint(
        mask
    )


    if not np.all(
        mask == rounded
    ):

        raise ValueError(
            "Mask contains non-integer "
            "class values: "
            + member_name
        )


    mask = rounded.astype(
        np.int32,
        copy=False,
    )


    # --------------------------------------------------------------
    # CLASS RANGE
    # --------------------------------------------------------------

    unique = np.unique(
        mask
    )


    invalid = unique[
        (
            unique < 0
        )
        |
        (
            unique >= NUM_CLASSES
        )
    ]


    if len(invalid) > 0:

        raise ValueError(
            "Mask contains invalid "
            "class IDs "
            + str(
                invalid.tolist()
            )
            + ": "
            + member_name
        )


    return mask


# ======================================================================
# TRAIN-ONLY NORMALIZATION
# ======================================================================


class TrainOnlyNormalizer:

    def __init__(self):

        self.minimum = None
        self.maximum = None


    # ------------------------------------------------------------------
    # FIT
    # ------------------------------------------------------------------

    def fit(
        self,
        train_dataframe,
    ):

        print_section(
            "CALCULATING TRAIN-ONLY NORMALIZATION"
        )


        minimum = np.full(
            CHANNELS,
            np.inf,
            dtype=np.float64,
        )


        maximum = np.full(
            CHANNELS,
            -np.inf,
            dtype=np.float64,
        )


        with zipfile.ZipFile(
            MARIDA_ZIP,
            "r",
        ) as zf:

            total = len(
                train_dataframe
            )


            for index, (
                _,
                row,
            ) in enumerate(
                train_dataframe.iterrows(),
                start=1,
            ):

                image = load_real_image(
                    zf,
                    row[
                        "image_member"
                    ],
                )


                for channel in range(
                    CHANNELS
                ):

                    band = image[
                        :,
                        :,
                        channel,
                    ]


                    minimum[channel] = min(
                        minimum[channel],
                        float(
                            np.min(
                                band
                            )
                        ),
                    )


                    maximum[channel] = max(
                        maximum[channel],
                        float(
                            np.max(
                                band
                            )
                        ),
                    )


                del image


                if (
                    index == 1
                    or index % 50 == 0
                    or index == total
                ):

                    print(
                        "TRAIN normalization: "
                        f"{index}/{total}"
                    )


                gc.collect()


        if not np.all(
            np.isfinite(
                minimum
            )
        ):

            raise RuntimeError(
                "TRAIN minimum contains "
                "non-finite values."
            )


        if not np.all(
            np.isfinite(
                maximum
            )
        ):

            raise RuntimeError(
                "TRAIN maximum contains "
                "non-finite values."
            )


        self.minimum = minimum
        self.maximum = maximum


        print()

        for channel in range(
            CHANNELS
        ):

            print(
                f"Channel {channel:02d}: "
                f"min={minimum[channel]:.10g}, "
                f"max={maximum[channel]:.10g}"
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


        result = np.empty_like(
            image,
            dtype=np.float32,
        )


        for channel in range(
            CHANNELS
        ):

            minimum = self.minimum[
                channel
            ]

            maximum = self.maximum[
                channel
            ]


            if maximum > minimum:

                result[
                    :,
                    :,
                    channel,
                ] = (
                    (
                        image[
                            :,
                            :,
                            channel,
                        ]
                        -
                        minimum
                    )
                    /
                    (
                        maximum
                        -
                        minimum
                    )
                )

            else:

                # This does not create an environmental value.
                # It only maps a constant TRAIN channel to zero.
                result[
                    :,
                    :,
                    channel,
                ] = 0.0


        if not np.all(
            np.isfinite(result)
        ):

            raise RuntimeError(
                "Normalized image contains "
                "non-finite values."
            )


        return result


# ======================================================================
# VALIDATE MANIFEST
# ======================================================================


print_section(
    "SARGAWATCH STEP 96"
)


print(
    "TRAINING-SIGNAL DIAGNOSIS"
)


print()

print(
    "SCIENTIFIC SAFETY MODE"
)

print(
    "  READ-ONLY DIAGNOSTIC"
)

print(
    "  NO RETRAINING"
)

print(
    "  NO THRESHOLD TUNING"
)

print(
    "  NO TEST INFERENCE"
)

print(
    "  NO SYNTHETIC VALUES"
)

print(
    "  NO SYNTHETIC LABELS"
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


# ======================================================================
# CHECK FILES
# ======================================================================


print_section(
    "CHECKING INPUT FILES"
)


for label, path in [
    (
        "Step 70 manifest",
        STEP70_MANIFEST,
    ),
    (
        "MARIDA archive",
        MARIDA_ZIP,
    ),
    (
        "Step 86 model",
        STEP86_MODEL,
    ),
]:

    if not path.exists():

        raise FileNotFoundError(
            f"{label} not found:\n{path}"
        )


    print(
        f"PASS: {label}"
    )

    print(
        f"  {path}"
    )


# ======================================================================
# LOAD MANIFEST
# ======================================================================


print_section(
    "LOADING OFFICIAL MARIDA MANIFEST"
)


manifest = pd.read_csv(
    STEP70_MANIFEST
)


required_manifest_columns = [
    "patch_id",
    "split",
    "image_member",
    "classification_member",
]


missing_columns = [
    column
    for column in required_manifest_columns
    if column not in manifest.columns
]


if missing_columns:

    raise RuntimeError(
        "Manifest is missing required "
        "columns:\n"
        +
        "\n".join(
            f"  - {column}"
            for column in missing_columns
        )
    )


manifest["split"] = (
    manifest["split"]
    .astype(str)
    .str.strip()
    .str.lower()
)


# ======================================================================
# SPLIT DATAFRAMES
# ======================================================================


train_manifest = manifest[
    manifest["split"] == "train"
].copy()


validation_manifest = manifest[
    manifest["split"] == "validation"
].copy()


test_manifest = manifest[
    manifest["split"] == "test"
].copy()


# ======================================================================
# OFFICIAL COUNTS
# ======================================================================


print_section(
    "OFFICIAL MARIDA SPLIT COUNTS"
)


print(
    f"TRAIN       : "
    f"{len(train_manifest)}"
)


print(
    f"VALIDATION  : "
    f"{len(validation_manifest)}"
)


print(
    f"TEST        : "
    f"{len(test_manifest)}"
)


if len(train_manifest) != EXPECTED_TRAIN:

    raise RuntimeError(
        "Unexpected TRAIN count: "
        f"{len(train_manifest)}"
    )


if len(validation_manifest) != EXPECTED_VALIDATION:

    raise RuntimeError(
        "Unexpected VALIDATION count: "
        f"{len(validation_manifest)}"
    )


if len(test_manifest) != EXPECTED_TEST:

    raise RuntimeError(
        "Unexpected TEST count: "
        f"{len(test_manifest)}"
    )


print()

print(
    "PASS: Official MARIDA counts verified."
)


# ======================================================================
# PATCH ID DISJOINTNESS
# ======================================================================


print_section(
    "CHECKING SPLIT DISJOINTNESS"
)


train_ids = set(
    train_manifest[
        "patch_id"
    ].astype(str)
)


validation_ids = set(
    validation_manifest[
        "patch_id"
    ].astype(str)
)


test_ids = set(
    test_manifest[
        "patch_id"
    ].astype(str)
)


if train_ids & validation_ids:

    raise RuntimeError(
        "TRAIN / VALIDATION overlap detected."
    )


if train_ids & test_ids:

    raise RuntimeError(
        "TRAIN / TEST overlap detected."
    )


if validation_ids & test_ids:

    raise RuntimeError(
        "VALIDATION / TEST overlap detected."
    )


print(
    "PASS: TRAIN / VALIDATION / TEST "
    "patch IDs are disjoint."
)


# ======================================================================
# TEST SAFETY
# ======================================================================


print_section(
    "TEST SAFETY"
)


print(
    f"Official TEST count = "
    f"{len(test_manifest)}"
)


print(
    "TEST image members will NOT be read."
)


print(
    "TEST mask members will NOT be read."
)


print(
    "TEST predictions will NOT be generated."
)


print(
    "TEST metrics will NOT be calculated."
)


# ======================================================================
# LOAD FIXED STEP 86 MODEL
# ======================================================================


print_section(
    "LOADING FIXED STEP 86 MODEL"
)


print(
    "compile=False"
)


print(
    "No training operation will be called."
)


model = keras.models.load_model(
    STEP86_MODEL,
    compile=False,
)


print(
    "PASS: Model loaded."
)


print(
    f"Input shape  : "
    f"{model.input_shape}"
)


print(
    f"Output shape : "
    f"{model.output_shape}"
)


print(
    f"Parameters   : "
    f"{model.count_params():,}"
)


expected_input_shape = (
    None,
    HEIGHT,
    WIDTH,
    CHANNELS,
)


expected_output_shape = (
    None,
    HEIGHT,
    WIDTH,
    NUM_CLASSES,
)


if model.input_shape != expected_input_shape:

    raise RuntimeError(
        "Unexpected model input shape: "
        f"{model.input_shape}"
    )


if model.output_shape != expected_output_shape:

    raise RuntimeError(
        "Unexpected model output shape: "
        f"{model.output_shape}"
    )


print(
    "PASS: Model architecture verified."
)


# ======================================================================
# MODEL HASH
# ======================================================================


model_hash = sha256_file(
    STEP86_MODEL
)


print()

print(
    "Step 86 model SHA256:"
)


print(
    model_hash
)


# ======================================================================
# VALIDATE TRAIN DATA
# ======================================================================


print_section(
    "VALIDATING REAL TRAIN DATA"
)


valid_train = []

rejected_train = []


with zipfile.ZipFile(
    MARIDA_ZIP,
    "r",
) as zf:

    total = len(
        train_manifest
    )


    for index, (
        _,
        row,
    ) in enumerate(
        train_manifest.iterrows(),
        start=1,
    ):

        try:

            image = load_real_image(
                zf,
                row[
                    "image_member"
                ],
            )


            mask = load_real_mask(
                zf,
                row[
                    "classification_member"
                ],
            )


            valid_train.append(
                row.to_dict()
            )


            del image
            del mask


        except Exception as exc:

            rejected_train.append(
                {
                    "split":
                        "train",

                    "patch_id":
                        row["patch_id"],

                    "image_member":
                        row["image_member"],

                    "classification_member":
                        row[
                            "classification_member"
                        ],

                    "reason":
                        str(exc),
                }
            )


        if (
            index == 1
            or index % 50 == 0
            or index == total
        ):

            print(
                f"TRAIN validation: "
                f"{index}/{total}"
            )


        gc.collect()


print()

print(
    f"TRAIN official : "
    f"{len(train_manifest)}"
)


print(
    f"TRAIN valid    : "
    f"{len(valid_train)}"
)


print(
    f"TRAIN rejected : "
    f"{len(rejected_train)}"
)


# ======================================================================
# VALIDATE VALIDATION DATA
# ======================================================================


print_section(
    "VALIDATING REAL VALIDATION DATA"
)


valid_validation = []

rejected_validation = []


with zipfile.ZipFile(
    MARIDA_ZIP,
    "r",
) as zf:

    total = len(
        validation_manifest
    )


    for index, (
        _,
        row,
    ) in enumerate(
        validation_manifest.iterrows(),
        start=1,
    ):

        try:

            image = load_real_image(
                zf,
                row[
                    "image_member"
                ],
            )


            mask = load_real_mask(
                zf,
                row[
                    "classification_member"
                ],
            )


            valid_validation.append(
                row.to_dict()
            )


            del image
            del mask


        except Exception as exc:

            rejected_validation.append(
                {
                    "split":
                        "validation",

                    "patch_id":
                        row["patch_id"],

                    "image_member":
                        row["image_member"],

                    "classification_member":
                        row[
                            "classification_member"
                        ],

                    "reason":
                        str(exc),
                }
            )


        if (
            index == 1
            or index % 50 == 0
            or index == total
        ):

            print(
                f"VALIDATION validation: "
                f"{index}/{total}"
            )


        gc.collect()


print()

print(
    f"VALIDATION official : "
    f"{len(validation_manifest)}"
)


print(
    f"VALIDATION valid    : "
    f"{len(valid_validation)}"
)


print(
    f"VALIDATION rejected : "
    f"{len(rejected_validation)}"
)


# ======================================================================
# SAVE REJECTIONS
# ======================================================================


all_rejections = (
    rejected_train
    +
    rejected_validation
)


if all_rejections:

    pd.DataFrame(
        all_rejections
    ).to_csv(
        REJECTION_FILE,
        index=False,
    )

else:

    pd.DataFrame(
        columns=[
            "split",
            "patch_id",
            "image_member",
            "classification_member",
            "reason",
        ]
    ).to_csv(
        REJECTION_FILE,
        index=False,
    )


# ======================================================================
# BUILD VALID DATAFRAMES
# ======================================================================


train_df = pd.DataFrame(
    valid_train
)


validation_df = pd.DataFrame(
    valid_validation
)


if len(train_df) == 0:

    raise RuntimeError(
        "No valid TRAIN patches available."
    )


if len(validation_df) == 0:

    raise RuntimeError(
        "No valid VALIDATION patches available."
    )


# ======================================================================
# FIT TRAIN-ONLY NORMALIZER
# ======================================================================


normalizer = TrainOnlyNormalizer()


normalizer.fit(
    train_df
)


# ======================================================================
# SAVE NORMALIZATION STATISTICS
# ======================================================================


normalization_rows = []


for channel in range(
    CHANNELS
):

    minimum = float(
        normalizer.minimum[
            channel
        ]
    )


    maximum = float(
        normalizer.maximum[
            channel
        ]
    )


    normalization_rows.append(
        {
            "channel":
                channel,

            "train_min":
                minimum,

            "train_max":
                maximum,

            "train_range":
                maximum - minimum,

            "normalization_source":
                "REAL_TRAIN_ONLY",
        }
    )


pd.DataFrame(
    normalization_rows
).to_csv(
    CHANNEL_FILE,
    index=False,
)


# ======================================================================
# DIAGNOSE ONE SPLIT
# ======================================================================


def diagnose_split(
    dataframe,
    split_name,
):

    print_section(
        f"{split_name.upper()} "
        "TRAINING-SIGNAL DIAGNOSIS"
    )


    patch_rows = []


    actual_class_counts = np.zeros(
        NUM_CLASSES,
        dtype=np.int64,
    )


    predicted_class_counts = np.zeros(
        NUM_CLASSES,
        dtype=np.int64,
    )


    total_pixels = 0


    actual_sargassum_pixels = 0


    predicted_sargassum_pixels = 0


    true_positive_pixels = 0


    false_positive_pixels = 0


    false_negative_pixels = 0


    actual_sargassum_patches = 0


    predicted_sargassum_patches = 0


    correctly_detected_patches = 0


    positive_patch_max_probs = []


    negative_patch_max_probs = []


    positive_patch_mean_probs = []


    negative_patch_mean_probs = []


    true_sargassum_pixel_probs = []


    non_sargassum_pixel_probs = []


    total = len(
        dataframe
    )


    with zipfile.ZipFile(
        MARIDA_ZIP,
        "r",
    ) as zf:


        for index, (
            _,
            row,
        ) in enumerate(
            dataframe.iterrows(),
            start=1,
        ):

            # ----------------------------------------------------------
            # LOAD REAL IMAGE
            # ----------------------------------------------------------

            image = load_real_image(
                zf,
                row[
                    "image_member"
                ],
            )


            # ----------------------------------------------------------
            # LOAD REAL MASK
            # ----------------------------------------------------------

            mask = load_real_mask(
                zf,
                row[
                    "classification_member"
                ],
            )


            # ----------------------------------------------------------
            # TRAIN-FITTED NORMALIZATION
            # ----------------------------------------------------------

            normalized = (
                normalizer.transform(
                    image
                )
            )


            # ----------------------------------------------------------
            # FIXED MODEL INFERENCE
            # ----------------------------------------------------------

            prediction = model.predict(
                normalized[
                    None,
                    ...,
                ],
                verbose=0,
            )


            # ----------------------------------------------------------
            # OUTPUT VALIDATION
            # ----------------------------------------------------------

            if prediction.shape != (
                1,
                HEIGHT,
                WIDTH,
                NUM_CLASSES,
            ):

                raise RuntimeError(
                    "Unexpected model output "
                    f"shape {prediction.shape}"
                )


            probabilities = (
                prediction[0]
            )


            if not np.all(
                np.isfinite(
                    probabilities
                )
            ):

                raise RuntimeError(
                    "Model generated non-finite "
                    "probabilities for patch "
                    + str(
                        row["patch_id"]
                    )
                )


            # ----------------------------------------------------------
            # ARGMAX
            # ----------------------------------------------------------

            predicted_mask = np.argmax(
                probabilities,
                axis=-1,
            ).astype(
                np.int32
            )


            # ----------------------------------------------------------
            # REAL SARGASSUM
            # ----------------------------------------------------------

            actual_sargassum = (
                (
                    mask
                    ==
                    DENSE_CLASS
                )
                |
                (
                    mask
                    ==
                    SPARSE_CLASS
                )
            )


            # ----------------------------------------------------------
            # ARGMAX SARGASSUM
            # ----------------------------------------------------------

            predicted_sargassum = (
                (
                    predicted_mask
                    ==
                    DENSE_CLASS
                )
                |
                (
                    predicted_mask
                    ==
                    SPARSE_CLASS
                )
            )


            # ----------------------------------------------------------
            # PROBABILITY OF SARGASSUM
            #
            # P(class 2) + P(class 3)
            #
            # Diagnostic only.
            # No threshold is selected here.
            # ----------------------------------------------------------

            sargassum_probability = (
                probabilities[
                    :,
                    :,
                    DENSE_CLASS,
                ]
                +
                probabilities[
                    :,
                    :,
                    SPARSE_CLASS,
                ]
            )


            if not np.all(
                np.isfinite(
                    sargassum_probability
                )
            ):

                raise RuntimeError(
                    "Non-finite Sargassum "
                    "probability for patch "
                    + str(
                        row["patch_id"]
                    )
                )


            # ----------------------------------------------------------
            # PATCH PROBABILITY
            # ----------------------------------------------------------

            max_probability = float(
                np.max(
                    sargassum_probability
                )
            )


            mean_probability = float(
                np.mean(
                    sargassum_probability
                )
            )


            # ----------------------------------------------------------
            # PIXEL COUNTS
            # ----------------------------------------------------------

            actual_count = int(
                np.sum(
                    actual_sargassum
                )
            )


            predicted_count = int(
                np.sum(
                    predicted_sargassum
                )
            )


            tp = int(
                np.sum(
                    actual_sargassum
                    &
                    predicted_sargassum
                )
            )


            fp = int(
                np.sum(
                    (
                        ~actual_sargassum
                    )
                    &
                    predicted_sargassum
                )
            )


            fn = int(
                np.sum(
                    actual_sargassum
                    &
                    (
                        ~predicted_sargassum
                    )
                )
            )


            # ----------------------------------------------------------
            # PATCH FLAGS
            # ----------------------------------------------------------

            actual_present = (
                actual_count > 0
            )


            predicted_present = (
                predicted_count > 0
            )


            correct_detection = (
                actual_present
                and
                predicted_present
                and
                tp > 0
            )


            if actual_present:

                actual_sargassum_patches += 1

                positive_patch_max_probs.append(
                    max_probability
                )

                positive_patch_mean_probs.append(
                    mean_probability
                )

            else:

                negative_patch_max_probs.append(
                    max_probability
                )

                negative_patch_mean_probs.append(
                    mean_probability
                )


            if predicted_present:

                predicted_sargassum_patches += 1


            if correct_detection:

                correctly_detected_patches += 1


            # ----------------------------------------------------------
            # PROBABILITY BY TRUE PIXEL GROUP
            # ----------------------------------------------------------

            true_probabilities = (
                sargassum_probability[
                    actual_sargassum
                ]
            )


            non_sargassum_probabilities = (
                sargassum_probability[
                    ~actual_sargassum
                ]
            )


            if len(
                true_probabilities
            ):

                true_sargassum_pixel_probs.extend(
                    true_probabilities.tolist()
                )


            if len(
                non_sargassum_probabilities
            ):

                non_sargassum_pixel_probs.extend(
                    non_sargassum_probabilities.tolist()
                )


            # ----------------------------------------------------------
            # ACTUAL CLASS DISTRIBUTION
            # ----------------------------------------------------------

            values, counts = np.unique(
                mask,
                return_counts=True,
            )


            for class_id, count in zip(
                values,
                counts,
            ):

                actual_class_counts[
                    int(class_id)
                ] += int(count)


            # ----------------------------------------------------------
            # PREDICTED CLASS DISTRIBUTION
            # ----------------------------------------------------------

            values, counts = np.unique(
                predicted_mask,
                return_counts=True,
            )


            for class_id, count in zip(
                values,
                counts,
            ):

                predicted_class_counts[
                    int(class_id)
                ] += int(count)


            # ----------------------------------------------------------
            # TOTALS
            # ----------------------------------------------------------

            total_pixels += (
                HEIGHT
                *
                WIDTH
            )


            actual_sargassum_pixels += (
                actual_count
            )


            predicted_sargassum_pixels += (
                predicted_count
            )


            true_positive_pixels += tp


            false_positive_pixels += fp


            false_negative_pixels += fn


            # ----------------------------------------------------------
            # PATCH RECORD
            # ----------------------------------------------------------

            patch_rows.append(
                {
                    "split":
                        split_name,

                    "patch_id":
                        row["patch_id"],

                    "actual_sargassum_present":
                        bool(
                            actual_present
                        ),

                    "predicted_sargassum_present":
                        bool(
                            predicted_present
                        ),

                    "correct_sargassum_detection":
                        bool(
                            correct_detection
                        ),

                    "actual_sargassum_pixels":
                        actual_count,

                    "predicted_sargassum_pixels":
                        predicted_count,

                    "true_positive_pixels":
                        tp,

                    "false_positive_pixels":
                        fp,

                    "false_negative_pixels":
                        fn,

                    "max_sargassum_probability":
                        max_probability,

                    "mean_sargassum_probability":
                        mean_probability,

                    "actual_dense_pixels":
                        int(
                            np.sum(
                                mask
                                ==
                                DENSE_CLASS
                            )
                        ),

                    "actual_sparse_pixels":
                        int(
                            np.sum(
                                mask
                                ==
                                SPARSE_CLASS
                            )
                        ),

                    "predicted_dense_pixels":
                        int(
                            np.sum(
                                predicted_mask
                                ==
                                DENSE_CLASS
                            )
                        ),

                    "predicted_sparse_pixels":
                        int(
                            np.sum(
                                predicted_mask
                                ==
                                SPARSE_CLASS
                            )
                        ),
                }
            )


            # ----------------------------------------------------------
            # CLEANUP
            # ----------------------------------------------------------

            del image
            del mask
            del normalized
            del prediction
            del probabilities
            del predicted_mask
            del actual_sargassum
            del predicted_sargassum
            del sargassum_probability


            # ----------------------------------------------------------
            # PROGRESS
            # ----------------------------------------------------------

            if (
                index == 1
                or index % 25 == 0
                or index == total
            ):

                print(
                    f"{split_name}: "
                    f"{index}/{total}"
                )


            gc.collect()


    # ==================================================================
    # METRICS
    # ==================================================================

    precision = safe_divide(
        true_positive_pixels,
        (
            true_positive_pixels
            +
            false_positive_pixels
        ),
    )


    recall = safe_divide(
        true_positive_pixels,
        (
            true_positive_pixels
            +
            false_negative_pixels
        ),
    )


    f1 = safe_divide(
        2
        *
        precision
        *
        recall,
        precision
        +
        recall,
    )


    iou = safe_divide(
        true_positive_pixels,
        (
            true_positive_pixels
            +
            false_positive_pixels
            +
            false_negative_pixels
        ),
    )


    # ==================================================================
    # PROBABILITY STATISTICS
    # ==================================================================

    positive_max_mean = (
        float(
            np.mean(
                positive_patch_max_probs
            )
        )
        if positive_patch_max_probs
        else 0.0
    )


    negative_max_mean = (
        float(
            np.mean(
                negative_patch_max_probs
            )
        )
        if negative_patch_max_probs
        else 0.0
    )


    positive_mean_mean = (
        float(
            np.mean(
                positive_patch_mean_probs
            )
        )
        if positive_patch_mean_probs
        else 0.0
    )


    negative_mean_mean = (
        float(
            np.mean(
                negative_patch_mean_probs
            )
        )
        if negative_patch_mean_probs
        else 0.0
    )


    max_probability_separation = (
        positive_max_mean
        -
        negative_max_mean
    )


    mean_probability_separation = (
        positive_mean_mean
        -
        negative_mean_mean
    )


    true_pixel_probability_mean = (
        float(
            np.mean(
                true_sargassum_pixel_probs
            )
        )
        if true_sargassum_pixel_probs
        else 0.0
    )


    non_sargassum_probability_mean = (
        float(
            np.mean(
                non_sargassum_pixel_probs
            )
        )
        if non_sargassum_pixel_probs
        else 0.0
    )


    pixel_probability_separation = (
        true_pixel_probability_mean
        -
        non_sargassum_probability_mean
    )


    # ==================================================================
    # CLASS COUNTS
    # ==================================================================

    actual_dense = int(
        actual_class_counts[
            DENSE_CLASS
        ]
    )


    actual_sparse = int(
        actual_class_counts[
            SPARSE_CLASS
        ]
    )


    predicted_dense = int(
        predicted_class_counts[
            DENSE_CLASS
        ]
    )


    predicted_sparse = int(
        predicted_class_counts[
            SPARSE_CLASS
        ]
    )


    # ==================================================================
    # SARGASSUM FRACTIONS
    # ==================================================================

    actual_sargassum_fraction = safe_divide(
        (
            actual_dense
            +
            actual_sparse
        ),
        total_pixels,
    )


    predicted_sargassum_fraction = safe_divide(
        (
            predicted_dense
            +
            predicted_sparse
        ),
        total_pixels,
    )


    # ==================================================================
    # DIAGNOSTIC FLAGS
    # ==================================================================

    flags = []


    if (
        actual_sargassum_pixels > 0
        and
        predicted_sargassum_pixels == 0
    ):

        flags.append(
            "HARD_ARGMAX_SARGASSUM_COLLAPSE"
        )


    if (
        predicted_sargassum_fraction
        >
        0.50
    ):

        flags.append(
            "SARGASSUM_ARGMAX_DOMINANCE"
        )


    if abs(
        max_probability_separation
    ) < 0.01:

        flags.append(
            "WEAK_PATCH_PROBABILITY_SEPARATION"
        )


    if abs(
        pixel_probability_separation
    ) < 0.01:

        flags.append(
            "WEAK_PIXEL_PROBABILITY_SEPARATION"
        )


    if (
        actual_dense > 0
        and
        predicted_dense == 0
    ):

        flags.append(
            "DENSE_CLASS_ARGMAX_COLLAPSE"
        )


    if (
        actual_sparse > 0
        and
        predicted_sparse == 0
    ):

        flags.append(
            "SPARSE_CLASS_ARGMAX_COLLAPSE"
        )


    # ==================================================================
    # PRINT
    # ==================================================================

    print()

    print(
        f"{split_name} actual Dense Sargassum: "
        f"{actual_dense:,}"
    )


    print(
        f"{split_name} actual Sparse Sargassum: "
        f"{actual_sparse:,}"
    )


    print(
        f"{split_name} actual Combined Sargassum: "
        f"{actual_sargassum_pixels:,}"
    )


    print()

    print(
        f"{split_name} predicted Dense Sargassum: "
        f"{predicted_dense:,}"
    )


    print(
        f"{split_name} predicted Sparse Sargassum: "
        f"{predicted_sparse:,}"
    )


    print(
        f"{split_name} predicted Combined Sargassum: "
        f"{predicted_sargassum_pixels:,}"
    )


    print()

    print(
        f"{split_name} TP: "
        f"{true_positive_pixels:,}"
    )


    print(
        f"{split_name} FP: "
        f"{false_positive_pixels:,}"
    )


    print(
        f"{split_name} FN: "
        f"{false_negative_pixels:,}"
    )


    print()

    print(
        f"{split_name} Precision: "
        f"{precision:.6f}"
    )


    print(
        f"{split_name} Recall: "
        f"{recall:.6f}"
    )


    print(
        f"{split_name} F1: "
        f"{f1:.6f}"
    )


    print(
        f"{split_name} IoU: "
        f"{iou:.6f}"
    )


    print()

    print(
        f"{split_name} actual Sargassum patches: "
        f"{actual_sargassum_patches:,}"
    )


    print(
        f"{split_name} predicted Sargassum patches: "
        f"{predicted_sargassum_patches:,}"
    )


    print(
        f"{split_name} correctly detected patches: "
        f"{correctly_detected_patches:,}"
    )


    print()

    print(
        f"{split_name} positive-patch max probability mean: "
        f"{positive_max_mean:.8f}"
    )


    print(
        f"{split_name} negative-patch max probability mean: "
        f"{negative_max_mean:.8f}"
    )


    print(
        f"{split_name} max probability separation: "
        f"{max_probability_separation:.8f}"
    )


    print()

    print(
        f"{split_name} true-Sargassum-pixel probability mean: "
        f"{true_pixel_probability_mean:.8f}"
    )


    print(
        f"{split_name} non-Sargassum-pixel probability mean: "
        f"{non_sargassum_probability_mean:.8f}"
    )


    print(
        f"{split_name} pixel probability separation: "
        f"{pixel_probability_separation:.8f}"
    )


    print()

    print(
        f"{split_name} actual Sargassum fraction: "
        f"{actual_sargassum_fraction:.8f}"
    )


    print(
        f"{split_name} predicted Sargassum fraction: "
        f"{predicted_sargassum_fraction:.8f}"
    )


    print()

    print(
        f"{split_name} diagnostic flags:"
    )


    if flags:

        for flag in flags:

            print(
                f"  - {flag}"
            )

    else:

        print(
            "  NONE"
        )


    return {
        "split":
            split_name,

        "patch_count":
            int(
                len(dataframe)
            ),

        "total_pixels":
            int(
                total_pixels
            ),

        "actual_dense_pixels":
            actual_dense,

        "actual_sparse_pixels":
            actual_sparse,

        "actual_sargassum_pixels":
            int(
                actual_sargassum_pixels
            ),

        "predicted_dense_pixels":
            predicted_dense,

        "predicted_sparse_pixels":
            predicted_sparse,

        "predicted_sargassum_pixels":
            int(
                predicted_sargassum_pixels
            ),

        "tp":
            int(
                true_positive_pixels
            ),

        "fp":
            int(
                false_positive_pixels
            ),

        "fn":
            int(
                false_negative_pixels
            ),

        "precision":
            float(
                precision
            ),

        "recall":
            float(
                recall
            ),

        "f1":
            float(
                f1
            ),

        "iou":
            float(
                iou
            ),

        "actual_sargassum_patch_count":
            int(
                actual_sargassum_patches
            ),

        "predicted_sargassum_patch_count":
            int(
                predicted_sargassum_patches
            ),

        "correctly_detected_patch_count":
            int(
                correctly_detected_patches
            ),

        "mean_max_probability_positive":
            float(
                positive_max_mean
            ),

        "mean_max_probability_negative":
            float(
                negative_max_mean
            ),

        "max_probability_separation":
            float(
                max_probability_separation
            ),

        "mean_pixel_probability_positive":
            float(
                true_pixel_probability_mean
            ),

        "mean_pixel_probability_negative":
            float(
                non_sargassum_probability_mean
            ),

        "pixel_probability_separation":
            float(
                pixel_probability_separation
            ),

        "actual_sargassum_fraction":
            float(
                actual_sargassum_fraction
            ),

        "predicted_sargassum_fraction":
            float(
                predicted_sargassum_fraction
            ),

        "flags":
            flags,

        "actual_class_counts":
            actual_class_counts.tolist(),

        "predicted_class_counts":
            predicted_class_counts.tolist(),

        "patch_rows":
            patch_rows,
    }


# ======================================================================
# RUN TRAIN DIAGNOSIS
# ======================================================================


train_result = diagnose_split(
    train_df,
    "TRAIN",
)


# ======================================================================
# RUN VALIDATION DIAGNOSIS
# ======================================================================


validation_result = diagnose_split(
    validation_df,
    "VALIDATION",
)


# ======================================================================
# SAVE PATCH RESULTS
# ======================================================================


all_patch_rows = (
    train_result[
        "patch_rows"
    ]
    +
    validation_result[
        "patch_rows"
    ]
)


pd.DataFrame(
    all_patch_rows
).to_csv(
    PATCH_FILE,
    index=False,
)


# ======================================================================
# SAVE CLASS DISTRIBUTION
# ======================================================================


class_rows = []


for class_id in range(
    NUM_CLASSES
):

    class_rows.append(
        {
            "class_id":
                class_id,

            "class_name":
                (
                    "Dense Sargassum"
                    if class_id == DENSE_CLASS
                    else
                    "Sparse Sargassum"
                    if class_id == SPARSE_CLASS
                    else
                    "Other MARIDA class"
                ),

            "train_actual_pixels":
                train_result[
                    "actual_class_counts"
                ][class_id],

            "train_predicted_pixels":
                train_result[
                    "predicted_class_counts"
                ][class_id],

            "validation_actual_pixels":
                validation_result[
                    "actual_class_counts"
                ][class_id],

            "validation_predicted_pixels":
                validation_result[
                    "predicted_class_counts"
                ][class_id],
        }
    )


pd.DataFrame(
    class_rows
).to_csv(
    CLASS_FILE,
    index=False,
)


# ======================================================================
# SAVE PROBABILITY DIAGNOSTICS
# ======================================================================


probability_rows = [
    {
        "split":
            "TRAIN",

        "positive_patch_max_probability_mean":
            train_result[
                "mean_max_probability_positive"
            ],

        "negative_patch_max_probability_mean":
            train_result[
                "mean_max_probability_negative"
            ],

        "max_probability_separation":
            train_result[
                "max_probability_separation"
            ],

        "true_sargassum_pixel_probability_mean":
            train_result[
                "mean_pixel_probability_positive"
            ],

        "non_sargassum_pixel_probability_mean":
            train_result[
                "mean_pixel_probability_negative"
            ],

        "pixel_probability_separation":
            train_result[
                "pixel_probability_separation"
            ],
    },

    {
        "split":
            "VALIDATION",

        "positive_patch_max_probability_mean":
            validation_result[
                "mean_max_probability_positive"
            ],

        "negative_patch_max_probability_mean":
            validation_result[
                "mean_max_probability_negative"
            ],

        "max_probability_separation":
            validation_result[
                "max_probability_separation"
            ],

        "true_sargassum_pixel_probability_mean":
            validation_result[
                "mean_pixel_probability_positive"
            ],

        "non_sargassum_pixel_probability_mean":
            validation_result[
                "mean_pixel_probability_negative"
            ],

        "pixel_probability_separation":
            validation_result[
                "pixel_probability_separation"
            ],
    },
]


pd.DataFrame(
    probability_rows
).to_csv(
    PROBABILITY_FILE,
    index=False,
)


# ======================================================================
# CROSS-SPLIT DIAGNOSIS
# ======================================================================


print_section(
    "CROSS-SPLIT DIAGNOSIS"
)


train_flags = set(
    train_result[
        "flags"
    ]
)


validation_flags = set(
    validation_result[
        "flags"
    ]
)


common_flags = (
    train_flags
    &
    validation_flags
)


print(
    "Common TRAIN / VALIDATION flags:"
)


if common_flags:

    for flag in sorted(
        common_flags
    ):

        print(
            f"  - {flag}"
        )

else:

    print(
        "  NONE"
    )


# ======================================================================
# ROOT CAUSE
# ======================================================================


root_cause_flags = []


# ----------------------------------------------------------------------
# HARD ARGMAX COLLAPSE
# ----------------------------------------------------------------------


if (
    train_result[
        "actual_sargassum_pixels"
    ]
    >
    0
    and
    train_result[
        "predicted_sargassum_pixels"
    ]
    ==
    0
    and
    validation_result[
        "actual_sargassum_pixels"
    ]
    >
    0
    and
    validation_result[
        "predicted_sargassum_pixels"
    ]
    ==
    0
):

    root_cause_flags.append(
        "CONSISTENT_HARD_ARGMAX_SARGASSUM_COLLAPSE"
    )


# ----------------------------------------------------------------------
# SARGASSUM DOMINANCE
# ----------------------------------------------------------------------


if (
    train_result[
        "predicted_sargassum_fraction"
    ]
    >
    0.50
    and
    validation_result[
        "predicted_sargassum_fraction"
    ]
    >
    0.50
):

    root_cause_flags.append(
        "CONSISTENT_SARGASSUM_ARGMAX_DOMINANCE"
    )


# ----------------------------------------------------------------------
# WEAK PROBABILITY SEPARATION
# ----------------------------------------------------------------------


if (
    abs(
        train_result[
            "max_probability_separation"
        ]
    )
    <
    0.01
    and
    abs(
        validation_result[
            "max_probability_separation"
        ]
    )
    <
    0.01
):

    root_cause_flags.append(
        "CONSISTENT_WEAK_PATCH_PROBABILITY_SEPARATION"
    )


# ----------------------------------------------------------------------
# WEAK PIXEL SEPARATION
# ----------------------------------------------------------------------


if (
    abs(
        train_result[
            "pixel_probability_separation"
        ]
    )
    <
    0.01
    and
    abs(
        validation_result[
            "pixel_probability_separation"
        ]
    )
    <
    0.01
):

    root_cause_flags.append(
        "CONSISTENT_WEAK_PIXEL_PROBABILITY_SEPARATION"
    )


# ----------------------------------------------------------------------
# BOTH SARGASSUM CLASSES COLLAPSED
# ----------------------------------------------------------------------


dense_collapsed = (
    train_result[
        "actual_dense_pixels"
    ]
    >
    0
    and
    train_result[
        "predicted_dense_pixels"
    ]
    ==
    0
    and
    validation_result[
        "actual_dense_pixels"
    ]
    >
    0
    and
    validation_result[
        "predicted_dense_pixels"
    ]
    ==
    0
)


sparse_collapsed = (
    train_result[
        "actual_sparse_pixels"
    ]
    >
    0
    and
    train_result[
        "predicted_sparse_pixels"
    ]
    ==
    0
    and
    validation_result[
        "actual_sparse_pixels"
    ]
    >
    0
    and
    validation_result[
        "predicted_sparse_pixels"
    ]
    ==
    0
)


if (
    dense_collapsed
    and
    sparse_collapsed
):

    root_cause_flags.append(
        "BOTH_SARGASSUM_CLASSES_COLLAPSED"
    )


# ======================================================================
# FINAL DIAGNOSIS
# ======================================================================


if (
    "CONSISTENT_HARD_ARGMAX_SARGASSUM_COLLAPSE"
    in root_cause_flags
):

    diagnosis = (
        "The fixed Step 86 model encounters real "
        "Sargassum pixels in both TRAIN and VALIDATION, "
        "but hard argmax does not select MARIDA "
        "Sargassum classes 2 or 3. This indicates "
        "hard-argmax class collapse and requires "
        "training-signal/model diagnosis before "
        "final model lock."
    )


elif (
    "CONSISTENT_SARGASSUM_ARGMAX_DOMINANCE"
    in root_cause_flags
):

    diagnosis = (
        "The fixed Step 86 model predicts Sargassum "
        "classes for a dominant fraction of TRAIN and "
        "VALIDATION pixels. This indicates strong "
        "Sargassum prediction dominance and requires "
        "model/training diagnosis before final lock."
    )


elif (
    "CONSISTENT_WEAK_PIXEL_PROBABILITY_SEPARATION"
    in root_cause_flags
):

    diagnosis = (
        "The fixed Step 86 model shows weak probability "
        "separation between real Sargassum and "
        "non-Sargassum pixels in both TRAIN and "
        "VALIDATION. The learned representation does "
        "not strongly separate the target classes."
    )


elif root_cause_flags:

    diagnosis = (
        "TRAIN and VALIDATION show a consistent "
        "diagnostic pattern requiring investigation "
        "before model correction and final model lock."
    )


else:

    diagnosis = (
        "No single dominant failure pattern was "
        "identified by the Step 96 diagnostic tests. "
        "The results should be reviewed before any "
        "retraining decision."
    )


# ======================================================================
# FINAL DIAGNOSIS PRINT
# ======================================================================


print_section(
    "STEP 96 ROOT-CAUSE DIAGNOSIS"
)


print(
    "ROOT-CAUSE FLAGS:"
)


if root_cause_flags:

    for flag in root_cause_flags:

        print(
            f"  - {flag}"
        )

else:

    print(
        "  NONE"
    )


print()

print(
    "DIAGNOSIS:"
)


print(
    diagnosis
)


# ======================================================================
# SUMMARY JSON
# ======================================================================


summary = {
    "step":
        96,

    "status":
        "COMPLETED",

    "purpose":
        "TRAINING_SIGNAL_DIAGNOSIS",

    "diagnostic_only":
        True,

    "retraining":
        False,

    "model_modified":
        False,

    "threshold_tuned":
        False,

    "threshold_changed":
        False,

    "synthetic_values_created":
        False,

    "synthetic_labels_created":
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

    "official_split_counts":
        {
            "train":
                EXPECTED_TRAIN,

            "validation":
                EXPECTED_VALIDATION,

            "test":
                EXPECTED_TEST,
        },

    "valid_real_patch_counts":
        {
            "train":
                len(train_df),

            "validation":
                len(validation_df),
        },

    "rejected_patch_counts":
        {
            "train":
                len(rejected_train),

            "validation":
                len(rejected_validation),
        },

    "test_data":
        {
            "count_checked":
                True,

            "images_read":
                False,

            "masks_read":
                False,

            "predictions_generated":
                False,

            "metrics_calculated":
                False,
        },

    "normalization":
        {
            "method":
                "GLOBAL_PER_CHANNEL_MIN_MAX",

            "statistics_source":
                "REAL_TRAIN_ONLY",

            "validation_statistics_used":
                False,

            "test_statistics_used":
                False,
        },

    "model":
        {
            "path":
                str(
                    STEP86_MODEL
                ),

            "sha256":
                model_hash,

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

    "sargassum_classes":
        {
            "dense":
                DENSE_CLASS,

            "sparse":
                SPARSE_CLASS,

            "combined_definition":
                "class_2_OR_class_3",
        },

    "train":
        {
            key: value
            for key, value
            in train_result.items()
            if key
            not in [
                "patch_rows",
                "actual_class_counts",
                "predicted_class_counts",
            ]
        },

    "validation":
        {
            key: value
            for key, value
            in validation_result.items()
            if key
            not in [
                "patch_rows",
                "actual_class_counts",
                "predicted_class_counts",
            ]
        },

    "root_cause_flags":
        root_cause_flags,

    "diagnosis":
        diagnosis,

    "step87_csv_dependency":
        False,

    "outputs":
        {
            "summary":
                str(
                    SUMMARY_FILE
                ),

            "audit":
                str(
                    AUDIT_FILE
                ),

            "patch_diagnostics":
                str(
                    PATCH_FILE
                ),

            "class_distribution":
                str(
                    CLASS_FILE
                ),

            "probability_diagnostics":
                str(
                    PROBABILITY_FILE
                ),

            "normalization_statistics":
                str(
                    CHANNEL_FILE
                ),

            "rejected_patches":
                str(
                    REJECTION_FILE
                ),
        },

    "next_step":
        (
            "Review Step 96 diagnosis before "
            "considering Step 97. Do not tune the "
            "Step 87 threshold."
        ),
}


with open(
    SUMMARY_FILE,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
    )


# ======================================================================
# AUDIT JSON
# ======================================================================


audit = {
    "step":
        96,

    "status":
        "COMPLETED",

    "scientific_safety_mode":
        True,

    "diagnostic_only":
        True,

    "model_retrained":
        False,

    "model_modified":
        False,

    "threshold_tuned":
        False,

    "threshold_changed":
        False,

    "synthetic_values_created":
        False,

    "synthetic_labels_created":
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

    "step87_csv_dependency":
        False,

    "official_test_count_checked":
        True,

    "test_images_read":
        False,

    "test_masks_read":
        False,

    "test_predictions_generated":
        False,

    "test_metrics_calculated":
        False,

    "train_only_normalization":
        True,

    "real_train_used":
        True,

    "real_validation_used":
        True,

    "official_train_count":
        EXPECTED_TRAIN,

    "official_validation_count":
        EXPECTED_VALIDATION,

    "official_test_count":
        EXPECTED_TEST,

    "valid_train_count":
        len(train_df),

    "valid_validation_count":
        len(validation_df),

    "rejected_train_count":
        len(rejected_train),

    "rejected_validation_count":
        len(rejected_validation),

    "step86_model_sha256":
        model_hash,

    "root_cause_flags":
        root_cause_flags,

    "diagnosis":
        diagnosis,
}


with open(
    AUDIT_FILE,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        audit,
        f,
        indent=2,
    )


# ======================================================================
# FINAL TERMINAL SUMMARY
# ======================================================================


print_section(
    "STEP 96 COMPLETED"
)


print()

print(
    "STATUS: COMPLETED"
)


print()

print(
    "OFFICIAL MARIDA:"
)


print(
    f"  TRAIN       = "
    f"{EXPECTED_TRAIN}"
)


print(
    f"  VALIDATION  = "
    f"{EXPECTED_VALIDATION}"
)


print(
    f"  TEST        = "
    f"{EXPECTED_TEST}"
)


print(
    "  TEST USED   = 0"
)


print()

print(
    "REAL DATA USED:"
)


print(
    f"  TRAIN valid       = "
    f"{len(train_df)}"
)


print(
    f"  VALIDATION valid  = "
    f"{len(validation_df)}"
)


print(
    f"  TRAIN rejected    = "
    f"{len(rejected_train)}"
)


print(
    f"  VALIDATION rejected = "
    f"{len(rejected_validation)}"
)


print()

print(
    "TRAIN:"
)


print(
    f"  Actual Sargassum pixels    = "
    f"{train_result['actual_sargassum_pixels']:,}"
)


print(
    f"  Predicted Sargassum pixels = "
    f"{train_result['predicted_sargassum_pixels']:,}"
)


print(
    f"  F1                         = "
    f"{train_result['f1']:.6f}"
)


print(
    f"  IoU                        = "
    f"{train_result['iou']:.6f}"
)


print()

print(
    "VALIDATION:"
)


print(
    f"  Actual Sargassum pixels    = "
    f"{validation_result['actual_sargassum_pixels']:,}"
)


print(
    f"  Predicted Sargassum pixels = "
    f"{validation_result['predicted_sargassum_pixels']:,}"
)


print(
    f"  F1                         = "
    f"{validation_result['f1']:.6f}"
)


print(
    f"  IoU                        = "
    f"{validation_result['iou']:.6f}"
)


print()

print(
    "PROBABILITY SEPARATION:"
)


print(
    f"  TRAIN      = "
    f"{train_result['max_probability_separation']:.8f}"
)


print(
    f"  VALIDATION = "
    f"{validation_result['max_probability_separation']:.8f}"
)


print()

print(
    "ROOT-CAUSE FLAGS:"
)


if root_cause_flags:

    for flag in root_cause_flags:

        print(
            f"  - {flag}"
        )

else:

    print(
        "  NONE"
    )


print()

print(
    "DIAGNOSIS:"
)


print(
    diagnosis
)


print()

print(
    "SAFETY CHECK:"
)


print(
    "  No retraining."
)


print(
    "  No model modification."
)


print(
    "  No threshold tuning."
)


print(
    "  No threshold change."
)


print(
    "  No TEST inference."
)


print(
    "  No synthetic values."
)


print(
    "  No synthetic labels."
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
    "  TRAIN-only normalization."
)


print()

print(
    "OUTPUT FILES:"
)


print(
    f"  {SUMMARY_FILE}"
)


print(
    f"  {AUDIT_FILE}"
)


print(
    f"  {PATCH_FILE}"
)


print(
    f"  {CLASS_FILE}"
)


print(
    f"  {PROBABILITY_FILE}"
)


print(
    f"  {CHANNEL_FILE}"
)


print(
    f"  {REJECTION_FILE}"
)


print()

print(
    "=" * 70
)


print(
    "STEP 96 END"
)


print(
    "=" * 70
)


# ======================================================================
# CLEANUP
# ======================================================================

gc.collect()
