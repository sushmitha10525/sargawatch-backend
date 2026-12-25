"""
======================================================================
SARGAWATCH STEP 100
MARIDA SARGASSUM ML INFERENCE ENGINE
======================================================================

PURPOSE
-------
Use the FINAL Step 98 trained Sargassum segmentation model for
inference on a real MARIDA image patch.

STEP 98 MODEL
-------------
step98_marida_sargassum_model.keras

INPUT
-----
256 x 256 x 11 satellite patch

OUTPUT
------
256 x 256 x 16 class prediction

SARGASSUM CLASSES
-----------------
MARIDA class 2
MARIDA class 3

Classes 2 + 3 are treated as Sargassum for the application result.

SCIENTIFIC SAFETY
-----------------
NO retraining
NO synthetic values
NO synthetic labels
NO imputation
NO interpolation
NO spatial averaging
NO temporal interpolation
NO environmental values created
NO MARIDA modification
NO normalization calculated from input
NO test-data leakage

NORMALIZATION
-------------
Uses ONLY the TRAIN-ONLY normalization statistics produced by Step 98.

This script is an INFERENCE ENGINE.

It does not evaluate the model.
It does not train the model.
It does not modify the model.
It does not modify MARIDA.
======================================================================
"""

# =====================================================================
# 0. ENVIRONMENT SETTINGS
# =====================================================================

import os

# Disable unnecessary TensorFlow logging.
os.environ.setdefault(
    "TF_CPP_MIN_LOG_LEVEL",
    "2"
)

# Avoid oneDNN-related CPU graph issues.
os.environ.setdefault(
    "TF_ENABLE_ONEDNN_OPTS",
    "0"
)


# =====================================================================
# IMPORTS
# =====================================================================

from pathlib import Path
import argparse
import csv
import json
import sys
import traceback

import numpy as np


# =====================================================================
# BASE DIRECTORY
# =====================================================================

BASE_DIR = Path(
    __file__
).resolve().parent


# =====================================================================
# STEP 98 MODEL
# =====================================================================

STEP98_DIR = (
    BASE_DIR
    / "processed_data"
    / "step98_marida_sargassum_retraining"
)

MODEL_PATH = (
    STEP98_DIR
    / "step98_marida_sargassum_model.keras"
)


# =====================================================================
# STEP 98 TRAIN-ONLY NORMALIZATION
# =====================================================================

NORMALIZATION_PATH = (
    STEP98_DIR
    / "step98_train_normalization.json"
)


# =====================================================================
# STEP 100 OUTPUT DIRECTORY
# =====================================================================

OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "step100_marida_sargassum_inference"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================================================
# CONSTANTS
# =====================================================================

IMAGE_SIZE = 256

INPUT_CHANNELS = 11

NUM_CLASSES = 16

SARGASSUM_CLASSES = (
    2,
    3
)


# =====================================================================
# OUTPUT FILES
# =====================================================================

INFERENCE_RESULT_JSON = (
    OUTPUT_DIR
    / "step100_inference_result.json"
)

SARGASSUM_MASK_NPY = (
    OUTPUT_DIR
    / "step100_sargassum_mask.npy"
)

PREDICTED_LABELS_NPY = (
    OUTPUT_DIR
    / "step100_predicted_labels.npy"
)

CLASS_COUNTS_CSV = (
    OUTPUT_DIR
    / "step100_class_counts.csv"
)


# =====================================================================
# PRINT HELPERS
# =====================================================================

def print_header():

    print()
    print("=" * 78)
    print(
        "SARGAWATCH STEP 100"
    )
    print(
        "MARIDA SARGASSUM ML INFERENCE ENGINE"
    )
    print("=" * 78)

    print()
    print(
        "SCIENTIFIC SAFETY MODE"
    )

    print()
    print(
        "  INFERENCE ONLY"
    )

    print(
        "  NO retraining"
    )

    print(
        "  NO synthetic values"
    )

    print(
        "  NO synthetic labels"
    )

    print(
        "  NO imputation"
    )

    print(
        "  NO interpolation"
    )

    print(
        "  NO spatial averaging"
    )

    print(
        "  NO temporal interpolation"
    )

    print(
        "  NO environmental values created"
    )

    print(
        "  NO MARIDA modification"
    )

    print(
        "  NO normalization calculation"
    )

    print(
        "  NO test-data leakage"
    )


# =====================================================================
# ARGUMENT PARSER
# =====================================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "SARGAWATCH Step 100 "
            "MARIDA Sargassum inference engine"
        )
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help=(
            "Path to a real 11-channel "
            "MARIDA TIFF image patch."
        )
    )

    parser.add_argument(
        "--patch-id",
        type=str,
        default=None,
        help=(
            "Optional patch ID. "
            "If omitted, image filename is used."
        )
    )

    return parser.parse_args()


# =====================================================================
# CHECK REQUIRED FILES
# =====================================================================

def check_required_files(
    image_path
):

    print()
    print("=" * 78)
    print(
        "1. CHECKING REQUIRED FILES"
    )
    print("=" * 78)

    # ---------------------------------------------------------
    # MODEL
    # ---------------------------------------------------------

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "\nStep 98 model not found:\n"
            f"  {MODEL_PATH}"
        )

    print(
        "PASS: Step 98 model found:"
    )

    print(
        f"  {MODEL_PATH}"
    )

    # ---------------------------------------------------------
    # NORMALIZATION
    # ---------------------------------------------------------

    if not NORMALIZATION_PATH.exists():

        raise FileNotFoundError(
            "\nStep 98 TRAIN-only normalization "
            "file not found:\n"
            f"  {NORMALIZATION_PATH}"
        )

    print()
    print(
        "PASS: Step 98 TRAIN-only normalization found:"
    )

    print(
        f"  {NORMALIZATION_PATH}"
    )

    # ---------------------------------------------------------
    # IMAGE
    # ---------------------------------------------------------

    if not image_path.exists():

        raise FileNotFoundError(
            "\nInput image not found:\n"
            f"  {image_path}"
        )

    if not image_path.is_file():

        raise FileNotFoundError(
            "\nInput image is not a file:\n"
            f"  {image_path}"
        )

    print()
    print(
        "PASS: Input image found:"
    )

    print(
        f"  {image_path}"
    )


# =====================================================================
# LOAD TRAIN NORMALIZATION
# =====================================================================

def load_train_normalization():

    print()
    print("=" * 78)
    print(
        "2. LOADING STEP 98 TRAIN-ONLY NORMALIZATION"
    )
    print("=" * 78)

    with open(
        NORMALIZATION_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    # ---------------------------------------------------------
    # ACTUAL STEP 98 FORMAT
    # ---------------------------------------------------------

    if (
        "channel_min" not in data
        or
        "channel_max" not in data
    ):

        raise ValueError(
            "\nStep 98 normalization file does not "
            "contain channel_min/channel_max.\n\n"
            f"Available keys: {list(data.keys())}"
        )

    channel_min = np.asarray(
        data["channel_min"],
        dtype=np.float32
    )

    channel_max = np.asarray(
        data["channel_max"],
        dtype=np.float32
    )

    # ---------------------------------------------------------
    # Shape
    # ---------------------------------------------------------

    if channel_min.ndim != 1:

        raise ValueError(
            "\nchannel_min must be a 1-D array."
        )

    if channel_max.ndim != 1:

        raise ValueError(
            "\nchannel_max must be a 1-D array."
        )

    if channel_min.shape != channel_max.shape:

        raise ValueError(
            "\nchannel_min and channel_max shapes differ.\n"
            f"channel_min: {channel_min.shape}\n"
            f"channel_max: {channel_max.shape}"
        )

    # ---------------------------------------------------------
    # Channel count
    # ---------------------------------------------------------

    if len(channel_min) != INPUT_CHANNELS:

        raise ValueError(
            "\nIncorrect normalization channel count.\n"
            f"Expected: {INPUT_CHANNELS}\n"
            f"Found: {len(channel_min)}"
        )

    # ---------------------------------------------------------
    # Finite check
    # ---------------------------------------------------------

    if not np.all(
        np.isfinite(channel_min)
    ):

        raise ValueError(
            "\nTRAIN channel_min contains NaN/Inf."
        )

    if not np.all(
        np.isfinite(channel_max)
    ):

        raise ValueError(
            "\nTRAIN channel_max contains NaN/Inf."
        )

    # ---------------------------------------------------------
    # Range check
    # ---------------------------------------------------------

    if np.any(
        channel_max < channel_min
    ):

        raise ValueError(
            "\nTRAIN channel_max is smaller "
            "than channel_min."
        )

    print(
        "PASS: TRAIN-only normalization loaded."
    )

    print(
        f"  Channels: {len(channel_min)}"
    )

    print(
        "  Source: Step 98 TRAIN data only"
    )

    return (
        channel_min,
        channel_max
    )


# =====================================================================
# LOAD RASTERIO IMAGE
# =====================================================================

def load_input_image(
    image_path
):

    print()
    print("=" * 78)
    print(
        "3. LOADING REAL SATELLITE IMAGE"
    )
    print("=" * 78)

    try:

        import rasterio

    except ImportError:

        raise ImportError(
            "\nrasterio is required."
        )

    print(
        "Reading:"
    )

    print(
        f"  {image_path}"
    )

    with rasterio.open(
        image_path
    ) as src:

        image = src.read()

        raster_count = src.count

        height = src.height

        width = src.width

        dtype = src.dtypes

    print()
    print(
        "Raster information:"
    )

    print(
        f"  Bands  : {raster_count}"
    )

    print(
        f"  Height : {height}"
    )

    print(
        f"  Width  : {width}"
    )

    print(
        f"  Dtypes : {dtype}"
    )

    # ---------------------------------------------------------
    # Expected channels
    # ---------------------------------------------------------

    if raster_count != INPUT_CHANNELS:

        raise ValueError(
            "\nInput image channel count mismatch.\n"
            f"Expected: {INPUT_CHANNELS}\n"
            f"Found: {raster_count}\n\n"
            "NO channel will be invented or duplicated."
        )

    # ---------------------------------------------------------
    # Expected spatial size
    # ---------------------------------------------------------

    if (
        height != IMAGE_SIZE
        or
        width != IMAGE_SIZE
    ):

        raise ValueError(
            "\nInput image size mismatch.\n"
            f"Expected: "
            f"{IMAGE_SIZE} x {IMAGE_SIZE}\n"
            f"Found: {height} x {width}\n\n"
            "This inference engine does not resize "
            "the scientific input."
        )

    # ---------------------------------------------------------
    # Rasterio:
    #
    # (channels, height, width)
    #
    # Convert:
    #
    # (height, width, channels)
    # ---------------------------------------------------------

    image = np.transpose(
        image,
        (1, 2, 0)
    )

    image = np.asarray(
        image,
        dtype=np.float32
    )

    # ---------------------------------------------------------
    # STRICT NON-FINITE CHECK
    #
    # Do NOT:
    #   replace NaN
    #   replace Inf
    #   interpolate
    #   impute
    # ---------------------------------------------------------

    if not np.all(
        np.isfinite(image)
    ):

        bad_count = int(
            np.size(image)
            -
            np.isfinite(image).sum()
        )

        raise ValueError(
            "\nInput image contains "
            f"{bad_count} non-finite values.\n\n"
            "The patch is rejected.\n"
            "No imputation was performed."
        )

    print()
    print(
        "PASS: Real input image validated."
    )

    print(
        f"  Shape: {image.shape}"
    )

    print(
        "  Finite values: YES"
    )

    return image


# =====================================================================
# NORMALIZE WITH TRAIN STATISTICS
# =====================================================================

def normalize_input(
    image,
    channel_min,
    channel_max
):

    print()
    print("=" * 78)
    print(
        "4. APPLYING TRAIN-ONLY NORMALIZATION"
    )
    print("=" * 78)

    normalized = np.empty_like(
        image,
        dtype=np.float32
    )

    for channel in range(
        INPUT_CHANNELS
    ):

        minimum = channel_min[
            channel
        ]

        maximum = channel_max[
            channel
        ]

        denominator = (
            maximum - minimum
        )

        # -----------------------------------------------------
        # Constant training channel
        # -----------------------------------------------------

        if denominator == 0:

            normalized[
                :,
                :,
                channel
            ] = 0.0

        else:

            normalized[
                :,
                :,
                channel
            ] = (
                image[
                    :,
                    :,
                    channel
                ]
                - minimum
            ) / denominator

    # ---------------------------------------------------------
    # STRICT FINITE CHECK
    # ---------------------------------------------------------

    if not np.all(
        np.isfinite(normalized)
    ):

        raise ValueError(
            "\nNormalization generated "
            "non-finite values."
        )

    print(
        "PASS: TRAIN-only normalization applied."
    )

    print(
        "  TEST/input statistics were NOT calculated."
    )

    print(
        "  Normalization source: Step 98 TRAIN."
    )

    return normalized


# =====================================================================
# LOAD MODEL
# =====================================================================

def load_model():

    print()
    print("=" * 78)
    print(
        "5. LOADING FINAL STEP 98 MODEL"
    )
    print("=" * 78)

    import tensorflow as tf

    # ---------------------------------------------------------
    # Conservative CPU settings.
    # ---------------------------------------------------------

    try:

        tf.config.threading.set_intra_op_parallelism_threads(
            1
        )

        tf.config.threading.set_inter_op_parallelism_threads(
            1
        )

    except Exception:

        pass

    print(
        "Loading:"
    )

    print(
        f"  {MODEL_PATH}"
    )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print()
    print(
        "PASS: Step 98 model loaded."
    )

    print()
    print(
        "Input shape:"
    )

    print(
        f"  {model.input_shape}"
    )

    print(
        "Output shape:"
    )

    print(
        f"  {model.output_shape}"
    )

    # ---------------------------------------------------------
    # Validate input
    # ---------------------------------------------------------

    expected_input = (
        None,
        IMAGE_SIZE,
        IMAGE_SIZE,
        INPUT_CHANNELS
    )

    if tuple(
        model.input_shape
    ) != expected_input:

        raise ValueError(
            "\nUnexpected model input shape.\n"
            f"Expected: {expected_input}\n"
            f"Found: {model.input_shape}"
        )

    # ---------------------------------------------------------
    # Validate output
    # ---------------------------------------------------------

    expected_output = (
        None,
        IMAGE_SIZE,
        IMAGE_SIZE,
        NUM_CLASSES
    )

    if tuple(
        model.output_shape
    ) != expected_output:

        raise ValueError(
            "\nUnexpected model output shape.\n"
            f"Expected: {expected_output}\n"
            f"Found: {model.output_shape}"
        )

    print()
    print(
        "PASS: Model architecture verified."
    )

    return model


# =====================================================================
# RUN INFERENCE
# =====================================================================

def run_inference(
    model,
    normalized_image
):

    print()
    print("=" * 78)
    print(
        "6. RUNNING ML INFERENCE"
    )
    print("=" * 78)

    # ---------------------------------------------------------
    # Add batch dimension.
    #
    # (256,256,11)
    #
    # becomes
    #
    # (1,256,256,11)
    # ---------------------------------------------------------

    model_input = (
        normalized_image[
            np.newaxis,
            ...
        ]
    )

    print(
        "Model input:"
    )

    print(
        f"  {model_input.shape}"
    )

    # ---------------------------------------------------------
    # Prediction
    # ---------------------------------------------------------

    prediction = model.predict(
        model_input,
        verbose=0
    )

    prediction = np.asarray(
        prediction
    )

    # ---------------------------------------------------------
    # Validate prediction
    # ---------------------------------------------------------

    expected_shape = (
        1,
        IMAGE_SIZE,
        IMAGE_SIZE,
        NUM_CLASSES
    )

    if prediction.shape != expected_shape:

        raise ValueError(
            "\nUnexpected prediction shape.\n"
            f"Expected: {expected_shape}\n"
            f"Found: {prediction.shape}"
        )

    if not np.all(
        np.isfinite(prediction)
    ):

        raise ValueError(
            "\nModel prediction contains "
            "NaN/Inf values."
        )

    # ---------------------------------------------------------
    # Convert probabilities to class IDs.
    # ---------------------------------------------------------

    predicted_labels = np.argmax(
        prediction[0],
        axis=-1
    ).astype(
        np.int32
    )

    print()
    print(
        "PASS: ML inference completed."
    )

    print(
        f"  Prediction shape: {prediction.shape}"
    )

    print(
        f"  Label map shape: {predicted_labels.shape}"
    )

    return (
        prediction,
        predicted_labels
    )


# =====================================================================
# EXTRACT SARGASSUM MASK
# =====================================================================

def extract_sargassum(
    predicted_labels
):

    print()
    print("=" * 78)
    print(
        "7. EXTRACTING SARGASSUM PREDICTION"
    )
    print("=" * 78)

    # ---------------------------------------------------------
    # MARIDA Sargassum classes:
    #
    # 2
    # 3
    #
    # Treat both as Sargassum.
    # ---------------------------------------------------------

    class_2_mask = (
        predicted_labels
        == SARGASSUM_CLASSES[0]
    )

    class_3_mask = (
        predicted_labels
        == SARGASSUM_CLASSES[1]
    )

    sargassum_mask = (
        class_2_mask
        |
        class_3_mask
    )

    # ---------------------------------------------------------
    # Counts
    # ---------------------------------------------------------

    class_2_pixels = int(
        class_2_mask.sum()
    )

    class_3_pixels = int(
        class_3_mask.sum()
    )

    sargassum_pixels = int(
        sargassum_mask.sum()
    )

    total_pixels = int(
        predicted_labels.size
    )

    if total_pixels > 0:

        sargassum_percentage = (
            sargassum_pixels
            /
            total_pixels
            *
            100.0
        )

    else:

        sargassum_percentage = 0.0

    print(
        "Sargassum classes:"
    )

    print(
        f"  Class 2 pixels: "
        f"{class_2_pixels}"
    )

    print(
        f"  Class 3 pixels: "
        f"{class_3_pixels}"
    )

    print(
        f"  Total Sargassum pixels: "
        f"{sargassum_pixels}"
    )

    print(
        f"  Total image pixels: "
        f"{total_pixels}"
    )

    print(
        f"  Sargassum percentage: "
        f"{sargassum_percentage:.6f}%"
    )

    # ---------------------------------------------------------
    # Status
    # ---------------------------------------------------------

    if sargassum_pixels > 0:

        status = (
            "SARGASSUM_DETECTED"
        )

    else:

        status = (
            "NO_SARGASSUM_DETECTED"
        )

    print()
    print(
        f"Prediction status: {status}"
    )

    return (
        sargassum_mask,
        status,
        class_2_pixels,
        class_3_pixels,
        sargassum_pixels,
        total_pixels,
        sargassum_percentage
    )


# =====================================================================
# CLASS COUNTS
# =====================================================================

def calculate_class_counts(
    predicted_labels
):

    counts = {}

    for class_id in range(
        NUM_CLASSES
    ):

        counts[
            str(class_id)
        ] = int(
            np.sum(
                predicted_labels
                == class_id
            )
        )

    return counts


# =====================================================================
# SAVE CLASS COUNTS
# =====================================================================

def save_class_counts(
    class_counts
):

    with open(
        CLASS_COUNTS_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(
            f
        )

        writer.writerow(
            [
                "class_id",
                "pixel_count"
            ]
        )

        for class_id in range(
            NUM_CLASSES
        ):

            writer.writerow(
                [
                    class_id,
                    class_counts[
                        str(class_id)
                    ]
                ]
            )

    print()
    print(
        "CLASS COUNTS SAVED:"
    )

    print(
        f"  {CLASS_COUNTS_CSV}"
    )


# =====================================================================
# SAVE NUMPY ARRAYS
# =====================================================================

def save_prediction_arrays(
    predicted_labels,
    sargassum_mask
):

    np.save(
        PREDICTED_LABELS_NPY,
        predicted_labels
    )

    np.save(
        SARGASSUM_MASK_NPY,
        sargassum_mask.astype(
            np.uint8
        )
    )

    print()
    print(
        "PREDICTION ARRAYS SAVED:"
    )

    print(
        f"  {PREDICTED_LABELS_NPY}"
    )

    print(
        f"  {SARGASSUM_MASK_NPY}"
    )


# =====================================================================
# SAVE JSON RESULT
# =====================================================================

def save_result(
    image_path,
    patch_id,
    status,
    class_2_pixels,
    class_3_pixels,
    sargassum_pixels,
    total_pixels,
    sargassum_percentage,
    class_counts
):

    result = {

        "step": 100,

        "status": status,

        "inference_only": True,

        "patch_id": patch_id,

        "input": {

            "image_path": str(
                image_path
            ),

            "image_size": [
                IMAGE_SIZE,
                IMAGE_SIZE
            ],

            "input_channels": (
                INPUT_CHANNELS
            ),

            "total_pixels": (
                total_pixels
            ),
        },

        "model": {

            "model_path": str(
                MODEL_PATH
            ),

            "model_version": (
                "step98"
            ),

            "input_shape": [
                None,
                IMAGE_SIZE,
                IMAGE_SIZE,
                INPUT_CHANNELS
            ],

            "output_shape": [
                None,
                IMAGE_SIZE,
                IMAGE_SIZE,
                NUM_CLASSES
            ],

            "num_classes": (
                NUM_CLASSES
            ),

            "sargassum_classes": list(
                SARGASSUM_CLASSES
            ),
        },

        "prediction": {

            "class_2_pixels": (
                class_2_pixels
            ),

            "class_3_pixels": (
                class_3_pixels
            ),

            "sargassum_pixels": (
                sargassum_pixels
            ),

            "sargassum_percentage": (
                sargassum_percentage
            ),

            "class_counts": (
                class_counts
            ),
        },

        "normalization": {

            "source": (
                "Step 98 TRAIN-only "
                "normalization"
            ),

            "path": str(
                NORMALIZATION_PATH
            ),

            "test_statistics_calculated": (
                False
            ),
        },

        "scientific_safeguards": {

            "read_only": True,

            "inference_only": True,

            "retraining": False,

            "synthetic_values": False,

            "synthetic_labels": False,

            "imputation": False,

            "interpolation": False,

            "spatial_averaging": False,

            "temporal_interpolation": False,

            "environmental_values_created": False,

            "marida_modified": False,

            "test_normalization_calculation": False,

            "test_data_leakage": False,
        },

        "outputs": {

            "result_json": str(
                INFERENCE_RESULT_JSON
            ),

            "predicted_labels": str(
                PREDICTED_LABELS_NPY
            ),

            "sargassum_mask": str(
                SARGASSUM_MASK_NPY
            ),

            "class_counts": str(
                CLASS_COUNTS_CSV
            ),
        },
    }

    with open(
        INFERENCE_RESULT_JSON,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=2
        )

    print()
    print(
        "INFERENCE RESULT SAVED:"
    )

    print(
        f"  {INFERENCE_RESULT_JSON}"
    )

    return result


# =====================================================================
# FINAL STATUS
# =====================================================================

def print_final_status(
    result
):

    print()
    print("=" * 78)
    print(
        "8. STEP 100 STATUS"
    )
    print("=" * 78)

    print()
    print(
        f"STATUS: {result['status']}"
    )

    print()
    print(
        "Prediction:"
    )

    print(
        f"  Class 2 pixels: "
        f"{result['prediction']['class_2_pixels']}"
    )

    print(
        f"  Class 3 pixels: "
        f"{result['prediction']['class_3_pixels']}"
    )

    print(
        f"  Sargassum pixels: "
        f"{result['prediction']['sargassum_pixels']}"
    )

    print(
        f"  Sargassum percentage: "
        f"{result['prediction']['sargassum_percentage']:.6f}%"
    )

    print()
    print(
        "Scientific safeguards:"
    )

    print(
        "  Inference only             YES"
    )

    print(
        "  Retraining                NO"
    )

    print(
        "  Synthetic values          NO"
    )

    print(
        "  Synthetic labels          NO"
    )

    print(
        "  Imputation                NO"
    )

    print(
        "  Interpolation             NO"
    )

    print(
        "  Spatial averaging         NO"
    )

    print(
        "  Temporal interpolation    NO"
    )

    print(
        "  Environmental values      NO"
    )

    print(
        "  MARIDA modified           NO"
    )

    print(
        "  Test normalization        NO"
    )

    print(
        "  Test-data leakage         NO"
    )

    print()
    print(
        "Step 100 outputs:"
    )

    print(
        f"  {INFERENCE_RESULT_JSON}"
    )

    print(
        f"  {PREDICTED_LABELS_NPY}"
    )

    print(
        f"  {SARGASSUM_MASK_NPY}"
    )

    print(
        f"  {CLASS_COUNTS_CSV}"
    )

    print()
    print(
        "STEP 100 COMPLETE"
    )


# =====================================================================
# MAIN
# =====================================================================

def main():

    print_header()

    args = parse_arguments()

    image_path = Path(
        args.image
    ).resolve()

    # ---------------------------------------------------------
    # Patch ID
    # ---------------------------------------------------------

    if args.patch_id:

        patch_id = args.patch_id

    else:

        patch_id = image_path.stem

        if patch_id.startswith(
            "S2_"
        ):

            patch_id = patch_id[3:]

    print()
    print(
        "Input patch ID:"
    )

    print(
        f"  {patch_id}"
    )

    # ---------------------------------------------------------
    # Required files.
    # ---------------------------------------------------------

    check_required_files(
        image_path
    )

    # ---------------------------------------------------------
    # TRAIN normalization.
    # ---------------------------------------------------------

    channel_min, channel_max = (
        load_train_normalization()
    )

    # ---------------------------------------------------------
    # Real image.
    # ---------------------------------------------------------

    image = load_input_image(
        image_path
    )

    # ---------------------------------------------------------
    # Normalize.
    # ---------------------------------------------------------

    normalized_image = (
        normalize_input(
            image,
            channel_min,
            channel_max
        )
    )

    # ---------------------------------------------------------
    # Model.
    # ---------------------------------------------------------

    model = load_model()

    # ---------------------------------------------------------
    # Inference.
    # ---------------------------------------------------------

    (
        prediction,
        predicted_labels
    ) = run_inference(
        model,
        normalized_image
    )

    # ---------------------------------------------------------
    # Sargassum extraction.
    # ---------------------------------------------------------

    (
        sargassum_mask,
        status,
        class_2_pixels,
        class_3_pixels,
        sargassum_pixels,
        total_pixels,
        sargassum_percentage
    ) = extract_sargassum(
        predicted_labels
    )

    # ---------------------------------------------------------
    # Class counts.
    # ---------------------------------------------------------

    class_counts = (
        calculate_class_counts(
            predicted_labels
        )
    )

    # ---------------------------------------------------------
    # Save outputs.
    # ---------------------------------------------------------

    save_prediction_arrays(
        predicted_labels,
        sargassum_mask
    )

    save_class_counts(
        class_counts
    )

    # ---------------------------------------------------------
    # Save JSON.
    # ---------------------------------------------------------

    result = save_result(
        image_path,
        patch_id,
        status,
        class_2_pixels,
        class_3_pixels,
        sargassum_pixels,
        total_pixels,
        sargassum_percentage,
        class_counts
    )

    # ---------------------------------------------------------
    # Final.
    # ---------------------------------------------------------

    print_final_status(
        result
    )


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print()
        print(
            "STEP 100 INTERRUPTED BY USER."
        )

        sys.exit(1)

    except Exception as e:

        print()
        print("=" * 78)
        print(
            "STEP 100 FAILED"
        )
        print("=" * 78)

        print()
        print(
            f"ERROR: {e}"
        )

        print()
        print(
            "TRACEBACK:"
        )

        traceback.print_exc()

        sys.exit(1)