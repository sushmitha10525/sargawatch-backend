"""
======================================================================
SARGAWATCH STEP 90
MARIDA PREPROCESSING + MODEL TRAINING PROVENANCE AUDIT
======================================================================

PURPOSE
-------
Determine whether the preprocessing used by STEP 87 during the
independent TRAIN/VALIDATION learning check is compatible with the
preprocessing that was used to train the STEP 86 MARIDA model.

This step is a READ-ONLY PROVENANCE AUDIT.

The purpose is to identify a possible preprocessing mismatch before
any decision is made to retrain the model.

IMPORTANT
---------
STEP 90 DOES NOT RETRAIN THE MODEL.

STEP 90 DOES NOT MODIFY THE STEP 86 MODEL.

STEP 90 DOES NOT MODIFY MARIDA.

STEP 90 DOES NOT USE THE OFFICIAL TEST IMAGES.

STEP 90 DOES NOT PREDICT THE OFFICIAL TEST SET.

STEP 90 DOES NOT TUNE THE TEST THRESHOLD.

STEP 90 DOES NOT OPTIMIZE ANY MODEL PARAMETER.

SCIENTIFIC SAFETY
-----------------
    READ-ONLY AUDIT
    REAL MARIDA DATA ONLY
    STEP 86 MODEL ONLY
    STEP 70 MANIFEST ONLY
    STEP 87 PROVENANCE ONLY
    NO TEST IMAGE DECODING
    NO TEST MASK DECODING
    NO TEST PREDICTION
    NO TEST METRICS
    NO TEST THRESHOLD TUNING
    NO RETRAINING
    NO MODEL WEIGHT CHANGES
    NO SYNTHETIC VALUES
    NO ARTIFICIAL LABELS
    NO IMPUTATION
    NO INTERPOLATION
    NO SPATIAL AVERAGING
    NO TEMPORAL INTERPOLATION
    NO MARIDA MODIFICATION

AUDIT QUESTIONS
---------------
1. Does the STEP 86 model have the expected input shape?
2. Does the STEP 86 model have the expected output shape?
3. Does the STEP 86 model contain preprocessing layers?
4. What preprocessing-related layers are present?
5. What normalization-related configuration can be identified?
6. What loss configuration is stored in the model?
7. What optimizer configuration is stored, if available?
8. What metrics/configuration are stored, if available?
9. Does STEP 87 use TRAIN-only global per-channel min-max scaling?
10. Is STEP 87's normalization documented?
11. Does the STEP 86 model itself appear to contain normalization?
12. Does the model contain Rescaling / Normalization layers?
13. Is there evidence of preprocessing embedded in the model?
14. Is there evidence of possible preprocessing mismatch?
15. Are TRAIN and VALIDATION preprocessing rules identical except
    for TRAIN-only fitting of statistics?
16. Is TEST completely untouched?

IMPORTANT INTERPRETATION
------------------------
This audit does NOT prove how STEP 86 was originally trained if the
original training script/configuration is unavailable.

It only determines what can be established from:

    STEP 86 MODEL
    STEP 70 MANIFEST
    STEP 87 SCRIPT / OUTPUTS
    MODEL ARCHITECTURE
    MODEL CONFIGURATION
    AVAILABLE TRAINING METADATA

If original STEP 86 training provenance is unavailable, the result
must explicitly say:

    TRAINING_PREPROCESSING_PROVENANCE_NOT_FULLY_RECOVERABLE

rather than inventing a preprocessing method.

======================================================================
"""


# ======================================================================
# IMPORTS
# ======================================================================

import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import gc
import json
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import tensorflow as tf
from tensorflow import keras


# ======================================================================
# BASE PATH
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent


# ======================================================================
# INPUT PATHS
# ======================================================================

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


STEP87_SUMMARY_PATH = (
    BASE_DIR
    / "processed_data"
    / "step87_marida"
    / "step87_learning_check_summary.json"
)


STEP87_AUDIT_PATH = (
    BASE_DIR
    / "processed_data"
    / "step87_marida"
    / "step87_learning_check_audit.json"
)


STEP87_REJECTION_PATH = (
    BASE_DIR
    / "processed_data"
    / "step87_marida"
    / "step87_rejected_patches.csv"
)


STEP87_RESULTS_PATH = (
    BASE_DIR
    / "processed_data"
    / "step87_marida"
    / "step87_patch_results.csv"
)


STEP87_CLASS_DISTRIBUTION_PATH = (
    BASE_DIR
    / "processed_data"
    / "step87_marida"
    / "step87_class_distribution.csv"
)


# ======================================================================
# OUTPUT DIRECTORY
# ======================================================================

OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "step90_marida"
)


# ======================================================================
# OUTPUT FILES
# ======================================================================

SUMMARY_PATH = (
    OUTPUT_DIR
    / "step90_preprocessing_provenance_summary.json"
)


AUDIT_PATH = (
    OUTPUT_DIR
    / "step90_preprocessing_provenance_audit.json"
)


MODEL_CONFIG_PATH = (
    OUTPUT_DIR
    / "step90_model_configuration.json"
)


LAYER_PATH = (
    OUTPUT_DIR
    / "step90_model_layers.csv"
)


PREPROCESSING_PATH = (
    OUTPUT_DIR
    / "step90_preprocessing_analysis.csv"
)


PROVENANCE_PATH = (
    OUTPUT_DIR
    / "step90_training_provenance_analysis.csv"
)


SAFETY_PATH = (
    OUTPUT_DIR
    / "step90_scientific_safety_audit.csv"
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

EXPECTED_INPUT_SHAPE = (
    None,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    INPUT_CHANNELS,
)

EXPECTED_OUTPUT_SHAPE = (
    None,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NUM_CLASSES,
)


SEED = 90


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
# CPU SETTINGS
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
# SAFE JSON CONVERSION
# ----------------------------------------------------------------------

def json_safe(value):

    if value is None:

        return None


    if isinstance(
        value,
        (
            str,
            int,
            float,
            bool,
        ),
    ):

        if isinstance(value, float):

            if not np.isfinite(value):

                return str(value)

        return value


    if isinstance(
        value,
        np.ndarray,
    ):

        return [
            json_safe(x)
            for x in value.tolist()
        ]


    if isinstance(
        value,
        (
            list,
            tuple,
        ),
    ):

        return [
            json_safe(x)
            for x in value
        ]


    if isinstance(
        value,
        dict,
    ):

        return {
            str(k):
                json_safe(v)

            for k, v in value.items()
        }


    try:

        return float(value)

    except Exception:

        return str(value)


# ----------------------------------------------------------------------
# CLASS NAME
# ----------------------------------------------------------------------

def class_name_from_id(class_id):

    mapping = {

        0: "Class_0",

        1: "Class_1",

        2: "Dense_Sargassum",

        3: "Sparse_Sargassum",

        4: "Class_4",

        5: "Class_5",

        6: "Class_6",

        7: "Class_7",

        8: "Class_8",

        9: "Class_9",

        10: "Class_10",

        11: "Class_11",

        12: "Class_12",

        13: "Class_13",

        14: "Class_14",

        15: "Class_15",
    }

    return mapping.get(
        int(class_id),
        f"Class_{class_id}",
    )


# ======================================================================
# START
# ======================================================================

banner(
    "SARGAWATCH STEP 90"
)

print(
    "MARIDA PREPROCESSING + MODEL "
    "TRAINING PROVENANCE AUDIT"
)


# ======================================================================
# SCIENTIFIC SAFETY
# ======================================================================

banner(
    "SCIENTIFIC SAFETY MODE"
)


print(
    "  READ-ONLY AUDIT"
)

print(
    "  STEP 86 MODEL ONLY"
)

print(
    "  STEP 70 MANIFEST ONLY"
)

print(
    "  STEP 87 PROVENANCE ONLY"
)

print(
    "  TEST IMAGE MEMBERS WILL NOT BE READ"
)

print(
    "  TEST MASK MEMBERS WILL NOT BE READ"
)

print(
    "  TEST WILL NOT BE PREDICTED"
)

print(
    "  TEST WILL NOT BE USED FOR METRICS"
)

print(
    "  TEST THRESHOLD WILL NOT BE TOUCHED"
)

print(
    "  NO RETRAINING"
)

print(
    "  NO MODEL MODIFICATION"
)

print(
    "  NO SYNTHETIC VALUES"
)

print(
    "  NO ARTIFICIAL LABELS"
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


# ======================================================================
# OUTPUT DIRECTORY
# ======================================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ======================================================================
# INPUT CHECK
# ======================================================================

banner(
    "1. CHECKING STEP 90 INPUTS"
)


required_inputs = {

    "STEP70_MANIFEST":
        MANIFEST_PATH,

    "MARIDA_ARCHIVE":
        MARIDA_ZIP,

    "STEP86_MODEL":
        STEP86_MODEL_PATH,

    "STEP87_SUMMARY":
        STEP87_SUMMARY_PATH,

    "STEP87_AUDIT":
        STEP87_AUDIT_PATH,

    "STEP87_RESULTS":
        STEP87_RESULTS_PATH,

    "STEP87_CLASS_DISTRIBUTION":
        STEP87_CLASS_DISTRIBUTION_PATH,
}


input_status = {}


for name, path in required_inputs.items():

    exists = path.exists()

    input_status[name] = bool(exists)

    if exists:

        print(
            f"PASS: {name}"
        )

        print(
            f"      {path}"
        )

    else:

        print(
            f"WARNING: {name} missing"
        )

        print(
            f"         {path}"
        )


if not MANIFEST_PATH.exists():

    raise FileNotFoundError(
        f"Required STEP 70 manifest missing:\n"
        f"{MANIFEST_PATH}"
    )


if not MARIDA_ZIP.exists():

    raise FileNotFoundError(
        f"Required MARIDA archive missing:\n"
        f"{MARIDA_ZIP}"
    )


if not STEP86_MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Required STEP 86 model missing:\n"
        f"{STEP86_MODEL_PATH}"
    )


# ======================================================================
# FILE HASHES
# ======================================================================

banner(
    "2. INPUT FILE INTEGRITY"
)


model_sha256 = sha256_file(
    STEP86_MODEL_PATH
)


print(
    "STEP 86 model SHA256:"
)

print(
    model_sha256
)


manifest_sha256 = sha256_file(
    MANIFEST_PATH
)


print()

print(
    "STEP 70 manifest SHA256:"
)

print(
    manifest_sha256
)


# ======================================================================
# LOAD MANIFEST
# ======================================================================

banner(
    "3. LOADING STEP 70 MANIFEST"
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

    column

    for column in required_columns

    if column not in manifest.columns

]


if missing_columns:

    raise RuntimeError(
        "Manifest missing required columns: "
        f"{missing_columns}"
    )


print(
    "PASS: Required manifest columns found."
)


# ======================================================================
# SPLIT NORMALIZATION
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
        "Manifest contains neither "
        "'split' nor '_normalized_split'."
    )


# ======================================================================
# SPLIT COUNTS
# ======================================================================

train_df = manifest[
    manifest["split"] == "train"
].copy()


validation_df = manifest[
    manifest["split"] == "validation"
].copy()


test_df = manifest[
    manifest["split"] == "test"
].copy()


banner(
    "4. OFFICIAL SPLIT COUNTS"
)


print(
    f"TRAIN       : {len(train_df)}"
)

print(
    f"VALIDATION  : {len(validation_df)}"
)

print(
    f"TEST        : {len(test_df)}"
)


# ======================================================================
# EXPECTED OFFICIAL COUNTS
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
# PATCH ID DISJOINTNESS
# ======================================================================

banner(
    "5. SPLIT DISJOINTNESS"
)


train_ids = set(
    train_df["patch_id"].astype(str)
)


validation_ids = set(
    validation_df["patch_id"].astype(str)
)


test_ids = set(
    test_df["patch_id"].astype(str)
)


train_validation_overlap = (
    train_ids & validation_ids
)


train_test_overlap = (
    train_ids & test_ids
)


validation_test_overlap = (
    validation_ids & test_ids
)


if train_validation_overlap:

    raise RuntimeError(
        "TRAIN / VALIDATION patch IDs overlap."
    )


if train_test_overlap:

    raise RuntimeError(
        "TRAIN / TEST patch IDs overlap."
    )


if validation_test_overlap:

    raise RuntimeError(
        "VALIDATION / TEST patch IDs overlap."
    )


print(
    "PASS: TRAIN / VALIDATION / TEST "
    "patch IDs are disjoint."
)


# ======================================================================
# TEST SAFETY
# ======================================================================

banner(
    "6. OFFICIAL TEST SAFETY"
)


print(
    "TEST count is checked only."
)

print(
    "TEST image members are NOT decoded."
)

print(
    "TEST mask members are NOT decoded."
)

print(
    "TEST is NOT predicted."
)

print(
    "TEST is NOT optimized."
)

print(
    "TEST threshold is NOT tuned."
)


# ======================================================================
# LOAD STEP 87 OUTPUTS
# ======================================================================

banner(
    "7. LOADING STEP 87 PROVENANCE"
)


step87_summary = {}

step87_audit = {}

step87_results = pd.DataFrame()

step87_class_distribution = (
    pd.DataFrame()
)


if STEP87_SUMMARY_PATH.exists():

    with open(
        STEP87_SUMMARY_PATH,
        "r",
        encoding="utf-8",
    ) as f:

        step87_summary = json.load(f)


    print(
        "PASS: STEP 87 summary loaded."
    )


else:

    print(
        "WARNING: STEP 87 summary unavailable."
    )


if STEP87_AUDIT_PATH.exists():

    with open(
        STEP87_AUDIT_PATH,
        "r",
        encoding="utf-8",
    ) as f:

        step87_audit = json.load(f)


    print(
        "PASS: STEP 87 audit loaded."
    )


else:

    print(
        "WARNING: STEP 87 audit unavailable."
    )


if STEP87_RESULTS_PATH.exists():

    step87_results = pd.read_csv(
        STEP87_RESULTS_PATH
    )


    print(
        "PASS: STEP 87 patch results loaded."
    )

    print(
        f"      Rows: {len(step87_results)}"
    )


if STEP87_CLASS_DISTRIBUTION_PATH.exists():

    step87_class_distribution = (
        pd.read_csv(
            STEP87_CLASS_DISTRIBUTION_PATH
        )
    )


    print(
        "PASS: STEP 87 class distribution loaded."
    )


# ======================================================================
# STEP 87 NORMALIZATION PROVENANCE
# ======================================================================

banner(
    "8. STEP 87 NORMALIZATION PROVENANCE"
)


step87_normalization_source = (
    step87_audit.get(
        "normalization_source",
        "NOT_AVAILABLE",
    )
)


print(
    "STEP 87 normalization source:"
)

print(
    f"  {step87_normalization_source}"
)


step87_normalization_train_only = (
    step87_normalization_source
    ==
    "VALID_REAL_TRAIN_PATCHES_ONLY"
)


print()

print(
    "TRAIN-only normalization:"
)

print(
    f"  {step87_normalization_train_only}"
)


# ======================================================================
# LOAD MODEL
# ======================================================================

banner(
    "9. LOADING STEP 86 MODEL"
)


print(
    "Loading STEP 86 model with compile=False."
)


model = keras.models.load_model(
    STEP86_MODEL_PATH,
    compile=False,
)


print(
    "PASS: STEP 86 model loaded."
)


# ======================================================================
# MODEL SHAPE
# ======================================================================

banner(
    "10. MODEL SHAPE AUDIT"
)


print(
    f"Model input shape  : {model.input_shape}"
)

print(
    f"Model output shape : {model.output_shape}"
)

print(
    f"Model parameters   : {model.count_params():,}"
)


input_shape_correct = (
    model.input_shape
    ==
    EXPECTED_INPUT_SHAPE
)


output_shape_correct = (
    model.output_shape
    ==
    EXPECTED_OUTPUT_SHAPE
)


print()

print(
    f"Input shape correct  : "
    f"{input_shape_correct}"
)


print(
    f"Output shape correct : "
    f"{output_shape_correct}"
)


if not input_shape_correct:

    raise RuntimeError(
        "STEP 86 model input shape is incompatible "
        "with expected 256x256x11 input."
    )


if not output_shape_correct:

    raise RuntimeError(
        "STEP 86 model output shape is incompatible "
        "with expected 256x256x16 output."
    )


print(
    "PASS: Model input/output architecture "
    "matches expected configuration."
)


# ======================================================================
# MODEL CONFIGURATION
# ======================================================================

banner(
    "11. EXTRACTING MODEL CONFIGURATION"
)


try:

    model_config = model.get_config()

except Exception as exc:

    model_config = {

        "configuration_error":
            str(exc),

    }


with open(
    MODEL_CONFIG_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        json_safe(model_config),
        f,
        indent=2,
    )


print(
    "Model configuration saved:"
)

print(
    MODEL_CONFIG_PATH
)


# ======================================================================
# MODEL LAYER AUDIT
# ======================================================================

banner(
    "12. MODEL LAYER AUDIT"
)


layer_records = []


for index, layer in enumerate(
    model.layers
):

    config = {}

    try:

        config = layer.get_config()

    except Exception:

        config = {}


    layer_class = (
        layer.__class__.__name__
    )


    trainable = bool(
        getattr(
            layer,
            "trainable",
            False,
        )
    )


    input_shape = None

    output_shape = None


    try:

        input_shape = (
            json_safe(
                layer.input_shape
            )
        )

    except Exception:

        pass


    try:

        output_shape = (
            json_safe(
                layer.output_shape
            )
        )

    except Exception:

        pass


    records = {

        "layer_index":
            int(index),

        "layer_name":
            str(layer.name),

        "layer_class":
            layer_class,

        "trainable":
            trainable,

        "input_shape":
            json.dumps(
                input_shape
            ),

        "output_shape":
            json.dumps(
                output_shape
            ),

        "configuration":
            json.dumps(
                json_safe(config)
            ),
    }


    layer_records.append(
        records
    )


layer_df = pd.DataFrame(
    layer_records
)


layer_df.to_csv(
    LAYER_PATH,
    index=False,
)


print(
    f"Total model layers : "
    f"{len(layer_df)}"
)


print()

print(
    layer_df[
        [
            "layer_index",
            "layer_name",
            "layer_class",
            "trainable",
        ]
    ].to_string(
        index=False
    )
)


# ======================================================================
# PREPROCESSING LAYER DETECTION
# ======================================================================

banner(
    "13. EMBEDDED PREPROCESSING AUDIT"
)


preprocessing_keywords = [

    "Normalization",

    "Rescaling",

    "CenterCrop",

    "RandomFlip",

    "RandomRotation",

    "RandomZoom",

    "RandomContrast",

    "RandomBrightness",

    "RandomTranslation",

    "RandomCrop",

    "Resizing",

]


preprocessing_layer_records = []


for _, row in layer_df.iterrows():

    layer_class = str(
        row["layer_class"]
    )


    matched_keywords = [

        keyword

        for keyword in preprocessing_keywords

        if keyword.lower()
        in
        layer_class.lower()

    ]


    if matched_keywords:

        preprocessing_layer_records.append(
            {
                "layer_name":
                    row["layer_name"],

                "layer_class":
                    layer_class,

                "matched_keywords":
                    ",".join(
                        matched_keywords
                    ),
            }
        )


embedded_preprocessing_found = (
    len(
        preprocessing_layer_records
    )
    >
    0
)


print(
    "Embedded preprocessing layers found:"
)

print(
    f"  {embedded_preprocessing_found}"
)


if embedded_preprocessing_found:

    for record in (
        preprocessing_layer_records
    ):

        print(
            f"  {record['layer_name']} "
            f"({record['layer_class']})"
        )

else:

    print(
        "  None detected."
    )


# ======================================================================
# NORMALIZATION LAYER DETAIL
# ======================================================================

banner(
    "14. NORMALIZATION LAYER DETAIL"
)


normalization_layers = []


for layer in model.layers:

    layer_class = (
        layer.__class__.__name__
    )


    if (
        "Normalization"
        in
        layer_class
    ):

        config = {}


        try:

            config = layer.get_config()

        except Exception:

            pass


        normalization_layers.append(
            {
                "name":
                    layer.name,

                "class":
                    layer_class,

                "config":
                    json_safe(
                        config
                    ),
            }
        )


if normalization_layers:

    print(
        "MODEL CONTAINS KERAS "
        "NORMALIZATION LAYER(S)."
    )


    for item in normalization_layers:

        print()

        print(
            f"Layer : {item['name']}"
        )

        print(
            f"Class : {item['class']}"
        )

        print(
            "Config:"
        )

        print(
            json.dumps(
                item["config"],
                indent=2,
            )
        )


else:

    print(
        "No Keras Normalization layer "
        "detected in the model."
    )


# ======================================================================
# RESCALING LAYER DETAIL
# ======================================================================

banner(
    "15. RESCALING LAYER DETAIL"
)


rescaling_layers = []


for layer in model.layers:

    layer_class = (
        layer.__class__.__name__
    )


    if (
        "Rescaling"
        in
        layer_class
    ):

        config = {}


        try:

            config = layer.get_config()

        except Exception:

            pass


        rescaling_layers.append(
            {
                "name":
                    layer.name,

                "class":
                    layer_class,

                "config":
                    json_safe(
                        config
                    ),
            }
        )


if rescaling_layers:

    print(
        "MODEL CONTAINS RESCALING LAYER(S)."
    )


    for item in rescaling_layers:

        print()

        print(
            f"Layer : {item['name']}"
        )

        print(
            json.dumps(
                item["config"],
                indent=2,
            )
        )

else:

    print(
        "No Keras Rescaling layer "
        "detected in the model."
    )


# ======================================================================
# TRAINABLE LAYER COUNT
# ======================================================================

banner(
    "16. TRAINABLE PARAMETER AUDIT"
)


trainable_layers = [

    layer

    for layer in model.layers

    if getattr(
        layer,
        "trainable",
        False,
    )

]


non_trainable_layers = [

    layer

    for layer in model.layers

    if not getattr(
        layer,
        "trainable",
        False,
    )

]


print(
    f"Trainable layers     : "
    f"{len(trainable_layers)}"
)


print(
    f"Non-trainable layers : "
    f"{len(non_trainable_layers)}"
)


print(
    f"Total parameters     : "
    f"{model.count_params():,}"
)


# ======================================================================
# MODEL COMPILE / TRAINING CONFIGURATION
# ======================================================================

banner(
    "17. MODEL TRAINING CONFIGURATION"
)


training_config = {

    "optimizer":
        None,

    "loss":
        None,

    "metrics":
        None,

    "weighted_metrics":
        None,

}


# ----------------------------------------------------------------------
# Optimizer
# ----------------------------------------------------------------------

try:

    if hasattr(
        model,
        "optimizer",
    ):

        optimizer = model.optimizer

        if optimizer is not None:

            training_config[
                "optimizer"
            ] = {

                "class":
                    optimizer.__class__.__name__,

                "config":
                    json_safe(
                        optimizer.get_config()
                    ),

            }

except Exception as exc:

    training_config[
        "optimizer"
    ] = {

        "error":
            str(exc),

    }


# ----------------------------------------------------------------------
# Loss
# ----------------------------------------------------------------------

try:

    if hasattr(
        model,
        "loss",
    ):

        loss_value = model.loss

        if callable(loss_value):

            training_config[
                "loss"
            ] = str(
                loss_value
            )

        else:

            training_config[
                "loss"
            ] = json_safe(
                loss_value
            )

except Exception as exc:

    training_config[
        "loss"
    ] = {

        "error":
            str(exc),

    }


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------

try:

    if hasattr(
        model,
        "metrics",
    ):

        metric_names = []


        for metric in model.metrics:

            try:

                metric_names.append(
                    metric.name
                )

            except Exception:

                metric_names.append(
                    str(metric)
                )


        training_config[
            "metrics"
        ] = metric_names

except Exception as exc:

    training_config[
        "metrics"
    ] = {

        "error":
            str(exc),

    }


# ----------------------------------------------------------------------
# Weighted metrics
# ----------------------------------------------------------------------

try:

    if hasattr(
        model,
        "weighted_metrics",
    ):

        training_config[
            "weighted_metrics"
        ] = json_safe(
            model.weighted_metrics
        )

except Exception as exc:

    training_config[
        "weighted_metrics"
    ] = {

        "error":
            str(exc),

    }


print(
    json.dumps(
        json_safe(
            training_config
        ),
        indent=2,
    )
)


# ======================================================================
# MODEL OUTPUT ACTIVATION AUDIT
# ======================================================================

banner(
    "18. OUTPUT ACTIVATION AUDIT"
)


output_layer = model.layers[-1]


output_layer_class = (
    output_layer.__class__.__name__
)


output_layer_config = {}


try:

    output_layer_config = (
        output_layer.get_config()
    )

except Exception:

    pass


print(
    f"Output layer name  : "
    f"{output_layer.name}"
)


print(
    f"Output layer class : "
    f"{output_layer_class}"
)


print(
    "Output layer config:"
)


print(
    json.dumps(
        json_safe(
            output_layer_config
        ),
        indent=2,
    )
)


output_activation = (
    output_layer_config.get(
        "activation",
        "NOT_EXPLICITLY_AVAILABLE",
    )
)


print()

print(
    f"Output activation : "
    f"{output_activation}"
)


# ======================================================================
# MODEL INPUT CONFIGURATION
# ======================================================================

banner(
    "19. MODEL INPUT CONFIGURATION"
)


model_input_info = {

    "input_shape":
        json_safe(
            model.input_shape
        ),

    "input_dtype":
        None,

    "input_name":
        None,

    "input_channels":
        INPUT_CHANNELS,

}


try:

    model_input_info[
        "input_dtype"
    ] = str(
        model.inputs[0].dtype
    )

except Exception:

    pass


try:

    model_input_info[
        "input_name"
    ] = str(
        model.inputs[0].name
    )

except Exception:

    pass


print(
    json.dumps(
        model_input_info,
        indent=2,
    )
)


# ======================================================================
# STEP 87 PATCH RESULT AUDIT
# ======================================================================

banner(
    "20. STEP 87 LEARNING CHECK AUDIT"
)


step87_learning_fields = {

    "train_f1":
        step87_summary.get(
            "train_f1",
            None,
        ),

    "validation_f1":
        step87_summary.get(
            "validation_f1",
            None,
        ),

    "train_iou":
        step87_summary.get(
            "train_iou",
            None,
        ),

    "validation_iou":
        step87_summary.get(
            "validation_iou",
            None,
        ),

    "train_precision":
        step87_summary.get(
            "train_precision",
            None,
        ),

    "validation_precision":
        step87_summary.get(
            "validation_precision",
            None,
        ),

    "train_recall":
        step87_summary.get(
            "train_recall",
            None,
        ),

    "validation_recall":
        step87_summary.get(
            "validation_recall",
            None,
        ),

    "learning_signal":
        step87_summary.get(
            "learning_signal",
            "NOT_AVAILABLE",
        ),

    "scientific_validation_status":
        step87_summary.get(
            "scientific_validation_status",
            "NOT_AVAILABLE",
        ),

}


print(
    json.dumps(
        json_safe(
            step87_learning_fields
        ),
        indent=2,
    )
)


# ======================================================================
# STEP 87 PATCH STATISTICS
# ======================================================================

step87_patch_statistics = {

    "rows":
        int(
            len(step87_results)
        ),

    "columns":
        list(
            step87_results.columns
        ),

}


if not step87_results.empty:

    if "split" in step87_results.columns:

        step87_patch_statistics[
            "splits"
        ] = (
            step87_results[
                "split"
            ]
            .astype(str)
            .value_counts()
            .to_dict()
        )


    if (
        "true_sargassum_pixels"
        in
        step87_results.columns
    ):

        step87_patch_statistics[
            "true_sargassum_pixels"
        ] = int(
            step87_results[
                "true_sargassum_pixels"
            ].sum()
        )


    if (
        "predicted_sargassum_pixels"
        in
        step87_results.columns
    ):

        step87_patch_statistics[
            "predicted_sargassum_pixels"
        ] = int(
            step87_results[
                "predicted_sargassum_pixels"
            ].sum()
        )


print()

print(
    json.dumps(
        json_safe(
            step87_patch_statistics
        ),
        indent=2,
    )
)


# ======================================================================
# PREPROCESSING COMPARISON
# ======================================================================

banner(
    "21. PREPROCESSING COMPATIBILITY ANALYSIS"
)


# ----------------------------------------------------------------------
# STEP 87 preprocessing
# ----------------------------------------------------------------------

step87_preprocessing_method = (
    "TRAIN_ONLY_GLOBAL_CHANNEL_MIN_MAX"
)


step87_formula = (
    "(x - TRAIN_CHANNEL_MIN) / "
    "(TRAIN_CHANNEL_MAX - TRAIN_CHANNEL_MIN)"
)


step87_statistics_source = (
    "VALID_REAL_TRAIN_PATCHES_ONLY"
)


print(
    "STEP 87 preprocessing:"
)

print(
    f"  Method : "
    f"{step87_preprocessing_method}"
)

print(
    f"  Formula: "
    f"{step87_formula}"
)

print(
    f"  Statistics source: "
    f"{step87_statistics_source}"
)


# ----------------------------------------------------------------------
# Embedded model preprocessing
# ----------------------------------------------------------------------

if normalization_layers:

    model_preprocessing_status = (
        "MODEL_CONTAINS_NORMALIZATION_LAYER"
    )

elif rescaling_layers:

    model_preprocessing_status = (
        "MODEL_CONTAINS_RESCALING_LAYER"
    )

elif embedded_preprocessing_found:

    model_preprocessing_status = (
        "MODEL_CONTAINS_OTHER_PREPROCESSING"
    )

else:

    model_preprocessing_status = (
        "NO_EXPLICIT_PREPROCESSING_LAYER_DETECTED"
    )


print()

print(
    "STEP 86 embedded preprocessing:"
)

print(
    f"  {model_preprocessing_status}"
)


# ======================================================================
# IMPORTANT PROVENANCE LIMITATION
# ======================================================================

banner(
    "22. TRAINING PREPROCESSING PROVENANCE LIMITATION"
)


original_training_preprocessing_known = False


original_training_script_candidates = [

    BASE_DIR
    / "build_step86_marida_corrected_segmentation.py",

    BASE_DIR
    / "build_step86_marida_segmentation.py",

    BASE_DIR
    / "build_step86_marida_training.py",

    BASE_DIR
    / "step86_marida_training.py",

    BASE_DIR
    / "train_step86_marida.py",

]


found_training_scripts = []


for candidate in (
    original_training_script_candidates
):

    if candidate.exists():

        found_training_scripts.append(
            candidate
        )


if found_training_scripts:

    print(
        "Possible STEP 86 training scripts found:"
    )


    for candidate in found_training_scripts:

        print(
            f"  {candidate}"
        )

else:

    print(
        "No known STEP 86 training script "
        "was found at the expected locations."
    )


print()

print(
    "This audit will NOT invent the original "
    "STEP 86 preprocessing."
)


# ======================================================================
# SEARCH AVAILABLE MANIFEST METADATA
# ======================================================================

banner(
    "23. MANIFEST PREPROCESSING METADATA AUDIT"
)


manifest_preprocessing_columns = [

    column

    for column in manifest.columns

    if any(
        keyword in column.lower()

        for keyword in [

            "norm",

            "scale",

            "rescal",

            "preprocess",

            "transform",

            "mean",

            "std",

            "min",

            "max",

        ]
    )
]


if manifest_preprocessing_columns:

    print(
        "Potential preprocessing-related "
        "manifest columns:"
    )


    for column in (
        manifest_preprocessing_columns
    ):

        print(
            f"  {column}"
        )

else:

    print(
        "No explicit preprocessing-related "
        "columns detected in STEP 70 manifest."
    )


# ======================================================================
# STEP 87 NORMALIZATION PROVENANCE CHECK
# ======================================================================

banner(
    "24. STEP 87 NORMALIZATION PROVENANCE CHECK"
)


step87_audit_normalization_correct = (

    step87_audit.get(
        "normalization_source",
        None,
    )
    ==
    "VALID_REAL_TRAIN_PATCHES_ONLY"

)


step87_test_safe = (

    step87_audit.get(
        "test_data_predicted",
        True,
    )
    is False

    and

    step87_audit.get(
        "test_data_decoded",
        True,
    )
    is False

    and

    step87_audit.get(
        "test_data_used_for_metrics",
        True,
    )
    is False
)


print(
    "STEP 87 TRAIN-only normalization provenance:"
)

print(
    f"  {step87_audit_normalization_correct}"
)


print()

print(
    "STEP 87 TEST safety:"
)

print(
    f"  {step87_test_safe}"
)


# ======================================================================
# PREPROCESSING MISMATCH DECISION
# ======================================================================

banner(
    "25. PREPROCESSING MISMATCH DECISION"
)


# ----------------------------------------------------------------------
# Case 1 — model contains explicit normalization
# ----------------------------------------------------------------------

if normalization_layers:

    preprocessing_compatibility = (
        "REQUIRES_ORIGINAL_TRAINING_PROVENANCE"
    )


    mismatch_status = (
        "POSSIBLE_PREPROCESSING_MISMATCH"
    )


    mismatch_reason = (
        "STEP 86 contains an embedded "
        "Normalization layer, while STEP 87 "
        "also applies an external TRAIN-only "
        "global channel min-max transformation. "
        "The exact original STEP 86 training "
        "input preprocessing cannot be assumed "
        "without the original training provenance."
    )


# ----------------------------------------------------------------------
# Case 2 — model contains rescaling
# ----------------------------------------------------------------------

elif rescaling_layers:

    preprocessing_compatibility = (
        "REQUIRES_ORIGINAL_TRAINING_PROVENANCE"
    )


    mismatch_status = (
        "POSSIBLE_PREPROCESSING_MISMATCH"
    )


    mismatch_reason = (
        "STEP 86 contains an embedded Rescaling "
        "layer. STEP 87 applies external TRAIN-only "
        "global channel min-max scaling. Exact "
        "compatibility cannot be established without "
        "the original STEP 86 preprocessing definition."
    )


# ----------------------------------------------------------------------
# Case 3 — other preprocessing
# ----------------------------------------------------------------------

elif embedded_preprocessing_found:

    preprocessing_compatibility = (
        "REQUIRES_ORIGINAL_TRAINING_PROVENANCE"
    )


    mismatch_status = (
        "POSSIBLE_PREPROCESSING_MISMATCH"
    )


    mismatch_reason = (
        "STEP 86 contains an explicit preprocessing "
        "layer. STEP 87 uses external TRAIN-only "
        "global channel min-max scaling. Original "
        "training preprocessing must be recovered "
        "before compatibility can be claimed."
    )


# ----------------------------------------------------------------------
# Case 4 — no embedded preprocessing
# ----------------------------------------------------------------------

else:

    preprocessing_compatibility = (
        "NO_EMBEDDED_PREPROCESSING_DETECTED"
    )


    mismatch_status = (
        "TRAINING_PREPROCESSING_NOT_FULLY_VERIFIED"
    )


    mismatch_reason = (
        "No explicit preprocessing layer was detected "
        "inside STEP 86. However, the original STEP 86 "
        "training script/configuration is required to "
        "prove whether the external preprocessing used "
        "during training exactly matches STEP 87."
    )


print(
    f"Compatibility status:"
)

print(
    f"  {preprocessing_compatibility}"
)


print()

print(
    f"Mismatch status:"
)

print(
    f"  {mismatch_status}"
)


print()

print(
    "Reason:"
)

print(
    f"  {mismatch_reason}"
)


# ======================================================================
# STRONG PROVENANCE STATUS
# ======================================================================

banner(
    "26. STRONG TRAINING PROVENANCE STATUS"
)


if found_training_scripts:

    training_preprocessing_provenance_status = (
        "TRAINING_SCRIPT_REQUIRES_DIRECT_REVIEW"
    )


    provenance_interpretation = (
        "A possible STEP 86 training script exists. "
        "It must be directly reviewed to determine "
        "the exact training preprocessing before "
        "claiming preprocessing compatibility."
    )


else:

    training_preprocessing_provenance_status = (
        "TRAINING_PREPROCESSING_PROVENANCE_NOT_FULLY_RECOVERABLE"
    )


    provenance_interpretation = (
        "The STEP 86 model architecture can be audited, "
        "but the exact external preprocessing used during "
        "original training is not recoverable from the "
        "currently identified files. No preprocessing "
        "method is invented."
    )


print(
    training_preprocessing_provenance_status
)


print()

print(
    provenance_interpretation
)


# ======================================================================
# STEP 87 INTERPRETATION
# ======================================================================

banner(
    "27. STEP 87 RESULT INTERPRETATION"
)


validation_f1 = (
    step87_summary.get(
        "validation_f1",
        None,
    )
)


validation_iou = (
    step87_summary.get(
        "validation_iou",
        None,
    )
)


validation_recall = (
    step87_summary.get(
        "validation_recall",
        None,
    )
)


validation_precision = (
    step87_summary.get(
        "validation_precision",
        None,
    )
)


if validation_f1 is not None:

    print(
        f"STEP 87 validation F1 : "
        f"{float(validation_f1):.6f}"
    )


if validation_iou is not None:

    print(
        f"STEP 87 validation IoU : "
        f"{float(validation_iou):.6f}"
    )


if validation_precision is not None:

    print(
        f"STEP 87 validation precision : "
        f"{float(validation_precision):.6f}"
    )


if validation_recall is not None:

    print(
        f"STEP 87 validation recall : "
        f"{float(validation_recall):.6f}"
    )


print()

print(
    "STEP 87 learning signal:"
)

print(
    f"  {step87_summary.get('learning_signal', 'NOT_AVAILABLE')}"
)


print()

print(
    "STEP 87 scientific validation status:"
)

print(
    f"  {step87_summary.get('scientific_validation_status', 'NOT_AVAILABLE')}"
)


# ======================================================================
# STEP 89 RELATIONSHIP
# ======================================================================

banner(
    "28. STEP 89 RELATIONSHIP"
)


print(
    "STEP 89 demonstrated:"
)


print(
    "  - zero hard-argmax Sargassum pixels"
)


print(
    "  - all evaluated TEST patches positive "
    "under the 0.020000 TRAIN-derived threshold"
)


print(
    "  - weak probability separation"
)


print(
    "  - minimum TEST patch max probability "
    "above the TRAIN-derived threshold"
)


print()

print(
    "STEP 90 does NOT reinterpret TEST results."
)


print(
    "STEP 90 does NOT modify the TEST threshold."
)


print(
    "STEP 90 only investigates whether "
    "preprocessing provenance can explain "
    "the observed behaviour."
)


# ======================================================================
# SCIENTIFIC DECISION
# ======================================================================

banner(
    "29. SCIENTIFIC DECISION"
)


if (
    mismatch_status
    ==
    "POSSIBLE_PREPROCESSING_MISMATCH"
):

    scientific_decision = (
        "DO_NOT_RETRAIN_YET__RECOVER_STEP86_PREPROCESSING_PROVENANCE"
    )


    decision_reason = (
        "The model contains preprocessing layers that "
        "must be reconciled with the external STEP 87 "
        "normalization before retraining or model changes."
    )


elif (
    training_preprocessing_provenance_status
    ==
    "TRAINING_SCRIPT_REQUIRES_DIRECT_REVIEW"
):

    scientific_decision = (
        "DO_NOT_RETRAIN_YET__AUDIT_ORIGINAL_STEP86_TRAINING_SCRIPT"
    )


    decision_reason = (
        "The original STEP 86 training script appears "
        "to be available. Its exact preprocessing must "
        "be audited before deciding whether retraining "
        "is justified."
    )


else:

    scientific_decision = (
        "PREPROCESSING_COMPATIBILITY_NOT_PROVEN"
    )


    decision_reason = (
        "No embedded preprocessing mismatch was detected, "
        "but the exact original STEP 86 external training "
        "preprocessing is not fully recoverable from the "
        "currently identified files. Retraining should "
        "not be justified until this provenance gap is closed."
    )


print(
    "SCIENTIFIC DECISION:"
)

print(
    f"  {scientific_decision}"
)


print()

print(
    "REASON:"
)

print(
    f"  {decision_reason}"
)


# ======================================================================
# PREPROCESSING ANALYSIS TABLE
# ======================================================================

banner(
    "30. SAVING PREPROCESSING ANALYSIS"
)


preprocessing_records = [

    {

        "component":
            "STEP_87",

        "method":
            step87_preprocessing_method,

        "formula":
            step87_formula,

        "statistics_source":
            step87_statistics_source,

        "status":
            (
                "TRAIN_ONLY_PROVENANCE_CONFIRMED"
                if step87_audit_normalization_correct
                else
                "STEP87_NORMALIZATION_PROVENANCE_UNCONFIRMED"
            ),
    },


    {

        "component":
            "STEP_86_EMBEDDED",

        "method":
            model_preprocessing_status,

        "formula":
            "NOT_APPLICABLE",

        "statistics_source":
            "NOT_APPLICABLE",

        "status":
            (
                "EMBEDDED_PREPROCESSING_FOUND"
                if embedded_preprocessing_found
                else
                "NO_EMBEDDED_PREPROCESSING_DETECTED"
            ),
    },


    {

        "component":
            "ORIGINAL_STEP86_TRAINING",

        "method":
            "NOT_ESTABLISHED",

        "formula":
            "NOT_ESTABLISHED",

        "statistics_source":
            "NOT_ESTABLISHED",

        "status":
            training_preprocessing_provenance_status,
    },

]


preprocessing_df = pd.DataFrame(
    preprocessing_records
)


preprocessing_df.to_csv(
    PREPROCESSING_PATH,
    index=False,
)


print(
    PREPROCESSING_PATH
)


# ======================================================================
# TRAINING PROVENANCE TABLE
# ======================================================================

banner(
    "31. SAVING TRAINING PROVENANCE ANALYSIS"
)


provenance_records = [

    {

        "item":
            "STEP86_MODEL",

        "available":
            True,

        "status":
            "AVAILABLE",

        "sha256":
            model_sha256,

        "details":
            str(
                STEP86_MODEL_PATH
            ),
    },


    {

        "item":
            "STEP70_MANIFEST",

        "available":
            True,

        "status":
            "AVAILABLE",

        "sha256":
            manifest_sha256,

        "details":
            str(
                MANIFEST_PATH
            ),
    },


    {

        "item":
            "STEP87_AUDIT",

        "available":
            bool(
                STEP87_AUDIT_PATH.exists()
            ),

        "status":
            (
                "AVAILABLE"
                if STEP87_AUDIT_PATH.exists()
                else
                "MISSING"
            ),

        "sha256":
            (
                sha256_file(
                    STEP87_AUDIT_PATH
                )
                if STEP87_AUDIT_PATH.exists()
                else
                None
            ),

        "details":
            str(
                STEP87_AUDIT_PATH
            ),
    },


    {

        "item":
            "ORIGINAL_STEP86_TRAINING_SCRIPT",

        "available":
            bool(
                found_training_scripts
            ),

        "status":
            training_preprocessing_provenance_status,

        "sha256":
            None,

        "details":
            "; ".join(
                str(x)
                for x in found_training_scripts
            ),
    },

]


provenance_df = pd.DataFrame(
    provenance_records
)


provenance_df.to_csv(
    PROVENANCE_PATH,
    index=False,
)


print(
    PROVENANCE_PATH
)


# ======================================================================
# SCIENTIFIC SAFETY TABLE
# ======================================================================

banner(
    "32. SCIENTIFIC SAFETY AUDIT"
)


safety_records = [

    {

        "safety_rule":
            "READ_ONLY_AUDIT",

        "status":
            "PASS",

        "value":
            True,
    },


    {

        "safety_rule":
            "MODEL_RETRAINING",

        "status":
            "NOT_USED",

        "value":
            False,
    },


    {

        "safety_rule":
            "MODEL_MODIFICATION",

        "status":
            "NOT_USED",

        "value":
            False,
    },


    {

        "safety_rule":
            "TEST_IMAGE_DECODING",

        "status":
            "NOT_USED",

        "value":
            False,
    },


    {

        "safety_rule":
            "TEST_MASK_DECODING",

        "status":
            "NOT_USED",

        "value":
            False,
    },


    {

        "safety_rule":
            "TEST_PREDICTION",

        "status":
            "NOT_USED",

        "value":
            False,
    },


    {

        "safety_rule":
            "TEST_METRICS",

        "status":
            "NOT_USED",

        "value":
            False,
    },


    {

        "safety_rule":
            "TEST_THRESHOLD_TUNING",

        "status":
            "NOT_USED",

        "value":
            False,
    },


    {

        "safety_rule":
            "SYNTHETIC_VALUES",

        "status":
            "NOT_USED",

        "value":
            False,
    },


    {

        "safety_rule":
            "ARTIFICIAL_LABELS",

        "status":
            "NOT_USED",

        "value":
            False,
    },


    {

        "safety_rule":
            "IMPUTATION",

        "status":
            "NOT_USED",

        "value":
            False,
    },


    {

        "safety_rule":
            "INTERPOLATION",

        "status":
            "NOT_USED",

        "value":
            False,
    },


    {

        "safety_rule":
            "SPATIAL_AVERAGING",

        "status":
            "NOT_USED",

        "value":
            False,
    },


    {

        "safety_rule":
            "TEMPORAL_INTERPOLATION",

        "status":
            "NOT_USED",

        "value":
            False,
    },


    {

        "safety_rule":
            "MARIDA_MODIFICATION",

        "status":
            "NOT_USED",

        "value":
            False,
    },


    {

        "safety_rule":
            "STEP87_TRAIN_ONLY_NORMALIZATION",

        "status":
            (
                "PASS"
                if step87_audit_normalization_correct
                else
                "REVIEW_REQUIRED"
            ),

        "value":
            bool(
                step87_audit_normalization_correct
            ),
    },

]


safety_df = pd.DataFrame(
    safety_records
)


safety_df.to_csv(
    SAFETY_PATH,
    index=False,
)


print(
    SAFETY_PATH
)


# ======================================================================
# AUDIT OBJECT
# ======================================================================

banner(
    "33. BUILDING STEP 90 AUDIT"
)


audit = {

    "step":
        90,

    "status":
        "COMPLETED",

    "purpose":
        "MARIDA_PREPROCESSING_MODEL_TRAINING_PROVENANCE_AUDIT",

    "scientific_safety_mode":
        True,

    "read_only":
        True,

    "model_retrained":
        False,

    "model_modified":
        False,

    "test_images_decoded":
        False,

    "test_masks_decoded":
        False,

    "test_predicted":
        False,

    "test_metrics_calculated":
        False,

    "test_threshold_tuned":
        False,

    "synthetic_values_created":
        False,

    "artificial_labels_created":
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

    "model_input_shape":
        json_safe(
            model.input_shape
        ),

    "model_output_shape":
        json_safe(
            model.output_shape
        ),

    "model_parameters":
        int(
            model.count_params()
        ),

    "model_sha256":
        model_sha256,

    "manifest_sha256":
        manifest_sha256,

    "embedded_preprocessing_found":
        bool(
            embedded_preprocessing_found
        ),

    "normalization_layers_found":
        int(
            len(normalization_layers)
        ),

    "rescaling_layers_found":
        int(
            len(rescaling_layers)
        ),

    "model_preprocessing_status":
        model_preprocessing_status,

    "step87_normalization_method":
        step87_preprocessing_method,

    "step87_normalization_formula":
        step87_formula,

    "step87_normalization_statistics_source":
        step87_statistics_source,

    "step87_normalization_provenance_confirmed":
        bool(
            step87_audit_normalization_correct
        ),

    "step87_test_safety_confirmed":
        bool(
            step87_test_safe
        ),

    "training_script_candidates_found":
        int(
            len(found_training_scripts)
        ),

    "training_preprocessing_provenance_status":
        training_preprocessing_provenance_status,

    "preprocessing_compatibility":
        preprocessing_compatibility,

    "mismatch_status":
        mismatch_status,

    "mismatch_reason":
        mismatch_reason,

    "scientific_decision":
        scientific_decision,

    "decision_reason":
        decision_reason,

    "step87_learning_signal":
        step87_summary.get(
            "learning_signal",
            "NOT_AVAILABLE",
        ),

    "step87_scientific_validation_status":
        step87_summary.get(
            "scientific_validation_status",
            "NOT_AVAILABLE",
        ),

    "step87_train_f1":
        step87_summary.get(
            "train_f1",
            None,
        ),

    "step87_validation_f1":
        step87_summary.get(
            "validation_f1",
            None,
        ),

    "step87_train_iou":
        step87_summary.get(
            "train_iou",
            None,
        ),

    "step87_validation_iou":
        step87_summary.get(
            "validation_iou",
            None,
        ),

    "step87_train_precision":
        step87_summary.get(
            "train_precision",
            None,
        ),

    "step87_validation_precision":
        step87_summary.get(
            "validation_precision",
            None,
        ),

    "step87_train_recall":
        step87_summary.get(
            "train_recall",
            None,
        ),

    "step87_validation_recall":
        step87_summary.get(
            "validation_recall",
            None,
        ),

    "model_training_config":
        json_safe(
            training_config
        ),

    "output_activation":
        output_activation,

    "next_step":
        (
            "Recover and directly audit the original "
            "STEP 86 training preprocessing before "
            "any retraining or model modification."
        ),
}


with open(
    AUDIT_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        json_safe(audit),
        f,
        indent=2,
    )


print(
    "Audit saved:"
)

print(
    AUDIT_PATH
)


# ======================================================================
# SUMMARY
# ======================================================================

banner(
    "34. BUILDING STEP 90 SUMMARY"
)


summary = {

    "step":
        90,

    "status":
        "COMPLETED",

    "purpose":
        "MARIDA_PREPROCESSING_MODEL_TRAINING_PROVENANCE_AUDIT",

    "scientific_safety":
        "READ_ONLY",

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

    "model_input_shape":
        json_safe(
            model.input_shape
        ),

    "model_output_shape":
        json_safe(
            model.output_shape
        ),

    "model_parameters":
        int(
            model.count_params()
        ),

    "model_sha256":
        model_sha256,

    "manifest_sha256":
        manifest_sha256,

    "embedded_preprocessing_found":
        bool(
            embedded_preprocessing_found
        ),

    "normalization_layers":
        int(
            len(normalization_layers)
        ),

    "rescaling_layers":
        int(
            len(rescaling_layers)
        ),

    "step87_normalization_method":
        step87_preprocessing_method,

    "step87_normalization_formula":
        step87_formula,

    "step87_normalization_statistics_source":
        step87_statistics_source,

    "step87_normalization_provenance_confirmed":
        bool(
            step87_audit_normalization_correct
        ),

    "training_preprocessing_provenance":
        training_preprocessing_provenance_status,

    "preprocessing_compatibility":
        preprocessing_compatibility,

    "mismatch_status":
        mismatch_status,

    "scientific_decision":
        scientific_decision,

    "decision_reason":
        decision_reason,

    "step87_learning_signal":
        step87_summary.get(
            "learning_signal",
            "NOT_AVAILABLE",
        ),

    "step87_scientific_validation_status":
        step87_summary.get(
            "scientific_validation_status",
            "NOT_AVAILABLE",
        ),

    "step87_train_f1":
        step87_summary.get(
            "train_f1",
            None,
        ),

    "step87_validation_f1":
        step87_summary.get(
            "validation_f1",
            None,
        ),

    "step87_train_iou":
        step87_summary.get(
            "train_iou",
            None,
        ),

    "step87_validation_iou":
        step87_summary.get(
            "validation_iou",
            None,
        ),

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

            "model_configuration":
                str(
                    MODEL_CONFIG_PATH
                ),

            "model_layers":
                str(
                    LAYER_PATH
                ),

            "preprocessing_analysis":
                str(
                    PREPROCESSING_PATH
                ),

            "training_provenance":
                str(
                    PROVENANCE_PATH
                ),

            "scientific_safety":
                str(
                    SAFETY_PATH
                ),
        },

    "next_step":
        (
            "Audit the original STEP 86 training script/configuration "
            "to recover the exact preprocessing used during training. "
            "Do NOT retrain until preprocessing compatibility is proven."
        ),
}


with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        json_safe(summary),
        f,
        indent=2,
    )


print(
    "Summary saved:"
)

print(
    SUMMARY_PATH
)


# ======================================================================
# MEMORY CLEANUP
# ======================================================================

gc.collect()


# ======================================================================
# FINAL OUTPUT
# ======================================================================

banner(
    "STEP 90 COMPLETED"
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
# MODEL
# ======================================================================

print()

print(
    "STEP 86 MODEL"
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
    f"  Params : "
    f"{model.count_params():,}"
)


# ======================================================================
# EMBEDDED PREPROCESSING
# ======================================================================

print()

print(
    "EMBEDDED PREPROCESSING"
)

print(
    f"  Status : "
    f"{model_preprocessing_status}"
)

print(
    f"  Normalization layers : "
    f"{len(normalization_layers)}"
)

print(
    f"  Rescaling layers     : "
    f"{len(rescaling_layers)}"
)


# ======================================================================
# STEP 87
# ======================================================================

print()

print(
    "STEP 87 PREPROCESSING"
)

print(
    f"  Method : "
    f"{step87_preprocessing_method}"
)

print(
    f"  Formula : "
    f"{step87_formula}"
)

print(
    f"  Statistics : "
    f"{step87_statistics_source}"
)

print(
    f"  Provenance confirmed : "
    f"{step87_audit_normalization_correct}"
)


# ======================================================================
# TRAINING PROVENANCE
# ======================================================================

print()

print(
    "STEP 86 TRAINING PREPROCESSING PROVENANCE"
)

print(
    f"  {training_preprocessing_provenance_status}"
)


# ======================================================================
# COMPATIBILITY
# ======================================================================

print()

print(
    "PREPROCESSING COMPATIBILITY"
)

print(
    f"  {preprocessing_compatibility}"
)


print()

print(
    "MISMATCH STATUS"
)

print(
    f"  {mismatch_status}"
)


# ======================================================================
# SCIENTIFIC DECISION
# ======================================================================

print()

print(
    "SCIENTIFIC DECISION"
)

print(
    f"  {scientific_decision}"
)


print()

print(
    "DECISION REASON"
)

print(
    f"  {decision_reason}"
)


# ======================================================================
# STEP 87 LEARNING
# ======================================================================

print()

print(
    "STEP 87 LEARNING SIGNAL"
)

print(
    f"  {step87_summary.get('learning_signal', 'NOT_AVAILABLE')}"
)


print()

print(
    "STEP 87 SCIENTIFIC STATUS"
)

print(
    f"  {step87_summary.get('scientific_validation_status', 'NOT_AVAILABLE')}"
)


# ======================================================================
# SCIENTIFIC SAFETY
# ======================================================================

print()

print(
    "SCIENTIFIC SAFETY"
)

print(
    "  Read-only audit."
)

print(
    "  No retraining."
)

print(
    "  No model modification."
)

print(
    "  No TEST image decoding."
)

print(
    "  No TEST mask decoding."
)

print(
    "  No TEST prediction."
)

print(
    "  No TEST metrics."
)

print(
    "  No TEST threshold tuning."
)

print(
    "  No synthetic values."
)

print(
    "  No artificial labels."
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


# ======================================================================
# HASH
# ======================================================================

print()

print(
    "STEP 86 MODEL SHA256"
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
    f"  Summary              : "
    f"{SUMMARY_PATH}"
)

print(
    f"  Audit                : "
    f"{AUDIT_PATH}"
)

print(
    f"  Model configuration  : "
    f"{MODEL_CONFIG_PATH}"
)

print(
    f"  Model layers         : "
    f"{LAYER_PATH}"
)

print(
    f"  Preprocessing        : "
    f"{PREPROCESSING_PATH}"
)

print(
    f"  Training provenance  : "
    f"{PROVENANCE_PATH}"
)

print(
    f"  Safety audit         : "
    f"{SAFETY_PATH}"
)


print()

print(
    "=" * 70
)

print(
    "STEP 90 END"
)

print(
    "=" * 70
)