"""
======================================================================
SARGAWATCH STEP 88A
SAVED MARIDA MODEL ARCHITECTURE AUDIT
======================================================================

PURPOSE
-------
Inspect the saved Step 86 .keras model configuration WITHOUT loading
the TensorFlow/Keras model and WITHOUT allocating model weights.

This audit investigates the Step 88 OOM failure:

    RESOURCE_EXHAUSTED

    OOM when allocating tensor with shape:
        [3, 3, 128, 256]

IMPORTANT
---------
The saved .keras file is inspected directly as a ZIP archive.

Only:

    config.json

is read.

keras.models.load_model()
is NEVER called.

Therefore:

    TensorFlow model is NOT constructed.
    Model weights are NOT loaded.
    GPU/CPU model tensors are NOT allocated.
    No training is performed.
    No test data is used.

SCIENTIFIC SAFETY
-----------------
READ-ONLY
NO TRAINING
NO VALIDATION
NO TEST EVALUATION
NO TEST DATA
NO MARIDA MODIFICATION
NO MODEL MODIFICATION
NO SYNTHETIC DATA
NO IMPUTATION
NO INTERPOLATION
NO WEIGHT LOADING
NO KERAS MODEL CONSTRUCTION
NO TENSORFLOW INITIALIZATION

STEP 86 EXPECTED HIGH-LEVEL ARCHITECTURE
----------------------------------------

Input:
    256 x 256 x 11

Encoder:
    8
    16
    32

Bottleneck:
    64

Decoder:
    32
    16
    8

Output:
    16 classes

IMPORTANT
---------
The source architecture may use TWO Conv2D layers at each stage.

Therefore the expected Conv2D sequence is represented separately
from the high-level stage filter sequence.

======================================================================
"""

# ======================================================================
# IMPORTS
# ======================================================================

import json
import zipfile
import hashlib
from pathlib import Path


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "processed_data"
    / "step86_marida"
    / "step86_marida_corrected_segmentation_model.keras"
)

OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "step88a_marida"
)

AUDIT_PATH = (
    OUTPUT_DIR
    / "step88a_saved_model_architecture_audit.json"
)

TEXT_REPORT_PATH = (
    OUTPUT_DIR
    / "step88a_saved_model_architecture_audit.txt"
)


# ======================================================================
# EXPECTED STEP 86 HIGH-LEVEL ARCHITECTURE
# ======================================================================

EXPECTED_INPUT_SHAPE = [
    None,
    256,
    256,
    11,
]

EXPECTED_OUTPUT_SHAPE = [
    None,
    256,
    256,
    16,
]


EXPECTED_ENCODER_FILTERS = [
    8,
    16,
    32,
]

EXPECTED_BOTTLENECK_FILTERS = 64

EXPECTED_DECODER_FILTERS = [
    32,
    16,
    8,
]

EXPECTED_OUTPUT_FILTERS = 16


# ======================================================================
# EXPECTED TWO-CONV-PER-STAGE ARCHITECTURE
# ======================================================================
#
# If Step 86 uses two Conv2D layers at each encoder/bottleneck/decoder
# stage, the expected convolution sequence is:
#
# Encoder:
#   8, 8
#   16, 16
#   32, 32
#
# Bottleneck:
#   64, 64
#
# Decoder:
#   32, 32
#   16, 16
#   8, 8
#
# Output:
#   16
#
# Total:
#   15 Conv2D layers
#
# ======================================================================

EXPECTED_TWO_CONV_FILTERS = [
    8,
    8,
    16,
    16,
    32,
    32,
    64,
    64,
    32,
    32,
    16,
    16,
    8,
    8,
    16,
]


# ======================================================================
# BANNER
# ======================================================================

def banner(title):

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

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


# ======================================================================
# GENERIC CONFIG SEARCH
# ======================================================================

def find_values(
    obj,
    key_name,
):

    results = []

    if isinstance(
        obj,
        dict,
    ):

        for key, value in obj.items():

            if key == key_name:

                results.append(
                    value
                )

            results.extend(
                find_values(
                    value,
                    key_name,
                )
            )

    elif isinstance(
        obj,
        list,
    ):

        for value in obj:

            results.extend(
                find_values(
                    value,
                    key_name,
                )
            )

    return results


# ======================================================================
# EXTRACT CONVOLUTION LAYERS
# ======================================================================

def extract_conv_layers(
    config,
):

    convolution_layers = []

    def walk(obj):

        if isinstance(
            obj,
            dict,
        ):

            class_name = obj.get(
                "class_name"
            )

            if class_name in (
                "Conv2D",
                "SeparableConv2D",
                "DepthwiseConv2D",
                "Conv2DTranspose",
            ):

                layer_config = (
                    obj.get(
                        "config",
                        {},
                    )
                )

                convolution_layers.append(
                    {
                        "class_name":
                            class_name,

                        "name":
                            layer_config.get(
                                "name"
                            ),

                        "filters":
                            layer_config.get(
                                "filters"
                            ),

                        "kernel_size":
                            layer_config.get(
                                "kernel_size"
                            ),

                        "strides":
                            layer_config.get(
                                "strides"
                            ),

                        "padding":
                            layer_config.get(
                                "padding"
                            ),

                        "activation":
                            layer_config.get(
                                "activation"
                            ),

                        "use_bias":
                            layer_config.get(
                                "use_bias"
                            ),
                    }
                )

            for value in obj.values():

                walk(value)

        elif isinstance(
            obj,
            list,
        ):

            for value in obj:

                walk(value)

    walk(config)

    return convolution_layers


# ======================================================================
# EXTRACT GENERAL LAYERS
# ======================================================================

def extract_all_layers(
    config,
):

    layers_found = []

    def walk(obj):

        if isinstance(
            obj,
            dict,
        ):

            if (
                "class_name" in obj
                and
                "config" in obj
            ):

                layer_config = (
                    obj.get(
                        "config",
                        {},
                    )
                )

                layers_found.append(
                    {
                        "class_name":
                            obj.get(
                                "class_name"
                            ),

                        "name":
                            layer_config.get(
                                "name"
                            ),

                        "filters":
                            layer_config.get(
                                "filters"
                            ),

                        "kernel_size":
                            layer_config.get(
                                "kernel_size"
                            ),

                        "pool_size":
                            layer_config.get(
                                "pool_size"
                            ),

                        "size":
                            layer_config.get(
                                "size"
                            ),

                        "activation":
                            layer_config.get(
                                "activation"
                            ),
                    }
                )

            for value in obj.values():

                walk(value)

        elif isinstance(
            obj,
            list,
        ):

            for value in obj:

                walk(value)

    walk(config)

    return layers_found


# ======================================================================
# CHECK ZIP INTEGRITY
# ======================================================================

def check_zip_integrity(
    model_path
):

    try:

        with zipfile.ZipFile(
            model_path,
            "r",
        ) as zf:

            bad_member = (
                zf.testzip()
            )

            if bad_member is None:

                return True, None

            return False, bad_member

    except Exception as exc:

        return False, str(exc)


# ======================================================================
# MAIN
# ======================================================================

def main():

    # ------------------------------------------------------------------
    # START
    # ------------------------------------------------------------------

    banner(
        "SARGAWATCH STEP 88A"
    )

    print(
        "SAVED MARIDA MODEL ARCHITECTURE AUDIT"
    )

    print()

    print(
        "READ-ONLY ARCHITECTURE INSPECTION"
    )


    # ------------------------------------------------------------------
    # SCIENTIFIC SAFETY
    # ------------------------------------------------------------------

    banner(
        "SCIENTIFIC SAFETY MODE"
    )

    safety_items = [
        "READ-ONLY",
        "NO TRAINING",
        "NO VALIDATION",
        "NO TEST EVALUATION",
        "NO TEST DATA",
        "NO MARIDA MODIFICATION",
        "NO MODEL MODIFICATION",
        "NO SYNTHETIC DATA",
        "NO IMPUTATION",
        "NO INTERPOLATION",
        "NO WEIGHT LOADING",
        "NO KERAS MODEL CONSTRUCTION",
        "NO TENSORFLOW INITIALIZATION",
        "CONFIGURATION-ONLY INSPECTION",
    ]

    for item in safety_items:

        print(
            f"  {item}"
        )


    # ------------------------------------------------------------------
    # CHECK MODEL
    # ------------------------------------------------------------------

    banner(
        "1. CHECKING SAVED MODEL"
    )

    print(
        "MODEL PATH:"
    )

    print(
        MODEL_PATH
    )

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Saved Step 86 model was not found:\n"
            f"{MODEL_PATH}"
        )

    print()

    print(
        "PASS: Saved Step 86 model exists."
    )

    model_size = (
        MODEL_PATH.stat().st_size
    )

    print(
        f"MODEL SIZE: "
        f"{model_size:,} bytes"
    )


    # ------------------------------------------------------------------
    # HASH
    # ------------------------------------------------------------------

    banner(
        "2. SAVED MODEL HASH"
    )

    model_hash = sha256_file(
        MODEL_PATH
    )

    print(
        "SHA256:"
    )

    print(
        model_hash
    )


    # ------------------------------------------------------------------
    # ZIP INTEGRITY
    # ------------------------------------------------------------------

    banner(
        "3. ZIP ARCHIVE INTEGRITY"
    )

    zip_ok, zip_error = (
        check_zip_integrity(
            MODEL_PATH
        )
    )

    if zip_ok:

        print(
            "PASS: .keras ZIP archive integrity verified."
        )

    else:

        print(
            "WARNING: ZIP archive integrity check failed."
        )

        print(
            f"DETAIL: {zip_error}"
        )


    # ------------------------------------------------------------------
    # OUTPUT DIRECTORY
    # ------------------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # ------------------------------------------------------------------
    # OPEN KERAS ZIP
    # ------------------------------------------------------------------

    banner(
        "4. INSPECTING .KERAS ARCHIVE"
    )

    print(
        "The .keras archive is inspected directly."
    )

    print(
        "Keras/TensorFlow model loading is NOT performed."
    )

    print(
        "Therefore model weights are NOT allocated."
    )


    with zipfile.ZipFile(
        MODEL_PATH,
        "r",
    ) as zf:

        archive_members = (
            zf.namelist()
        )

        print()

        print(
            "ARCHIVE MEMBERS:"
        )

        for member in archive_members:

            print(
                f"  {member}"
            )


        # --------------------------------------------------------------
        # FIND CONFIG
        # --------------------------------------------------------------

        config_name = None

        for candidate in (
            "config.json",
            "model.json",
        ):

            if candidate in archive_members:

                config_name = candidate

                break


        if config_name is None:

            raise RuntimeError(
                "No config.json or model.json found "
                "inside the .keras archive."
            )


        print()

        print(
            f"PASS: Model configuration found: "
            f"{config_name}"
        )


        config_bytes = zf.read(
            config_name
        )


        # --------------------------------------------------------------
        # FIND METADATA
        # --------------------------------------------------------------

        metadata_name = None

        for candidate in (
            "metadata.json",
        ):

            if candidate in archive_members:

                metadata_name = candidate

                break


        metadata = None

        if metadata_name is not None:

            try:

                metadata_bytes = zf.read(
                    metadata_name
                )

                metadata = json.loads(
                    metadata_bytes.decode(
                        "utf-8"
                    )
                )

            except Exception:

                metadata = None


        # --------------------------------------------------------------
        # WEIGHT FILE INFORMATION
        # --------------------------------------------------------------

        weight_files = []

        for member in archive_members:

            lower = member.lower()

            if lower.endswith(
                (
                    ".weights.h5",
                    ".h5",
                    ".npz",
                )
            ):

                info = zf.getinfo(
                    member
                )

                weight_files.append(
                    {
                        "name":
                            member,

                        "compressed_bytes":
                            int(
                                info.compress_size
                            ),

                        "uncompressed_bytes":
                            int(
                                info.file_size
                            ),
                    }
                )


    # ------------------------------------------------------------------
    # PARSE CONFIG
    # ------------------------------------------------------------------

    banner(
        "5. PARSING MODEL CONFIGURATION"
    )

    try:

        config = json.loads(
            config_bytes.decode(
                "utf-8"
            )
        )

    except Exception as exc:

        raise RuntimeError(
            "Unable to parse Keras configuration JSON."
        ) from exc


    print(
        "PASS: Configuration parsed successfully."
    )


    # ------------------------------------------------------------------
    # CONFIGURATION TOP LEVEL
    # ------------------------------------------------------------------

    print()

    print(
        "TOP-LEVEL CONFIGURATION KEYS:"
    )

    if isinstance(
        config,
        dict,
    ):

        for key in config.keys():

            print(
                f"  {key}"
            )


    # ------------------------------------------------------------------
    # GENERAL MODEL INFORMATION
    # ------------------------------------------------------------------

    banner(
        "6. MODEL CONFIGURATION INFORMATION"
    )

    model_class = None
    model_name = None

    if isinstance(
        config,
        dict,
    ):

        model_class = config.get(
            "class_name"
        )

        config_section = config.get(
            "config",
            {},
        )

        if isinstance(
            config_section,
            dict,
        ):

            model_name = (
                config_section.get(
                    "name"
                )
            )


    print(
        f"Model class : "
        f"{model_class}"
    )

    print(
        f"Model name  : "
        f"{model_name}"
    )


    # ------------------------------------------------------------------
    # INPUT SHAPE SEARCH
    # ------------------------------------------------------------------

    print()

    print(
        "INPUT SHAPE VALUES FOUND:"
    )

    input_shapes = []

    for key in (
        "batch_input_shape",
        "input_shape",
        "build_input_shape",
    ):

        values = find_values(
            config,
            key,
        )

        for value in values:

            input_shapes.append(
                {
                    "key": key,
                    "value": value,
                }
            )

            print(
                f"  {key}: {value}"
            )


    # ------------------------------------------------------------------
    # OUTPUT SHAPE SEARCH
    # ------------------------------------------------------------------

    print()

    print(
        "OUTPUT SHAPE VALUES FOUND:"
    )

    output_shapes = []

    for key in (
        "output_shape",
        "batch_output_shape",
    ):

        values = find_values(
            config,
            key,
        )

        for value in values:

            output_shapes.append(
                {
                    "key": key,
                    "value": value,
                }
            )

            print(
                f"  {key}: {value}"
            )


    # ------------------------------------------------------------------
    # ALL LAYERS
    # ------------------------------------------------------------------

    banner(
        "7. SAVED MODEL LAYERS"
    )

    all_layers = (
        extract_all_layers(
            config
        )
    )

    print(
        f"Detected layer objects: "
        f"{len(all_layers)}"
    )

    print()

    for index, layer_info in enumerate(
        all_layers,
        start=1,
    ):

        print(
            f"LAYER {index}"
        )

        print(
            f"  class      : "
            f"{layer_info.get('class_name')}"
        )

        print(
            f"  name       : "
            f"{layer_info.get('name')}"
        )

        if layer_info.get(
            "filters"
        ) is not None:

            print(
                f"  filters    : "
                f"{layer_info.get('filters')}"
            )

        if layer_info.get(
            "kernel_size"
        ) is not None:

            print(
                f"  kernel     : "
                f"{layer_info.get('kernel_size')}"
            )

        if layer_info.get(
            "pool_size"
        ) is not None:

            print(
                f"  pool       : "
                f"{layer_info.get('pool_size')}"
            )

        if layer_info.get(
            "size"
        ) is not None:

            print(
                f"  size       : "
                f"{layer_info.get('size')}"
            )

        if layer_info.get(
            "activation"
        ) is not None:

            print(
                f"  activation : "
                f"{layer_info.get('activation')}"
            )

        print()


    # ------------------------------------------------------------------
    # CONVOLUTION LAYERS
    # ------------------------------------------------------------------

    banner(
        "8. SAVED CONVOLUTION LAYERS"
    )

    conv_layers = (
        extract_conv_layers(
            config
        )
    )

    print(
        f"Convolution layers detected: "
        f"{len(conv_layers)}"
    )

    print()

    for index, layer_info in enumerate(
        conv_layers,
        start=1,
    ):

        print(
            f"CONV {index}"
        )

        print(
            f"  class       : "
            f"{layer_info.get('class_name')}"
        )

        print(
            f"  name        : "
            f"{layer_info.get('name')}"
        )

        print(
            f"  filters     : "
            f"{layer_info.get('filters')}"
        )

        print(
            f"  kernel_size : "
            f"{layer_info.get('kernel_size')}"
        )

        print(
            f"  strides     : "
            f"{layer_info.get('strides')}"
        )

        print(
            f"  padding     : "
            f"{layer_info.get('padding')}"
        )

        print(
            f"  activation  : "
            f"{layer_info.get('activation')}"
        )

        print(
            f"  use_bias    : "
            f"{layer_info.get('use_bias')}"
        )

        print()


    # ------------------------------------------------------------------
    # FILTER ANALYSIS
    # ------------------------------------------------------------------

    banner(
        "9. FILTER ARCHITECTURE ANALYSIS"
    )

    saved_conv_filters = []

    for layer_info in conv_layers:

        filters = (
            layer_info.get(
                "filters"
            )
        )

        if filters is not None:

            try:

                saved_conv_filters.append(
                    int(filters)
                )

            except Exception:

                pass


    print(
        "Saved convolution filter sequence:"
    )

    print(
        saved_conv_filters
    )

    print()

    print(
        "EXPECTED HIGH-LEVEL STAGES:"
    )

    print(
        f"  Encoder      : "
        f"{EXPECTED_ENCODER_FILTERS}"
    )

    print(
        f"  Bottleneck   : "
        f"{EXPECTED_BOTTLENECK_FILTERS}"
    )

    print(
        f"  Decoder      : "
        f"{EXPECTED_DECODER_FILTERS}"
    )

    print(
        f"  Output       : "
        f"{EXPECTED_OUTPUT_FILTERS}"
    )

    print()

    print(
        "EXPECTED TWO-CONV-PER-STAGE SEQUENCE:"
    )

    print(
        EXPECTED_TWO_CONV_FILTERS
    )


    # ------------------------------------------------------------------
    # LARGE FILTER DETECTION
    # ------------------------------------------------------------------

    large_filters = sorted(
        set(
            value
            for value in saved_conv_filters
            if value >= 128
        )
    )

    print()

    print(
        "FILTERS >= 128 FOUND:"
    )

    if large_filters:

        print(
            large_filters
        )

    else:

        print(
            "  NONE"
        )


    # ------------------------------------------------------------------
    # 256 FILTER DETECTION
    # ------------------------------------------------------------------

    matching_256 = []

    for layer_info in conv_layers:

        filters = layer_info.get(
            "filters"
        )

        if filters == 256:

            matching_256.append(
                layer_info
            )


    # ------------------------------------------------------------------
    # OOM ARCHITECTURE CLUE
    # ------------------------------------------------------------------

    banner(
        "10. OOM ARCHITECTURE CLUE"
    )

    oom_kernel = [
        3,
        3,
        128,
        256,
    ]

    print(
        "Step 88 reported TensorFlow attempting:"
    )

    print(
        f"  {oom_kernel}"
    )

    print()

    print(
        "Interpretation:"
    )

    print(
        "  kernel height    = 3"
    )

    print(
        "  kernel width     = 3"
    )

    print(
        "  input channels   = 128"
    )

    print(
        "  output filters   = 256"
    )

    print()

    if matching_256:

        print(
            "WARNING:"
        )

        print(
            "Saved configuration contains "
            "256-filter convolution layer(s)."
        )

        print()

        for layer_info in matching_256:

            print(
                f"  name    : "
                f"{layer_info.get('name')}"
            )

            print(
                f"  filters : "
                f"{layer_info.get('filters')}"
            )

            print(
                f"  kernel  : "
                f"{layer_info.get('kernel_size')}"
            )

            print(
                f"  strides : "
                f"{layer_info.get('strides')}"
            )

            print(
                f"  padding : "
                f"{layer_info.get('padding')}"
            )

            print()

    else:

        print(
            "No 256-filter convolution "
            "was found in configuration."
        )


    # ------------------------------------------------------------------
    # EXPECTED VS SAVED
    # ------------------------------------------------------------------

    banner(
        "11. EXPECTED VS SAVED ARCHITECTURE"
    )

    print(
        "EXPECTED STEP 86 HIGH-LEVEL ARCHITECTURE:"
    )

    print(
        f"  Encoder      : "
        f"{EXPECTED_ENCODER_FILTERS}"
    )

    print(
        f"  Bottleneck   : "
        f"{EXPECTED_BOTTLENECK_FILTERS}"
    )

    print(
        f"  Decoder      : "
        f"{EXPECTED_DECODER_FILTERS}"
    )

    print(
        f"  Output       : "
        f"{EXPECTED_OUTPUT_FILTERS}"
    )

    print()

    print(
        "SAVED CONVOLUTION FILTERS:"
    )

    print(
        saved_conv_filters
    )

    print()

    print(
        "EXPECTED TWO-CONV-PER-STAGE FILTERS:"
    )

    print(
        EXPECTED_TWO_CONV_FILTERS
    )


    # ------------------------------------------------------------------
    # ARCHITECTURE COMPARISON
    # ------------------------------------------------------------------

    exact_two_conv_match = (
        saved_conv_filters
        ==
        EXPECTED_TWO_CONV_FILTERS
    )

    exact_simple_match = (
        saved_conv_filters
        ==
        (
            EXPECTED_ENCODER_FILTERS
            +
            [
                EXPECTED_BOTTLENECK_FILTERS
            ]
            +
            EXPECTED_DECODER_FILTERS
            +
            [
                EXPECTED_OUTPUT_FILTERS
            ]
        )
    )


    print()

    print(
        "COMPARISON RESULTS:"
    )

    print(
        f"  Simple one-conv-per-stage match : "
        f"{exact_simple_match}"
    )

    print(
        f"  Two-conv-per-stage match        : "
        f"{exact_two_conv_match}"
    )


    # ------------------------------------------------------------------
    # OOM CONCLUSION
    # ------------------------------------------------------------------

    banner(
        "12. PRELIMINARY OOM CONCLUSION"
    )

    if 256 in saved_conv_filters:

        print(
            "FINDING:"
        )

        print(
            "The saved .keras configuration contains "
            "256-filter convolution layer(s)."
        )

        print()

        print(
            "The reported OOM kernel was:"
        )

        print(
            "[3, 3, 128, 256]"
        )

        print()

        print(
            "Therefore the saved model architecture "
            "contains the output-channel dimension "
            "associated with the reported OOM."
        )

        print()

        print(
            "IMPORTANT:"
        )

        print(
            "This audit identifies an architectural "
            "mismatch or larger saved architecture."
        )

        print()

        print(
            "The saved model must be reconciled with "
            "the actual Step 86 source before changing "
            "Step 88 evaluation."
        )

    else:

        print(
            "No 256-filter convolution was found."
        )

        print()

        print(
            "The reported OOM therefore requires "
            "a different investigation."
        )


    # ------------------------------------------------------------------
    # WEIGHT FILES
    # ------------------------------------------------------------------

    banner(
        "13. WEIGHT FILES INSIDE ARCHIVE"
    )

    if weight_files:

        for weight_file in weight_files:

            print(
                f"  {weight_file['name']}"
            )

            print(
                f"    compressed   : "
                f"{weight_file['compressed_bytes']:,} bytes"
            )

            print(
                f"    uncompressed : "
                f"{weight_file['uncompressed_bytes']:,} bytes"
            )

            print()

    else:

        print(
            "No weight files detected."
        )


    # ------------------------------------------------------------------
    # CREATE AUDIT OBJECT
    # ------------------------------------------------------------------

    audit = {

        "step":
            "88A",

        "status":
            "COMPLETED",

        "purpose":
            "Read-only audit of the saved Step 86 "
            "MARIDA Keras architecture.",

        "model_path":
            str(MODEL_PATH),

        "model_size_bytes":
            int(model_size),

        "model_sha256":
            model_hash,

        "zip_integrity":
            bool(zip_ok),

        "zip_integrity_error":
            zip_error,

        "tensorflow_model_loaded":
            False,

        "keras_model_loaded":
            False,

        "model_weights_loaded":
            False,

        "training_performed":
            False,

        "validation_performed":
            False,

        "test_evaluation_performed":
            False,

        "test_data_used":
            False,

        "marida_modified":
            False,

        "model_modified":
            False,

        "synthetic_data_created":
            False,

        "imputation_performed":
            False,

        "interpolation_performed":
            False,

        "expected_architecture":
            {

                "input_shape":
                    EXPECTED_INPUT_SHAPE,

                "output_shape":
                    EXPECTED_OUTPUT_SHAPE,

                "encoder_filters":
                    EXPECTED_ENCODER_FILTERS,

                "bottleneck_filters":
                    EXPECTED_BOTTLENECK_FILTERS,

                "decoder_filters":
                    EXPECTED_DECODER_FILTERS,

                "output_filters":
                    EXPECTED_OUTPUT_FILTERS,

                "two_conv_per_stage_filters":
                    EXPECTED_TWO_CONV_FILTERS,
            },

        "saved_model":
            {

                "model_class":
                    model_class,

                "model_name":
                    model_name,

                "input_shapes_found":
                    input_shapes,

                "output_shapes_found":
                    output_shapes,

                "all_layers":
                    all_layers,

                "convolution_layers":
                    conv_layers,

                "saved_conv_filters":
                    saved_conv_filters,

                "number_of_convolution_layers":
                    len(
                        conv_layers
                    ),

                "filters_ge_128":
                    large_filters,

                "contains_256_filter_conv":
                    256 in saved_conv_filters,

                "matching_256_filter_layers":
                    matching_256,
            },

        "architecture_comparison":
            {

                "simple_one_conv_per_stage_match":
                    bool(
                        exact_simple_match
                    ),

                "two_conv_per_stage_match":
                    bool(
                        exact_two_conv_match
                    ),
            },

        "oom_kernel_reported":
            oom_kernel,

        "oom_kernel_corresponds_to_saved_256_filter":
            bool(
                256 in saved_conv_filters
            ),

        "weight_files":
            weight_files,

        "preliminary_finding":
            (
                "Saved model contains 256-filter "
                "convolution layer(s), consistent "
                "with the output-filter dimension "
                "of the reported [3,3,128,256] OOM "
                "kernel."
                if 256 in saved_conv_filters
                else
                "No 256-filter convolution found "
                "in saved model configuration."
            ),
    }


    # ------------------------------------------------------------------
    # WRITE JSON
    # ------------------------------------------------------------------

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


    # ------------------------------------------------------------------
    # TEXT REPORT
    # ------------------------------------------------------------------

    report_lines = []

    report_lines.append(
        "=" * 70
    )

    report_lines.append(
        "SARGAWATCH STEP 88A"
    )

    report_lines.append(
        "SAVED MARIDA MODEL ARCHITECTURE AUDIT"
    )

    report_lines.append(
        "=" * 70
    )

    report_lines.append("")

    report_lines.append(
        "SCIENTIFIC SAFETY:"
    )

    report_lines.append(
        "READ-ONLY"
    )

    report_lines.append(
        "NO MODEL LOADING"
    )

    report_lines.append(
        "NO WEIGHT LOADING"
    )

    report_lines.append(
        "NO TRAINING"
    )

    report_lines.append(
        "NO VALIDATION"
    )

    report_lines.append(
        "NO TEST DATA"
    )

    report_lines.append("")

    report_lines.append(
        "MODEL:"
    )

    report_lines.append(
        str(MODEL_PATH)
    )

    report_lines.append("")

    report_lines.append(
        "MODEL SIZE:"
    )

    report_lines.append(
        f"{model_size:,} bytes"
    )

    report_lines.append("")

    report_lines.append(
        "MODEL SHA256:"
    )

    report_lines.append(
        model_hash
    )

    report_lines.append("")

    report_lines.append(
        "ZIP INTEGRITY:"
    )

    report_lines.append(
        str(zip_ok)
    )

    report_lines.append("")

    report_lines.append(
        "EXPECTED HIGH-LEVEL ARCHITECTURE:"
    )

    report_lines.append(
        f"Encoder      : {EXPECTED_ENCODER_FILTERS}"
    )

    report_lines.append(
        f"Bottleneck   : {EXPECTED_BOTTLENECK_FILTERS}"
    )

    report_lines.append(
        f"Decoder      : {EXPECTED_DECODER_FILTERS}"
    )

    report_lines.append(
        f"Output       : {EXPECTED_OUTPUT_FILTERS}"
    )

    report_lines.append("")

    report_lines.append(
        "EXPECTED TWO-CONV-PER-STAGE FILTERS:"
    )

    report_lines.append(
        str(
            EXPECTED_TWO_CONV_FILTERS
        )
    )

    report_lines.append("")

    report_lines.append(
        "SAVED CONVOLUTION FILTERS:"
    )

    report_lines.append(
        str(
            saved_conv_filters
        )
    )

    report_lines.append("")

    report_lines.append(
        "NUMBER OF CONVOLUTION LAYERS:"
    )

    report_lines.append(
        str(
            len(conv_layers)
        )
    )

    report_lines.append("")

    report_lines.append(
        "FILTERS >= 128:"
    )

    report_lines.append(
        str(
            large_filters
        )
    )

    report_lines.append("")

    report_lines.append(
        "CONTAINS 256-FILTER CONVOLUTION:"
    )

    report_lines.append(
        str(
            256 in saved_conv_filters
        )
    )

    report_lines.append("")

    report_lines.append(
        "REPORTED OOM KERNEL:"
    )

    report_lines.append(
        "[3, 3, 128, 256]"
    )

    report_lines.append("")

    report_lines.append(
        "SIMPLE ONE-CONV-PER-STAGE MATCH:"
    )

    report_lines.append(
        str(
            exact_simple_match
        )
    )

    report_lines.append("")

    report_lines.append(
        "TWO-CONV-PER-STAGE MATCH:"
    )

    report_lines.append(
        str(
            exact_two_conv_match
        )
    )

    report_lines.append("")

    report_lines.append(
        "TENSORFLOW MODEL LOADED:"
    )

    report_lines.append(
        "False"
    )

    report_lines.append("")

    report_lines.append(
        "KERAS MODEL LOADED:"
    )

    report_lines.append(
        "False"
    )

    report_lines.append("")

    report_lines.append(
        "MODEL WEIGHTS LOADED:"
    )

    report_lines.append(
        "False"
    )

    report_lines.append("")

    report_lines.append(
        "TRAINING PERFORMED:"
    )

    report_lines.append(
        "False"
    )

    report_lines.append("")

    report_lines.append(
        "TEST DATA USED:"
    )

    report_lines.append(
        "False"
    )

    report_lines.append("")

    report_lines.append(
        "PRELIMINARY FINDING:"
    )

    if 256 in saved_conv_filters:

        report_lines.append(
            "Saved model contains 256-filter "
            "convolution layer(s)."
        )

        report_lines.append(
            "This is consistent with the output "
            "filter dimension in the reported "
            "[3,3,128,256] OOM kernel."
        )

        report_lines.append(
            "The saved model architecture must be "
            "reconciled with the actual Step 86 source."
        )

    else:

        report_lines.append(
            "No 256-filter convolution was found."
        )

    report_lines.append("")

    report_lines.append(
        "JSON AUDIT:"
    )

    report_lines.append(
        str(AUDIT_PATH)
    )

    report_lines.append("")

    report_lines.append(
        "TEXT REPORT:"
    )

    report_lines.append(
        str(TEXT_REPORT_PATH)
    )

    report_lines.append("")

    report_lines.append(
        "=" * 70
    )

    report_lines.append(
        "STEP 88A COMPLETED"
    )

    report_lines.append(
        "=" * 70
    )


    with open(
        TEXT_REPORT_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "\n".join(
                report_lines
            )
        )


    # ------------------------------------------------------------------
    # FINAL OUTPUT
    # ------------------------------------------------------------------

    banner(
        "STEP 88A COMPLETED"
    )

    print()

    print(
        "READ-ONLY AUDIT COMPLETED."
    )

    print()

    print(
        "TensorFlow/Keras model was NOT loaded."
    )

    print(
        "Model weights were NOT allocated."
    )

    print(
        "No training was performed."
    )

    print(
        "No validation was performed."
    )

    print(
        "No test data was used."
    )

    print()

    print(
        "SAVED CONV FILTERS:"
    )

    print(
        saved_conv_filters
    )

    print()

    print(
        "EXPECTED TWO-CONV-PER-STAGE:"
    )

    print(
        EXPECTED_TWO_CONV_FILTERS
    )

    print()

    print(
        "256-FILTER CONVOLUTION:"
    )

    print(
        "YES"
        if 256 in saved_conv_filters
        else "NO"
    )

    print()

    print(
        "TWO-CONV ARCHITECTURE MATCH:"
    )

    print(
        "YES"
        if exact_two_conv_match
        else "NO"
    )

    print()

    print(
        "OOM KERNEL:"
    )

    print(
        "[3, 3, 128, 256]"
    )

    print()

    print(
        "JSON AUDIT:"
    )

    print(
        AUDIT_PATH
    )

    print()

    print(
        "TEXT REPORT:"
    )

    print(
        TEXT_REPORT_PATH
    )

    print()

    print(
        "=" * 70
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    main()