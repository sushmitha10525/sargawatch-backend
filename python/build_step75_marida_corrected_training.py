"""
========================================================================
SARGAWATCH STEP 75
MARIDA CORRECTED TRAINING - STREAMING ZIP + RESUME FIX
========================================================================

PURPOSE
-------
Train a corrected MARIDA semantic-segmentation model after Step 74
identified extreme Sargassum pixel imbalance and class-0 collapse.

IMPORTANT FIX
-------------
Some original MARIDA image TIFFs contain NaN and/or infinite values.

Example encountered during training:

    Patch:
        21-2-17_16PCC_0

    Image:
        patches/S2_21-2-17_16PCC/
        S2_21-2-17_16PCC_0.tif

The previous Step 75 discovered this only during model.fit(), causing
TensorFlow to abort the training run.

This version performs a COMPLETE FINITE-VALUE AUDIT before training and streams ZIP members to disk so compressed TIFFs are never materialized as one giant RAM buffer.

INVALID IMAGE POLICY
--------------------
If an original MARIDA image contains NaN or infinite values:

    - DO NOT replace NaN
    - DO NOT replace Inf
    - DO NOT impute
    - DO NOT interpolate
    - DO NOT spatially average
    - DO NOT modify the TIFF
    - DO NOT modify the MARIDA ZIP

The affected patch is excluded from the training/validation loader and
is recorded in a permanent audit.

The original MARIDA dataset remains unchanged.

MASK SAFETY
-----------
Classification masks are also checked before use.

    - No NaN
    - No Inf
    - No invalid class values
    - No mask modification

SCIENTIFIC SAFETY MODE
----------------------
  OFFICIAL MARIDA TRAIN SPLIT FOR TRAINING
  OFFICIAL MARIDA VALIDATION SPLIT FOR VALIDATION
  OFFICIAL TEST SPLIT COMPLETELY UNTOUCHED

  REAL MARIDA IMAGES
  ORIGINAL CLASSIFICATION MASKS

  NO NEW LABELS
  NO NEGATIVE LABEL CREATION
  NO SYNTHETIC DATA
  NO IMPUTATION
  NO INTERPOLATION
  NO SPATIAL AVERAGING
  NO TEMPORAL INTERPOLATION
  NO AUGMENTATION
  NO SHUFFLING
  NO TEST TRAINING
  NO TEST VALIDATION
  NO TEST MODEL SELECTION
  NO TEST EVALUATION

CORRECTION
----------
  1. Sargassum-aware class weighting
  2. Weighted categorical cross-entropy
  3. Weighted Dice loss
  4. Combined weighted CE + Dice loss
  5. Official train split only for fitting
  6. Official validation split only for validation
  7. Pre-training finite-value validation
  8. Invalid image patches explicitly audited
  9. Classification masks explicitly validated

FILE FORMAT
-----------
MARIDA TIFF images and classification masks are read directly from
MARIDA.zip using tifffile. ZIP members are streamed to temporary disk files
before decoding; the entire decompressed TIFF is never loaded with f.read().

Supported:
    .tif
    .tiff
    .npy
    .npz

STEP 76
-------
An independent Step 76 must evaluate the saved Step 75 model on the
untouched official MARIDA test split.
========================================================================
"""

import os

# Reduce TensorFlow informational output.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

import io
import json
import zipfile
import hashlib
import tempfile
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import tensorflow as tf

from tensorflow.keras import layers, models, callbacks


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"

STEP70_DIR = PROCESSED_DIR / "step70_marida"
STEP74_DIR = PROCESSED_DIR / "step74_marida"
STEP75_DIR = PROCESSED_DIR / "step75_marida"

STEP70_MANIFEST = (
    STEP70_DIR /
    "step70_marida_real_ml_tensor_batch_loader.csv"
)

STEP74_DIAGNOSIS = (
    STEP74_DIR /
    "step74_marida_training_diagnosis_summary.json"
)

MARIDA_ZIP = (
    BASE_DIR /
    "datasets" /
    "satellite_sargassum" /
    "downloads" /
    "MARIDA.zip"
)

OUTPUT_MODEL = (
    STEP75_DIR /
    "step75_marida_corrected_segmentation_model.keras"
)

OUTPUT_HISTORY = (
    STEP75_DIR /
    "step75_marida_training_history.json"
)

OUTPUT_SUMMARY = (
    STEP75_DIR /
    "step75_marida_training_summary.json"
)

OUTPUT_AUDIT = (
    STEP75_DIR /
    "step75_marida_training_audit.json"
)

OUTPUT_CLASS_WEIGHTS = (
    STEP75_DIR /
    "step75_marida_class_weights.csv"
)

OUTPUT_TRAIN_DISTRIBUTION = (
    STEP75_DIR /
    "step75_marida_train_distribution.csv"
)

OUTPUT_VAL_DISTRIBUTION = (
    STEP75_DIR /
    "step75_marida_validation_distribution.csv"
)

OUTPUT_MODEL_HASH = (
    STEP75_DIR /
    "step75_marida_model_sha256.txt"
)

OUTPUT_LATEST_MODEL = (
    STEP75_DIR /
    "step75_marida_latest_model.keras"
)

OUTPUT_FINITE_AUDIT = (
    STEP75_DIR /
    "step75_marida_finite_image_audit.csv"
)

OUTPUT_EXCLUDED_PATCHES = (
    STEP75_DIR /
    "step75_marida_excluded_invalid_images.csv"
)


# ======================================================================
# TRAINING CONFIGURATION
# ======================================================================

IMAGE_SIZE = 256

INPUT_CHANNELS = 11

NUM_CLASSES = 16

BATCH_SIZE = 4

EPOCHS = 30

LEARNING_RATE = 1e-4

DENSE_SARGASSUM_CLASS = 2

SPARSE_SARGASSUM_CLASS = 3

SARGASSUM_CLASSES = {
    DENSE_SARGASSUM_CLASS,
    SPARSE_SARGASSUM_CLASS,
}

MAX_CLASS_WEIGHT = 50.0

SARGASSUM_WEIGHT_MULTIPLIER = 2.0

SEED = 42

# ----------------------------------------------------------------------
# RESUME CONFIGURATION
# ----------------------------------------------------------------------
# The supplied training log shows Epoch 7 completed and the Step 75 model
# was successfully saved immediately before Epoch 8 started.  Therefore
# the corrected script resumes from the saved Epoch-7 model instead of
# unnecessarily repeating Epochs 1-7.
#
# Set RESUME_TRAINING = False only when intentionally starting a completely
# new Step 75 training run.
# ----------------------------------------------------------------------
RESUME_TRAINING = True
RESUME_FROM_EPOCH = 7


# ======================================================================
# ENVIRONMENT
# ======================================================================

np.random.seed(SEED)

tf.random.set_seed(SEED)

STEP75_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ======================================================================
# HELPERS
# ======================================================================

def section(title):

    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def fail(message):

    raise RuntimeError(message)


def sha256_file(path):

    sha = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            sha.update(chunk)

    return sha.hexdigest()


# ======================================================================
# MARIDA ZIP LOCATION
# ======================================================================

def resolve_marida_zip():

    section(
        "0. CHECKING MARIDA DATASET LOCATION"
    )

    if MARIDA_ZIP.exists():

        print(
            "PASS: MARIDA.zip found:"
        )

        print(
            MARIDA_ZIP
        )

        return MARIDA_ZIP

    datasets_dir = BASE_DIR / "datasets"

    candidates = []

    if datasets_dir.exists():

        candidates = list(
            datasets_dir.rglob("MARIDA.zip")
        )

    if len(candidates) == 1:

        found = candidates[0]

        print(
            "WARNING: MARIDA.zip was not found at "
            "the primary path."
        )

        print(
            "FOUND MARIDA.zip at:"
        )

        print(
            found
        )

        return found

    if len(candidates) > 1:

        print(
            "Multiple MARIDA.zip files were found:"
        )

        for candidate in candidates:

            print(
                f"  {candidate}"
            )

        fail(
            "Multiple MARIDA.zip files found. "
            "Keep only the intended original MARIDA dataset."
        )

    fail(
        "MARIDA.zip was not found.\n\n"
        "Expected location:\n"
        f"{MARIDA_ZIP}\n\n"
        "Search location:\n"
        f"{datasets_dir}"
    )


# ======================================================================
# STEP 70 MANIFEST
# ======================================================================

def load_manifest():

    section(
        "1. LOADING STEP 70 MANIFEST"
    )

    if not STEP70_MANIFEST.exists():

        fail(
            "Missing Step 70 manifest:\n"
            f"{STEP70_MANIFEST}"
        )

    df = pd.read_csv(
        STEP70_MANIFEST
    )

    if len(df) != 1381:

        fail(
            f"Unexpected Step 70 row count: {len(df)} "
            f"(expected 1381)."
        )

    required_columns = {

        "patch_id",

        "image_member",

        "classification_member",

        "real_image_reference",

        "real_classification_reference",

        "split",
    }

    missing = sorted(
        required_columns -
        set(df.columns)
    )

    if missing:

        fail(
            "Step 70 manifest is missing required columns:\n"
            +
            "\n".join(
                f"  - {x}"
                for x in missing
            )
        )

    print(
        f"Manifest rows: {len(df):,}"
    )

    print(
        "PASS: Required Step 70 columns found."
    )

    return df


# ======================================================================
# SPLIT VALIDATION
# ======================================================================

def validate_splits(df):

    section(
        "2. VALIDATING OFFICIAL MARIDA SPLITS"
    )

    counts = df["split"].value_counts()

    train_count = int(
        counts.get(
            "train",
            0
        )
    )

    val_count = int(
        counts.get(
            "validation",
            0
        )
    )

    test_count = int(
        counts.get(
            "test",
            0
        )
    )

    print(
        f"Train       : {train_count:6d}"
    )

    print(
        f"Validation  : {val_count:6d}"
    )

    print(
        f"Test        : {test_count:6d}"
    )

    if train_count != 694:

        fail(
            "Official train split count changed."
        )

    if val_count != 328:

        fail(
            "Official validation split count changed."
        )

    if test_count != 359:

        fail(
            "Official test split count changed."
        )

    print()
    print(
        "PASS: Official MARIDA split counts preserved."
    )

    train_df = df[
        df["split"] == "train"
    ].copy()

    val_df = df[
        df["split"] == "validation"
    ].copy()

    test_df = df[
        df["split"] == "test"
    ].copy()

    return (
        train_df,
        val_df,
        test_df
    )


# ======================================================================
# MARIDA ZIP VALIDATION
# ======================================================================

def validate_marida_zip(marida_zip):

    section(
        "3. VERIFYING ORIGINAL MARIDA ZIP"
    )

    if not marida_zip.exists():

        fail(
            f"MARIDA.zip does not exist:\n"
            f"{marida_zip}"
        )

    try:

        with zipfile.ZipFile(
            marida_zip,
            "r"
        ) as z:

            members = z.namelist()

            print(
                f"ZIP members: {len(members):,}"
            )

            if not members:

                fail(
                    "MARIDA.zip contains no files."
                )

            bad_file = z.testzip()

            if bad_file is not None:

                fail(
                    "MARIDA.zip contains a corrupted member:\n"
                    f"{bad_file}"
                )

            tif_members = [

                name

                for name in members

                if name.lower().endswith(
                    (
                        ".tif",
                        ".tiff"
                    )
                )
            ]

            print(
                f"TIFF members: {len(tif_members):,}"
            )

            if len(tif_members) == 0:

                fail(
                    "No TIFF files were found inside MARIDA.zip."
                )

    except zipfile.BadZipFile:

        fail(
            "MARIDA.zip is not a valid ZIP archive."
        )

    print(
        "PASS: MARIDA.zip is valid."
    )

    print(
        "PASS: MARIDA dataset will be read-only."
    )

    print(
        "PASS: TIFF files are available."
    )


# ======================================================================
# COLUMN RESOLUTION
# ======================================================================

def find_column(
    df,
    candidates
):

    lower_map = {

        str(column).strip().lower():
        column

        for column in df.columns
    }

    for candidate in candidates:

        key = candidate.strip().lower()

        if key in lower_map:

            return lower_map[key]

    return None


def resolve_image_and_mask_columns(df):

    image_column = find_column(
        df,
        [
            "image_member",
            "real_image_reference",
            "image_name",
            "image_file",
            "image_path",
        ],
    )

    mask_column = find_column(
        df,
        [
            "classification_member",
            "real_classification_reference",
            "classification_mask_path",
            "classification_mask",
            "mask_path",
            "mask",
            "mask_file",
        ],
    )

    if image_column is None:

        fail(
            "Could not identify the Step 70 image column.\n"
            f"Columns found: {list(df.columns)}"
        )

    if mask_column is None:

        fail(
            "Could not identify the Step 70 classification column.\n"
            f"Columns found: {list(df.columns)}"
        )

    return (
        image_column,
        mask_column
    )


# ======================================================================
# ZIP MEMBER LOOKUP
# ======================================================================

def build_zip_lookup(zip_file):

    lookup = {}

    for name in zip_file.namelist():

        normalized = (
            name
            .replace("\\", "/")
            .strip()
            .lower()
        )

        lookup[normalized] = name

        lookup[
            normalized.lstrip("/")
        ] = name

    return lookup


def resolve_zip_member(
    reference,
    member_lookup
):

    if reference is None:

        return None

    if pd.isna(reference):

        return None

    reference = str(
        reference
    ).strip()

    if not reference:

        return None

    normalized_reference = (
        reference
        .replace("\\", "/")
        .strip()
        .lstrip("/")
        .lower()
    )

    if normalized_reference in member_lookup:

        return member_lookup[
            normalized_reference
        ]

    suffix_matches = []

    for normalized_name, real_name in member_lookup.items():

        if (
            normalized_name.endswith(
                "/" + normalized_reference
            )
            or normalized_name == normalized_reference
        ):

            suffix_matches.append(
                real_name
            )

    unique_matches = list(
        dict.fromkeys(
            suffix_matches
        )
    )

    if len(unique_matches) == 1:

        return unique_matches[0]

    return None


# ======================================================================
# TIFF ARRAY LOADING
# ======================================================================

def _read_zip_member_to_temp_file(zip_file, real_name):
    """
    Extract ONE MARIDA ZIP member to a temporary file using a streaming copy.

    IMPORTANT:
        The previous implementation used f.read(), which materialized the
        entire decompressed ZIP member in RAM.  That is the direct cause of
        the observed MemoryError on S2_21-2-17_16PCC_14.tif.

        This function keeps the original MARIDA.zip untouched and avoids
        holding the whole compressed member in memory.
    """

    suffix = Path(real_name).suffix.lower()
    temp_file = tempfile.NamedTemporaryFile(
        prefix="sargawatch_marida_",
        suffix=suffix,
        delete=False,
    )
    temp_path = Path(temp_file.name)
    temp_file.close()

    try:
        with zip_file.open(real_name, "r") as source:
            with open(temp_path, "wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
        return temp_path
    except Exception as exc:
        try:
            temp_path.unlink(missing_ok=True)
        except Exception:
            pass
        fail(
            "Could not stream MARIDA ZIP member to temporary storage:\n"
            f"{real_name}\n"
            f"Error: {exc}"
        )


def _load_temp_array(temp_path, real_name):
    """Load an extracted MARIDA array without retaining the temp file."""

    lower_name = real_name.lower()

    try:
        if lower_name.endswith((".tif", ".tiff")):
            array = tifffile.imread(temp_path)
            return np.asarray(array)

        if lower_name.endswith(".npy"):
            return np.load(
                temp_path,
                allow_pickle=False,
            )

        if lower_name.endswith(".npz"):
            with np.load(
                temp_path,
                allow_pickle=False,
            ) as data:
                keys = list(data.keys())
                if not keys:
                    return None
                return np.asarray(data[keys[0]])

        return None

    except Exception as exc:
        fail(
            "Could not decode MARIDA ZIP member:\n"
            f"{real_name}\n"
            f"Error: {exc}"
        )
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except Exception:
            pass


# ======================================================================
# ARRAY LOADING
# ======================================================================

def load_array_from_reference(
    reference,
    zip_file,
    member_lookup,
):

    if reference is None:
        return None

    if pd.isna(reference):
        return None

    reference = str(reference).strip()

    if not reference:
        return None

    # --------------------------------------------------------------
    # Direct filesystem path.
    # --------------------------------------------------------------

    path = Path(reference)

    if path.exists():

        suffix = path.suffix.lower()

        if suffix == ".npy":
            try:
                return np.load(
                    path,
                    allow_pickle=False,
                )
            except Exception as exc:
                fail(
                    "Could not read NPY file:\n"
                    f"{path}\n"
                    f"Error: {exc}"
                )

        if suffix == ".npz":
            try:
                with np.load(
                    path,
                    allow_pickle=False,
                ) as data:
                    keys = list(data.keys())
                    if not keys:
                        return None
                    return np.asarray(data[keys[0]])
            except Exception as exc:
                fail(
                    "Could not read NPZ file:\n"
                    f"{path}\n"
                    f"Error: {exc}"
                )

        if suffix in (".tif", ".tiff"):
            try:
                return np.asarray(tifffile.imread(path))
            except Exception as exc:
                fail(
                    "Could not read TIFF file:\n"
                    f"{path}\n"
                    f"Error: {exc}"
                )

    # --------------------------------------------------------------
    # ZIP member.
    # --------------------------------------------------------------

    real_name = resolve_zip_member(
        reference,
        member_lookup,
    )

    if real_name is None:
        return None

    # --------------------------------------------------------------
    # CRITICAL MEMORY FIX:
    # NEVER call ZipExtFile.read() without a size here.
    #
    # The old implementation did:
    #     raw_data = f.read()
    #
    # That decompressed the complete TIFF into RAM and caused:
    #     MemoryError: Unable to allocate output buffer
    #
    # We stream the ZIP member to disk instead.
    # --------------------------------------------------------------

    temp_path = _read_zip_member_to_temp_file(
        zip_file,
        real_name,
    )

    return _load_temp_array(
        temp_path,
        real_name,
    )


# ======================================================================
# ARRAY NORMALIZATION
# ======================================================================

def extract_array(
    reference,
    zip_file,
    member_lookup,
):

    arr = load_array_from_reference(
        reference,
        zip_file,
        member_lookup
    )

    if arr is None:

        return None

    arr = np.asarray(
        arr
    )

    if (
        arr.ndim == 3
        and arr.shape[-1] == 1
    ):

        arr = arr[
            ...,
            0
        ]

    if (
        arr.ndim == 3
        and arr.shape[0] == 1
    ):

        arr = arr[
            0,
            ...
        ]

    return arr


# ======================================================================
# IMAGE SHAPE NORMALIZATION
# ======================================================================

def normalize_image_array(
    image,
    patch_id,
    reference
):

    image = np.asarray(
        image
    )

    if image.shape == (
        IMAGE_SIZE,
        IMAGE_SIZE,
        INPUT_CHANNELS
    ):

        return image

    if image.shape == (
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE
    ):

        return np.transpose(
            image,
            (
                1,
                2,
                0
            )
        )

    if image.shape == (
        IMAGE_SIZE,
        INPUT_CHANNELS,
        IMAGE_SIZE
    ):

        return np.transpose(
            image,
            (
                0,
                2,
                1
            )
        )

    fail(
        "Unexpected image shape for "
        f"patch {patch_id}: {image.shape}\n"
        f"Reference: {reference}\n"
        "Expected:\n"
        f"  {(IMAGE_SIZE, IMAGE_SIZE, INPUT_CHANNELS)}\n"
        f"  {(INPUT_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)}"
    )


# ======================================================================
# MASK SHAPE NORMALIZATION
# ======================================================================

def normalize_mask_array(
    mask,
    patch_id,
    reference
):

    mask = np.asarray(
        mask
    )

    if mask.shape == (
        IMAGE_SIZE,
        IMAGE_SIZE
    ):

        return mask

    if mask.shape == (
        IMAGE_SIZE,
        IMAGE_SIZE,
        1
    ):

        return mask[
            ...,
            0
        ]

    if mask.shape == (
        1,
        IMAGE_SIZE,
        IMAGE_SIZE
    ):

        return mask[
            0,
            ...
        ]

    fail(
        "Unexpected classification mask shape for "
        f"patch {patch_id}: {mask.shape}\n"
        f"Reference: {reference}\n"
        "Expected:\n"
        f"  {(IMAGE_SIZE, IMAGE_SIZE)}"
    )


# ======================================================================
# MASK VALIDATION
# ======================================================================

def validate_classification_mask(
    mask,
    patch_id,
    reference
):

    mask = np.asarray(
        mask
    )

    # --------------------------------------------------------------
    # Finite-value validation BEFORE integer conversion.
    # --------------------------------------------------------------

    mask_float = np.asarray(
        mask,
        dtype=np.float64
    )

    if not np.isfinite(
        mask_float
    ).all():

        nan_count = int(
            np.isnan(mask_float).sum()
        )

        inf_count = int(
            np.isinf(mask_float).sum()
        )

        fail(
            "Classification mask contains NaN or "
            "infinite values.\n"
            f"Patch: {patch_id}\n"
            f"Reference: {reference}\n"
            f"NaN count: {nan_count}\n"
            f"Inf count: {inf_count}"
        )

    # --------------------------------------------------------------
    # Verify integer-like class values.
    # --------------------------------------------------------------

    rounded = np.rint(
        mask_float
    )

    if not np.array_equal(
        mask_float,
        rounded
    ):

        fail(
            "Classification mask contains non-integer "
            "class values.\n"
            f"Patch: {patch_id}\n"
            f"Reference: {reference}"
        )

    mask_int = np.asarray(
        rounded,
        dtype=np.int64
    )

    # --------------------------------------------------------------
    # Verify class range.
    # --------------------------------------------------------------

    invalid_values = (
        (mask_int < 0)
        |
        (mask_int >= NUM_CLASSES)
    )

    if np.any(
        invalid_values
    ):

        invalid_unique = np.unique(
            mask_int[
                invalid_values
            ]
        )

        fail(
            "Classification mask contains class values "
            f"outside 0-{NUM_CLASSES - 1}.\n"
            f"Patch: {patch_id}\n"
            f"Reference: {reference}\n"
            f"Invalid values: {invalid_unique.tolist()}"
        )

    return mask_int


# ======================================================================
# MANIFEST REFERENCE VALIDATION
# ======================================================================

def validate_manifest_references(
    train_df,
    val_df,
    marida_zip,
):

    section(
        "4. VALIDATING TRAIN/VALIDATION REFERENCES"
    )

    image_column, mask_column = (
        resolve_image_and_mask_columns(
            train_df
        )
    )

    print(
        f"Image reference column: {image_column}"
    )

    print(
        f"Mask reference column : {mask_column}"
    )

    combined = pd.concat(
        [
            train_df,
            val_df
        ],
        ignore_index=True
    )

    with zipfile.ZipFile(
        marida_zip,
        "r"
    ) as z:

        member_lookup = build_zip_lookup(
            z
        )

        for position, row in combined.iterrows():

            image_ref = row[
                image_column
            ]

            mask_ref = row[
                mask_column
            ]

            image_member = resolve_zip_member(
                image_ref,
                member_lookup
            )

            mask_member = resolve_zip_member(
                mask_ref,
                member_lookup
            )

            patch_id = row.get(
                "patch_id",
                position
            )

            if image_member is None:

                fail(
                    "Image reference could not be resolved "
                    f"for patch {patch_id}:\n"
                    f"{image_ref}"
                )

            if mask_member is None:

                fail(
                    "Classification reference could not be resolved "
                    f"for patch {patch_id}:\n"
                    f"{mask_ref}"
                )

            lower_image = image_member.lower()

            lower_mask = mask_member.lower()

            supported_formats = (
                ".tif",
                ".tiff",
                ".npy",
                ".npz"
            )

            if not lower_image.endswith(
                supported_formats
            ):

                fail(
                    "Unsupported image file format:\n"
                    f"{image_member}"
                )

            if not lower_mask.endswith(
                supported_formats
            ):

                fail(
                    "Unsupported classification file format:\n"
                    f"{mask_member}"
                )

    print(
        f"PASS: {len(combined)} "
        "train/validation references resolved."
    )

    print(
        "PASS: Official test image/mask members were not opened."
    )


# ======================================================================
# FINITE IMAGE AUDIT
# ======================================================================

def audit_finite_images(
    train_df,
    val_df,
    marida_zip,
):

    section(
        "5. PRE-TRAINING REAL IMAGE FINITE-VALUE AUDIT"
    )

    print(
        "IMPORTANT:"
    )

    print(
        "Original MARIDA TIFF values will NOT be modified."
    )

    print(
        "NaN/Inf values will NOT be imputed."
    )

    print(
        "Invalid image patches will be explicitly excluded "
        "from training/validation."
    )

    print(
        "Official test images will NOT be opened."
    )

    image_column, mask_column = (
        resolve_image_and_mask_columns(
            train_df
        )
    )

    records = []

    invalid_records = []

    valid_train_indices = []

    valid_val_indices = []

    total_to_audit = (
        len(train_df) +
        len(val_df)
    )

    completed = 0

    with zipfile.ZipFile(
        marida_zip,
        "r"
    ) as z:

        member_lookup = build_zip_lookup(
            z
        )

        # ----------------------------------------------------------
        # TRAIN
        # ----------------------------------------------------------

        print()
        print(
            "AUDITING TRAIN IMAGES"
        )

        for dataframe_index, row in train_df.iterrows():

            patch_id = row.get(
                "patch_id",
                dataframe_index
            )

            reference = row[
                image_column
            ]

            try:

                image = extract_array(
                    reference,
                    z,
                    member_lookup
                )

                if image is None:

                    invalid_records.append(
                        {
                            "patch_id": str(patch_id),
                            "split": "train",
                            "image_reference": str(reference),
                            "status": "INVALID",
                            "reason": "IMAGE_NOT_FOUND",
                            "nan_count": None,
                            "inf_count": None,
                        }
                    )

                else:

                    image = normalize_image_array(
                        image,
                        patch_id,
                        reference
                    )

                    image_float = np.asarray(
                        image,
                        dtype=np.float32
                    )

                    nan_count = int(
                        np.isnan(
                            image_float
                        ).sum()
                    )

                    inf_count = int(
                        np.isinf(
                            image_float
                        ).sum()
                    )

                    finite = (
                        np.isfinite(
                            image_float
                        ).all()
                    )

                    if not finite:

                        invalid_records.append(
                            {
                                "patch_id": str(patch_id),
                                "split": "train",
                                "image_reference": str(reference),
                                "status": "INVALID",
                                "reason": "NAN_OR_INFINITE_VALUES",
                                "nan_count": nan_count,
                                "inf_count": inf_count,
                            }
                        )

                    else:

                        records.append(
                            {
                                "patch_id": str(patch_id),
                                "split": "train",
                                "image_reference": str(reference),
                                "status": "VALID",
                                "reason": "FINITE",
                                "nan_count": 0,
                                "inf_count": 0,
                            }
                        )

                        valid_train_indices.append(
                            dataframe_index
                        )

            except Exception as exc:

                invalid_records.append(
                    {
                        "patch_id": str(patch_id),
                        "split": "train",
                        "image_reference": str(reference),
                        "status": "INVALID",
                        "reason": f"READ_OR_SHAPE_ERROR: {exc}",
                        "nan_count": None,
                        "inf_count": None,
                    }
                )

            completed += 1

            if (
                completed % 50 == 0
                or completed == total_to_audit
            ):

                print(
                    f"Audit progress: "
                    f"{completed}/{total_to_audit}"
                )

        # ----------------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------------

        print()
        print(
            "AUDITING VALIDATION IMAGES"
        )

        for dataframe_index, row in val_df.iterrows():

            patch_id = row.get(
                "patch_id",
                dataframe_index
            )

            reference = row[
                image_column
            ]

            try:

                image = extract_array(
                    reference,
                    z,
                    member_lookup
                )

                if image is None:

                    invalid_records.append(
                        {
                            "patch_id": str(patch_id),
                            "split": "validation",
                            "image_reference": str(reference),
                            "status": "INVALID",
                            "reason": "IMAGE_NOT_FOUND",
                            "nan_count": None,
                            "inf_count": None,
                        }
                    )

                else:

                    image = normalize_image_array(
                        image,
                        patch_id,
                        reference
                    )

                    image_float = np.asarray(
                        image,
                        dtype=np.float32
                    )

                    nan_count = int(
                        np.isnan(
                            image_float
                        ).sum()
                    )

                    inf_count = int(
                        np.isinf(
                            image_float
                        ).sum()
                    )

                    finite = (
                        np.isfinite(
                            image_float
                        ).all()
                    )

                    if not finite:

                        invalid_records.append(
                            {
                                "patch_id": str(patch_id),
                                "split": "validation",
                                "image_reference": str(reference),
                                "status": "INVALID",
                                "reason": "NAN_OR_INFINITE_VALUES",
                                "nan_count": nan_count,
                                "inf_count": inf_count,
                            }
                        )

                    else:

                        records.append(
                            {
                                "patch_id": str(patch_id),
                                "split": "validation",
                                "image_reference": str(reference),
                                "status": "VALID",
                                "reason": "FINITE",
                                "nan_count": 0,
                                "inf_count": 0,
                            }
                        )

                        valid_val_indices.append(
                            dataframe_index
                        )

            except Exception as exc:

                invalid_records.append(
                    {
                        "patch_id": str(patch_id),
                        "split": "validation",
                        "image_reference": str(reference),
                        "status": "INVALID",
                        "reason": f"READ_OR_SHAPE_ERROR: {exc}",
                        "nan_count": None,
                        "inf_count": None,
                    }
                )

            completed += 1

            if (
                completed % 50 == 0
                or completed == total_to_audit
            ):

                print(
                    f"Audit progress: "
                    f"{completed}/{total_to_audit}"
                )

    finite_df = pd.DataFrame(
        records
    )

    excluded_df = pd.DataFrame(
        invalid_records
    )

    finite_df.to_csv(
        OUTPUT_FINITE_AUDIT,
        index=False
    )

    excluded_df.to_csv(
        OUTPUT_EXCLUDED_PATCHES,
        index=False
    )

    # --------------------------------------------------------------
    # Report.
    # --------------------------------------------------------------

    train_invalid = int(
        (
            excluded_df["split"] == "train"
        ).sum()
    ) if not excluded_df.empty else 0

    val_invalid = int(
        (
            excluded_df["split"] == "validation"
        ).sum()
    ) if not excluded_df.empty else 0

    train_valid = len(
        valid_train_indices
    )

    val_valid = len(
        valid_val_indices
    )

    print()
    print(
        "FINITE IMAGE AUDIT RESULT"
    )

    print(
        f"Train images checked       : {len(train_df)}"
    )

    print(
        f"Train finite images        : {train_valid}"
    )

    print(
        f"Train invalid images       : {train_invalid}"
    )

    print(
        f"Validation images checked  : {len(val_df)}"
    )

    print(
        f"Validation finite images   : {val_valid}"
    )

    print(
        f"Validation invalid images : {val_invalid}"
    )

    print()

    if not excluded_df.empty:

        print(
            "INVALID IMAGE PATCHES"
        )

        for _, row in excluded_df.iterrows():

            print(
                f"  {row['split']:12s} "
                f"{row['patch_id']} | "
                f"{row['reason']} | "
                f"NaN={row['nan_count']} | "
                f"Inf={row['inf_count']}"
            )

    else:

        print(
            "No invalid train/validation images detected."
        )

    print()

    if train_valid == 0:

        fail(
            "No finite training images remain."
        )

    if val_valid == 0:

        fail(
            "No finite validation images remain."
        )

    # --------------------------------------------------------------
    # Filter only image usability.
    #
    # Original manifest remains untouched.
    # --------------------------------------------------------------

    valid_train_df = train_df.loc[
        valid_train_indices
    ].copy()

    valid_val_df = val_df.loc[
        valid_val_indices
    ].copy()

    valid_train_df.reset_index(
        drop=True,
        inplace=True
    )

    valid_val_df.reset_index(
        drop=True,
        inplace=True
    )

    print()
    print(
        "PASS: Finite train/validation datasets prepared."
    )

    print(
        "PASS: No MARIDA source values were changed."
    )

    print(
        "PASS: No NaN/Inf values were replaced."
    )

    print(
        "PASS: Invalid patches were explicitly audited."
    )

    return (
        valid_train_df,
        valid_val_df,
        finite_df,
        excluded_df
    )


# ======================================================================
# CLASS DISTRIBUTION
# ======================================================================

def calculate_distribution(
    df,
    split_name,
    marida_zip,
):

    section(
        f"6. ANALYZING {split_name.upper()} CLASS DISTRIBUTION"
    )

    _, mask_column = (
        resolve_image_and_mask_columns(
            df
        )
    )

    counts = np.zeros(
        NUM_CLASSES,
        dtype=np.int64
    )

    patches_with_sargassum = 0

    processed = 0

    with zipfile.ZipFile(
        marida_zip,
        "r"
    ) as z:

        member_lookup = build_zip_lookup(
            z
        )

        for _, row in df.iterrows():

            reference = row[
                mask_column
            ]

            mask = extract_array(
                reference,
                z,
                member_lookup
            )

            patch_id = row.get(
                "patch_id",
                processed
            )

            if mask is None:

                fail(
                    "Could not load classification mask:\n"
                    f"{reference}\n"
                    f"Patch: {patch_id}"
                )

            mask = normalize_mask_array(
                mask,
                patch_id,
                reference
            )

            # ------------------------------------------------------
            # NEW MASK FINITE + CLASS VALIDATION
            # ------------------------------------------------------

            mask = validate_classification_mask(
                mask,
                patch_id,
                reference
            )

            unique, values = np.unique(
                mask,
                return_counts=True
            )

            for cls, count in zip(
                unique,
                values
            ):

                cls = int(
                    cls
                )

                counts[
                    cls
                ] += int(
                    count
                )

            if np.any(
                np.isin(
                    mask,
                    list(
                        SARGASSUM_CLASSES
                    )
                )
            ):

                patches_with_sargassum += 1

            processed += 1

            if (
                processed % 100 == 0
                or processed == len(df)
            ):

                print(
                    f"Analyzed "
                    f"{split_name.lower()} masks: "
                    f"{processed}/{len(df)}"
                )

    total = int(
        counts.sum()
    )

    if total <= 0:

        fail(
            f"No valid pixels found in "
            f"{split_name} split."
        )

    rows = []

    print()
    print(
        f"{split_name.upper()} CLASS DISTRIBUTION"
    )

    for cls in range(
        NUM_CLASSES
    ):

        percentage = (
            counts[cls]
            /
            total
            *
            100.0
        )

        print(
            f"Class {cls:<2d}: "
            f"{counts[cls]:,} pixels "
            f"({percentage:.6f}%)"
        )

        rows.append(
            {
                "class": cls,
                "pixel_count": int(
                    counts[cls]
                ),
                "percentage": float(
                    percentage
                ),
            }
        )

    sargassum_pixels = int(
        sum(
            counts[c]
            for c in SARGASSUM_CLASSES
        )
    )

    print()
    print(
        f"Total pixels: {total:,}"
    )

    print(
        "Dense Sargassum pixels: "
        f"{counts[DENSE_SARGASSUM_CLASS]:,}"
    )

    print(
        "Sparse Sargassum pixels: "
        f"{counts[SPARSE_SARGASSUM_CLASS]:,}"
    )

    print(
        "Total Sargassum pixels: "
        f"{sargassum_pixels:,}"
    )

    print(
        "Sargassum percentage: "
        f"{sargassum_pixels / total * 100:.6f}%"
    )

    print(
        "Sargassum-containing patches: "
        f"{patches_with_sargassum}"
    )

    return (
        counts,
        pd.DataFrame(rows),
        patches_with_sargassum,
    )


# ======================================================================
# CLASS WEIGHTS
# ======================================================================

def calculate_class_weights(
    train_counts
):

    section(
        "7. CALCULATING CORRECTED CLASS WEIGHTS"
    )

    nonzero_counts = train_counts[
        train_counts > 0
    ]

    if len(nonzero_counts) == 0:

        fail(
            "No non-zero training classes found."
        )

    median_frequency = float(
        np.median(
            nonzero_counts
        )
    )

    weights = np.ones(
        NUM_CLASSES,
        dtype=np.float32
    )

    for cls in range(
        NUM_CLASSES
    ):

        count = int(
            train_counts[cls]
        )

        if count <= 0:

            weights[cls] = 1.0

        else:

            weight = (
                median_frequency
                /
                float(count)
            )

            weights[cls] = float(
                weight
            )

    # --------------------------------------------------------------
    # Additional Sargassum emphasis.
    # --------------------------------------------------------------

    for cls in SARGASSUM_CLASSES:

        weights[cls] *= (
            SARGASSUM_WEIGHT_MULTIPLIER
        )

    # --------------------------------------------------------------
    # Safety clipping.
    # --------------------------------------------------------------

    weights = np.clip(
        weights,
        1.0,
        MAX_CLASS_WEIGHT
    )

    rows = []

    print()
    print(
        "CORRECTED CLASS WEIGHTS"
    )

    for cls in range(
        NUM_CLASSES
    ):

        print(
            f"Class {cls:<2d}: "
            f"count={train_counts[cls]:,} "
            f"weight={weights[cls]:.6f}"
        )

        rows.append(
            {
                "class": cls,
                "train_pixel_count": int(
                    train_counts[cls]
                ),
                "class_weight": float(
                    weights[cls]
                ),
            }
        )

    pd.DataFrame(
        rows
    ).to_csv(
        OUTPUT_CLASS_WEIGHTS,
        index=False
    )

    return weights


# ======================================================================
# MARIDA SEQUENCE
# ======================================================================

class MaridaSequence(
    tf.keras.utils.Sequence
):

    def __init__(
        self,
        dataframe,
        batch_size,
        image_column,
        mask_column,
        marida_zip,
    ):

        super().__init__()

        self.df = dataframe.reset_index(
            drop=True
        )

        self.batch_size = batch_size

        self.image_column = image_column

        self.mask_column = mask_column

        self.marida_zip = marida_zip

        # ----------------------------------------------------------
        # Fixed order.
        # ----------------------------------------------------------

        self.indices = np.arange(
            len(self.df)
        )

    def __len__(self):

        return int(
            np.ceil(
                len(self.df)
                /
                self.batch_size
            )
        )

    def __getitem__(
        self,
        index
    ):

        batch_indices = self.indices[
            index * self.batch_size:
            (index + 1) * self.batch_size
        ]

        images = []

        masks = []

        with zipfile.ZipFile(
            self.marida_zip,
            "r"
        ) as z:

            member_lookup = build_zip_lookup(
                z
            )

            for idx in batch_indices:

                row = self.df.iloc[
                    idx
                ]

                patch_id = row.get(
                    "patch_id",
                    idx
                )

                image_reference = row[
                    self.image_column
                ]

                mask_reference = row[
                    self.mask_column
                ]

                image = extract_array(
                    image_reference,
                    z,
                    member_lookup
                )

                mask = extract_array(
                    mask_reference,
                    z,
                    member_lookup
                )

                if image is None:

                    fail(
                        "Could not load image "
                        f"for patch {patch_id}.\n"
                        f"Image member: "
                        f"{image_reference}"
                    )

                if mask is None:

                    fail(
                        "Could not load classification mask "
                        f"for patch {patch_id}.\n"
                        f"Mask member: "
                        f"{mask_reference}"
                    )

                image = normalize_image_array(
                    image,
                    patch_id,
                    image_reference
                )

                mask = normalize_mask_array(
                    mask,
                    patch_id,
                    mask_reference
                )

                # --------------------------------------------------
                # Image conversion.
                # --------------------------------------------------

                image = np.asarray(
                    image,
                    dtype=np.float32
                )

                # --------------------------------------------------
                # Image finite-value safety.
                #
                # This should never fail because Step 75 performs
                # a complete finite-value audit before training.
                # --------------------------------------------------

                if not np.isfinite(
                    image
                ).all():

                    nan_count = int(
                        np.isnan(image).sum()
                    )

                    inf_count = int(
                        np.isinf(image).sum()
                    )

                    fail(
                        "UNEXPECTED FINITE-VALUE FAILURE.\n"
                        "This image passed the pre-training audit "
                        "but contains NaN or Inf.\n"
                        f"Patch: {patch_id}\n"
                        f"Image member: {image_reference}\n"
                        f"NaN count: {nan_count}\n"
                        f"Inf count: {inf_count}"
                    )

                # --------------------------------------------------
                # Mask validation BEFORE integer conversion.
                # --------------------------------------------------

                mask = validate_classification_mask(
                    mask,
                    patch_id,
                    mask_reference
                )

                # --------------------------------------------------
                # Shape checks.
                # --------------------------------------------------

                if image.shape != (
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                    INPUT_CHANNELS
                ):

                    fail(
                        "Unexpected image shape for "
                        f"patch {patch_id}: "
                        f"{image.shape}"
                    )

                if mask.shape != (
                    IMAGE_SIZE,
                    IMAGE_SIZE
                ):

                    fail(
                        "Unexpected mask shape for "
                        f"patch {patch_id}: "
                        f"{mask.shape}"
                    )

                images.append(
                    image
                )

                masks.append(
                    mask.astype(
                        np.int32,
                        copy=False
                    )
                )

        return (
            np.stack(images),
            np.stack(masks)
        )

    def on_epoch_end(self):

        # ----------------------------------------------------------
        # NO SHUFFLING.
        # ----------------------------------------------------------

        pass


# ======================================================================
# WEIGHTED DICE LOSS
# ======================================================================

def weighted_dice_loss(
    y_true,
    y_pred,
    class_weights,
):

    y_true = tf.cast(
        y_true,
        tf.int32
    )

    y_true_one_hot = tf.one_hot(
        y_true,
        depth=NUM_CLASSES
    )

    y_pred = tf.clip_by_value(
        y_pred,
        1e-7,
        1.0 - 1e-7
    )

    losses = []

    active_weights = []

    for cls in range(
        NUM_CLASSES
    ):

        true_cls = (
            y_true_one_hot[
                ...,
                cls
            ]
        )

        pred_cls = (
            y_pred[
                ...,
                cls
            ]
        )

        true_sum = tf.reduce_sum(
            true_cls
        )

        pred_sum = tf.reduce_sum(
            pred_cls
        )

        intersection = tf.reduce_sum(
            true_cls *
            pred_cls
        )

        present = tf.cast(
            tf.logical_or(
                true_sum > 0.0,
                pred_sum > 0.0
            ),
            tf.float32
        )

        denominator = (
            true_sum
            +
            pred_sum
            +
            1e-6
        )

        dice = (
            2.0 *
            intersection
            /
            denominator
        )

        cls_loss = (
            1.0 -
            dice
        ) * class_weights[cls]

        losses.append(
            cls_loss *
            present
        )

        active_weights.append(
            class_weights[cls] *
            present
        )

    losses = tf.stack(
        losses
    )

    active_weights = tf.stack(
        active_weights
    )

    return (
        tf.reduce_sum(
            losses
        )
        /
        tf.maximum(
            tf.reduce_sum(
                active_weights
            ),
            1e-6
        )
    )


# ======================================================================
# COMBINED LOSS
# ======================================================================

def create_combined_loss(
    class_weights
):

    weights = tf.constant(
        class_weights,
        dtype=tf.float32
    )

    def combined_loss(
        y_true,
        y_pred
    ):

        y_true = tf.cast(
            y_true,
            tf.int32
        )

        y_true_one_hot = tf.one_hot(
            y_true,
            depth=NUM_CLASSES
        )

        y_pred_safe = tf.clip_by_value(
            y_pred,
            1e-7,
            1.0 - 1e-7
        )

        # ----------------------------------------------------------
        # Weighted categorical cross entropy.
        # ----------------------------------------------------------

        pixel_weights = tf.reduce_sum(
            y_true_one_hot *
            weights,
            axis=-1
        )

        ce = -tf.reduce_sum(
            y_true_one_hot *
            tf.math.log(
                y_pred_safe
            ),
            axis=-1
        )

        weighted_ce = (
            tf.reduce_sum(
                ce *
                pixel_weights
            )
            /
            tf.maximum(
                tf.reduce_sum(
                    pixel_weights
                ),
                1e-6
            )
        )

        # ----------------------------------------------------------
        # Weighted Dice.
        # ----------------------------------------------------------

        dice = weighted_dice_loss(
            y_true,
            y_pred_safe,
            weights
        )

        # ----------------------------------------------------------
        # Combined objective.
        # ----------------------------------------------------------

        return (
            0.70 *
            weighted_ce
            +
            0.30 *
            dice
        )

    return combined_loss


# ======================================================================
# MODEL
# ======================================================================

def build_model():

    section(
        "8. BUILDING CORRECTED MARIDA MODEL"
    )

    inputs = layers.Input(
        shape=(
            IMAGE_SIZE,
            IMAGE_SIZE,
            INPUT_CHANNELS
        ),
        name="marida_input"
    )

    # --------------------------------------------------------------
    # Encoder
    # --------------------------------------------------------------

    c1 = layers.Conv2D(
        32,
        3,
        padding="same",
        activation="relu"
    )(inputs)

    c1 = layers.Conv2D(
        32,
        3,
        padding="same",
        activation="relu"
    )(c1)

    p1 = layers.MaxPooling2D()(c1)

    c2 = layers.Conv2D(
        64,
        3,
        padding="same",
        activation="relu"
    )(p1)

    c2 = layers.Conv2D(
        64,
        3,
        padding="same",
        activation="relu"
    )(c2)

    p2 = layers.MaxPooling2D()(c2)

    c3 = layers.Conv2D(
        128,
        3,
        padding="same",
        activation="relu"
    )(p2)

    c3 = layers.Conv2D(
        128,
        3,
        padding="same",
        activation="relu"
    )(c3)

    p3 = layers.MaxPooling2D()(c3)

    # --------------------------------------------------------------
    # Bottleneck
    # --------------------------------------------------------------

    b = layers.Conv2D(
        256,
        3,
        padding="same",
        activation="relu"
    )(p3)

    b = layers.Conv2D(
        256,
        3,
        padding="same",
        activation="relu"
    )(b)

    # --------------------------------------------------------------
    # Decoder
    # --------------------------------------------------------------

    u3 = layers.UpSampling2D()(b)

    u3 = layers.Concatenate()(
        [
            u3,
            c3
        ]
    )

    c4 = layers.Conv2D(
        128,
        3,
        padding="same",
        activation="relu"
    )(u3)

    c4 = layers.Conv2D(
        128,
        3,
        padding="same",
        activation="relu"
    )(c4)

    u2 = layers.UpSampling2D()(c4)

    u2 = layers.Concatenate()(
        [
            u2,
            c2
        ]
    )

    c5 = layers.Conv2D(
        64,
        3,
        padding="same",
        activation="relu"
    )(u2)

    c5 = layers.Conv2D(
        64,
        3,
        padding="same",
        activation="relu"
    )(c5)

    u1 = layers.UpSampling2D()(c5)

    u1 = layers.Concatenate()(
        [
            u1,
            c1
        ]
    )

    c6 = layers.Conv2D(
        32,
        3,
        padding="same",
        activation="relu"
    )(u1)

    c6 = layers.Conv2D(
        32,
        3,
        padding="same",
        activation="relu"
    )(c6)

    outputs = layers.Conv2D(
        NUM_CLASSES,
        1,
        padding="same",
        activation="softmax",
        name="classification_output"
    )(c6)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="SARGAWATCH_MARIDA_CORRECTED_UNet"
    )

    print(
        f"Input shape:  {model.input_shape}"
    )

    print(
        f"Output shape: {model.output_shape}"
    )

    print(
        f"Output classes: {NUM_CLASSES}"
    )

    return model


# ======================================================================
# TRAINING
# ======================================================================

def _load_resume_model(loss_function):
    """Load the already-saved Step 75 model for epoch-8 continuation."""

    if not OUTPUT_MODEL.exists():
        return None

    print()
    print("RESUME CHECK")
    print(f"Existing Step 75 model: {OUTPUT_MODEL}")

    try:
        model = tf.keras.models.load_model(
            OUTPUT_MODEL,
            compile=False,
        )
    except Exception as exc:
        fail(
            "A Step 75 model exists, but it could not be loaded for resume.\n"
            f"Model: {OUTPUT_MODEL}\n"
            f"Error: {exc}"
        )

    expected_input = (
        None,
        IMAGE_SIZE,
        IMAGE_SIZE,
        INPUT_CHANNELS,
    )
    expected_output = (
        None,
        IMAGE_SIZE,
        IMAGE_SIZE,
        NUM_CLASSES,
    )

    if tuple(model.input_shape) != expected_input:
        fail(
            "Resume model input shape does not match Step 75 configuration.\n"
            f"Expected: {expected_input}\n"
            f"Found:    {model.input_shape}"
        )

    if tuple(model.output_shape) != expected_output:
        fail(
            "Resume model output shape does not match Step 75 configuration.\n"
            f"Expected: {expected_output}\n"
            f"Found:    {model.output_shape}"
        )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE,
        ),
        loss=loss_function,
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(
                name="pixel_accuracy"
            )
        ],
    )

    print("PASS: Saved Step 75 model loaded.")
    print(
        f"PASS: Continuing at Epoch {RESUME_FROM_EPOCH + 1}/{EPOCHS}."
    )
    print(
        "NOTE: Optimizer state is reinitialized; model weights are resumed."
    )

    return model


def train_model(
    train_df,
    val_df,
    class_weights,
    marida_zip,
):

    section(
        "9. CORRECTED MARIDA TRAINING"
    )

    image_column, mask_column = (
        resolve_image_and_mask_columns(
            train_df
        )
    )

    val_image_column, val_mask_column = (
        resolve_image_and_mask_columns(
            val_df
        )
    )

    if image_column != val_image_column:
        fail(
            "Image reference column differs between train and validation."
        )

    if mask_column != val_mask_column:
        fail(
            "Classification reference column differs between train and validation."
        )

    print(f"Image column: {image_column}")
    print(f"Classification column: {mask_column}")
    print()
    print(f"Valid training patches:   {len(train_df)}")
    print(f"Valid validation patches: {len(val_df)}")
    print("Test patches used:  0")
    print()
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")
    print()
    print("LOSS:")
    print("  70% weighted categorical cross-entropy")
    print("  30% weighted Dice loss")
    print()
    print("Sargassum classes:")
    print(f"  Dense  = class {DENSE_SARGASSUM_CLASS}")
    print(f"  Sparse = class {SPARSE_SARGASSUM_CLASS}")
    print()
    print("FINITE-VALUE SAFETY:")
    print("  All images passed pre-training finite audit.")
    print("  No NaN replacement.")
    print("  No Inf replacement.")
    print()
    print("MASK SAFETY:")
    print("  Masks checked for NaN.")
    print("  Masks checked for Inf.")
    print("  Masks checked for valid class range.")
    print("  No mask values modified.")

    train_sequence = MaridaSequence(
        train_df,
        BATCH_SIZE,
        image_column,
        mask_column,
        marida_zip,
    )

    val_sequence = MaridaSequence(
        val_df,
        BATCH_SIZE,
        image_column,
        mask_column,
        marida_zip,
    )

    loss_function = create_combined_loss(
        class_weights
    )

    # --------------------------------------------------------------
    # RESUME FROM THE MODEL SAVED AT THE END OF EPOCH 7.
    # --------------------------------------------------------------
    model = None
    initial_epoch = 0

    if RESUME_TRAINING and RESUME_FROM_EPOCH > 0:
        if OUTPUT_MODEL.exists():
            model = _load_resume_model(
                loss_function
            )
            initial_epoch = RESUME_FROM_EPOCH
        else:
            print()
            print(
                "WARNING: Resume was requested, but no saved Step 75 model "
                "was found. Starting from Epoch 1."
            )

    if model is None:
        model = build_model()

        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=LEARNING_RATE
            ),
            loss=loss_function,
            metrics=[
                tf.keras.metrics.SparseCategoricalAccuracy(
                    name="pixel_accuracy"
                )
            ],
        )

    model.summary()

    # --------------------------------------------------------------
    # BEST MODEL CHECKPOINT.
    # --------------------------------------------------------------
    checkpoint = callbacks.ModelCheckpoint(
        filepath=str(
            OUTPUT_MODEL
        ),
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=False,
        mode="min",
        verbose=1,
    )

    # --------------------------------------------------------------
    # LATEST MODEL CHECKPOINT.
    #
    # This is deliberately separate from the best-model checkpoint.
    # If a future run stops after an epoch that does NOT improve val_loss,
    # the latest weights are still available for an exact epoch resume.
    # --------------------------------------------------------------
    latest_model_path = OUTPUT_LATEST_MODEL

    latest_checkpoint = callbacks.ModelCheckpoint(
        filepath=str(
            latest_model_path
        ),
        monitor="loss",
        save_best_only=False,
        save_weights_only=False,
        mode="min",
        save_freq="epoch",
        verbose=0,
    )

    early_stopping = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=7,
        mode="min",
        restore_best_weights=True,
        verbose=1,
    )

    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        mode="min",
        verbose=1,
    )

    print()
    if initial_epoch > 0:
        print(
            f"Resuming corrected training from Epoch {initial_epoch + 1}..."
        )
    else:
        print(
            "Starting corrected training from Epoch 1..."
        )
    print()

    history = model.fit(
        train_sequence,
        validation_data=val_sequence,
        initial_epoch=initial_epoch,
        epochs=EPOCHS,
        callbacks=[
            checkpoint,
            latest_checkpoint,
            early_stopping,
            reduce_lr,
        ],
        shuffle=False,
        verbose=1,
    )

    print()
    print("PASS: Corrected training completed.")

    return (
        model,
        history.history
    )


# ======================================================================
# SAVE RESULTS
# ======================================================================

def save_results(
    train_distribution,
    val_distribution,
    history,
    class_weights,
    marida_zip,
    original_train_count,
    original_val_count,
    valid_train_count,
    valid_val_count,
    excluded_df,
):

    section(
        "10. SAVING STEP 75 RESULTS"
    )

    # --------------------------------------------------------------
    # Training history.
    # --------------------------------------------------------------

    with open(
        OUTPUT_HISTORY,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            {
                key: [
                    float(x)
                    for x in values
                ]

                for key, values
                in history.items()
            },
            f,
            indent=2,
        )

    # --------------------------------------------------------------
    # Distributions.
    # --------------------------------------------------------------

    train_distribution.to_csv(
        OUTPUT_TRAIN_DISTRIBUTION,
        index=False
    )

    val_distribution.to_csv(
        OUTPUT_VAL_DISTRIBUTION,
        index=False
    )

    # --------------------------------------------------------------
    # Model existence.
    # --------------------------------------------------------------

    if not OUTPUT_MODEL.exists():

        fail(
            "Training completed but the Step 75 model file "
            "was not created."
        )

    # --------------------------------------------------------------
    # SHA256.
    # --------------------------------------------------------------

    model_hash = sha256_file(
        OUTPUT_MODEL
    )

    with open(
        OUTPUT_MODEL_HASH,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            model_hash
        )

    # --------------------------------------------------------------
    # History summary.
    # --------------------------------------------------------------

    epochs_completed = len(
        history.get(
            "loss",
            []
        )
    )

    best_val_loss = None

    if history.get(
        "val_loss"
    ):

        best_val_loss = float(
            min(
                history["val_loss"]
            )
        )

    # --------------------------------------------------------------
    # Excluded records.
    # --------------------------------------------------------------

    excluded_records = []

    if (
        excluded_df is not None
        and not excluded_df.empty
    ):

        excluded_records = (
            excluded_df
            .replace(
                {
                    np.nan: None
                }
            )
            .to_dict(
                orient="records"
            )
        )

    # --------------------------------------------------------------
    # Training summary.
    # --------------------------------------------------------------

    summary = {

        "step": 75,

        "status": "COMPLETED",

        "purpose": (
            "Corrected MARIDA training after "
            "Step 74 extreme Sargassum pixel "
            "imbalance diagnosis and pre-training "
            "NaN/Inf image validation."
        ),

        "marida_zip": str(
            marida_zip
        ),

        "original_train_patches":
            original_train_count,

        "original_validation_patches":
            original_val_count,

        "valid_train_patches_used":
            valid_train_count,

        "valid_validation_patches_used":
            valid_val_count,

        "invalid_train_or_validation_patches_excluded":
            len(excluded_records),

        "excluded_invalid_image_patches":
            excluded_records,

        "test_patches_used":
            0,

        "epochs_requested":
            EPOCHS,

        "epochs_completed":
            epochs_completed,

        "best_validation_loss":
            best_val_loss,

        "batch_size":
            BATCH_SIZE,

        "learning_rate":
            LEARNING_RATE,

        "resume_training_enabled":
            RESUME_TRAINING,

        "resume_from_epoch":
            RESUME_FROM_EPOCH,

        "latest_model_checkpoint":
            str(OUTPUT_LATEST_MODEL),

        "num_classes":
            NUM_CLASSES,

        "input_channels":
            INPUT_CHANNELS,

        "dense_sargassum_class":
            DENSE_SARGASSUM_CLASS,

        "sparse_sargassum_class":
            SPARSE_SARGASSUM_CLASS,

        "loss": (
            "0.70 weighted categorical "
            "cross entropy + "
            "0.30 weighted Dice"
        ),

        "sargassum_weight_multiplier":
            SARGASSUM_WEIGHT_MULTIPLIER,

        "maximum_class_weight":
            MAX_CLASS_WEIGHT,

        "model":
            str(OUTPUT_MODEL),

        "model_sha256":
            model_hash,

        "finite_image_audit":
            str(OUTPUT_FINITE_AUDIT),

        "excluded_patch_audit":
            str(OUTPUT_EXCLUDED_PATCHES),

        "test_evaluation_performed":
            False,

        "test_split_used_for_training":
            False,

        "test_split_used_for_validation":
            False,

        "test_split_used_for_model_selection":
            False,

        "test_split_loaded":
            False,

        "new_labels_created":
            False,

        "synthetic_data_created":
            False,

        "augmentation_used":
            False,

        "shuffling_used":
            False,

        "imputation_used":
            False,

        "interpolation_used":
            False,

        "spatial_averaging_used":
            False,

        "temporal_interpolation_used":
            False,

        "nan_values_replaced":
            False,

        "infinite_values_replaced":
            False,

        "mask_nan_values_replaced":
            False,

        "mask_infinite_values_replaced":
            False,

        "original_marida_pixels_modified":
            False,

        "original_marida_masks_modified":
            False,

        "manifest_image_reference":
            "image_member / real_image_reference",

        "manifest_classification_reference":
            (
                "classification_member / "
                "real_classification_reference"
            ),

        "classification_file_formats_supported":
            [
                ".tif",
                ".tiff",
                ".npy",
                ".npz"
            ],

        "image_file_formats_supported":
            [
                ".tif",
                ".tiff",
                ".npy",
                ".npz"
            ],

        "primary_marida_source":
            "MARIDA.zip",
    }

    with open(
        OUTPUT_SUMMARY,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )

    # --------------------------------------------------------------
    # Detailed audit.
    # --------------------------------------------------------------

    audit = {

        "step": 75,

        "status": "COMPLETED",

        "scientific_safety": {

            "official_train_split_only":
                True,

            "official_validation_split_only":
                True,

            "official_test_split_untouched":
                True,

            "original_marida_masks_preserved":
                True,

            "original_marida_images_preserved":
                True,

            "no_new_labels":
                True,

            "no_negative_label_creation":
                True,

            "no_synthetic_data":
                True,

            "no_imputation":
                True,

            "no_interpolation":
                True,

            "no_spatial_averaging":
                True,

            "no_temporal_interpolation":
                True,

            "no_augmentation":
                True,

            "no_shuffling":
                True,

            "no_test_training":
                True,

            "no_test_validation":
                True,

            "no_test_model_selection":
                True,

            "no_test_evaluation":
                True,

            "test_set_loaded":
                False,
        },

        "invalid_image_policy": {

            "nan_inf_detection":
                True,

            "nan_values_replaced":
                False,

            "infinite_values_replaced":
                False,

            "invalid_images_excluded":
                True,

            "original_tiff_modified":
                False,

            "original_zip_modified":
                False,

            "invalid_patch_audit_saved":
                True,
        },

        "mask_validation": {

            "finite_validation":
                True,

            "nan_detection":
                True,

            "infinite_detection":
                True,

            "integer_class_validation":
                True,

            "class_range_validation":
                True,

            "nan_values_replaced":
                False,

            "infinite_values_replaced":
                False,

            "mask_values_modified":
                False,
        },

        "manifest_fix": {

            "image_reference":
                "image_member / real_image_reference",

            "classification_reference":
                (
                    "classification_member / "
                    "real_classification_reference"
                ),

            "generic_mask_column_required":
                False,
        },

        "file_format_fix": {

            "tiff_supported":
                True,

            "tif_supported":
                True,

            "npy_supported":
                True,

            "npz_supported":
                True,

            "tiff_read_method":
                "tifffile",
        },

        "finite_image_audit_file":
            str(
                OUTPUT_FINITE_AUDIT
            ),

        "excluded_image_audit_file":
            str(
                OUTPUT_EXCLUDED_PATCHES
            ),

        "excluded_patch_count":
            len(excluded_records),

        "excluded_patches":
            excluded_records,
    }

    with open(
        OUTPUT_AUDIT,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            audit,
            f,
            indent=2
        )

    # --------------------------------------------------------------
    # Output report.
    # --------------------------------------------------------------

    print()
    print(
        f"Model written:\n{OUTPUT_MODEL}"
    )

    print()
    print(
        f"Training history written:\n"
        f"{OUTPUT_HISTORY}"
    )

    print()
    print(
        f"Training summary written:\n"
        f"{OUTPUT_SUMMARY}"
    )

    print()
    print(
        f"Training audit written:\n"
        f"{OUTPUT_AUDIT}"
    )

    print()
    print(
        f"Finite image audit written:\n"
        f"{OUTPUT_FINITE_AUDIT}"
    )

    print()
    print(
        f"Excluded image patches written:\n"
        f"{OUTPUT_EXCLUDED_PATCHES}"
    )

    print()
    print(
        f"Class weights written:\n"
        f"{OUTPUT_CLASS_WEIGHTS}"
    )

    print()
    print(
        f"Train distribution written:\n"
        f"{OUTPUT_TRAIN_DISTRIBUTION}"
    )

    print()
    print(
        f"Validation distribution written:\n"
        f"{OUTPUT_VAL_DISTRIBUTION}"
    )

    print()
    print(
        f"Model SHA256 written:\n"
        f"{OUTPUT_MODEL_HASH}"
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    section(
        "SARGAWATCH STEP 75"
    )

    print(
        "MARIDA CORRECTED TRAINING"
    )

    print(
        "FINITE NaN/Inf IMAGE VALIDATION FIX"
    )

    section(
        "SCIENTIFIC SAFETY MODE"
    )

    print(
        "  OFFICIAL MARIDA TRAIN SPLIT ONLY"
    )

    print(
        "  OFFICIAL MARIDA VALIDATION SPLIT ONLY"
    )

    print(
        "  OFFICIAL TEST SPLIT COMPLETELY UNTOUCHED"
    )

    print(
        "  REAL MARIDA IMAGES"
    )

    print(
        "  ORIGINAL CLASSIFICATION MASKS"
    )

    print(
        "  TIFF MASK READING ENABLED"
    )

    print(
        "  PRE-TRAINING NaN/Inf IMAGE AUDIT"
    )

    print(
        "  PRE-TRAINING MASK VALIDATION"
    )

    print(
        "  INVALID IMAGE PATCHES EXPLICITLY AUDITED"
    )

    print(
        "  SARGASSUM-AWARE CLASS WEIGHTING"
    )

    print(
        "  WEIGHTED CROSS ENTROPY"
    )

    print(
        "  SARGASSUM-AWARE DICE LOSS"
    )

    print(
        "  NO NaN REPLACEMENT"
    )

    print(
        "  NO Inf REPLACEMENT"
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
        "  NO TEST TRAINING"
    )

    print(
        "  NO TEST VALIDATION"
    )

    print(
        "  NO TEST MODEL SELECTION"
    )

    print(
        "  NO TEST EVALUATION"
    )

    # --------------------------------------------------------------
    # Required inputs.
    # --------------------------------------------------------------

    section(
        "0. CHECKING REQUIRED INPUTS"
    )

    if not STEP70_MANIFEST.exists():

        fail(
            "Required Step 70 manifest missing:\n"
            f"{STEP70_MANIFEST}"
        )

    print(
        f"PASS: {STEP70_MANIFEST}"
    )

    if not STEP74_DIAGNOSIS.exists():

        fail(
            "Required Step 74 diagnosis missing:\n"
            f"{STEP74_DIAGNOSIS}"
        )

    print(
        f"PASS: {STEP74_DIAGNOSIS}"
    )

    # --------------------------------------------------------------
    # Dependency.
    # --------------------------------------------------------------

    section(
        "0.1. CHECKING TIFF DEPENDENCY"
    )

    print(
        f"tifffile: {tifffile.__version__}"
    )

    print(
        "PASS: tifffile is available."
    )

    # --------------------------------------------------------------
    # Resolve MARIDA.
    # --------------------------------------------------------------

    marida_zip = resolve_marida_zip()

    # --------------------------------------------------------------
    # Validate ZIP.
    # --------------------------------------------------------------

    validate_marida_zip(
        marida_zip
    )

    # --------------------------------------------------------------
    # Read Step 74 diagnosis.
    # --------------------------------------------------------------

    section(
        "0.2. READING STEP 74 DIAGNOSIS"
    )

    with open(
        STEP74_DIAGNOSIS,
        "r",
        encoding="utf-8"
    ) as f:

        diagnosis = json.load(
            f
        )

    print(
        "PASS: Step 74 diagnosis loaded."
    )

    print(
        f"step: {diagnosis.get('step')}"
    )

    print(
        f"status: {diagnosis.get('status')}"
    )

    print(
        "primary diagnosis: "
        f"{diagnosis.get('primary_diagnosis')}"
    )

    # --------------------------------------------------------------
    # Load manifest.
    # --------------------------------------------------------------

    manifest = load_manifest()

    # --------------------------------------------------------------
    # Validate official split counts.
    # --------------------------------------------------------------

    (
        train_df,
        val_df,
        test_df,
    ) = validate_splits(
        manifest
    )

    # --------------------------------------------------------------
    # Resolve columns.
    # --------------------------------------------------------------

    section(
        "2.1. RESOLVING MANIFEST COLUMNS"
    )

    image_column, mask_column = (
        resolve_image_and_mask_columns(
            train_df
        )
    )

    print(
        f"Image reference column: {image_column}"
    )

    print(
        f"Classification reference column: {mask_column}"
    )

    print(
        "PASS: Manifest references resolved."
    )

    # --------------------------------------------------------------
    # Validate train/validation references.
    # --------------------------------------------------------------

    validate_manifest_references(
        train_df,
        val_df,
        marida_zip
    )

    # --------------------------------------------------------------
    # FINITE IMAGE AUDIT.
    #
    # This happens BEFORE model construction and BEFORE training.
    # --------------------------------------------------------------

    (
        valid_train_df,
        valid_val_df,
        finite_audit_df,
        excluded_df,
    ) = audit_finite_images(
        train_df,
        val_df,
        marida_zip
    )

    # --------------------------------------------------------------
    # TEST PROTECTION.
    # --------------------------------------------------------------

    section(
        "5.1. TEST SET PROTECTION"
    )

    print(
        "Official test rows available: "
        f"{len(test_df)}"
    )

    print(
        "Test rows used only for split-count verification."
    )

    print(
        "Test images are NOT loaded."
    )

    print(
        "Test masks are NOT loaded."
    )

    print(
        "Test pixels are NOT used."
    )

    print(
        "Test metrics are NOT calculated."
    )

    print(
        "Test model selection is NOT performed."
    )

    print(
        "PASS: Official test split remains untouched."
    )

    # --------------------------------------------------------------
    # Analyze VALID train distribution.
    # --------------------------------------------------------------

    (
        train_counts,
        train_distribution,
        train_sargassum_patches,
    ) = calculate_distribution(
        valid_train_df,
        "train",
        marida_zip
    )

    # --------------------------------------------------------------
    # Analyze VALID validation distribution.
    # --------------------------------------------------------------

    (
        val_counts,
        val_distribution,
        val_sargassum_patches,
    ) = calculate_distribution(
        valid_val_df,
        "validation",
        marida_zip
    )

    # --------------------------------------------------------------
    # Calculate class weights.
    # --------------------------------------------------------------

    class_weights = calculate_class_weights(
        train_counts
    )

    # --------------------------------------------------------------
    # Train.
    # --------------------------------------------------------------

    model, history = train_model(
        valid_train_df,
        valid_val_df,
        class_weights,
        marida_zip
    )

    # --------------------------------------------------------------
    # Save.
    # --------------------------------------------------------------

    save_results(
        train_distribution,
        val_distribution,
        history,
        class_weights,
        marida_zip,
        len(train_df),
        len(val_df),
        len(valid_train_df),
        len(valid_val_df),
        excluded_df,
    )

    # --------------------------------------------------------------
    # Final.
    # --------------------------------------------------------------

    section(
        "STEP 75 COMPLETED SUCCESSFULLY"
    )

    print(
        "MARIDA CORRECTED TRAINING COMPLETED"
    )

    print()

    print(
        "ORIGINAL OFFICIAL TRAIN PATCHES:"
    )

    print(
        f"  {len(train_df)}"
    )

    print()

    print(
        "VALID TRAIN PATCHES USED:"
    )

    print(
        f"  {len(valid_train_df)}"
    )

    print()

    print(
        "ORIGINAL OFFICIAL VALIDATION PATCHES:"
    )

    print(
        f"  {len(val_df)}"
    )

    print()

    print(
        "VALID VALIDATION PATCHES USED:"
    )

    print(
        f"  {len(valid_val_df)}"
    )

    print()

    print(
        "INVALID TRAIN/VALIDATION IMAGES EXCLUDED:"
    )

    print(
        f"  {len(excluded_df)}"
    )

    print()

    print(
        "TEST PATCHES USED:"
    )

    print(
        "  0"
    )

    print()

    print(
        "FINITE-VALUE FIX:"
    )

    print(
        "  All train/validation images were checked "
        "before training."
    )

    print(
        "  NaN values were NOT replaced."
    )

    print(
        "  Infinite values were NOT replaced."
    )

    print(
        "  Invalid images were explicitly excluded "
        "and audited."
    )

    print()

    print(
        "MASK VALIDATION:"
    )

    print(
        "  NaN masks rejected."
    )

    print(
        "  Infinite masks rejected."
    )

    print(
        "  Non-integer class values rejected."
    )

    print(
        "  Invalid class IDs rejected."
    )

    print(
        "  Original masks were NOT modified."
    )

    print()

    print(
        "CORRECTION:"
    )

    print(
        "  Weighted categorical cross-entropy"
    )

    print(
        "  Weighted Dice loss"
    )

    print(
        "  Additional Sargassum class emphasis"
    )

    print()

    print(
        "TIFF FIX:"
    )

    print(
        "  MARIDA .tif/.tiff files are read directly "
        "from MARIDA.zip using tifffile."
    )

    print()

    print(
        "MANIFEST FIX:"
    )

    print(
        "  image_member / real_image_reference"
    )

    print(
        "  classification_member / "
        "real_classification_reference"
    )

    print()

    print(
        "MARIDA DATASET:"
    )

    print(
        marida_zip
    )

    print()

    print(
        "NEW MODEL:"
    )

    print(
        OUTPUT_MODEL
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "The official MARIDA test set has NOT been evaluated."
    )

    print(
        "Do NOT use test metrics during Step 75."
    )

    print()

    print(
        "NEXT STEP:"
    )

    print(
        "Run independent Step 76 evaluation of the "
        "Step 75 model on the untouched official "
        "MARIDA test split."
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    main()