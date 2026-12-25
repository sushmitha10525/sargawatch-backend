"""
========================================================================
SARGAWATCH STEP 79
CORRECTED MARIDA TRAINING EXPERIMENT
========================================================================

PURPOSE
-------
Train a new MARIDA segmentation model after Step 77/78 identified:

    - severe class imbalance
    - class-0 prediction collapse
    - Sargassum class 2/3 zero recall
    - Step 75 stopped before requested epochs

IMPORTANT FIX IN THIS VERSION
------------------------------
Some ORIGINAL MARIDA TIFF images contain NaN and/or Inf values.

Those source values are NOT changed.

Policy:

    NaN              -> NOT replaced
    Inf              -> NOT replaced
    Imputation       -> NO
    Interpolation    -> NO
    Spatial averaging-> NO
    Synthetic data   -> NO
    Label creation   -> NO
    Test training    -> NO
    Test validation  -> NO

Instead:

    INVALID ORIGINAL PATCH
        |
        +--> exclude from training/validation
        |
        +--> permanently audit
        |
        +--> original MARIDA remains unchanged

SCIENTIFIC SPLITS
-----------------
TRAIN       -> optimization only
VALIDATION  -> monitoring/model selection only
TEST        -> completely untouched

MODEL
-----
Input  : 256 x 256 x 11
Output : 256 x 256 x 16

SARGASSUM
---------
Dense  : class 2
Sparse : class 3

LOSS
----
0.60 weighted categorical cross entropy
+
0.40 weighted Dice loss

IMPORTANT
---------
Step 75 model is NOT overwritten.
Step 76 test results are NOT used for optimization.
Step 79 creates a NEW model.

========================================================================
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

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
STEP75_DIR = PROCESSED_DIR / "step75_marida"
STEP78_DIR = PROCESSED_DIR / "step78_marida"
STEP79_DIR = PROCESSED_DIR / "step79_marida"

STEP70_MANIFEST = (
    STEP70_DIR /
    "step70_marida_real_ml_tensor_batch_loader.csv"
)

MARIDA_ZIP = (
    BASE_DIR /
    "datasets" /
    "satellite_sargassum" /
    "downloads" /
    "MARIDA.zip"
)

STEP75_MODEL = (
    STEP75_DIR /
    "step75_marida_corrected_segmentation_model.keras"
)

# ----------------------------------------------------------------------
# STEP 79 OUTPUTS
# ----------------------------------------------------------------------

OUTPUT_MODEL = (
    STEP79_DIR /
    "step79_marida_corrected_segmentation_model.keras"
)

OUTPUT_LATEST_MODEL = (
    STEP79_DIR /
    "step79_marida_latest_model.keras"
)

OUTPUT_HISTORY = (
    STEP79_DIR /
    "step79_marida_training_history.json"
)

OUTPUT_SUMMARY = (
    STEP79_DIR /
    "step79_marida_training_summary.json"
)

OUTPUT_AUDIT = (
    STEP79_DIR /
    "step79_marida_training_audit.json"
)

OUTPUT_FINITE_AUDIT = (
    STEP79_DIR /
    "step79_marida_finite_image_audit.csv"
)

OUTPUT_EXCLUDED = (
    STEP79_DIR /
    "step79_marida_excluded_invalid_images.csv"
)

OUTPUT_CLASS_WEIGHTS = (
    STEP79_DIR /
    "step79_marida_class_weights.csv"
)

OUTPUT_TRAIN_DISTRIBUTION = (
    STEP79_DIR /
    "step79_marida_train_distribution.csv"
)

OUTPUT_VAL_DISTRIBUTION = (
    STEP79_DIR /
    "step79_marida_validation_distribution.csv"
)

OUTPUT_MODEL_HASH = (
    STEP79_DIR /
    "step79_marida_model_sha256.txt"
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

SEED = 42

DENSE_SARGASSUM_CLASS = 2
SPARSE_SARGASSUM_CLASS = 3

SARGASSUM_CLASSES = {
    DENSE_SARGASSUM_CLASS,
    SPARSE_SARGASSUM_CLASS,
}

# ----------------------------------------------------------------------
# Corrected weighting configuration.
#
# We do NOT allow every rare class to become weight=100.
# Extremely aggressive equalization can destabilize optimization.
# ----------------------------------------------------------------------

MAX_CLASS_WEIGHT = 50.0

SARGASSUM_WEIGHT_MULTIPLIER = 4.0

CE_FRACTION = 0.60
DICE_FRACTION = 0.40

EARLY_STOPPING_PATIENCE = 7
REDUCE_LR_PATIENCE = 3


# ======================================================================
# ENVIRONMENT
# ======================================================================

np.random.seed(SEED)
tf.random.set_seed(SEED)

STEP79_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ======================================================================
# PRINT HELPERS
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
# MARIDA ZIP
# ======================================================================

def resolve_marida_zip():

    section(
        "1. CHECKING MARIDA DATASET"
    )

    if MARIDA_ZIP.exists():

        print(
            f"PASS: MARIDA.zip found:\n{MARIDA_ZIP}"
        )

        return MARIDA_ZIP

    candidates = []

    datasets_dir = BASE_DIR / "datasets"

    if datasets_dir.exists():

        candidates = list(
            datasets_dir.rglob("MARIDA.zip")
        )

    if len(candidates) == 1:

        print(
            "WARNING: Using discovered MARIDA.zip:"
        )

        print(
            candidates[0]
        )

        return candidates[0]

    if len(candidates) > 1:

        print(
            "Multiple MARIDA.zip files found:"
        )

        for p in candidates:
            print(
                f"  {p}"
            )

        fail(
            "Multiple MARIDA.zip files found."
        )

    fail(
        "MARIDA.zip was not found."
    )


# ======================================================================
# MANIFEST
# ======================================================================

def load_manifest():

    section(
        "2. LOADING STEP 70 MARIDA MANIFEST"
    )

    if not STEP70_MANIFEST.exists():

        fail(
            f"Missing Step 70 manifest:\n"
            f"{STEP70_MANIFEST}"
        )

    df = pd.read_csv(
        STEP70_MANIFEST
    )

    print(
        f"Manifest rows: {len(df):,}"
    )

    if len(df) != 1381:

        fail(
            f"Unexpected manifest row count: "
            f"{len(df)}"
        )

    required = {
        "patch_id",
        "image_member",
        "classification_member",
        "split",
    }

    missing = sorted(
        required -
        set(df.columns)
    )

    if missing:

        fail(
            "Missing required manifest columns:\n"
            +
            "\n".join(
                f"  {x}"
                for x in missing
            )
        )

    print(
        "PASS: Step 70 manifest is valid."
    )

    return df


# ======================================================================
# OFFICIAL SPLITS
# ======================================================================

def split_manifest(df):

    section(
        "3. VERIFYING OFFICIAL MARIDA SPLITS"
    )

    counts = df["split"].value_counts()

    train_count = int(
        counts.get("train", 0)
    )

    val_count = int(
        counts.get("validation", 0)
    )

    test_count = int(
        counts.get("test", 0)
    )

    print(
        f"TRAIN       : {train_count}"
    )

    print(
        f"VALIDATION  : {val_count}"
    )

    print(
        f"TEST        : {test_count}"
    )

    if train_count != 694:

        fail(
            "Official TRAIN split count changed."
        )

    if val_count != 328:

        fail(
            "Official VALIDATION split count changed."
        )

    if test_count != 359:

        fail(
            "Official TEST split count changed."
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

    print()
    print(
        "PASS: Official split counts preserved."
    )

    print(
        "PASS: TEST split will NOT be used."
    )

    return (
        train_df,
        val_df,
        test_df,
    )


# ======================================================================
# ZIP LOOKUP
# ======================================================================

def build_zip_lookup(z):

    lookup = {}

    for name in z.namelist():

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
    lookup,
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

    normalized = (
        reference
        .replace("\\", "/")
        .strip()
        .lstrip("/")
        .lower()
    )

    if normalized in lookup:

        return lookup[
            normalized
        ]

    matches = []

    for key, real_name in lookup.items():

        if (
            key == normalized
            or
            key.endswith(
                "/" + normalized
            )
        ):

            matches.append(
                real_name
            )

    matches = list(
        dict.fromkeys(matches)
    )

    if len(matches) == 1:

        return matches[0]

    return None


# ======================================================================
# STREAM ZIP MEMBER
# ======================================================================

def stream_member_to_temp(
    z,
    member,
):

    suffix = Path(
        member
    ).suffix.lower()

    fd, temp_name = tempfile.mkstemp(
        prefix="sargawatch_step79_",
        suffix=suffix,
    )

    os.close(fd)

    temp_path = Path(
        temp_name
    )

    try:

        with z.open(
            member,
            "r"
        ) as source:

            with open(
                temp_path,
                "wb"
            ) as target:

                shutil.copyfileobj(
                    source,
                    target,
                    length=1024 * 1024,
                )

        return temp_path

    except Exception:

        try:
            temp_path.unlink(
                missing_ok=True
            )
        except Exception:
            pass

        raise


# ======================================================================
# LOAD ARRAY
# ======================================================================

def load_array(
    reference,
    z,
    lookup,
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

    # --------------------------------------------------------------
    # Direct filesystem path.
    # --------------------------------------------------------------

    direct_path = Path(
        reference
    )

    if direct_path.exists():

        suffix = (
            direct_path
            .suffix
            .lower()
        )

        if suffix in (
            ".tif",
            ".tiff",
        ):

            return np.asarray(
                tifffile.imread(
                    direct_path
                )
            )

        if suffix == ".npy":

            return np.asarray(
                np.load(
                    direct_path,
                    allow_pickle=False,
                )
            )

        if suffix == ".npz":

            with np.load(
                direct_path,
                allow_pickle=False,
            ) as data:

                keys = list(
                    data.keys()
                )

                if not keys:
                    return None

                return np.asarray(
                    data[keys[0]]
                )

    # --------------------------------------------------------------
    # ZIP member.
    # --------------------------------------------------------------

    member = resolve_zip_member(
        reference,
        lookup,
    )

    if member is None:

        return None

    temp_path = stream_member_to_temp(
        z,
        member,
    )

    try:

        suffix = (
            Path(member)
            .suffix
            .lower()
        )

        if suffix in (
            ".tif",
            ".tiff",
        ):

            return np.asarray(
                tifffile.imread(
                    temp_path
                )
            )

        if suffix == ".npy":

            return np.asarray(
                np.load(
                    temp_path,
                    allow_pickle=False,
                )
            )

        if suffix == ".npz":

            with np.load(
                temp_path,
                allow_pickle=False,
            ) as data:

                keys = list(
                    data.keys()
                )

                if not keys:
                    return None

                return np.asarray(
                    data[keys[0]]
                )

        return None

    finally:

        try:
            temp_path.unlink(
                missing_ok=True
            )
        except Exception:
            pass


# ======================================================================
# IMAGE NORMALIZATION
# ======================================================================

def normalize_image(
    image,
    patch_id,
    reference,
):

    image = np.asarray(
        image
    )

    expected_hwc = (
        IMAGE_SIZE,
        IMAGE_SIZE,
        INPUT_CHANNELS,
    )

    expected_chw = (
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
    )

    expected_hwc_alt = (
        IMAGE_SIZE,
        INPUT_CHANNELS,
        IMAGE_SIZE,
    )

    if image.shape == expected_hwc:

        return image

    if image.shape == expected_chw:

        return np.transpose(
            image,
            (1, 2, 0)
        )

    if image.shape == expected_hwc_alt:

        return np.transpose(
            image,
            (0, 2, 1)
        )

    fail(
        "Unexpected image shape.\n"
        f"Patch: {patch_id}\n"
        f"Reference: {reference}\n"
        f"Found: {image.shape}\n"
        f"Expected: {expected_hwc}"
    )


# ======================================================================
# MASK NORMALIZATION
# ======================================================================

def normalize_mask(
    mask,
    patch_id,
    reference,
):

    mask = np.asarray(
        mask
    )

    if mask.shape == (
        IMAGE_SIZE,
        IMAGE_SIZE,
    ):

        return mask

    if mask.shape == (
        IMAGE_SIZE,
        IMAGE_SIZE,
        1,
    ):

        return mask[
            ...,
            0
        ]

    if mask.shape == (
        1,
        IMAGE_SIZE,
        IMAGE_SIZE,
    ):

        return mask[
            0,
            ...
        ]

    fail(
        "Unexpected classification mask shape.\n"
        f"Patch: {patch_id}\n"
        f"Reference: {reference}\n"
        f"Found: {mask.shape}"
    )


# ======================================================================
# MASK VALIDATION
# ======================================================================

def validate_mask(
    mask,
    patch_id,
    reference,
):

    mask_float = np.asarray(
        mask,
        dtype=np.float64,
    )

    if not np.isfinite(
        mask_float
    ).all():

        fail(
            "Classification mask contains "
            "NaN or Inf.\n"
            f"Patch: {patch_id}\n"
            f"Reference: {reference}"
        )

    rounded = np.rint(
        mask_float
    )

    if not np.array_equal(
        mask_float,
        rounded,
    ):

        fail(
            "Classification mask contains "
            "non-integer values.\n"
            f"Patch: {patch_id}"
        )

    mask_int = rounded.astype(
        np.int32
    )

    invalid = (
        (mask_int < 0)
        |
        (mask_int >= NUM_CLASSES)
    )

    if np.any(invalid):

        values = np.unique(
            mask_int[
                invalid
            ]
        )

        fail(
            "Classification mask contains "
            "invalid class values.\n"
            f"Patch: {patch_id}\n"
            f"Values: {values.tolist()}"
        )

    return mask_int


# ======================================================================
# COMPLETE PRE-TRAINING AUDIT
# ======================================================================

def finite_image_audit(
    train_df,
    val_df,
    marida_zip,
):

    section(
        "4. COMPLETE PRE-TRAINING IMAGE AUDIT"
    )

    print(
        "IMPORTANT:"
    )

    print(
        "Original MARIDA values will NOT be changed."
    )

    print(
        "NaN/Inf values will NOT be replaced."
    )

    print(
        "Invalid original patches will be excluded."
    )

    print(
        "TEST images will NOT be opened."
    )

    image_column = "image_member"
    mask_column = "classification_member"

    audit_rows = []
    excluded_rows = []

    valid_train_indices = []
    valid_val_indices = []

    total = (
        len(train_df)
        +
        len(val_df)
    )

    processed = 0

    with zipfile.ZipFile(
        marida_zip,
        "r"
    ) as z:

        lookup = build_zip_lookup(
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
                dataframe_index,
            )

            reference = row[
                image_column
            ]

            try:

                image = load_array(
                    reference,
                    z,
                    lookup,
                )

                if image is None:

                    raise ValueError(
                        "IMAGE_NOT_FOUND"
                    )

                image = normalize_image(
                    image,
                    patch_id,
                    reference,
                )

                image_float = np.asarray(
                    image,
                    dtype=np.float32,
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

                if (
                    nan_count > 0
                    or
                    inf_count > 0
                ):

                    excluded_rows.append(
                        {
                            "patch_id": str(
                                patch_id
                            ),
                            "split": "train",
                            "image_reference": str(
                                reference
                            ),
                            "status": "EXCLUDED",
                            "reason": (
                                "NAN_OR_INFINITE_VALUES"
                            ),
                            "nan_count": nan_count,
                            "inf_count": inf_count,
                        }
                    )

                else:

                    audit_rows.append(
                        {
                            "patch_id": str(
                                patch_id
                            ),
                            "split": "train",
                            "image_reference": str(
                                reference
                            ),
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

                excluded_rows.append(
                    {
                        "patch_id": str(
                            patch_id
                        ),
                        "split": "train",
                        "image_reference": str(
                            reference
                        ),
                        "status": "EXCLUDED",
                        "reason": (
                            "READ_OR_SHAPE_ERROR: "
                            + str(exc)
                        ),
                        "nan_count": None,
                        "inf_count": None,
                    }
                )

            processed += 1

            if (
                processed % 50 == 0
                or
                processed == total
            ):

                print(
                    f"Audit progress: "
                    f"{processed}/{total}"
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
                dataframe_index,
            )

            reference = row[
                image_column
            ]

            try:

                image = load_array(
                    reference,
                    z,
                    lookup,
                )

                if image is None:

                    raise ValueError(
                        "IMAGE_NOT_FOUND"
                    )

                image = normalize_image(
                    image,
                    patch_id,
                    reference,
                )

                image_float = np.asarray(
                    image,
                    dtype=np.float32,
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

                if (
                    nan_count > 0
                    or
                    inf_count > 0
                ):

                    excluded_rows.append(
                        {
                            "patch_id": str(
                                patch_id
                            ),
                            "split": "validation",
                            "image_reference": str(
                                reference
                            ),
                            "status": "EXCLUDED",
                            "reason": (
                                "NAN_OR_INFINITE_VALUES"
                            ),
                            "nan_count": nan_count,
                            "inf_count": inf_count,
                        }
                    )

                else:

                    audit_rows.append(
                        {
                            "patch_id": str(
                                patch_id
                            ),
                            "split": "validation",
                            "image_reference": str(
                                reference
                            ),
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

                excluded_rows.append(
                    {
                        "patch_id": str(
                            patch_id
                        ),
                        "split": "validation",
                        "image_reference": str(
                            reference
                        ),
                        "status": "EXCLUDED",
                        "reason": (
                            "READ_OR_SHAPE_ERROR: "
                            + str(exc)
                        ),
                        "nan_count": None,
                        "inf_count": None,
                    }
                )

            processed += 1

            if (
                processed % 50 == 0
                or
                processed == total
            ):

                print(
                    f"Audit progress: "
                    f"{processed}/{total}"
                )

    audit_df = pd.DataFrame(
        audit_rows
    )

    excluded_df = pd.DataFrame(
        excluded_rows
    )

    audit_df.to_csv(
        OUTPUT_FINITE_AUDIT,
        index=False,
    )

    excluded_df.to_csv(
        OUTPUT_EXCLUDED,
        index=False,
    )

    valid_train_df = train_df.loc[
        valid_train_indices
    ].copy()

    valid_val_df = val_df.loc[
        valid_val_indices
    ].copy()

    valid_train_df.reset_index(
        drop=True,
        inplace=True,
    )

    valid_val_df.reset_index(
        drop=True,
        inplace=True,
    )

    print()
    print(
        "PRE-TRAINING AUDIT RESULT"
    )

    print(
        f"Train checked       : {len(train_df)}"
    )

    print(
        f"Train valid         : {len(valid_train_df)}"
    )

    print(
        f"Train excluded      : "
        f"{len(train_df) - len(valid_train_df)}"
    )

    print(
        f"Validation checked  : {len(val_df)}"
    )

    print(
        f"Validation valid    : {len(valid_val_df)}"
    )

    print(
        f"Validation excluded : "
        f"{len(val_df) - len(valid_val_df)}"
    )

    print()

    if not excluded_df.empty:

        print(
            "EXCLUDED ORIGINAL PATCHES"
        )

        for _, row in excluded_df.iterrows():

            print(
                f"  {row['split']:12s} "
                f"{row['patch_id']} | "
                f"{row['reason']}"
            )

    else:

        print(
            "No invalid TRAIN/VALIDATION images found."
        )

    if len(valid_train_df) == 0:

        fail(
            "No valid training images remain."
        )

    if len(valid_val_df) == 0:

        fail(
            "No valid validation images remain."
        )

    return (
        valid_train_df,
        valid_val_df,
        audit_df,
        excluded_df,
    )


# ======================================================================
# CLASS DISTRIBUTION
# ======================================================================

def calculate_distribution(
    dataframe,
    split_name,
    marida_zip,
):

    section(
        f"5. {split_name.upper()} CLASS DISTRIBUTION"
    )

    counts = np.zeros(
        NUM_CLASSES,
        dtype=np.int64,
    )

    patches_with_sargassum = 0

    with zipfile.ZipFile(
        marida_zip,
        "r"
    ) as z:

        lookup = build_zip_lookup(
            z
        )

        for i, (_, row) in enumerate(
            dataframe.iterrows(),
            start=1,
        ):

            reference = row[
                "classification_member"
            ]

            patch_id = row.get(
                "patch_id",
                i,
            )

            mask = load_array(
                reference,
                z,
                lookup,
            )

            if mask is None:

                fail(
                    "Classification mask could "
                    "not be loaded.\n"
                    f"Patch: {patch_id}"
                )

            mask = normalize_mask(
                mask,
                patch_id,
                reference,
            )

            mask = validate_mask(
                mask,
                patch_id,
                reference,
            )

            unique, values = np.unique(
                mask,
                return_counts=True,
            )

            for cls, count in zip(
                unique,
                values,
            ):

                counts[
                    int(cls)
                ] += int(
                    count
                )

            if np.any(
                np.isin(
                    mask,
                    list(
                        SARGASSUM_CLASSES
                    ),
                )
            ):

                patches_with_sargassum += 1

            if (
                i % 100 == 0
                or
                i == len(dataframe)
            ):

                print(
                    f"Processed "
                    f"{split_name.lower()} masks: "
                    f"{i}/{len(dataframe)}"
                )

    total = int(
        counts.sum()
    )

    if total <= 0:

        fail(
            f"No pixels found in "
            f"{split_name}."
        )

    rows = []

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
            f"Class {cls:2d}: "
            f"{counts[cls]:,} "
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

    result = pd.DataFrame(
        rows
    )

    print()
    print(
        f"Total pixels: {total:,}"
    )

    print(
        "Sargassum pixels: "
        f"{sum(counts[c] for c in SARGASSUM_CLASSES):,}"
    )

    print(
        "Sargassum-containing patches: "
        f"{patches_with_sargassum}"
    )

    return (
        counts,
        result,
    )


# ======================================================================
# CORRECTED CLASS WEIGHTS
# ======================================================================

def calculate_class_weights(
    train_counts,
):

    section(
        "6. BUILDING CORRECTED CLASS WEIGHTS"
    )

    weights = np.ones(
        NUM_CLASSES,
        dtype=np.float32,
    )

    nonzero = train_counts[
        train_counts > 0
    ]

    median_frequency = float(
        np.median(
            nonzero
        )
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

            # Square-root inverse frequency.
            #
            # Less aggressive than raw inverse-frequency.
            # This prevents every rare class from becoming
            # weight=100.

            ratio = (
                median_frequency
                /
                float(count)
            )

            weights[cls] = float(
                np.sqrt(
                    max(
                        ratio,
                        1.0,
                    )
                )
            )

    # --------------------------------------------------------------
    # Sargassum-specific emphasis.
    # --------------------------------------------------------------

    for cls in SARGASSUM_CLASSES:

        weights[cls] *= (
            SARGASSUM_WEIGHT_MULTIPLIER
        )

    # --------------------------------------------------------------
    # Clip.
    # --------------------------------------------------------------

    weights = np.clip(
        weights,
        1.0,
        MAX_CLASS_WEIGHT,
    )

    rows = []

    for cls in range(
        NUM_CLASSES
    ):

        print(
            f"Class {cls:2d}: "
            f"count={train_counts[cls]:,} "
            f"weight={weights[cls]:.6f}"
            +
            (
                " <-- SARGASSUM"
                if cls in SARGASSUM_CLASSES
                else ""
            )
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
        index=False,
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
        marida_zip,
    ):

        super().__init__()

        self.df = (
            dataframe
            .reset_index(
                drop=True
            )
        )

        self.batch_size = (
            batch_size
        )

        self.marida_zip = (
            marida_zip
        )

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
        index,
    ):

        batch_indices = (
            self.indices[
                index *
                self.batch_size:
                (
                    index + 1
                ) *
                self.batch_size
            ]
        )

        images = []
        masks = []

        with zipfile.ZipFile(
            self.marida_zip,
            "r"
        ) as z:

            lookup = build_zip_lookup(
                z
            )

            for idx in batch_indices:

                row = self.df.iloc[
                    idx
                ]

                patch_id = row.get(
                    "patch_id",
                    idx,
                )

                image_reference = row[
                    "image_member"
                ]

                mask_reference = row[
                    "classification_member"
                ]

                image = load_array(
                    image_reference,
                    z,
                    lookup,
                )

                mask = load_array(
                    mask_reference,
                    z,
                    lookup,
                )

                if image is None:

                    raise RuntimeError(
                        "TRAINING DATA ERROR: "
                        "image unavailable.\n"
                        f"Patch: {patch_id}\n"
                        f"Reference: "
                        f"{image_reference}"
                    )

                if mask is None:

                    raise RuntimeError(
                        "TRAINING DATA ERROR: "
                        "mask unavailable.\n"
                        f"Patch: {patch_id}\n"
                        f"Reference: "
                        f"{mask_reference}"
                    )

                image = normalize_image(
                    image,
                    patch_id,
                    image_reference,
                )

                mask = normalize_mask(
                    mask,
                    patch_id,
                    mask_reference,
                )

                # --------------------------------------------------
                # CRITICAL:
                # This checks the exact array that enters TensorFlow.
                # --------------------------------------------------

                image = np.asarray(
                    image,
                    dtype=np.float32,
                )

                if not np.isfinite(
                    image
                ).all():

                    nan_count = int(
                        np.isnan(
                            image
                        ).sum()
                    )

                    inf_count = int(
                        np.isinf(
                            image
                        ).sum()
                    )

                    raise RuntimeError(
                        "CRITICAL: NON-FINITE "
                        "TRAINING IMAGE REACHED "
                        "THE LOADER.\n"
                        f"Patch: {patch_id}\n"
                        f"NaN: {nan_count}\n"
                        f"Inf: {inf_count}\n"
                        f"Reference: "
                        f"{image_reference}"
                    )

                mask = validate_mask(
                    mask,
                    patch_id,
                    mask_reference,
                )

                if image.shape != (
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                    INPUT_CHANNELS,
                ):

                    raise RuntimeError(
                        "Image shape changed "
                        "after audit.\n"
                        f"Patch: {patch_id}\n"
                        f"Shape: {image.shape}"
                    )

                if mask.shape != (
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                ):

                    raise RuntimeError(
                        "Mask shape changed.\n"
                        f"Patch: {patch_id}\n"
                        f"Shape: {mask.shape}"
                    )

                images.append(
                    image
                )

                masks.append(
                    mask.astype(
                        np.int32,
                        copy=False,
                    )
                )

        return (
            np.stack(
                images
            ),
            np.stack(
                masks
            ),
        )

    def on_epoch_end(self):

        # Intentionally NO SHUFFLING.
        pass


# ======================================================================
# LOSS
# ======================================================================

def create_loss(
    class_weights,
):

    weights = tf.constant(
        class_weights,
        dtype=tf.float32,
    )

    def weighted_dice(
        y_true,
        y_pred,
    ):

        y_true = tf.cast(
            y_true,
            tf.int32,
        )

        one_hot = tf.one_hot(
            y_true,
            depth=NUM_CLASSES,
        )

        y_pred = tf.clip_by_value(
            y_pred,
            1e-7,
            1.0 - 1e-7,
        )

        dice_losses = []
        active_weights = []

        for cls in range(
            NUM_CLASSES
        ):

            true_cls = one_hot[
                ...,
                cls
            ]

            pred_cls = y_pred[
                ...,
                cls
            ]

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

            present = tf.cast(
                tf.logical_or(
                    true_sum > 0.0,
                    pred_sum > 0.0,
                ),
                tf.float32,
            )

            loss = (
                1.0 -
                dice
            )

            dice_losses.append(
                loss *
                weights[cls] *
                present
            )

            active_weights.append(
                weights[cls] *
                present
            )

        dice_losses = tf.stack(
            dice_losses
        )

        active_weights = tf.stack(
            active_weights
        )

        return (
            tf.reduce_sum(
                dice_losses
            )
            /
            tf.maximum(
                tf.reduce_sum(
                    active_weights
                ),
                1e-6,
            )
        )

    def combined_loss(
        y_true,
        y_pred,
    ):

        y_true = tf.cast(
            y_true,
            tf.int32,
        )

        one_hot = tf.one_hot(
            y_true,
            depth=NUM_CLASSES,
        )

        y_pred = tf.clip_by_value(
            y_pred,
            1e-7,
            1.0 - 1e-7,
        )

        pixel_weights = tf.reduce_sum(
            one_hot *
            weights,
            axis=-1,
        )

        ce = -tf.reduce_sum(
            one_hot *
            tf.math.log(
                y_pred
            ),
            axis=-1,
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
                1e-6,
            )
        )

        dice = weighted_dice(
            y_true,
            y_pred,
        )

        return (
            CE_FRACTION *
            weighted_ce
            +
            DICE_FRACTION *
            dice
        )

    return combined_loss


# ======================================================================
# MODEL
# ======================================================================

def build_model():

    section(
        "7. BUILDING STEP 79 MODEL"
    )

    inputs = layers.Input(
        shape=(
            IMAGE_SIZE,
            IMAGE_SIZE,
            INPUT_CHANNELS,
        ),
        name="marida_input",
    )

    # --------------------------------------------------------------
    # Encoder
    # --------------------------------------------------------------

    c1 = layers.Conv2D(
        32,
        3,
        padding="same",
        activation="relu",
    )(inputs)

    c1 = layers.Conv2D(
        32,
        3,
        padding="same",
        activation="relu",
    )(c1)

    p1 = layers.MaxPooling2D()(
        c1
    )

    c2 = layers.Conv2D(
        64,
        3,
        padding="same",
        activation="relu",
    )(p1)

    c2 = layers.Conv2D(
        64,
        3,
        padding="same",
        activation="relu",
    )(c2)

    p2 = layers.MaxPooling2D()(
        c2
    )

    c3 = layers.Conv2D(
        128,
        3,
        padding="same",
        activation="relu",
    )(p2)

    c3 = layers.Conv2D(
        128,
        3,
        padding="same",
        activation="relu",
    )(c3)

    p3 = layers.MaxPooling2D()(
        c3
    )

    # --------------------------------------------------------------
    # Bottleneck
    # --------------------------------------------------------------

    b = layers.Conv2D(
        256,
        3,
        padding="same",
        activation="relu",
    )(p3)

    b = layers.Conv2D(
        256,
        3,
        padding="same",
        activation="relu",
    )(b)

    # --------------------------------------------------------------
    # Decoder
    # --------------------------------------------------------------

    u3 = layers.UpSampling2D()(
        b
    )

    u3 = layers.Concatenate()(
        [
            u3,
            c3,
        ]
    )

    c4 = layers.Conv2D(
        128,
        3,
        padding="same",
        activation="relu",
    )(u3)

    c4 = layers.Conv2D(
        128,
        3,
        padding="same",
        activation="relu",
    )(c4)

    u2 = layers.UpSampling2D()(
        c4
    )

    u2 = layers.Concatenate()(
        [
            u2,
            c2,
        ]
    )

    c5 = layers.Conv2D(
        64,
        3,
        padding="same",
        activation="relu",
    )(u2)

    c5 = layers.Conv2D(
        64,
        3,
        padding="same",
        activation="relu",
    )(c5)

    u1 = layers.UpSampling2D()(
        c5
    )

    u1 = layers.Concatenate()(
        [
            u1,
            c1,
        ]
    )

    c6 = layers.Conv2D(
        32,
        3,
        padding="same",
        activation="relu",
    )(u1)

    c6 = layers.Conv2D(
        32,
        3,
        padding="same",
        activation="relu",
    )(c6)

    outputs = layers.Conv2D(
        NUM_CLASSES,
        1,
        padding="same",
        activation="softmax",
        name="classification_output",
    )(c6)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name=(
            "SARGAWATCH_STEP79_MARIDA_UNet"
        ),
    )

    print(
        f"Input : {model.input_shape}"
    )

    print(
        f"Output: {model.output_shape}"
    )

    return model


# ======================================================================
# VALIDATE STEP 75 IS NOT OVERWRITTEN
# ======================================================================

def verify_step75():

    section(
        "8. VERIFYING STEP 75 MODEL"
    )

    if not STEP75_MODEL.exists():

        fail(
            "Step 75 model was not found."
        )

    step75_hash = sha256_file(
        STEP75_MODEL
    )

    print(
        "Step 75 model:"
    )

    print(
        STEP75_MODEL
    )

    print(
        "Step 75 SHA256:"
    )

    print(
        step75_hash
    )

    return step75_hash


# ======================================================================
# TRAIN
# ======================================================================

def train_model(
    train_df,
    val_df,
    class_weights,
    marida_zip,
):

    section(
        "9. STEP 79 TRAINING"
    )

    print(
        f"Training patches     : {len(train_df)}"
    )

    print(
        f"Validation patches   : {len(val_df)}"
    )

    print(
        "Test patches used    : 0"
    )

    print()
    print(
        f"Batch size            : {BATCH_SIZE}"
    )

    print(
        f"Maximum epochs        : {EPOCHS}"
    )

    print(
        f"Learning rate         : {LEARNING_RATE}"
    )

    print()
    print(
        "LOSS:"
    )

    print(
        f"  {CE_FRACTION:.2f} weighted categorical CE"
    )

    print(
        f"  {DICE_FRACTION:.2f} weighted Dice"
    )

    print()
    print(
        "SARGASSUM:"
    )

    print(
        f"  Dense  = class {DENSE_SARGASSUM_CLASS}"
    )

    print(
        f"  Sparse = class {SPARSE_SARGASSUM_CLASS}"
    )

    print()
    print(
        "TEST SPLIT:"
    )

    print(
        "  COMPLETELY EXCLUDED"
    )

    train_sequence = MaridaSequence(
        train_df,
        BATCH_SIZE,
        marida_zip,
    )

    val_sequence = MaridaSequence(
        val_df,
        BATCH_SIZE,
        marida_zip,
    )

    loss_function = create_loss(
        class_weights
    )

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
    # CALLBACKS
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

    latest_checkpoint = callbacks.ModelCheckpoint(
        filepath=str(
            OUTPUT_LATEST_MODEL
        ),
        monitor="val_loss",
        save_best_only=False,
        save_weights_only=False,
        mode="min",
        verbose=0,
    )

    early_stopping = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=EARLY_STOPPING_PATIENCE,
        mode="min",
        restore_best_weights=True,
        verbose=1,
    )

    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=REDUCE_LR_PATIENCE,
        min_lr=1e-6,
        mode="min",
        verbose=1,
    )

    print()
    print(
        "STARTING STEP 79 TRAINING"
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "Official TEST split is NOT supplied to model.fit()."
    )

    print(
        "No test metric is used during training."
    )

    print(
        "No source MARIDA value is modified."
    )

    history = model.fit(
        train_sequence,
        validation_data=val_sequence,
        epochs=EPOCHS,
        callbacks=[
            checkpoint,
            latest_checkpoint,
            early_stopping,
            reduce_lr,
        ],
        verbose=1,
    )

    return (
        model,
        history,
    )


# ======================================================================
# SAVE HISTORY
# ======================================================================

def save_history(
    history,
):

    history_dict = {}

    for key, values in history.history.items():

        history_dict[
            key
        ] = [
            float(v)
            for v in values
        ]

    with open(
        OUTPUT_HISTORY,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            history_dict,
            f,
            indent=2,
        )

    return history_dict


# ======================================================================
# SAVE SUMMARY
# ======================================================================

def save_summary(
    step75_hash,
    train_original,
    val_original,
    train_valid,
    val_valid,
    excluded_df,
    history_dict,
    train_distribution,
    val_distribution,
    class_weights,
):

    best_epoch = None
    best_val_loss = None

    if (
        "val_loss" in history_dict
        and
        history_dict["val_loss"]
    ):

        losses = history_dict[
            "val_loss"
        ]

        best_index = int(
            np.argmin(
                losses
            )
        )

        best_epoch = (
            best_index + 1
        )

        best_val_loss = float(
            losses[best_index]
        )

    summary = {

        "step": 79,

        "purpose":
            "Corrected MARIDA training experiment",

        "official_train_patches":
            int(train_original),

        "official_validation_patches":
            int(val_original),

        "valid_train_patches_used":
            int(train_valid),

        "valid_validation_patches_used":
            int(val_valid),

        "excluded_train_validation_patches":
            int(len(excluded_df)),

        "official_test_patches":
            359,

        "test_patches_used":
            0,

        "epochs_requested":
            EPOCHS,

        "epochs_completed":
            len(
                history_dict.get(
                    "loss",
                    []
                )
            ),

        "best_validation_epoch":
            best_epoch,

        "best_validation_loss":
            best_val_loss,

        "batch_size":
            BATCH_SIZE,

        "learning_rate":
            LEARNING_RATE,

        "input_channels":
            INPUT_CHANNELS,

        "output_classes":
            NUM_CLASSES,

        "dense_sargassum_class":
            DENSE_SARGASSUM_CLASS,

        "sparse_sargassum_class":
            SPARSE_SARGASSUM_CLASS,

        "loss":
            (
                f"{CE_FRACTION:.2f} "
                "weighted categorical cross entropy + "
                f"{DICE_FRACTION:.2f} weighted Dice"
            ),

        "sargassum_weight_multiplier":
            SARGASSUM_WEIGHT_MULTIPLIER,

        "maximum_class_weight":
            MAX_CLASS_WEIGHT,

        "step75_model_sha256":
            step75_hash,

        "step75_model_overwritten":
            False,

        "marida_modified":
            False,

        "synthetic_data":
            False,

        "artificial_labels":
            False,

        "imputation":
            False,

        "interpolation":
            False,

        "spatial_averaging":
            False,

        "augmentation":
            False,

        "test_used_for_training":
            False,

        "test_used_for_validation":
            False,

        "test_used_for_model_selection":
            False,

        "training_completed":
            True,
    }

    with open(
        OUTPUT_SUMMARY,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    return summary


# ======================================================================
# SAVE AUDIT
# ======================================================================

def save_audit(
    step75_hash,
    train_original,
    val_original,
    train_valid,
    val_valid,
    excluded_df,
):

    audit = {

        "step": 79,

        "scientific_safety_mode":
            True,

        "official_train_only":
            True,

        "official_validation_only":
            True,

        "official_test_excluded":
            True,

        "official_test_patches":
            359,

        "test_patches_used":
            0,

        "train_original":
            int(train_original),

        "validation_original":
            int(val_original),

        "train_valid":
            int(train_valid),

        "validation_valid":
            int(val_valid),

        "excluded_original_patches":
            int(len(excluded_df)),

        "nan_inf_policy":
            "exclude_invalid_original_patch_without_modification",

        "nan_replacement":
            False,

        "inf_replacement":
            False,

        "imputation":
            False,

        "interpolation":
            False,

        "spatial_averaging":
            False,

        "synthetic_data":
            False,

        "artificial_labels":
            False,

        "augmentation":
            False,

        "test_training":
            False,

        "test_validation":
            False,

        "test_model_selection":
            False,

        "step75_model_overwritten":
            False,

        "step75_model_sha256":
            step75_hash,

        "excluded_patch_file":
            str(
                OUTPUT_EXCLUDED
            ),
    }

    with open(
        OUTPUT_AUDIT,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            audit,
            f,
            indent=2,
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    section(
        "SARGAWATCH STEP 79"
    )

    print(
        "CORRECTED MARIDA TRAINING EXPERIMENT"
    )

    section(
        "SCIENTIFIC SAFETY MODE"
    )

    print(
        "OFFICIAL TRAIN SPLIT ONLY"
    )

    print(
        "OFFICIAL VALIDATION SPLIT ONLY"
    )

    print(
        "OFFICIAL TEST SPLIT COMPLETELY UNTOUCHED"
    )

    print(
        "REAL MARIDA IMAGES"
    )

    print(
        "ORIGINAL MARIDA CLASSIFICATION MASKS"
    )

    print(
        "NO SYNTHETIC DATA"
    )

    print(
        "NO ARTIFICIAL LABELS"
    )

    print(
        "NO NaN REPLACEMENT"
    )

    print(
        "NO Inf REPLACEMENT"
    )

    print(
        "NO IMPUTATION"
    )

    print(
        "NO INTERPOLATION"
    )

    print(
        "NO SPATIAL AVERAGING"
    )

    print(
        "NO TEST TRAINING"
    )

    print(
        "NO TEST VALIDATION"
    )

    print(
        "NO TEST MODEL SELECTION"
    )

    print(
        "STEP 75 WILL NOT BE OVERWRITTEN"
    )

    # --------------------------------------------------------------
    # INPUTS
    # --------------------------------------------------------------

    marida_zip = (
        resolve_marida_zip()
    )

    if not STEP70_MANIFEST.exists():

        fail(
            "Step 70 manifest missing."
        )

    step75_hash = (
        verify_step75()
    )

    manifest = load_manifest()

    (
        train_df,
        val_df,
        test_df,
    ) = split_manifest(
        manifest
    )

    # --------------------------------------------------------------
    # ZIP validation
    # --------------------------------------------------------------

    section(
        "4. VERIFYING MARIDA ZIP"
    )

    with zipfile.ZipFile(
        marida_zip,
        "r"
    ) as z:

        if z.testzip() is not None:

            fail(
                "MARIDA.zip contains a corrupted member."
            )

        members = z.namelist()

        print(
            f"ZIP members: {len(members):,}"
        )

    print(
        "PASS: MARIDA.zip is valid."
    )

    # --------------------------------------------------------------
    # FINITE audit
    # --------------------------------------------------------------

    (
        valid_train_df,
        valid_val_df,
        finite_audit,
        excluded_df,
    ) = finite_image_audit(
        train_df,
        val_df,
        marida_zip,
    )

    # --------------------------------------------------------------
    # Distribution
    # --------------------------------------------------------------

    (
        train_counts,
        train_distribution,
    ) = calculate_distribution(
        valid_train_df,
        "train",
        marida_zip,
    )

    (
        val_counts,
        val_distribution,
    ) = calculate_distribution(
        valid_val_df,
        "validation",
        marida_zip,
    )

    train_distribution.to_csv(
        OUTPUT_TRAIN_DISTRIBUTION,
        index=False,
    )

    val_distribution.to_csv(
        OUTPUT_VAL_DISTRIBUTION,
        index=False,
    )

    # --------------------------------------------------------------
    # Class weights
    # --------------------------------------------------------------

    class_weights = (
        calculate_class_weights(
            train_counts
        )
    )

    # --------------------------------------------------------------
    # Train
    # --------------------------------------------------------------

    (
        model,
        history,
    ) = train_model(
        valid_train_df,
        valid_val_df,
        class_weights,
        marida_zip,
    )

    history_dict = (
        save_history(
            history
        )
    )

    # --------------------------------------------------------------
    # Save audit
    # --------------------------------------------------------------

    summary = save_summary(
        step75_hash=step75_hash,
        train_original=len(train_df),
        val_original=len(val_df),
        train_valid=len(valid_train_df),
        val_valid=len(valid_val_df),
        excluded_df=excluded_df,
        history_dict=history_dict,
        train_distribution=train_distribution,
        val_distribution=val_distribution,
        class_weights=class_weights,
    )

    save_audit(
        step75_hash=step75_hash,
        train_original=len(train_df),
        val_original=len(val_df),
        train_valid=len(valid_train_df),
        val_valid=len(valid_val_df),
        excluded_df=excluded_df,
    )

    # --------------------------------------------------------------
    # Verify output model
    # --------------------------------------------------------------

    if not OUTPUT_MODEL.exists():

        fail(
            "Step 79 completed training but "
            "the best model was not saved."
        )

    output_hash = sha256_file(
        OUTPUT_MODEL
    )

    with open(
        OUTPUT_MODEL_HASH,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            output_hash
        )

    # --------------------------------------------------------------
    # Final Step 75 protection check
    # --------------------------------------------------------------

    after_step75_hash = (
        sha256_file(
            STEP75_MODEL
        )
    )

    if after_step75_hash != step75_hash:

        fail(
            "CRITICAL: Step 75 model hash changed!"
        )

    # --------------------------------------------------------------
    # Final report
    # --------------------------------------------------------------

    section(
        "STEP 79 COMPLETED"
    )

    print()
    print(
        "TRAINING STATUS:"
    )

    print(
        "  PASS"
    )

    print()
    print(
        "OFFICIAL TRAIN PATCHES:"
    )

    print(
        f"  {len(train_df)}"
    )

    print()
    print(
        "VALID TRAIN PATCHES:"
    )

    print(
        f"  {len(valid_train_df)}"
    )

    print()
    print(
        "OFFICIAL VALIDATION PATCHES:"
    )

    print(
        f"  {len(val_df)}"
    )

    print()
    print(
        "VALID VALIDATION PATCHES:"
    )

    print(
        f"  {len(valid_val_df)}"
    )

    print()
    print(
        "EXCLUDED INVALID ORIGINAL PATCHES:"
    )

    print(
        f"  {len(excluded_df)}"
    )

    print()
    print(
        "OFFICIAL TEST PATCHES USED:"
    )

    print(
        "  0"
    )

    print()
    print(
        "STEP 75 MODEL OVERWRITTEN:"
    )

    print(
        "  NO"
    )

    print()
    print(
        "MARIDA MODIFIED:"
    )

    print(
        "  NO"
    )

    print()
    print(
        "NEW STEP 79 MODEL:"
    )

    print(
        OUTPUT_MODEL
    )

    print()
    print(
        "STEP 79 MODEL SHA256:"
    )

    print(
        output_hash
    )

    print()
    print(
        "TRAINING HISTORY:"
    )

    print(
        OUTPUT_HISTORY
    )

    print()
    print(
        "TRAINING SUMMARY:"
    )

    print(
        OUTPUT_SUMMARY
    )

    print()
    print(
        "FINITE IMAGE AUDIT:"
    )

    print(
        OUTPUT_FINITE_AUDIT
    )

    print()
    print(
        "EXCLUDED PATCH AUDIT:"
    )

    print(
        OUTPUT_EXCLUDED
    )

    print()
    print(
        "NEXT STEP:"
    )

    print(
        "STEP 80 — INDEPENDENT MARIDA TEST EVALUATION"
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "Do NOT run Step 80 until Step 79 training "
        "has completely finished."
    )

    print(
        "Step 80 must use the official TEST split only."
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    main()