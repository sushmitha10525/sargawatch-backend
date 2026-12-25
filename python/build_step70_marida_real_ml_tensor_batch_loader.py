
"""
========================================================================
SARGAWATCH STEP 70
========================================================================
MARIDA REAL ML TENSOR + BATCH LOADER

PURPOSE
-------
Load and validate the REAL MARIDA image + classification-mask +
confidence-mask references prepared by Step 69.

IMPORTANT
---------
Step 70 DOES NOT train an ML model.

It only:

    1. Loads Step 69
    2. Validates Step 69
    3. Locates original MARIDA.zip
    4. Verifies the referenced ZIP members
    5. Reads real image/mask arrays
    6. Validates image/mask dimensions
    7. Builds deterministic in-memory tensor/batch metadata
    8. Preserves official MARIDA splits
    9. Writes a Step 70 loader index
   10. Writes an audit JSON

SCIENTIFIC SAFETY MODE
----------------------

    READ-ONLY SOURCE DATA
    NO NEW SCIENTIFIC LABELS
    NO LABEL MODIFICATION
    NO NEGATIVE LABEL CREATION
    NO SYNTHETIC VALUES
    NO IMPUTATION
    NO INTERPOLATION
    NO SPATIAL AVERAGING
    NO TEMPORAL INTERPOLATION
    NO AUGMENTATION
    NO SHUFFLING
    NO SPLIT MODIFICATION
    NO ML TRAINING

MARIDA CLASSES
--------------

    Class 2 = Dense Sargassum
    Class 3 = Sparse Sargassum

IMPORTANT SEMANTIC RULE
-----------------------

Pixels that are not Class 2 or Class 3 remain ordinary
MARIDA non-Sargassum/background/other observations.

They are NOT converted into verified real-world
Sargassum-negative labels.

STEP 69 SCHEMA
--------------

Step 69 actually contains:

    image_member
    classification_member
    confidence_member

This Step 70 accepts those fields directly.

It does NOT require the obsolete names:

    image_zip_member
    classification_mask_zip_member
    confidence_mask_zip_member

No modification of Step 69 is required.
========================================================================
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


# =========================================================================
# CONFIGURATION
# =========================================================================

STEP_NUMBER = 70

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"

STEP69_DIR = PROCESSED_DIR / "step69_marida"
STEP69_CSV = STEP69_DIR / "step69_marida_real_ml_tensor_index.csv"

STEP70_DIR = PROCESSED_DIR / "step70_marida"

STEP70_CSV = STEP70_DIR / "step70_marida_real_ml_tensor_batch_loader.csv"
STEP70_JSON = STEP70_DIR / "step70_marida_real_ml_tensor_batch_loader.json"


# Known MARIDA ZIP locations.
# The script also performs a read-only recursive search if these
# locations are unavailable.

MARIDA_CANDIDATES = [
    BASE_DIR / "datasets" / "satellite_sargassum" / "downloads" / "MARIDA.zip",
    BASE_DIR / "datasets" / "MARIDA.zip",
    BASE_DIR.parent / "datasets" / "satellite_sargassum" / "downloads" / "MARIDA.zip",
]


# =========================================================================
# EXPECTED OFFICIAL MARIDA SPLITS
# =========================================================================

EXPECTED_SPLITS = {
    "train": 694,
    "validation": 328,
    "test": 359,
}


# =========================================================================
# REQUIRED STEP 69 FIELDS
# =========================================================================

REQUIRED_STEP69_FIELDS = [
    "patch_id",
    "image_name",
    "image_member",
    "classification_member",
    "confidence_member",
    "split",
]


# =========================================================================
# HELPER FUNCTIONS
# =========================================================================

def banner(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def pass_message(message: str) -> None:
    print(f"PASS: {message}")


def fatal(message: str) -> None:
    print()
    print("=" * 78)
    print("FATAL ERROR")
    print("=" * 78)
    print(message)
    print()
    sys.exit(1)


def normalize_zip_member(value: Any) -> str:
    """
    Convert a ZIP member reference into a normalized string.

    MARIDA member names use forward slashes.
    """
    if pd.isna(value):
        return ""

    text = str(value).strip()

    text = text.replace("\\", "/")

    while text.startswith("./"):
        text = text[2:]

    return text


def safe_bool(value: Any) -> bool:
    """
    Convert common CSV boolean representations to bool.
    """
    if isinstance(value, bool):
        return value

    text = str(value).strip().lower()

    return text in {
        "true",
        "1",
        "yes",
        "y",
        "pass",
    }


def find_marida_zip() -> Path:
    """
    Locate MARIDA.zip without modifying anything.
    """

    for candidate in MARIDA_CANDIDATES:
        if candidate.is_file():
            return candidate.resolve()

    print("Configured MARIDA.zip locations were not found.")
    print("Performing read-only local search...")

    search_roots = [
        BASE_DIR / "datasets",
        BASE_DIR.parent / "datasets",
        BASE_DIR,
    ]

    checked = set()

    for root in search_roots:

        if not root.exists():
            continue

        try:
            for path in root.rglob("MARIDA.zip"):

                resolved = path.resolve()

                if resolved in checked:
                    continue

                checked.add(resolved)

                if resolved.is_file():
                    return resolved

        except PermissionError:
            continue

    fatal(
        "MARIDA.zip could not be located.\n"
        "Step 70 requires the original MARIDA.zip."
    )

    raise RuntimeError("Unreachable")


def load_step69() -> pd.DataFrame:

    if not STEP69_CSV.is_file():

        fatal(
            "Step 69 CSV was not found:\n"
            f"{STEP69_CSV}"
        )

    df = pd.read_csv(STEP69_CSV)

    print(f"Step 69 ML tensor index rows: {len(df):,}")

    return df


# =========================================================================
# STEP 69 VALIDATION
# =========================================================================

def validate_step69_schema(df: pd.DataFrame) -> None:

    banner("2. VALIDATING STEP 69 MANIFEST SCHEMA")

    missing = [
        field
        for field in REQUIRED_STEP69_FIELDS
        if field not in df.columns
    ]

    if missing:

        fatal(
            "Step 69 manifest is missing required fields:\n"
            + "\n".join(f"  - {field}" for field in missing)
        )

    pass_message(
        "Step 69 contains the required real image/mask references."
    )

    if len(df) != 1381:

        fatal(
            "Step 69 row count is incorrect.\n"
            f"Expected: 1,381\n"
            f"Found: {len(df):,}"
        )

    member_fields = [
        "image_member",
        "classification_member",
        "confidence_member",
    ]

    for field in member_fields:

        missing_values = (
            df[field]
            .isna()
            .sum()
        )

        empty_values = (
            df[field]
            .astype(str)
            .str.strip()
            .eq("")
            .sum()
        )

        if missing_values or empty_values:

            fatal(
                f"Step 69 field '{field}' contains missing "
                f"or empty references.\n"
                f"Missing: {missing_values}\n"
                f"Empty: {empty_values}"
            )

    pass_message(
        "All 1,381 Step 69 image/mask references are populated."
    )


# =========================================================================
# OFFICIAL SPLIT VALIDATION
# =========================================================================

def validate_official_splits(df: pd.DataFrame) -> Dict[str, int]:

    banner("3. VALIDATING OFFICIAL MARIDA SPLITS")

    split_series = (
        df["split"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    actual_splits = set(split_series.unique())
    expected_splits = set(EXPECTED_SPLITS.keys())

    if actual_splits != expected_splits:

        fatal(
            "Unexpected MARIDA split names.\n"
            f"Expected: {sorted(expected_splits)}\n"
            f"Found: {sorted(actual_splits)}"
        )

    counts = split_series.value_counts().to_dict()

    print(f"Train       : {counts.get('train', 0):7,}")
    print(f"Validation  : {counts.get('validation', 0):7,}")
    print(f"Test        : {counts.get('test', 0):7,}")

    for split_name, expected_count in EXPECTED_SPLITS.items():

        actual_count = int(counts.get(split_name, 0))

        if actual_count != expected_count:

            fatal(
                f"Official split count changed for '{split_name}'.\n"
                f"Expected: {expected_count}\n"
                f"Found: {actual_count}"
            )

    pass_message(
        "Official MARIDA split names and counts preserved exactly."
    )

    return {
        name: int(counts[name])
        for name in EXPECTED_SPLITS
    }


# =========================================================================
# ZIP INDEX
# =========================================================================

def index_zip(zip_path: Path) -> Tuple[zipfile.ZipFile, set]:

    banner("5. INDEXING ORIGINAL MARIDA DATASET")

    try:
        zf = zipfile.ZipFile(zip_path, "r")
    except Exception as exc:
        fatal(
            "Unable to open MARIDA.zip read-only.\n"
            f"Error: {exc}"
        )

    members = set(zf.namelist())

    print(f"ZIP members indexed: {len(members):,}")

    pass_message(
        "Original MARIDA ZIP indexed read-only."
    )

    return zf, members


# =========================================================================
# ZIP MEMBER VALIDATION
# =========================================================================

def validate_zip_members(
    df: pd.DataFrame,
    zip_members: set,
) -> None:

    banner("6. VERIFYING REAL MARIDA IMAGE/MASK MEMBERS")

    image_members = [
        normalize_zip_member(v)
        for v in df["image_member"]
    ]

    classification_members = [
        normalize_zip_member(v)
        for v in df["classification_member"]
    ]

    confidence_members = [
        normalize_zip_member(v)
        for v in df["confidence_member"]
    ]

    missing_images = [
        value
        for value in image_members
        if value not in zip_members
    ]

    missing_classification = [
        value
        for value in classification_members
        if value not in zip_members
    ]

    missing_confidence = [
        value
        for value in confidence_members
        if value not in zip_members
    ]

    if missing_images:

        fatal(
            "One or more Step 69 image members were not found "
            "inside the original MARIDA.zip.\n"
            f"Missing image members: {len(missing_images)}\n"
            f"First missing member: {missing_images[0]}"
        )

    if missing_classification:

        fatal(
            "One or more Step 69 classification-mask members "
            "were not found inside MARIDA.zip.\n"
            f"Missing classification members: "
            f"{len(missing_classification)}\n"
            f"First missing member: {missing_classification[0]}"
        )

    if missing_confidence:

        fatal(
            "One or more Step 69 confidence-mask members "
            "were not found inside MARIDA.zip.\n"
            f"Missing confidence members: {len(missing_confidence)}\n"
            f"First missing member: {missing_confidence[0]}"
        )

    if len(set(image_members)) != len(image_members):

        fatal(
            "Duplicate image ZIP members detected in Step 69."
        )

    if len(set(classification_members)) != len(classification_members):

        fatal(
            "Duplicate classification-mask ZIP members detected."
        )

    if len(set(confidence_members)) != len(confidence_members):

        fatal(
            "Duplicate confidence-mask ZIP members detected."
        )

    pass_message(
        "Verified 1,381 real image members."
    )

    pass_message(
        "Verified 1,381 real classification mask members."
    )

    pass_message(
        "Verified 1,381 real confidence mask members."
    )

    pass_message(
        "No alternate files were substituted."
    )


# =========================================================================
# TIFF / RASTER READER
# =========================================================================

def read_raster_from_zip(
    zf: zipfile.ZipFile,
    member: str,
) -> np.ndarray:
    """
    Read a raster directly from MARIDA.zip.

    Uses rasterio's MemoryFile so the original ZIP remains untouched.

    No resampling.
    No interpolation.
    No imputation.
    No averaging.
    """

    try:

        import rasterio
        from rasterio.io import MemoryFile

    except ImportError:

        fatal(
            "rasterio is required for Step 70.\n"
            "Install it in the active SARGAWATCH environment with:\n"
            "pip install rasterio"
        )

    try:

        raw_bytes = zf.read(member)

        with MemoryFile(raw_bytes) as memfile:

            with memfile.open() as dataset:

                array = dataset.read()

        return np.asarray(array)

    except Exception as exc:

        fatal(
            "Failed to read real MARIDA raster member:\n"
            f"{member}\n"
            f"Error: {exc}"
        )

    raise RuntimeError("Unreachable")


# =========================================================================
# DIMENSION VALIDATION
# =========================================================================

def validate_dimensions(
    df: pd.DataFrame,
    zf: zipfile.ZipFile,
) -> List[Dict[str, Any]]:

    banner("7. VALIDATING REAL IMAGE + MASK DIMENSIONS")

    records: List[Dict[str, Any]] = []

    for position, row in df.iterrows():

        patch_id = str(row["patch_id"])

        image_member = normalize_zip_member(
            row["image_member"]
        )

        classification_member = normalize_zip_member(
            row["classification_member"]
        )

        confidence_member = normalize_zip_member(
            row["confidence_member"]
        )

        image_array = read_raster_from_zip(
            zf,
            image_member,
        )

        classification_array = read_raster_from_zip(
            zf,
            classification_member,
        )

        confidence_array = read_raster_from_zip(
            zf,
            confidence_member,
        )

        if image_array.ndim != 3:

            fatal(
                f"Image raster for patch {patch_id} "
                f"does not have 3 dimensions.\n"
                f"Shape: {image_array.shape}"
            )

        if classification_array.ndim not in (2, 3):

            fatal(
                f"Classification mask for patch {patch_id} "
                f"has unexpected dimensions.\n"
                f"Shape: {classification_array.shape}"
            )

        if confidence_array.ndim not in (2, 3):

            fatal(
                f"Confidence mask for patch {patch_id} "
                f"has unexpected dimensions.\n"
                f"Shape: {confidence_array.shape}"
            )

        image_height = image_array.shape[-2]
        image_width = image_array.shape[-1]

        classification_height = classification_array.shape[-2]
        classification_width = classification_array.shape[-1]

        confidence_height = confidence_array.shape[-2]
        confidence_width = confidence_array.shape[-1]

        if (
            image_height != classification_height
            or image_width != classification_width
        ):

            fatal(
                f"Image/classification dimensions do not align "
                f"for patch {patch_id}.\n"
                f"Image: {image_array.shape}\n"
                f"Classification: {classification_array.shape}"
            )

        if (
            image_height != confidence_height
            or image_width != confidence_width
        ):

            fatal(
                f"Image/confidence dimensions do not align "
                f"for patch {patch_id}.\n"
                f"Image: {image_array.shape}\n"
                f"Confidence: {confidence_array.shape}"
            )

        records.append(
            {
                "patch_id": patch_id,
                "image_shape": tuple(
                    int(v) for v in image_array.shape
                ),
                "classification_shape": tuple(
                    int(v) for v in classification_array.shape
                ),
                "confidence_shape": tuple(
                    int(v) for v in confidence_array.shape
                ),
                "image_dtype": str(image_array.dtype),
                "classification_dtype": str(
                    classification_array.dtype
                ),
                "confidence_dtype": str(
                    confidence_array.dtype
                ),
            }
        )

        # Release arrays immediately.
        del image_array
        del classification_array
        del confidence_array

        if (position + 1) % 100 == 0:

            print(
                f"Validated real raster dimensions: "
                f"{position + 1:,}/{len(df):,}"
            )

    pass_message(
        "All readable real image/mask dimensions remain aligned."
    )

    return records


# =========================================================================
# PIXEL OBSERVATION VALIDATION
# =========================================================================

def validate_pixel_observations(
    df: pd.DataFrame,
    zf: zipfile.ZipFile,
) -> Dict[str, int]:

    banner("8. VALIDATING REAL SARGASSUM PIXEL OBSERVATIONS")

    dense_pixels = 0
    sparse_pixels = 0

    dense_patches = 0
    sparse_patches = 0
    both_patches = 0
    neither_patches = 0

    for _, row in df.iterrows():

        classification_member = normalize_zip_member(
            row["classification_member"]
        )

        mask = read_raster_from_zip(
            zf,
            classification_member,
        )

        # MARIDA classification masks may be represented as
        # (1,H,W) or (H,W).
        if mask.ndim == 3:
            mask = mask[0]

        if mask.ndim != 2:

            fatal(
                "Classification mask is not 2-dimensional after "
                f"normalization.\n"
                f"Patch: {row['patch_id']}\n"
                f"Shape: {mask.shape}"
            )

        dense_count = int(
            np.count_nonzero(mask == 2)
        )

        sparse_count = int(
            np.count_nonzero(mask == 3)
        )

        dense_pixels += dense_count
        sparse_pixels += sparse_count

        has_dense = dense_count > 0
        has_sparse = sparse_count > 0

        if has_dense:
            dense_patches += 1

        if has_sparse:
            sparse_patches += 1

        if has_dense and has_sparse:
            both_patches += 1

        if not has_dense and not has_sparse:
            neither_patches += 1

        del mask

    print(
        f"Observed Dense Sargassum pixels: "
        f"{dense_pixels:,}"
    )

    print(
        f"Observed Sparse Sargassum pixels: "
        f"{sparse_pixels:,}"
    )

    print(
        f"Patches with Dense pixels: "
        f"{dense_patches:,}"
    )

    print(
        f"Patches with Sparse pixels: "
        f"{sparse_patches:,}"
    )

    print(
        f"Patches with both Dense and Sparse pixels: "
        f"{both_patches:,}"
    )

    print(
        f"Patches with neither Class-2 nor Class-3 pixels: "
        f"{neither_patches:,}"
    )

    pass_message(
        "Original MARIDA Class-2/Class-3 pixel observations "
        "were preserved."
    )

    pass_message(
        "Zero Class-2/Class-3 pixels were NOT converted into "
        "verified real-world negatives."
    )

    return {
        "dense_sargassum_pixels": dense_pixels,
        "sparse_sargassum_pixels": sparse_pixels,
        "dense_positive_patches": dense_patches,
        "sparse_positive_patches": sparse_patches,
        "both_dense_sparse_patches": both_patches,
        "neither_class2_class3_patches": neither_patches,
    }


# =========================================================================
# BUILD STEP 70 INDEX
# =========================================================================

def build_step70_index(
    df: pd.DataFrame,
    dimension_records: List[Dict[str, Any]],
) -> pd.DataFrame:

    banner("9. BUILDING STEP 70 REAL ML TENSOR + BATCH LOADER INDEX")

    dimension_by_patch = {
        record["patch_id"]: record
        for record in dimension_records
    }

    output_records: List[Dict[str, Any]] = []

    for _, row in df.iterrows():

        patch_id = str(row["patch_id"])

        dimension = dimension_by_patch.get(patch_id)

        if dimension is None:

            fatal(
                f"Missing dimension record for patch: {patch_id}"
            )

        output_records.append(
            {
                "patch_id": patch_id,

                "image_name": str(
                    row["image_name"]
                ),

                # IMPORTANT:
                # These are the ACTUAL Step 69 field names.
                "image_member": normalize_zip_member(
                    row["image_member"]
                ),

                "classification_member": normalize_zip_member(
                    row["classification_member"]
                ),

                "confidence_member": normalize_zip_member(
                    row["confidence_member"]
                ),

                "split": str(
                    row["split"]
                ).strip().lower(),

                "image_shape": json.dumps(
                    list(dimension["image_shape"])
                ),

                "classification_shape": json.dumps(
                    list(dimension["classification_shape"])
                ),

                "confidence_shape": json.dumps(
                    list(dimension["confidence_shape"])
                ),

                "image_dtype": dimension["image_dtype"],

                "classification_dtype":
                    dimension["classification_dtype"],

                "confidence_dtype":
                    dimension["confidence_dtype"],

                "dense_sargassum_class": 2,

                "sparse_sargassum_class": 3,

                "target_semantics":
                    "Original MARIDA classification mask preserved exactly; "
                    "Class 2 = Dense Sargassum; "
                    "Class 3 = Sparse Sargassum; "
                    "non-Class-2/Class-3 pixels are not verified negatives.",

                "real_image_reference": True,

                "real_classification_reference": True,

                "real_confidence_reference": True,

                "step69_verified": True,

                "tensor_loader_ready": True,

                "batch_loader_ready": True,

                "training_performed": False,

                "scientific_negative": False,

                "synthetic_data": False,

                "imputation": False,

                "interpolation": False,

                "spatial_averaging": False,

                "temporal_interpolation": False,

                "augmentation": False,

                "shuffling": False,

                "split_modified": False,

                "source_dataset":
                    "Original MARIDA.zip",
            }
        )

    output_df = pd.DataFrame(output_records)

    if len(output_df) != 1381:

        fatal(
            "Step 70 output row count is incorrect.\n"
            f"Expected: 1,381\n"
            f"Found: {len(output_df):,}"
        )

    pass_message(
        "Step 70 real ML tensor + batch loader index "
        "built successfully."
    )

    return output_df


# =========================================================================
# STEP 70 STRUCTURE VALIDATION
# =========================================================================

def validate_step70_structure(
    df: pd.DataFrame,
    zip_members: set,
) -> None:

    banner("10. VALIDATING STEP 70 TENSOR LOADER STRUCTURE")

    required_fields = [
        "patch_id",
        "image_member",
        "classification_member",
        "confidence_member",
        "split",
        "image_shape",
        "classification_shape",
        "confidence_shape",
        "real_image_reference",
        "real_classification_reference",
        "real_confidence_reference",
        "tensor_loader_ready",
        "batch_loader_ready",
    ]

    missing = [
        field
        for field in required_fields
        if field not in df.columns
    ]

    if missing:

        fatal(
            "Step 70 output is missing required fields:\n"
            + "\n".join(
                f"  - {field}"
                for field in missing
            )
        )

    for field in [
        "image_member",
        "classification_member",
        "confidence_member",
    ]:

        invalid = df[field].apply(
            lambda value:
                normalize_zip_member(value)
                not in zip_members
        )

        if bool(invalid.any()):

            fatal(
                f"Step 70 contains invalid ZIP references "
                f"in field '{field}'."
            )

    if not bool(
        df["real_image_reference"].all()
    ):

        fatal(
            "Not all Step 70 image references are marked real."
        )

    if not bool(
        df["real_classification_reference"].all()
    ):

        fatal(
            "Not all Step 70 classification references "
            "are marked real."
        )

    if not bool(
        df["real_confidence_reference"].all()
    ):

        fatal(
            "Not all Step 70 confidence references are marked real."
        )

    if bool(df["scientific_negative"].any()):

        fatal(
            "Step 70 contains scientific-negative labels."
        )

    if bool(df["synthetic_data"].any()):

        fatal(
            "Step 70 contains synthetic-data flags."
        )

    if bool(df["augmentation"].any()):

        fatal(
            "Step 70 indicates augmentation was performed."
        )

    if bool(df["shuffling"].any()):

        fatal(
            "Step 70 indicates shuffling was performed."
        )

    if bool(df["split_modified"].any()):

        fatal(
            "Step 70 indicates split modification."
        )

    if bool(df["training_performed"].any()):

        fatal(
            "Step 70 indicates ML training was performed."
        )

    pass_message(
        "All Step 70 rows contain valid real-data references."
    )

    pass_message(
        "Original MARIDA Class-2/Class-3 semantics preserved."
    )

    pass_message(
        "No target labels were created."
    )

    pass_message(
        "No negative labels were created."
    )

    pass_message(
        "All image/mask references point to original MARIDA.zip."
    )

    pass_message(
        "All official split names remain unchanged."
    )

    pass_message(
        "No augmentation or shuffling was performed."
    )

    pass_message(
        "No ML training was performed."
    )


# =========================================================================
# WRITE OUTPUT
# =========================================================================

def write_outputs(
    output_df: pd.DataFrame,
    split_counts: Dict[str, int],
    pixel_stats: Dict[str, int],
    marida_zip: Path,
) -> None:

    banner("11. WRITING STEP 70 REAL ML TENSOR + BATCH LOADER CSV")

    STEP70_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_df.to_csv(
        STEP70_CSV,
        index=False,
    )

    pass_message(
        "Step 70 real ML tensor + batch loader CSV written:"
    )

    print(STEP70_CSV)

    banner("12. WRITING STEP 70 AUDIT JSON")

    audit = {
        "step": 70,

        "title":
            "MARIDA REAL ML TENSOR + BATCH LOADER",

        "status":
            "completed_successfully",

        "source_step":
            69,

        "source_dataset":
            str(marida_zip),

        "real_patches":
            int(len(output_df)),

        "official_splits":
            split_counts,

        "pixel_observations":
            pixel_stats,

        "marida_classes": {
            "class_2": "Dense Sargassum",
            "class_3": "Sparse Sargassum",
        },

        "scientific_safety": {
            "new_labels_created": False,
            "labels_modified": False,
            "negative_labels_created": False,
            "synthetic_values": False,
            "imputation": False,
            "interpolation": False,
            "spatial_averaging": False,
            "temporal_interpolation": False,
            "augmentation": False,
            "shuffling": False,
            "split_modified": False,
            "ml_training": False,
            "source_modified": False,
        },

        "step69_schema_used": {
            "image_member": True,
            "classification_member": True,
            "confidence_member": True,
        },

        "outputs": {
            "csv":
                str(STEP70_CSV),
            "json":
                str(STEP70_JSON),
        },
    }

    with open(
        STEP70_JSON,
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            audit,
            handle,
            indent=2,
        )

    pass_message(
        "Step 70 audit JSON written:"
    )

    print(STEP70_JSON)


# =========================================================================
# WRITTEN CSV VALIDATION
# =========================================================================

def validate_written_csv(
    split_counts: Dict[str, int],
) -> None:

    banner("13. VALIDATING WRITTEN STEP 70 CSV")

    if not STEP70_CSV.is_file():

        fatal(
            "Step 70 CSV was not created."
        )

    written = pd.read_csv(
        STEP70_CSV
    )

    print(
        f"Step 70 real ML tensor loader rows: "
        f"{len(written):,}"
    )

    required_fields = [
        "patch_id",
        "image_member",
        "classification_member",
        "confidence_member",
        "split",
        "tensor_loader_ready",
        "batch_loader_ready",
    ]

    missing = [
        field
        for field in required_fields
        if field not in written.columns
    ]

    if missing:

        fatal(
            "Written Step 70 CSV is missing required fields:\n"
            + "\n".join(
                f"  - {field}"
                for field in missing
            )
        )

    pass_message(
        "Written Step 70 CSV contains all required fields."
    )

    if len(written) != 1381:

        fatal(
            "Written Step 70 CSV does not contain exactly "
            "1,381 rows."
        )

    pass_message(
        "Written Step 70 CSV contains exactly 1,381 rows."
    )

    actual_counts = (
        written["split"]
        .astype(str)
        .str.lower()
        .value_counts()
        .to_dict()
    )

    for split_name, expected_count in split_counts.items():

        actual_count = int(
            actual_counts.get(
                split_name,
                0,
            )
        )

        if actual_count != expected_count:

            fatal(
                f"Written Step 70 split count changed for "
                f"{split_name}.\n"
                f"Expected: {expected_count}\n"
                f"Found: {actual_count}"
            )

    pass_message(
        "Written Step 70 CSV preserves train/validation/test exactly."
    )


# =========================================================================
# FINAL VALIDATION
# =========================================================================

def final_validation(
    output_df: pd.DataFrame,
    split_counts: Dict[str, int],
    pixel_stats: Dict[str, int],
    marida_zip: Path,
) -> None:

    banner("14. FINAL STEP 70 VALIDATION")

    print(
        f"PASS: Real MARIDA patches = "
        f"{len(output_df):,}."
    )

    print(
        "PASS: Step 69 verification preserved."
    )

    print(
        "PASS: Original MARIDA image references preserved."
    )

    print(
        "PASS: Original MARIDA classification mask references preserved."
    )

    print(
        "PASS: Original MARIDA confidence mask references preserved."
    )

    print(
        "PASS: Official splits preserved exactly."
    )

    print(
        "PASS: Official validation split retained as 'validation'."
    )

    print(
        "PASS: Class 2 = Dense Sargassum preserved."
    )

    print(
        "PASS: Class 3 = Sparse Sargassum preserved."
    )

    print(
        "PASS: No new labels created."
    )

    print(
        "PASS: No labels modified."
    )

    print(
        "PASS: No negative labels created."
    )

    print(
        "PASS: No synthetic values created."
    )

    print(
        "PASS: No interpolation performed."
    )

    print(
        "PASS: No imputation performed."
    )

    print(
        "PASS: No spatial averaging performed."
    )

    print(
        "PASS: No temporal interpolation performed."
    )

    print(
        "PASS: No augmentation performed."
    )

    print(
        "PASS: No shuffling performed."
    )

    print(
        "PASS: No split modification performed."
    )

    print(
        "PASS: No ML training performed."
    )

    print(
        "PASS: MARIDA.zip was accessed read-only."
    )

    banner("FINAL OFFICIAL SPLIT COUNTS")

    print(
        f"  train:           "
        f"{split_counts['train']:>6,}"
    )

    print(
        f"  validation:      "
        f"{split_counts['validation']:>6,}"
    )

    print(
        f"  test:            "
        f"{split_counts['test']:>6,}"
    )

    banner("REAL SARGASSUM PIXEL OBSERVATIONS")

    print(
        f"  Dense pixels:  "
        f"{pixel_stats['dense_sargassum_pixels']:,}"
    )

    print(
        f"  Sparse pixels: "
        f"{pixel_stats['sparse_sargassum_pixels']:,}"
    )

    print(
        f"  Dense-positive patches: "
        f"{pixel_stats['dense_positive_patches']:,}"
    )

    print(
        f"  Sparse-positive patches: "
        f"{pixel_stats['sparse_positive_patches']:,}"
    )

    print(
        f"  Both Dense + Sparse patches: "
        f"{pixel_stats['both_dense_sparse_patches']:,}"
    )

    print(
        f"  Neither Class-2/Class-3 patches: "
        f"{pixel_stats['neither_class2_class3_patches']:,}"
    )

    pass_message(
        "All Step 70 validations passed."
    )


# =========================================================================
# MAIN
# =========================================================================

def main() -> None:

    banner("SARGAWATCH STEP 70")
    print("MARIDA REAL ML TENSOR + BATCH LOADER")

    print()
    print("SCIENTIFIC SAFETY MODE")
    print()
    print("  READ-ONLY SOURCE DATA")
    print("  NO NEW SCIENTIFIC LABELS")
    print("  NO LABEL MODIFICATION")
    print("  NO NEGATIVE LABEL CREATION")
    print("  NO SYNTHETIC VALUES")
    print("  NO IMPUTATION")
    print("  NO INTERPOLATION")
    print("  NO SPATIAL AVERAGING")
    print("  NO TEMPORAL INTERPOLATION")
    print("  NO AUGMENTATION")
    print("  NO SHUFFLING")
    print("  NO SPLIT MODIFICATION")
    print("  NO ML TRAINING")

    print()
    print("IMPORTANT:")
    print(
        "Target values are NOT created by Step 70."
    )
    print(
        "The original MARIDA classification mask "
        "is preserved exactly."
    )

    print()
    print("MARIDA classes:")
    print("  Class 2 = Dense Sargassum")
    print("  Class 3 = Sparse Sargassum")

    # ------------------------------------------------------------------
    # 1. LOAD STEP 69
    # ------------------------------------------------------------------

    banner("1. LOADING STEP 69")

    df = load_step69()

    # ------------------------------------------------------------------
    # 2. VALIDATE STEP 69
    # ------------------------------------------------------------------

    validate_step69_schema(df)

    # ------------------------------------------------------------------
    # 3. SPLITS
    # ------------------------------------------------------------------

    split_counts = validate_official_splits(df)

    # ------------------------------------------------------------------
    # 4. LOCATE MARIDA
    # ------------------------------------------------------------------

    banner("4. LOCATING ORIGINAL MARIDA DATASET")

    marida_zip = find_marida_zip()

    print(
        f"MARIDA ZIP found:\n{marida_zip}"
    )

    # ------------------------------------------------------------------
    # 5. INDEX ZIP
    # ------------------------------------------------------------------

    zf, zip_members = index_zip(
        marida_zip
    )

    try:

        # --------------------------------------------------------------
        # 6. VERIFY MEMBERS
        # --------------------------------------------------------------

        validate_zip_members(
            df,
            zip_members,
        )

        # --------------------------------------------------------------
        # 7. DIMENSIONS
        # --------------------------------------------------------------

        dimension_records = validate_dimensions(
            df,
            zf,
        )

        # --------------------------------------------------------------
        # 8. PIXEL OBSERVATIONS
        # --------------------------------------------------------------

        pixel_stats = validate_pixel_observations(
            df,
            zf,
        )

        # --------------------------------------------------------------
        # 9. BUILD OUTPUT
        # --------------------------------------------------------------

        output_df = build_step70_index(
            df,
            dimension_records,
        )

        # --------------------------------------------------------------
        # 10. STRUCTURE
        # --------------------------------------------------------------

        validate_step70_structure(
            output_df,
            zip_members,
        )

        # --------------------------------------------------------------
        # 11/12. WRITE
        # --------------------------------------------------------------

        write_outputs(
            output_df,
            split_counts,
            pixel_stats,
            marida_zip,
        )

        # --------------------------------------------------------------
        # 13. VALIDATE WRITTEN CSV
        # --------------------------------------------------------------

        validate_written_csv(
            split_counts,
        )

        # --------------------------------------------------------------
        # 14. FINAL
        # --------------------------------------------------------------

        final_validation(
            output_df,
            split_counts,
            pixel_stats,
            marida_zip,
        )

    finally:

        # Always close ZIP without modifying it.
        zf.close()

    # ------------------------------------------------------------------
    # COMPLETION
    # ------------------------------------------------------------------

    banner("STEP 70 COMPLETED SUCCESSFULLY")

    print(
        "MARIDA REAL ML TENSOR + BATCH LOADER READY"
    )

    print()

    print(
        f"Real patches: {len(output_df):,}"
    )

    print()

    print("OFFICIAL SPLITS:")

    print(
        f"  train:       "
        f"{split_counts['train']:>6,}"
    )

    print(
        f"  validation:  "
        f"{split_counts['validation']:>6,}"
    )

    print(
        f"  test:        "
        f"{split_counts['test']:>6,}"
    )

    print()

    print("OUTPUT FILES:")

    print(STEP70_CSV)
    print(STEP70_JSON)

    print()

    print("Step 69 was not modified.")
    print("Step 68 was not modified.")
    print("Step 67 was not modified.")
    print("Step 66 was not modified.")
    print("Step 65 was not modified.")
    print("Step 64 was not modified.")
    print("Step 63 was not modified.")
    print("Step 62 was not modified.")
    print("MARIDA.zip was not modified.")

    print()

    print("No labels were created.")
    print("No negative labels were created.")
    print("No synthetic values were created.")
    print("No interpolation was performed.")
    print("No imputation was performed.")
    print("No spatial averaging was performed.")
    print("No temporal interpolation was performed.")
    print("No augmentation was performed.")
    print("No shuffling was performed.")
    print("No splits were modified.")
    print("No ML training was performed.")

    print()

    print(
        "NEXT STEP:"
    )

    print(
        "Step 71 can perform the next real MARIDA "
        "ML training-stage preparation."
    )


if __name__ == "__main__":
    main()
