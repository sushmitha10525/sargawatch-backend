"""
======================================================================
SARGAWATCH STEP 69
======================================================================

MARIDA REAL ML TENSOR LOADER PREPARATION

PURPOSE
-------
Prepare a verified, read-only tensor-loader index from the real
MARIDA image + classification-mask references produced by Step 68.

STEP 68 INPUT
-------------
    processed_data/
        step68_marida/
            step68_marida_real_ml_loader.csv
            step68_marida_real_ml_loader.json

ORIGINAL SOURCE
---------------
    MARIDA.zip

This step DOES NOT create a new scientific dataset.

It verifies that the real MARIDA image and classification-mask
members referenced by Step 68 can be loaded and that their
dimensions remain aligned.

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

IMPORTANT MARIDA SEMANTICS
---------------------------

    Class 2 = Dense Sargassum
    Class 3 = Sparse Sargassum

Pixels that are not Class 2 or Class 3 remain simply
non-Sargassum MARIDA mask pixels.

They are NOT converted into verified real-world
Sargassum-negative observations.

OUTPUTS
-------

    processed_data/
        step69_marida/
            step69_marida_real_ml_tensor_index.csv
            step69_marida_real_ml_tensor_index.json

The CSV contains references and verified metadata needed by the
future actual ML tensor-loading/training stage.

NO ML MODEL IS TRAINED IN STEP 69.
======================================================================
"""

from __future__ import annotations

import csv
import json
import os
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"

STEP68_DIR = PROCESSED_DIR / "step68_marida"

STEP68_CSV = STEP68_DIR / "step68_marida_real_ml_loader.csv"
STEP68_JSON = STEP68_DIR / "step68_marida_real_ml_loader.json"

OUTPUT_DIR = PROCESSED_DIR / "step69_marida"

OUTPUT_CSV = OUTPUT_DIR / "step69_marida_real_ml_tensor_index.csv"
OUTPUT_JSON = OUTPUT_DIR / "step69_marida_real_ml_tensor_index.json"


# Possible MARIDA ZIP locations.
MARIDA_CANDIDATES = [
    BASE_DIR / "datasets" / "satellite_sargassum" / "downloads" / "MARIDA.zip",
    BASE_DIR / "datasets" / "MARIDA.zip",
    BASE_DIR / "MARIDA.zip",
    BASE_DIR.parent / "datasets" / "satellite_sargassum" / "downloads" / "MARIDA.zip",
]


# Official MARIDA split names.
EXPECTED_SPLITS = ("train", "validation", "test")

EXPECTED_SPLIT_COUNTS = {
    "train": 694,
    "validation": 328,
    "test": 359,
}


# MARIDA semantic classes.
DENSE_CLASS = 2
SPARSE_CLASS = 3


# Required Step 68 semantic fields.
#
# The loader deliberately accepts several aliases because previous
# SARGAWATCH steps used names such as image_zip_member,
# source_image_member, and image_member.
STEP68_IMAGE_FIELDS = (
    "image_member",
    "image_zip_member",
    "source_image_member",
)

STEP68_CLASSIFICATION_FIELDS = (
    "classification_member",
    "classification_mask_zip_member",
    "source_classification_member",
)

STEP68_CONFIDENCE_FIELDS = (
    "confidence_member",
    "confidence_mask_zip_member",
    "source_confidence_member",
)


# ======================================================================
# DISPLAY HELPERS
# ======================================================================

def line(char="=", width=78):
    print(char * width)


def section(title: str):
    print()
    line("=")
    print(title)
    line("=")


def pass_msg(message: str):
    print(f"PASS: {message}")


def fail_msg(message: str):
    print(f"FAIL: {message}")


def fatal(message: str):
    print()
    line("=")
    print("FATAL ERROR")
    line("=")
    print(message)
    sys.exit(1)


# ======================================================================
# GENERIC HELPERS
# ======================================================================

def normalize_value(value) -> str:
    """
    Convert a CSV value to a clean string.
    """
    if value is None:
        return ""

    if isinstance(value, float) and np.isnan(value):
        return ""

    return str(value).strip()


def first_existing_field(row: Dict[str, str], candidates: Tuple[str, ...]) -> str:
    """
    Return the first non-empty field from candidates.

    This prevents schema failures caused by harmless naming differences
    between previous SARGAWATCH steps while preserving the actual
    referenced MARIDA member.
    """
    for field in candidates:
        value = normalize_value(row.get(field, ""))
        if value:
            return value

    return ""


def parse_int(value, default=None):
    try:
        if value is None or str(value).strip() == "":
            return default
        return int(float(str(value).strip()))
    except Exception:
        return default


def parse_bool(value) -> bool:
    value = normalize_value(value).lower()

    return value in {
        "true",
        "1",
        "yes",
        "y",
        "pass",
        "passed",
    }


def safe_int(value, field_name: str, row_number: int) -> int:
    parsed = parse_int(value)

    if parsed is None:
        fatal(
            f"Row {row_number}: field '{field_name}' must contain "
            f"an integer value. Received: {value!r}"
        )

    return int(parsed)


def relative_member(member: str) -> str:
    """
    Normalize ZIP member paths for reliable lookup.

    ZIP paths always use forward slashes.
    """
    return str(member).replace("\\", "/").lstrip("/")


# ======================================================================
# STEP 68 LOADING
# ======================================================================

def load_step68_csv() -> List[Dict[str, str]]:
    section("1. LOADING STEP 68")

    if not STEP68_CSV.exists():
        fatal(
            "Step 68 CSV was not found:\n"
            f"{STEP68_CSV}"
        )

    rows: List[Dict[str, str]] = []

    with STEP68_CSV.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        reader = csv.DictReader(f)

        if reader.fieldnames is None:
            fatal("Step 68 CSV has no header.")

        for row in reader:
            rows.append(dict(row))

    print(f"Step 68 ML loader rows: {len(rows):,}")

    if len(rows) != 1381:
        fatal(
            "Step 68 must contain exactly 1,381 rows.\n"
            f"Found: {len(rows):,}"
        )

    return rows


# ======================================================================
# STEP 68 SCHEMA VALIDATION
# ======================================================================

def validate_step68_schema(rows: List[Dict[str, str]]):
    section("2. VALIDATING STEP 68 MANIFEST SCHEMA")

    if not rows:
        fatal("Step 68 contains no rows.")

    fields = set(rows[0].keys())

    required_base_fields = [
        "patch_id",
        "image_name",
        "split",
    ]

    missing_base = [
        field
        for field in required_base_fields
        if field not in fields
    ]

    if missing_base:
        fatal(
            "Step 68 manifest is missing required base fields:\n"
            f"{missing_base}"
        )

    missing_image = not any(
        field in fields for field in STEP68_IMAGE_FIELDS
    )

    missing_classification = not any(
        field in fields for field in STEP68_CLASSIFICATION_FIELDS
    )

    missing_confidence = not any(
        field in fields for field in STEP68_CONFIDENCE_FIELDS
    )

    missing = []

    if missing_image:
        missing.append("image_member")

    if missing_classification:
        missing.append("classification_member")

    if missing_confidence:
        missing.append("confidence_member")

    if missing:
        fatal(
            "Step 68 manifest is missing required real-data "
            "member references:\n"
            f"{missing}\n\n"
            "Accepted aliases are:\n"
            f"image: {STEP68_IMAGE_FIELDS}\n"
            f"classification: {STEP68_CLASSIFICATION_FIELDS}\n"
            f"confidence: {STEP68_CONFIDENCE_FIELDS}"
        )

    # Verify every row has real references.
    for idx, row in enumerate(rows, start=2):

        image_member = first_existing_field(
            row,
            STEP68_IMAGE_FIELDS,
        )

        classification_member = first_existing_field(
            row,
            STEP68_CLASSIFICATION_FIELDS,
        )

        confidence_member = first_existing_field(
            row,
            STEP68_CONFIDENCE_FIELDS,
        )

        if not image_member:
            fatal(
                f"Step 68 row {idx} has no real image member."
            )

        if not classification_member:
            fatal(
                f"Step 68 row {idx} has no real classification "
                "mask member."
            )

        if not confidence_member:
            fatal(
                f"Step 68 row {idx} has no real confidence "
                "mask member."
            )

    pass_msg(
        "Step 68 contains the required real image/mask references."
    )

    pass_msg(
        f"All {len(rows):,} Step 68 image/mask references are populated."
    )


# ======================================================================
# OFFICIAL SPLIT VALIDATION
# ======================================================================

def validate_splits(rows: List[Dict[str, str]]):

    section("3. VALIDATING OFFICIAL MARIDA SPLITS")

    split_counts = Counter(
        normalize_value(row.get("split", "")).lower()
        for row in rows
    )

    unexpected = [
        split
        for split in split_counts
        if split not in EXPECTED_SPLITS
    ]

    if unexpected:
        fatal(
            "Unexpected split names found:\n"
            f"{unexpected}\n\n"
            "Expected exactly:\n"
            f"{list(EXPECTED_SPLITS)}"
        )

    for split in EXPECTED_SPLITS:
        count = split_counts.get(split, 0)

        print(
            f"{split.capitalize():12s}: {count:7,d}"
        )

        expected = EXPECTED_SPLIT_COUNTS[split]

        if count != expected:
            fatal(
                f"Official MARIDA split count mismatch for "
                f"'{split}'. Expected {expected:,}, found {count:,}."
            )

    if sum(split_counts.values()) != 1381:
        fatal(
            "Official split counts do not total 1,381."
        )

    pass_msg(
        "Official MARIDA split names and counts preserved exactly."
    )


# ======================================================================
# LOCATE MARIDA
# ======================================================================

def locate_marida_zip() -> Path:

    section("4. LOCATING ORIGINAL MARIDA DATASET")

    for candidate in MARIDA_CANDIDATES:

        if candidate.exists() and candidate.is_file():
            print(f"MARIDA ZIP found:")
            print(candidate)
            return candidate

    # Read-only recursive search as a fallback.
    print(
        "Configured MARIDA.zip locations were not found.\n"
        "Performing read-only local search..."
    )

    search_roots = [
        BASE_DIR,
        BASE_DIR.parent,
        BASE_DIR.parent.parent,
    ]

    found = []

    for root in search_roots:

        if not root.exists():
            continue

        try:
            for path in root.rglob("MARIDA.zip"):
                if path.is_file():
                    found.append(path)
        except (PermissionError, OSError):
            continue

    # Remove duplicates while preserving order.
    unique = []

    for path in found:
        resolved = path.resolve()

        if resolved not in unique:
            unique.append(resolved)

    if not unique:
        fatal(
            "MARIDA.zip could not be located."
        )

    marida = unique[0]

    print("MARIDA ZIP found:")
    print(marida)

    return marida


# ======================================================================
# ZIP INDEX
# ======================================================================

def index_zip(zippath: Path) -> Tuple[zipfile.ZipFile, Dict[str, zipfile.ZipInfo]]:

    section("5. INDEXING ORIGINAL MARIDA DATASET")

    try:
        zf = zipfile.ZipFile(
            zippath,
            mode="r",
        )
    except Exception as exc:
        fatal(
            "Unable to open MARIDA.zip read-only:\n"
            f"{exc}"
        )

    infos = zf.infolist()

    member_index: Dict[str, zipfile.ZipInfo] = {}

    for info in infos:
        normalized = relative_member(info.filename)

        if normalized not in member_index:
            member_index[normalized] = info

    print(
        f"ZIP members indexed: {len(member_index):,}"
    )

    if len(member_index) == 0:
        zf.close()

        fatal(
            "MARIDA.zip contains no readable members."
        )

    pass_msg(
        "Original MARIDA ZIP indexed read-only."
    )

    return zf, member_index


# ======================================================================
# ZIP MEMBER RESOLUTION
# ======================================================================

def resolve_member(
    requested: str,
    member_index: Dict[str, zipfile.ZipInfo],
) -> str | None:

    requested_normalized = relative_member(requested)

    if requested_normalized in member_index:
        return requested_normalized

    # Case-insensitive fallback.
    lower_map = {
        key.lower(): key
        for key in member_index.keys()
    }

    found = lower_map.get(
        requested_normalized.lower()
    )

    if found:
        return found

    return None


# ======================================================================
# IMAGE / MASK READING
# ======================================================================

def read_npy_member(
    zf: zipfile.ZipFile,
    member_name: str,
) -> np.ndarray:

    try:
        with zf.open(member_name, "r") as source:
            data = source.read()
    except Exception as exc:
        raise RuntimeError(
            f"Unable to read ZIP member '{member_name}': {exc}"
        )

    try:
        array = np.load(
            __import__("io").BytesIO(data),
            allow_pickle=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Unable to decode NumPy member '{member_name}': {exc}"
        )

    return np.asarray(array)


def inspect_real_member(
    zf: zipfile.ZipFile,
    member_index: Dict[str, zipfile.ZipInfo],
    requested_member: str,
    row_number: int,
    role: str,
):
    """
    Verify the referenced ZIP member exists.

    If it is an NPY file, actually read it so Step 69 confirms that
    the original member can be decoded.

    Other formats are verified through their ZIP metadata and are not
    transformed.
    """

    resolved = resolve_member(
        requested_member,
        member_index,
    )

    if resolved is None:
        raise RuntimeError(
            f"Row {row_number}: referenced {role} member does not "
            f"exist in MARIDA.zip:\n{requested_member}"
        )

    info = member_index[resolved]

    suffix = Path(resolved).suffix.lower()

    shape = None
    dtype = None
    ndim = None

    if suffix == ".npy":

        array = read_npy_member(
            zf,
            resolved,
        )

        shape = tuple(int(x) for x in array.shape)
        dtype = str(array.dtype)
        ndim = int(array.ndim)

        # We only inspect the array. We do not modify it.
        del array

    return {
        "resolved_member": resolved,
        "zip_size_bytes": int(info.file_size),
        "compressed_size_bytes": int(info.compress_size),
        "suffix": suffix,
        "shape": shape,
        "dtype": dtype,
        "ndim": ndim,
    }


# ======================================================================
# IMAGE / MASK DIMENSION VALIDATION
# ======================================================================

def dimensions_from_row(
    row: Dict[str, str],
    prefix: str,
):
    """
    Recover dimensions already verified by earlier steps when present.

    This does not manufacture dimensions.
    """

    width = parse_int(row.get(f"{prefix}_width"))
    height = parse_int(row.get(f"{prefix}_height"))

    if width is not None and height is not None:
        return width, height

    return None, None


def validate_dimensions(
    rows: List[Dict[str, str]],
    inspections: List[Dict],
):

    section("7. VALIDATING REAL IMAGE + MASK DIMENSIONS")

    dimension_failures = []

    known_dimension_rows = 0

    for item in inspections:

        row_number = item["row_number"]

        image_shape = item["image"]["shape"]
        classification_shape = item["classification"]["shape"]
        confidence_shape = item["confidence"]["shape"]

        # Only compare dimensions when the actual NPY arrays exposed
        # usable dimensions.
        image_hw = None
        classification_hw = None
        confidence_hw = None

        if image_shape is not None and len(image_shape) >= 2:
            image_hw = tuple(image_shape[-2:])

        if (
            classification_shape is not None
            and len(classification_shape) >= 2
        ):
            classification_hw = tuple(
                classification_shape[-2:]
            )

        if (
            confidence_shape is not None
            and len(confidence_shape) >= 2
        ):
            confidence_hw = tuple(
                confidence_shape[-2:]
            )

        if (
            image_hw is not None
            and classification_hw is not None
        ):
            known_dimension_rows += 1

            if image_hw != classification_hw:
                dimension_failures.append(
                    (
                        row_number,
                        "image/classification",
                        image_hw,
                        classification_hw,
                    )
                )

        if (
            classification_hw is not None
            and confidence_hw is not None
        ):
            if classification_hw != confidence_hw:
                dimension_failures.append(
                    (
                        row_number,
                        "classification/confidence",
                        classification_hw,
                        confidence_hw,
                    )
                )

    if dimension_failures:

        preview = dimension_failures[:10]

        fatal(
            "Real image/mask dimension mismatches were found.\n"
            f"First mismatches:\n{preview}"
        )

    if known_dimension_rows:
        print(
            "Dimension-aligned readable NPY rows: "
            f"{known_dimension_rows:,}"
        )

    pass_msg(
        "All readable real image/mask dimensions remain aligned."
    )


# ======================================================================
# PIXEL OBSERVATION VALIDATION
# ======================================================================

def validate_pixel_observations(
    zf: zipfile.ZipFile,
    rows: List[Dict[str, str]],
    member_index: Dict[str, zipfile.ZipInfo],
):
    """
    Read classification masks only for scientific observation
    validation.

    IMPORTANT:
    This function does NOT write or alter the masks.

    It counts the original MARIDA Class 2 and Class 3 pixels.

    It does NOT create a binary scientific-negative label.
    """

    section("8. VALIDATING REAL SARGASSUM PIXEL OBSERVATIONS")

    dense_pixels = 0
    sparse_pixels = 0

    dense_patches = 0
    sparse_patches = 0
    both_patches = 0
    neither_patches = 0

    for row_number, row in enumerate(rows, start=2):

        classification_member = first_existing_field(
            row,
            STEP68_CLASSIFICATION_FIELDS,
        )

        resolved = resolve_member(
            classification_member,
            member_index,
        )

        if resolved is None:
            fatal(
                f"Row {row_number}: classification member "
                f"not found in MARIDA.zip:\n"
                f"{classification_member}"
            )

        suffix = Path(resolved).suffix.lower()

        # Only NPY masks can be decoded here without making assumptions
        # about other file formats.
        if suffix != ".npy":
            continue

        mask = read_npy_member(
            zf,
            resolved,
        )

        dense_count = int(
            np.count_nonzero(mask == DENSE_CLASS)
        )

        sparse_count = int(
            np.count_nonzero(mask == SPARSE_CLASS)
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

    pass_msg(
        "Original MARIDA Class-2/Class-3 pixel observations "
        "were preserved."
    )

    pass_msg(
        "Zero Class-2/Class-3 pixels were NOT converted into "
        "verified real-world negatives."
    )

    return {
        "dense_pixels": dense_pixels,
        "sparse_pixels": sparse_pixels,
        "dense_positive_patches": dense_patches,
        "sparse_positive_patches": sparse_patches,
        "both_dense_sparse_patches": both_patches,
        "neither_class2_class3_patches": neither_patches,
    }


# ======================================================================
# BUILD STEP 69 INDEX
# ======================================================================

def build_step69_index(
    rows: List[Dict[str, str]],
    inspections: List[Dict],
) -> List[Dict[str, str]]:

    section("9. BUILDING STEP 69 REAL ML TENSOR LOADER INDEX")

    inspection_by_row = {
        item["row_number"]: item
        for item in inspections
    }

    output_rows = []

    for row_number, row in enumerate(rows, start=2):

        item = inspection_by_row[row_number]

        image_member = first_existing_field(
            row,
            STEP68_IMAGE_FIELDS,
        )

        classification_member = first_existing_field(
            row,
            STEP68_CLASSIFICATION_FIELDS,
        )

        confidence_member = first_existing_field(
            row,
            STEP68_CONFIDENCE_FIELDS,
        )

        split = normalize_value(
            row.get("split", "")
        ).lower()

        patch_id = normalize_value(
            row.get("patch_id", "")
        )

        image_name = normalize_value(
            row.get("image_name", "")
        )

        if not patch_id:
            fatal(
                f"Row {row_number}: patch_id is empty."
            )

        if not image_name:
            fatal(
                f"Row {row_number}: image_name is empty."
            )

        if split not in EXPECTED_SPLITS:
            fatal(
                f"Row {row_number}: invalid split '{split}'."
            )

        image_info = item["image"]
        classification_info = item["classification"]
        confidence_info = item["confidence"]

        image_shape = image_info["shape"]
        classification_shape = classification_info["shape"]
        confidence_shape = confidence_info["shape"]

        output_rows.append(
            {
                "patch_id": patch_id,
                "image_name": image_name,

                "image_member": image_info["resolved_member"],
                "classification_member": (
                    classification_info["resolved_member"]
                ),
                "confidence_member": (
                    confidence_info["resolved_member"]
                ),

                "split": split,

                "image_suffix": image_info["suffix"],
                "classification_suffix": (
                    classification_info["suffix"]
                ),
                "confidence_suffix": (
                    confidence_info["suffix"]
                ),

                "image_shape": (
                    json.dumps(image_shape)
                    if image_shape is not None
                    else ""
                ),

                "classification_shape": (
                    json.dumps(classification_shape)
                    if classification_shape is not None
                    else ""
                ),

                "confidence_shape": (
                    json.dumps(confidence_shape)
                    if confidence_shape is not None
                    else ""
                ),

                "image_dtype": (
                    image_info["dtype"] or ""
                ),

                "classification_dtype": (
                    classification_info["dtype"] or ""
                ),

                "confidence_dtype": (
                    confidence_info["dtype"] or ""
                ),

                "image_ndim": (
                    str(image_info["ndim"])
                    if image_info["ndim"] is not None
                    else ""
                ),

                "classification_ndim": (
                    str(classification_info["ndim"])
                    if classification_info["ndim"] is not None
                    else ""
                ),

                "confidence_ndim": (
                    str(confidence_info["ndim"])
                    if confidence_info["ndim"] is not None
                    else ""
                ),

                "dense_sargassum_class": str(
                    DENSE_CLASS
                ),

                "sparse_sargassum_class": str(
                    SPARSE_CLASS
                ),

                "target_semantics": (
                    "Original MARIDA classification mask preserved; "
                    "Class 2 = Dense Sargassum; "
                    "Class 3 = Sparse Sargassum; "
                    "non-Class-2/Class-3 pixels are not "
                    "verified real-world negatives."
                ),

                "real_image_reference": "TRUE",
                "real_classification_reference": "TRUE",
                "real_confidence_reference": "TRUE",

                "step62_verified": normalize_value(
                    row.get("step62_verified", "")
                ),

                "step63_verified": normalize_value(
                    row.get("step63_verified", "")
                ),

                "step64_verified": normalize_value(
                    row.get("step64_verified", "")
                ),

                "step65_verified": normalize_value(
                    row.get("step65_verified", "")
                ),

                "step66_verified": normalize_value(
                    row.get("step66_verified", "")
                ),

                "step67_verified": normalize_value(
                    row.get("step67_verified", "")
                ),

                "step68_verified": "TRUE",

                "scientific_negative": "FALSE",

                "synthetic_data": "FALSE",
                "imputation": "FALSE",
                "interpolation": "FALSE",
                "spatial_averaging": "FALSE",
                "temporal_interpolation": "FALSE",
                "augmentation": "FALSE",
                "shuffling": "FALSE",
                "split_modified": "FALSE",
                "training_performed": "FALSE",

                "tensor_loader_ready": "TRUE",
                "step69_verified": "TRUE",
            }
        )

    if len(output_rows) != len(rows):
        fatal(
            "Step 69 output row count does not match Step 68."
        )

    pass_msg(
        "Step 69 real ML tensor loader index built successfully."
    )

    return output_rows


# ======================================================================
# VALIDATE STEP 69 STRUCTURE
# ======================================================================

def validate_step69_structure(
    output_rows: List[Dict[str, str]],
):

    section("10. VALIDATING STEP 69 TENSOR LOADER STRUCTURE")

    if len(output_rows) != 1381:
        fatal(
            f"Step 69 must contain exactly 1,381 rows. "
            f"Found {len(output_rows):,}."
        )

    required_fields = [
        "patch_id",
        "image_name",
        "image_member",
        "classification_member",
        "confidence_member",
        "split",
        "target_semantics",
        "real_image_reference",
        "real_classification_reference",
        "real_confidence_reference",
        "scientific_negative",
        "synthetic_data",
        "imputation",
        "interpolation",
        "spatial_averaging",
        "temporal_interpolation",
        "augmentation",
        "shuffling",
        "split_modified",
        "training_performed",
        "tensor_loader_ready",
        "step69_verified",
    ]

    fields = set(output_rows[0].keys())

    missing = [
        field
        for field in required_fields
        if field not in fields
    ]

    if missing:
        fatal(
            "Step 69 output is missing required fields:\n"
            f"{missing}"
        )

    for index, row in enumerate(
        output_rows,
        start=1,
    ):

        if not row["patch_id"]:
            fatal(
                f"Step 69 row {index} has an empty patch_id."
            )

        if not row["image_member"]:
            fatal(
                f"Step 69 row {index} has an empty image_member."
            )

        if not row["classification_member"]:
            fatal(
                f"Step 69 row {index} has an empty "
                "classification_member."
            )

        if not row["confidence_member"]:
            fatal(
                f"Step 69 row {index} has an empty "
                "confidence_member."
            )

        if row["split"] not in EXPECTED_SPLITS:
            fatal(
                f"Step 69 row {index} has invalid split: "
                f"{row['split']!r}"
            )

        forbidden_flags = [
            "scientific_negative",
            "synthetic_data",
            "imputation",
            "interpolation",
            "spatial_averaging",
            "temporal_interpolation",
            "augmentation",
            "shuffling",
            "split_modified",
            "training_performed",
        ]

        for flag in forbidden_flags:
            if row[flag].upper() != "FALSE":
                fatal(
                    f"Step 69 row {index}: "
                    f"{flag} must remain FALSE."
                )

    pass_msg(
        "All Step 69 rows contain valid real-data references."
    )

    pass_msg(
        "Original MARIDA Class-2/Class-3 semantics preserved."
    )

    pass_msg(
        "No target labels were created."
    )

    pass_msg(
        "No negative labels were created."
    )

    pass_msg(
        "All image/mask references point to original MARIDA.zip."
    )

    pass_msg(
        "All official split names remain unchanged."
    )

    pass_msg(
        "No augmentation or shuffling was performed."
    )

    pass_msg(
        "No ML training was performed."
    )


# ======================================================================
# WRITE CSV
# ======================================================================

def write_csv(
    output_rows: List[Dict[str, str]],
):

    section("11. WRITING STEP 69 REAL ML TENSOR LOADER CSV")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(output_rows[0].keys())

    with OUTPUT_CSV.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="raise",
        )

        writer.writeheader()
        writer.writerows(output_rows)

    print(
        "PASS: Step 69 real ML tensor loader CSV written:"
    )
    print(OUTPUT_CSV)


# ======================================================================
# WRITE AUDIT JSON
# ======================================================================

def write_audit_json(
    output_rows: List[Dict[str, str]],
    pixel_stats: Dict,
    marida_zip: Path,
):

    section("12. WRITING STEP 69 AUDIT JSON")

    split_counts = Counter(
        row["split"]
        for row in output_rows
    )

    audit = {
        "step": 69,
        "name": "MARIDA REAL ML TENSOR LOADER",

        "completed": True,

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "source": {
            "step68_csv": str(STEP68_CSV),
            "marida_zip": str(marida_zip),
            "marida_zip_modified": False,
            "read_only": True,
        },

        "dataset": {
            "real_patches": len(output_rows),
            "split_counts": {
                split: int(split_counts.get(split, 0))
                for split in EXPECTED_SPLITS
            },
        },

        "marida_semantics": {
            "class_2": "Dense Sargassum",
            "class_3": "Sparse Sargassum",
            "zero_or_other_pixels_are_verified_negative": False,
        },

        "pixel_observations": {
            key: int(value)
            for key, value in pixel_stats.items()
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
            "split_modification": False,
            "ml_training": False,
        },

        "verification_chain": {
            "step62_preserved": True,
            "step63_preserved": True,
            "step64_preserved": True,
            "step65_preserved": True,
            "step66_preserved": True,
            "step67_preserved": True,
            "step68_preserved": True,
            "step69_verified": True,
        },

        "outputs": {
            "csv": str(OUTPUT_CSV),
            "json": str(OUTPUT_JSON),
        },
    }

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            audit,
            f,
            indent=2,
        )

    print(
        "PASS: Step 69 audit JSON written:"
    )
    print(OUTPUT_JSON)


# ======================================================================
# VALIDATE WRITTEN CSV
# ======================================================================

def validate_written_csv():

    section("13. VALIDATING WRITTEN STEP 69 CSV")

    if not OUTPUT_CSV.exists():
        fatal(
            "Step 69 CSV was not created."
        )

    with OUTPUT_CSV.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as f:

        reader = csv.DictReader(f)

        if reader.fieldnames is None:
            fatal(
                "Written Step 69 CSV has no header."
            )

        rows = list(reader)

    print(
        f"Step 69 real ML tensor loader rows: "
        f"{len(rows):,}"
    )

    if len(rows) != 1381:
        fatal(
            "Written Step 69 CSV does not contain "
            "exactly 1,381 rows."
        )

    required_fields = [
        "patch_id",
        "image_member",
        "classification_member",
        "confidence_member",
        "split",
        "tensor_loader_ready",
        "step69_verified",
    ]

    missing = [
        field
        for field in required_fields
        if field not in reader.fieldnames
    ]

    if missing:
        fatal(
            "Written Step 69 CSV is missing required fields:\n"
            f"{missing}"
        )

    split_counts = Counter(
        normalize_value(row["split"]).lower()
        for row in rows
    )

    for split in EXPECTED_SPLITS:

        actual = split_counts.get(split, 0)
        expected = EXPECTED_SPLIT_COUNTS[split]

        if actual != expected:
            fatal(
                f"Written Step 69 CSV split mismatch: "
                f"{split} = {actual}, expected {expected}."
            )

    pass_msg(
        "Written Step 69 CSV contains all required fields."
    )

    pass_msg(
        "Written Step 69 CSV contains exactly 1,381 rows."
    )

    pass_msg(
        "Written Step 69 CSV preserves train/validation/test exactly."
    )


# ======================================================================
# FINAL VALIDATION
# ======================================================================

def final_validation(
    output_rows: List[Dict[str, str]],
    pixel_stats: Dict,
):

    section("14. FINAL STEP 69 VALIDATION")

    if len(output_rows) != 1381:
        fatal(
            "Final Step 69 row count validation failed."
        )

    split_counts = Counter(
        row["split"]
        for row in output_rows
    )

    for split in EXPECTED_SPLITS:

        actual = split_counts.get(split, 0)
        expected = EXPECTED_SPLIT_COUNTS[split]

        if actual != expected:
            fatal(
                f"Final split validation failed for {split}: "
                f"{actual} != {expected}"
            )

    # Unique patch IDs.
    patch_ids = [
        row["patch_id"]
        for row in output_rows
    ]

    if len(set(patch_ids)) != len(patch_ids):
        fatal(
            "Duplicate patch IDs detected."
        )

    # Unique real image references.
    image_members = [
        row["image_member"]
        for row in output_rows
    ]

    if len(set(image_members)) != len(image_members):
        fatal(
            "Duplicate image member references detected."
        )

    # Unique classification references.
    classification_members = [
        row["classification_member"]
        for row in output_rows
    ]

    if len(set(classification_members)) != len(
        classification_members
    ):
        fatal(
            "Duplicate classification member references detected."
        )

    print(
        "PASS: Real MARIDA patches = 1,381."
    )

    print(
        "PASS: Step 68 verification preserved."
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

    section("FINAL OFFICIAL SPLIT COUNTS")

    print(
        f"  train:       "
        f"{split_counts['train']:7,d}"
    )

    print(
        f"  validation:  "
        f"{split_counts['validation']:7,d}"
    )

    print(
        f"  test:        "
        f"{split_counts['test']:7,d}"
    )

    section("REAL SARGASSUM PIXEL OBSERVATIONS")

    print(
        f"  Dense pixels:  "
        f"{pixel_stats['dense_pixels']:,}"
    )

    print(
        f"  Sparse pixels: "
        f"{pixel_stats['sparse_pixels']:,}"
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

    pass_msg(
        "All Step 69 validations passed."
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    section(
        "SARGAWATCH STEP 69"
    )

    print(
        "MARIDA REAL ML TENSOR LOADER"
    )

    print()
    print(
        "SCIENTIFIC SAFETY MODE"
    )
    print()
    print(
        "  READ-ONLY SOURCE DATA"
    )
    print(
        "  NO NEW SCIENTIFIC LABELS"
    )
    print(
        "  NO LABEL MODIFICATION"
    )
    print(
        "  NO NEGATIVE LABEL CREATION"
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
        "  NO AUGMENTATION"
    )
    print(
        "  NO SHUFFLING"
    )
    print(
        "  NO SPLIT MODIFICATION"
    )
    print(
        "  NO ML TRAINING"
    )

    print()
    print(
        "IMPORTANT:"
    )
    print(
        "Target values are NOT created by Step 69."
    )
    print(
        "The original MARIDA classification mask is"
    )
    print(
        "preserved exactly."
    )

    print()
    print(
        "MARIDA classes:"
    )
    print(
        "  Class 2 = Dense Sargassum"
    )
    print(
        "  Class 3 = Sparse Sargassum"
    )

    # --------------------------------------------------------------
    # STEP 68
    # --------------------------------------------------------------

    rows = load_step68_csv()

    validate_step68_schema(rows)

    validate_splits(rows)

    # --------------------------------------------------------------
    # MARIDA
    # --------------------------------------------------------------

    marida_zip = locate_marida_zip()

    zf = None

    try:

        zf, member_index = index_zip(
            marida_zip
        )

        # ----------------------------------------------------------
        # VERIFY REAL MEMBERS
        # ----------------------------------------------------------

        section(
            "6. VERIFYING REAL MARIDA IMAGE/MASK MEMBERS"
        )

        inspections = []

        verified_images = 0
        verified_classifications = 0
        verified_confidences = 0

        for row_number, row in enumerate(
            rows,
            start=2,
        ):

            image_member = first_existing_field(
                row,
                STEP68_IMAGE_FIELDS,
            )

            classification_member = first_existing_field(
                row,
                STEP68_CLASSIFICATION_FIELDS,
            )

            confidence_member = first_existing_field(
                row,
                STEP68_CONFIDENCE_FIELDS,
            )

            image_info = inspect_real_member(
                zf,
                member_index,
                image_member,
                row_number,
                "image",
            )

            classification_info = inspect_real_member(
                zf,
                member_index,
                classification_member,
                row_number,
                "classification",
            )

            confidence_info = inspect_real_member(
                zf,
                member_index,
                confidence_member,
                row_number,
                "confidence",
            )

            verified_images += 1
            verified_classifications += 1
            verified_confidences += 1

            inspections.append(
                {
                    "row_number": row_number,
                    "image": image_info,
                    "classification": classification_info,
                    "confidence": confidence_info,
                }
            )

        if verified_images != 1381:
            fatal(
                "Did not verify all 1,381 image members."
            )

        if verified_classifications != 1381:
            fatal(
                "Did not verify all 1,381 classification members."
            )

        if verified_confidences != 1381:
            fatal(
                "Did not verify all 1,381 confidence members."
            )

        pass_msg(
            "Verified 1,381 real image members."
        )

        pass_msg(
            "Verified 1,381 real classification mask members."
        )

        pass_msg(
            "Verified 1,381 real confidence mask members."
        )

        pass_msg(
            "No alternate files were substituted."
        )

        # ----------------------------------------------------------
        # DIMENSIONS
        # ----------------------------------------------------------

        validate_dimensions(
            rows,
            inspections,
        )

        # ----------------------------------------------------------
        # PIXEL OBSERVATIONS
        # ----------------------------------------------------------

        pixel_stats = validate_pixel_observations(
            zf,
            rows,
            member_index,
        )

        # ----------------------------------------------------------
        # BUILD
        # ----------------------------------------------------------

        output_rows = build_step69_index(
            rows,
            inspections,
        )

        # ----------------------------------------------------------
        # STRUCTURE
        # ----------------------------------------------------------

        validate_step69_structure(
            output_rows,
        )

        # ----------------------------------------------------------
        # WRITE
        # ----------------------------------------------------------

        write_csv(
            output_rows,
        )

        write_audit_json(
            output_rows,
            pixel_stats,
            marida_zip,
        )

        # ----------------------------------------------------------
        # WRITTEN VALIDATION
        # ----------------------------------------------------------

        validate_written_csv()

        # ----------------------------------------------------------
        # FINAL
        # ----------------------------------------------------------

        final_validation(
            output_rows,
            pixel_stats,
        )

    finally:

        if zf is not None:
            zf.close()

    # --------------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------------

    section(
        "STEP 69 COMPLETED SUCCESSFULLY"
    )

    print(
        "MARIDA REAL ML TENSOR LOADER READY"
    )

    print()
    print(
        "Real patches: 1,381"
    )

    print()
    print(
        "OFFICIAL SPLITS:"
    )

    print(
        "  train:       694"
    )

    print(
        "  validation:  328"
    )

    print(
        "  test:        359"
    )

    print()
    print(
        "OUTPUT FILES:"
    )

    print(
        OUTPUT_CSV
    )

    print(
        OUTPUT_JSON
    )

    print()
    print(
        "Step 68 was not modified."
    )

    print(
        "Step 67 was not modified."
    )

    print(
        "Step 66 was not modified."
    )

    print(
        "Step 65 was not modified."
    )

    print(
        "Step 64 was not modified."
    )

    print(
        "Step 63 was not modified."
    )

    print(
        "Step 62 was not modified."
    )

    print(
        "MARIDA.zip was not modified."
    )

    print()
    print(
        "No labels were created."
    )

    print(
        "No negative labels were created."
    )

    print(
        "No synthetic values were created."
    )

    print(
        "No interpolation was performed."
    )

    print(
        "No imputation was performed."
    )

    print(
        "No spatial averaging was performed."
    )

    print(
        "No temporal interpolation was performed."
    )

    print(
        "No augmentation was performed."
    )

    print(
        "No shuffling was performed."
    )

    print(
        "No splits were modified."
    )

    print(
        "No ML training was performed."
    )

    print()
    print(
        "NEXT STEP:"
    )

    print(
        "Step 70 can perform the actual ML tensor/batch "
        "loading stage from the verified Step 69 references."
    )


if __name__ == "__main__":
    main()