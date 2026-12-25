"""
======================================================================
SARGAWATCH STEP 63
======================================================================

MARIDA REAL PATCH CONTENT AUDIT
======================================================================

PURPOSE
-------

Perform a READ-ONLY content-level audit of the 1,381 real MARIDA
patches verified by STEP 62.

STEP 62 VERIFIED:

    1381 real image TIFFs
    1381 real classification masks (_cl.tif)
    1381 real confidence masks (_conf.tif)
    1381 real mapping entries
    Official train/validation/test split preserved

STEP 63 CHECKS THE ACTUAL TIFF CONTENT.

For every real MARIDA patch:

    IMAGE
        |
        +---- _cl.tif
        |
        +---- _conf.tif

The audit verifies:

    1. TIFF can be opened
    2. Image dimensions
    3. Classification mask dimensions
    4. Confidence mask dimensions
    5. Image band count
    6. Image dtype
    7. Classification mask dtype
    8. Confidence mask dtype
    9. Image/mask spatial dimensions
   10. CRS consistency where available
   11. Transform consistency
   12. Actual classification mask values
   13. Actual confidence values
   14. Real class-2 Dense Sargassum pixels
   15. Real class-3 Sparse Sargassum pixels
   16. Existing MARIDA mapping information

SCIENTIFIC SAFETY MODE
----------------------

READ-ONLY DATA PROCESSING

NO NEW LABELS
NO LABEL MODIFICATION
NO NEGATIVE LABEL CREATION
NO SYNTHETIC VALUES
NO IMPUTATION
NO INTERPOLATION
NO SPATIAL AVERAGING
NO TEMPORAL INTERPOLATION
NO SPLIT MODIFICATION
NO ML TRAINING

IMPORTANT
---------

Absence of class 2 or class 3 annotation is NOT treated as a
verified real-world Sargassum-negative observation.

MARIDA classes relevant to Sargassum:

    Class 2 = Dense Sargassum
    Class 3 = Sparse Sargassum

IMPORTANT STEP-62 COMPATIBILITY
-------------------------------

This Step 63 DOES NOT assume that the Step 62 CSV contains a
column called "class_0".

Step 62's mapping columns are discovered from the actual CSV
header.

The audit therefore avoids the previous failure:

    Missing:
    ['class_0']

No modification is made to Step 62.

======================================================================
"""

from __future__ import annotations

import csv
import json
import os
import sys
import zipfile
from collections import Counter
from typing import Any
from pathlib import PurePosixPath


# ======================================================================
# CONFIGURATION
# ======================================================================

EXPECTED_PATCHES = 1381

EXPECTED_WIDTH = 256
EXPECTED_HEIGHT = 256

# MARIDA classification classes are 1..15.
# Zero may also occur depending on raster representation / background.
MIN_CLASS_VALUE = 0
MAX_CLASS_VALUE = 15

MIN_IMAGE_BANDS = 1

SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MARIDA_ZIP = os.path.join(
    SCRIPT_DIR,
    "datasets",
    "satellite_sargassum",
    "downloads",
    "MARIDA.zip",
)

STEP62_DIR = os.path.join(
    SCRIPT_DIR,
    "processed_data",
    "step62_marida",
)

STEP62_INDEX = os.path.join(
    STEP62_DIR,
    "step62_marida_patch_index.csv",
)

OUTPUT_DIR = os.path.join(
    SCRIPT_DIR,
    "processed_data",
    "step63_marida",
)

AUDIT_CSV = os.path.join(
    OUTPUT_DIR,
    "step63_marida_patch_content_audit.csv",
)

AUDIT_JSON = os.path.join(
    OUTPUT_DIR,
    "step63_marida_patch_content_audit.json",
)


# ======================================================================
# CONSOLE HELPERS
# ======================================================================

def banner(title: str) -> None:

    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def pass_msg(message: str) -> None:

    print(f"PASS: {message}")


def warn_msg(message: str) -> None:

    print(f"WARNING: {message}")


def fatal(message: str) -> None:

    print()
    print("=" * 78)
    print("FATAL ERROR")
    print("=" * 78)
    print(message)
    print()

    sys.exit(1)


# ======================================================================
# SAFETY MODE
# ======================================================================

def print_safety_mode() -> None:

    print()
    print("SCIENTIFIC SAFETY MODE")
    print()
    print("  READ-ONLY DATA PROCESSING")
    print("  NO NEW LABELS")
    print("  NO LABEL MODIFICATION")
    print("  NO NEGATIVE LABEL CREATION")
    print("  NO SYNTHETIC VALUES")
    print("  NO IMPUTATION")
    print("  NO INTERPOLATION")
    print("  NO SPATIAL AVERAGING")
    print("  NO TEMPORAL INTERPOLATION")
    print("  NO SPLIT MODIFICATION")
    print("  NO ML TRAINING")
    print()
    print("IMPORTANT:")
    print("Absence of Sargassum annotation is NOT treated")
    print("as a verified real-world Sargassum-negative observation.")
    print()
    print("MARIDA classes:")
    print("  Class 2 = Dense Sargassum")
    print("  Class 3 = Sparse Sargassum")


# ======================================================================
# PATH HELPERS
# ======================================================================

def normalize_name(name: str) -> str:

    return name.replace("\\", "/").lstrip("./")


def basename(name: str) -> str:

    return PurePosixPath(
        normalize_name(name)
    ).name


# ======================================================================
# RASTERIO
# ======================================================================

def import_rasterio():

    banner("1. CHECKING RASTERIO")

    try:

        import rasterio

        print(
            f"Rasterio version: "
            f"{rasterio.__version__}"
        )

        pass_msg(
            "rasterio is available."
        )

        return rasterio

    except ImportError:

        fatal(
            "rasterio is not installed in the current environment.\n\n"
            "Install it with:\n\n"
            "pip install rasterio\n\n"
            "Then run Step 63 again."
        )


# ======================================================================
# LOAD STEP 62 INDEX
# ======================================================================

def load_step62_index() -> tuple[
    list[dict[str, str]],
    list[str],
]:

    banner("2. LOADING STEP 62 INDEX")

    if not os.path.isfile(STEP62_INDEX):

        fatal(
            "Step 62 index was not found.\n\n"
            "Expected:\n"
            f"{STEP62_INDEX}\n\n"
            "Run Step 62 successfully before running Step 63."
        )

    with open(
        STEP62_INDEX,
        "r",
        encoding="utf-8",
        newline="",
    ) as f:

        reader = csv.DictReader(f)

        fieldnames = list(
            reader.fieldnames or []
        )

        rows = list(reader)

    print(
        f"Step 62 rows: {len(rows):,}"
    )

    print()
    print("Step 62 columns:")

    for field in fieldnames:

        print(f"  {field}")

    if len(rows) != EXPECTED_PATCHES:

        fatal(
            "Step 62 index does not contain the expected "
            "number of real MARIDA patches.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found:    {len(rows):,}"
        )

    required_columns = {
        "image_name",
        "image_zip_member",
        "classification_mask_zip_member",
        "confidence_mask_zip_member",
        "split",
    }

    missing_columns = sorted(
        required_columns - set(fieldnames)
    )

    if missing_columns:

        fatal(
            "Step 62 index is missing required structural columns.\n\n"
            f"Missing:\n{missing_columns}\n\n"
            "This is a genuine Step 62 structural problem."
        )

    pass_msg(
        "Required Step 62 structural columns found."
    )

    return rows, fieldnames


# ======================================================================
# IDENTIFY MAPPING COLUMNS
# ======================================================================

def identify_mapping_columns(
    fieldnames: list[str],
) -> dict[str, str | None]:

    banner("3. IDENTIFYING EXISTING MARIDA MAPPING COLUMNS")

    """
    IMPORTANT:

    Do NOT require "class_0".

    Different Step 62 CSV naming schemes may expose the first
    mapping entries differently.

    We identify existing columns only.

    No mapping is created or modified.
    """

    dense_candidates = [
        "class_2_dense_sargassum",
        "class_1",
        "dense_sargassum",
        "dense_sargassum_mapping",
    ]

    sparse_candidates = [
        "class_3_sparse_sargassum",
        "class_2_sparse_sargassum",
        "class_2",
        "sparse_sargassum",
        "sparse_sargassum_mapping",
    ]

    dense_column = None
    sparse_column = None

    for candidate in dense_candidates:

        if candidate in fieldnames:

            dense_column = candidate
            break

    for candidate in sparse_candidates:

        if candidate in fieldnames:

            sparse_column = candidate
            break

    print()
    print(
        "Detected Dense Sargassum mapping column:"
    )

    print(
        f"  {dense_column}"
        if dense_column
        else
        "  NOT FOUND"
    )

    print()
    print(
        "Detected Sparse Sargassum mapping column:"
    )

    print(
        f"  {sparse_column}"
        if sparse_column
        else
        "  NOT FOUND"
    )

    if dense_column is None:

        warn_msg(
            "Dense Sargassum mapping column was not found."
        )

    if sparse_column is None:

        warn_msg(
            "Sparse Sargassum mapping column was not found."
        )

    if dense_column or sparse_column:

        pass_msg(
            "Existing mapping information can be audited "
            "without requiring a synthetic class_0 column."
        )

    else:

        warn_msg(
            "No recognizable Sargassum mapping columns found."
        )

    return {
        "dense": dense_column,
        "sparse": sparse_column,
    }


# ======================================================================
# OPEN MARIDA ZIP
# ======================================================================

def open_marida_zip() -> zipfile.ZipFile:

    banner("4. OPENING MARIDA ZIP")

    if not os.path.isfile(MARIDA_ZIP):

        fatal(
            "MARIDA.zip was not found.\n\n"
            f"Expected:\n{MARIDA_ZIP}"
        )

    print("Path:")
    print(MARIDA_ZIP)

    print()
    print("ZIP size:")

    print(
        f"{os.path.getsize(MARIDA_ZIP):,} bytes"
    )

    try:

        zf = zipfile.ZipFile(
            MARIDA_ZIP,
            "r",
        )

        pass_msg(
            "MARIDA.zip opened successfully."
        )

        return zf

    except Exception as exc:

        fatal(
            "Unable to open MARIDA.zip.\n\n"
            f"{exc}"
        )


# ======================================================================
# ZIP MEMBER INVENTORY
# ======================================================================

def build_zip_member_set(
    zf: zipfile.ZipFile,
) -> set[str]:

    banner("5. CHECKING STEP 62 ZIP MEMBERS")

    members = {
        normalize_name(info.filename)
        for info in zf.infolist()
        if not info.is_dir()
    }

    print(
        f"ZIP file members: {len(members):,}"
    )

    pass_msg(
        "ZIP member inventory loaded."
    )

    return members


# ======================================================================
# VALIDATE TIFF MEMBERS
# ======================================================================

def validate_step62_members(
    rows: list[dict[str, str]],
    members: set[str],
) -> None:

    banner("6. VALIDATING REAL TIFF MEMBERS")

    missing_images = []
    missing_classification = []
    missing_confidence = []

    for row in rows:

        image = normalize_name(
            row["image_zip_member"]
        )

        classification = normalize_name(
            row["classification_mask_zip_member"]
        )

        confidence = normalize_name(
            row["confidence_mask_zip_member"]
        )

        if image not in members:

            missing_images.append(image)

        if classification not in members:

            missing_classification.append(
                classification
            )

        if confidence not in members:

            missing_confidence.append(
                confidence
            )

    print(
        f"Missing image TIFFs: "
        f"{len(missing_images):,}"
    )

    print(
        f"Missing classification masks: "
        f"{len(missing_classification):,}"
    )

    print(
        f"Missing confidence masks: "
        f"{len(missing_confidence):,}"
    )

    if missing_images:

        fatal(
            "Step 62 references image TIFFs that are "
            "not present inside MARIDA.zip.\n\n"
            f"Examples:\n{missing_images[:10]}"
        )

    if missing_classification:

        fatal(
            "Step 62 references classification masks "
            "that are not present inside MARIDA.zip.\n\n"
            f"Examples:\n{missing_classification[:10]}"
        )

    if missing_confidence:

        fatal(
            "Step 62 references confidence masks "
            "that are not present inside MARIDA.zip.\n\n"
            f"Examples:\n{missing_confidence[:10]}"
        )

    pass_msg(
        "All Step 62 TIFF references exist inside MARIDA.zip."
    )


# ======================================================================
# READ TIFF
# ======================================================================

def read_tiff_array(
    zf: zipfile.ZipFile,
    member: str,
):

    from rasterio.io import MemoryFile

    data = zf.read(member)

    if not data:

        raise RuntimeError(
            "TIFF member contains zero bytes."
        )

    with MemoryFile(data) as mem:

        with mem.open() as src:

            array = src.read()

            metadata = {
                "count": int(src.count),

                "width": int(src.width),

                "height": int(src.height),

                "dtype": (
                    str(src.dtypes[0])
                    if src.count > 0
                    else ""
                ),

                "crs": (
                    src.crs.to_string()
                    if src.crs is not None
                    else ""
                ),

                "transform": tuple(
                    float(v)
                    for v in src.transform
                ),

                "nodata": (
                    float(src.nodata)
                    if src.nodata is not None
                    else None
                ),
            }

            return array, metadata


# ======================================================================
# UNIQUE VALUES
# ======================================================================

def unique_values(array) -> list[Any]:

    import numpy as np

    values = np.unique(array)

    result = []

    for value in values:

        try:

            if np.isnan(value):

                continue

        except Exception:

            pass

        if hasattr(value, "item"):

            value = value.item()

        result.append(value)

    return result


# ======================================================================
# CLASSIFICATION VALUE AUDIT
# ======================================================================

def classify_classification_values(
    values: list[Any],
) -> dict:

    """
    Audit actual classification-mask values.

    No values are changed.

    Expected MARIDA classification values:

        0..15

    Values outside that range are reported as unexpected.
    """

    integer_values = []
    non_integer_values = []

    for value in values:

        try:

            numeric = float(value)

            if numeric.is_integer():

                integer_values.append(
                    int(numeric)
                )

            else:

                non_integer_values.append(
                    numeric
                )

        except Exception:

            non_integer_values.append(
                value
            )

    counts = Counter(
        integer_values
    )

    unexpected = sorted(
        value
        for value in counts
        if (
            value < MIN_CLASS_VALUE
            or
            value > MAX_CLASS_VALUE
        )
    )

    return {
        "unique_values": sorted(
            set(integer_values)
        ),

        "value_counts": dict(
            sorted(counts.items())
        ),

        "unexpected_values": unexpected,

        "non_integer_values": non_integer_values,
    }


# ======================================================================
# CONFIDENCE VALUE AUDIT
# ======================================================================

def audit_confidence_values(
    values: list[Any],
) -> dict:

    """
    Confidence values are NOT classification labels.

    Therefore this function reports their real observed values
    without incorrectly forcing them into the MARIDA 0..15 class
    range.
    """

    numeric_values = []
    non_numeric_values = []

    for value in values:

        try:

            numeric_values.append(
                float(value)
            )

        except Exception:

            non_numeric_values.append(
                value
            )

    result = {
        "unique_values": values,

        "numeric": bool(
            numeric_values
        ),

        "minimum": (
            min(numeric_values)
            if numeric_values
            else None
        ),

        "maximum": (
            max(numeric_values)
            if numeric_values
            else None
        ),

        "non_numeric_values":
            non_numeric_values,
    }

    return result


# ======================================================================
# PARSE EXISTING MAPPING VALUE
# ======================================================================

def parse_existing_mapping(
    row: dict[str, str],
    column: str | None,
) -> int | None:

    if column is None:

        return None

    value = row.get(
        column,
        "",
    )

    if value == "":

        return None

    try:

        number = int(
            float(value)
        )

    except Exception as exc:

        raise RuntimeError(
            f"Existing mapping column '{column}' "
            f"contains a non-numeric value: {value}"
        ) from exc

    if number not in (0, 1):

        raise RuntimeError(
            f"Existing mapping column '{column}' "
            f"contains value {number}. "
            f"Expected existing binary mapping 0/1."
        )

    return number


# ======================================================================
# SINGLE PATCH AUDIT
# ======================================================================

def audit_patch(
    row: dict[str, str],
    zf: zipfile.ZipFile,
    mapping_columns: dict[str, str | None],
) -> dict:

    image_name = row["image_name"]

    image_member = normalize_name(
        row["image_zip_member"]
    )

    classification_member = normalize_name(
        row["classification_mask_zip_member"]
    )

    confidence_member = normalize_name(
        row["confidence_mask_zip_member"]
    )

    result = {

        "image_name":
            image_name,

        "split":
            row["split"],

        "image_zip_member":
            image_member,

        "classification_mask_zip_member":
            classification_member,

        "confidence_mask_zip_member":
            confidence_member,

        "status":
            "PASS",

        "image_readable":
            False,

        "classification_readable":
            False,

        "confidence_readable":
            False,

        "image_width":
            None,

        "image_height":
            None,

        "image_bands":
            None,

        "image_dtype":
            None,

        "classification_width":
            None,

        "classification_height":
            None,

        "classification_bands":
            None,

        "classification_dtype":
            None,

        "confidence_width":
            None,

        "confidence_height":
            None,

        "confidence_bands":
            None,

        "confidence_dtype":
            None,

        "image_crs":
            None,

        "classification_crs":
            None,

        "confidence_crs":
            None,

        "dimension_match":
            False,

        "crs_match":
            None,

        "transform_match":
            None,

        "classification_unique_values":
            "",

        "classification_value_counts":
            "",

        "classification_unexpected_values":
            "",

        "confidence_unique_values":
            "",

        "confidence_min":
            None,

        "confidence_max":
            None,

        "class_2_dense_sargassum_pixels":
            0,

        "class_3_sparse_sargassum_pixels":
            0,

        "mapping_dense_sargassum":
            None,

        "mapping_sparse_sargassum":
            None,

        "mapping_dense_vs_pixels":
            "",

        "mapping_sparse_vs_pixels":
            "",

        "error":
            "",
    }

    try:

        # ==============================================================
        # IMAGE
        # ==============================================================

        image_array, image_meta = read_tiff_array(
            zf,
            image_member,
        )

        result["image_readable"] = True

        result["image_width"] = (
            image_meta["width"]
        )

        result["image_height"] = (
            image_meta["height"]
        )

        result["image_bands"] = (
            image_meta["count"]
        )

        result["image_dtype"] = (
            image_meta["dtype"]
        )

        result["image_crs"] = (
            image_meta["crs"]
        )

        image_transform = (
            image_meta["transform"]
        )

        # ==============================================================
        # CLASSIFICATION MASK
        # ==============================================================

        class_array, class_meta = read_tiff_array(
            zf,
            classification_member,
        )

        result[
            "classification_readable"
        ] = True

        result[
            "classification_width"
        ] = class_meta["width"]

        result[
            "classification_height"
        ] = class_meta["height"]

        result[
            "classification_bands"
        ] = class_meta["count"]

        result[
            "classification_dtype"
        ] = class_meta["dtype"]

        result[
            "classification_crs"
        ] = class_meta["crs"]

        class_transform = (
            class_meta["transform"]
        )

        # ==============================================================
        # CONFIDENCE MASK
        # ==============================================================

        confidence_array, confidence_meta = read_tiff_array(
            zf,
            confidence_member,
        )

        result[
            "confidence_readable"
        ] = True

        result[
            "confidence_width"
        ] = confidence_meta["width"]

        result[
            "confidence_height"
        ] = confidence_meta["height"]

        result[
            "confidence_bands"
        ] = confidence_meta["count"]

        result[
            "confidence_dtype"
        ] = confidence_meta["dtype"]

        result[
            "confidence_crs"
        ] = confidence_meta["crs"]

        confidence_transform = (
            confidence_meta["transform"]
        )

        # ==============================================================
        # DIMENSIONS
        # ==============================================================

        dimensions_ok = (
            image_meta["width"]
            == class_meta["width"]
            == confidence_meta["width"]
            and
            image_meta["height"]
            == class_meta["height"]
            == confidence_meta["height"]
        )

        result[
            "dimension_match"
        ] = dimensions_ok

        if not dimensions_ok:

            raise RuntimeError(
                "Image/classification/confidence "
                "dimensions do not match."
            )

        # ==============================================================
        # EXPECTED PATCH SIZE
        # ==============================================================

        if (
            image_meta["width"]
            != EXPECTED_WIDTH
            or
            image_meta["height"]
            != EXPECTED_HEIGHT
        ):

            raise RuntimeError(
                "Image dimensions are not 256 x 256.\n"
                f"Found: "
                f"{image_meta['width']} x "
                f"{image_meta['height']}"
            )

        if (
            class_meta["width"]
            != EXPECTED_WIDTH
            or
            class_meta["height"]
            != EXPECTED_HEIGHT
        ):

            raise RuntimeError(
                "Classification mask dimensions are not "
                "256 x 256.\n"
                f"Found: "
                f"{class_meta['width']} x "
                f"{class_meta['height']}"
            )

        if (
            confidence_meta["width"]
            != EXPECTED_WIDTH
            or
            confidence_meta["height"]
            != EXPECTED_HEIGHT
        ):

            raise RuntimeError(
                "Confidence mask dimensions are not "
                "256 x 256.\n"
                f"Found: "
                f"{confidence_meta['width']} x "
                f"{confidence_meta['height']}"
            )

        # ==============================================================
        # BAND COUNTS
        # ==============================================================

        if image_meta["count"] < MIN_IMAGE_BANDS:

            raise RuntimeError(
                "Image contains no readable raster bands."
            )

        if class_meta["count"] != 1:

            raise RuntimeError(
                "Classification mask is not single-band.\n"
                f"Found bands: "
                f"{class_meta['count']}"
            )

        if confidence_meta["count"] != 1:

            raise RuntimeError(
                "Confidence mask is not single-band.\n"
                f"Found bands: "
                f"{confidence_meta['count']}"
            )

        # ==============================================================
        # CRS
        # ==============================================================

        crs_values = [
            image_meta["crs"],
            class_meta["crs"],
            confidence_meta["crs"],
        ]

        if all(crs_values):

            crs_match = (
                image_meta["crs"]
                ==
                class_meta["crs"]
                ==
                confidence_meta["crs"]
            )

            result["crs_match"] = crs_match

            if not crs_match:

                raise RuntimeError(
                    "Image/classification/confidence CRS mismatch."
                )

        else:

            result["crs_match"] = None

        # ==============================================================
        # TRANSFORM
        # ==============================================================

        transform_match = (
            image_transform
            ==
            class_transform
            ==
            confidence_transform
        )

        result[
            "transform_match"
        ] = transform_match

        if not transform_match:

            raise RuntimeError(
                "Image/classification/confidence "
                "transform mismatch."
            )

        # ==============================================================
        # CLASSIFICATION VALUES
        # ==============================================================

        class_values = unique_values(
            class_array
        )

        class_info = classify_classification_values(
            class_values
        )

        result[
            "classification_unique_values"
        ] = json.dumps(
            class_info["unique_values"]
        )

        result[
            "classification_value_counts"
        ] = json.dumps(
            class_info["value_counts"]
        )

        result[
            "classification_unexpected_values"
        ] = json.dumps(
            class_info["unexpected_values"]
        )

        if class_info["non_integer_values"]:

            raise RuntimeError(
                "Classification mask contains "
                "non-integer pixel values."
            )

        if class_info["unexpected_values"]:

            raise RuntimeError(
                "Classification mask contains values "
                "outside MARIDA class range 0..15.\n"
                f"Values: "
                f"{class_info['unexpected_values']}"
            )

        # ==============================================================
        # ACTUAL CLASS-2 / CLASS-3 PIXELS
        # ==============================================================

        import numpy as np

        class_band = class_array[0]

        dense_pixels = int(
            np.count_nonzero(
                class_band == 2
            )
        )

        sparse_pixels = int(
            np.count_nonzero(
                class_band == 3
            )
        )

        result[
            "class_2_dense_sargassum_pixels"
        ] = dense_pixels

        result[
            "class_3_sparse_sargassum_pixels"
        ] = sparse_pixels

        # ==============================================================
        # CONFIDENCE VALUES
        # ==============================================================

        confidence_values = unique_values(
            confidence_array
        )

        confidence_info = audit_confidence_values(
            confidence_values
        )

        result[
            "confidence_unique_values"
        ] = json.dumps(
            confidence_info["unique_values"]
        )

        result[
            "confidence_min"
        ] = confidence_info["minimum"]

        result[
            "confidence_max"
        ] = confidence_info["maximum"]

        # ==============================================================
        # EXISTING STEP-62 MAPPING
        # ==============================================================

        dense_mapping = parse_existing_mapping(
            row,
            mapping_columns["dense"],
        )

        sparse_mapping = parse_existing_mapping(
            row,
            mapping_columns["sparse"],
        )

        result[
            "mapping_dense_sargassum"
        ] = dense_mapping

        result[
            "mapping_sparse_sargassum"
        ] = sparse_mapping

        # ==============================================================
        # MAPPING VS PIXEL OBSERVATION
        #
        # IMPORTANT:
        #
        # This does NOT create a label.
        #
        # It only compares existing mapping information with
        # existing real mask pixels.
        # ==============================================================

        dense_present = (
            dense_pixels > 0
        )

        sparse_present = (
            sparse_pixels > 0
        )

        if dense_mapping is None:

            result[
                "mapping_dense_vs_pixels"
            ] = "MAPPING_NOT_AVAILABLE"

        elif (
            dense_mapping == 1
            and dense_present
        ):

            result[
                "mapping_dense_vs_pixels"
            ] = "CONSISTENT_PRESENT"

        elif (
            dense_mapping == 1
            and not dense_present
        ):

            result[
                "mapping_dense_vs_pixels"
            ] = (
                "MAPPING_PRESENT_PIXEL_CLASS_ABSENT"
            )

        elif (
            dense_mapping == 0
            and dense_present
        ):

            result[
                "mapping_dense_vs_pixels"
            ] = (
                "PIXEL_PRESENT_MAPPING_ABSENT"
            )

        else:

            result[
                "mapping_dense_vs_pixels"
            ] = (
                "NO_CLASS_2_PIXEL_OBSERVED"
            )

        if sparse_mapping is None:

            result[
                "mapping_sparse_vs_pixels"
            ] = "MAPPING_NOT_AVAILABLE"

        elif (
            sparse_mapping == 1
            and sparse_present
        ):

            result[
                "mapping_sparse_vs_pixels"
            ] = "CONSISTENT_PRESENT"

        elif (
            sparse_mapping == 1
            and not sparse_present
        ):

            result[
                "mapping_sparse_vs_pixels"
            ] = (
                "MAPPING_PRESENT_PIXEL_CLASS_ABSENT"
            )

        elif (
            sparse_mapping == 0
            and sparse_present
        ):

            result[
                "mapping_sparse_vs_pixels"
            ] = (
                "PIXEL_PRESENT_MAPPING_ABSENT"
            )

        else:

            result[
                "mapping_sparse_vs_pixels"
            ] = (
                "NO_CLASS_3_PIXEL_OBSERVED"
            )

        return result

    except Exception as exc:

        result["status"] = "FAIL"

        result["error"] = str(exc)

        return result


# ======================================================================
# AUDIT ALL PATCHES
# ======================================================================

def audit_all_patches(
    rows: list[dict[str, str]],
    zf: zipfile.ZipFile,
    mapping_columns: dict[str, str | None],
) -> list[dict]:

    banner(
        "7. AUDITING ALL 1381 REAL MARIDA PATCHES"
    )

    results = []

    total = len(rows)

    for index, row in enumerate(
        rows,
        start=1,
    ):

        result = audit_patch(
            row,
            zf,
            mapping_columns,
        )

        results.append(result)

        if result["status"] != "PASS":

            print()
            print(
                f"FAIL PATCH {index}/{total}: "
                f"{row['image_name']}"
            )

            print(
                f"  Error: {result['error']}"
            )

        elif index % 100 == 0:

            print(
                f"Processed: "
                f"{index:,}/{total:,}"
            )

    print()

    passed = sum(
        r["status"] == "PASS"
        for r in results
    )

    failed = (
        len(results) - passed
    )

    print(
        f"Successful patch audits: "
        f"{passed:,}"
    )

    print(
        f"Failed patch audits: "
        f"{failed:,}"
    )

    if failed:

        warn_msg(
            "Some real TIFF content could not be audited."
        )

        print(
            "No synthetic repair was performed."
        )

    else:

        pass_msg(
            "All real MARIDA patches were "
            "successfully content-audited."
        )

    return results


# ======================================================================
# SUMMARY
# ======================================================================

def build_summary(
    results: list[dict],
) -> dict:

    banner(
        "8. BUILDING STEP 63 SUMMARY"
    )

    total = len(results)

    successful = sum(
        r["status"] == "PASS"
        for r in results
    )

    failed = (
        total - successful
    )

    readable_images = sum(
        r["image_readable"]
        for r in results
    )

    readable_classification = sum(
        r["classification_readable"]
        for r in results
    )

    readable_confidence = sum(
        r["confidence_readable"]
        for r in results
    )

    dimension_matches = sum(
        r["dimension_match"]
        for r in results
    )

    dense_pixels = sum(
        r[
            "class_2_dense_sargassum_pixels"
        ]
        for r in results
    )

    sparse_pixels = sum(
        r[
            "class_3_sparse_sargassum_pixels"
        ]
        for r in results
    )

    dense_mapping_positive = sum(
        r[
            "mapping_dense_sargassum"
        ] == 1
        for r in results
    )

    sparse_mapping_positive = sum(
        r[
            "mapping_sparse_sargassum"
        ] == 1
        for r in results
    )

    summary = {

        "total_patches":
            total,

        "successful_patch_audits":
            successful,

        "failed_patch_audits":
            failed,

        "readable_images":
            readable_images,

        "readable_classification_masks":
            readable_classification,

        "readable_confidence_masks":
            readable_confidence,

        "dimension_matches":
            dimension_matches,

        "total_dense_sargassum_pixels_observed":
            dense_pixels,

        "total_sparse_sargassum_pixels_observed":
            sparse_pixels,

        "mapping_dense_sargassum_positive_patches":
            dense_mapping_positive,

        "mapping_sparse_sargassum_positive_patches":
            sparse_mapping_positive,
    }

    print(
        f"Total patches:                         "
        f"{total:,}"
    )

    print(
        f"Successful audits:                     "
        f"{successful:,}"
    )

    print(
        f"Failed audits:                         "
        f"{failed:,}"
    )

    print(
        f"Readable images:                       "
        f"{readable_images:,}"
    )

    print(
        f"Readable classification masks:         "
        f"{readable_classification:,}"
    )

    print(
        f"Readable confidence masks:             "
        f"{readable_confidence:,}"
    )

    print(
        f"Dimension matches:                     "
        f"{dimension_matches:,}"
    )

    print(
        f"Dense Sargassum pixels observed:       "
        f"{dense_pixels:,}"
    )

    print(
        f"Sparse Sargassum pixels observed:      "
        f"{sparse_pixels:,}"
    )

    print(
        f"Existing dense mapping positives:      "
        f"{dense_mapping_positive:,}"
    )

    print(
        f"Existing sparse mapping positives:     "
        f"{sparse_mapping_positive:,}"
    )

    return summary


# ======================================================================
# WRITE CSV
# ======================================================================

def write_csv(
    results: list[dict],
) -> None:

    banner(
        "9. WRITING STEP 63 PATCH AUDIT CSV"
    )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    if not results:

        fatal(
            "No Step 63 audit results were generated."
        )

    fieldnames = list(
        results[0].keys()
    )

    with open(
        AUDIT_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(results)

    pass_msg(
        "Step 63 patch audit CSV written:"
    )

    print(
        AUDIT_CSV
    )


# ======================================================================
# WRITE JSON
# ======================================================================

def write_json(
    summary: dict,
    results: list[dict],
    mapping_columns: dict[str, str | None],
) -> None:

    banner(
        "10. WRITING STEP 63 AUDIT JSON"
    )

    audit = {

        "step":
            63,

        "title":
            "MARIDA REAL PATCH CONTENT AUDIT",

        "scientific_safety_mode":
            True,

        "source_zip":
            os.path.abspath(
                MARIDA_ZIP
            ),

        "step62_index":
            os.path.abspath(
                STEP62_INDEX
            ),

        "expected_patch_count":
            EXPECTED_PATCHES,

        "expected_patch_dimensions": {

            "width":
                EXPECTED_WIDTH,

            "height":
                EXPECTED_HEIGHT,
        },

        "mapping_columns_detected":
            mapping_columns,

        "summary":
            summary,

        "class_information": {

            "class_2":
                "Dense Sargassum",

            "class_3":
                "Sparse Sargassum",
        },

        "scientific_note": (
            "Absence of class 2 or class 3 pixels "
            "is not converted into a verified "
            "real-world negative observation."
        ),

        "confidence_note": (
            "Confidence-mask values are reported as "
            "observed values and are not forced into "
            "the MARIDA classification 0..15 range."
        ),

        "step62_compatibility_note": (
            "Step 63 does not require a class_0 column. "
            "Existing Step 62 mapping columns are detected "
            "from the actual CSV header."
        ),

        "safety_rules": [

            "NO NEW LABELS",

            "NO LABEL MODIFICATION",

            "NO NEGATIVE LABEL CREATION",

            "NO SYNTHETIC VALUES",

            "NO IMPUTATION",

            "NO INTERPOLATION",

            "NO SPATIAL AVERAGING",

            "NO TEMPORAL INTERPOLATION",

            "NO SPLIT MODIFICATION",

            "NO ML TRAINING",
        ],

        "outputs": {

            "csv":
                os.path.abspath(
                    AUDIT_CSV
                ),

            "json":
                os.path.abspath(
                    AUDIT_JSON
                ),
        },

        "patch_results":
            results,
    }

    with open(
        AUDIT_JSON,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            audit,
            f,
            indent=2,
        )

    pass_msg(
        "Step 63 audit JSON written:"
    )

    print(
        AUDIT_JSON
    )


# ======================================================================
# FINAL VALIDATION
# ======================================================================

def final_validation(
    results: list[dict],
) -> None:

    banner(
        "11. FINAL STEP 63 VALIDATION"
    )

    total = len(results)

    readable_images = sum(
        r["image_readable"]
        for r in results
    )

    readable_classification = sum(
        r["classification_readable"]
        for r in results
    )

    readable_confidence = sum(
        r["confidence_readable"]
        for r in results
    )

    dimension_matches = sum(
        r["dimension_match"]
        for r in results
    )

    successful = sum(
        r["status"] == "PASS"
        for r in results
    )

    print(
        f"PASS: total patches = "
        f"{total:,}"
    )

    print(
        f"PASS: readable images = "
        f"{readable_images:,}"
    )

    print(
        f"PASS: readable classification masks = "
        f"{readable_classification:,}"
    )

    print(
        f"PASS: readable confidence masks = "
        f"{readable_confidence:,}"
    )

    print(
        f"PASS: dimension matches = "
        f"{dimension_matches:,}"
    )

    print(
        f"PASS: successful complete audits = "
        f"{successful:,}"
    )

    # --------------------------------------------------------------
    # HARD VALIDATION
    # --------------------------------------------------------------

    if total != EXPECTED_PATCHES:

        fatal(
            "Step 63 result count is incorrect.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found:    {total:,}"
        )

    if readable_images != EXPECTED_PATCHES:

        fatal(
            "Not all real image TIFFs were readable.\n\n"
            f"Readable: {readable_images:,}\n"
            f"Expected: {EXPECTED_PATCHES:,}"
        )

    if readable_classification != EXPECTED_PATCHES:

        fatal(
            "Not all real classification masks "
            "were readable.\n\n"
            f"Readable: {readable_classification:,}\n"
            f"Expected: {EXPECTED_PATCHES:,}"
        )

    if readable_confidence != EXPECTED_PATCHES:

        fatal(
            "Not all real confidence masks "
            "were readable.\n\n"
            f"Readable: {readable_confidence:,}\n"
            f"Expected: {EXPECTED_PATCHES:,}"
        )

    if dimension_matches != EXPECTED_PATCHES:

        fatal(
            "Not all real image/mask dimensions matched.\n\n"
            f"Matched: {dimension_matches:,}\n"
            f"Expected: {EXPECTED_PATCHES:,}"
        )

    if successful != EXPECTED_PATCHES:

        fatal(
            "Step 63 found one or more real TIFF content "
            "validation failures.\n\n"
            f"Successful: {successful:,}\n"
            f"Expected:   {EXPECTED_PATCHES:,}\n\n"
            "No synthetic repair was performed.\n"
            "No values were invented."
        )

    print()

    pass_msg(
        "All Step 63 structural and content "
        "validations passed."
    )

    print()
    print("NO labels were created.")
    print("NO labels were modified.")
    print("NO negative labels were created.")
    print("NO synthetic values were created.")
    print("NO interpolation was performed.")
    print("NO imputation was performed.")
    print("NO spatial averaging was performed.")
    print("NO temporal interpolation was performed.")
    print("NO splits were modified.")
    print("NO ML training was performed.")


# ======================================================================
# MAIN
# ======================================================================

def main() -> None:

    banner(
        "SARGAWATCH STEP 63"
    )

    print(
        "MARIDA REAL PATCH CONTENT AUDIT"
    )

    print_safety_mode()

    # --------------------------------------------------------------
    # 1
    # --------------------------------------------------------------

    import_rasterio()

    # --------------------------------------------------------------
    # 2
    # --------------------------------------------------------------

    rows, fieldnames = load_step62_index()

    # --------------------------------------------------------------
    # 3
    # --------------------------------------------------------------

    mapping_columns = identify_mapping_columns(
        fieldnames
    )

    # --------------------------------------------------------------
    # 4
    # --------------------------------------------------------------

    zf = open_marida_zip()

    try:

        # ----------------------------------------------------------
        # 5
        # ----------------------------------------------------------

        members = build_zip_member_set(
            zf
        )

        # ----------------------------------------------------------
        # 6
        # ----------------------------------------------------------

        validate_step62_members(
            rows,
            members,
        )

        # ----------------------------------------------------------
        # 7
        # ----------------------------------------------------------

        results = audit_all_patches(
            rows,
            zf,
            mapping_columns,
        )

        # ----------------------------------------------------------
        # 8
        # ----------------------------------------------------------

        summary = build_summary(
            results
        )

        # ----------------------------------------------------------
        # 9
        # ----------------------------------------------------------

        write_csv(
            results
        )

        # ----------------------------------------------------------
        # 10
        # ----------------------------------------------------------

        write_json(
            summary,
            results,
            mapping_columns,
        )

        # ----------------------------------------------------------
        # 11
        # ----------------------------------------------------------

        final_validation(
            results
        )

        # ----------------------------------------------------------
        # FINAL
        # ----------------------------------------------------------

        banner(
            "STEP 63 COMPLETED SUCCESSFULLY"
        )

        print()
        print(
            "MARIDA REAL PATCH CONTENT AUDIT READY"
        )

        print()
        print(
            f"Real patches audited: "
            f"{len(results):,}"
        )

        print()
        print(
            "OUTPUT FILES:"
        )

        print(
            AUDIT_CSV
        )

        print(
            AUDIT_JSON
        )

        print()
        print(
            "Step 62 source index was not modified."
        )

        print(
            "MARIDA.zip was not modified."
        )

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
            "No ML training was performed."
        )

    finally:

        zf.close()


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    main()