
"""
==============================================================================
SARGAWATCH STEP 62
==============================================================================

MARIDA REAL ML PATCH INDEX

PURPOSE
-------
Build a read-only ML patch index from the verified MARIDA dataset.

STEP 61 STATUS
--------------
Step 61 verified:

    Real image patches              = 1381
    Real classification masks       = 1381
    Real confidence masks           = 1381
    Real labels_mapping entries     = 1381
    Train patches                   = 694
    Validation patches              = 328
    Test patches                    = 359

STEP 62 PURPOSE
---------------
Create one authoritative index connecting:

    image
       |
       +---- classification mask
       |
       +---- confidence mask
       |
       +---- labels_mapping entry
       |
       +---- train / validation / test split
       |
       +---- real Sargassum pixel statistics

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
Absence of Sargassum pixels in a MARIDA mask is NOT treated as a
verified real-world Sargassum-negative observation.

Sargassum classes:

    Class 2 = Dense Sargassum
    Class 3 = Sparse Sargassum

The original MARIDA files remain untouched.

OUTPUT
------
datasets/satellite_sargassum/step62_ml_index/

    step62_marida_ml_patch_index.csv
    step62_marida_ml_patch_index.json
    step62_marida_mapping_parser_debug.txt
"""

from __future__ import annotations

import ast
import csv
import json
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import PurePosixPath

import numpy as np


# =============================================================================
# CONFIGURATION
# =============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MARIDA_ZIP = os.path.join(
    BASE_DIR,
    "datasets",
    "satellite_sargassum",
    "downloads",
    "MARIDA.zip",
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "satellite_sargassum",
    "step62_ml_index",
)

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "step62_marida_ml_patch_index.csv",
)

OUTPUT_JSON = os.path.join(
    OUTPUT_DIR,
    "step62_marida_ml_patch_index.json",
)

DEBUG_MAPPING_FILE = os.path.join(
    OUTPUT_DIR,
    "step62_marida_mapping_parser_debug.txt",
)


# =============================================================================
# MARIDA CLASSES
# =============================================================================

DENSE_SARGASSUM_CLASS = 2
SPARSE_SARGASSUM_CLASS = 3


# =============================================================================
# EXPECTED STEP 61 COUNTS
# =============================================================================

EXPECTED_TOTAL = 1381

EXPECTED_TRAIN = 694
EXPECTED_VALIDATION = 328
EXPECTED_TEST = 359

EXPECTED_DENSE_PIXELS = 2797
EXPECTED_SPARSE_PIXELS = 2357
EXPECTED_TOTAL_SARGASSUM_PIXELS = 5154

EXPECTED_SARGASSUM_PATCHES = {
    "train": 61,
    "validation": 27,
    "test": 26,
}


# =============================================================================
# TERMINAL HELPERS
# =============================================================================

WIDTH = 78


def banner(title: str) -> None:
    print()
    print("=" * WIDTH)
    print(title)
    print("=" * WIDTH)


def section(number: int, title: str) -> None:
    print()
    print("=" * WIDTH)
    print(f"{number}. {title}")
    print("=" * WIDTH)


def pass_line(message: str) -> None:
    print(f"PASS: {message}")


def warning_line(message: str) -> None:
    print(f"WARNING: {message}")


def fail(message: str) -> None:
    print()
    print("=" * WIDTH)
    print("FATAL ERROR")
    print("=" * WIDTH)
    print(message)
    print()
    sys.exit(1)


# =============================================================================
# TEXT / NAME NORMALIZATION
# =============================================================================

def clean_text(value: str) -> str:
    value = str(value).strip()
    value = value.replace("\\", "/")
    value = re.sub(r"/+", "/", value)
    return value


def basename_without_extension(value: str) -> str:
    value = clean_text(value)

    name = PurePosixPath(value).name

    if "." in name:
        name = name.rsplit(".", 1)[0]

    return name.strip()


def canonical_patch_name(value: str) -> str:
    """
    Convert all known MARIDA patch naming variants into one identifier.

    Examples:

        S2_1-12-19_48MYU_0.tif
        1-12-19_48MYU_0
        ./S2_1-12-19_48MYU_0

    become:

        1-12-19_48myu_0
    """

    name = basename_without_extension(value)

    # Remove common Sentinel-2 image prefix.
    if name.lower().startswith("s2_"):
        name = name[3:]

    # Remove common mask prefixes if encountered.
    prefixes = (
        "classification_",
        "confidence_",
        "mask_",
    )

    lower_name = name.lower()

    for prefix in prefixes:
        if lower_name.startswith(prefix):
            name = name[len(prefix):]
            lower_name = name.lower()

    return name.strip().lower()


# =============================================================================
# ZIP MEMBER CLASSIFICATION
# =============================================================================

def classify_zip_member(member: str) -> str:
    normalized = clean_text(member)
    lower = normalized.lower()
    basename = PurePosixPath(normalized).name.lower()

    if basename == "labels_mapping.txt":
        return "labels_mapping"

    if lower.endswith("splits/train_x.txt"):
        return "train_split"

    if lower.endswith("splits/val_x.txt"):
        return "validation_split"

    if lower.endswith("splits/test_x.txt"):
        return "test_split"

    if "classification" in lower and lower.endswith(".tif"):
        return "classification_mask"

    if "confidence" in lower and lower.endswith(".tif"):
        return "confidence_mask"

    # IMPORTANT:
    # Only TIFF files which are not classification/confidence masks
    # are considered image patches.
    if lower.endswith(".tif"):
        return "image"

    return "other"


# =============================================================================
# SPLIT READER
# =============================================================================

def parse_split_file(text: str) -> list[str]:
    entries = []

    for raw_line in text.splitlines():

        line = raw_line.strip()

        if not line:
            continue

        if line.startswith("#"):
            continue

        parts = line.split()

        for part in parts:

            part = part.strip()

            if part:
                entries.append(part)

    return entries


# =============================================================================
# MAPPING PARSER
# =============================================================================

def normalize_mapping_vector(values) -> list[int] | None:
    """
    Validate a candidate 15-value MARIDA mapping vector.

    NO VALUES ARE CREATED.

    We only accept an existing vector when:
        - exactly 15 values exist
        - every value is 0 or 1
    """

    try:
        vector = [int(x) for x in values]
    except Exception:
        return None

    if len(vector) != 15:
        return None

    if any(value not in (0, 1) for value in vector):
        return None

    return vector


def extract_patch_name_from_mapping_line(
    line: str,
    vector_match: re.Match,
) -> str:
    """
    Extract the text before the vector.

    Supports formats such as:

        patch_name [0 1 0 ...]
        patch_name [0,1,0,...]
        patch_name (0,1,0,...)
        patch_name 0 1 0 ...

    """

    prefix = line[:vector_match.start()].strip()

    # Remove common separators.
    prefix = prefix.rstrip(":=,\t ")

    # Remove surrounding quotes.
    prefix = prefix.strip("\"'")

    return prefix.strip()


def parse_mapping_file(
    text: str,
) -> tuple[dict[str, list[int]], dict]:
    """
    Robust MARIDA labels_mapping parser.

    The previous implementation assumed that the mapping file always
    contained a literal '[' before the vector.

    MARIDA distributions can use different textual representations.

    This parser therefore:

        1. Tries Python-style list/tuple literals.
        2. Tries bracketed vectors.
        3. Tries parenthesized vectors.
        4. Tries a trailing sequence of 15 binary values.
        5. Never invents values.
        6. Never modifies an existing value.

    Returns:

        mapping
        parser_audit
    """

    mapping: dict[str, list[int]] = {}

    total_lines = 0
    blank_lines = 0
    comment_lines = 0
    parsed_lines = 0
    rejected_lines = 0
    duplicate_keys = []

    examples = []

    for line_number, raw_line in enumerate(
        text.splitlines(),
        start=1,
    ):

        total_lines += 1

        line = raw_line.strip()

        if not line:
            blank_lines += 1
            continue

        if line.startswith("#"):
            comment_lines += 1
            continue

        parsed = False
        key = None
        vector = None

        # ---------------------------------------------------------------------
        # METHOD 1
        # Python literal list/tuple.
        #
        # Example:
        #
        # patch_name [0, 1, 0, ...]
        # ---------------------------------------------------------------------

        literal_candidates = re.findall(
            r"(\[[^\]]*\]|\([^)]*\))",
            line,
        )

        for candidate in literal_candidates:

            try:
                parsed_value = ast.literal_eval(candidate)
            except Exception:
                continue

            if not isinstance(parsed_value, (list, tuple)):
                continue

            candidate_vector = normalize_mapping_vector(
                parsed_value
            )

            if candidate_vector is None:
                continue

            match = re.search(
                re.escape(candidate),
                line,
            )

            if match is None:
                continue

            candidate_key = extract_patch_name_from_mapping_line(
                line,
                match,
            )

            candidate_key = canonical_patch_name(
                candidate_key
            )

            if candidate_key:
                key = candidate_key
                vector = candidate_vector
                parsed = True
                break

        # ---------------------------------------------------------------------
        # METHOD 2
        # Bracketed 15 binary values.
        #
        # Handles spaces, commas and tabs.
        # ---------------------------------------------------------------------

        if not parsed:

            bracket_match = re.search(
                r"[\[\{]\s*"
                r"([01](?:\s*[,;\s]\s*[01]){14})"
                r"\s*[\]\}]",
                line,
            )

            if bracket_match:

                values = re.findall(
                    r"[01]",
                    bracket_match.group(1),
                )

                candidate_vector = normalize_mapping_vector(
                    values
                )

                if candidate_vector is not None:

                    candidate_key = canonical_patch_name(
                        line[:bracket_match.start()]
                    )

                    if candidate_key:
                        key = candidate_key
                        vector = candidate_vector
                        parsed = True

        # ---------------------------------------------------------------------
        # METHOD 3
        # Trailing 15 binary tokens.
        #
        # Example:
        #
        # patch_name 0 1 0 0 ... 1
        # ---------------------------------------------------------------------

        if not parsed:

            tokens = line.replace(",", " ").split()

            if len(tokens) >= 16:

                last_15 = tokens[-15:]

                candidate_vector = normalize_mapping_vector(
                    last_15
                )

                if candidate_vector is not None:

                    patch_tokens = tokens[:-15]

                    candidate_key = canonical_patch_name(
                        " ".join(patch_tokens)
                    )

                    if candidate_key:

                        key = candidate_key
                        vector = candidate_vector
                        parsed = True

        # ---------------------------------------------------------------------
        # STORE ONLY VERIFIED EXISTING RECORD
        # ---------------------------------------------------------------------

        if parsed and key and vector is not None:

            if key in mapping:
                duplicate_keys.append(
                    {
                        "line": line_number,
                        "patch": key,
                    }
                )

            mapping[key] = vector
            parsed_lines += 1

            if len(examples) < 5:
                examples.append(
                    {
                        "line": line_number,
                        "patch": key,
                        "vector": vector,
                        "raw": raw_line,
                    }
                )

        else:
            rejected_lines += 1

            if len(examples) < 5:
                examples.append(
                    {
                        "line": line_number,
                        "unparsed": True,
                        "raw": raw_line,
                    }
                )

    parser_audit = {
        "total_lines": total_lines,
        "blank_lines": blank_lines,
        "comment_lines": comment_lines,
        "parsed_lines": parsed_lines,
        "rejected_lines": rejected_lines,
        "unique_mapping_entries": len(mapping),
        "duplicate_keys": len(duplicate_keys),
        "duplicate_examples": duplicate_keys[:20],
        "parser_examples": examples,
    }

    return mapping, parser_audit


# =============================================================================
# ZIP MEMBER INDEX
# =============================================================================

def build_member_index(
    members: list[str],
    member_type: str,
) -> tuple[dict[str, str], Counter]:

    index: dict[str, str] = {}
    duplicates: Counter = Counter()

    for member in members:

        if classify_zip_member(member) != member_type:
            continue

        key = canonical_patch_name(member)

        if not key:
            continue

        if key in index:
            duplicates[key] += 1
        else:
            index[key] = member

    return index, duplicates


# =============================================================================
# TIFF MASK READER
# =============================================================================

def read_tiff_mask_from_zip(
    zf: zipfile.ZipFile,
    member: str,
) -> tuple[np.ndarray, dict]:

    try:
        import rasterio
    except ImportError:
        fail(
            "rasterio is required for Step 62.\n"
            "Install rasterio inside the sargawatch environment."
        )

    with zf.open(member) as source:
        raw = source.read()

    with rasterio.MemoryFile(raw) as memfile:

        with memfile.open() as dataset:

            array = dataset.read(1)

            metadata = {
                "shape": tuple(array.shape),
                "dtype": str(array.dtype),
                "crs": str(dataset.crs)
                if dataset.crs
                else None,
                "transform": tuple(dataset.transform),
                "width": int(dataset.width),
                "height": int(dataset.height),
                "count": int(dataset.count),
            }

    return array, metadata


# =============================================================================
# MASK STATISTICS
# =============================================================================

def calculate_mask_statistics(
    mask: np.ndarray,
) -> dict:

    if mask.ndim != 2:
        raise ValueError(
            f"Expected 2-D classification mask, got {mask.shape}"
        )

    rounded = np.rint(mask)

    if not np.allclose(mask, rounded):
        raise ValueError(
            "Classification mask contains non-integer pixel values."
        )

    mask_int = rounded.astype(np.int16)

    unique_values = np.unique(mask_int)

    unexpected = [
        int(value)
        for value in unique_values
        if value < 0 or value > 15
    ]

    if unexpected:
        raise ValueError(
            f"Unexpected MARIDA mask class IDs: {unexpected}"
        )

    dense_pixels = int(
        np.count_nonzero(
            mask_int == DENSE_SARGASSUM_CLASS
        )
    )

    sparse_pixels = int(
        np.count_nonzero(
            mask_int == SPARSE_SARGASSUM_CLASS
        )
    )

    total_sargassum = dense_pixels + sparse_pixels

    total_pixels = int(mask_int.size)

    non_background_pixels = int(
        np.count_nonzero(mask_int != 0)
    )

    percentage_all = (
        total_sargassum / total_pixels * 100.0
        if total_pixels
        else 0.0
    )

    percentage_non_background = (
        total_sargassum / non_background_pixels * 100.0
        if non_background_pixels
        else 0.0
    )

    return {
        "total_mask_pixels": total_pixels,
        "non_background_pixels": non_background_pixels,
        "dense_sargassum_pixels": dense_pixels,
        "sparse_sargassum_pixels": sparse_pixels,
        "total_sargassum_pixels": total_sargassum,
        "has_observed_sargassum": bool(
            total_sargassum > 0
        ),
        "sargassum_percentage_of_all_pixels": round(
            percentage_all,
            8,
        ),
        "sargassum_percentage_of_non_background": round(
            percentage_non_background,
            8,
        ),
        "mask_unique_class_ids": [
            int(x)
            for x in unique_values.tolist()
        ],
    }


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    banner("SARGAWATCH STEP 62")

    print("MARIDA REAL ML PATCH INDEX")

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
    print(
        "Absence of Sargassum annotation is NOT treated"
    )
    print(
        "as a verified real-world Sargassum-negative observation."
    )

    print()

    print("Sargassum classes:")
    print("  Class 2 = Dense Sargassum")
    print("  Class 3 = Sparse Sargassum")

    # =========================================================================
    # 1. CHECK ZIP
    # =========================================================================

    section(1, "CHECKING MARIDA ZIP")

    if not os.path.isfile(MARIDA_ZIP):

        fail(
            "MARIDA.zip was not found:\n"
            f"{MARIDA_ZIP}"
        )

    pass_line("MARIDA.zip found.")

    print()
    print("Path:")
    print(MARIDA_ZIP)

    print()
    print("ZIP size:")
    print(
        f"{os.path.getsize(MARIDA_ZIP):,} bytes"
    )

    # =========================================================================
    # 2. OPEN ZIP
    # =========================================================================

    section(2, "OPENING MARIDA ZIP")

    try:
        zf = zipfile.ZipFile(
            MARIDA_ZIP,
            "r",
        )
    except Exception as exc:

        fail(
            f"Unable to open MARIDA.zip:\n{exc}"
        )

    pass_line("ZIP opened successfully.")

    try:

        # =====================================================================
        # 3. CRC
        # =====================================================================

        section(
            3,
            "VALIDATING MARIDA ZIP CRC",
        )

        bad_file = zf.testzip()

        if bad_file is not None:

            fail(
                "ZIP CRC test failed for:\n"
                f"{bad_file}"
            )

        pass_line(
            "ZIP CRC test completed successfully."
        )

        # =====================================================================
        # 4. INVENTORY
        # =====================================================================

        section(
            4,
            "BUILDING MARIDA ZIP INVENTORY",
        )

        members = zf.namelist()

        image_members = [
            x
            for x in members
            if classify_zip_member(x) == "image"
        ]

        mask_members = [
            x
            for x in members
            if classify_zip_member(x)
            == "classification_mask"
        ]

        confidence_members = [
            x
            for x in members
            if classify_zip_member(x)
            == "confidence_mask"
        ]

        mapping_members = [
            x
            for x in members
            if classify_zip_member(x)
            == "labels_mapping"
        ]

        train_members = [
            x
            for x in members
            if classify_zip_member(x)
            == "train_split"
        ]

        validation_members = [
            x
            for x in members
            if classify_zip_member(x)
            == "validation_split"
        ]

        test_members = [
            x
            for x in members
            if classify_zip_member(x)
            == "test_split"
        ]

        print(
            f"Total ZIP members: {len(members)}"
        )

        print(
            f"Image patches: {len(image_members)}"
        )

        print(
            f"Classification masks: {len(mask_members)}"
        )

        print(
            f"Confidence masks: {len(confidence_members)}"
        )

        print(
            f"Mapping files: {len(mapping_members)}"
        )

        print(
            f"Train split files: {len(train_members)}"
        )

        print(
            f"Validation split files: {len(validation_members)}"
        )

        print(
            f"Test split files: {len(test_members)}"
        )

        if len(image_members) != EXPECTED_TOTAL:

            fail(
                "Unexpected number of image patches.\n"
                f"Expected: {EXPECTED_TOTAL}\n"
                f"Found:    {len(image_members)}"
            )

        if len(mask_members) != EXPECTED_TOTAL:

            fail(
                "Unexpected number of classification masks.\n"
                f"Expected: {EXPECTED_TOTAL}\n"
                f"Found:    {len(mask_members)}"
            )

        if len(confidence_members) != EXPECTED_TOTAL:

            fail(
                "Unexpected number of confidence masks.\n"
                f"Expected: {EXPECTED_TOTAL}\n"
                f"Found:    {len(confidence_members)}"
            )

        pass_line(
            "MARIDA image/mask inventory counts are correct."
        )

        # =====================================================================
        # 5. REQUIRED FILES
        # =====================================================================

        section(
            5,
            "CHECKING REQUIRED MARIDA FILES",
        )

        if len(mapping_members) != 1:

            fail(
                "Expected exactly one labels_mapping.txt.\n"
                f"Found: {len(mapping_members)}"
            )

        if len(train_members) != 1:

            fail(
                "Expected exactly one splits/train_X.txt.\n"
                f"Found: {len(train_members)}"
            )

        if len(validation_members) != 1:

            fail(
                "Expected exactly one splits/val_X.txt.\n"
                f"Found: {len(validation_members)}"
            )

        if len(test_members) != 1:

            fail(
                "Expected exactly one splits/test_X.txt.\n"
                f"Found: {len(test_members)}"
            )

        pass_line(
            "labels_mapping.txt found."
        )

        pass_line(
            "splits/train_X.txt found."
        )

        pass_line(
            "splits/val_X.txt found."
        )

        pass_line(
            "splits/test_X.txt found."
        )

        # =====================================================================
        # 6. IMAGE INDEX
        # =====================================================================

        section(
            6,
            "BUILDING CANONICAL IMAGE INDEX",
        )

        image_index, image_duplicates = (
            build_member_index(
                members,
                "image",
            )
        )

        print(
            f"Canonical image patches: "
            f"{len(image_index)}"
        )

        print(
            f"Duplicate canonical image names: "
            f"{len(image_duplicates)}"
        )

        if image_duplicates:

            fail(
                "Duplicate canonical image names detected:\n"
                + "\n".join(
                    sorted(
                        image_duplicates.keys()
                    )[:20]
                )
            )

        if len(image_index) != EXPECTED_TOTAL:

            fail(
                "Canonical image index does not contain "
                "all 1381 patches."
            )

        pass_line(
            "All 1381 real image patches have unique canonical names."
        )

        # =====================================================================
        # 7. MASK INDEX
        # =====================================================================

        section(
            7,
            "BUILDING CANONICAL CLASSIFICATION MASK INDEX",
        )

        mask_index, mask_duplicates = (
            build_member_index(
                members,
                "classification_mask",
            )
        )

        print(
            f"Canonical classification masks: "
            f"{len(mask_index)}"
        )

        print(
            f"Duplicate canonical mask names: "
            f"{len(mask_duplicates)}"
        )

        if mask_duplicates:

            fail(
                "Duplicate canonical classification mask names detected:\n"
                + "\n".join(
                    sorted(
                        mask_duplicates.keys()
                    )[:20]
                )
            )

        if len(mask_index) != EXPECTED_TOTAL:

            fail(
                "Canonical mask index does not contain "
                "all 1381 masks."
            )

        pass_line(
            "All 1381 classification masks have unique canonical names."
        )

        # =====================================================================
        # 8. CONFIDENCE INDEX
        # =====================================================================

        section(
            8,
            "BUILDING CANONICAL CONFIDENCE MASK INDEX",
        )

        confidence_index, confidence_duplicates = (
            build_member_index(
                members,
                "confidence_mask",
            )
        )

        print(
            f"Canonical confidence masks: "
            f"{len(confidence_index)}"
        )

        print(
            f"Duplicate canonical confidence names: "
            f"{len(confidence_duplicates)}"
        )

        if confidence_duplicates:

            fail(
                "Duplicate canonical confidence mask names detected:\n"
                + "\n".join(
                    sorted(
                        confidence_duplicates.keys()
                    )[:20]
                )
            )

        if len(confidence_index) != EXPECTED_TOTAL:

            fail(
                "Canonical confidence index does not contain "
                "all 1381 masks."
            )

        pass_line(
            "All 1381 confidence masks have unique canonical names."
        )

        # =====================================================================
        # 9. READ MAPPING
        # =====================================================================

        section(
            9,
            "READING REAL LABEL MAPPING",
        )

        mapping_member = mapping_members[0]

        mapping_text = zf.read(
            mapping_member
        ).decode(
            "utf-8",
            errors="replace",
        )

        mapping, mapping_audit = (
            parse_mapping_file(
                mapping_text
            )
        )

        print(
            f"Mapping file lines: "
            f"{mapping_audit['total_lines']}"
        )

        print(
            f"Parsed mapping entries: "
            f"{len(mapping)}"
        )

        print(
            f"Rejected/unparsed lines: "
            f"{mapping_audit['rejected_lines']}"
        )

        print(
            f"Duplicate mapping keys: "
            f"{mapping_audit['duplicate_keys']}"
        )

        # Save parser diagnostics BEFORE failing.
        os.makedirs(
            OUTPUT_DIR,
            exist_ok=True,
        )

        with open(
            DEBUG_MAPPING_FILE,
            "w",
            encoding="utf-8",
        ) as debug_handle:

            debug_handle.write(
                "SARGAWATCH STEP 62\n"
            )

            debug_handle.write(
                "MARIDA labels_mapping.txt parser diagnostics\n"
            )

            debug_handle.write(
                "=" * 78 + "\n\n"
            )

            debug_handle.write(
                json.dumps(
                    mapping_audit,
                    indent=2,
                    ensure_ascii=False,
                )
            )

            debug_handle.write(
                "\n\nFIRST 50 RAW MAPPING LINES\n"
            )

            debug_handle.write(
                "=" * 78 + "\n"
            )

            for number, raw in enumerate(
                mapping_text.splitlines()[:50],
                start=1,
            ):

                debug_handle.write(
                    f"{number}: {raw}\n"
                )

        if len(mapping) != EXPECTED_TOTAL:

            print()
            print(
                "The mapping parser did not resolve "
                "all expected entries."
            )

            print()
            print(
                "A diagnostic file has been created:"
            )

            print(DEBUG_MAPPING_FILE)

            fail(
                "labels_mapping.txt did not resolve to "
                f"exactly {EXPECTED_TOTAL} entries.\n"
                f"Found: {len(mapping)}\n\n"
                "The first 50 raw mapping lines and parser "
                "diagnostics were saved to:\n"
                f"{DEBUG_MAPPING_FILE}"
            )

        invalid_mapping_vectors = []

        for key, vector in mapping.items():

            if len(vector) != 15:

                invalid_mapping_vectors.append(
                    (
                        key,
                        len(vector),
                    )
                )
                continue

            if any(
                value not in (0, 1)
                for value in vector
            ):

                invalid_mapping_vectors.append(
                    (
                        key,
                        "non_binary",
                    )
                )

        print(
            f"Invalid mapping vectors: "
            f"{len(invalid_mapping_vectors)}"
        )

        if invalid_mapping_vectors:

            fail(
                "Invalid labels_mapping vectors detected."
            )

        pass_line(
            "All 1381 mapping vectors contain 15 binary values."
        )

        # =====================================================================
        # 10. SPLITS
        # =====================================================================

        section(
            10,
            "READING TRAIN / VALIDATION / TEST SPLITS",
        )

        train_text = zf.read(
            train_members[0]
        ).decode(
            "utf-8",
            errors="replace",
        )

        validation_text = zf.read(
            validation_members[0]
        ).decode(
            "utf-8",
            errors="replace",
        )

        test_text = zf.read(
            test_members[0]
        ).decode(
            "utf-8",
            errors="replace",
        )

        raw_train = parse_split_file(
            train_text
        )

        raw_validation = parse_split_file(
            validation_text
        )

        raw_test = parse_split_file(
            test_text
        )

        print(
            f"Raw train entries: "
            f"{len(raw_train)}"
        )

        print(
            f"Raw validation entries: "
            f"{len(raw_validation)}"
        )

        print(
            f"Raw test entries: "
            f"{len(raw_test)}"
        )

        if len(raw_train) != EXPECTED_TRAIN:

            fail(
                f"Unexpected train count: "
                f"{len(raw_train)} "
                f"(expected {EXPECTED_TRAIN})"
            )

        if len(raw_validation) != EXPECTED_VALIDATION:

            fail(
                f"Unexpected validation count: "
                f"{len(raw_validation)} "
                f"(expected {EXPECTED_VALIDATION})"
            )

        if len(raw_test) != EXPECTED_TEST:

            fail(
                f"Unexpected test count: "
                f"{len(raw_test)} "
                f"(expected {EXPECTED_TEST})"
            )

        # =====================================================================
        # 11. RESOLVE SPLITS
        # =====================================================================

        section(
            11,
            "RESOLVING SPLITS TO REAL IMAGE PATCHES",
        )

        split_sets: dict[str, set[str]] = {}

        for split_name, raw_entries in (
            ("train", raw_train),
            ("validation", raw_validation),
            ("test", raw_test),
        ):

            resolved = set()
            unresolved = []

            for entry in raw_entries:

                key = canonical_patch_name(
                    entry
                )

                if key in image_index:

                    if key in resolved:

                        fail(
                            f"{split_name} split contains "
                            f"duplicate patch:\n{entry}"
                        )

                    resolved.add(key)

                else:

                    unresolved.append(entry)

            print()
            print(
                f"{split_name.capitalize()} resolved: "
                f"{len(resolved)} / "
                f"{len(raw_entries)}"
            )

            print(
                f"{split_name.capitalize()} unresolved: "
                f"{len(unresolved)}"
            )

            if unresolved:

                print(
                    "First unresolved entries:"
                )

                for item in unresolved[:10]:

                    print(
                        f"  {item}"
                    )

                fail(
                    f"{split_name} split contains "
                    "unresolved patch names."
                )

            split_sets[split_name] = resolved

        pass_line(
            "Every train/validation/test entry resolves to a real image."
        )

        # =====================================================================
        # 12. SPLIT OVERLAP
        # =====================================================================

        section(
            12,
            "TRAIN / VALIDATION / TEST OVERLAP AUDIT",
        )

        train_set = split_sets["train"]
        validation_set = split_sets["validation"]
        test_set = split_sets["test"]

        train_val = train_set & validation_set
        train_test = train_set & test_set
        val_test = validation_set & test_set

        print(
            f"Train ∩ Validation: {len(train_val)}"
        )

        print(
            f"Train ∩ Test: {len(train_test)}"
        )

        print(
            f"Validation ∩ Test: {len(val_test)}"
        )

        if train_val or train_test or val_test:

            fail(
                "Train/validation/test overlap detected."
            )

        pass_line(
            "No split overlap detected."
        )

        # =====================================================================
        # 13. SPLIT COVERAGE
        # =====================================================================

        section(
            13,
            "FINAL SPLIT COVERAGE",
        )

        all_split_names = (
            train_set
            | validation_set
            | test_set
        )

        print(
            f"Unique split patches: "
            f"{len(all_split_names)}"
        )

        print(
            f"Real image patches: "
            f"{len(image_index)}"
        )

        missing_from_split = (
            set(image_index.keys())
            - all_split_names
        )

        if missing_from_split:

            fail(
                "Real image patches missing from all splits:\n"
                + "\n".join(
                    sorted(
                        missing_from_split
                    )[:20]
                )
            )

        if len(all_split_names) != len(image_index):

            fail(
                "Split coverage does not equal image coverage."
            )

        pass_line(
            "Every real MARIDA image belongs to exactly one split."
        )

        # =====================================================================
        # 14. IMAGE / MASK / CONFIDENCE / MAPPING MATCHING
        # =====================================================================

        section(
            14,
            "IMAGE / MASK / CONFIDENCE / MAPPING CONSISTENCY",
        )

        image_names = set(
            image_index.keys()
        )

        mask_names = set(
            mask_index.keys()
        )

        confidence_names = set(
            confidence_index.keys()
        )

        mapping_names = set(
            mapping.keys()
        )

        image_without_mask = (
            image_names - mask_names
        )

        mask_without_image = (
            mask_names - image_names
        )

        image_without_confidence = (
            image_names - confidence_names
        )

        confidence_without_image = (
            confidence_names - image_names
        )

        image_without_mapping = (
            image_names - mapping_names
        )

        mapping_without_image = (
            mapping_names - image_names
        )

        mapping_without_mask = (
            mapping_names - mask_names
        )

        mask_without_mapping = (
            mask_names - mapping_names
        )

        print(
            f"Images without mask: "
            f"{len(image_without_mask)}"
        )

        print(
            f"Masks without image: "
            f"{len(mask_without_image)}"
        )

        print(
            f"Images without confidence: "
            f"{len(image_without_confidence)}"
        )

        print(
            f"Confidence without image: "
            f"{len(confidence_without_image)}"
        )

        print(
            f"Images without mapping: "
            f"{len(image_without_mapping)}"
        )

        print(
            f"Mapping without image: "
            f"{len(mapping_without_image)}"
        )

        print(
            f"Mapping without mask: "
            f"{len(mapping_without_mask)}"
        )

        print(
            f"Mask without mapping: "
            f"{len(mask_without_mapping)}"
        )

        if any(
            (
                image_without_mask,
                mask_without_image,
                image_without_confidence,
                confidence_without_image,
                image_without_mapping,
                mapping_without_image,
                mapping_without_mask,
                mask_without_mapping,
            )
        ):

            fail(
                "Image/mask/confidence/mapping "
                "consistency failure detected."
            )

        pass_line(
            "All 1381 images, masks, confidence masks "
            "and mapping entries match."
        )

        # =====================================================================
        # 15. BUILD INDEX
        # =====================================================================

        section(
            15,
            "BUILDING REAL ML PATCH INDEX",
        )

        split_lookup = {}

        for key in train_set:
            split_lookup[key] = "train"

        for key in validation_set:
            split_lookup[key] = "validation"

        for key in test_set:
            split_lookup[key] = "test"

        rows = []

        mask_error_records = []

        total_dense = 0
        total_sparse = 0
        total_sargassum = 0

        patch_counts_by_split = Counter()

        sargassum_patch_counts_by_split = Counter()

        non_sargassum_patch_counts_by_split = Counter()

        pixel_counts_by_split = defaultdict(
            lambda: {
                "total_pixels": 0,
                "dense_sargassum_pixels": 0,
                "sparse_sargassum_pixels": 0,
                "total_sargassum_pixels": 0,
            }
        )

        sorted_patch_names = sorted(
            image_index.keys()
        )

        for index_number, canonical_name in enumerate(
            sorted_patch_names,
            start=1,
        ):

            if (
                index_number == 1
                or index_number % 100 == 0
                or index_number
                == len(sorted_patch_names)
            ):

                print(
                    f"Processing patch "
                    f"{index_number}/"
                    f"{len(sorted_patch_names)}"
                )

            image_member = image_index[
                canonical_name
            ]

            mask_member = mask_index[
                canonical_name
            ]

            confidence_member = confidence_index[
                canonical_name
            ]

            split = split_lookup.get(
                canonical_name
            )

            if split is None:

                fail(
                    f"No split found for patch: "
                    f"{canonical_name}"
                )

            vector = mapping.get(
                canonical_name
            )

            if vector is None:

                fail(
                    "No labels_mapping entry for patch: "
                    f"{canonical_name}"
                )

            try:

                mask, metadata = (
                    read_tiff_mask_from_zip(
                        zf,
                        mask_member,
                    )
                )

                statistics = (
                    calculate_mask_statistics(
                        mask
                    )
                )

            except Exception as exc:

                mask_error_records.append(
                    {
                        "patch": canonical_name,
                        "error": str(exc),
                    }
                )

                continue

            dense = statistics[
                "dense_sargassum_pixels"
            ]

            sparse = statistics[
                "sparse_sargassum_pixels"
            ]

            sargassum = statistics[
                "total_sargassum_pixels"
            ]

            total_dense += dense
            total_sparse += sparse
            total_sargassum += sargassum

            patch_counts_by_split[
                split
            ] += 1

            if statistics[
                "has_observed_sargassum"
            ]:

                sargassum_patch_counts_by_split[
                    split
                ] += 1

            else:

                non_sargassum_patch_counts_by_split[
                    split
                ] += 1

            pixel_counts_by_split[
                split
            ]["total_pixels"] += (
                statistics[
                    "total_mask_pixels"
                ]
            )

            pixel_counts_by_split[
                split
            ]["dense_sargassum_pixels"] += dense

            pixel_counts_by_split[
                split
            ]["sparse_sargassum_pixels"] += sparse

            pixel_counts_by_split[
                split
            ]["total_sargassum_pixels"] += (
                sargassum
            )

            rows.append(
                {
                    "canonical_patch_name": canonical_name,

                    "image_filename":
                        PurePosixPath(
                            image_member
                        ).name,

                    "image_zip_path":
                        image_member,

                    "classification_mask_filename":
                        PurePosixPath(
                            mask_member
                        ).name,

                    "classification_mask_zip_path":
                        mask_member,

                    "confidence_mask_filename":
                        PurePosixPath(
                            confidence_member
                        ).name,

                    "confidence_mask_zip_path":
                        confidence_member,

                    "split": split,

                    "dense_sargassum_pixels":
                        dense,

                    "sparse_sargassum_pixels":
                        sparse,

                    "total_sargassum_pixels":
                        sargassum,

                    "has_observed_sargassum":
                        statistics[
                            "has_observed_sargassum"
                        ],

                    "total_mask_pixels":
                        statistics[
                            "total_mask_pixels"
                        ],

                    "non_background_pixels":
                        statistics[
                            "non_background_pixels"
                        ],

                    "sargassum_percentage_of_all_pixels":
                        statistics[
                            "sargassum_percentage_of_all_pixels"
                        ],

                    "sargassum_percentage_of_non_background":
                        statistics[
                            "sargassum_percentage_of_non_background"
                        ],

                    "mask_shape":
                        (
                            f"{metadata['height']}x"
                            f"{metadata['width']}"
                        ),

                    "mask_dtype":
                        metadata["dtype"],

                    "mask_crs":
                        metadata["crs"],

                    "mapping_vector":
                        json.dumps(
                            vector,
                            separators=(",", ":"),
                        ),
                }
            )

        if mask_error_records:

            fail(
                "Mask reading/statistics errors detected.\n"
                f"Error count: "
                f"{len(mask_error_records)}"
            )

        # =====================================================================
        # 16. INDEX COUNT AUDIT
        # =====================================================================

        section(
            16,
            "INDEX COUNT AUDIT",
        )

        print(
            f"Index rows: {len(rows)}"
        )

        print(
            f"Real image patches: "
            f"{len(image_index)}"
        )

        if len(rows) != EXPECTED_TOTAL:

            fail(
                f"Expected {EXPECTED_TOTAL} index rows, "
                f"but created {len(rows)}."
            )

        pass_line(
            "Exactly 1381 real MARIDA patches indexed."
        )

        # =====================================================================
        # 17. SARGASSUM PATCH STATISTICS
        # =====================================================================

        section(
            17,
            "SARGASSUM STATISTICS BY SPLIT",
        )

        print()

        print(
            "Split          Patches     "
            "Sargassum patches     "
            "No observed Sargassum"
        )

        print("-" * WIDTH)

        for split in (
            "train",
            "validation",
            "test",
        ):

            total_patches = (
                patch_counts_by_split[
                    split
                ]
            )

            sargassum_patches = (
                sargassum_patch_counts_by_split[
                    split
                ]
            )

            no_sargassum = (
                non_sargassum_patch_counts_by_split[
                    split
                ]
            )

            print(
                f"{split:<14}"
                f"{total_patches:<12}"
                f"{sargassum_patches:<22}"
                f"{no_sargassum}"
            )

        for split, expected in (
            EXPECTED_SARGASSUM_PATCHES.items()
        ):

            actual = (
                sargassum_patch_counts_by_split[
                    split
                ]
            )

            if actual != expected:

                fail(
                    "Sargassum patch count changed "
                    f"unexpectedly for {split}: "
                    f"expected {expected}, "
                    f"got {actual}"
                )

        pass_line(
            "Sargassum patch distribution matches Step 61."
        )

        # =====================================================================
        # 18. TOTAL SARGASSUM PIXELS
        # =====================================================================

        section(
            18,
            "TOTAL REAL SARGASSUM STATISTICS",
        )

        print(
            f"Dense Sargassum pixels: "
            f"{total_dense:,}"
        )

        print(
            f"Sparse Sargassum pixels: "
            f"{total_sparse:,}"
        )

        print(
            f"Total Sargassum pixels: "
            f"{total_sargassum:,}"
        )

        if total_dense != EXPECTED_DENSE_PIXELS:

            fail(
                "Dense Sargassum pixel count changed.\n"
                f"Expected: {EXPECTED_DENSE_PIXELS}\n"
                f"Found:    {total_dense}"
            )

        if total_sparse != EXPECTED_SPARSE_PIXELS:

            fail(
                "Sparse Sargassum pixel count changed.\n"
                f"Expected: {EXPECTED_SPARSE_PIXELS}\n"
                f"Found:    {total_sparse}"
            )

        if (
            total_sargassum
            != EXPECTED_TOTAL_SARGASSUM_PIXELS
        ):

            fail(
                "Total Sargassum pixel count changed.\n"
                f"Expected: "
                f"{EXPECTED_TOTAL_SARGASSUM_PIXELS}\n"
                f"Found: {total_sargassum}"
            )

        pass_line(
            "Real Sargassum pixel statistics match Step 61."
        )

        # =====================================================================
        # 19. MASK STRUCTURE
        # =====================================================================

        section(
            19,
            "MASK STRUCTURE AUDIT",
        )

        shape_counts = Counter(
            row["mask_shape"]
            for row in rows
        )

        dtype_counts = Counter(
            row["mask_dtype"]
            for row in rows
        )

        crs_counts = Counter(
            row["mask_crs"]
            for row in rows
        )

        print("Shapes:")

        for shape, count in sorted(
            shape_counts.items()
        ):

            print(
                f"  {shape}: {count}"
            )

        print()

        print("Data types:")

        for dtype, count in sorted(
            dtype_counts.items()
        ):

            print(
                f"  {dtype}: {count}"
            )

        print()

        print("CRS values:")

        for crs, count in sorted(
            crs_counts.items(),
            key=lambda item: str(item[0]),
        ):

            print(
                f"  {crs}: {count}"
            )

        if shape_counts != Counter(
            {"256x256": EXPECTED_TOTAL}
        ):

            fail(
                "Unexpected classification mask "
                "dimensions detected."
            )

        pass_line(
            "All 1381 masks are 256x256."
        )

        # =====================================================================
        # 20. INDEX UNIQUENESS
        # =====================================================================

        section(
            20,
            "PATCH INDEX UNIQUENESS AUDIT",
        )

        canonical_names = [
            row["canonical_patch_name"]
            for row in rows
        ]

        duplicate_names = [
            name
            for name, count in Counter(
                canonical_names
            ).items()
            if count > 1
        ]

        if duplicate_names:

            fail(
                "Duplicate patch names found:\n"
                + "\n".join(
                    duplicate_names[:20]
                )
            )

        if len(set(canonical_names)) != EXPECTED_TOTAL:

            fail(
                "Step 62 index does not contain "
                "1381 unique patches."
            )

        pass_line(
            "All 1381 indexed patches are unique."
        )

        # =====================================================================
        # 21. FINAL SPLIT COUNTS
        # =====================================================================

        section(
            21,
            "FINAL INDEX SPLIT COUNTS",
        )

        index_split_counts = Counter(
            row["split"]
            for row in rows
        )

        print(
            f"Train:      "
            f"{index_split_counts['train']}"
        )

        print(
            f"Validation: "
            f"{index_split_counts['validation']}"
        )

        print(
            f"Test:       "
            f"{index_split_counts['test']}"
        )

        if (
            index_split_counts["train"]
            != EXPECTED_TRAIN
        ):

            fail(
                "Final train count mismatch."
            )

        if (
            index_split_counts["validation"]
            != EXPECTED_VALIDATION
        ):

            fail(
                "Final validation count mismatch."
            )

        if (
            index_split_counts["test"]
            != EXPECTED_TEST
        ):

            fail(
                "Final test count mismatch."
            )

        pass_line(
            "Final index split counts are correct."
        )

        # =====================================================================
        # 22. SAVE CSV
        # =====================================================================

        section(
            22,
            "SAVING STEP 62 CSV",
        )

        os.makedirs(
            OUTPUT_DIR,
            exist_ok=True,
        )

        fieldnames = list(
            rows[0].keys()
        )

        with open(
            OUTPUT_CSV,
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:

            writer = csv.DictWriter(
                handle,
                fieldnames=fieldnames,
            )

            writer.writeheader()
            writer.writerows(rows)

        pass_line(
            "Step 62 CSV saved."
        )

        print()
        print(OUTPUT_CSV)

        # =====================================================================
        # 23. JSON AUDIT
        # =====================================================================

        section(
            23,
            "BUILDING STEP 62 JSON AUDIT",
        )

        generated_at = datetime.now(
            timezone.utc
        ).isoformat()

        total_pixels = sum(
            item["total_mask_pixels"]
            for item in rows
        )

        overall_sargassum_percentage = (
            total_sargassum
            / total_pixels
            * 100.0
            if total_pixels > 0
            else 0.0
        )

        audit = {

            "step": 62,

            "name":
                "MARIDA_REAL_ML_PATCH_INDEX",

            "status":
                "PASS",

            "generated_at_utc":
                generated_at,

            "scientific_safety": {

                "read_only": True,

                "new_labels_created": False,

                "labels_modified": False,

                "negative_labels_created": False,

                "synthetic_values": False,

                "imputation": False,

                "interpolation": False,

                "spatial_averaging": False,

                "temporal_interpolation": False,

                "splits_modified": False,

                "ml_training": False,
            },

            "important_semantic_rule":
                (
                    "Absence of Sargassum pixels in a "
                    "MARIDA mask is not treated as a "
                    "verified real-world "
                    "Sargassum-negative observation."
                ),

            "source": {

                "marida_zip":
                    MARIDA_ZIP,

                "zip_size_bytes":
                    os.path.getsize(MARIDA_ZIP),
            },

            "dataset_counts": {

                "real_image_patches":
                    len(image_index),

                "real_classification_masks":
                    len(mask_index),

                "real_confidence_masks":
                    len(confidence_index),

                "real_mapping_entries":
                    len(mapping),

                "indexed_patches":
                    len(rows),
            },

            "split_counts": {

                "train":
                    index_split_counts["train"],

                "validation":
                    index_split_counts["validation"],

                "test":
                    index_split_counts["test"],

                "total":
                    len(rows),
            },

            "split_overlap": {

                "train_validation":
                    len(train_val),

                "train_test":
                    len(train_test),

                "validation_test":
                    len(val_test),
            },

            "split_coverage": {

                "all_images_in_exactly_one_split":
                    True,

                "images_missing_from_split":
                    0,

                "images_in_multiple_splits":
                    0,
            },

            "matching": {

                "images_without_mask":
                    len(image_without_mask),

                "masks_without_image":
                    len(mask_without_image),

                "images_without_confidence":
                    len(image_without_confidence),

                "confidence_without_image":
                    len(confidence_without_image),

                "images_without_mapping":
                    len(image_without_mapping),

                "mapping_without_image":
                    len(mapping_without_image),

                "mapping_without_mask":
                    len(mapping_without_mask),

                "mask_without_mapping":
                    len(mask_without_mapping),
            },

            "sargassum_classes": {

                "dense_class_id":
                    DENSE_SARGASSUM_CLASS,

                "sparse_class_id":
                    SPARSE_SARGASSUM_CLASS,
            },

            "sargassum_statistics": {

                "dense_sargassum_pixels":
                    total_dense,

                "sparse_sargassum_pixels":
                    total_sparse,

                "total_sargassum_pixels":
                    total_sargassum,

                "total_mask_pixels":
                    total_pixels,

                "sargassum_percentage_of_all_pixels":
                    round(
                        overall_sargassum_percentage,
                        8,
                    ),

                "patches_with_observed_sargassum":
                    sum(
                        sargassum_patch_counts_by_split.values()
                    ),

                "patches_without_observed_sargassum":
                    sum(
                        non_sargassum_patch_counts_by_split.values()
                    ),
            },

            "sargassum_by_split": {

                split: {

                    "total_patches":
                        patch_counts_by_split[
                            split
                        ],

                    "patches_with_observed_sargassum":
                        sargassum_patch_counts_by_split[
                            split
                        ],

                    "patches_without_observed_sargassum":
                        non_sargassum_patch_counts_by_split[
                            split
                        ],

                    "dense_sargassum_pixels":
                        pixel_counts_by_split[
                            split
                        ][
                            "dense_sargassum_pixels"
                        ],

                    "sparse_sargassum_pixels":
                        pixel_counts_by_split[
                            split
                        ][
                            "sparse_sargassum_pixels"
                        ],

                    "total_sargassum_pixels":
                        pixel_counts_by_split[
                            split
                        ][
                            "total_sargassum_pixels"
                        ],
                }

                for split in (
                    "train",
                    "validation",
                    "test",
                )
            },

            "mask_structure": {

                "shape_counts":
                    dict(shape_counts),

                "dtype_counts":
                    dict(dtype_counts),

                "crs_counts":
                    {
                        str(key): value
                        for key, value
                        in crs_counts.items()
                    },

                "mask_errors":
                    len(mask_error_records),
            },

            "mapping_audit":
                mapping_audit,

            "output": {

                "csv":
                    OUTPUT_CSV,

                "json":
                    OUTPUT_JSON,

                "mapping_debug":
                    DEBUG_MAPPING_FILE,
            },
        }

        with open(
            OUTPUT_JSON,
            "w",
            encoding="utf-8",
        ) as handle:

            json.dump(
                audit,
                handle,
                indent=2,
                ensure_ascii=False,
            )

        pass_line(
            "Step 62 JSON audit saved."
        )

        print()
        print(OUTPUT_JSON)

        # =====================================================================
        # 24. FINAL STATUS
        # =====================================================================

        section(
            24,
            "STEP 62 FINAL STATUS",
        )

        print(
            "PASS: MARIDA REAL ML PATCH INDEX "
            "COMPLETED."
        )

        print()

        print(
            f"Real image patches: "
            f"{len(image_index)}"
        )

        print(
            f"Real classification masks: "
            f"{len(mask_index)}"
        )

        print(
            f"Real confidence masks: "
            f"{len(confidence_index)}"
        )

        print(
            f"Real mapping entries: "
            f"{len(mapping)}"
        )

        print(
            f"Indexed patches: "
            f"{len(rows)}"
        )

        print()

        print("Splits:")

        print(
            f"  Train:      "
            f"{index_split_counts['train']}"
        )

        print(
            f"  Validation: "
            f"{index_split_counts['validation']}"
        )

        print(
            f"  Test:       "
            f"{index_split_counts['test']}"
        )

        print()

        print("Observed Sargassum:")

        print(
            "  Patches containing observed Sargassum: "
            f"{sum(sargassum_patch_counts_by_split.values())}"
        )

        print(
            "  Patches without observed Sargassum: "
            f"{sum(non_sargassum_patch_counts_by_split.values())}"
        )

        print()

        print("Real Sargassum pixels:")

        print(
            f"  Dense:  {total_dense:,}"
        )

        print(
            f"  Sparse: {total_sparse:,}"
        )

        print(
            f"  Total:  {total_sargassum:,}"
        )

        print()

        print("Structural checks:")

        print(
            "  Image/mask matching: PASS"
        )

        print(
            "  Image/confidence matching: PASS"
        )

        print(
            "  Image/mapping matching: PASS"
        )

        print(
            "  Split resolution: PASS"
        )

        print(
            "  Split coverage: PASS"
        )

        print(
            "  Split overlap: PASS"
        )

        print(
            "  Mask integrity: PASS"
        )

        print(
            "  Mapping integrity: PASS"
        )

        print(
            "  Patch uniqueness: PASS"
        )

        print()

        print("SCIENTIFIC SAFETY:")

        print("  NO LABELS CREATED.")
        print("  NO LABELS MODIFIED.")
        print("  NO NEGATIVE LABELS CREATED.")
        print("  NO SYNTHETIC DATA.")
        print("  NO IMPUTATION.")
        print("  NO INTERPOLATION.")
        print("  NO SPATIAL AVERAGING.")
        print("  NO TEMPORAL INTERPOLATION.")
        print("  NO SPLITS MODIFIED.")
        print("  NO ML TRAINING.")

        print()

        print("CSV:")
        print(OUTPUT_CSV)

        print()

        print("JSON:")
        print(OUTPUT_JSON)

        print()

        print("Mapping parser diagnostics:")
        print(DEBUG_MAPPING_FILE)

        print()

        print("=" * WIDTH)
        print("END OF STEP 62")
        print("=" * WIDTH)

    finally:

        zf.close()


if __name__ == "__main__":
    main()
