
"""
======================================================================
SARGAWATCH STEP 62
======================================================================

MARIDA REAL ML PATCH INDEX

PURPOSE
-------
Build a READ-ONLY index of the real MARIDA satellite image patches,
their real classification masks, confidence masks, real class-vector
mapping, and official train/validation/test split membership.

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
Absence of a Sargassum annotation is NOT treated as a verified
real-world Sargassum-negative observation.

MARIDA classes:
    Class 1  = Marine Debris
    Class 2  = Dense Sargassum
    Class 3  = Sparse Sargassum
    Class 4  = Natural Organic Material
    Class 5  = Ship
    Class 6  = Clouds
    Class 7  = Marine Water
    Class 8  = Sediment-Laden Water
    Class 9  = Foam
    Class 10 = Turbid Water
    Class 11 = Shallow Water
    Class 12 = Waves
    Class 13 = Cloud Shadows
    Class 14 = Wakes
    Class 15 = Mixed Water

IMPORTANT MARIDA STRUCTURE
--------------------------
Each patch consists of exactly three TIFF files:

    S2_<scene>_<patch>.tif
    S2_<scene>_<patch>_cl.tif
    S2_<scene>_<patch>_conf.tif

Therefore:

    1381 images
    1381 classification masks
    1381 confidence masks

    TOTAL = 4143 TIFF files

CRITICAL FIX
------------
The previous implementation incorrectly compared:

    image basename
        vs
    mask basename

without removing the _cl / _conf suffix.

This version creates a canonical MARIDA patch key:

    S2_1-12-19_48MYU_0.tif
        ->
    1-12-19_48MYU_0

Therefore:

    S2_1-12-19_48MYU_0.tif
    S2_1-12-19_48MYU_0_cl.tif
    S2_1-12-19_48MYU_0_conf.tif

all resolve to:

    1-12-19_48MYU_0

The official split entries use the same patch identifier.

This script:
    - does NOT extract MARIDA
    - does NOT modify MARIDA.zip
    - does NOT create labels
    - does NOT create negatives
    - does NOT train ML
======================================================================
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
import zipfile
from collections import Counter
from pathlib import PurePosixPath


# ======================================================================
# CONFIGURATION
# ======================================================================

EXPECTED_PATCHES = 1381
EXPECTED_CLASSES = 15
EXPECTED_TIFFS = EXPECTED_PATCHES * 3

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MARIDA_ZIP = os.path.join(
    SCRIPT_DIR,
    "datasets",
    "satellite_sargassum",
    "downloads",
    "MARIDA.zip",
)

OUTPUT_DIR = os.path.join(
    SCRIPT_DIR,
    "processed_data",
    "step62_marida",
)

INDEX_CSV = os.path.join(
    OUTPUT_DIR,
    "step62_marida_patch_index.csv",
)

AUDIT_JSON = os.path.join(
    OUTPUT_DIR,
    "step62_marida_audit.json",
)


# ======================================================================
# CONSOLE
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
# SAFETY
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
    print("Sargassum classes:")
    print("  Class 2 = Dense Sargassum")
    print("  Class 3 = Sparse Sargassum")


# ======================================================================
# PATH HELPERS
# ======================================================================

def normalize_member_name(name: str) -> str:

    name = name.replace("\\", "/")
    name = re.sub(r"/+", "/", name)
    name = name.lstrip("./")

    return name


def basename(name: str) -> str:

    return PurePosixPath(
        normalize_member_name(name)
    ).name


def extension(name: str) -> str:

    return PurePosixPath(
        normalize_member_name(name)
    ).suffix.lower()


# ======================================================================
# CRITICAL MARIDA CANONICAL NAME
# ======================================================================

def canonical_patch_name(name: str) -> str:
    """
    Convert any MARIDA image/mask/split name into the same patch key.

    Examples
    --------

    S2_1-12-19_48MYU_0.tif
        ->
    1-12-19_48MYU_0

    S2_1-12-19_48MYU_0_cl.tif
        ->
    1-12-19_48MYU_0

    S2_1-12-19_48MYU_0_conf.tif
        ->
    1-12-19_48MYU_0

    1-12-19_48MYU_0
        ->
    1-12-19_48MYU_0

    This function only creates an in-memory comparison key.
    It NEVER modifies files.
    """

    value = basename(name).strip()

    # Remove extension.
    value = re.sub(
        r"\.(tif|tiff)$",
        "",
        value,
        flags=re.IGNORECASE,
    )

    # Remove mask suffixes first.
    value = re.sub(
        r"_(cl|conf)$",
        "",
        value,
        flags=re.IGNORECASE,
    )

    # MARIDA split/mapping identifiers may omit S2_.
    value = re.sub(
        r"^s2_",
        "",
        value,
        flags=re.IGNORECASE,
    )

    return value


# ======================================================================
# ZIP
# ======================================================================

def open_zip() -> zipfile.ZipFile:

    banner("1. CHECKING MARIDA ZIP")

    if not os.path.isfile(MARIDA_ZIP):

        fatal(
            "MARIDA.zip was not found.\n\n"
            f"Expected:\n{MARIDA_ZIP}"
        )

    size = os.path.getsize(MARIDA_ZIP)

    print("PASS: MARIDA.zip found.")
    print()
    print("Path:")
    print(MARIDA_ZIP)
    print()
    print("ZIP size:")
    print(f"{size:,} bytes")

    banner("2. OPENING MARIDA ZIP")

    try:

        zf = zipfile.ZipFile(
            MARIDA_ZIP,
            "r",
        )

    except Exception as exc:

        fatal(
            "Unable to open MARIDA.zip:\n"
            f"{exc}"
        )

    pass_msg("ZIP opened successfully.")

    return zf


def validate_crc(
    zf: zipfile.ZipFile,
) -> None:

    banner("3. VALIDATING MARIDA ZIP CRC")

    try:

        bad_member = zf.testzip()

    except Exception as exc:

        fatal(
            "ZIP CRC validation failed:\n"
            f"{exc}"
        )

    if bad_member is not None:

        fatal(
            "MARIDA.zip contains a CRC-corrupted member:\n"
            f"{bad_member}"
        )

    pass_msg(
        "ZIP CRC test completed successfully."
    )


# ======================================================================
# INVENTORY
# ======================================================================

def build_inventory(
    zf: zipfile.ZipFile,
) -> list[str]:

    banner("4. BUILDING MARIDA ZIP INVENTORY")

    members = []

    for info in zf.infolist():

        if info.is_dir():
            continue

        members.append(
            normalize_member_name(
                info.filename
            )
        )

    tif_members = [
        name
        for name in members
        if extension(name) in {".tif", ".tiff"}
    ]

    mapping_members = [
        name
        for name in members
        if basename(name).lower()
        == "labels_mapping.txt"
    ]

    train_members = [
        name
        for name in members
        if basename(name).lower()
        == "train_x.txt"
    ]

    val_members = [
        name
        for name in members
        if basename(name).lower()
        == "val_x.txt"
    ]

    test_members = [
        name
        for name in members
        if basename(name).lower()
        == "test_x.txt"
    ]

    print(
        f"Total ZIP members: {len(members):,}"
    )

    print(
        f"Total TIFF members: {len(tif_members):,}"
    )

    print(
        f"Mapping files: {len(mapping_members)}"
    )

    print(
        f"Train split files: {len(train_members)}"
    )

    print(
        f"Validation split files: {len(val_members)}"
    )

    print(
        f"Test split files: {len(test_members)}"
    )

    if len(tif_members) != EXPECTED_TIFFS:

        fatal(
            "Unexpected MARIDA TIFF count.\n\n"
            f"Expected: {EXPECTED_TIFFS}\n"
            f"Found:    {len(tif_members)}"
        )

    pass_msg(
        f"MARIDA contains exactly {EXPECTED_TIFFS:,} TIFF members."
    )

    if len(mapping_members) != 1:

        fatal(
            "Expected exactly one labels_mapping.txt.\n"
            f"Found: {len(mapping_members)}"
        )

    if len(train_members) != 1:

        fatal(
            "Expected exactly one train_X.txt.\n"
            f"Found: {len(train_members)}"
        )

    if len(val_members) != 1:

        fatal(
            "Expected exactly one val_X.txt.\n"
            f"Found: {len(val_members)}"
        )

    if len(test_members) != 1:

        fatal(
            "Expected exactly one test_X.txt.\n"
            f"Found: {len(test_members)}"
        )

    return members


# ======================================================================
# REQUIRED FILES
# ======================================================================

def find_required_members(
    members: list[str],
) -> dict[str, str]:

    banner("5. CHECKING REQUIRED MARIDA FILES")

    def find_one(filename: str) -> str:

        matches = [
            m
            for m in members
            if basename(m).lower()
            == filename.lower()
        ]

        if len(matches) != 1:

            fatal(
                f"Expected exactly one {filename}.\n"
                f"Found: {len(matches)}"
            )

        return matches[0]

    mapping = find_one(
        "labels_mapping.txt"
    )

    train = find_one(
        "train_X.txt"
    )

    val = find_one(
        "val_X.txt"
    )

    test = find_one(
        "test_X.txt"
    )

    pass_msg(
        "labels_mapping.txt found."
    )

    pass_msg(
        "splits/train_X.txt found."
    )

    pass_msg(
        "splits/val_X.txt found."
    )

    pass_msg(
        "splits/test_X.txt found."
    )

    return {
        "mapping": mapping,
        "train": train,
        "val": val,
        "test": test,
    }


# ======================================================================
# TIFF CLASSIFICATION
# ======================================================================

def classify_tiffs(
    members: list[str],
) -> dict[str, list[str]]:

    banner("6. IDENTIFYING MARIDA TIFF GROUPS")

    tiffs = [
        name
        for name in members
        if extension(name) in {".tif", ".tiff"}
    ]

    print(
        f"Total TIFF members inspected: {len(tiffs):,}"
    )

    images = []
    classification_masks = []
    confidence_masks = []
    unknown = []

    for name in tiffs:

        stem = PurePosixPath(
            basename(name)
        ).stem.lower()

        if stem.endswith("_conf"):

            confidence_masks.append(name)

        elif stem.endswith("_cl"):

            classification_masks.append(name)

        else:

            images.append(name)

    print()
    print(
        "MARIDA filename-based TIFF classification:"
    )

    print(
        f"  Image TIFFs: {len(images):,}"
    )

    print(
        f"  Classification masks: "
        f"{len(classification_masks):,}"
    )

    print(
        f"  Confidence masks: "
        f"{len(confidence_masks):,}"
    )

    print(
        f"  Invalid/unknown TIFFs: "
        f"{len(unknown):,}"
    )

    if len(images) != EXPECTED_PATCHES:

        fatal(
            "Unexpected number of image TIFFs.\n\n"
            f"Expected: {EXPECTED_PATCHES}\n"
            f"Found:    {len(images)}"
        )

    if len(classification_masks) != EXPECTED_PATCHES:

        fatal(
            "Unexpected number of classification masks.\n\n"
            f"Expected: {EXPECTED_PATCHES}\n"
            f"Found:    {len(classification_masks)}"
        )

    if len(confidence_masks) != EXPECTED_PATCHES:

        fatal(
            "Unexpected number of confidence masks.\n\n"
            f"Expected: {EXPECTED_PATCHES}\n"
            f"Found:    {len(confidence_masks)}"
        )

    if unknown:

        fatal(
            "Unknown TIFF members detected.\n"
            f"Count: {len(unknown)}"
        )

    pass_msg(
        "All 4143 TIFF members were classified "
        "using the official MARIDA _cl / _conf naming convention."
    )

    return {
        "images": images,
        "classification_masks": classification_masks,
        "confidence_masks": confidence_masks,
    }


# ======================================================================
# BUILD CANONICAL INDEX
# ======================================================================

def build_canonical_index(
    names: list[str],
    kind: str,
) -> dict[str, str]:

    index = {}
    duplicates = []

    for name in names:

        key = canonical_patch_name(name)

        if not key:

            fatal(
                f"Empty canonical key for {kind}:\n"
                f"{name}"
            )

        if key in index:

            duplicates.append(key)

        else:

            index[key] = name

    if duplicates:

        fatal(
            f"Duplicate canonical {kind} keys detected.\n\n"
            f"Count: {len(duplicates)}\n"
            f"Examples: {duplicates[:10]}"
        )

    return index


# ======================================================================
# MATCH IMAGE / MASKS
# ======================================================================

def match_tiff_groups(
    groups: dict[str, list[str]],
) -> tuple[
    dict[str, str],
    dict[str, str],
    dict[str, str],
]:

    banner("7. MATCHING REAL IMAGE / MASK PATCHES")

    image_index = build_canonical_index(
        groups["images"],
        "image",
    )

    classification_index = build_canonical_index(
        groups["classification_masks"],
        "classification mask",
    )

    confidence_index = build_canonical_index(
        groups["confidence_masks"],
        "confidence mask",
    )

    image_keys = set(image_index)
    classification_keys = set(classification_index)
    confidence_keys = set(confidence_index)

    print(
        f"Canonical image keys: "
        f"{len(image_keys):,}"
    )

    print(
        f"Canonical classification keys: "
        f"{len(classification_keys):,}"
    )

    print(
        f"Canonical confidence keys: "
        f"{len(confidence_keys):,}"
    )

    missing_classification = sorted(
        image_keys - classification_keys
    )

    extra_classification = sorted(
        classification_keys - image_keys
    )

    missing_confidence = sorted(
        image_keys - confidence_keys
    )

    extra_confidence = sorted(
        confidence_keys - image_keys
    )

    if missing_classification:

        fatal(
            "Some real image patches do not have "
            "their official _cl.tif mask.\n\n"
            f"Missing count: {len(missing_classification)}\n"
            f"Examples: {missing_classification[:10]}"
        )

    if extra_classification:

        fatal(
            "Classification masks do not match image patches.\n\n"
            f"Extra count: {len(extra_classification)}\n"
            f"Examples: {extra_classification[:10]}"
        )

    if missing_confidence:

        fatal(
            "Some real image patches do not have "
            "their official _conf.tif mask.\n\n"
            f"Missing count: {len(missing_confidence)}\n"
            f"Examples: {missing_confidence[:10]}"
        )

    if extra_confidence:

        fatal(
            "Confidence masks do not match image patches.\n\n"
            f"Extra count: {len(extra_confidence)}\n"
            f"Examples: {extra_confidence[:10]}"
        )

    if (
        image_keys
        != classification_keys
        or image_keys
        != confidence_keys
    ):

        fatal(
            "Canonical MARIDA patch sets are not identical."
        )

    pass_msg(
        "All 1381 image patches have the correct "
        "official _cl.tif and _conf.tif files."
    )

    print()
    print("Example canonical association:")

    example_key = sorted(image_keys)[0]

    print(
        f"  Patch key: {example_key}"
    )

    print(
        f"  Image:     "
        f"{image_index[example_key]}"
    )

    print(
        f"  Class mask:"
        f" {classification_index[example_key]}"
    )

    print(
        f"  Confidence:"
        f" {confidence_index[example_key]}"
    )

    return (
        image_index,
        classification_index,
        confidence_index,
    )


# ======================================================================
# READ MAPPING
# ======================================================================

def read_mapping(
    zf: zipfile.ZipFile,
    member: str,
) -> dict[str, list[int]]:

    banner("8. READING REAL LABEL MAPPING")

    try:

        raw = zf.read(member)

    except Exception as exc:

        fatal(
            "Unable to read labels_mapping.txt:\n"
            f"{exc}"
        )

    print(
        f"Mapping file bytes: {len(raw):,}"
    )

    try:

        text = raw.decode(
            "utf-8-sig"
        ).strip()

    except UnicodeDecodeError as exc:

        fatal(
            "labels_mapping.txt is not UTF-8.\n"
            f"{exc}"
        )

    if not text:

        fatal(
            "labels_mapping.txt is empty."
        )

    try:

        obj = json.loads(text)

    except json.JSONDecodeError as exc:

        fatal(
            "labels_mapping.txt is not valid JSON.\n\n"
            f"{exc}"
        )

    if not isinstance(obj, dict):

        fatal(
            "labels_mapping.txt JSON root must be an object.\n"
            f"Found: {type(obj).__name__}"
        )

    print(
        f"Raw mapping entries: {len(obj):,}"
    )

    if len(obj) != EXPECTED_PATCHES:

        fatal(
            "Unexpected mapping entry count.\n\n"
            f"Expected: {EXPECTED_PATCHES}\n"
            f"Found:    {len(obj)}"
        )

    mapping = {}

    for raw_name, vector in obj.items():

        if not isinstance(
            raw_name,
            str,
        ):

            fatal(
                "Mapping key is not a string."
            )

        key = canonical_patch_name(
            raw_name
        )

        if key in mapping:

            fatal(
                "Duplicate canonical mapping key:\n"
                f"{key}"
            )

        if not isinstance(
            vector,
            list,
        ):

            fatal(
                "Mapping value is not a list.\n"
                f"Patch: {raw_name}"
            )

        if len(vector) != EXPECTED_CLASSES:

            fatal(
                "Invalid mapping vector length.\n\n"
                f"Patch: {raw_name}\n"
                f"Expected: {EXPECTED_CLASSES}\n"
                f"Found: {len(vector)}"
            )

        clean_vector = []

        for value in vector:

            if value not in (0, 1):

                fatal(
                    "Mapping vector contains a value "
                    "other than 0 or 1.\n\n"
                    f"Patch: {raw_name}\n"
                    f"Vector: {vector}"
                )

            clean_vector.append(
                int(value)
            )

        mapping[key] = clean_vector

    pass_msg(
        f"Parsed {len(mapping):,} real MARIDA mapping entries."
    )

    return mapping


# ======================================================================
# MAPPING VS IMAGE
# ======================================================================

def validate_mapping(
    mapping: dict[str, list[int]],
    image_index: dict[str, str],
) -> None:

    banner("9. VALIDATING MAPPING AGAINST REAL PATCHES")

    image_keys = set(image_index)
    mapping_keys = set(mapping)

    missing = sorted(
        image_keys - mapping_keys
    )

    extra = sorted(
        mapping_keys - image_keys
    )

    print(
        f"Image patches: {len(image_keys):,}"
    )

    print(
        f"Mapping entries: {len(mapping_keys):,}"
    )

    print(
        f"Missing mappings: {len(missing):,}"
    )

    print(
        f"Extra mappings: {len(extra):,}"
    )

    if missing:

        fatal(
            "Real image patches are missing mapping entries.\n\n"
            f"Count: {len(missing)}\n"
            f"Examples: {missing[:10]}"
        )

    if extra:

        fatal(
            "Mapping contains patches that do not exist as images.\n\n"
            f"Count: {len(extra)}\n"
            f"Examples: {extra[:10]}"
        )

    pass_msg(
        "Every real image patch has exactly one "
        "real 15-class MARIDA mapping vector."
    )


# ======================================================================
# SPLITS
# ======================================================================

def read_split(
    zf: zipfile.ZipFile,
    member: str,
) -> list[str]:

    try:

        raw = zf.read(member)

    except Exception as exc:

        fatal(
            f"Unable to read split file:\n"
            f"{member}\n\n"
            f"{exc}"
        )

    try:

        text = raw.decode(
            "utf-8-sig"
        )

    except UnicodeDecodeError as exc:

        fatal(
            f"Split file is not UTF-8:\n"
            f"{member}\n\n"
            f"{exc}"
        )

    values = []

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        for token in line.split():

            token = token.strip()

            if token:
                values.append(
                    canonical_patch_name(token)
                )

    # Preserve official ordering while
    # removing duplicate identifiers.
    unique = []

    seen = set()

    for value in values:

        if value not in seen:

            seen.add(value)
            unique.append(value)

    return unique


def validate_splits(
    zf: zipfile.ZipFile,
    required: dict[str, str],
    image_index: dict[str, str],
) -> dict[str, set[str]]:

    banner("10. VALIDATING OFFICIAL MARIDA SPLITS")

    train = read_split(
        zf,
        required["train"],
    )

    validation = read_split(
        zf,
        required["val"],
    )

    test = read_split(
        zf,
        required["test"],
    )

    print(
        f"Train entries: {len(train):,}"
    )

    print(
        f"Validation entries: {len(validation):,}"
    )

    print(
        f"Test entries: {len(test):,}"
    )

    train_set = set(train)
    validation_set = set(validation)
    test_set = set(test)

    image_keys = set(
        image_index.keys()
    )

    # --------------------------------------------------------------
    # Verify every split item exists as a real image.
    # --------------------------------------------------------------

    for split_name, values in (
        ("train", train_set),
        ("validation", validation_set),
        ("test", test_set),
    ):

        missing = sorted(
            values - image_keys
        )

        if missing:

            fatal(
                f"{split_name} contains patch identifiers "
                "that are not present in MARIDA images.\n\n"
                f"Missing count: {len(missing)}\n"
                f"Examples: {missing[:10]}"
            )

    # --------------------------------------------------------------
    # Check official split overlap.
    # --------------------------------------------------------------

    overlap_train_val = (
        train_set & validation_set
    )

    overlap_train_test = (
        train_set & test_set
    )

    overlap_val_test = (
        validation_set & test_set
    )

    print()
    print(
        f"Train/Validation overlap: "
        f"{len(overlap_train_val)}"
    )

    print(
        f"Train/Test overlap: "
        f"{len(overlap_train_test)}"
    )

    print(
        f"Validation/Test overlap: "
        f"{len(overlap_val_test)}"
    )

    if (
        overlap_train_val
        or overlap_train_test
        or overlap_val_test
    ):

        fatal(
            "Official MARIDA splits contain overlapping "
            "patch identifiers."
        )

    covered = (
        train_set
        | validation_set
        | test_set
    )

    unassigned = sorted(
        image_keys - covered
    )

    print()
    print(
        f"Unique split patches: {len(covered):,}"
    )

    print(
        f"Real image patches: {len(image_keys):,}"
    )

    print(
        f"Unassigned image patches: {len(unassigned):,}"
    )

    if unassigned:

        warn_msg(
            "Some real MARIDA images are not assigned "
            "to an official split."
        )

    else:

        pass_msg(
            "All real MARIDA image patches are represented "
            "in the official train/validation/test splits."
        )

    pass_msg(
        "Official MARIDA split definitions preserved."
    )

    return {
        "train": train_set,
        "validation": validation_set,
        "test": test_set,
    }


# ======================================================================
# SARGASSUM STATISTICS
# ======================================================================

def calculate_sargassum_stats(
    mapping: dict[str, list[int]],
) -> dict[str, int]:

    dense = 0
    sparse = 0
    both = 0

    for vector in mapping.values():

        # MARIDA vector positions are zero-indexed.
        #
        # Position 1 -> class 2 Dense Sargassum.
        # Position 2 -> class 3 Sparse Sargassum.
        #
        # These values come directly from MARIDA.
        # They are NOT newly generated labels.

        has_dense = (
            vector[1] == 1
        )

        has_sparse = (
            vector[2] == 1
        )

        if has_dense:
            dense += 1

        if has_sparse:
            sparse += 1

        if has_dense and has_sparse:
            both += 1

    return {
        "dense_sargassum_class_2_images": dense,
        "sparse_sargassum_class_3_images": sparse,
        "images_with_both_class_2_and_class_3": both,
    }


# ======================================================================
# HASH
# ======================================================================

def calculate_sha256(
    zf: zipfile.ZipFile,
    member: str,
) -> str:

    data = zf.read(member)

    return hashlib.sha256(
        data
    ).hexdigest()


# ======================================================================
# WRITE INDEX
# ======================================================================

def write_index(
    image_index: dict[str, str],
    classification_index: dict[str, str],
    confidence_index: dict[str, str],
    mapping: dict[str, list[int]],
    splits: dict[str, set[str]],
) -> None:

    banner("11. WRITING STEP 62 READ-ONLY INDEX")

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    rows = []

    for key in sorted(image_index):

        vector = mapping[key]

        if key in splits["train"]:

            split = "train"

        elif key in splits["validation"]:

            split = "validation"

        elif key in splits["test"]:

            split = "test"

        else:

            split = "unassigned"

        row = {
            "patch_id": key,

            "image_name": basename(
                image_index[key]
            ),

            "image_zip_member":
                image_index[key],

            "classification_mask_zip_member":
                classification_index[key],

            "confidence_mask_zip_member":
                confidence_index[key],

            "split": split,
        }

        for i in range(
            EXPECTED_CLASSES
        ):

            if i == 1:

                column = (
                    "class_2_dense_sargassum"
                )

            elif i == 2:

                column = (
                    "class_3_sparse_sargassum"
                )

            else:

                column = f"class_{i + 1}"

            row[column] = vector[i]

        rows.append(row)

    if not rows:

        fatal(
            "No rows available for Step 62 index."
        )

    fieldnames = list(
        rows[0].keys()
    )

    with open(
        INDEX_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    pass_msg(
        f"Read-only index written:\n{INDEX_CSV}"
    )


# ======================================================================
# AUDIT
# ======================================================================

def write_audit(
    zf: zipfile.ZipFile,
    required: dict[str, str],
    image_index: dict[str, str],
    classification_index: dict[str, str],
    confidence_index: dict[str, str],
    mapping: dict[str, list[int]],
    splits: dict[str, set[str]],
) -> None:

    banner("12. WRITING AUDIT REPORT")

    stats = calculate_sargassum_stats(
        mapping
    )

    audit = {

        "step": 62,

        "title":
            "MARIDA REAL ML PATCH INDEX",

        "scientific_safety_mode":
            True,

        "source_zip":
            os.path.abspath(
                MARIDA_ZIP
            ),

        "source_zip_size_bytes":
            os.path.getsize(
                MARIDA_ZIP
            ),

        "required_counts": {

            "images":
                EXPECTED_PATCHES,

            "classification_masks":
                EXPECTED_PATCHES,

            "confidence_masks":
                EXPECTED_PATCHES,

            "total_tiffs":
                EXPECTED_TIFFS,

            "classes_per_mapping_vector":
                EXPECTED_CLASSES,
        },

        "resolved_counts": {

            "images":
                len(image_index),

            "classification_masks":
                len(classification_index),

            "confidence_masks":
                len(confidence_index),

            "mapping_entries":
                len(mapping),
        },

        "mapping_sha256":
            calculate_sha256(
                zf,
                required["mapping"],
            ),

        "official_split_counts": {

            "train":
                len(splits["train"]),

            "validation":
                len(splits["validation"]),

            "test":
                len(splits["test"]),
        },

        "sargassum_mapping_statistics":
            stats,

        "canonicalization": {

            "image":
                "S2_<patch>.tif -> <patch>",

            "classification":
                "S2_<patch>_cl.tif -> <patch>",

            "confidence":
                "S2_<patch>_conf.tif -> <patch>",

            "split":
                "<patch> -> <patch>",
        },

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

        "important_note":
            (
                "Absence of Sargassum annotation is not "
                "treated as a verified real-world "
                "Sargassum-negative observation."
            ),

        "outputs": {

            "index_csv":
                os.path.abspath(
                    INDEX_CSV
                ),

            "audit_json":
                os.path.abspath(
                    AUDIT_JSON
                ),
        },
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
        f"Audit written:\n{AUDIT_JSON}"
    )


# ======================================================================
# FINAL VALIDATION
# ======================================================================

def final_validation(
    image_index: dict[str, str],
    classification_index: dict[str, str],
    confidence_index: dict[str, str],
    mapping: dict[str, list[int]],
    splits: dict[str, set[str]],
) -> None:

    banner("13. FINAL STEP 62 VALIDATION")

    checks = {

        "images":
            len(image_index)
            == EXPECTED_PATCHES,

        "classification_masks":
            len(classification_index)
            == EXPECTED_PATCHES,

        "confidence_masks":
            len(confidence_index)
            == EXPECTED_PATCHES,

        "mapping":
            len(mapping)
            == EXPECTED_PATCHES,

        "image_mask_key_match":
            set(image_index)
            == set(classification_index),

        "image_confidence_key_match":
            set(image_index)
            == set(confidence_index),

        "image_mapping_key_match":
            set(image_index)
            == set(mapping),
    }

    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'}: "
            f"{name}"
        )

    if not all(
        checks.values()
    ):

        fatal(
            "Final Step 62 validation failed."
        )

    print()

    print(
        "PASS: All Step 62 structural validations completed."
    )

    print()
    print(
        "PASS: 1381 real image patches verified."
    )

    print(
        "PASS: 1381 real classification masks verified."
    )

    print(
        "PASS: 1381 real confidence masks verified."
    )

    print(
        "PASS: 1381 real mapping entries verified."
    )

    print()
    print(
        "NO labels were created."
    )

    print(
        "NO labels were modified."
    )

    print(
        "NO negative labels were created."
    )

    print(
        "NO synthetic values were created."
    )

    print(
        "NO interpolation was performed."
    )

    print(
        "NO imputation was performed."
    )

    print(
        "NO spatial averaging was performed."
    )

    print(
        "NO temporal interpolation was performed."
    )

    print(
        "NO splits were modified."
    )

    print(
        "NO ML training was performed."
    )


# ======================================================================
# MAIN
# ======================================================================

def main() -> None:

    banner(
        "SARGAWATCH STEP 62"
    )

    print(
        "MARIDA REAL ML PATCH INDEX"
    )

    print_safety_mode()

    zf = open_zip()

    try:

        # --------------------------------------------------------------
        # 1-3 ZIP validation
        # --------------------------------------------------------------

        validate_crc(
            zf
        )

        # --------------------------------------------------------------
        # 4 Inventory
        # --------------------------------------------------------------

        members = build_inventory(
            zf
        )

        # --------------------------------------------------------------
        # 5 Required files
        # --------------------------------------------------------------

        required = find_required_members(
            members
        )

        # --------------------------------------------------------------
        # 6 Identify TIFF groups
        # --------------------------------------------------------------

        groups = classify_tiffs(
            members
        )

        # --------------------------------------------------------------
        # 7 Match image/mask/confidence using REAL MARIDA naming
        # --------------------------------------------------------------

        (
            image_index,
            classification_index,
            confidence_index,
        ) = match_tiff_groups(
            groups
        )

        # --------------------------------------------------------------
        # 8 Read real mapping
        # --------------------------------------------------------------

        mapping = read_mapping(
            zf,
            required["mapping"],
        )

        # --------------------------------------------------------------
        # 9 Validate mapping
        # --------------------------------------------------------------

        validate_mapping(
            mapping,
            image_index,
        )

        # --------------------------------------------------------------
        # 10 Validate official splits
        # --------------------------------------------------------------

        splits = validate_splits(
            zf,
            required,
            image_index,
        )

        # --------------------------------------------------------------
        # 11 Write read-only index
        # --------------------------------------------------------------

        write_index(
            image_index,
            classification_index,
            confidence_index,
            mapping,
            splits,
        )

        # --------------------------------------------------------------
        # 12 Write audit
        # --------------------------------------------------------------

        write_audit(
            zf,
            required,
            image_index,
            classification_index,
            confidence_index,
            mapping,
            splits,
        )

        # --------------------------------------------------------------
        # 13 Final validation
        # --------------------------------------------------------------

        final_validation(
            image_index,
            classification_index,
            confidence_index,
            mapping,
            splits,
        )

        # --------------------------------------------------------------
        # SUCCESS
        # --------------------------------------------------------------

        banner(
            "STEP 62 COMPLETED SUCCESSFULLY"
        )

        print()
        print(
            "MARIDA REAL ML PATCH INDEX READY"
        )

        print()
        print(
            f"Real image patches:        "
            f"{len(image_index):,}"
        )

        print(
            f"Real classification masks: "
            f"{len(classification_index):,}"
        )

        print(
            f"Real confidence masks:     "
            f"{len(confidence_index):,}"
        )

        print(
            f"Real mapping entries:      "
            f"{len(mapping):,}"
        )

        print()
        print(
            "Official train/validation/test "
            "splits preserved."
        )

        print(
            "No labels created."
        )

        print(
            "No negative labels created."
        )

        print(
            "No synthetic values created."
        )

        print(
            "No interpolation performed."
        )

        print(
            "No imputation performed."
        )

        print(
            "No spatial averaging performed."
        )

        print(
            "No temporal interpolation performed."
        )

        print(
            "No split modification performed."
        )

        print(
            "No ML training performed."
        )

        print()
        print(
            "OUTPUT FILES:"
        )

        print(
            INDEX_CSV
        )

        print(
            AUDIT_JSON
        )

    finally:

        zf.close()


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    main()
