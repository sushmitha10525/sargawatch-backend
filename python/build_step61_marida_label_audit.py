
"""
======================================================================
SARGAWATCH STEP 61
MARIDA REAL LABEL AUDIT
======================================================================

PURPOSE
-------
Perform a READ-ONLY scientific audit of the real MARIDA dataset
before using it for SARGAWATCH ML.

SOURCE
------
MARIDA.zip downloaded and verified by STEP 60.

IMPORTANT
---------
This script DOES NOT create or modify ML labels.

It only inspects:

    - MARIDA images
    - MARIDA classification masks
    - MARIDA confidence masks
    - labels_mapping.txt
    - train_X.txt
    - val_X.txt
    - test_X.txt

SCIENTIFIC SAFETY RULES
-----------------------
1. READ-ONLY AUDIT.
2. DO NOT create Sargassum labels.
3. DO NOT modify existing MARIDA labels.
4. DO NOT convert absence of Sargassum annotation into a
   verified negative observation.
5. DO NOT create synthetic values.
6. DO NOT impute values.
7. DO NOT interpolate.
8. DO NOT spatially average.
9. DO NOT temporally interpolate.
10. DO NOT modify train/validation/test splits.
11. DO NOT perform ML training.
12. Only inspect REAL MARIDA information.

IMPORTANT MARIDA INTERPRETATION
-------------------------------
Class 2 = Dense Sargassum
Class 3 = Sparse Sargassum

A patch containing class 2 or class 3 is reported as containing
observed Sargassum annotation.

A patch without class 2 or class 3 is NOT automatically considered
a verified Sargassum-negative observation.

FILENAME MATCHING
-----------------
MARIDA uses different filename representations in different files.

For example:

    Image:
        S2_1-12-19_48MYU_0.tif

    Classification mask:
        S2_1-12-19_48MYU_0_cl.tif

    Confidence mask:
        S2_1-12-19_48MYU_0_conf.tif

    Split file may contain:
        1-12-19_48MYU_0

These all refer to the same patch.

This script therefore creates an INTERNAL canonical comparison key.

The source files are NEVER modified.

NO ML TRAINING IS PERFORMED.
======================================================================
"""

from pathlib import Path
import zipfile
import json
import csv
import sys
import shutil
from collections import Counter, defaultdict

import numpy as np

try:
    import rasterio
except ImportError:
    print("ERROR: rasterio is not installed.")
    print()
    print("Activate the SARGAWATCH environment and install rasterio:")
    print()
    print("    conda activate sargawatch")
    print("    conda install -c conda-forge rasterio")
    sys.exit(1)


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

MARIDA_ZIP = (
    BASE_DIR
    / "datasets"
    / "satellite_sargassum"
    / "downloads"
    / "MARIDA.zip"
)

OUTPUT_DIR = (
    BASE_DIR
    / "datasets"
    / "satellite_sargassum"
    / "step61_audit"
)

OUTPUT_JSON = (
    OUTPUT_DIR
    / "step61_marida_label_audit.json"
)

OUTPUT_CSV = (
    OUTPUT_DIR
    / "step61_marida_patch_audit.csv"
)

TEMP_DIR = (
    OUTPUT_DIR
    / "_temporary_mask"
)


# ======================================================================
# MARIDA CLASS DEFINITIONS
# ======================================================================
#
# IMPORTANT:
# These are the class IDs represented by the real MARIDA masks.
#
# Sargassum classes are 2 and 3.
#
# This dictionary is used ONLY to describe existing class IDs.
# It does not create or modify labels.
# ======================================================================

MARIDA_CLASSES = {
    1: "Marine Debris",
    2: "Dense Sargassum",
    3: "Sparse Sargassum",
    4: "Natural Organic Material",
    5: "Ship",
    6: "Clouds",
    7: "Marine Water",
    8: "Sediment-Laden Water",
    9: "Foam",
    10: "Turbid Water",
    11: "Waves",
    12: "Shallow Water",
    13: "Cloud Shadows",
    14: "Wakes",
    15: "Mixed Water",
}


# ======================================================================
# SARGASSUM CLASSES
# ======================================================================
#
# These classes are ONLY inspected.
#
# They are NOT converted into a new binary label.
# ======================================================================

SARGASSUM_CLASSES = {
    2: "Dense Sargassum",
    3: "Sparse Sargassum",
}


# ======================================================================
# EXPECTED MARIDA CLASS IDS
# ======================================================================

EXPECTED_CLASS_IDS = set(
    MARIDA_CLASSES.keys()
)


# ======================================================================
# GENERAL HELPERS
# ======================================================================

def print_header(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def safe_int_or_float(value):
    """
    Convert numeric NumPy values to normal Python values.
    """

    value_float = float(value)

    if value_float.is_integer():
        return int(value_float)

    return value_float


# ======================================================================
# ZIP PATH NORMALIZATION
# ======================================================================

def normalize_zip_path(name):
    """
    Normalize a ZIP member path.

    IMPORTANT:
    This function does NOT modify the ZIP.

    It only creates a comparison representation.
    """

    if name is None:
        return ""

    value = str(name)

    value = value.replace("\\", "/")

    while value.startswith("./"):
        value = value[2:]

    value = value.lstrip("/")

    return value


# ======================================================================
# CANONICAL PATCH NAME
# ======================================================================

def canonical_patch_name(name):
    """
    Convert image, mask, confidence-mask, mapping, and split names
    into one common INTERNAL comparison key.

    Examples
    --------

    S2_1-12-19_48MYU_0.tif
        ->
    1-12-19_48myu_0

    S2_1-12-19_48MYU_0_cl.tif
        ->
    1-12-19_48myu_0

    S2_1-12-19_48MYU_0_conf.tif
        ->
    1-12-19_48myu_0

    1-12-19_48MYU_0
        ->
    1-12-19_48myu_0

    WHY S2_ IS REMOVED
    ------------------
    MARIDA image/mask filenames may contain S2_,
    while split files may omit S2_.

    Therefore S2_ is an auxiliary filename prefix for matching.

    IMPORTANT:
    This does NOT rename any real file.
    """

    value = normalize_zip_path(name)

    if not value:
        return ""

    # Only compare the basename.
    value = Path(value).name

    value = value.strip().lower()

    # Remove known extensions/suffixes.
    suffixes = (
        "_conf.tif",
        "_cl.tif",
        ".tiff",
        ".tif",
    )

    changed = True

    while changed:

        changed = False

        for suffix in suffixes:

            if value.endswith(suffix):

                value = value[
                    :-len(suffix)
                ]

                changed = True
                break

    # Handle cases where suffix remains after extension removal.
    for suffix in (
        "_cl",
        "_conf",
    ):

        if value.endswith(suffix):

            value = value[
                :-len(suffix)
            ]

    # --------------------------------------------------------------
    # IMPORTANT FIX:
    #
    # Split files use:
    #
    #     1-12-19_48MYU_0
    #
    # while image files use:
    #
    #     S2_1-12-19_48MYU_0.tif
    #
    # Remove S2_ only for comparison.
    # --------------------------------------------------------------

    if value.startswith("s2_"):

        value = value[3:]

    return value


# ======================================================================
# BUILD CANONICAL INDEX
# ======================================================================

def build_canonical_index(member_names):
    """
    Build:

        canonical_key -> original ZIP member

    Also records duplicate canonical keys.

    No source files are modified.
    """

    index = {}

    duplicates = defaultdict(list)

    for member_name in member_names:

        key = canonical_patch_name(
            member_name
        )

        if not key:
            continue

        if key in index:

            duplicates[key].append(
                member_name
            )

        else:

            index[key] = member_name

    return index, dict(duplicates)


# ======================================================================
# READ SPLIT FILE
# ======================================================================

def read_split_file(zip_file, filename):
    """
    Read a MARIDA split file exactly as stored.

    The original entries are preserved.

    No modification is performed.
    """

    try:

        raw = zip_file.read(
            filename
        )

    except KeyError:

        return []

    text = raw.decode(
        "utf-8",
        errors="replace"
    )

    result = []

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        result.append(line)

    return result


# ======================================================================
# PARSE LABEL MAPPING
# ======================================================================

def parse_labels_mapping(zip_file):
    """
    Read labels_mapping.txt.

    The mapping is treated strictly as source information.

    No labels are created or modified.
    """

    try:

        raw = zip_file.read(
            "labels_mapping.txt"
        )

    except KeyError:

        return {}

    text = raw.decode(
        "utf-8",
        errors="replace"
    ).strip()

    if not text:

        return {}

    try:

        mapping = json.loads(
            text
        )

    except json.JSONDecodeError as exc:

        print()
        print(
            "WARNING: labels_mapping.txt "
            "could not be parsed as JSON."
        )

        print(
            "JSON error:",
            exc
        )

        return {}

    if not isinstance(
        mapping,
        dict
    ):

        print(
            "WARNING: labels_mapping.txt "
            "is not a JSON object."
        )

        return {}

    return mapping


# ======================================================================
# RESOLVE SPLIT ENTRY
# ======================================================================

def resolve_split_entries(
    split_entries,
    image_index,
):
    """
    Resolve split entries against the real image index.

    Matching is performed ONLY through canonical comparison keys.

    Supported forms include:

        1-12-19_48MYU_0
        S2_1-12-19_48MYU_0
        S2_1-12-19_48MYU_0.tif
        path/S2_1-12-19_48MYU_0.tif

    Returns:

        resolved_keys
        unresolved_entries
        matching_methods
    """

    resolved = []

    unresolved = []

    methods = Counter()

    for entry in split_entries:

        key = canonical_patch_name(
            entry
        )

        if key in image_index:

            resolved.append(key)

            methods[
                "canonical_filename"
            ] += 1

        else:

            unresolved.append(entry)

    return (
        resolved,
        unresolved,
        dict(methods),
    )


# ======================================================================
# EXTRACT ONE MASK AND AUDIT IT
# ======================================================================

def mask_class_counts(
    zip_file,
    member_name,
):
    """
    Extract one REAL classification mask to temporary disk and inspect it.

    The original TIFF inside MARIDA.zip is never modified.

    Returns:

        shape
        dtype
        crs
        transform
        unique_values
        pixel_counts
        sargassum_pixels
    """

    TEMP_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Make temporary filename unique enough for this audit.
    temp_name = (
        str(abs(hash(member_name)))
        + "_"
        + Path(member_name).name
    )

    temp_path = (
        TEMP_DIR
        / temp_name
    )

    # --------------------------------------------------------------
    # Extract ONLY the current mask.
    # --------------------------------------------------------------

    with zip_file.open(
        member_name
    ) as src_file:

        with open(
            temp_path,
            "wb"
        ) as dst_file:

            while True:

                chunk = src_file.read(
                    1024 * 1024
                )

                if not chunk:
                    break

                dst_file.write(
                    chunk
                )

    try:

        with rasterio.open(
            temp_path
        ) as src:

            array = src.read(
                1
            )

            unique, counts = np.unique(
                array,
                return_counts=True
            )

            pixel_counts = {}

            for value, count in zip(
                unique,
                counts
            ):

                class_value = safe_int_or_float(
                    value
                )

                pixel_counts[
                    str(class_value)
                ] = int(count)

            # ------------------------------------------------------
            # Count ONLY real class IDs 2 and 3.
            # ------------------------------------------------------

            sargassum_pixels = 0

            for class_id in SARGASSUM_CLASSES:

                sargassum_pixels += int(
                    np.sum(
                        array == class_id
                    )
                )

            result = {

                "shape": [
                    int(array.shape[0]),
                    int(array.shape[1]),
                ],

                "dtype": str(
                    array.dtype
                ),

                "crs": str(
                    src.crs
                ),

                "transform": [
                    float(src.transform.a),
                    float(src.transform.b),
                    float(src.transform.c),
                    float(src.transform.d),
                    float(src.transform.e),
                    float(src.transform.f),
                ],

                "unique_values": [
                    safe_int_or_float(x)
                    for x in unique
                ],

                "pixel_counts":
                    pixel_counts,

                "sargassum_pixels":
                    int(sargassum_pixels),
            }

            return result

    finally:

        try:

            temp_path.unlink()

        except Exception:

            pass


# ======================================================================
# MAIN
# ======================================================================

def main():

    print_header(
        "SARGAWATCH STEP 61"
    )

    print(
        "MARIDA REAL LABEL AUDIT"
    )

    print()

    print(
        "SCIENTIFIC SAFETY MODE"
    )

    print()

    print(
        "  READ-ONLY AUDIT"
    )

    print(
        "  NO NEW LABELS"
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
        "Absence of a Sargassum annotation is NOT treated"
    )

    print(
        "as a verified Sargassum-negative observation."
    )

    # ==================================================================
    # 1. CHECK MARIDA ZIP
    # ==================================================================

    print_header(
        "1. CHECKING MARIDA ZIP"
    )

    if not MARIDA_ZIP.exists():

        print(
            "FAIL: MARIDA.zip not found."
        )

        print()

        print(
            "Expected:"
        )

        print(
            MARIDA_ZIP
        )

        sys.exit(1)

    print(
        "PASS: MARIDA.zip found."
    )

    print()

    print(
        "Path:"
    )

    print(
        MARIDA_ZIP
    )

    zip_size = (
        MARIDA_ZIP.stat().st_size
    )

    print()

    print(
        "ZIP size:"
    )

    print(
        f"{zip_size:,} bytes"
    )

    # ==================================================================
    # 2. OPEN ZIP
    # ==================================================================

    print_header(
        "2. OPENING MARIDA ZIP"
    )

    try:

        z = zipfile.ZipFile(
            MARIDA_ZIP,
            "r"
        )

        bad_member = z.testzip()

        if bad_member is not None:

            print(
                "FAIL: ZIP CRC/integrity problem."
            )

            print(
                "Bad member:",
                bad_member
            )

            z.close()

            sys.exit(1)

        print(
            "PASS: ZIP opened successfully."
        )

        print(
            "PASS: ZIP CRC test completed."
        )

    except Exception as exc:

        print(
            "FAIL: Could not open MARIDA.zip"
        )

        print(
            "Error:",
            exc
        )

        sys.exit(1)

    # ==================================================================
    # 3. INVENTORY
    # ==================================================================

    print_header(
        "3. MARIDA ZIP INVENTORY"
    )

    members = z.namelist()

    normalized_members = {
        normalize_zip_path(name): name
        for name in members
    }

    classification_masks = [
        name
        for name in members
        if normalize_zip_path(
            name
        ).lower().endswith(
            "_cl.tif"
        )
    ]

    image_patches = [
        name
        for name in members
        if (
            normalize_zip_path(
                name
            ).lower().endswith(
                ".tif"
            )
            and not normalize_zip_path(
                name
            ).lower().endswith(
                "_cl.tif"
            )
            and not normalize_zip_path(
                name
            ).lower().endswith(
                "_conf.tif"
            )
        )
    ]

    confidence_masks = [
        name
        for name in members
        if normalize_zip_path(
            name
        ).lower().endswith(
            "_conf.tif"
        )
    ]

    print(
        "Total ZIP members:",
        len(members)
    )

    print()

    print(
        "Image patches:",
        len(image_patches)
    )

    print(
        "Classification masks:",
        len(classification_masks)
    )

    print(
        "Confidence masks:",
        len(confidence_masks)
    )

    # ==================================================================
    # 4. REQUIRED FILES
    # ==================================================================

    print_header(
        "4. REQUIRED MARIDA FILES"
    )

    required_files = [
        "labels_mapping.txt",
        "splits/train_X.txt",
        "splits/val_X.txt",
        "splits/test_X.txt",
    ]

    required_status = {}

    for required in required_files:

        found = (
            required
            in normalized_members
        )

        required_status[
            required
        ] = found

        if found:

            print(
                "PASS:",
                required
            )

        else:

            print(
                "FAIL:",
                required
            )

    # ==================================================================
    # 5. READ LABEL MAPPING
    # ==================================================================

    print_header(
        "5. READING labels_mapping.txt"
    )

    labels_mapping = (
        parse_labels_mapping(z)
    )

    print(
        "Mapping entries:",
        len(labels_mapping)
    )

    if labels_mapping:

        print(
            "PASS: labels_mapping.txt "
            "successfully read."
        )

        print()

        print(
            "First 5 mapping entries:"
        )

        for i, (
            patch,
            vector
        ) in enumerate(
            labels_mapping.items()
        ):

            if i >= 5:
                break

            print()

            print(
                "Patch:",
                patch
            )

            print(
                "Vector:",
                vector
            )

    else:

        print(
            "WARNING: No mapping entries found."
        )

    # ==================================================================
    # 6. READ SPLITS
    # ==================================================================

    print_header(
        "6. READING TRAIN / VALIDATION / TEST SPLITS"
    )

    train_list = read_split_file(
        z,
        "splits/train_X.txt"
    )

    val_list = read_split_file(
        z,
        "splits/val_X.txt"
    )

    test_list = read_split_file(
        z,
        "splits/test_X.txt"
    )

    print(
        "Raw train entries:",
        len(train_list)
    )

    print(
        "Raw validation entries:",
        len(val_list)
    )

    print(
        "Raw test entries:",
        len(test_list)
    )

    # ==================================================================
    # 7. BUILD REAL IMAGE INDEX
    # ==================================================================

    print_header(
        "7. BUILDING REAL PATCH / IMAGE INDEX"
    )

    image_index, duplicate_images = (
        build_canonical_index(
            image_patches
        )
    )

    print(
        "Normalized image patches:",
        len(image_index)
    )

    print(
        "Duplicate canonical image names:",
        len(duplicate_images)
    )

    if duplicate_images:

        print()

        print(
            "WARNING: Duplicate canonical "
            "image names detected."
        )

        for key in list(
            duplicate_images.keys()
        )[:10]:

            print(
                "  ",
                key
            )

    # ==================================================================
    # 8. RESOLVE SPLITS
    # ==================================================================

    print_header(
        "8. RESOLVING TRAIN / VALIDATION / TEST PATCHES"
    )

    (
        train_resolved,
        train_unresolved,
        train_methods,
    ) = resolve_split_entries(
        train_list,
        image_index
    )

    (
        val_resolved,
        val_unresolved,
        val_methods,
    ) = resolve_split_entries(
        val_list,
        image_index
    )

    (
        test_resolved,
        test_unresolved,
        test_methods,
    ) = resolve_split_entries(
        test_list,
        image_index
    )

    print(
        "Resolved train patches:",
        len(train_resolved)
    )

    print(
        "Resolved validation patches:",
        len(val_resolved)
    )

    print(
        "Resolved test patches:",
        len(test_resolved)
    )

    print()

    print(
        "Unresolved train entries:",
        len(train_unresolved)
    )

    print(
        "Unresolved validation entries:",
        len(val_unresolved)
    )

    print(
        "Unresolved test entries:",
        len(test_unresolved)
    )

    print()

    print(
        "Train matching methods:",
        train_methods
    )

    print(
        "Validation matching methods:",
        val_methods
    )

    print(
        "Test matching methods:",
        test_methods
    )

    if train_unresolved:

        print()

        print(
            "First unresolved train entries:"
        )

        for item in train_unresolved[:10]:

            print(
                "  ",
                item
            )

    if val_unresolved:

        print()

        print(
            "First unresolved validation entries:"
        )

        for item in val_unresolved[:10]:

            print(
                "  ",
                item
            )

    if test_unresolved:

        print()

        print(
            "First unresolved test entries:"
        )

        for item in test_unresolved[:10]:

            print(
                "  ",
                item
            )

    # ==================================================================
    # 9. TRAIN / VALIDATION / TEST OVERLAP
    # ==================================================================

    print_header(
        "9. TRAIN / VALIDATION / TEST OVERLAP AUDIT"
    )

    train_set = set(
        train_resolved
    )

    val_set = set(
        val_resolved
    )

    test_set = set(
        test_resolved
    )

    train_val_overlap = (
        train_set.intersection(
            val_set
        )
    )

    train_test_overlap = (
        train_set.intersection(
            test_set
        )
    )

    val_test_overlap = (
        val_set.intersection(
            test_set
        )
    )

    print(
        "Train ∩ Validation:",
        len(train_val_overlap)
    )

    print(
        "Train ∩ Test:",
        len(train_test_overlap)
    )

    print(
        "Validation ∩ Test:",
        len(val_test_overlap)
    )

    if (
        len(train_val_overlap) == 0
        and len(train_test_overlap) == 0
        and len(val_test_overlap) == 0
    ):

        print()

        print(
            "PASS: No patch-name overlap detected."
        )

    else:

        print()

        print(
            "WARNING: Split overlap detected."
        )

    # ==================================================================
    # 10. BUILD MASK INDEX
    # ==================================================================

    print_header(
        "10. BUILDING REAL PATCH / MASK INDEX"
    )

    mask_index, duplicate_masks = (
        build_canonical_index(
            classification_masks
        )
    )

    print(
        "Normalized classification masks:",
        len(mask_index)
    )

    print(
        "Duplicate canonical mask names:",
        len(duplicate_masks)
    )

    if duplicate_masks:

        print()

        print(
            "WARNING: Duplicate canonical "
            "mask names detected."
        )

        for key in list(
            duplicate_masks.keys()
        )[:10]:

            print(
                "  ",
                key
            )

    # ==================================================================
    # 11. PATCH NAME CONSISTENCY AUDIT
    # ==================================================================

    print_header(
        "11. PATCH NAME CONSISTENCY AUDIT"
    )

    image_keys = set(
        image_index.keys()
    )

    mask_keys = set(
        mask_index.keys()
    )

    mapping_keys = {
        canonical_patch_name(
            key
        )
        for key in labels_mapping.keys()
    }

    split_keys = (
        train_set
        | val_set
        | test_set
    )

    images_without_mask = (
        image_keys - mask_keys
    )

    masks_without_image = (
        mask_keys - image_keys
    )

    mapping_without_mask = (
        mapping_keys - mask_keys
    )

    masks_without_mapping = (
        mask_keys - mapping_keys
    )

    mapping_without_image = (
        mapping_keys - image_keys
    )

    images_without_mapping = (
        image_keys - mapping_keys
    )

    split_without_image = (
        split_keys - image_keys
    )

    images_not_in_split = (
        image_keys - split_keys
    )

    print(
        "Image canonical names:",
        len(image_keys)
    )

    print(
        "Classification mask canonical names:",
        len(mask_keys)
    )

    print(
        "labels_mapping canonical names:",
        len(mapping_keys)
    )

    print(
        "Train/Val/Test unique canonical names:",
        len(split_keys)
    )

    print()

    print(
        "Images without classification mask:",
        len(images_without_mask)
    )

    print(
        "Classification masks without image:",
        len(masks_without_image)
    )

    print(
        "Mapping entries without classification mask:",
        len(mapping_without_mask)
    )

    print(
        "Classification masks without mapping entry:",
        len(masks_without_mapping)
    )

    print(
        "Mapping entries without image:",
        len(mapping_without_image)
    )

    print(
        "Images without mapping entry:",
        len(images_without_mapping)
    )

    print(
        "Split entries without image:",
        len(split_without_image)
    )

    print(
        "Images not present in any split:",
        len(images_not_in_split)
    )

    consistency_ok = (
        len(images_without_mask) == 0
        and len(masks_without_image) == 0
        and len(mapping_without_mask) == 0
        and len(masks_without_mapping) == 0
        and len(mapping_without_image) == 0
        and len(images_without_mapping) == 0
        and len(split_without_image) == 0
        and len(images_not_in_split) == 0
    )

    if consistency_ok:

        print()

        print(
            "PASS: All real image, mask, mapping, "
            "and split names resolve consistently."
        )

    else:

        print()

        print(
            "WARNING: One or more patch-name "
            "consistency differences remain."
        )

    # ==================================================================
    # 12. REAL CLASSIFICATION MASK AUDIT
    # ==================================================================

    print_header(
        "12. REAL CLASSIFICATION MASK AUDIT"
    )

    print(
        "Classification masks to inspect:",
        len(classification_masks)
    )

    patch_results = []

    global_pixel_counts = Counter()

    patches_with_sargassum = 0

    patches_without_sargassum = 0

    invalid_mask_count = 0

    shape_counter = Counter()

    dtype_counter = Counter()

    crs_counter = Counter()

    transform_counter = Counter()

    unknown_class_ids = set()

    # ==================================================================
    # LOOP THROUGH REAL MASKS
    # ==================================================================

    for index, member_name in enumerate(
        classification_masks,
        start=1
    ):

        clean_name = (
            normalize_zip_path(
                member_name
            )
        )

        patch_name = (
            Path(clean_name).name
        )

        canonical_key = (
            canonical_patch_name(
                patch_name
            )
        )

        print(
            f"\rInspecting mask "
            f"{index}/{len(classification_masks)}",
            end="",
            flush=True
        )

        try:

            result = mask_class_counts(
                z,
                member_name
            )

            pixel_counts = (
                result["pixel_counts"]
            )

            # ----------------------------------------------------------
            # GLOBAL PIXEL COUNTS
            # ----------------------------------------------------------

            for class_value, count in (
                pixel_counts.items()
            ):

                global_pixel_counts[
                    class_value
                ] += count

            # ----------------------------------------------------------
            # CLASS-ID AUDIT
            # ----------------------------------------------------------

            for value in (
                result["unique_values"]
            ):

                numeric_value = float(
                    value
                )

                if numeric_value.is_integer():

                    class_id = int(
                        numeric_value
                    )

                    # 0 is allowed as background/unlabeled.
                    if (
                        class_id != 0
                        and class_id
                        not in EXPECTED_CLASS_IDS
                    ):

                        unknown_class_ids.add(
                            class_id
                        )

            # ----------------------------------------------------------
            # SARGASSUM PRESENCE
            # ----------------------------------------------------------

            sargassum_pixel_count = (
                result[
                    "sargassum_pixels"
                ]
            )

            contains_sargassum = (
                sargassum_pixel_count > 0
            )

            if contains_sargassum:

                patches_with_sargassum += 1

            else:

                patches_without_sargassum += 1

            # ----------------------------------------------------------
            # STRUCTURE
            # ----------------------------------------------------------

            shape = tuple(
                result["shape"]
            )

            shape_counter[
                shape
            ] += 1

            dtype_counter[
                result["dtype"]
            ] += 1

            crs_counter[
                result["crs"]
            ] += 1

            transform_key = tuple(
                result["transform"]
            )

            transform_counter[
                transform_key
            ] += 1

            # ----------------------------------------------------------
            # SPLIT
            # ----------------------------------------------------------

            if canonical_key in train_set:

                split = "train"

            elif canonical_key in val_set:

                split = "validation"

            elif canonical_key in test_set:

                split = "test"

            else:

                split = "not_listed"

            # ----------------------------------------------------------
            # PATCH RESULT
            # ----------------------------------------------------------

            patch_results.append(
                {
                    "patch": patch_name,

                    "canonical_key":
                        canonical_key,

                    "mask": clean_name,

                    "shape":
                        result["shape"],

                    "dtype":
                        result["dtype"],

                    "crs":
                        result["crs"],

                    "transform":
                        result["transform"],

                    "unique_values":
                        result["unique_values"],

                    "pixel_counts":
                        result["pixel_counts"],

                    "sargassum_pixels":
                        sargassum_pixel_count,

                    "contains_sargassum":
                        contains_sargassum,

                    "split":
                        split,
                }
            )

        except Exception as exc:

            invalid_mask_count += 1

            patch_results.append(
                {
                    "patch":
                        patch_name,

                    "canonical_key":
                        canonical_key,

                    "mask":
                        clean_name,

                    "error":
                        str(exc),

                    "split":
                        (
                            "train"
                            if canonical_key
                            in train_set
                            else
                            "validation"
                            if canonical_key
                            in val_set
                            else
                            "test"
                            if canonical_key
                            in test_set
                            else
                            "not_listed"
                        ),
                }
            )

    print()

    # ==================================================================
    # 13. REAL CLASS PIXEL STATISTICS
    # ==================================================================

    print_header(
        "13. REAL CLASS PIXEL STATISTICS"
    )

    total_pixels = sum(
        global_pixel_counts.values()
    )

    print(
        "Total mask pixels:",
        f"{total_pixels:,}"
    )

    print()

    print(
        f"{'Class':<8}"
        f"{'Name':<35}"
        f"{'Pixels':>18}"
        f"{'Percentage':>15}"
    )

    print(
        "-" * 78
    )

    for class_value in sorted(
        global_pixel_counts,
        key=lambda x: float(x)
    ):

        count = (
            global_pixel_counts[
                class_value
            ]
        )

        numeric_value = float(
            class_value
        )

        if numeric_value.is_integer():

            class_id = int(
                numeric_value
            )

            if class_id == 0:

                class_name = (
                    "Background / Unlabeled / "
                    "No MARIDA class"
                )

            else:

                class_name = (
                    MARIDA_CLASSES.get(
                        class_id,
                        "Unknown / not mapped"
                    )
                )

        else:

            class_id = numeric_value

            class_name = (
                "Unknown / not mapped"
            )

        percentage = (
            (
                count
                / total_pixels
                * 100
            )
            if total_pixels > 0
            else 0
        )

        print(
            f"{str(class_id):<8}"
            f"{class_name:<35}"
            f"{count:>18,}"
            f"{percentage:>14.4f}%"
        )

    # ==================================================================
    # 14. REAL SARGASSUM ANNOTATION STATISTICS
    # ==================================================================

    print_header(
        "14. REAL SARGASSUM ANNOTATION STATISTICS"
    )

    print(
        "Sargassum classes inspected:"
    )

    for class_id, class_name in (
        SARGASSUM_CLASSES.items()
    ):

        print(
            f"  Class {class_id}: "
            f"{class_name}"
        )

    dense_pixels = int(
        global_pixel_counts.get(
            "2",
            0
        )
    )

    sparse_pixels = int(
        global_pixel_counts.get(
            "3",
            0
        )
    )

    total_sargassum_pixels = (
        dense_pixels
        + sparse_pixels
    )

    print()

    print(
        "Dense Sargassum pixels:",
        f"{dense_pixels:,}"
    )

    print(
        "Sparse Sargassum pixels:",
        f"{sparse_pixels:,}"
    )

    print(
        "Total Dense + Sparse "
        "Sargassum pixels:",
        f"{total_sargassum_pixels:,}"
    )

    print()

    print(
        "Patches containing observed "
        "Sargassum annotation:",
        patches_with_sargassum
    )

    print(
        "Patches with no observed "
        "Sargassum pixels:",
        patches_without_sargassum
    )

    print(
        "Total classification masks:",
        len(classification_masks)
    )

    if len(classification_masks) > 0:

        observed_percentage = (
            patches_with_sargassum
            / len(classification_masks)
            * 100
        )

    else:

        observed_percentage = 0.0

    print(
        f"Observed-Sargassum patch percentage: "
        f"{observed_percentage:.2f}%"
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "The patches without observed Sargassum pixels"
    )

    print(
        "are NOT declared verified Sargassum negatives."
    )

    # ==================================================================
    # 15. MASK STRUCTURE
    # ==================================================================

    print_header(
        "15. MASK STRUCTURE"
    )

    print(
        "Shapes:"
    )

    for shape, count in sorted(
        shape_counter.items()
    ):

        print(
            f"  {shape}: {count}"
        )

    print()

    print(
        "Data types:"
    )

    for dtype, count in sorted(
        dtype_counter.items()
    ):

        print(
            f"  {dtype}: {count}"
        )

    print()

    print(
        "CRS values:"
    )

    for crs, count in sorted(
        crs_counter.items()
    ):

        print(
            f"  {crs}: {count}"
        )

    print()

    print(
        "Unique transforms:",
        len(transform_counter)
    )

    print()

    print(
        "Unknown/unexpected mask class IDs:",
        sorted(
            unknown_class_ids
        )
    )

    print()

    print(
        "Mask errors:",
        invalid_mask_count
    )

    # ==================================================================
    # 16. LABEL MAPPING SANITY AUDIT
    # ==================================================================

    print_header(
        "16. LABEL MAPPING SANITY AUDIT"
    )

    print(
        "Mapping entries:",
        len(labels_mapping)
    )

    vector_length_counter = Counter()

    invalid_mapping_vectors = []

    mapping_canonical_keys = set()

    for patch, vector in (
        labels_mapping.items()
    ):

        canonical_key = (
            canonical_patch_name(
                patch
            )
        )

        mapping_canonical_keys.add(
            canonical_key
        )

        if isinstance(
            vector,
            list
        ):

            length = len(vector)

        else:

            length = -1

        vector_length_counter[
            length
        ] += 1

        valid = (
            isinstance(
                vector,
                list
            )
            and len(vector) == 15
            and all(
                value in (0, 1)
                for value in vector
            )
        )

        if not valid:

            invalid_mapping_vectors.append(
                {
                    "patch":
                        patch,

                    "canonical_key":
                        canonical_key,

                    "vector":
                        vector,
                }
            )

    print()

    print(
        "Vector length distribution:"
    )

    for length, count in sorted(
        vector_length_counter.items()
    ):

        print(
            f"  Length {length}: {count}"
        )

    print()

    print(
        "Invalid mapping vectors:",
        len(invalid_mapping_vectors)
    )

    if len(
        invalid_mapping_vectors
    ) == 0:

        print(
            "PASS: All mapping vectors "
            "have valid structure."
        )

    else:

        print(
            "WARNING: Invalid mapping vectors detected."
        )

    # ==================================================================
    # 17. SARGASSUM ANNOTATION BY SPLIT
    # ==================================================================

    print_header(
        "17. SARGASSUM ANNOTATION BY SPLIT"
    )

    observed_by_split = Counter()

    no_sargassum_by_split = Counter()

    for row in patch_results:

        split = row.get(
            "split",
            "not_listed"
        )

        if row.get(
            "contains_sargassum",
            False
        ):

            observed_by_split[
                split
            ] += 1

        else:

            no_sargassum_by_split[
                split
            ] += 1

    print(
        "Observed Sargassum annotations:"
    )

    for split_name in (
        "train",
        "validation",
        "test",
        "not_listed",
    ):

        print(
            f"  {split_name}: "
            f"{observed_by_split.get(split_name, 0)}"
        )

    print()

    print(
        "No observed Sargassum pixels:"
    )

    for split_name in (
        "train",
        "validation",
        "test",
        "not_listed",
    ):

        print(
            f"  {split_name}: "
            f"{no_sargassum_by_split.get(split_name, 0)}"
        )

    # ==================================================================
    # 18. FINAL SPLIT CONSISTENCY
    # ==================================================================

    print_header(
        "18. FINAL SPLIT CONSISTENCY"
    )

    total_resolved = (
        len(train_set)
        + len(val_set)
        + len(test_set)
    )

    print(
        "Train resolved:",
        len(train_set),
        "/",
        len(train_list)
    )

    print(
        "Validation resolved:",
        len(val_set),
        "/",
        len(val_list)
    )

    print(
        "Test resolved:",
        len(test_set),
        "/",
        len(test_list)
    )

    print()

    print(
        "Total unique split patches:",
        total_resolved
    )

    print(
        "Total real image patches:",
        len(image_keys)
    )

    if (
        len(train_unresolved) == 0
        and len(val_unresolved) == 0
        and len(test_unresolved) == 0
        and total_resolved == len(image_keys)
    ):

        print()

        print(
            "PASS: Every real MARIDA image "
            "is assigned to exactly one split."
        )

    else:

        print()

        print(
            "WARNING: Split coverage does not "
            "exactly match image coverage."
        )

    # ==================================================================
    # 19. SAVE PATCH AUDIT CSV
    # ==================================================================

    print_header(
        "19. SAVING PATCH AUDIT CSV"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "patch",
        "canonical_key",
        "mask",
        "shape",
        "dtype",
        "crs",
        "transform",
        "unique_values",
        "pixel_counts",
        "sargassum_pixels",
        "contains_sargassum",
        "split",
        "error",
    ]

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for row in patch_results:

            writer.writerow(
                {
                    "patch":
                        row.get(
                            "patch",
                            ""
                        ),

                    "canonical_key":
                        row.get(
                            "canonical_key",
                            ""
                        ),

                    "mask":
                        row.get(
                            "mask",
                            ""
                        ),

                    "shape":
                        row.get(
                            "shape",
                            ""
                        ),

                    "dtype":
                        row.get(
                            "dtype",
                            ""
                        ),

                    "crs":
                        row.get(
                            "crs",
                            ""
                        ),

                    "transform":
                        row.get(
                            "transform",
                            ""
                        ),

                    "unique_values":
                        row.get(
                            "unique_values",
                            ""
                        ),

                    "pixel_counts":
                        row.get(
                            "pixel_counts",
                            ""
                        ),

                    "sargassum_pixels":
                        row.get(
                            "sargassum_pixels",
                            ""
                        ),

                    "contains_sargassum":
                        row.get(
                            "contains_sargassum",
                            ""
                        ),

                    "split":
                        row.get(
                            "split",
                            ""
                        ),

                    "error":
                        row.get(
                            "error",
                            ""
                        ),
                }
            )

    print(
        "PASS: Patch audit CSV saved."
    )

    print()

    print(
        OUTPUT_CSV
    )

    # ==================================================================
    # 20. BUILD FINAL JSON AUDIT
    # ==================================================================

    print_header(
        "20. BUILDING FINAL STEP 61 AUDIT JSON"
    )

    full_consistency_ok = (
        len(image_keys) == 1381
        and len(mask_keys) == 1381
        and len(mapping_keys) == 1381
        and len(split_keys) == 1381
        and len(images_without_mask) == 0
        and len(masks_without_image) == 0
        and len(mapping_without_mask) == 0
        and len(masks_without_mapping) == 0
        and len(mapping_without_image) == 0
        and len(images_without_mapping) == 0
        and len(split_without_image) == 0
        and len(images_not_in_split) == 0
        and len(train_unresolved) == 0
        and len(val_unresolved) == 0
        and len(test_unresolved) == 0
        and len(train_val_overlap) == 0
        and len(train_test_overlap) == 0
        and len(val_test_overlap) == 0
        and invalid_mask_count == 0
        and len(invalid_mapping_vectors) == 0
        and len(unknown_class_ids) == 0
    )

    audit = {

        "step": 61,

        "name":
            "MARIDA REAL LABEL AUDIT",

        "scientific_safety": {

            "read_only":
                True,

            "new_labels_created":
                False,

            "existing_labels_modified":
                False,

            "negative_labels_created":
                False,

            "synthetic_values":
                False,

            "imputation":
                False,

            "interpolation":
                False,

            "spatial_averaging":
                False,

            "temporal_interpolation":
                False,

            "splits_modified":
                False,

            "ml_training":
                False,
        },

        "source": {

            "file":
                str(MARIDA_ZIP),

            "size_bytes":
                int(zip_size),
        },

        "zip_inventory": {

            "total_members":
                len(members),

            "image_patches":
                len(image_patches),

            "classification_masks":
                len(classification_masks),

            "confidence_masks":
                len(confidence_masks),
        },

        "required_files":
            required_status,

        "canonical_matching": {

            "description":
                "Internal filename comparison only. "
                "No source files were renamed.",

            "s2_prefix_removed_for_matching":
                True,

            "extension_removed_for_matching":
                True,

            "classification_suffix_removed_for_matching":
                True,

            "confidence_suffix_removed_for_matching":
                True,
        },

        "labels_mapping": {

            "entries":
                len(labels_mapping),

            "canonical_entries":
                len(mapping_keys),

            "entries_without_mask":
                len(mapping_without_mask),

            "masks_without_mapping":
                len(masks_without_mapping),

            "entries_without_image":
                len(mapping_without_image),

            "invalid_vectors":
                len(invalid_mapping_vectors),

            "vector_length_distribution":
                {
                    str(k): int(v)
                    for k, v
                    in vector_length_counter.items()
                },
        },

        "splits": {

            "raw_train":
                len(train_list),

            "raw_validation":
                len(val_list),

            "raw_test":
                len(test_list),

            "resolved_train":
                len(train_set),

            "resolved_validation":
                len(val_set),

            "resolved_test":
                len(test_set),

            "unresolved_train":
                len(train_unresolved),

            "unresolved_validation":
                len(val_unresolved),

            "unresolved_test":
                len(test_unresolved),

            "train_validation_overlap":
                len(train_val_overlap),

            "train_test_overlap":
                len(train_test_overlap),

            "validation_test_overlap":
                len(val_test_overlap),

            "images_not_in_split":
                len(images_not_in_split),
        },

        "patch_consistency": {

            "image_keys":
                len(image_keys),

            "mask_keys":
                len(mask_keys),

            "mapping_keys":
                len(mapping_keys),

            "split_keys":
                len(split_keys),

            "images_without_mask":
                len(images_without_mask),

            "masks_without_image":
                len(masks_without_image),

            "mapping_without_mask":
                len(mapping_without_mask),

            "masks_without_mapping":
                len(masks_without_mapping),

            "mapping_without_image":
                len(mapping_without_image),

            "images_without_mapping":
                len(images_without_mapping),

            "split_without_image":
                len(split_without_image),

            "images_not_in_split":
                len(images_not_in_split),
        },

        "classification_masks": {

            "total":
                len(classification_masks),

            "errors":
                invalid_mask_count,

            "shapes":
                {
                    str(k): int(v)
                    for k, v
                    in shape_counter.items()
                },

            "dtypes":
                {
                    str(k): int(v)
                    for k, v
                    in dtype_counter.items()
                },

            "crs":
                {
                    str(k): int(v)
                    for k, v
                    in crs_counter.items()
                },

            "unique_transforms":
                len(transform_counter),

            "unknown_class_ids":
                sorted(
                    unknown_class_ids
                ),
        },

        "classes":
            {
                str(k): v
                for k, v
                in MARIDA_CLASSES.items()
            },

        "global_pixel_counts":
            {
                str(k): int(v)
                for k, v
                in global_pixel_counts.items()
            },

        "sargassum_audit": {

            "classes":
                {
                    str(k): v
                    for k, v
                    in SARGASSUM_CLASSES.items()
                },

            "dense_sargassum_pixels":
                dense_pixels,

            "sparse_sargassum_pixels":
                sparse_pixels,

            "total_sargassum_pixels":
                total_sargassum_pixels,

            "patches_with_sargassum":
                int(
                    patches_with_sargassum
                ),

            "patches_without_sargassum":
                int(
                    patches_without_sargassum
                ),

            "observed_sargassum_patch_percentage":
                float(
                    observed_percentage
                ),

            "negative_interpretation":
                "Patches without Sargassum annotation "
                "are NOT treated as verified negatives.",
        },

        "final_consistency":
            {
                "all_checks_pass":
                    bool(
                        full_consistency_ok
                    )
            },

        "output_files": {

            "patch_audit_csv":
                str(OUTPUT_CSV),

            "audit_json":
                str(OUTPUT_JSON),
        },
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as json_file:

        json.dump(
            audit,
            json_file,
            indent=2
        )

    print(
        "PASS: Step 61 JSON audit saved."
    )

    print()

    print(
        OUTPUT_JSON
    )

    # ==================================================================
    # 21. CLEAN TEMPORARY DIRECTORY
    # ==================================================================

    try:

        if TEMP_DIR.exists():

            shutil.rmtree(
                TEMP_DIR,
                ignore_errors=True
            )

    except Exception:

        pass

    # ==================================================================
    # 22. FINAL STATUS
    # ==================================================================

    print_header(
        "STEP 61 FINAL STATUS"
    )

    if full_consistency_ok:

        print(
            "PASS: MARIDA REAL LABEL AUDIT "
            "COMPLETED WITHOUT STRUCTURAL WARNINGS."
        )

    else:

        print(
            "WARNING: MARIDA AUDIT COMPLETED "
            "WITH STRUCTURAL WARNINGS."
        )

    print()

    print(
        "Real image patches:",
        len(image_keys)
    )

    print(
        "Real classification masks:",
        len(mask_keys)
    )

    print(
        "Real labels_mapping entries:",
        len(mapping_keys)
    )

    print()

    print(
        "Patches containing observed Sargassum:",
        patches_with_sargassum
    )

    print(
        "Patches without observed Sargassum:",
        patches_without_sargassum
    )

    print()

    print(
        "Dense Sargassum pixels:",
        f"{dense_pixels:,}"
    )

    print(
        "Sparse Sargassum pixels:",
        f"{sparse_pixels:,}"
    )

    print(
        "Total Sargassum pixels:",
        f"{total_sargassum_pixels:,}"
    )

    print()

    print(
        "Split resolution:"
    )

    print(
        "  Train:",
        len(train_set),
        "/",
        len(train_list)
    )

    print(
        "  Validation:",
        len(val_set),
        "/",
        len(val_list)
    )

    print(
        "  Test:",
        len(test_set),
        "/",
        len(test_list)
    )

    print()

    print(
        "Train/Validation/Test overlap:"
    )

    print(
        "  Train ∩ Validation:",
        len(train_val_overlap)
    )

    print(
        "  Train ∩ Test:",
        len(train_test_overlap)
    )

    print(
        "  Validation ∩ Test:",
        len(val_test_overlap)
    )

    print()

    print(
        "Image/mask matching:"
    )

    print(
        "  Images without mask:",
        len(images_without_mask)
    )

    print(
        "  Masks without image:",
        len(masks_without_image)
    )

    print(
        "  Mapping without mask:",
        len(mapping_without_mask)
    )

    print(
        "  Masks without mapping:",
        len(masks_without_mapping)
    )

    print()

    print(
        "Mask errors:",
        invalid_mask_count
    )

    print(
        "Mapping vector errors:",
        len(invalid_mapping_vectors)
    )

    print(
        "Unknown class IDs:",
        len(unknown_class_ids)
    )

    print()

    print(
        "NO LABELS CREATED."
    )

    print(
        "NO LABELS MODIFIED."
    )

    print(
        "NO NEGATIVE LABELS CREATED."
    )

    print(
        "NO SYNTHETIC DATA."
    )

    print(
        "NO IMPUTATION."
    )

    print(
        "NO INTERPOLATION."
    )

    print(
        "NO SPATIAL AVERAGING."
    )

    print(
        "NO TEMPORAL INTERPOLATION."
    )

    print(
        "NO SPLITS MODIFIED."
    )

    print(
        "NO ML TRAINING."
    )

    print()

    print(
        "Audit JSON:"
    )

    print(
        OUTPUT_JSON
    )

    print()

    print(
        "Audit CSV:"
    )

    print(
        OUTPUT_CSV
    )

    print()

    print(
        "=" * 78
    )

    print(
        "END OF STEP 61"
    )

    print(
        "=" * 78
    )

    z.close()


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    main()
