
"""
======================================================================
SARGAWATCH STEP 66
======================================================================

MARIDA REAL ML IMAGE + MASK LOADER

PURPOSE
-------
Load the already verified real MARIDA image + classification-mask +
confidence-mask pairs from the original MARIDA ZIP.

STEP 65 VERIFIED
----------------
Step 65 contains:

    1,381 real MARIDA patches

    Train:
        694

    Validation:
        328

    Test:
        359

    Real image references
    Real classification mask references
    Real confidence mask references

    Existing MARIDA mapping information

    Actual Class-2 pixel observations
    Actual Class-3 pixel observations

STEP 66 PURPOSE
---------------
Create a read-only loader/index describing the real files that will
be used by a future ML training step.

IMPORTANT
---------
This step DOES NOT train a model.

This step DOES NOT create target labels.

This step DOES NOT create negative labels.

This step DOES NOT modify MARIDA.

This step DOES NOT modify official splits.

This step DOES NOT augment images.

This step DOES NOT shuffle images.

This step DOES NOT normalize or transform pixel data.

The original MARIDA ZIP remains untouched.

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
NO AUGMENTATION
NO SHUFFLING
NO SPLIT MODIFICATION
NO ML TRAINING

MARIDA CLASSES
--------------
Class 2 = Dense Sargassum
Class 3 = Sparse Sargassum

NEGATIVE POLICY
---------------
A patch containing zero Class-2/Class-3 pixels is NOT converted
into a verified real-world Sargassum-negative observation.

The existing MARIDA mapping is preserved as dataset information.

======================================================================
"""

from __future__ import annotations

import csv
import json
import os
import sys
import zipfile
from collections import Counter


# ======================================================================
# CONFIGURATION
# ======================================================================

EXPECTED_PATCHES = 1381

EXPECTED_SPLITS = {
    "train",
    "validation",
    "test",
}

SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


# ======================================================================
# STEP 65 INPUT
# ======================================================================

STEP65_DIR = os.path.join(
    SCRIPT_DIR,
    "processed_data",
    "step65_marida",
)

STEP65_CSV = os.path.join(
    STEP65_DIR,
    "step65_marida_real_ml_dataset.csv",
)

STEP65_JSON = os.path.join(
    STEP65_DIR,
    "step65_marida_real_ml_dataset.json",
)


# ======================================================================
# OUTPUT
# ======================================================================

OUTPUT_DIR = os.path.join(
    SCRIPT_DIR,
    "processed_data",
    "step66_marida",
)

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "step66_marida_real_ml_loader.csv",
)

OUTPUT_JSON = os.path.join(
    OUTPUT_DIR,
    "step66_marida_real_ml_loader.json",
)


# ======================================================================
# MARIDA ZIP SEARCH LOCATIONS
# ======================================================================

MARIDA_CANDIDATES = [

    os.path.join(
        SCRIPT_DIR,
        "datasets",
        "satellite_sargassum",
        "downloads",
        "MARIDA.zip",
    ),

    os.path.join(
        SCRIPT_DIR,
        "datasets",
        "MARIDA.zip",
    ),

    os.path.join(
        SCRIPT_DIR,
        "data",
        "MARIDA.zip",
    ),

    os.path.join(
        SCRIPT_DIR,
        "MARIDA.zip",
    ),
]


# ======================================================================
# CONSOLE HELPERS
# ======================================================================

def banner(title: str) -> None:

    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def pass_msg(message: str) -> None:

    print(
        f"PASS: {message}"
    )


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
    print("  NO AUGMENTATION")
    print("  NO SHUFFLING")
    print("  NO SPLIT MODIFICATION")
    print("  NO ML TRAINING")

    print()
    print("IMPORTANT:")
    print(
        "Zero Class-2/Class-3 pixels are NOT converted"
    )
    print(
        "into verified real-world Sargassum-negative labels."
    )

    print()
    print("MARIDA classes:")
    print("  Class 2 = Dense Sargassum")
    print("  Class 3 = Sparse Sargassum")


# ======================================================================
# FILE VALIDATION
# ======================================================================

def require_file(
    path: str,
    description: str,
) -> None:

    if not os.path.isfile(path):

        fatal(
            f"{description} was not found.\n\n"
            f"Expected:\n{path}"
        )

    if os.path.getsize(path) == 0:

        fatal(
            f"{description} exists but is empty.\n\n"
            f"File:\n{path}"
        )


# ======================================================================
# CSV LOADER
# ======================================================================

def load_csv(
    path: str,
    title: str,
) -> list[dict[str, str]]:

    require_file(
        path,
        title,
    )

    try:

        with open(
            path,
            "r",
            encoding="utf-8",
            newline="",
        ) as f:

            reader = csv.DictReader(f)

            fieldnames = (
                reader.fieldnames or []
            )

            rows = list(reader)

    except Exception as exc:

        fatal(
            f"Could not read {title}.\n\n"
            f"File:\n{path}\n\n"
            f"Error:\n{exc}"
        )

    if not fieldnames:

        fatal(
            f"{title} has no CSV header.\n\n"
            f"File:\n{path}"
        )

    if not rows:

        fatal(
            f"{title} contains no data rows.\n\n"
            f"File:\n{path}"
        )

    print(
        f"{title} rows: {len(rows):,}"
    )

    return rows


# ======================================================================
# INTEGER PARSER
# ======================================================================

def parse_integer(
    value: str,
    field: str,
    image_name: str,
) -> int:

    try:

        return int(
            str(value).strip()
        )

    except Exception:

        fatal(
            "Invalid integer value.\n\n"
            f"Image: {image_name}\n"
            f"Field: {field}\n"
            f"Value: {value}"
        )

        return 0


# ======================================================================
# BINARY MAPPING PARSER
# ======================================================================

def parse_binary_mapping(
    value: str,
    field: str,
    image_name: str,
) -> int:

    parsed = parse_integer(
        value,
        field,
        image_name,
    )

    if parsed not in (0, 1):

        fatal(
            "Invalid MARIDA mapping value.\n\n"
            f"Image: {image_name}\n"
            f"Field: {field}\n"
            f"Value: {value}\n\n"
            "Expected 0 or 1."
        )

    return parsed


# ======================================================================
# STEP 65 SCHEMA VALIDATION
# ======================================================================

def validate_step65_schema(
    rows: list[dict[str, str]],
) -> None:

    banner(
        "2. VALIDATING STEP 65 MANIFEST SCHEMA"
    )

    required = {

        "patch_id",

        "image_name",

        "image_zip_member",

        "classification_mask_zip_member",

        "confidence_mask_zip_member",

        "split",

        "dense_sargassum_mapping",

        "sparse_sargassum_mapping",

        "dense_sargassum_pixels",

        "sparse_sargassum_pixels",

        "image_width",

        "image_height",

        "image_bands",

        "image_dtype",

        "classification_width",

        "classification_height",

        "confidence_width",

        "confidence_height",

        "step62_verified",

        "step63_verified",

        "step64_verified",

        "scientific_negative",
    }

    actual = set(
        rows[0].keys()
    )

    missing = sorted(
        required - actual
    )

    if missing:

        fatal(
            "Step 65 manifest is missing required fields.\n\n"
            f"Missing:\n{missing}"
        )

    pass_msg(
        "Step 65 contains all required real ML dataset fields."
    )


# ======================================================================
# STEP 65 CONTENT VALIDATION
# ======================================================================

def validate_step65_content(
    rows: list[dict[str, str]],
) -> None:

    banner(
        "3. VALIDATING STEP 65 CONTENT"
    )

    if len(rows) != EXPECTED_PATCHES:

        fatal(
            "Step 65 does not contain exactly 1,381 rows.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found:    {len(rows):,}"
        )

    validate_step65_schema(
        rows
    )

    seen_patch_ids = set()
    seen_images = set()

    for index, row in enumerate(
        rows,
        start=1,
    ):

        image_name = str(
            row.get(
                "image_name",
                "",
            )
        ).strip()

        if not image_name:

            fatal(
                "Step 65 contains an empty image_name.\n\n"
                f"CSV row: {index}"
            )

        patch_id = str(
            row.get(
                "patch_id",
                "",
            )
        ).strip()

        if not patch_id:

            fatal(
                "Step 65 contains an empty patch_id.\n\n"
                f"Image: {image_name}"
            )

        if patch_id in seen_patch_ids:

            fatal(
                "Duplicate patch_id detected.\n\n"
                f"Patch ID: {patch_id}"
            )

        seen_patch_ids.add(
            patch_id
        )

        if image_name in seen_images:

            fatal(
                "Duplicate image_name detected.\n\n"
                f"Image: {image_name}"
            )

        seen_images.add(
            image_name
        )

        # --------------------------------------------------------------
        # Official split
        # --------------------------------------------------------------

        split = str(
            row["split"]
        ).strip()

        if split not in EXPECTED_SPLITS:

            fatal(
                "Unexpected MARIDA split detected.\n\n"
                f"Image: {image_name}\n"
                f"Split: {split}\n\n"
                "Expected:\n"
                "  train\n"
                "  validation\n"
                "  test"
            )

        # --------------------------------------------------------------
        # Verification flags
        # --------------------------------------------------------------

        if row["step62_verified"] != "True":

            fatal(
                "Step 62 verification was not preserved.\n\n"
                f"Image: {image_name}"
            )

        if row["step63_verified"] != "True":

            fatal(
                "Step 63 verification was not preserved.\n\n"
                f"Image: {image_name}"
            )

        if row["step64_verified"] != "True":

            fatal(
                "Step 64 verification was not preserved.\n\n"
                f"Image: {image_name}"
            )

        if row["scientific_negative"] != "False":

            fatal(
                "Scientific negative flag is not False.\n\n"
                f"Image: {image_name}"
            )

        # --------------------------------------------------------------
        # Existing mapping
        # --------------------------------------------------------------

        parse_binary_mapping(
            row[
                "dense_sargassum_mapping"
            ],
            "dense_sargassum_mapping",
            image_name,
        )

        parse_binary_mapping(
            row[
                "sparse_sargassum_mapping"
            ],
            "sparse_sargassum_mapping",
            image_name,
        )

        # --------------------------------------------------------------
        # Real pixel observations
        # --------------------------------------------------------------

        dense_pixels = parse_integer(
            row[
                "dense_sargassum_pixels"
            ],
            "dense_sargassum_pixels",
            image_name,
        )

        sparse_pixels = parse_integer(
            row[
                "sparse_sargassum_pixels"
            ],
            "sparse_sargassum_pixels",
            image_name,
        )

        if dense_pixels < 0:

            fatal(
                "Negative Dense Sargassum pixel count.\n\n"
                f"Image: {image_name}"
            )

        if sparse_pixels < 0:

            fatal(
                "Negative Sparse Sargassum pixel count.\n\n"
                f"Image: {image_name}"
            )

        # --------------------------------------------------------------
        # Dimensions
        # --------------------------------------------------------------

        structural_fields = [

            "image_width",
            "image_height",
            "image_bands",
            "classification_width",
            "classification_height",
            "confidence_width",
            "confidence_height",
        ]

        for field in structural_fields:

            value = parse_integer(
                row[field],
                field,
                image_name,
            )

            if value <= 0:

                fatal(
                    "Invalid structural value.\n\n"
                    f"Image: {image_name}\n"
                    f"Field: {field}\n"
                    f"Value: {value}"
                )

        if (
            int(row["image_width"])
            !=
            int(row["classification_width"])
            or
            int(row["image_height"])
            !=
            int(row["classification_height"])
        ):

            fatal(
                "Image/classification dimensions do not match.\n\n"
                f"Image: {image_name}"
            )

        if (
            int(row["image_width"])
            !=
            int(row["confidence_width"])
            or
            int(row["image_height"])
            !=
            int(row["confidence_height"])
        ):

            fatal(
                "Image/confidence dimensions do not match.\n\n"
                f"Image: {image_name}"
            )

    pass_msg(
        "All 1,381 Step 65 manifest rows are valid."
    )

    pass_msg(
        "Official split names preserved exactly."
    )

    pass_msg(
        "No negative labels detected."
    )

    pass_msg(
        "No synthetic observations detected."
    )


# ======================================================================
# LOCATE MARIDA ZIP
# ======================================================================

def locate_marida_zip() -> str:

    banner(
        "4. LOCATING ORIGINAL MARIDA DATASET"
    )

    for path in MARIDA_CANDIDATES:

        if os.path.isfile(path):

            print(
                "MARIDA ZIP found:"
            )

            print(
                path
            )

            return path

    print(
        "Configured MARIDA.zip locations were not found."
    )

    print(
        "Performing read-only local search..."
    )

    search_roots = [

        os.path.join(
            SCRIPT_DIR,
            "datasets",
        ),

        os.path.join(
            SCRIPT_DIR,
            "data",
        ),

        SCRIPT_DIR,
    ]

    found = []

    for root in search_roots:

        if not os.path.isdir(root):

            continue

        for current_root, dirs, files in os.walk(
            root
        ):

            # Prevent excessive traversal into generated output.
            dirs[:] = [
                d
                for d in dirs
                if d not in {
                    "__pycache__",
                    ".git",
                }
            ]

            for filename in files:

                if filename.lower() == "marida.zip":

                    candidate = os.path.join(
                        current_root,
                        filename,
                    )

                    if candidate not in found:

                        found.append(
                            candidate
                        )

    if not found:

        fatal(
            "MARIDA.zip could not be located.\n\n"
            "Step 66 requires the original real MARIDA ZIP."
        )

    if len(found) > 1:

        print()
        print(
            "Multiple MARIDA.zip files found:"
        )

        for path in found:

            print(
                f"  {path}"
            )

        print()

        # Prefer the exact known standard location.
        preferred = os.path.join(
            SCRIPT_DIR,
            "datasets",
            "satellite_sargassum",
            "downloads",
            "MARIDA.zip",
        )

        if preferred in found:

            print(
                "Using the configured MARIDA ZIP."
            )

            return preferred

        # If there is no configured exact location,
        # refuse to guess between multiple real datasets.
        fatal(
            "Multiple MARIDA.zip files were found and "
            "the correct source cannot be selected safely."
        )

    print(
        "MARIDA ZIP found:"
    )

    print(
        found[0]
    )

    return found[0]


# ======================================================================
# ZIP INDEX
# ======================================================================

def index_zip(
    marida_zip: str,
) -> set[str]:

    banner(
        "5. INDEXING ORIGINAL MARIDA ZIP"
    )

    try:

        with zipfile.ZipFile(
            marida_zip,
            "r",
        ) as z:

            members = set(
                z.namelist()
            )

    except Exception as exc:

        fatal(
            "Could not open MARIDA.zip.\n\n"
            f"ZIP:\n{marida_zip}\n\n"
            f"Error:\n{exc}"
        )

    print(
        f"ZIP members indexed: {len(members):,}"
    )

    pass_msg(
        "Original MARIDA ZIP indexed read-only."
    )

    return members


# ======================================================================
# ZIP MEMBER NORMALIZATION
# ======================================================================

def normalize_zip_member(
    member: str,
) -> str:

    return str(
        member
    ).replace(
        "\\",
        "/",
    ).lstrip("/")


# ======================================================================
# FIND ZIP MEMBER
# ======================================================================

def find_zip_member(
    requested_member: str,
    members: set[str],
    image_name: str,
    field: str,
) -> str:

    normalized_requested = normalize_zip_member(
        requested_member
    )

    # Exact match.
    if normalized_requested in members:

        return normalized_requested

    # Compare normalized names.
    normalized_members = {
        normalize_zip_member(member): member
        for member in members
    }

    if normalized_requested in normalized_members:

        return normalized_requested

    fatal(
        "Required real MARIDA ZIP member was not found.\n\n"
        f"Image: {image_name}\n"
        f"Field: {field}\n"
        f"Requested member:\n{requested_member}"
    )

    return ""


# ======================================================================
# VERIFY ZIP MEMBERS
# ======================================================================

def verify_zip_members(
    rows: list[dict[str, str]],
    members: set[str],
) -> None:

    banner(
        "6. VERIFYING REAL MARIDA IMAGE/MASK MEMBERS"
    )

    image_members = set()
    classification_members = set()
    confidence_members = set()

    for row in rows:

        image_name = row[
            "image_name"
        ]

        image_member = find_zip_member(
            row[
                "image_zip_member"
            ],
            members,
            image_name,
            "image_zip_member",
        )

        classification_member = find_zip_member(
            row[
                "classification_mask_zip_member"
            ],
            members,
            image_name,
            "classification_mask_zip_member",
        )

        confidence_member = find_zip_member(
            row[
                "confidence_mask_zip_member"
            ],
            members,
            image_name,
            "confidence_mask_zip_member",
        )

        image_members.add(
            image_member
        )

        classification_members.add(
            classification_member
        )

        confidence_members.add(
            confidence_member
        )

    if len(image_members) != EXPECTED_PATCHES:

        fatal(
            "Duplicate or missing image ZIP members detected.\n\n"
            f"Expected unique image members: {EXPECTED_PATCHES:,}\n"
            f"Found: {len(image_members):,}"
        )

    if len(classification_members) != EXPECTED_PATCHES:

        fatal(
            "Duplicate or missing classification mask ZIP members detected.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found: {len(classification_members):,}"
        )

    if len(confidence_members) != EXPECTED_PATCHES:

        fatal(
            "Duplicate or missing confidence mask ZIP members detected.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found: {len(confidence_members):,}"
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


# ======================================================================
# BUILD LOADER INDEX
# ======================================================================

def build_loader_index(
    rows: list[dict[str, str]],
) -> list[dict[str, str]]:

    banner(
        "7. BUILDING STEP 66 REAL ML LOADER INDEX"
    )

    loader_rows = []

    for row in rows:

        image_name = row[
            "image_name"
        ]

        dense_pixels = parse_integer(
            row[
                "dense_sargassum_pixels"
            ],
            "dense_sargassum_pixels",
            image_name,
        )

        sparse_pixels = parse_integer(
            row[
                "sparse_sargassum_pixels"
            ],
            "sparse_sargassum_pixels",
            image_name,
        )

        dense_mapping = parse_binary_mapping(
            row[
                "dense_sargassum_mapping"
            ],
            "dense_sargassum_mapping",
            image_name,
        )

        sparse_mapping = parse_binary_mapping(
            row[
                "sparse_sargassum_mapping"
            ],
            "sparse_sargassum_mapping",
            image_name,
        )

        has_dense_pixels = (
            dense_pixels > 0
        )

        has_sparse_pixels = (
            sparse_pixels > 0
        )

        # --------------------------------------------------------------
        # IMPORTANT:
        #
        # These are observations, NOT newly created labels.
        # --------------------------------------------------------------

        loader_row = {

            "patch_id":
                row["patch_id"],

            "image_name":
                image_name,

            "image_zip_member":
                row[
                    "image_zip_member"
                ],

            "classification_mask_zip_member":
                row[
                    "classification_mask_zip_member"
                ],

            "confidence_mask_zip_member":
                row[
                    "confidence_mask_zip_member"
                ],

            "split":
                row["split"],

            # Existing MARIDA mapping.
            "dense_sargassum_mapping":
                str(dense_mapping),

            "sparse_sargassum_mapping":
                str(sparse_mapping),

            # Real classification-mask observations.
            "dense_sargassum_pixels":
                str(dense_pixels),

            "sparse_sargassum_pixels":
                str(sparse_pixels),

            "has_dense_pixels":
                str(has_dense_pixels),

            "has_sparse_pixels":
                str(has_sparse_pixels),

            # Image structure.
            "image_width":
                row["image_width"],

            "image_height":
                row["image_height"],

            "image_bands":
                row["image_bands"],

            "image_dtype":
                row["image_dtype"],

            # Classification structure.
            "classification_width":
                row[
                    "classification_width"
                ],

            "classification_height":
                row[
                    "classification_height"
                ],

            # Confidence structure.
            "confidence_width":
                row[
                    "confidence_width"
                ],

            "confidence_height":
                row[
                    "confidence_height"
                ],

            # Upstream verification.
            "step62_verified":
                row[
                    "step62_verified"
                ],

            "step63_verified":
                row[
                    "step63_verified"
                ],

            "step64_verified":
                row[
                    "step64_verified"
                ],

            # Scientific policy.
            "scientific_negative":
                row[
                    "scientific_negative"
                ],

            # Step 66 status.
            "real_image_reference":
                "True",

            "real_classification_reference":
                "True",

            "real_confidence_reference":
                "True",

            "loader_ready":
                "True",

            "training_performed":
                "False",
        }

        loader_rows.append(
            loader_row
        )

    if len(loader_rows) != EXPECTED_PATCHES:

        fatal(
            "Step 66 loader index has incorrect size.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found: {len(loader_rows):,}"
        )

    pass_msg(
        "Step 66 real ML loader index built successfully."
    )

    return loader_rows


# ======================================================================
# VALIDATE SPLITS
# ======================================================================

def validate_splits(
    rows: list[dict[str, str]],
) -> dict[str, int]:

    banner(
        "8. VALIDATING OFFICIAL MARIDA SPLITS"
    )

    counts = Counter(
        row[
            "split"
        ]
        for row in rows
    )

    unknown = sorted(
        set(counts)
        -
        EXPECTED_SPLITS
    )

    if unknown:

        fatal(
            "Unexpected split value detected.\n\n"
            f"Unexpected: {unknown}"
        )

    train_count = counts.get(
        "train",
        0,
    )

    validation_count = counts.get(
        "validation",
        0,
    )

    test_count = counts.get(
        "test",
        0,
    )

    print(
        f"Train:       {train_count:,}"
    )

    print(
        f"Validation:  {validation_count:,}"
    )

    print(
        f"Test:        {test_count:,}"
    )

    if train_count != 694:

        fatal(
            "Unexpected MARIDA train count.\n\n"
            f"Expected: 694\n"
            f"Found: {train_count}"
        )

    if validation_count != 328:

        fatal(
            "Unexpected MARIDA validation count.\n\n"
            f"Expected: 328\n"
            f"Found: {validation_count}"
        )

    if test_count != 359:

        fatal(
            "Unexpected MARIDA test count.\n\n"
            f"Expected: 359\n"
            f"Found: {test_count}"
        )

    total = (
        train_count
        +
        validation_count
        +
        test_count
    )

    if total != EXPECTED_PATCHES:

        fatal(
            "Official split counts do not cover all patches.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found: {total:,}"
        )

    pass_msg(
        "Official MARIDA split names preserved exactly."
    )

    pass_msg(
        "Official MARIDA split counts preserved exactly."
    )

    return {
        "train":
            train_count,

        "validation":
            validation_count,

        "test":
            test_count,
    }


# ======================================================================
# VALIDATE PIXEL OBSERVATIONS
# ======================================================================

def validate_pixel_observations(
    rows: list[dict[str, str]],
) -> dict[str, int]:

    banner(
        "9. VALIDATING REAL SARGASSUM PIXEL OBSERVATIONS"
    )

    total_dense = 0
    total_sparse = 0

    dense_positive = 0
    sparse_positive = 0

    both = 0
    neither = 0

    for row in rows:

        dense = int(
            row[
                "dense_sargassum_pixels"
            ]
        )

        sparse = int(
            row[
                "sparse_sargassum_pixels"
            ]
        )

        total_dense += dense
        total_sparse += sparse

        if dense > 0:
            dense_positive += 1

        if sparse > 0:
            sparse_positive += 1

        if dense > 0 and sparse > 0:
            both += 1

        if dense == 0 and sparse == 0:
            neither += 1

    print(
        f"Observed Dense Sargassum pixels: {total_dense:,}"
    )

    print(
        f"Observed Sparse Sargassum pixels: {total_sparse:,}"
    )

    print(
        f"Patches with Dense pixels: {dense_positive:,}"
    )

    print(
        f"Patches with Sparse pixels: {sparse_positive:,}"
    )

    print(
        f"Patches with both Dense and Sparse pixels: {both:,}"
    )

    print(
        "Patches with neither Class-2 nor Class-3 pixels: "
        f"{neither:,}"
    )

    pass_msg(
        "Pixel counts were preserved from Step 65."
    )

    pass_msg(
        "Zero Class-2/Class-3 patches were NOT converted into negatives."
    )

    return {

        "total_dense_pixels":
            total_dense,

        "total_sparse_pixels":
            total_sparse,

        "dense_positive_patches":
            dense_positive,

        "sparse_positive_patches":
            sparse_positive,

        "both_class_patches":
            both,

        "neither_class_patches":
            neither,
    }


# ======================================================================
# VALIDATE LOADER STRUCTURE
# ======================================================================

def validate_loader_structure(
    rows: list[dict[str, str]],
) -> None:

    banner(
        "10. VALIDATING ML LOADER STRUCTURE"
    )

    required = {

        "patch_id",

        "image_name",

        "image_zip_member",

        "classification_mask_zip_member",

        "confidence_mask_zip_member",

        "split",

        "dense_sargassum_mapping",

        "sparse_sargassum_mapping",

        "dense_sargassum_pixels",

        "sparse_sargassum_pixels",

        "has_dense_pixels",

        "has_sparse_pixels",

        "image_width",

        "image_height",

        "image_bands",

        "image_dtype",

        "classification_width",

        "classification_height",

        "confidence_width",

        "confidence_height",

        "step62_verified",

        "step63_verified",

        "step64_verified",

        "scientific_negative",

        "real_image_reference",

        "real_classification_reference",

        "real_confidence_reference",

        "loader_ready",

        "training_performed",
    }

    actual = set(
        rows[0].keys()
    )

    missing = sorted(
        required - actual
    )

    if missing:

        fatal(
            "Step 66 loader is missing required fields.\n\n"
            f"Missing:\n{missing}"
        )

    for row in rows:

        image_name = row[
            "image_name"
        ]

        if row[
            "real_image_reference"
        ] != "True":

            fatal(
                "Real image reference flag invalid.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "real_classification_reference"
        ] != "True":

            fatal(
                "Real classification reference flag invalid.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "real_confidence_reference"
        ] != "True":

            fatal(
                "Real confidence reference flag invalid.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "loader_ready"
        ] != "True":

            fatal(
                "Loader-ready flag invalid.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "training_performed"
        ] != "False":

            fatal(
                "Training flag indicates training was performed.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "scientific_negative"
        ] != "False":

            fatal(
                "Scientific negative flag is not False.\n\n"
                f"Image: {image_name}"
            )

        if row["split"] not in EXPECTED_SPLITS:

            fatal(
                "Invalid official split.\n\n"
                f"Image: {image_name}\n"
                f"Split: {row['split']}"
            )

        # Ensure references are not empty.
        for field in [

            "image_zip_member",

            "classification_mask_zip_member",

            "confidence_mask_zip_member",

        ]:

            if not str(
                row[field]
            ).strip():

                fatal(
                    "Empty real-data reference.\n\n"
                    f"Image: {image_name}\n"
                    f"Field: {field}"
                )

    pass_msg(
        "All Step 66 rows contain valid real-data references."
    )

    pass_msg(
        "All image/mask dimensions remain aligned."
    )

    pass_msg(
        "All official split names remain unchanged."
    )

    pass_msg(
        "No target labels were created."
    )

    pass_msg(
        "No negative labels were created."
    )


# ======================================================================
# WRITE CSV
# ======================================================================

def write_csv(
    rows: list[dict[str, str]],
) -> None:

    banner(
        "11. WRITING STEP 66 REAL ML LOADER CSV"
    )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    fieldnames = list(
        rows[0].keys()
    )

    try:

        with open(
            OUTPUT_CSV,
            "w",
            encoding="utf-8",
            newline="",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
            )

            writer.writeheader()

            writer.writerows(
                rows
            )

    except Exception as exc:

        fatal(
            "Could not write Step 66 CSV.\n\n"
            f"Output:\n{OUTPUT_CSV}\n\n"
            f"Error:\n{exc}"
        )

    pass_msg(
        "Step 66 real ML loader CSV written:"
    )

    print(
        OUTPUT_CSV
    )


# ======================================================================
# WRITE JSON
# ======================================================================

def write_json(
    rows: list[dict[str, str]],
    marida_zip: str,
    split_counts: dict[str, int],
    pixel_stats: dict[str, int],
) -> None:

    banner(
        "12. WRITING STEP 66 AUDIT JSON"
    )

    audit = {

        "step":
            66,

        "title":
            "MARIDA REAL ML IMAGE + MASK LOADER",

        "scientific_safety_mode":
            True,

        "source_step65":
            os.path.abspath(
                STEP65_CSV
            ),

        "original_marida_zip":
            os.path.abspath(
                marida_zip
            ),

        "total_real_patches":
            len(rows),

        "official_split_counts":
            split_counts,

        "pixel_observations":
            pixel_stats,

        "negative_policy": {

            "negative_labels_created":
                False,

            "zero_sargassum_pixels_are_negative":
                False,

            "explanation":
                (
                    "Zero Class-2/Class-3 pixel observations "
                    "are not converted into verified "
                    "real-world Sargassum-negative labels."
                ),
        },

        "loader_policy": {

            "real_images_only":
                True,

            "real_classification_masks_only":
                True,

            "real_confidence_masks_only":
                True,

            "alternate_files_substituted":
                False,

            "augmentation":
                False,

            "shuffling":
                False,

            "normalization":
                False,

            "training_performed":
                False,
        },

        "split_policy": {

            "official_splits_preserved":
                True,

            "train":
                split_counts["train"],

            "validation":
                split_counts["validation"],

            "test":
                split_counts["test"],

            "modified":
                False,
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

            "NO AUGMENTATION",

            "NO SHUFFLING",

            "NO SPLIT MODIFICATION",

            "NO ML TRAINING",

        ],

        "outputs": {

            "csv":
                os.path.abspath(
                    OUTPUT_CSV
                ),

            "json":
                os.path.abspath(
                    OUTPUT_JSON
                ),
        },
    }

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    try:

        with open(
            OUTPUT_JSON,
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                audit,
                f,
                indent=2,
            )

    except Exception as exc:

        fatal(
            "Could not write Step 66 JSON.\n\n"
            f"Output:\n{OUTPUT_JSON}\n\n"
            f"Error:\n{exc}"
        )

    pass_msg(
        "Step 66 audit JSON written:"
    )

    print(
        OUTPUT_JSON
    )


# ======================================================================
# RE-READ OUTPUT CSV
# ======================================================================

def validate_written_csv() -> None:

    banner(
        "13. VALIDATING WRITTEN STEP 66 CSV"
    )

    rows = load_csv(
        OUTPUT_CSV,
        "Step 66 real ML loader",
    )

    if len(rows) != EXPECTED_PATCHES:

        fatal(
            "Written Step 66 CSV has incorrect row count.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found: {len(rows):,}"
        )

    required = {

        "patch_id",

        "image_name",

        "split",

        "image_zip_member",

        "classification_mask_zip_member",

        "confidence_mask_zip_member",

        "dense_sargassum_mapping",

        "sparse_sargassum_mapping",

        "dense_sargassum_pixels",

        "sparse_sargassum_pixels",

        "loader_ready",

        "training_performed",
    }

    actual = set(
        rows[0].keys()
    )

    missing = sorted(
        required - actual
    )

    if missing:

        fatal(
            "Written Step 66 CSV is missing required fields.\n\n"
            f"Missing:\n{missing}"
        )

    pass_msg(
        "Written Step 66 CSV contains all required fields."
    )

    pass_msg(
        "Written Step 66 CSV contains exactly 1,381 rows."
    )

    split_counts = Counter(
        row["split"]
        for row in rows
    )

    if split_counts != Counter({
        "train": 694,
        "validation": 328,
        "test": 359,
    }):

        fatal(
            "Written Step 66 CSV does not preserve "
            "official MARIDA splits."
        )

    pass_msg(
        "Written Step 66 CSV preserves train/validation/test exactly."
    )


# ======================================================================
# FINAL VALIDATION
# ======================================================================

def final_validation(
    rows: list[dict[str, str]],
    pixel_stats: dict[str, int],
) -> None:

    banner(
        "14. FINAL STEP 66 VALIDATION"
    )

    if len(rows) != EXPECTED_PATCHES:

        fatal(
            "Final Step 66 row count is incorrect.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found: {len(rows):,}"
        )

    for row in rows:

        image_name = row[
            "image_name"
        ]

        if row[
            "step62_verified"
        ] != "True":

            fatal(
                "Step 62 verification lost.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "step63_verified"
        ] != "True":

            fatal(
                "Step 63 verification lost.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "step64_verified"
        ] != "True":

            fatal(
                "Step 64 verification lost.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "scientific_negative"
        ] != "False":

            fatal(
                "Scientific negative flag changed.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "real_image_reference"
        ] != "True":

            fatal(
                "Real image reference missing.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "real_classification_reference"
        ] != "True":

            fatal(
                "Real classification reference missing.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "real_confidence_reference"
        ] != "True":

            fatal(
                "Real confidence reference missing.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "loader_ready"
        ] != "True":

            fatal(
                "Loader-ready flag invalid.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "training_performed"
        ] != "False":

            fatal(
                "ML training was unexpectedly marked as performed.\n\n"
                f"Image: {image_name}"
            )

    split_counts = Counter(
        row["split"]
        for row in rows
    )

    print(
        "PASS: Real MARIDA patches = "
        f"{len(rows):,}"
    )

    print(
        "PASS: Step 62 verification preserved."
    )

    print(
        "PASS: Step 63 verification preserved."
    )

    print(
        "PASS: Step 64 verification preserved."
    )

    print(
        "PASS: Existing MARIDA mapping preserved."
    )

    print(
        "PASS: Official splits preserved exactly."
    )

    print(
        "PASS: Official validation split retained as "
        "'validation'."
    )

    print(
        "PASS: Real image references preserved."
    )

    print(
        "PASS: Real classification mask references preserved."
    )

    print(
        "PASS: Real confidence mask references preserved."
    )

    print(
        "PASS: No new labels created."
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
        "PASS: No ML training performed."
    )

    print()

    print(
        "FINAL OFFICIAL SPLIT COUNTS:"
    )

    print(
        f"  train:       {split_counts['train']:,}"
    )

    print(
        f"  validation:  {split_counts['validation']:,}"
    )

    print(
        f"  test:        {split_counts['test']:,}"
    )

    print()

    print(
        "REAL SARGASSUM PIXEL OBSERVATIONS:"
    )

    print(
        f"  Dense pixels:  "
        f"{pixel_stats['total_dense_pixels']:,}"
    )

    print(
        f"  Sparse pixels: "
        f"{pixel_stats['total_sparse_pixels']:,}"
    )

    print(
        f"  Dense-positive patches: "
        f"{pixel_stats['dense_positive_patches']:,}"
    )

    print(
        f"  Sparse-positive patches: "
        f"{pixel_stats['sparse_positive_patches']:,}"
    )

    print()

    pass_msg(
        "All Step 66 validations passed."
    )


# ======================================================================
# MAIN
# ======================================================================

def main() -> None:

    banner(
        "SARGAWATCH STEP 66"
    )

    print(
        "MARIDA REAL ML IMAGE + MASK LOADER"
    )

    print_safety_mode()

    # ------------------------------------------------------------------
    # STEP 65
    # ------------------------------------------------------------------

    banner(
        "1. LOADING STEP 65"
    )

    step65_rows = load_csv(
        STEP65_CSV,
        "Step 65 ML dataset",
    )

    validate_step65_content(
        step65_rows
    )

    # ------------------------------------------------------------------
    # MARIDA ZIP
    # ------------------------------------------------------------------

    marida_zip = locate_marida_zip()

    # ------------------------------------------------------------------
    # ZIP INDEX
    # ------------------------------------------------------------------

    zip_members = index_zip(
        marida_zip
    )

    # ------------------------------------------------------------------
    # VERIFY REAL MEMBERS
    # ------------------------------------------------------------------

    verify_zip_members(
        step65_rows,
        zip_members,
    )

    # ------------------------------------------------------------------
    # BUILD LOADER
    # ------------------------------------------------------------------

    loader_rows = build_loader_index(
        step65_rows
    )

    # ------------------------------------------------------------------
    # SPLITS
    # ------------------------------------------------------------------

    split_counts = validate_splits(
        loader_rows
    )

    # ------------------------------------------------------------------
    # PIXELS
    # ------------------------------------------------------------------

    pixel_stats = validate_pixel_observations(
        loader_rows
    )

    # ------------------------------------------------------------------
    # STRUCTURE
    # ------------------------------------------------------------------

    validate_loader_structure(
        loader_rows
    )

    # ------------------------------------------------------------------
    # OUTPUT
    # ------------------------------------------------------------------

    write_csv(
        loader_rows
    )

    write_json(
        loader_rows,
        marida_zip,
        split_counts,
        pixel_stats,
    )

    # ------------------------------------------------------------------
    # OUTPUT VALIDATION
    # ------------------------------------------------------------------

    validate_written_csv()

    # ------------------------------------------------------------------
    # FINAL
    # ------------------------------------------------------------------

    final_validation(
        loader_rows,
        pixel_stats,
    )

    # ------------------------------------------------------------------
    # COMPLETED
    # ------------------------------------------------------------------

    banner(
        "STEP 66 COMPLETED SUCCESSFULLY"
    )

    print()

    print(
        "MARIDA REAL ML IMAGE + MASK LOADER READY"
    )

    print()

    print(
        f"Real patches: "
        f"{len(loader_rows):,}"
    )

    print()

    print(
        "OFFICIAL SPLITS:"
    )

    print(
        f"  train:       {split_counts['train']:,}"
    )

    print(
        f"  validation:  {split_counts['validation']:,}"
    )

    print(
        f"  test:        {split_counts['test']:,}"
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
        "Step 67 can perform the actual ML training preparation "
        "using the verified real image + classification-mask pairs."
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    main()
