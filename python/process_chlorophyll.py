
# ==============================================================
# SARGAWATCH - MODIS CHLOROPHYLL PROCESSOR
# STRICT REAL-OBSERVATION MODE
#
# VERSION:
#   MEMORY-SAFE TWO-PASS GLOBAL NORMALIZATION
#
# SAFE FEATURES
# --------------------------------------------------------------
# 1. Reads MODIS L2 HDF5 groups directly.
# 2. No interpolation.
# 3. No imputation.
# 4. No spatial averaging.
# 5. No temporal interpolation.
# 6. No resampling.
# 7. No synthetic observations.
# 8. Original MODIS coordinates are preserved.
# 9. Target mode cannot overwrite master CSV.
# 10. Streaming temporary chunks prevent RAM crash.
# 11. Global chlorophyll min/max are calculated BEFORE
#     normalization.
# 12. Normalization is applied using ONE global min/max.
# 13. No full-dataset pd.concat().
# 14. Provenance inventory and manifest retained.
# 15. --no-map supported.
# 16. --output-csv supported.
# 17. Atomic final output promotion.
# 18. Existing output is protected during rebuild.
# 19. Temporary files are cleaned after successful promotion.
# 20. Exact duplicates are removed ONLY within each granule.
# ==============================================================

import os
import sys
import glob
import json
import csv
import shutil
import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import h5py


# ==============================================================
# ARGUMENTS
# ==============================================================

parser = argparse.ArgumentParser(
    description="SARGAWATCH strict MODIS chlorophyll processor"
)

parser.add_argument(
    "--files",
    nargs="+",
    default=None,
    help="Process only the specified MODIS L2 files"
)

parser.add_argument(
    "--no-map",
    action="store_true",
    help="Skip map creation"
)

parser.add_argument(
    "--output-csv",
    default=None,
    help="Explicit output CSV path or filename"
)

parser.add_argument(
    "--output-inventory",
    default=None,
    help="Explicit inventory output path"
)

parser.add_argument(
    "--output-manifest",
    default=None,
    help="Explicit manifest output path"
)

args = parser.parse_args()


# ==============================================================
# DIRECTORIES
# ==============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATA_FOLDER = os.path.join(
    BASE_DIR,
    "datasets",
    "chlorophyll"
)

OUTPUT_FOLDER = os.path.join(
    BASE_DIR,
    "processed_data"
)

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# ==============================================================
# MASTER REGION
# ==============================================================

MASTER_LON_MIN = 40.0
MASTER_LON_MAX = 121.0

MASTER_LAT_MIN = -35.0
MASTER_LAT_MAX = 31.0


# ==============================================================
# DISPLAY HEADER
# ==============================================================

print("=" * 70)
print("SARGAWATCH - MODIS CHLOROPHYLL PROCESSING")
print("STRICT REAL-OBSERVATION MODE")
print("MEMORY-SAFE TWO-PASS GLOBAL NORMALIZATION")
print("=" * 70)

print()
print("=" * 70)
print("SARGAWATCH MASTER REGION")
print("=" * 70)

print(
    f"Longitude: {MASTER_LON_MIN} to {MASTER_LON_MAX}"
)

print(
    f"Latitude : {MASTER_LAT_MIN} to {MASTER_LAT_MAX}"
)


# ==============================================================
# OUTPUT FILES
# ==============================================================

MASTER_CSV = os.path.join(
    OUTPUT_FOLDER,
    "chlorophyll_clean.csv"
)

TARGET_CSV = os.path.join(
    OUTPUT_FOLDER,
    "chlorophyll_target_processed.csv"
)

MASTER_INVENTORY = os.path.join(
    OUTPUT_FOLDER,
    "chlorophyll_granule_inventory.csv"
)

TARGET_INVENTORY = os.path.join(
    OUTPUT_FOLDER,
    "chlorophyll_target_granule_inventory.csv"
)

MASTER_MANIFEST = os.path.join(
    OUTPUT_FOLDER,
    "chlorophyll_processing_manifest.json"
)

TARGET_MANIFEST = os.path.join(
    OUTPUT_FOLDER,
    "chlorophyll_target_processing_manifest.json"
)

MAP_FILE = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_chlorophyll_map.png"
)


# ==============================================================
# DETERMINE PROCESSING MODE
# ==============================================================

TARGET_MODE = args.files is not None


if TARGET_MODE:

    PROCESSING_MODE = "TARGET_FILES"

    if args.output_csv:

        if os.path.isabs(args.output_csv):

            OUTPUT_CSV = os.path.abspath(
                args.output_csv
            )

        else:

            OUTPUT_CSV = os.path.abspath(
                os.path.join(
                    BASE_DIR,
                    args.output_csv
                )
            )

    else:

        OUTPUT_CSV = TARGET_CSV

    INVENTORY_FILE = (
        os.path.abspath(args.output_inventory)
        if args.output_inventory
        else TARGET_INVENTORY
    )
    MANIFEST_FILE = (
        os.path.abspath(args.output_manifest)
        if args.output_manifest
        else TARGET_MANIFEST
    )

else:

    PROCESSING_MODE = "FULL_DATASET"

    if args.output_csv:

        if os.path.isabs(args.output_csv):

            OUTPUT_CSV = os.path.abspath(
                args.output_csv
            )

        else:

            OUTPUT_CSV = os.path.abspath(
                os.path.join(
                    BASE_DIR,
                    args.output_csv
                )
            )

    else:

        OUTPUT_CSV = MASTER_CSV

    INVENTORY_FILE = MASTER_INVENTORY
    MANIFEST_FILE = MASTER_MANIFEST


# ==============================================================
# ABSOLUTE OUTPUT SAFETY
# ==============================================================

MASTER_CSV_ABS = os.path.abspath(
    MASTER_CSV
)

OUTPUT_CSV_ABS = os.path.abspath(
    OUTPUT_CSV
)


if TARGET_MODE and OUTPUT_CSV_ABS == MASTER_CSV_ABS:

    print()
    print("=" * 70)
    print("SAFETY STOP")
    print("=" * 70)

    print(
        "TARGET mode cannot overwrite the master "
        "chlorophyll CSV."
    )

    print(
        f"Master : {MASTER_CSV_ABS}"
    )

    print(
        f"Target : {OUTPUT_CSV_ABS}"
    )

    print()

    print(
        "SARGAWATCH_RESULT=TARGET_MASTER_OVERWRITE_BLOCKED"
    )

    sys.exit(1)


print()
print(
    f"Processing mode: {PROCESSING_MODE}"
)

print(
    f"Output CSV: {OUTPUT_CSV}"
)


# ==============================================================
# INPUT PATH RESOLUTION
# ==============================================================

def resolve_input_file(path_value):

    """
    Resolve user-provided paths without changing
    the actual source file.
    """

    if os.path.isabs(path_value):

        if os.path.isfile(path_value):

            return os.path.abspath(
                path_value
            )

        return None


    candidates = [

        os.path.abspath(
            os.path.join(
                BASE_DIR,
                "..",
                path_value
            )
        ),

        os.path.abspath(
            os.path.join(
                BASE_DIR,
                path_value
            )
        ),

        os.path.abspath(
            path_value
        )
    ]


    for candidate in candidates:

        if os.path.isfile(candidate):

            return candidate


    return None


# ==============================================================
# INPUT FILE DISCOVERY
# ==============================================================

print()
print("=" * 70)
print("SEARCHING DOWNLOADED MODIS FILES")
print("=" * 70)


if TARGET_MODE:

    selected_files = []

    for supplied_file in args.files:

        resolved = resolve_input_file(
            supplied_file
        )

        if resolved is None:

            print()
            print(
                "ERROR: File not found:"
            )

            print(
                f"  {supplied_file}"
            )

            print()

            print(
                "SARGAWATCH_RESULT=INPUT_FILE_NOT_FOUND"
            )

            sys.exit(1)


        selected_files.append(
            resolved
        )

else:

    selected_files = sorted(
        glob.glob(
            os.path.join(
                DATA_FOLDER,
                "AQUA_MODIS.*.L2.OC.NRT.nc"
            )
        )
    )


# ==============================================================
# REMOVE ACCIDENTAL DUPLICATE PATHS
# ==============================================================

unique_files = []

seen_files = set()


for file_path in selected_files:

    absolute_path = os.path.abspath(
        file_path
    )

    if absolute_path not in seen_files:

        seen_files.add(
            absolute_path
        )

        unique_files.append(
            absolute_path
        )


selected_files = unique_files


print()
print(
    f"MODIS files selected: {len(selected_files)}"
)


if len(selected_files) == 0:

    print()
    print(
        "ERROR: No MODIS L2 chlorophyll files found."
    )

    print()

    print(
        "SARGAWATCH_RESULT=NO_MODIS_FILES"
    )

    sys.exit(1)


for file_path in selected_files:

    print(
        " - "
        + os.path.basename(file_path)
    )


# ==============================================================
# HDF5 HELPERS
# ==============================================================

def find_dataset(
    h5_file,
    possible_paths
):

    """
    Return the first available HDF5 dataset.
    """

    for dataset_path in possible_paths:

        if dataset_path in h5_file:

            obj = h5_file[
                dataset_path
            ]

            if isinstance(
                obj,
                h5py.Dataset
            ):

                return obj


    return None


def read_dataset_as_float(
    dataset
):

    """
    Read HDF5 dataset and convert to float64.

    Masked values become NaN.

    No values are filled, interpolated,
    averaged, or fabricated.
    """

    values = dataset[()]


    if np.ma.isMaskedArray(values):

        values = values.filled(
            np.nan
        )


    values = np.asarray(
        values,
        dtype=np.float64
    )


    return values


def decode_attribute(value):

    if isinstance(
        value,
        bytes
    ):

        try:

            return value.decode(
                "utf-8",
                errors="replace"
            )

        except Exception:

            return str(value)


    if isinstance(
        value,
        np.ndarray
    ):

        if value.size == 1:

            return decode_attribute(
                value.reshape(-1)[0]
            )

        return [
            decode_attribute(v)
            for v in value.reshape(-1)
        ]


    if isinstance(
        value,
        np.generic
    ):

        return value.item()


    return value


def get_string_attribute(
    h5_file,
    *names
):

    for name in names:

        if name in h5_file.attrs:

            return decode_attribute(
                h5_file.attrs[name]
            )


    return None


def safe_float(value):

    try:

        if value is None:

            return None

        return float(value)

    except Exception:

        return None


# ==============================================================
# MODIS METADATA
# ==============================================================

def get_granule_metadata(
    h5_file,
    file_path
):

    return {

        "source_filename":
            os.path.basename(file_path),

        "source_path":
            os.path.abspath(file_path),

        "time_coverage_start":
            get_string_attribute(
                h5_file,
                "time_coverage_start"
            ),

        "time_coverage_end":
            get_string_attribute(
                h5_file,
                "time_coverage_end"
            ),

        "date_created":
            get_string_attribute(
                h5_file,
                "date_created"
            ),

        "platform":
            get_string_attribute(
                h5_file,
                "platform"
            ),

        "instrument":
            get_string_attribute(
                h5_file,
                "instrument"
            ),

        "processing_level":
            get_string_attribute(
                h5_file,
                "processing_level"
            ),

        "spatial_resolution":
            get_string_attribute(
                h5_file,
                "spatial_resolution"
            )
    }


# ==============================================================
# PROCESS ONE GRANULE
#
# IMPORTANT:
# No normalization occurs here.
#
# Only real MODIS observations are returned:
#
# latitude
# longitude
# chlorophyll
#
# Global normalization is performed later.
# ==============================================================

def process_one_granule(
    file_path
):

    print()
    print("-" * 70)

    print(
        "Processing:"
    )

    print(
        os.path.basename(file_path)
    )


    inventory = {

        "source_filename":
            os.path.basename(file_path),

        "source_path":
            os.path.abspath(file_path),

        "status":
            "FAILED",

        "reason":
            "",

        "pixels_inside_region":
            0,

        "valid_chlorophyll_pixels":
            0,

        "time_coverage_start":
            None,

        "time_coverage_end":
            None,

        "date_created":
            None,

        "latitude_min":
            None,

        "latitude_max":
            None,

        "longitude_min":
            None,

        "longitude_max":
            None,

        "chlorophyll_min":
            None,

        "chlorophyll_max":
            None,

        "chlorophyll_mean":
            None,

        "exact_duplicate_rows_removed":
            0
    }


    try:

        with h5py.File(
            file_path,
            "r"
        ) as h5:

            # --------------------------------------------------
            # Metadata
            # --------------------------------------------------

            metadata = get_granule_metadata(
                h5,
                file_path
            )


            inventory.update({

                "time_coverage_start":
                    metadata[
                        "time_coverage_start"
                    ],

                "time_coverage_end":
                    metadata[
                        "time_coverage_end"
                    ],

                "date_created":
                    metadata[
                        "date_created"
                    ]
            })


            # --------------------------------------------------
            # Locate MODIS HDF5 datasets.
            # --------------------------------------------------

            chlor_dataset = find_dataset(
                h5,
                [
                    "geophysical_data/chlor_a",
                    "/geophysical_data/chlor_a"
                ]
            )


            lat_dataset = find_dataset(
                h5,
                [
                    "navigation_data/latitude",
                    "/navigation_data/latitude"
                ]
            )


            lon_dataset = find_dataset(
                h5,
                [
                    "navigation_data/longitude",
                    "/navigation_data/longitude"
                ]
            )


            if chlor_dataset is None:

                inventory["reason"] = (
                    "chlor_a dataset not found"
                )

                return None, inventory


            if lat_dataset is None:

                inventory["reason"] = (
                    "latitude dataset not found"
                )

                return None, inventory


            if lon_dataset is None:

                inventory["reason"] = (
                    "longitude dataset not found"
                )

                return None, inventory


            # --------------------------------------------------
            # Read original source arrays.
            # --------------------------------------------------

            chlor = read_dataset_as_float(
                chlor_dataset
            )

            lat = read_dataset_as_float(
                lat_dataset
            )

            lon = read_dataset_as_float(
                lon_dataset
            )


            # --------------------------------------------------
            # Shape validation.
            # --------------------------------------------------

            if chlor.shape != lat.shape:

                inventory["reason"] = (
                    "chlorophyll and latitude "
                    "shapes differ"
                )

                return None, inventory


            if chlor.shape != lon.shape:

                inventory["reason"] = (
                    "chlorophyll and longitude "
                    "shapes differ"
                )

                return None, inventory


            # --------------------------------------------------
            # Flatten this granule only.
            # --------------------------------------------------

            chlor_flat = chlor.reshape(-1)

            lat_flat = lat.reshape(-1)

            lon_flat = lon.reshape(-1)


            # --------------------------------------------------
            # Geographic validity.
            # --------------------------------------------------

            geographic_valid = (

                np.isfinite(lat_flat)

                &

                np.isfinite(lon_flat)

                &

                (
                    lat_flat
                    >=
                    MASTER_LAT_MIN
                )

                &

                (
                    lat_flat
                    <=
                    MASTER_LAT_MAX
                )

                &

                (
                    lon_flat
                    >=
                    MASTER_LON_MIN
                )

                &

                (
                    lon_flat
                    <=
                    MASTER_LON_MAX
                )
            )


            pixels_inside = int(
                np.count_nonzero(
                    geographic_valid
                )
            )


            inventory[
                "pixels_inside_region"
            ] = pixels_inside


            # --------------------------------------------------
            # Scientific chlorophyll validity.
            #
            # Only original finite observations satisfying
            # the established project validity rule are used.
            # --------------------------------------------------

            valid_mask = (

                geographic_valid

                &

                np.isfinite(
                    chlor_flat
                )

                &

                (
                    chlor_flat
                    >
                    0.0
                )

                &

                (
                    chlor_flat
                    <
                    100.0
                )
            )


            valid_count = int(
                np.count_nonzero(
                    valid_mask
                )
            )


            inventory[
                "valid_chlorophyll_pixels"
            ] = valid_count


            print(
                "Pixels inside OBIS region: "
                f"{pixels_inside}"
            )

            print(
                "Valid chlorophyll pixels: "
                f"{valid_count}"
            )


            if valid_count == 0:

                inventory["status"] = (
                    "EMPTY"
                )

                inventory["reason"] = (
                    "No usable pixels in this granule."
                )

                print(
                    "No usable pixels in this granule."
                )

                return None, inventory


            # --------------------------------------------------
            # Extract ONLY real observations.
            # --------------------------------------------------

            selected_lat = (
                lat_flat[
                    valid_mask
                ]
            )

            selected_lon = (
                lon_flat[
                    valid_mask
                ]
            )

            selected_chlor = (
                chlor_flat[
                    valid_mask
                ]
            )


            # --------------------------------------------------
            # Statistics for this granule.
            # --------------------------------------------------

            inventory[
                "latitude_min"
            ] = float(
                np.min(
                    selected_lat
                )
            )

            inventory[
                "latitude_max"
            ] = float(
                np.max(
                    selected_lat
                )
            )

            inventory[
                "longitude_min"
            ] = float(
                np.min(
                    selected_lon
                )
            )

            inventory[
                "longitude_max"
            ] = float(
                np.max(
                    selected_lon
                )
            )

            inventory[
                "chlorophyll_min"
            ] = float(
                np.min(
                    selected_chlor
                )
            )

            inventory[
                "chlorophyll_max"
            ] = float(
                np.max(
                    selected_chlor
                )
            )

            inventory[
                "chlorophyll_mean"
            ] = float(
                np.mean(
                    selected_chlor
                )
            )


            # --------------------------------------------------
            # Create dataframe for this granule only.
            # --------------------------------------------------

            granule_df = pd.DataFrame({

                "latitude":
                    selected_lat,

                "longitude":
                    selected_lon,

                "chlorophyll":
                    selected_chlor
            })


            # --------------------------------------------------
            # Exact duplicate removal.
            #
            # Only identical complete observations inside
            # THIS source granule are removed.
            #
            # Coordinates alone are NEVER deduplicated.
            # --------------------------------------------------

            before_duplicates = len(
                granule_df
            )


            granule_df = (
                granule_df.drop_duplicates(
                    subset=[
                        "latitude",
                        "longitude",
                        "chlorophyll"
                    ],
                    keep="first"
                )
            )


            duplicates_removed = (
                before_duplicates
                -
                len(granule_df)
            )


            inventory[
                "exact_duplicate_rows_removed"
            ] = int(
                duplicates_removed
            )


            inventory["status"] = (
                "SUCCESS"
            )

            inventory["reason"] = (
                "Real MODIS observations processed successfully."
            )


            return granule_df, inventory


    except Exception as exc:

        inventory["status"] = (
            "FAILED"
        )

        inventory["reason"] = (
            f"{type(exc).__name__}: {exc}"
        )


        print(
            f"ERROR processing granule: {exc}"
        )


        return None, inventory


# ==============================================================
# TEMPORARY STREAMING DIRECTORY
# ==============================================================

print()
print("=" * 70)
print("PREPARING MEMORY-SAFE PROCESSING")
print("=" * 70)


temp_parent = os.path.join(
    OUTPUT_FOLDER,
    "chlorophyll_stream_chunks"
)


os.makedirs(
    temp_parent,
    exist_ok=True
)


run_id = datetime.now(
    timezone.utc
).strftime(
    "%Y%m%dT%H%M%S%fZ"
)


temp_run_dir = os.path.join(
    temp_parent,
    f"run_{run_id}"
)


os.makedirs(
    temp_run_dir,
    exist_ok=True
)


chunk_files = []

inventory_rows = []

successful_granules = 0

failed_or_empty_granules = 0

total_rows_before_cleaning = 0

total_duplicate_rows_removed = 0


# ==============================================================
# PASS 1A
#
# Extract real observations from each granule.
#
# Temporary chunks contain ONLY:
#
# latitude
# longitude
# chlorophyll
#
# NO normalization is performed.
# ==============================================================

print()
print("=" * 70)
print("PASS 1A - EXTRACTING REAL OBSERVATIONS")
print("=" * 70)

print(
    "Global normalization is intentionally delayed."
)

print(
    "Each granule is processed independently to control RAM."
)


processing_exception = None


try:

    for index, file_path in enumerate(
        selected_files,
        start=1
    ):

        print()
        print(
            f"[{index}/{len(selected_files)}]"
        )


        granule_df, inventory = (
            process_one_granule(
                file_path
            )
        )


        inventory_rows.append(
            inventory
        )


        if granule_df is None:

            failed_or_empty_granules += 1

            continue


        successful_granules += 1


        total_rows_before_cleaning += (
            len(granule_df)
        )


        total_duplicate_rows_removed += int(
            inventory.get(
                "exact_duplicate_rows_removed",
                0
            )
        )


        chunk_number = (
            len(chunk_files)
            +
            1
        )


        chunk_file = os.path.join(
            temp_run_dir,
            f"chunk_{chunk_number:04d}.csv"
        )


        granule_df.to_csv(
            chunk_file,
            index=False
        )


        chunk_files.append(
            chunk_file
        )


        print(
            "Temporary observation chunk saved:"
        )

        print(
            chunk_file
        )


        del granule_df


except Exception as exc:

    processing_exception = exc

    print()
    print(
        "ERROR during PASS 1A:"
    )

    print(
        f"{type(exc).__name__}: {exc}"
    )


finally:

    inventory_df = pd.DataFrame(
        inventory_rows
    )


    inventory_df.to_csv(
        INVENTORY_FILE,
        index=False
    )


    print()
    print(
        "Granule inventory saved:"
    )

    print(
        INVENTORY_FILE
    )


if processing_exception is not None:

    shutil.rmtree(
        temp_run_dir,
        ignore_errors=True
    )

    print()
    print(
        "SARGAWATCH_RESULT=CHLOROPHYLL_PROCESSING_FAIL"
    )

    sys.exit(1)


# ==============================================================
# PROCESSING SUMMARY
# ==============================================================

print()
print("=" * 70)
print("GRANULE PROCESSING SUMMARY")
print("=" * 70)


print(
    f"Successful granules: "
    f"{successful_granules}"
)


print(
    f"Failed/empty granules: "
    f"{failed_or_empty_granules}"
)


print(
    f"Temporary observation chunks: "
    f"{len(chunk_files)}"
)


if successful_granules == 0:

    shutil.rmtree(
        temp_run_dir,
        ignore_errors=True
    )

    print()
    print(
        "ERROR: No usable MODIS granules were processed."
    )

    print()
    print(
        "SARGAWATCH_RESULT=CHLOROPHYLL_PROCESSING_FAIL"
    )

    sys.exit(1)


# ==============================================================
# PASS 1B
#
# Calculate GLOBAL statistics.
#
# IMPORTANT:
# The normalized column does not exist yet.
# ==============================================================

print()
print("=" * 70)
print("PASS 1B - CALCULATING GLOBAL CHLOROPHYLL STATISTICS")
print("=" * 70)


print(
    "Reading temporary chunks sequentially."
)

print(
    "No complete-dataset pd.concat() is used."
)


global_chlorophyll_min = np.inf

global_chlorophyll_max = -np.inf

global_chlorophyll_sum = 0.0

global_chlorophyll_count = 0


global_lat_min = np.inf

global_lat_max = -np.inf

global_lon_min = np.inf

global_lon_max = -np.inf


rows_in_chunks = 0


try:

    for chunk_index, chunk_file in enumerate(
        chunk_files,
        start=1
    ):

        print(
            f"Statistics chunk "
            f"{chunk_index}/{len(chunk_files)}..."
        )


        chunk_df = pd.read_csv(
            chunk_file,
            usecols=[
                "latitude",
                "longitude",
                "chlorophyll"
            ]
        )


        expected_columns = [
            "latitude",
            "longitude",
            "chlorophyll"
        ]


        if list(chunk_df.columns) != (
            expected_columns
        ):

            raise RuntimeError(
                "Unexpected columns in temporary "
                f"observation chunk: {chunk_file}"
            )


        for column in expected_columns:

            chunk_df[column] = pd.to_numeric(
                chunk_df[column],
                errors="coerce"
            )


        numeric_array = (
            chunk_df[
                expected_columns
            ].to_numpy(
                dtype=np.float64
            )
        )


        if not np.isfinite(
            numeric_array
        ).all():

            raise RuntimeError(
                "Temporary observation chunk contains "
                f"invalid numeric observations: {chunk_file}"
            )


        if (
            (chunk_df["latitude"] < MASTER_LAT_MIN).any()
            or
            (chunk_df["latitude"] > MASTER_LAT_MAX).any()
            or
            (chunk_df["longitude"] < MASTER_LON_MIN).any()
            or
            (chunk_df["longitude"] > MASTER_LON_MAX).any()
        ):

            raise RuntimeError(
                "Temporary observation chunk contains "
                "coordinates outside the master region."
            )


        if (
            (chunk_df["chlorophyll"] <= 0).any()
            or
            (chunk_df["chlorophyll"] >= 100).any()
        ):

            raise RuntimeError(
                "Temporary observation chunk contains "
                "chlorophyll outside the valid range."
            )


        chlor_array = (
            chunk_df[
                "chlorophyll"
            ].to_numpy(
                dtype=np.float64
            )
        )


        lat_array = (
            chunk_df[
                "latitude"
            ].to_numpy(
                dtype=np.float64
            )
        )


        lon_array = (
            chunk_df[
                "longitude"
            ].to_numpy(
                dtype=np.float64
            )
        )


        if len(chlor_array) > 0:

            chunk_min = float(
                np.min(
                    chlor_array
                )
            )

            chunk_max = float(
                np.max(
                    chlor_array
                )
            )

            global_chlorophyll_min = min(
                global_chlorophyll_min,
                chunk_min
            )

            global_chlorophyll_max = max(
                global_chlorophyll_max,
                chunk_max
            )


            global_chlorophyll_sum += float(
                np.sum(
                    chlor_array,
                    dtype=np.float64
                )
            )


            global_chlorophyll_count += (
                len(chlor_array)
            )


            global_lat_min = min(
                global_lat_min,
                float(
                    np.min(
                        lat_array
                    )
                )
            )


            global_lat_max = max(
                global_lat_max,
                float(
                    np.max(
                        lat_array
                    )
                )
            )


            global_lon_min = min(
                global_lon_min,
                float(
                    np.min(
                        lon_array
                    )
                )
            )


            global_lon_max = max(
                global_lon_max,
                float(
                    np.max(
                        lon_array
                    )
                )
            )


            rows_in_chunks += len(
                chlor_array
            )


        del chunk_df


except Exception:

    shutil.rmtree(
        temp_run_dir,
        ignore_errors=True
    )

    raise


# ==============================================================
# GLOBAL STATISTICS VALIDATION
# ==============================================================

if global_chlorophyll_count == 0:

    shutil.rmtree(
        temp_run_dir,
        ignore_errors=True
    )

    raise RuntimeError(
        "Global chlorophyll count is zero."
    )


if not np.isfinite(
    global_chlorophyll_min
):

    shutil.rmtree(
        temp_run_dir,
        ignore_errors=True
    )

    raise RuntimeError(
        "Global chlorophyll minimum is not finite."
    )


if not np.isfinite(
    global_chlorophyll_max
):

    shutil.rmtree(
        temp_run_dir,
        ignore_errors=True
    )

    raise RuntimeError(
        "Global chlorophyll maximum is not finite."
    )


if (
    global_chlorophyll_max
    <=
    global_chlorophyll_min
):

    shutil.rmtree(
        temp_run_dir,
        ignore_errors=True
    )

    raise RuntimeError(
        "Global chlorophyll maximum must be greater "
        "than global minimum."
    )


global_chlorophyll_mean = (
    global_chlorophyll_sum
    /
    global_chlorophyll_count
)


print()
print("=" * 70)
print("GLOBAL CHLOROPHYLL STATISTICS")
print("=" * 70)


print(
    f"Global valid observations: "
    f"{global_chlorophyll_count:,}"
)


print(
    f"Global minimum: "
    f"{global_chlorophyll_min}"
)


print(
    f"Global maximum: "
    f"{global_chlorophyll_max}"
)


print(
    f"Global mean: "
    f"{global_chlorophyll_mean}"
)


# ==============================================================
# PASS 2
#
# Apply ONE GLOBAL NORMALIZATION FORMULA.
#
# normalized =
#
# (chlorophyll - global_min)
# /
# (global_max - global_min)
#
# No observations are created.
# ==============================================================

print()
print("=" * 70)
print("PASS 2 - APPLYING GLOBAL NORMALIZATION")
print("=" * 70)


print(
    "Using ONE global minimum and maximum for ALL observations."
)


print(
    f"Global minimum = {global_chlorophyll_min}"
)

print(
    f"Global maximum = {global_chlorophyll_max}"
)


combined_temp_csv = os.path.join(
    temp_run_dir,
    "combined_chlorophyll.csv"
)


final_columns = [
    "latitude",
    "longitude",
    "chlorophyll",
    "chlorophyll_normalized"
]


rows_written = 0

normalization_min = np.inf

normalization_max = -np.inf


try:

    with open(
        combined_temp_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as output_handle:

        writer = csv.writer(
            output_handle
        )


        writer.writerow(
            final_columns
        )


        for chunk_index, chunk_file in enumerate(
            chunk_files,
            start=1
        ):

            print(
                f"Normalization chunk "
                f"{chunk_index}/{len(chunk_files)}..."
            )


            chunk_df = pd.read_csv(
                chunk_file,
                usecols=[
                    "latitude",
                    "longitude",
                    "chlorophyll"
                ]
            )


            expected_columns = [
                "latitude",
                "longitude",
                "chlorophyll"
            ]


            if list(chunk_df.columns) != (
                expected_columns
            ):

                raise RuntimeError(
                    "Unexpected columns in temporary "
                    f"observation chunk: {chunk_file}"
                )


            for column in expected_columns:

                chunk_df[column] = pd.to_numeric(
                    chunk_df[column],
                    errors="coerce"
                )


            numeric_array = (
                chunk_df[
                    expected_columns
                ].to_numpy(
                    dtype=np.float64
                )
            )


            if not np.isfinite(
                numeric_array
            ).all():

                raise RuntimeError(
                    "Invalid numeric value found during "
                    f"normalization: {chunk_file}"
                )


            if (
                (chunk_df["latitude"] < MASTER_LAT_MIN).any()
                or
                (chunk_df["latitude"] > MASTER_LAT_MAX).any()
                or
                (chunk_df["longitude"] < MASTER_LON_MIN).any()
                or
                (chunk_df["longitude"] > MASTER_LON_MAX).any()
            ):

                raise RuntimeError(
                    "Coordinates outside master region "
                    f"during normalization: {chunk_file}"
                )


            if (
                (chunk_df["chlorophyll"] <= 0).any()
                or
                (chunk_df["chlorophyll"] >= 100).any()
            ):

                raise RuntimeError(
                    "Chlorophyll outside valid range "
                    f"during normalization: {chunk_file}"
                )


            chlor_array = (
                chunk_df[
                    "chlorophyll"
                ].to_numpy(
                    dtype=np.float64
                )
            )


            # --------------------------------------------------
            # CRITICAL GLOBAL NORMALIZATION
            # --------------------------------------------------

            normalized_array = (

                (
                    chlor_array
                    -
                    global_chlorophyll_min
                )

                /

                (
                    global_chlorophyll_max
                    -
                    global_chlorophyll_min
                )
            )


            if not np.isfinite(
                normalized_array
            ).all():

                raise RuntimeError(
                    "Global normalization produced "
                    "non-finite values."
                )


            if np.any(
                normalized_array < -1e-12
            ):

                raise RuntimeError(
                    "Global normalization produced "
                    "a value below zero."
                )


            if np.any(
                normalized_array > 1.0 + 1e-12
            ):

                raise RuntimeError(
                    "Global normalization produced "
                    "a value above one."
                )


            normalization_min = min(
                normalization_min,
                float(
                    np.min(
                        normalized_array
                    )
                )
            )


            normalization_max = max(
                normalization_max,
                float(
                    np.max(
                        normalized_array
                    )
                )
            )


            chunk_df[
                "chlorophyll_normalized"
            ] = normalized_array


            chunk_df = chunk_df[
                final_columns
            ]


            chunk_df.to_csv(
                output_handle,
                index=False,
                header=False,
                lineterminator="\n"
            )


            rows_written += len(
                chunk_df
            )


            del chunk_df


except Exception:

    shutil.rmtree(
        temp_run_dir,
        ignore_errors=True
    )

    raise


print()
print(
    "Global normalization completed."
)


print(
    f"Rows written: "
    f"{rows_written:,}"
)


print(
    f"Normalized minimum: "
    f"{normalization_min}"
)


print(
    f"Normalized maximum: "
    f"{normalization_max}"
)


# ==============================================================
# PASS 2 INTERNAL VERIFICATION
# ==============================================================

if rows_written != global_chlorophyll_count:

    shutil.rmtree(
        temp_run_dir,
        ignore_errors=True
    )

    raise RuntimeError(
        "Final normalized row count does not match "
        "global observation count."
    )


if (
    normalization_min < -1e-12
    or
    normalization_max > 1.0 + 1e-12
):

    shutil.rmtree(
        temp_run_dir,
        ignore_errors=True
    )

    raise RuntimeError(
        "Normalized values are outside the expected [0,1] range."
    )


# ==============================================================
# FINAL TEMPORARY FILE
# ==============================================================

safe_final_temp = os.path.join(
    temp_run_dir,
    "final_chlorophyll.csv"
)


shutil.copyfile(
    combined_temp_csv,
    safe_final_temp
)


if not os.path.isfile(
    safe_final_temp
):

    shutil.rmtree(
        temp_run_dir,
        ignore_errors=True
    )

    raise RuntimeError(
        "Final temporary chlorophyll CSV was not created."
    )


if os.path.getsize(
    safe_final_temp
) == 0:

    shutil.rmtree(
        temp_run_dir,
        ignore_errors=True
    )

    raise RuntimeError(
        "Final temporary chlorophyll CSV is empty."
    )


# ==============================================================
# FINAL DATASET PROMOTION
# ==============================================================

print()
print("=" * 70)
print("FINAL DATASET PROMOTION")
print("=" * 70)


print(
    "Existing output is protected until replacement succeeds."
)


backup_during_promotion = None


if os.path.exists(
    OUTPUT_CSV
):

    backup_during_promotion = (
        OUTPUT_CSV
        +
        ".pre_promotion_backup"
    )


    # ----------------------------------------------------------
    # Create temporary backup.
    # ----------------------------------------------------------

    shutil.copyfile(
        OUTPUT_CSV,
        backup_during_promotion
    )


    try:

        os.replace(
            safe_final_temp,
            OUTPUT_CSV
        )


    except Exception:

        print()
        print(
            "PROMOTION FAILED - RESTORING PREVIOUS OUTPUT"
        )


        if os.path.exists(
            backup_during_promotion
        ):

            shutil.copyfile(
                backup_during_promotion,
                OUTPUT_CSV
            )


        raise


    else:

        # Backup is removed only AFTER successful replacement.

        try:

            os.remove(
                backup_during_promotion
            )

        except Exception as backup_error:

            print()
            print(
                "WARNING: Promotion succeeded but "
                "temporary backup could not be removed:"
            )

            print(
                backup_error
            )


else:

    os.replace(
        safe_final_temp,
        OUTPUT_CSV
    )


# ==============================================================
# FINAL OUTPUT FILE CHECK
# ==============================================================

if not os.path.isfile(
    OUTPUT_CSV
):

    raise RuntimeError(
        "Final output CSV does not exist after promotion."
    )


final_size = os.path.getsize(
    OUTPUT_CSV
)


if final_size == 0:

    raise RuntimeError(
        "Final output CSV is empty after promotion."
    )


# ==============================================================
# FINAL MANIFEST
# ==============================================================

manifest = {

    "project":
        "SARGAWATCH",

    "dataset":
        "MODIS Chlorophyll-a",

    "processing_mode":
        PROCESSING_MODE,

    "generated_at_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "source_dataset": {

        "platform":
            "Aqua",

        "instrument":
            "MODIS",

        "processing_level":
            "L2",

        "product_pattern":
            "AQUA_MODIS.*.L2.OC.NRT.nc"
    },

    "region": {

        "longitude_min":
            MASTER_LON_MIN,

        "longitude_max":
            MASTER_LON_MAX,

        "latitude_min":
            MASTER_LAT_MIN,

        "latitude_max":
            MASTER_LAT_MAX
    },

    "files_selected": [

        os.path.basename(path)
        for path in selected_files
    ],

    "source_granules_selected":
        len(selected_files),

    "successful_granules":
        successful_granules,

    "failed_or_empty_granules":
        failed_or_empty_granules,

    "rows_before_final_cleaning":
        int(total_rows_before_cleaning),

    "exact_duplicate_rows_removed":
        int(total_duplicate_rows_removed),

    "final_rows":
        int(rows_written),

    "statistics": {

        "latitude_min":
            safe_float(
                global_lat_min
            ),

        "latitude_max":
            safe_float(
                global_lat_max
            ),

        "longitude_min":
            safe_float(
                global_lon_min
            ),

        "longitude_max":
            safe_float(
                global_lon_max
            ),

        "chlorophyll_min":
            safe_float(
                global_chlorophyll_min
            ),

        "chlorophyll_max":
            safe_float(
                global_chlorophyll_max
            ),

        "chlorophyll_mean":
            safe_float(
                global_chlorophyll_mean
            )
    },

    "normalization": {

        "method":
            "global_min_max",

        "formula":
            "(chlorophyll - global_min) / "
            "(global_max - global_min)",

        "global_min":
            safe_float(
                global_chlorophyll_min
            ),

        "global_max":
            safe_float(
                global_chlorophyll_max
            ),

        "normalized_min":
            safe_float(
                normalization_min
            ),

        "normalized_max":
            safe_float(
                normalization_max
            ),

        "all_observations_use_same_global_range":
            True
    },

    "scientific_safety": {

        "synthetic_observations":
            False,

        "interpolation":
            False,

        "spatial_averaging":
            False,

        "temporal_interpolation":
            False,

        "imputation":
            False,

        "resampling":
            False,

        "coordinate_modification":
            False,

        "label_modification":
            False,

        "native_observations_only":
            True
    },

    "processing_method": {

        "hdf5_source_groups": [

            "geophysical_data/chlor_a",

            "navigation_data/latitude",

            "navigation_data/longitude"
        ],

        "valid_chlorophyll_rule":
            "chlorophyll > 0 and chlorophyll < 100",

        "duplicate_rule":
            "exact duplicate latitude/longitude/"
            "chlorophyll rows within each source "
            "granule only",

        "coordinate_only_deduplication":
            False,

        "combination_method":
            "memory-safe streaming CSV chunks",

        "normalization_method":
            "two-pass global min-max normalization",

        "pass_1a":
            "extract real observations into temporary "
            "per-granule chunks",

        "pass_1b":
            "calculate global chlorophyll minimum, "
            "maximum and mean from all chunks",

        "pass_2":
            "apply one global min-max normalization "
            "to every real observation",

        "all_data_pd_concat_used":
            False
    },

    "output_csv":
        os.path.abspath(
            OUTPUT_CSV
        ),

    "inventory_file":
        os.path.abspath(
            INVENTORY_FILE
        )
}


# ==============================================================
# SAVE MANIFEST
# ==============================================================

with open(
    MANIFEST_FILE,
    "w",
    encoding="utf-8"
) as manifest_handle:

    json.dump(
        manifest,
        manifest_handle,
        indent=2,
        default=str
    )


print()
print(
    "Processing manifest saved:"
)

print(
    MANIFEST_FILE
)


# ==============================================================
# MAP CREATION
# ==============================================================

if args.no_map:

    print()
    print(
        "Map creation skipped by --no-map."
    )

else:

    print()
    print("=" * 70)
    print("CREATING CHLOROPHYLL MAP")
    print("=" * 70)


    try:

        import matplotlib.pyplot as plt


        map_sample_rows = 200000


        map_df = pd.read_csv(
            OUTPUT_CSV,
            nrows=map_sample_rows
        )


        if len(map_df) > 0:

            plt.figure(
                figsize=(10, 7)
            )


            scatter = plt.scatter(

                map_df["longitude"],

                map_df["latitude"],

                c=map_df["chlorophyll"],

                s=2
            )


            plt.colorbar(
                scatter,
                label="Chlorophyll-a"
            )


            plt.xlabel(
                "Longitude"
            )


            plt.ylabel(
                "Latitude"
            )


            plt.title(
                "SARGAWATCH MODIS Chlorophyll-a"
            )


            plt.tight_layout()


            plt.savefig(
                MAP_FILE,
                dpi=200
            )


            plt.close()


            print()
            print(
                "Chlorophyll map saved:"
            )

            print(
                MAP_FILE
            )


        else:

            print(
                "Map skipped because output is empty."
            )


    except Exception as map_error:

        print()
        print(
            "WARNING: Map creation failed:"
        )

        print(
            f"{type(map_error).__name__}: "
            f"{map_error}"
        )

        print(
            "The processed CSV remains available."
        )


# ==============================================================
# CLEAN TEMPORARY STREAMING FILES
# ==============================================================

print()
print("=" * 70)
print("CLEANING TEMPORARY STREAMING FILES")
print("=" * 70)


shutil.rmtree(
    temp_run_dir,
    ignore_errors=True
)


try:

    if os.path.isdir(
        temp_parent
    ):

        if not os.listdir(
            temp_parent
        ):

            os.rmdir(
                temp_parent
            )

except Exception:

    pass


# ==============================================================
# FINAL OUTPUT VERIFICATION
# ==============================================================

print()
print("=" * 70)
print("FINAL OUTPUT VERIFICATION")
print("=" * 70)


if not os.path.isfile(
    OUTPUT_CSV
):

    print(
        "ERROR: Final output CSV does not exist."
    )

    print(
        "SARGAWATCH_RESULT=CHLOROPHYLL_PROCESSING_FAIL"
    )

    sys.exit(1)


final_size = os.path.getsize(
    OUTPUT_CSV
)


print(
    "Final CSV:"
)

print(
    OUTPUT_CSV
)

print(
    f"CSV size: {final_size:,} bytes"
)

print(
    f"Final rows: {rows_written:,}"
)


# ==============================================================
# FINAL SUMMARY
# ==============================================================

print()
print("=" * 70)
print("SARGAWATCH CHLOROPHYLL PROCESSING COMPLETE")
print("=" * 70)


print(
    f"Processing mode: "
    f"{PROCESSING_MODE}"
)

print(
    f"Source granules selected: "
    f"{len(selected_files)}"
)

print(
    f"Successful granules: "
    f"{successful_granules}"
)

print(
    f"Failed/empty granules: "
    f"{failed_or_empty_granules}"
)

print(
    f"Final chlorophyll rows: "
    f"{rows_written:,}"
)


print()
print(
    "Global chlorophyll statistics:"
)

print(
    f"Minimum: "
    f"{global_chlorophyll_min}"
)

print(
    f"Maximum: "
    f"{global_chlorophyll_max}"
)

print(
    f"Mean: "
    f"{global_chlorophyll_mean}"
)


print()
print(
    "Global normalization:"
)

print(
    "Formula: "
    "(chlorophyll - global_min) / "
    "(global_max - global_min)"
)

print(
    f"Normalized minimum: "
    f"{normalization_min}"
)

print(
    f"Normalized maximum: "
    f"{normalization_max}"
)


print()
print(
    "Satellite coverage:"
)

print(
    f"Latitude : "
    f"{global_lat_min:.6f} to "
    f"{global_lat_max:.6f}"
)

print(
    f"Longitude: "
    f"{global_lon_min:.6f} to "
    f"{global_lon_max:.6f}"
)


print()
print(
    "CSV:"
)

print(
    OUTPUT_CSV
)


print()
print(
    "Granule inventory:"
)

print(
    INVENTORY_FILE
)


print()
print(
    "Processing manifest:"
)

print(
    MANIFEST_FILE
)


print()
print(
    "SARGAWATCH_RESULT=CHLOROPHYLL_PROCESSING_COMPLETE"
)

print("=" * 70)
