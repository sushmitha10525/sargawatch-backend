"""
======================================================================
SARGAWATCH STEP 59
VALIDATE NEW REAL NEGATIVE ENVIRONMENTAL FEATURES
======================================================================

PURPOSE
-------
Validate the NEW negative candidates produced by STEP 58.

STEP 59 accepts a negative candidate ONLY when all four required
environmental features are available as REAL observations:

    1. SST
    2. Chlorophyll
    3. Turbidity / Kd_490
    4. Current speed

SCIENTIFIC SAFETY MODE
----------------------
1. REAL DATA ONLY
2. NO SYNTHETIC VALUES
3. NO IMPUTATION
4. NO INTERPOLATION
5. NO SPATIAL AVERAGING
6. NO TEMPORAL INTERPOLATION
7. NO RANDOM NEGATIVE CREATION
8. NO LABEL MODIFICATION
9. PRESERVE SOURCE PROVENANCE
10. ONLY COMPLETE 4/4 NEGATIVES ENTER ML-READY DATASET

IMPORTANT
---------
The two old verified negatives from previous steps are NOT reused.

They remain preserved in their original files.

This step validates ONLY NEW STEP 58 candidates.

======================================================================
"""

from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path
from datetime import datetime, date, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import pandas as pd
except ImportError:
    print("ERROR: pandas is required.")
    sys.exit(1)

try:
    import xarray as xr
except ImportError:
    print("ERROR: xarray is required.")
    sys.exit(1)


# =====================================================================
# CONFIGURATION
# =====================================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed_data"

# ---------------------------------------------------------
# STEP 58 INPUT
# ---------------------------------------------------------
STEP58_INPUT = (
    PROCESSED_DIR /
    "step58_real_negative_candidates.csv"
)

# ---------------------------------------------------------
# OUTPUTS
# ---------------------------------------------------------
STEP59_AUDIT_OUTPUT = (
    PROCESSED_DIR /
    "step59_negative_environmental_validation_audit.csv"
)

STEP59_ML_OUTPUT = (
    PROCESSED_DIR /
    "step59_ml_ready_verified_negative_labels.csv"
)

STEP59_REJECTED_OUTPUT = (
    PROCESSED_DIR /
    "step59_rejected_negative_candidates.csv"
)

# ---------------------------------------------------------
# ENVIRONMENTAL SOURCE ROOTS
# ---------------------------------------------------------

SST_DIR = BASE_DIR / "datasets" / "sst"
SST_HISTORICAL_DIR = SST_DIR / "historical_oisst"

CHLOROPHYLL_DIR = BASE_DIR / "datasets" / "chlorophyll"

TURBIDITY_DIR = BASE_DIR / "datasets" / "turbidity"

CURRENTS_DIR = BASE_DIR / "datasets" / "currents"

# Processed environmental files
PROCESSED_SST = PROCESSED_DIR / "indian_ocean_sst_processed.nc"
PROCESSED_CHLOROPHYLL = (
    PROCESSED_DIR / "indian_ocean_chlorophyll_processed.nc"
)
PROCESSED_TURBIDITY = (
    PROCESSED_DIR / "indian_ocean_turbidity_processed.nc"
)
PROCESSED_CURRENTS = (
    PROCESSED_DIR / "indian_ocean_currents_processed.nc"
)

# ---------------------------------------------------------
# SPATIAL SAFETY
# ---------------------------------------------------------
#
# We allow only an explicit small source-cell match.
#
# NO interpolation.
# NO averaging.
#
MAX_DISTANCE_KM = 15.0

# ---------------------------------------------------------
# TEMPORAL SAFETY
# ---------------------------------------------------------
#
# Required exact date for environmental observation.
#
REQUIRE_EXACT_DATE = True


# =====================================================================
# GENERAL HELPERS
# =====================================================================

def print_header(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def is_missing(value: Any) -> bool:
    if value is None:
        return True

    try:
        if pd.isna(value):
            return True
    except Exception:
        pass

    if isinstance(value, str):
        if value.strip().lower() in {
            "",
            "nan",
            "none",
            "null",
            "na",
            "n/a",
            "missing",
        }:
            return True

    return False


def safe_float(value: Any) -> Optional[float]:
    if is_missing(value):
        return None

    try:
        result = float(value)
    except Exception:
        return None

    if not math.isfinite(result):
        return None

    return result


def normalize_date(value: Any) -> Optional[date]:

    if is_missing(value):
        return None

    if isinstance(value, date) and not isinstance(value, datetime):
        return value

    if isinstance(value, datetime):
        return value.date()

    text = str(value).strip()

    # Remove time component where present
    if "T" in text:
        text = text.split("T")[0]

    if " " in text:
        text = text.split(" ")[0]

    formats = [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            pass

    try:
        return pd.to_datetime(text).date()
    except Exception:
        return None


def haversine_km(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:

    radius = 6371.0088

    p1 = math.radians(lat1)
    p2 = math.radians(lat2)

    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)

    a = (
        math.sin(dlat / 2.0) ** 2
        +
        math.cos(p1)
        *
        math.cos(p2)
        *
        math.sin(dlon / 2.0) ** 2
    )

    return 2.0 * radius * math.asin(math.sqrt(a))


# =====================================================================
# COLUMN DETECTION
# =====================================================================

def find_column(
    df: pd.DataFrame,
    candidates: List[str],
) -> Optional[str]:

    normalized = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]

    # relaxed comparison
    for col in df.columns:

        clean = (
            str(col)
            .strip()
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        for candidate in candidates:

            cc = (
                candidate
                .strip()
                .lower()
                .replace(" ", "_")
                .replace("-", "_")
            )

            if clean == cc:
                return col

    return None


def detect_required_columns(
    df: pd.DataFrame,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:

    lat_col = find_column(
        df,
        [
            "latitude",
            "lat",
            "decimalLatitude",
            "decimal_latitude",
        ],
    )

    lon_col = find_column(
        df,
        [
            "longitude",
            "lon",
            "lng",
            "decimalLongitude",
            "decimal_longitude",
        ],
    )

    date_col = find_column(
        df,
        [
            "date",
            "observation_date",
            "eventDate",
            "event_date",
            "sample_date",
            "datetime",
            "time",
        ],
    )

    return lat_col, lon_col, date_col


# =====================================================================
# NETCDF VARIABLE DETECTION
# =====================================================================

def find_variable(
    ds: xr.Dataset,
    candidates: List[str],
) -> Optional[str]:

    lower_map = {
        str(name).lower(): name
        for name in ds.variables
    }

    for candidate in candidates:

        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    for name in ds.variables:

        clean = (
            str(name)
            .lower()
            .replace("_", "")
            .replace("-", "")
        )

        for candidate in candidates:

            cc = (
                candidate
                .lower()
                .replace("_", "")
                .replace("-", "")
            )

            if clean == cc:
                return name

    return None


def find_coordinate(
    ds: xr.Dataset,
    candidates: List[str],
) -> Optional[str]:

    all_names = list(ds.coords) + list(ds.variables)

    lower_map = {
        str(name).lower(): name
        for name in all_names
    }

    for candidate in candidates:

        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    for name in all_names:

        clean = (
            str(name)
            .lower()
            .replace("_", "")
            .replace("-", "")
        )

        for candidate in candidates:

            cc = (
                candidate
                .lower()
                .replace("_", "")
                .replace("-", "")
            )

            if clean == cc:
                return name

    return None


# =====================================================================
# TIME HANDLING
# =====================================================================

def normalize_scalar_or_array(value: Any) -> np.ndarray:
    """
    Fix the 0-D array issue encountered in STEP 57.

    A scalar NumPy value becomes a one-element array.
    """

    try:
        arr = np.asarray(value)

        if arr.ndim == 0:
            return arr.reshape(1)

        return arr.reshape(-1)

    except Exception:
        return np.asarray([value])


def convert_time_values(
    values: Any,
) -> List[date]:

    result = []

    arr = normalize_scalar_or_array(values)

    for value in arr:

        try:

            if isinstance(value, np.datetime64):

                if np.isnat(value):
                    continue

                text = str(value)

                parsed = normalize_date(text)

                if parsed:
                    result.append(parsed)

                continue

            if isinstance(value, datetime):

                result.append(value.date())
                continue

            if isinstance(value, date):

                result.append(value)
                continue

            parsed = normalize_date(value)

            if parsed:
                result.append(parsed)

        except Exception:
            continue

    return result


def find_time_coordinate(ds: xr.Dataset) -> Optional[str]:

    candidates = [
        "time",
        "date",
        "datetime",
        "day",
        "observation_time",
    ]

    return find_coordinate(ds, candidates)


def find_exact_time_index(
    ds: xr.Dataset,
    target_date: date,
) -> Optional[int]:

    time_name = find_time_coordinate(ds)

    if time_name is None:
        return None

    try:

        values = ds[time_name].values

        dates = convert_time_values(values)

        for index, value in enumerate(dates):

            if value == target_date:
                return index

    except Exception:
        return None

    return None


# =====================================================================
# LAT/LON EXTRACTION
# =====================================================================

def get_lat_lon_names(
    ds: xr.Dataset,
) -> Tuple[Optional[str], Optional[str]]:

    lat_name = find_coordinate(
        ds,
        [
            "lat",
            "latitude",
            "y",
            "nav_lat",
        ],
    )

    lon_name = find_coordinate(
        ds,
        [
            "lon",
            "longitude",
            "x",
            "nav_lon",
        ],
    )

    return lat_name, lon_name


# =====================================================================
# REAL VALUE CHECK
# =====================================================================

def valid_real_value(value: Any) -> bool:

    if is_missing(value):
        return False

    try:

        numeric = float(value)

        if not math.isfinite(numeric):
            return False

        return True

    except Exception:

        return False


# =====================================================================
# SPATIAL EXTRACTION
# =====================================================================

def extract_nearest_real_value(
    ds: xr.Dataset,
    variable_name: str,
    target_lat: float,
    target_lon: float,
    target_date: date,
) -> Dict[str, Any]:

    result = {
        "found": False,
        "value": None,
        "source_lat": None,
        "source_lon": None,
        "distance_km": None,
        "date_match": False,
        "reason": "",
    }

    lat_name, lon_name = get_lat_lon_names(ds)

    if lat_name is None or lon_name is None:

        result["reason"] = "missing_lat_lon"
        return result

    time_name = find_time_coordinate(ds)

    data_var = ds[variable_name]

    # ---------------------------------------------------------
    # EXACT DATE
    # ---------------------------------------------------------

    if time_name is not None:

        time_index = find_exact_time_index(
            ds,
            target_date,
        )

        if time_index is None:

            result["reason"] = "exact_date_not_found"
            return result

        result["date_match"] = True

        try:

            time_dim = ds[time_name].dims

            if len(time_dim) > 0:

                time_dim_name = time_dim[0]

                data_var = data_var.isel(
                    {
                        time_dim_name: time_index
                    }
                )

        except Exception:

            result["reason"] = "time_selection_failed"
            return result

    else:

        # A file without a time dimension can only be used if
        # the source itself represents the requested exact date.
        #
        # We intentionally reject it here because provenance cannot
        # be safely established from the NetCDF structure alone.

        result["reason"] = "no_time_coordinate"
        return result

    # ---------------------------------------------------------
    # SPATIAL SELECTION
    # ---------------------------------------------------------

    try:

        lat_values = np.asarray(ds[lat_name].values)
        lon_values = np.asarray(ds[lon_name].values)

        lat_values = normalize_scalar_or_array(lat_values)
        lon_values = normalize_scalar_or_array(lon_values)

    except Exception:

        result["reason"] = "coordinate_read_failed"
        return result

    # ---------------------------------------------------------
    # 1D LAT/LON GRID
    # ---------------------------------------------------------

    if lat_values.size > 1 and lon_values.size > 1:

        try:

            lat_idx = int(
                np.nanargmin(
                    np.abs(lat_values.astype(float) - target_lat)
                )
            )

            lon_idx = int(
                np.nanargmin(
                    np.abs(lon_values.astype(float) - target_lon)
                )
            )

            source_lat = float(lat_values[lat_idx])
            source_lon = float(lon_values[lon_idx])

            distance = haversine_km(
                target_lat,
                target_lon,
                source_lat,
                source_lon,
            )

            if distance > MAX_DISTANCE_KM:

                result["reason"] = (
                    f"nearest_cell_too_far_{distance:.3f}_km"
                )

                return result

            # determine dimension names
            lat_dims = ds[lat_name].dims
            lon_dims = ds[lon_name].dims

            if len(lat_dims) == 0 or len(lon_dims) == 0:

                result["reason"] = "invalid_coordinate_dimensions"
                return result

            selected = data_var.isel(
                {
                    lat_dims[0]: lat_idx,
                    lon_dims[0]: lon_idx,
                }
            )

            raw_value = selected.values

            raw_arr = normalize_scalar_or_array(raw_value)

            if raw_arr.size == 0:

                result["reason"] = "empty_value"
                return result

            value = raw_arr[0]

            if not valid_real_value(value):

                result["reason"] = "no_real_value"
                return result

            result["found"] = True
            result["value"] = float(value)
            result["source_lat"] = source_lat
            result["source_lon"] = source_lon
            result["distance_km"] = distance

            return result

        except Exception as exc:

            result["reason"] = (
                "spatial_extraction_failed:"
                + str(exc)
            )

            return result

    # ---------------------------------------------------------
    # 2D LAT/LON GRID
    # ---------------------------------------------------------

    if (
        lat_values.size > 1
        and lon_values.size > 1
        and lat_values.size == lon_values.size
    ):

        try:

            lat_flat = lat_values.astype(float)
            lon_flat = lon_values.astype(float)

            distances = np.array(
                [
                    haversine_km(
                        target_lat,
                        target_lon,
                        la,
                        lo,
                    )
                    for la, lo
                    in zip(lat_flat, lon_flat)
                ]
            )

            valid_mask = np.isfinite(distances)

            if not np.any(valid_mask):

                result["reason"] = "no_valid_coordinates"
                return result

            candidate_indices = np.where(valid_mask)[0]

            nearest_index = candidate_indices[
                np.argmin(distances[valid_mask])
            ]

            distance = float(distances[nearest_index])

            if distance > MAX_DISTANCE_KM:

                result["reason"] = (
                    f"nearest_cell_too_far_{distance:.3f}_km"
                )

                return result

            source_lat = float(
                lat_flat[nearest_index]
            )

            source_lon = float(
                lon_flat[nearest_index]
            )

            # Flatten data only after exact-time selection.
            values = normalize_scalar_or_array(
                data_var.values
            )

            if nearest_index >= values.size:

                result["reason"] = "value_grid_mismatch"
                return result

            value = values[nearest_index]

            if not valid_real_value(value):

                result["reason"] = "no_real_value"
                return result

            result["found"] = True
            result["value"] = float(value)
            result["source_lat"] = source_lat
            result["source_lon"] = source_lon
            result["distance_km"] = distance

            return result

        except Exception as exc:

            result["reason"] = (
                "2d_spatial_extraction_failed:"
                + str(exc)
            )

            return result

    result["reason"] = "unsupported_coordinate_structure"

    return result


# =====================================================================
# FEATURE SOURCE DISCOVERY
# =====================================================================

def discover_files(
    feature: str,
) -> List[Path]:

    files: List[Path] = []

    if feature == "sst":

        roots = [
            SST_HISTORICAL_DIR,
            SST_DIR,
            PROCESSED_DIR,
        ]

    elif feature == "chlorophyll":

        roots = [
            CHLOROPHYLL_DIR,
            BASE_DIR / "datasets",
            PROCESSED_DIR,
        ]

    elif feature == "turbidity":

        roots = [
            TURBIDITY_DIR,
            BASE_DIR / "datasets",
            PROCESSED_DIR,
        ]

    elif feature == "current_speed":

        roots = [
            CURRENTS_DIR,
            BASE_DIR / "datasets",
            PROCESSED_DIR,
        ]

    else:

        return files

    for root in roots:

        if not root.exists():
            continue

        try:

            for path in root.rglob("*.nc"):

                if path.is_file():
                    files.append(path)

        except Exception:
            continue

    # Remove duplicates
    unique = {}

    for path in files:
        unique[str(path.resolve())] = path

    return sorted(
        unique.values(),
        key=lambda p: str(p).lower(),
    )


# =====================================================================
# VARIABLE CANDIDATES
# =====================================================================

FEATURE_VARIABLES = {

    "sst": [
        "sst",
        "sea_surface_temperature",
        "analysed_sst",
        "temperature",
        "tos",
    ],

    "chlorophyll": [
        "chlor_a",
        "chlorophyll",
        "chlorophyll_a",
        "chlor_a_surface",
        "chl",
    ],

    "turbidity": [
        "Kd_490",
        "kd_490",
        "KD490",
        "turbidity",
        "diffuse_attenuation_coefficient",
    ],

    "current_speed": [
        "current_speed",
        "speed",
        "uo",
        "vo",
        "velocity",
    ],
}


# =====================================================================
# FEATURE AUDIT
# =====================================================================

def audit_feature(
    feature: str,
    target_lat: float,
    target_lon: float,
    target_date: date,
) -> Dict[str, Any]:

    result = {
        "feature": feature,
        "found": False,
        "value": None,
        "source_file": "",
        "source_variable": "",
        "source_lat": None,
        "source_lon": None,
        "distance_km": None,
        "reason": "",
        "files_checked": 0,
        "exact_date_files": 0,
    }

    files = discover_files(feature)

    if not files:

        result["reason"] = "no_source_files"
        return result

    for file_path in files:

        result["files_checked"] += 1

        try:

            with xr.open_dataset(
                file_path,
                decode_times=True,
                mask_and_scale=True,
            ) as ds:

                time_name = find_time_coordinate(ds)

                # -------------------------------------------------
                # Exact-date gate
                # -------------------------------------------------

                if time_name is None:

                    continue

                exact_index = find_exact_time_index(
                    ds,
                    target_date,
                )

                if exact_index is None:

                    continue

                result["exact_date_files"] += 1

                variable_name = find_variable(
                    ds,
                    FEATURE_VARIABLES[feature],
                )

                if variable_name is None:

                    continue

                extraction = extract_nearest_real_value(
                    ds,
                    variable_name,
                    target_lat,
                    target_lon,
                    target_date,
                )

                if not extraction["found"]:

                    continue

                value = extraction["value"]

                if not valid_real_value(value):

                    continue

                # -------------------------------------------------
                # SUCCESS
                # -------------------------------------------------

                result["found"] = True
                result["value"] = value
                result["source_file"] = str(
                    file_path
                )
                result["source_variable"] = (
                    variable_name
                )
                result["source_lat"] = (
                    extraction["source_lat"]
                )
                result["source_lon"] = (
                    extraction["source_lon"]
                )
                result["distance_km"] = (
                    extraction["distance_km"]
                )
                result["reason"] = "real_exact_date_value"

                return result

        except Exception:

            continue

    result["reason"] = "no_acceptable_real_exact_date_value"

    return result


# =====================================================================
# INPUT VALIDATION
# =====================================================================

def load_step58_candidates() -> pd.DataFrame:

    print()
    print("STEP 58 INPUT")
    print("-" * 78)

    if not STEP58_INPUT.exists():

        print("ERROR: Step 58 input file not found:")
        print(STEP58_INPUT)
        print()
        print(
            "Create the Step 58 candidate file first."
        )

        sys.exit(1)

    print(
        "Input:",
        STEP58_INPUT,
    )

    df = pd.read_csv(
        STEP58_INPUT
    )

    if df.empty:

        print(
            "ERROR: Step 58 candidate file is empty."
        )

        sys.exit(1)

    lat_col, lon_col, date_col = (
        detect_required_columns(df)
    )

    if lat_col is None:
        print(
            "ERROR: latitude column not found."
        )
        print(
            "Columns:",
            list(df.columns),
        )
        sys.exit(1)

    if lon_col is None:
        print(
            "ERROR: longitude column not found."
        )
        print(
            "Columns:",
            list(df.columns),
        )
        sys.exit(1)

    if date_col is None:
        print(
            "ERROR: date column not found."
        )
        print(
            "Columns:",
            list(df.columns),
        )
        sys.exit(1)

    # Standardize
    df = df.copy()

    df["_step59_latitude"] = pd.to_numeric(
        df[lat_col],
        errors="coerce",
    )

    df["_step59_longitude"] = pd.to_numeric(
        df[lon_col],
        errors="coerce",
    )

    df["_step59_date"] = (
        pd.to_datetime(
            df[date_col],
            errors="coerce",
        )
        .dt.date
    )

    print(
        "Rows loaded:",
        len(df),
    )

    print(
        "Latitude column:",
        lat_col,
    )

    print(
        "Longitude column:",
        lon_col,
    )

    print(
        "Date column:",
        date_col,
    )

    return df


# =====================================================================
# MAIN
# =====================================================================

def main() -> None:

    print_header(
        "SARGAWATCH STEP 59\n"
        "VALIDATE NEW REAL NEGATIVE ENVIRONMENTAL FEATURES"
    )

    print(
        """
SCIENTIFIC SAFETY MODE

  REAL DATA ONLY
  NO SYNTHETIC VALUES
  NO IMPUTATION
  NO INTERPOLATION
  NO SPATIAL AVERAGING
  NO TEMPORAL INTERPOLATION
  NO RANDOM NEGATIVE CREATION
  NO LABEL MODIFICATION

Required environmental features:

  1. SST
  2. Chlorophyll
  3. Turbidity / Kd_490
  4. Current speed

Acceptance rule:

  ALL FOUR FEATURES MUST HAVE
  REAL + EXACT-DATE + VALID VALUES.

Existing old negatives are NOT reused.
"""
    )

    # ---------------------------------------------------------
    # LOAD
    # ---------------------------------------------------------

    df = load_step58_candidates()

    total = len(df)

    print_header(
        "1. STEP 58 CANDIDATE SUMMARY"
    )

    print(
        "Candidate negatives:",
        total,
    )

    # ---------------------------------------------------------
    # AUDIT
    # ---------------------------------------------------------

    audit_rows = []
    accepted_rows = []
    rejected_rows = []

    print_header(
        "2. ENVIRONMENTAL VALIDATION"
    )

    for row_number, row in df.iterrows():

        candidate_number = row_number + 1

        lat = safe_float(
            row["_step59_latitude"]
        )

        lon = safe_float(
            row["_step59_longitude"]
        )

        obs_date = normalize_date(
            row["_step59_date"]
        )

        print()
        print("-" * 78)
        print(
            f"CANDIDATE {candidate_number}/{total}"
        )

        print(
            "  Latitude :",
            lat,
        )

        print(
            "  Longitude:",
            lon,
        )

        print(
            "  Date     :",
            obs_date,
        )

        base_result = row.to_dict()

        # -----------------------------------------------------
        # Coordinate/date validation
        # -----------------------------------------------------

        invalid_reason = None

        if lat is None:
            invalid_reason = "invalid_latitude"

        elif lon is None:
            invalid_reason = "invalid_longitude"

        elif not (-90.0 <= lat <= 90.0):
            invalid_reason = "latitude_out_of_range"

        elif not (-180.0 <= lon <= 180.0):
            invalid_reason = "longitude_out_of_range"

        elif obs_date is None:
            invalid_reason = "invalid_date"

        if invalid_reason:

            print(
                "  REJECT:",
                invalid_reason,
            )

            audit_row = dict(base_result)

            audit_row.update(
                {
                    "label": 0,
                    "step59_status": "REJECTED",
                    "rejection_reason": invalid_reason,
                    "sst_value": None,
                    "chlorophyll_value": None,
                    "turbidity_value": None,
                    "current_speed_value": None,
                }
            )

            audit_rows.append(
                audit_row
            )

            rejected_rows.append(
                audit_row
            )

            continue

        # -----------------------------------------------------
        # FEATURE AUDIT
        # -----------------------------------------------------

        feature_results = {}

        for feature in [
            "sst",
            "chlorophyll",
            "turbidity",
            "current_speed",
        ]:

            print()
            print(
                f"  >>> FEATURE: {feature}"
            )

            result = audit_feature(
                feature,
                lat,
                lon,
                obs_date,
            )

            feature_results[feature] = result

            if result["found"]:

                print(
                    "      REAL VALUE:",
                    result["value"],
                )

                print(
                    "      SOURCE:",
                    result["source_file"],
                )

                print(
                    "      VARIABLE:",
                    result["source_variable"],
                )

                print(
                    "      SOURCE LAT:",
                    result["source_lat"],
                )

                print(
                    "      SOURCE LON:",
                    result["source_lon"],
                )

                print(
                    "      DISTANCE KM:",
                    result["distance_km"],
                )

            else:

                print(
                    "      NOT AVAILABLE:"
                )

                print(
                    "      ",
                    result["reason"],
                )

        # -----------------------------------------------------
        # COMPLETE 4/4 CHECK
        # -----------------------------------------------------

        complete = all(
            feature_results[f]["found"]
            for f in [
                "sst",
                "chlorophyll",
                "turbidity",
                "current_speed",
            ]
        )

        audit_row = dict(base_result)

        audit_row["label"] = 0

        audit_row["sst_value"] = (
            feature_results["sst"]["value"]
            if feature_results["sst"]["found"]
            else None
        )

        audit_row["chlorophyll_value"] = (
            feature_results["chlorophyll"]["value"]
            if feature_results["chlorophyll"]["found"]
            else None
        )

        audit_row["turbidity_value"] = (
            feature_results["turbidity"]["value"]
            if feature_results["turbidity"]["found"]
            else None
        )

        audit_row["current_speed_value"] = (
            feature_results["current_speed"]["value"]
            if feature_results["current_speed"]["found"]
            else None
        )

        # Source provenance
        for feature in [
            "sst",
            "chlorophyll",
            "turbidity",
            "current_speed",
        ]:

            prefix = feature

            result = feature_results[feature]

            audit_row[
                f"{prefix}_source_file"
            ] = result["source_file"]

            audit_row[
                f"{prefix}_source_variable"
            ] = result["source_variable"]

            audit_row[
                f"{prefix}_source_lat"
            ] = result["source_lat"]

            audit_row[
                f"{prefix}_source_lon"
            ] = result["source_lon"]

            audit_row[
                f"{prefix}_distance_km"
            ] = result["distance_km"]

            audit_row[
                f"{prefix}_reason"
            ] = result["reason"]

            audit_row[
                f"{prefix}_exact_date"
            ] = result["found"]

        if complete:

            print()
            print(
                "  >>> RESULT: ACCEPTED"
            )

            print(
                "      REAL FEATURES: 4/4"
            )

            audit_row[
                "step59_status"
            ] = "ACCEPTED"

            audit_row[
                "rejection_reason"
            ] = ""

            accepted_rows.append(
                audit_row
            )

        else:

            available_count = sum(
                feature_results[f]["found"]
                for f in [
                    "sst",
                    "chlorophyll",
                    "turbidity",
                    "current_speed",
                ]
            )

            print()
            print(
                "  >>> RESULT: REJECTED"
            )

            print(
                f"      REAL FEATURES: "
                f"{available_count}/4"
            )

            audit_row[
                "step59_status"
            ] = "REJECTED"

            missing = [
                f
                for f in [
                    "sst",
                    "chlorophyll",
                    "turbidity",
                    "current_speed",
                ]
                if not feature_results[f]["found"]
            ]

            audit_row[
                "rejection_reason"
            ] = (
                "missing_real_features:"
                + ",".join(missing)
            )

            rejected_rows.append(
                audit_row
            )

        audit_rows.append(
            audit_row
        )

    # ---------------------------------------------------------
    # WRITE AUDIT
    # ---------------------------------------------------------

    print_header(
        "3. WRITING STEP 59 AUDIT"
    )

    audit_df = pd.DataFrame(
        audit_rows
    )

    audit_df.to_csv(
        STEP59_AUDIT_OUTPUT,
        index=False,
    )

    print(
        "Audit written:"
    )

    print(
        STEP59_AUDIT_OUTPUT
    )

    # ---------------------------------------------------------
    # WRITE ACCEPTED ML NEGATIVES
    # ---------------------------------------------------------

    print_header(
        "4. WRITING ML-READY NEGATIVES"
    )

    accepted_df = pd.DataFrame(
        accepted_rows
    )

    if not accepted_df.empty:

        # Remove internal helper columns
        helper_columns = [
            "_step59_latitude",
            "_step59_longitude",
            "_step59_date",
        ]

        accepted_df = accepted_df.drop(
            columns=[
                c
                for c in helper_columns
                if c in accepted_df.columns
            ],
            errors="ignore",
        )

        accepted_df.to_csv(
            STEP59_ML_OUTPUT,
            index=False,
        )

    else:

        # Always create a valid empty CSV
        pd.DataFrame(
            columns=[
                "latitude",
                "longitude",
                "date",
                "label",
                "sst_value",
                "chlorophyll_value",
                "turbidity_value",
                "current_speed_value",
            ]
        ).to_csv(
            STEP59_ML_OUTPUT,
            index=False,
        )

    print(
        "ML-ready negative output:"
    )

    print(
        STEP59_ML_OUTPUT
    )

    # ---------------------------------------------------------
    # WRITE REJECTED
    # ---------------------------------------------------------

    print_header(
        "5. WRITING REJECTED NEGATIVES"
    )

    rejected_df = pd.DataFrame(
        rejected_rows
    )

    if not rejected_df.empty:

        rejected_df = rejected_df.drop(
            columns=[
                "_step59_latitude",
                "_step59_longitude",
                "_step59_date",
            ],
            errors="ignore",
        )

    rejected_df.to_csv(
        STEP59_REJECTED_OUTPUT,
        index=False,
    )

    print(
        "Rejected candidates:"
    )

    print(
        STEP59_REJECTED_OUTPUT
    )

    # ---------------------------------------------------------
    # FINAL SUMMARY
    # ---------------------------------------------------------

    print_header(
        "6. FINAL STEP 59 SUMMARY"
    )

    accepted_count = len(
        accepted_rows
    )

    rejected_count = len(
        rejected_rows
    )

    print(
        "Step 58 candidates :",
        total,
    )

    print(
        "Accepted 4/4        :",
        accepted_count,
    )

    print(
        "Rejected             :",
        rejected_count,
    )

    print()

    if accepted_count > 0:

        print(
            "SUCCESS:"
        )

        print(
            f"{accepted_count} new real negative "
            "candidate(s) have all 4 required "
            "environmental features."
        )

        print()
        print(
            "These are eligible for the next "
            "ML dataset construction step."
        )

    else:

        print(
            "NO ML-READY NEGATIVES FOUND."
        )

        print()
        print(
            "This is NOT a failure."
        )

        print(
            "It means Step 58 candidates could "
            "not yet be matched to complete "
            "real environmental observations."
        )

        print()
        print(
            "DO NOT create synthetic values."
        )

    print()
    print(
        "Scientific safety confirmation:"
    )

    print(
        "  Existing verified positives preserved."
    )

    print(
        "  Existing old negatives not reused."
    )

    print(
        "  No labels modified."
    )

    print(
        "  No synthetic values."
    )

    print(
        "  No interpolation."
    )

    print(
        "  No imputation."
    )

    print(
        "  No spatial averaging."
    )

    print()
    print(
        "STEP 59 COMPLETE."
    )


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":
    main()