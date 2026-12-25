"""
======================================================================
SARGAWATCH STEP 57
RAW NETCDF COVERAGE AUDIT
======================================================================

PURPOSE
-------
Audit whether REAL raw NetCDF observations exist for the verified
negative labels, using:

    1. exact target date
    2. exact/nearest source grid cell
    3. real source value

SCIENTIFIC SAFETY
-----------------
- Read-only audit.
- Existing labels are never changed.
- No negative labels are created.
- No synthetic values.
- No imputation.
- No interpolation.
- No temporal substitution.
- No spatial averaging.
- No distance expansion.
- Exact target date is required.
- A source value is accepted only when it is finite and not a
  NetCDF fill/missing value.
- A scalar (0-D) NetCDF time coordinate is handled safely.

IMPORTANT FIX
--------------
The previous Step 57 crashed because some NetCDF files contain a
scalar/0-D coordinate:

    np.asarray(values).ndim == 0

and the old code did:

    for value in values:

This version normalizes scalar, 1-D and higher-dimensional values
before iteration.

INPUT
-----
Default verified negatives:

    processed_data/step42_3_verified_gbif_negative_labels.csv

OUTPUT
------
    processed_data/step57_raw_netcdf_source_inventory.csv
    processed_data/step57_raw_netcdf_coverage_audit.csv

The audit is diagnostic only. It does NOT modify the label dataset.
"""

from __future__ import annotations

import csv
import math
import os
import re
import traceback
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import xarray as xr
except ImportError:
    xr = None

try:
    import netCDF4
except ImportError:
    netCDF4 = None


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

NEGATIVE_FILE = (
    BASE_DIR
    / "processed_data"
    / "step42_3_verified_gbif_negative_labels.csv"
)

OUTPUT_INVENTORY = (
    BASE_DIR
    / "processed_data"
    / "step57_raw_netcdf_source_inventory.csv"
)

OUTPUT_AUDIT = (
    BASE_DIR
    / "processed_data"
    / "step57_raw_netcdf_coverage_audit.csv"
)

DATA_ROOTS = [
    BASE_DIR / "datasets",
    BASE_DIR / "processed_data",
]

# Maximum distance used only to report a source grid cell.
# It does NOT expand the scientific matching rule.
# Set to None for unlimited reporting distance.
MAX_SOURCE_DISTANCE_KM = 15.0

# Exact date is mandatory.
REQUIRE_EXACT_DATE = True

# A small floating tolerance for date/time comparison.
TIME_TOLERANCE_SECONDS = 1.0

# Maximum files printed to console during inventory.
PRINT_EVERY_FILE = True

# Features expected by SARGAWATCH.
FEATURES = [
    "sst",
    "chlorophyll",
    "turbidity",
    "current_speed",
]

# ----------------------------------------------------------------------
# Candidate variable names.
# The script checks these names case-insensitively.
# ----------------------------------------------------------------------

FEATURE_VARIABLE_NAMES = {
    "sst": [
        "sst",
        "analysed_sst",
        "sea_surface_temperature",
        "sea_surface_temperature_anomaly",
        "temperature",
        "thetao",
        "tos",
    ],
    "chlorophyll": [
        "chlorophyll",
        "chlor_a",
        "chlor_a_oc3",
        "chlor_a_oc4",
        "chl",
        "chl_a",
        "chlorophyll_a",
    ],
    "turbidity": [
        "kd_490",
        "kd490",
        "kd_490",
        "diffuse_attenuation_490",
        "turbidity",
        "turbidity_index",
    ],
    "current_speed": [
        "current_speed",
        "speed",
        "uo",
        "vo",
        "eastward_sea_water_velocity",
        "northward_sea_water_velocity",
        "eastward_current",
        "northward_current",
    ],
}

LAT_NAMES = [
    "lat",
    "latitude",
    "nav_lat",
    "y",
]

LON_NAMES = [
    "lon",
    "longitude",
    "nav_lon",
    "x",
]

TIME_NAMES = [
    "time",
    "date",
    "datetime",
    "valid_time",
    "time_counter",
    "ocean_time",
]


# ======================================================================
# GENERAL HELPERS
# ======================================================================

def print_header(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None

        if isinstance(value, (np.ndarray, list, tuple)):
            arr = np.asarray(value)

            if arr.size != 1:
                return None

            value = arr.reshape(-1)[0]

        if hasattr(value, "item"):
            try:
                value = value.item()
            except Exception:
                pass

        result = float(value)

        if not math.isfinite(result):
            return None

        return result

    except Exception:
        return None


def normalize_scalar_or_array(values: Any) -> List[Any]:
    """
    CRITICAL 0-D FIX.

    Converts:
        scalar       -> [scalar]
        np.array(1)  -> [scalar]
        1-D array    -> list
        higher array -> flattened list

    This prevents:
        TypeError: iteration over a 0-d array
    """
    if values is None:
        return []

    try:
        arr = np.asarray(values)
    except Exception:
        return [values]

    if arr.ndim == 0:
        try:
            return [arr.item()]
        except Exception:
            return [values]

    return list(arr.reshape(-1))


def normalize_name(name: Any) -> str:
    return str(name).strip().lower()


def find_name_case_insensitive(
    names: Iterable[str],
    candidates: Sequence[str],
) -> Optional[str]:

    mapping = {
        normalize_name(name): name
        for name in names
    }

    for candidate in candidates:
        key = normalize_name(candidate)

        if key in mapping:
            return mapping[key]

    # Secondary normalized comparison.
    compact = {
        re.sub(r"[^a-z0-9]", "", normalize_name(name)): name
        for name in names
    }

    for candidate in candidates:
        key = re.sub(r"[^a-z0-9]", "", normalize_name(candidate))

        if key in compact:
            return compact[key]

    return None


def is_missing_value(value: Any, variable: Any = None) -> bool:
    try:
        if value is None:
            return True

        if isinstance(value, (np.ndarray, list, tuple)):
            arr = np.asarray(value)

            if arr.size != 1:
                return True

            value = arr.reshape(-1)[0]

        try:
            if np.ma.is_masked(value):
                return True
        except Exception:
            pass

        numeric = safe_float(value)

        if numeric is not None:
            if not math.isfinite(numeric):
                return True

            # Common fill values.
            if abs(numeric) >= 9.0e3:
                return True

            # NetCDF/CF values often use these.
            if numeric in {
                -9999.0,
                -999.0,
                9999.0,
                1.0e20,
                -1.0e20,
            }:
                return True

        if variable is not None:
            try:
                attrs = getattr(variable, "attrs", {})

                for key in [
                    "_FillValue",
                    "missing_value",
                    "fill_value",
                ]:
                    if key in attrs:
                        missing = normalize_scalar_or_array(attrs[key])

                        for mv in missing:
                            try:
                                if float(value) == float(mv):
                                    return True
                            except Exception:
                                pass
            except Exception:
                pass

        return False

    except Exception:
        return True


# ======================================================================
# DATE/TIME HELPERS
# ======================================================================

def parse_target_date(value: Any) -> Optional[date]:
    if value is None:
        return None

    if isinstance(value, date) and not isinstance(value, datetime):
        return value

    if isinstance(value, datetime):
        return value.date()

    text = str(value).strip()

    if not text:
        return None

    # ISO first.
    try:
        return datetime.fromisoformat(
            text.replace("Z", "+00:00")
        ).date()
    except Exception:
        pass

    try:
        return pd.to_datetime(text, errors="raise").date()
    except Exception:
        return None


def datetime_to_seconds(value: Any) -> Optional[float]:
    """
    Convert a datetime-like object to a comparable Unix timestamp.

    Handles Python datetime, numpy datetime64, pandas Timestamp,
    cftime-like objects and strings where possible.
    """
    if value is None:
        return None

    # Python/pandas datetime.
    if isinstance(value, datetime):
        try:
            return value.timestamp()
        except Exception:
            pass

    if isinstance(value, pd.Timestamp):
        try:
            return value.timestamp()
        except Exception:
            pass

    # numpy datetime64.
    try:
        if isinstance(value, np.datetime64):
            if np.isnat(value):
                return None

            return (
                value.astype("datetime64[ns]").astype("int64")
                / 1_000_000_000.0
            )
    except Exception:
        pass

    # cftime-like object.
    try:
        year = int(value.year)
        month = int(value.month)
        day = int(value.day)
        hour = int(getattr(value, "hour", 0))
        minute = int(getattr(value, "minute", 0))
        second = int(getattr(value, "second", 0))

        dt = datetime(
            year,
            month,
            day,
            hour,
            minute,
            second,
        )

        return dt.timestamp()

    except Exception:
        pass

    # String.
    try:
        parsed = pd.to_datetime(value, errors="raise")

        if isinstance(parsed, pd.Timestamp):
            return parsed.timestamp()

    except Exception:
        pass

    return None


def value_to_date(value: Any) -> Optional[date]:
    """
    Convert any supported time representation to a calendar date.
    """
    if value is None:
        return None

    if isinstance(value, datetime):
        return value.date()

    if isinstance(value, date):
        return value

    if isinstance(value, np.datetime64):
        try:
            if np.isnat(value):
                return None

            return pd.Timestamp(value).date()
        except Exception:
            return None

    try:
        if hasattr(value, "year") and hasattr(value, "month"):
            return date(
                int(value.year),
                int(value.month),
                int(value.day),
            )
    except Exception:
        pass

    try:
        parsed = pd.to_datetime(value, errors="coerce")

        if not pd.isna(parsed):
            return parsed.date()
    except Exception:
        pass

    return None


def parse_cf_numeric_time(
    values: Sequence[Any],
    units: Optional[str],
    calendar: Optional[str] = None,
) -> List[Any]:

    if not units:
        return list(values)

    if xr is not None:
        try:
            decoded = xr.coding.times.decode_cf_datetime(
                np.asarray(values),
                units,
                calendar=calendar or "standard",
                use_cftime=None,
            )

            return normalize_scalar_or_array(decoded)

        except Exception:
            pass

    if netCDF4 is not None:
        try:
            decoded = netCDF4.num2date(
                values,
                units=units,
                calendar=calendar or "standard",
            )

            return normalize_scalar_or_array(decoded)

        except Exception:
            pass

    return list(values)


def find_exact_time_indices(
    values: Any,
    target_date: date,
    units: Optional[str] = None,
    calendar: Optional[str] = None,
) -> Tuple[List[int], List[Any], str]:
    """
    Robust exact-date search.

    IMPORTANT:
    normalize_scalar_or_array() is applied before enumeration.
    This is the direct fix for the crash reported by the user.
    """

    normalized = normalize_scalar_or_array(values)

    if not normalized:
        return [], [], "NO_TIME_VALUES"

    # First try native datetime-like values.
    decoded = list(normalized)

    # Numeric CF time.
    numeric_candidates = []

    all_numeric = True

    for value in decoded:
        try:
            if isinstance(value, (datetime, date, np.datetime64)):
                all_numeric = False
                break

            float(value)
            numeric_candidates.append(value)

        except Exception:
            all_numeric = False
            break

    if all_numeric and units:
        decoded = parse_cf_numeric_time(
            numeric_candidates,
            units,
            calendar,
        )

    indices = []
    matching_values = []

    for index, value in enumerate(decoded):
        current_date = value_to_date(value)

        if current_date is None:
            continue

        if current_date == target_date:
            indices.append(index)
            matching_values.append(value)

    if indices:
        return indices, matching_values, "EXACT_DATE_MATCH"

    return [], [], "NO_EXACT_DATE_MATCH"


# ======================================================================
# GEO HELPERS
# ======================================================================

def haversine_km(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:

    radius = 6371.0088

    p1 = math.radians(lat1)
    p2 = math.radians(lat2)

    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)

    a = (
        math.sin(dp / 2.0) ** 2
        + math.cos(p1)
        * math.cos(p2)
        * math.sin(dl / 2.0) ** 2
    )

    return radius * 2.0 * math.asin(
        min(1.0, math.sqrt(a))
    )


def normalize_longitude(
    longitude: np.ndarray,
) -> np.ndarray:

    arr = np.asarray(longitude, dtype=float)

    return ((arr + 180.0) % 360.0) - 180.0


def nearest_coordinate_index(
    coordinates: Any,
    target: float,
) -> Optional[int]:

    try:
        arr = np.asarray(coordinates)

        if arr.ndim == 0:
            value = safe_float(arr.item())

            if value is None:
                return None

            return 0

        arr = arr.astype(float).reshape(-1)

        valid = np.isfinite(arr)

        if not np.any(valid):
            return None

        distances = np.abs(arr[valid] - target)

        valid_indices = np.flatnonzero(valid)

        return int(valid_indices[np.argmin(distances)])

    except Exception:
        return None


def find_nearest_grid_cell(
    lat_values: Any,
    lon_values: Any,
    target_lat: float,
    target_lon: float,
) -> Optional[Dict[str, Any]]:

    try:
        lat = np.asarray(lat_values, dtype=float)
        lon = np.asarray(lon_values, dtype=float)

        # 1-D regular/curvilinear coordinate handling.
        if lat.ndim == 1 and lon.ndim == 1:
            lat_idx = nearest_coordinate_index(lat, target_lat)

            # Try both [-180,180] and [0,360].
            lon_original = lon.copy()

            target_lon_norm = (
                target_lon % 360.0
                if np.nanmin(lon_original) >= 0
                else target_lon
            )

            lon_idx = nearest_coordinate_index(
                lon_original,
                target_lon_norm,
            )

            if lat_idx is None or lon_idx is None:
                return None

            source_lat = float(lat[lat_idx])
            source_lon = float(lon_original[lon_idx])

            # Convert back to conventional longitude for distance.
            source_lon_distance = (
                source_lon
            )

            if source_lon_distance > 180:
                source_lon_distance -= 360

            distance = haversine_km(
                target_lat,
                target_lon,
                source_lat,
                source_lon_distance,
            )

            return {
                "lat_index": lat_idx,
                "lon_index": lon_idx,
                "source_lat": source_lat,
                "source_lon": source_lon,
                "distance_km": distance,
                "grid_mode": "1D_LAT_LON",
            }

        # 2-D curvilinear coordinates.
        if lat.ndim == 2 and lon.ndim == 2:
            lon_distance = (
                ((lon - target_lon + 180.0) % 360.0)
                - 180.0
            )

            lat_distance = lat - target_lat

            # Approximate squared geographic distance for candidate search.
            score = (
                lat_distance ** 2
                + (
                    lon_distance
                    * np.cos(np.radians(target_lat))
                ) ** 2
            )

            score[~np.isfinite(score)] = np.inf

            if not np.any(np.isfinite(score)):
                return None

            flat_index = int(np.argmin(score))

            row, col = np.unravel_index(
                flat_index,
                lat.shape,
            )

            source_lat = float(lat[row, col])
            source_lon = float(lon[row, col])

            source_lon_distance = source_lon

            if source_lon_distance > 180:
                source_lon_distance -= 360

            distance = haversine_km(
                target_lat,
                target_lon,
                source_lat,
                source_lon_distance,
            )

            return {
                "lat_index": row,
                "lon_index": col,
                "source_lat": source_lat,
                "source_lon": source_lon,
                "distance_km": distance,
                "grid_mode": "2D_CURVILINEAR",
            }

        # Scalar coordinate.
        if lat.ndim == 0 and lon.ndim == 0:
            source_lat = safe_float(lat.item())
            source_lon = safe_float(lon.item())

            if source_lat is None or source_lon is None:
                return None

            source_lon_distance = source_lon

            if source_lon_distance > 180:
                source_lon_distance -= 360

            distance = haversine_km(
                target_lat,
                target_lon,
                source_lat,
                source_lon_distance,
            )

            return {
                "lat_index": 0,
                "lon_index": 0,
                "source_lat": source_lat,
                "source_lon": source_lon,
                "distance_km": distance,
                "grid_mode": "SCALAR",
            }

    except Exception:
        return None

    return None


# ======================================================================
# NETCDF INSPECTION
# ======================================================================

def list_netcdf_files() -> List[Path]:
    found = set()

    for root in DATA_ROOTS:
        if not root.exists():
            continue

        for path in root.rglob("*.nc"):
            if path.is_file():
                found.add(path.resolve())

    return sorted(found)


def open_dataset(path: Path):
    if xr is None:
        raise RuntimeError(
            "xarray is required. Install with: pip install xarray"
        )

    # decode_times=False is deliberate.
    # We decode time ourselves to safely handle scalar coordinates.
    return xr.open_dataset(
        path,
        decode_times=False,
        mask_and_scale=True,
        cache=False,
    )


def detect_feature_variable(
    ds: Any,
    feature: str,
) -> Optional[str]:

    names = list(ds.variables)

    exact = find_name_case_insensitive(
        names,
        FEATURE_VARIABLE_NAMES[feature],
    )

    if exact:
        return exact

    # Attribute-based fallback.
    feature_terms = {
        "sst": [
            "sea surface temperature",
            "sst",
        ],
        "chlorophyll": [
            "chlorophyll",
            "chlor_a",
        ],
        "turbidity": [
            "turbidity",
            "diffuse attenuation",
            "kd_490",
        ],
        "current_speed": [
            "current speed",
            "sea water velocity",
        ],
    }

    for name in names:
        variable = ds[name]

        attrs = getattr(variable, "attrs", {})

        text = " ".join(
            str(attrs.get(k, ""))
            for k in [
                "standard_name",
                "long_name",
                "description",
                "title",
            ]
        ).lower()

        if any(
            term in text
            for term in feature_terms[feature]
        ):
            return name

    return None


def detect_coordinate(
    ds: Any,
    candidates: Sequence[str],
) -> Optional[str]:

    name = find_name_case_insensitive(
        list(ds.variables),
        candidates,
    )

    if name:
        return name

    # Attribute fallback.
    for variable_name in ds.variables:
        variable = ds[variable_name]
        attrs = getattr(variable, "attrs", {})

        standard_name = normalize_name(
            attrs.get("standard_name", "")
        )

        if "latitude" in candidates:
            if standard_name == "latitude":
                return variable_name

        if "longitude" in candidates:
            if standard_name == "longitude":
                return variable_name

    return None


def inspect_dataset_structure(
    path: Path,
) -> Dict[str, Any]:

    result = {
        "path": str(path),
        "open_ok": False,
        "error": "",
        "variables": [],
        "dimensions": {},
        "lat_name": None,
        "lon_name": None,
        "time_name": None,
        "feature_variables": {},
    }

    ds = None

    try:
        ds = open_dataset(path)

        result["open_ok"] = True
        result["variables"] = list(ds.variables)
        result["dimensions"] = {
            str(k): int(v)
            for k, v in ds.sizes.items()
        }

        result["lat_name"] = detect_coordinate(
            ds,
            LAT_NAMES,
        )

        result["lon_name"] = detect_coordinate(
            ds,
            LON_NAMES,
        )

        result["time_name"] = detect_coordinate(
            ds,
            TIME_NAMES,
        )

        for feature in FEATURES:
            result["feature_variables"][feature] = (
                detect_feature_variable(ds, feature)
            )

    except Exception as exc:
        result["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

    finally:
        try:
            if ds is not None:
                ds.close()
        except Exception:
            pass

    return result


# ======================================================================
# VALUE EXTRACTION
# ======================================================================

def extract_source_value(
    variable: Any,
    time_index: Optional[int],
    lat_index: int,
    lon_index: int,
) -> Tuple[Optional[float], str]:

    try:
        dims = list(variable.dims)

        indexers = {}

        # Time dimension.
        if time_index is not None:
            for dim in dims:
                dim_lower = normalize_name(dim)

                if dim_lower in {
                    "time",
                    "date",
                    "datetime",
                    "valid_time",
                    "time_counter",
                    "ocean_time",
                }:
                    indexers[dim] = time_index
                    break

        # Latitude/longitude dimensions.
        lat_dim = None
        lon_dim = None

        for dim in dims:
            d = normalize_name(dim)

            if d in {
                "lat",
                "latitude",
                "nav_lat",
                "y",
            }:
                lat_dim = dim

            if d in {
                "lon",
                "longitude",
                "nav_lon",
                "x",
            }:
                lon_dim = dim

        if lat_dim is not None:
            indexers[lat_dim] = lat_index

        if lon_dim is not None:
            indexers[lon_dim] = lon_index

        # If the variable uses unnamed positional dimensions, use
        # positional fallback below.
        if indexers:
            selected = variable.isel(indexers)
        else:
            selected = variable

        arr = np.asarray(selected.values)

        if arr.size == 0:
            return None, "EMPTY_VALUE"

        # If dimensions remain, take the first only when they are
        # genuinely singleton dimensions. Never spatially average.
        if arr.size > 1:
            arr = arr.reshape(-1)

            if arr.size > 1:
                return None, "AMBIGUOUS_MULTIVALUE"

        value = arr.reshape(-1)[0]

        if is_missing_value(value, variable):
            return None, "MISSING_OR_FILL_VALUE"

        numeric = safe_float(value)

        if numeric is None:
            return None, "NON_NUMERIC_VALUE"

        return numeric, "REAL_FINITE_VALUE"

    except Exception as exc:
        return None, (
            f"VALUE_EXTRACTION_ERROR: "
            f"{type(exc).__name__}: {exc}"
        )


# ======================================================================
# TIME EXTRACTION FROM XARRAY
# ======================================================================

def get_time_values(
    ds: Any,
    time_name: str,
) -> Tuple[List[Any], Optional[str], Optional[str]]:

    variable = ds[time_name]

    raw_values = normalize_scalar_or_array(
        variable.values
    )

    attrs = getattr(variable, "attrs", {})

    units = attrs.get("units")
    calendar = attrs.get("calendar")

    # xarray may store CF metadata in encoding.
    if not units:
        units = variable.encoding.get("units")

    if not calendar:
        calendar = variable.encoding.get("calendar")

    return raw_values, units, calendar


def get_time_dimension_name(
    ds: Any,
    time_name: str,
) -> Optional[str]:

    try:
        variable = ds[time_name]

        if len(variable.dims) == 1:
            return variable.dims[0]

        if len(variable.dims) == 0:
            return None

        # If multiple dimensions exist, use the first only for
        # diagnostic discovery.
        return variable.dims[0]

    except Exception:
        return None


# ======================================================================
# FEATURE AUDIT
# ======================================================================

def audit_file_feature(
    path: Path,
    feature: str,
    target_lat: float,
    target_lon: float,
    target_date: date,
) -> Dict[str, Any]:

    result = {
        "feature": feature,
        "file": str(path),
        "status": "UNKNOWN",
        "variable": "",
        "lat_variable": "",
        "lon_variable": "",
        "time_variable": "",
        "time_status": "",
        "source_date": "",
        "source_lat": "",
        "source_lon": "",
        "distance_km": "",
        "value": "",
        "value_status": "",
        "error": "",
    }

    ds = None

    try:
        ds = open_dataset(path)

        feature_variable_name = detect_feature_variable(
            ds,
            feature,
        )

        if not feature_variable_name:
            result["status"] = "FEATURE_VARIABLE_NOT_FOUND"
            return result

        result["variable"] = feature_variable_name

        lat_name = detect_coordinate(
            ds,
            LAT_NAMES,
        )

        lon_name = detect_coordinate(
            ds,
            LON_NAMES,
        )

        result["lat_variable"] = lat_name or ""
        result["lon_variable"] = lon_name or ""

        if not lat_name or not lon_name:
            result["status"] = "LAT_LON_NOT_FOUND"
            return result

        lat_values = ds[lat_name].values
        lon_values = ds[lon_name].values

        cell = find_nearest_grid_cell(
            lat_values,
            lon_values,
            target_lat,
            target_lon,
        )

        if cell is None:
            result["status"] = "NO_GRID_CELL"
            return result

        result["source_lat"] = cell["source_lat"]
        result["source_lon"] = cell["source_lon"]
        result["distance_km"] = cell["distance_km"]

        if (
            MAX_SOURCE_DISTANCE_KM is not None
            and cell["distance_km"] > MAX_SOURCE_DISTANCE_KM
        ):
            result["status"] = "SOURCE_CELL_TOO_FAR"
            return result

        feature_variable = ds[feature_variable_name]

        time_name = detect_coordinate(
            ds,
            TIME_NAMES,
        )

        result["time_variable"] = time_name or ""

        # --------------------------------------------------------------
        # No time coordinate.
        # --------------------------------------------------------------
        if not time_name:
            # A static dataset cannot prove an exact date.
            result["status"] = "NO_TIME_COORDINATE"
            result["time_status"] = "DATE_NOT_PROVABLE"
            return result

        raw_time_values, units, calendar = get_time_values(
            ds,
            time_name,
        )

        time_indices, matching_times, time_status = (
            find_exact_time_indices(
                raw_time_values,
                target_date,
                units=units,
                calendar=calendar,
            )
        )

        result["time_status"] = time_status

        if not time_indices:
            result["status"] = "NO_EXACT_DATE"
            return result

        # --------------------------------------------------------------
        # Exact date found.
        #
        # If a file contains multiple timestamps on the same calendar
        # day, inspect each one. We do NOT average them.
        # --------------------------------------------------------------

        time_dim = get_time_dimension_name(
            ds,
            time_name,
        )

        candidate_rows = []

        for position, time_index in enumerate(time_indices):

            actual_time = (
                matching_times[position]
                if position < len(matching_times)
                else ""
            )

            value, value_status = extract_source_value(
                feature_variable,
                time_index=time_index
                if time_dim is not None
                else None,
                lat_index=cell["lat_index"],
                lon_index=cell["lon_index"],
            )

            candidate_rows.append(
                (
                    value,
                    value_status,
                    actual_time,
                )
            )

        # Choose a real finite value if one exists.
        real_candidates = [
            item
            for item in candidate_rows
            if item[0] is not None
        ]

        if not real_candidates:
            result["status"] = "EXACT_DATE_BUT_NO_REAL_VALUE"
            result["value_status"] = (
                "; ".join(
                    sorted(
                        set(
                            item[1]
                            for item in candidate_rows
                        )
                    )
                )
            )
            return result

        # IMPORTANT:
        # Do not average multiple timestamps.
        # Select the first real exact-date observation only for
        # diagnostic reporting.
        value, value_status, actual_time = (
            real_candidates[0]
        )

        result["status"] = "REAL_EXACT_DATE_VALUE_FOUND"
        result["source_date"] = str(
            value_to_date(actual_time)
            or target_date
        )
        result["value"] = value
        result["value_status"] = value_status

        return result

    except Exception as exc:
        result["status"] = "AUDIT_ERROR"
        result["error"] = (
            f"{type(exc).__name__}: {exc}"
        )
        return result

    finally:
        try:
            if ds is not None:
                ds.close()
        except Exception:
            pass


# ======================================================================
# SOURCE INVENTORY
# ======================================================================

def build_source_inventory(
    files: Sequence[Path],
) -> pd.DataFrame:

    rows = []

    print_header("3. BUILDING RAW NETCDF SOURCE INVENTORY")

    print(
        f"Found NetCDF files: {len(files)}"
    )

    for number, path in enumerate(files, start=1):

        if PRINT_EVERY_FILE:
            print(
                f"[{number}/{len(files)}] {path}"
            )

        info = inspect_dataset_structure(path)

        feature_variables = info.get(
            "feature_variables",
            {},
        )

        rows.append(
            {
                "file": str(path),
                "open_ok": info["open_ok"],
                "error": info["error"],
                "lat_variable": (
                    info["lat_name"] or ""
                ),
                "lon_variable": (
                    info["lon_name"] or ""
                ),
                "time_variable": (
                    info["time_name"] or ""
                ),
                "sst_variable": (
                    feature_variables.get("sst")
                    or ""
                ),
                "chlorophyll_variable": (
                    feature_variables.get(
                        "chlorophyll"
                    )
                    or ""
                ),
                "turbidity_variable": (
                    feature_variables.get(
                        "turbidity"
                    )
                    or ""
                ),
                "current_speed_variable": (
                    feature_variables.get(
                        "current_speed"
                    )
                    or ""
                ),
                "dimensions": str(
                    info["dimensions"]
                ),
            }
        )

    dataframe = pd.DataFrame(rows)

    OUTPUT_INVENTORY.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        OUTPUT_INVENTORY,
        index=False,
    )

    print()
    print(
        "Source inventory written:"
    )
    print(
        OUTPUT_INVENTORY
    )

    return dataframe


# ======================================================================
# LOAD VERIFIED NEGATIVES
# ======================================================================

def find_column(
    dataframe: pd.DataFrame,
    candidates: Sequence[str],
) -> Optional[str]:

    mapping = {
        normalize_name(column): column
        for column in dataframe.columns
    }

    for candidate in candidates:
        key = normalize_name(candidate)

        if key in mapping:
            return mapping[key]

    return None


def load_verified_negatives() -> pd.DataFrame:

    if not NEGATIVE_FILE.exists():
        raise FileNotFoundError(
            "Verified negative file not found:\n"
            f"{NEGATIVE_FILE}"
        )

    df = pd.read_csv(
        NEGATIVE_FILE
    )

    lat_col = find_column(
        df,
        [
            "latitude",
            "lat",
        ],
    )

    lon_col = find_column(
        df,
        [
            "longitude",
            "lon",
        ],
    )

    date_col = find_column(
        df,
        [
            "date",
            "eventDate",
            "event_date",
            "observation_date",
            "target_date",
        ],
    )

    if not lat_col:
        raise ValueError(
            "Latitude column not found in verified negatives."
        )

    if not lon_col:
        raise ValueError(
            "Longitude column not found in verified negatives."
        )

    if not date_col:
        raise ValueError(
            "Date column not found in verified negatives."
        )

    normalized = pd.DataFrame(
        {
            "latitude": pd.to_numeric(
                df[lat_col],
                errors="coerce",
            ),
            "longitude": pd.to_numeric(
                df[lon_col],
                errors="coerce",
            ),
            "date": pd.to_datetime(
                df[date_col],
                errors="coerce",
            ).dt.date,
        }
    )

    # Keep only rows that are actually usable.
    normalized = normalized.dropna(
        subset=[
            "latitude",
            "longitude",
            "date",
        ]
    ).reset_index(drop=True)

    return normalized


# ======================================================================
# MAIN AUDIT
# ======================================================================

def main() -> None:

    print_header(
        "SARGAWATCH STEP 57\n"
        "RAW NETCDF COVERAGE AUDIT"
    )

    print()
    print("SCIENTIFIC SAFETY MODE")
    print()
    print("  Read-only audit")
    print("  Existing labels preserved")
    print("  No labels created")
    print("  No negative labels created")
    print("  No synthetic values")
    print("  No imputation")
    print("  No interpolation")
    print("  No spatial averaging")
    print("  No temporal substitution")
    print("  Exact target date required")
    print()
    print(
        "CRITICAL FIX:"
    )
    print(
        "  Scalar / 0-D NetCDF coordinates are normalized"
    )
    print(
        "  before iteration."
    )

    # --------------------------------------------------------------
    # 1. Load verified negatives.
    # --------------------------------------------------------------

    print_header(
        "1. LOADING VERIFIED NEGATIVES"
    )

    negatives = load_verified_negatives()

    print(
        f"Verified negatives loaded: "
        f"{len(negatives)}"
    )

    for index, row in negatives.iterrows():
        print()
        print(
            f"NEGATIVE {index + 1}"
        )
        print(
            f"  Latitude : {row['latitude']}"
        )
        print(
            f"  Longitude: {row['longitude']}"
        )
        print(
            f"  Date     : {row['date']}"
        )

    # --------------------------------------------------------------
    # 2. Find raw NetCDF files.
    # --------------------------------------------------------------

    print_header(
        "2. DISCOVERING RAW NETCDF SOURCES"
    )

    files = list_netcdf_files()

    if not files:
        raise RuntimeError(
            "No .nc files found under datasets/processed_data."
        )

    # --------------------------------------------------------------
    # 3. Source inventory.
    # --------------------------------------------------------------

    inventory = build_source_inventory(
        files
    )

    # --------------------------------------------------------------
    # 4. Exact date + source cell + real value audit.
    # --------------------------------------------------------------

    print_header(
        "4. AUDITING EXACT DATE + SOURCE CELL + REAL VALUE"
    )

    audit_rows = []

    # Only files that potentially contain the feature are checked.
    inventory_records = inventory.to_dict(
        orient="records"
    )

    for negative_index, negative in negatives.iterrows():

        target_lat = float(
            negative["latitude"]
        )
        target_lon = float(
            negative["longitude"]
        )
        target_date = negative["date"]

        print()
        print("-" * 78)
        print(
            f"NEGATIVE {negative_index + 1}"
        )
        print(
            f"  Latitude : {target_lat}"
        )
        print(
            f"  Longitude: {target_lon}"
        )
        print(
            f"  Date     : {target_date}"
        )

        for feature in FEATURES:

            print()
            print(
                f"  >>> FEATURE: {feature}"
            )

            feature_file_results = []

            for inventory_row in inventory_records:

                file_path = Path(
                    inventory_row["file"]
                )

                if not inventory_row["open_ok"]:
                    continue

                variable_name = inventory_row.get(
                    f"{feature}_variable",
                    "",
                )

                if not variable_name:
                    continue

                result = audit_file_feature(
                    file_path,
                    feature,
                    target_lat,
                    target_lon,
                    target_date,
                )

                result[
                    "negative_index"
                ] = negative_index + 1

                result[
                    "target_latitude"
                ] = target_lat

                result[
                    "target_longitude"
                ] = target_lon

                result[
                    "target_date"
                ] = str(target_date)

                feature_file_results.append(
                    result
                )

                if (
                    result["status"]
                    == "REAL_EXACT_DATE_VALUE_FOUND"
                ):
                    print(
                        "      REAL EXACT-DATE VALUE FOUND"
                    )
                    print(
                        f"      File     : "
                        f"{file_path.name}"
                    )
                    print(
                        f"      Variable : "
                        f"{result['variable']}"
                    )
                    print(
                        f"      Source   : "
                        f"({result['source_lat']}, "
                        f"{result['source_lon']})"
                    )
                    print(
                        f"      Distance : "
                        f"{result['distance_km']:.4f} km"
                    )
                    print(
                        f"      Value    : "
                        f"{result['value']}"
                    )

            audit_rows.extend(
                feature_file_results
            )

            # Summary for feature.
            found = [
                row
                for row in feature_file_results
                if row["status"]
                == "REAL_EXACT_DATE_VALUE_FOUND"
            ]

            if found:
                print(
                    f"      SUMMARY: "
                    f"{len(found)} raw source file(s) "
                    f"contain a real exact-date value."
                )
            else:
                print(
                    "      SUMMARY: "
                    "No raw source file produced a "
                    "real exact-date value."
                )

    # --------------------------------------------------------------
    # 5. Save complete audit.
    # --------------------------------------------------------------

    print_header(
        "5. WRITING AUDIT OUTPUT"
    )

    audit_df = pd.DataFrame(
        audit_rows
    )

    OUTPUT_AUDIT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    audit_df.to_csv(
        OUTPUT_AUDIT,
        index=False,
    )

    print(
        "Audit written:"
    )
    print(
        OUTPUT_AUDIT
    )

    # --------------------------------------------------------------
    # 6. Final scientific summary.
    # --------------------------------------------------------------

    print_header(
        "6. FINAL SUMMARY"
    )

    if audit_df.empty:
        print(
            "No feature/file audit rows were generated."
        )
        return

    for negative_index in sorted(
        audit_df["negative_index"].unique()
    ):

        print()
        print(
            f"NEGATIVE {negative_index}"
        )

        for feature in FEATURES:

            subset = audit_df[
                (
                    audit_df[
                        "negative_index"
                    ]
                    == negative_index
                )
                & (
                    audit_df["feature"]
                    == feature
                )
            ]

            exact = subset[
                subset["status"]
                == "REAL_EXACT_DATE_VALUE_FOUND"
            ]

            if len(exact) > 0:
                print(
                    f"  {feature:16s}: "
                    f"REAL EXACT-DATE VALUE FOUND "
                    f"({len(exact)} file(s))"
                )
            else:
                exact_date = subset[
                    subset["status"]
                    == "NO_EXACT_DATE"
                ]

                too_far = subset[
                    subset["status"]
                    == "SOURCE_CELL_TOO_FAR"
                ]

                no_value = subset[
                    subset["status"]
                    == "EXACT_DATE_BUT_NO_REAL_VALUE"
                ]

                print(
                    f"  {feature:16s}: "
                    f"NO ACCEPTABLE REAL VALUE "
                    f"(exact-date files={len(exact_date)}, "
                    f"too-far={len(too_far)}, "
                    f"no-real-value={len(no_value)})"
                )

    print()
    print(
        "STEP 57 COMPLETE."
    )
    print()
    print(
        "The audit did NOT modify the verified negative labels."
    )
    print(
        "The 0-D array crash is fixed by "
        "normalize_scalar_or_array()."
    )


if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        print()
        print(
            "AUDIT INTERRUPTED BY USER."
        )

    except Exception as exc:
        print()
        print("=" * 78)
        print("FATAL ERROR")
        print("=" * 78)
        print(
            f"{type(exc).__name__}: {exc}"
        )
        traceback.print_exc()
        raise
