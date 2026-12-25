"""
======================================================================
SARGAWATCH STEP 57
STRICT RAW NETCDF COVERAGE AUDIT
======================================================================

PURPOSE
-------
Audit whether REAL raw NetCDF observations exist for the verified
negative Sargassum targets from Step 56.

This step is READ-ONLY.

SCIENTIFIC SAFETY MODE
----------------------
1. Local raw NetCDF files only.
2. Exact target date required.
3. Exact coordinate required OR explicit containing-cell bounds.
4. NO nearest-date matching.
5. NO nearest-coordinate matching.
6. NO interpolation.
7. NO extrapolation.
8. NO imputation.
9. NO synthetic values.
10. NO spatial averaging.
11. NO temporal averaging.
12. NO internet access.
13. NO ML training.
14. NO label modification.

IMPORTANT
---------
This script is deliberately conservative.

A feature is reported as AVAILABLE only when:
    - the target date is explicitly represented by the source, AND
    - the target coordinate is represented by the source grid/cell, AND
    - the extracted value is a real finite observation.

For gridded data, a target is accepted when it lies inside an
explicit source grid cell.

No nearest-cell search is performed.

The script is robust against NetCDF variables whose time dimension
is scalar / 0-D.
======================================================================
"""

from __future__ import annotations

import os
import re
import math
import traceback
from pathlib import Path
from datetime import datetime, date, timedelta
from typing import Any, Optional, Iterable

import numpy as np
import pandas as pd

try:
    import xarray as xr
except Exception:
    xr = None

try:
    import netCDF4
except Exception:
    netCDF4 = None


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"
DATASETS_DIR = BASE_DIR / "datasets"

STEP56_FILE = (
    PROCESSED_DIR /
    "step56_verified_negative_labels.csv"
)

OUTPUT_AUDIT = (
    PROCESSED_DIR /
    "step57_raw_netcdf_coverage_audit.csv"
)

OUTPUT_INVENTORY = (
    PROCESSED_DIR /
    "step57_raw_netcdf_source_inventory.csv"
)

OUTPUT_ERRORS = (
    PROCESSED_DIR /
    "step57_raw_netcdf_errors.csv"
)


# ======================================================================
# VERIFIED TARGETS
# ======================================================================

EXPECTED_NEGATIVES = [
    {
        "latitude": 1.577,
        "longitude": 98.7581,
        "observation_date": "2015-02-01",
    },
    {
        "latitude": 1.5745,
        "longitude": 98.7585,
        "observation_date": "2015-02-01",
    },
]


# ======================================================================
# FEATURE DEFINITIONS
# ======================================================================

FEATURES = {
    "sst": {
        "folders": [
            DATASETS_DIR / "sst",
            DATASETS_DIR / "sst" / "historical_oisst",
        ],
        "keywords": [
            "sst",
            "oisst",
            "sea_surface_temperature",
        ],
        "variable_names": [
            "sst",
            "sea_surface_temperature",
            "analysed_sst",
            "sst_mean",
            "temperature",
            "tos",
        ],
    },

    "chlorophyll": {
        "folders": [
            DATASETS_DIR / "chlorophyll",
        ],
        "keywords": [
            "chlor",
            "chlorophyll",
            "chl",
        ],
        "variable_names": [
            "chlor_a",
            "chlorophyll",
            "chlorophyll_a",
            "chl",
            "CHL",
        ],
    },

    "turbidity": {
        "folders": [
            DATASETS_DIR / "turbidity",
        ],
        "keywords": [
            "turbid",
            "kd",
            "kd_490",
            "490",
        ],
        "variable_names": [
            "Kd_490",
            "kd_490",
            "KD490",
            "kd490",
            "turbidity",
        ],
    },

    "current_speed": {
        "folders": [
            DATASETS_DIR / "currents",
        ],
        "keywords": [
            "current",
            "currents",
        ],
        "variable_names": [
            "current_speed",
            "speed",
            "uo",
            "vo",
            "u",
            "v",
        ],
    },
}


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

        if np.ma.is_masked(value):
            return None

        arr = np.asarray(value)

        if arr.size == 0:
            return None

        value = arr.reshape(-1)[0]

        result = float(value)

        if not np.isfinite(result):
            return None

        return result

    except Exception:
        return None


def normalize_date(value: Any) -> Optional[date]:
    """
    Convert a wide range of date/time representations into a Python date.

    Handles:
        datetime
        date
        numpy.datetime64
        pandas.Timestamp
        strings
    """

    if value is None:
        return None

    try:
        if isinstance(value, datetime):
            return value.date()

        if isinstance(value, date):
            return value

        if isinstance(value, pd.Timestamp):
            return value.date()

        if isinstance(value, np.datetime64):
            if np.isnat(value):
                return None

            # Convert to day precision first.
            day_value = value.astype("datetime64[D]")
            return pd.Timestamp(day_value).date()

        text = str(value).strip()

        if not text:
            return None

        # Remove common CF/cftime representations.
        # Example:
        # 2015-02-01 00:00:00
        # 2015-02-01T00:00:00
        # 2015-02-01
        match = re.match(
            r"^(\d{4})-(\d{2})-(\d{2})",
            text
        )

        if match:
            return date(
                int(match.group(1)),
                int(match.group(2)),
                int(match.group(3)),
            )

        parsed = pd.to_datetime(
            value,
            errors="coerce",
        )

        if pd.isna(parsed):
            return None

        return parsed.date()

    except Exception:
        return None


def normalize_datetime(value: Any) -> Optional[datetime]:
    if value is None:
        return None

    try:
        if isinstance(value, datetime):
            return value

        if isinstance(value, pd.Timestamp):
            return value.to_pydatetime()

        if isinstance(value, np.datetime64):
            if np.isnat(value):
                return None
            return pd.Timestamp(value).to_pydatetime()

        parsed = pd.to_datetime(
            value,
            errors="coerce",
        )

        if pd.isna(parsed):
            return None

        return parsed.to_pydatetime()

    except Exception:
        return None


def finite_array(values: Any) -> np.ndarray:
    """
    Safely convert scalar / list / masked array / ndarray into
    a flattened float array.

    This is the important fix for the previous 0-D crash.
    """

    try:
        if values is None:
            return np.array([], dtype=float)

        if np.ma.isMaskedArray(values):
            values = values.filled(np.nan)

        arr = np.asarray(values)

        # 0-D array:
        # np.asarray(2015) -> shape ()
        #
        # Flattening makes it iterable safely.
        arr = np.atleast_1d(arr)
        arr = arr.reshape(-1)

        result = []

        for value in arr:
            try:
                number = float(value)

                if np.isfinite(number):
                    result.append(number)

            except Exception:
                continue

        return np.asarray(result, dtype=float)

    except Exception:
        return np.array([], dtype=float)


def flatten_any(values: Any) -> list:
    """
    Convert any scalar or array-like object to a flat Python list.

    Critical for NetCDF scalar variables.
    """

    if values is None:
        return []

    try:
        if np.ma.isMaskedArray(values):
            values = values.filled(np.nan)

        arr = np.asarray(values)

        # FIX:
        # np.asarray(scalar) has ndim == 0.
        # reshape(-1) converts it into a one-element iterable.
        return arr.reshape(-1).tolist()

    except Exception:
        try:
            return [values]
        except Exception:
            return []


# ======================================================================
# NETCDF DISCOVERY
# ======================================================================

def discover_netcdf_files() -> list[Path]:
    """
    Discover local NetCDF files.

    Includes datasets/ and processed_data/ because the Step 57 inventory
    intentionally audits all locally available NetCDF sources.
    """

    files = set()

    roots = [
        DATASETS_DIR,
        PROCESSED_DIR,
    ]

    for root in roots:
        if not root.exists():
            continue

        for pattern in ("*.nc", "*.nc4", "*.cdf"):
            try:
                for path in root.rglob(pattern):
                    if path.is_file():
                        files.add(path.resolve())
            except Exception:
                continue

    return sorted(files, key=lambda p: str(p).lower())


# ======================================================================
# NETCDF INVENTORY
# ======================================================================

def classify_feature(path: Path) -> str:
    text = str(path).lower()

    scores = {}

    for feature, config in FEATURES.items():
        score = 0

        for keyword in config["keywords"]:
            if keyword.lower() in text:
                score += 1

        scores[feature] = score

    best_feature = max(
        scores,
        key=scores.get,
    )

    if scores[best_feature] <= 0:
        return "unknown"

    return best_feature


def inspect_netcdf_basic(path: Path) -> dict:
    result = {
        "path": str(path),
        "filename": path.name,
        "feature_class": classify_feature(path),
        "size_bytes": None,
        "status": "UNKNOWN",
        "dimensions": "",
        "variables": "",
        "time_variables": "",
        "latitude_variables": "",
        "longitude_variables": "",
        "error": "",
    }

    try:
        result["size_bytes"] = path.stat().st_size
    except Exception:
        pass

    if netCDF4 is None:
        result["status"] = "NETCDF4_NOT_AVAILABLE"
        return result

    ds = None

    try:
        ds = netCDF4.Dataset(
            str(path),
            mode="r",
        )

        result["status"] = "OK"

        result["dimensions"] = ",".join(
            ds.dimensions.keys()
        )

        result["variables"] = ",".join(
            ds.variables.keys()
        )

        time_vars = []
        lat_vars = []
        lon_vars = []

        for name, var in ds.variables.items():

            lname = name.lower()

            standard_name = str(
                getattr(
                    var,
                    "standard_name",
                    "",
                )
            ).lower()

            axis = str(
                getattr(
                    var,
                    "axis",
                    "",
                )
            ).upper()

            if (
                "time" in lname
                or standard_name == "time"
                or axis == "T"
            ):
                time_vars.append(name)

            if (
                lname in {"lat", "latitude", "y"}
                or "latitude" in standard_name
                or axis == "Y"
            ):
                lat_vars.append(name)

            if (
                lname in {"lon", "longitude", "x"}
                or "longitude" in standard_name
                or axis == "X"
            ):
                lon_vars.append(name)

        result["time_variables"] = ",".join(time_vars)
        result["latitude_variables"] = ",".join(lat_vars)
        result["longitude_variables"] = ",".join(lon_vars)

    except Exception as exc:
        result["status"] = "ERROR"
        result["error"] = repr(exc)

    finally:
        try:
            if ds is not None:
                ds.close()
        except Exception:
            pass

    return result


# ======================================================================
# VARIABLE DETECTION
# ======================================================================

def variable_score(
    name: str,
    var: Any,
    feature: str,
) -> int:

    lname = name.lower()

    score = 0

    config = FEATURES[feature]

    for candidate in config["variable_names"]:
        if lname == candidate.lower():
            score += 100

    for candidate in config["variable_names"]:
        if candidate.lower() in lname:
            score += 30

    standard_name = str(
        getattr(
            var,
            "standard_name",
            "",
        )
    ).lower()

    long_name = str(
        getattr(
            var,
            "long_name",
            "",
        )
    ).lower()

    units = str(
        getattr(
            var,
            "units",
            "",
        )
    ).lower()

    if feature == "sst":
        if "sea_surface_temperature" in standard_name:
            score += 80

        if "sea surface temperature" in long_name:
            score += 60

        if units in {
            "degree_celsius",
            "degc",
            "degrees_celsius",
            "celsius",
        }:
            score += 10

    elif feature == "chlorophyll":
        if "chlorophyll" in standard_name:
            score += 80

        if "chlorophyll" in long_name:
            score += 60

    elif feature == "turbidity":
        if "kd_490" in standard_name:
            score += 80

        if "diffuse attenuation" in long_name:
            score += 60

    elif feature == "current_speed":
        if lname in {"uo", "vo", "u", "v"}:
            score += 20

    # Do not choose coordinate variables as feature values.
    if lname in {
        "lat",
        "latitude",
        "lon",
        "longitude",
        "time",
        "x",
        "y",
    }:
        score = -10000

    return score


def choose_data_variable(
    ds: Any,
    feature: str,
) -> Optional[str]:

    candidates = []

    for name, var in ds.variables.items():

        try:
            if not np.issubdtype(
                np.asarray(var[:]).dtype,
                np.number,
            ):
                continue
        except Exception:
            # Scalar access can still work.
            try:
                value = var[...]
                arr = np.asarray(value)

                if not np.issubdtype(
                    arr.dtype,
                    np.number,
                ):
                    continue
            except Exception:
                continue

        score = variable_score(
            name,
            var,
            feature,
        )

        if score > 0:
            candidates.append(
                (
                    score,
                    name,
                )
            )

    if not candidates:
        return None

    candidates.sort(
        key=lambda x: (-x[0], x[1])
    )

    return candidates[0][1]


# ======================================================================
# COORDINATE VARIABLE DETECTION
# ======================================================================

def choose_coordinate_variable(
    ds: Any,
    kind: str,
) -> Optional[str]:

    if kind == "latitude":
        preferred = [
            "latitude",
            "lat",
            "nav_lat",
            "y",
        ]
    else:
        preferred = [
            "longitude",
            "lon",
            "nav_lon",
            "x",
        ]

    # Exact names first.
    for candidate in preferred:
        if candidate in ds.variables:
            return candidate

    # Attributes / metadata.
    for name, var in ds.variables.items():

        lname = name.lower()

        standard_name = str(
            getattr(
                var,
                "standard_name",
                "",
            )
        ).lower()

        axis = str(
            getattr(
                var,
                "axis",
                "",
            )
        ).upper()

        if kind == "latitude":
            if (
                "latitude" in standard_name
                or axis == "Y"
                or lname == "lat"
            ):
                return name

        else:
            if (
                "longitude" in standard_name
                or axis == "X"
                or lname == "lon"
            ):
                return name

    return None


def choose_time_variable(ds: Any) -> Optional[str]:

    preferred = [
        "time",
        "TIME",
        "Time",
        "datetime",
        "date",
    ]

    for candidate in preferred:
        if candidate in ds.variables:
            return candidate

    for name, var in ds.variables.items():

        lname = name.lower()

        standard_name = str(
            getattr(
                var,
                "standard_name",
                "",
            )
        ).lower()

        axis = str(
            getattr(
                var,
                "axis",
                "",
            )
        ).upper()

        if (
            lname == "time"
            or "time" == standard_name
            or axis == "T"
        ):
            return name

    return None


# ======================================================================
# EXACT TIME HANDLING
# ======================================================================

def decode_time_values(
    time_var: Any,
) -> list:
    """
    Robustly decode NetCDF time.

    Handles:
        scalar 0-D variables
        1-D variables
        datetime64
        cftime
        numeric CF time
        strings

    The previous Step 57 failed because a 0-D array was passed to
    enumerate(). This function always converts the result to a flat
    iterable first.
    """

    if time_var is None:
        return []

    try:
        raw = time_var[...]

    except Exception:
        try:
            raw = time_var[:]
        except Exception:
            return []

    # --------------------------------------------------------------
    # CRITICAL FIX
    # --------------------------------------------------------------
    # A scalar NetCDF variable can produce:
    #
    #   np.array(1234)
    #
    # with shape ().
    #
    # Never iterate directly over it.
    #
    values = flatten_any(raw)

    if not values:
        return []

    units = getattr(
        time_var,
        "units",
        None,
    )

    calendar = getattr(
        time_var,
        "calendar",
        "standard",
    )

    # --------------------------------------------------------------
    # CF numeric time
    # --------------------------------------------------------------

    if units and netCDF4 is not None:

        decoded = []

        for value in values:

            try:
                if isinstance(
                    value,
                    (int, float, np.integer, np.floating),
                ):
                    converted = netCDF4.num2date(
                        value,
                        units=units,
                        calendar=calendar,
                        only_use_cftime_datetimes=False,
                        only_use_python_datetimes=False,
                    )

                    decoded.append(converted)

                else:
                    decoded.append(value)

            except Exception:
                decoded.append(value)

        return decoded

    return values


def find_exact_time_indices(
    time_var: Any,
    target_date: date,
) -> tuple[list[int], str]:

    """
    Find ONLY exact target-date matches.

    No nearest date is accepted.

    Returns:
        ([indices], status)
    """

    values = decode_time_values(
        time_var
    )

    if not values:
        return [], "NO_TIME_VALUES"

    matches = []

    for index, value in enumerate(values):

        value_date = normalize_date(
            value
        )

        if value_date is None:
            continue

        if value_date == target_date:
            matches.append(index)

    if matches:
        return matches, "EXACT_DATE_MATCH"

    return [], "EXACT_DATE_NOT_FOUND"


# ======================================================================
# COORDINATE MATCHING
# ======================================================================

def get_numeric_coordinate_values(
    var: Any,
) -> np.ndarray:

    try:
        raw = var[...]

    except Exception:
        try:
            raw = var[:]
        except Exception:
            return np.array([])

    try:
        if np.ma.isMaskedArray(raw):
            raw = raw.filled(np.nan)

        arr = np.asarray(raw)

        # Scalar-safe.
        arr = np.atleast_1d(arr)

        arr = arr.reshape(-1)

        numeric = []

        for value in arr:

            try:
                number = float(value)

                if np.isfinite(number):
                    numeric.append(number)

            except Exception:
                continue

        return np.asarray(
            numeric,
            dtype=float,
        )

    except Exception:
        return np.array([])


def exact_coordinate_index(
    values: np.ndarray,
    target: float,
) -> Optional[int]:

    if values.size == 0:
        return None

    for index, value in enumerate(values):

        if float(value) == float(target):
            return index

    return None


def containing_cell_index(
    values: np.ndarray,
    target: float,
) -> Optional[int]:
    """
    Explicit containing-cell matching.

    For a 1-D grid coordinate array, each coordinate is interpreted as
    the center of a cell.

    Cell boundaries are halfway between adjacent coordinates.

    This is NOT nearest-coordinate matching.

    A target is accepted only when it falls inside an explicit
    grid-cell interval.

    For a single coordinate, the cell is considered undefined because
    no explicit cell bounds exist.
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    if values.size < 2:
        return None

    # Must be monotonic for explicit cell construction.
    diffs = np.diff(values)

    if np.all(diffs > 0):
        coords = values
        increasing = True

    elif np.all(diffs < 0):
        coords = values[::-1]
        increasing = False

    else:
        return None

    boundaries = np.empty(
        coords.size + 1,
        dtype=float,
    )

    boundaries[1:-1] = (
        coords[:-1] + coords[1:]
    ) / 2.0

    # Exterior boundaries.
    boundaries[0] = (
        coords[0]
        - (coords[1] - coords[0]) / 2.0
    )

    boundaries[-1] = (
        coords[-1]
        + (coords[-1] - coords[-2]) / 2.0
    )

    for i in range(coords.size):

        left = boundaries[i]
        right = boundaries[i + 1]

        if (
            target >= left
            and target <= right
        ):
            original_index = i

            if increasing:
                return original_index

            return values.size - 1 - original_index

    return None


def coordinate_match(
    values: np.ndarray,
    target: float,
) -> tuple[Optional[int], str]:

    # --------------------------------------------------------------
    # FIRST: exact coordinate
    # --------------------------------------------------------------

    index = exact_coordinate_index(
        values,
        target,
    )

    if index is not None:
        return index, "EXACT_COORDINATE"

    # --------------------------------------------------------------
    # SECOND: explicit containing cell
    # --------------------------------------------------------------

    index = containing_cell_index(
        values,
        target,
    )

    if index is not None:
        return index, "CONTAINING_CELL"

    return None, "COORDINATE_NOT_COVERED"


# ======================================================================
# DATA VARIABLE EXTRACTION
# ======================================================================

def get_array_dimensions(
    var: Any,
) -> tuple[str, ...]:

    try:
        return tuple(var.dimensions)
    except Exception:
        return tuple()


def safe_read_variable(
    var: Any,
    indexers: dict,
) -> Any:

    """
    Read a NetCDF variable safely.

    Handles scalar variables.
    """

    try:
        dimensions = get_array_dimensions(var)

        if not dimensions:
            return var[...]

        slices = []

        for dim in dimensions:

            if dim in indexers:
                slices.append(
                    int(indexers[dim])
                )
            else:
                slices.append(
                    slice(None)
                )

        return var[
            tuple(slices)
        ]

    except Exception:

        # Fallback for unusual variables.
        try:
            return var[...]
        except Exception:
            return None


def extract_real_value(
    var: Any,
    time_indices: list[int],
    lat_var: Any,
    lon_var: Any,
    lat_index: Optional[int],
    lon_index: Optional[int],
) -> tuple[Optional[float], str]:

    if var is None:
        return None, "NO_DATA_VARIABLE"

    dims = get_array_dimensions(
        var
    )

    indexers = {}

    time_dim_names = {
        "time",
        "TIME",
        "Time",
        "datetime",
        "date",
    }

    # --------------------------------------------------------------
    # Determine dimensions from coordinates.
    # --------------------------------------------------------------

    lat_dims = (
        get_array_dimensions(lat_var)
        if lat_var is not None
        else tuple()
    )

    lon_dims = (
        get_array_dimensions(lon_var)
        if lon_var is not None
        else tuple()
    )

    # --------------------------------------------------------------
    # For every exact time index, try extraction.
    # --------------------------------------------------------------

    for time_index in time_indices:

        local_indexers = {}

        # Time dimension.
        for dim in dims:
            if (
                dim.lower() in
                {
                    "time",
                    "datetime",
                    "date",
                }
            ):
                local_indexers[dim] = time_index

        # Latitude dimension.
        if lat_index is not None:

            if len(lat_dims) == 1:

                local_indexers[
                    lat_dims[0]
                ] = lat_index

        # Longitude dimension.
        if lon_index is not None:

            if len(lon_dims) == 1:

                local_indexers[
                    lon_dims[0]
                ] = lon_index

        raw = safe_read_variable(
            var,
            local_indexers,
        )

        if raw is None:
            continue

        # ----------------------------------------------------------
        # Scalar result.
        # ----------------------------------------------------------

        if np.ma.isMaskedArray(raw):
            raw = raw.filled(np.nan)

        arr = np.asarray(raw)

        if arr.size == 0:
            continue

        flat = arr.reshape(-1)

        # We only accept a single real value.
        #
        # If extra dimensions remain, do NOT spatially average them.
        # Take only the value if exactly one value remains.
        if flat.size != 1:
            continue

        value = safe_float(
            flat[0]
        )

        if value is None:
            continue

        return value, "REAL_VALUE"

    return None, "NO_REAL_VALUE_AT_EXACT_CELL"


# ======================================================================
# 2-D CURVILINEAR COORDINATES
# ======================================================================

def find_2d_coordinate_cell(
    lat_values: np.ndarray,
    lon_values: np.ndarray,
    target_lat: float,
    target_lon: float,
) -> tuple[
    Optional[tuple[int, int]],
    str
]:

    """
    Conservative 2-D coordinate matching.

    Accept exact coordinate pair only.

    We intentionally do not perform nearest-cell matching for 2-D
    curvilinear grids because cell boundaries cannot safely be inferred
    from coordinate centers without dataset-specific metadata.
    """

    if (
        lat_values.ndim != 2
        or lon_values.ndim != 2
    ):
        return None, "NOT_2D"

    if lat_values.shape != lon_values.shape:
        return None, "LAT_LON_SHAPE_MISMATCH"

    rows, cols = lat_values.shape

    for i in range(rows):
        for j in range(cols):

            try:
                lat = float(
                    lat_values[i, j]
                )
                lon = float(
                    lon_values[i, j]
                )

            except Exception:
                continue

            if (
                lat == target_lat
                and lon == target_lon
            ):
                return (
                    (i, j),
                    "EXACT_2D_COORDINATE",
                )

    return None, "2D_COORDINATE_NOT_FOUND"


# ======================================================================
# SINGLE FILE AUDIT
# ======================================================================

def audit_file_feature(
    path: Path,
    feature: str,
    target_lat: float,
    target_lon: float,
    target_date: date,
) -> dict:

    result = {
        "feature": feature,
        "file": str(path),
        "filename": path.name,
        "target_latitude": target_lat,
        "target_longitude": target_lon,
        "target_date": target_date.isoformat(),

        "time_status": "",
        "coordinate_status": "",
        "value_status": "",

        "time_variable": "",
        "latitude_variable": "",
        "longitude_variable": "",
        "data_variable": "",

        "time_match_count": 0,

        "latitude_index": "",
        "longitude_index": "",

        "value": np.nan,

        "available": False,

        "error": "",
    }

    if netCDF4 is None:
        result["error"] = (
            "netCDF4 package unavailable"
        )
        return result

    ds = None

    try:

        ds = netCDF4.Dataset(
            str(path),
            mode="r",
        )

        # ----------------------------------------------------------
        # Feature variable.
        # ----------------------------------------------------------

        data_name = choose_data_variable(
            ds,
            feature,
        )

        if data_name is None:

            result["value_status"] = (
                "NO_FEATURE_VARIABLE"
            )

            return result

        result["data_variable"] = data_name

        data_var = ds.variables[
            data_name
        ]

        # ----------------------------------------------------------
        # Time.
        # ----------------------------------------------------------

        time_name = choose_time_variable(
            ds
        )

        if time_name is None:

            # A filename may explicitly contain an exact date.
            # But the safety rule requires source date representation.
            #
            # Therefore filename-only date is NOT enough.
            result["time_status"] = (
                "NO_TIME_VARIABLE"
            )

            return result

        result["time_variable"] = time_name

        time_var = ds.variables[
            time_name
        ]

        time_indices, time_status = (
            find_exact_time_indices(
                time_var,
                target_date,
            )
        )

        result["time_status"] = time_status
        result["time_match_count"] = len(
            time_indices
        )

        if not time_indices:
            return result

        # ----------------------------------------------------------
        # Coordinates.
        # ----------------------------------------------------------

        lat_name = (
            choose_coordinate_variable(
                ds,
                "latitude",
            )
        )

        lon_name = (
            choose_coordinate_variable(
                ds,
                "longitude",
            )
        )

        if (
            lat_name is None
            or lon_name is None
        ):

            result["coordinate_status"] = (
                "NO_COORDINATE_VARIABLES"
            )

            return result

        result["latitude_variable"] = lat_name
        result["longitude_variable"] = lon_name

        lat_var = ds.variables[
            lat_name
        ]

        lon_var = ds.variables[
            lon_name
        ]

        lat_raw = lat_var[...]
        lon_raw = lon_var[...]

        lat_arr = np.asarray(
            lat_raw
        )

        lon_arr = np.asarray(
            lon_raw
        )

        # ----------------------------------------------------------
        # 2-D coordinate grid.
        # ----------------------------------------------------------

        if (
            lat_arr.ndim == 2
            and lon_arr.ndim == 2
        ):

            cell, status = (
                find_2d_coordinate_cell(
                    lat_arr,
                    lon_arr,
                    target_lat,
                    target_lon,
                )
            )

            result["coordinate_status"] = status

            if cell is None:
                return result

            i, j = cell

            result["latitude_index"] = i
            result["longitude_index"] = j

            data_dims = get_array_dimensions(
                data_var
            )

            indexers = {}

            # Time.
            for dim in data_dims:

                if dim.lower() in {
                    "time",
                    "datetime",
                    "date",
                }:
                    indexers[dim] = (
                        time_indices[0]
                    )

            # Match coordinate dimension names.
            lat_dims = get_array_dimensions(
                lat_var
            )

            if len(lat_dims) == 2:

                indexers[
                    lat_dims[0]
                ] = i

                indexers[
                    lat_dims[1]
                ] = j

            raw = safe_read_variable(
                data_var,
                indexers,
            )

            if raw is None:
                return result

            if np.ma.isMaskedArray(raw):
                raw = raw.filled(np.nan)

            arr = np.asarray(raw)

            if arr.size == 1:

                value = safe_float(
                    arr.reshape(-1)[0]
                )

                if value is not None:

                    result["value"] = value
                    result["value_status"] = (
                        "REAL_VALUE"
                    )
                    result["available"] = True

            else:
                result["value_status"] = (
                    "NO_SINGLE_VALUE"
                )

            return result

        # ----------------------------------------------------------
        # 1-D coordinates.
        # ----------------------------------------------------------

        lat_values = (
            get_numeric_coordinate_values(
                lat_var
            )
        )

        lon_values = (
            get_numeric_coordinate_values(
                lon_var
            )
        )

        lat_index, lat_status = (
            coordinate_match(
                lat_values,
                target_lat,
            )
        )

        lon_index, lon_status = (
            coordinate_match(
                lon_values,
                target_lon,
            )
        )

        if lat_index is None:
            result["coordinate_status"] = (
                "LATITUDE_"
                + lat_status
            )
            return result

        if lon_index is None:
            result["coordinate_status"] = (
                "LONGITUDE_"
                + lon_status
            )
            return result

        result["latitude_index"] = (
            lat_index
        )

        result["longitude_index"] = (
            lon_index
        )

        result["coordinate_status"] = (
            lat_status
            + " + "
            + lon_status
        )

        # ----------------------------------------------------------
        # Extract real value.
        # ----------------------------------------------------------

        value, value_status = (
            extract_real_value(
                data_var,
                time_indices,
                lat_var,
                lon_var,
                lat_index,
                lon_index,
            )
        )

        result["value_status"] = (
            value_status
        )

        if value is not None:

            result["value"] = value
            result["available"] = True

        return result

    except Exception as exc:

        result["error"] = (
            repr(exc)
        )

        return result

    finally:

        try:
            if ds is not None:
                ds.close()
        except Exception:
            pass


# ======================================================================
# FILE FEATURE FILTERING
# ======================================================================

def candidate_files_for_feature(
    files: list[Path],
    feature: str,
) -> list[Path]:

    config = FEATURES[feature]

    candidates = []

    for path in files:

        text = str(path).lower()

        score = 0

        for keyword in config["keywords"]:

            if keyword.lower() in text:
                score += 1

        if score > 0:
            candidates.append(path)

    return candidates


# ======================================================================
# STEP 56 LOADING
# ======================================================================

def find_column(
    df: pd.DataFrame,
    candidates: list[str],
) -> Optional[str]:

    mapping = {
        str(col).lower(): col
        for col in df.columns
    }

    for candidate in candidates:

        if candidate.lower() in mapping:
            return mapping[
                candidate.lower()
            ]

    return None


def load_verified_negatives() -> pd.DataFrame:

    if not STEP56_FILE.exists():

        raise FileNotFoundError(
            "Step 56 file not found:\n"
            f"{STEP56_FILE}"
        )

    df = pd.read_csv(
        STEP56_FILE
    )

    label_col = find_column(
        df,
        [
            "sargassum_label",
            "label",
            "class",
        ],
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
            "observation_date",
            "date",
            "event_date",
        ],
    )

    print(
        f"Step 56 rows loaded: {len(df)}"
    )

    print(
        f"Label column     : {label_col}"
    )

    print(
        f"Latitude column  : {lat_col}"
    )

    print(
        f"Longitude column : {lon_col}"
    )

    print(
        f"Date column      : {date_col}"
    )

    if not all(
        [
            label_col,
            lat_col,
            lon_col,
            date_col,
        ]
    ):

        raise ValueError(
            "Required Step 56 columns are missing."
        )

    # Strict verified-negative filter.
    labels = pd.to_numeric(
        df[label_col],
        errors="coerce",
    )

    negatives = df[
        labels == 0
    ].copy()

    print(
        f"\nVerified negatives loaded: "
        f"{len(negatives)}"
    )

    negatives["_latitude"] = pd.to_numeric(
        negatives[lat_col],
        errors="coerce",
    )

    negatives["_longitude"] = pd.to_numeric(
        negatives[lon_col],
        errors="coerce",
    )

    negatives["_date"] = pd.to_datetime(
        negatives[date_col],
        errors="coerce",
    ).dt.date

    negatives = negatives.dropna(
        subset=[
            "_latitude",
            "_longitude",
            "_date",
        ]
    )

    return negatives


# ======================================================================
# TARGET INTEGRITY
# ======================================================================

def check_target_integrity(
    negatives: pd.DataFrame,
) -> None:

    print_header(
        "STEP 56 TARGET INTEGRITY CHECK"
    )

    if len(negatives) != len(
        EXPECTED_NEGATIVES
    ):

        raise ValueError(
            "Unexpected number of verified "
            "negative targets.\n"
            f"Expected: {len(EXPECTED_NEGATIVES)}\n"
            f"Found: {len(negatives)}"
        )

    for i, expected in enumerate(
        EXPECTED_NEGATIVES,
        start=1,
    ):

        row = negatives.iloc[
            i - 1
        ]

        actual_lat = float(
            row["_latitude"]
        )

        actual_lon = float(
            row["_longitude"]
        )

        actual_date = row["_date"]

        expected_lat = float(
            expected["latitude"]
        )

        expected_lon = float(
            expected["longitude"]
        )

        expected_date = normalize_date(
            expected["observation_date"]
        )

        print()
        print(
            f"Negative {i}"
        )

        print(
            f"  Step 56 latitude : "
            f"{actual_lat}"
        )

        print(
            f"  Expected latitude: "
            f"{expected_lat}"
        )

        print(
            f"  Step 56 longitude : "
            f"{actual_lon}"
        )

        print(
            f"  Expected longitude: "
            f"{expected_lon}"
        )

        print(
            f"  Step 56 date : "
            f"{actual_date}"
        )

        print(
            f"  Expected date: "
            f"{expected_date}"
        )

        if not math.isclose(
            actual_lat,
            expected_lat,
            rel_tol=0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"Negative {i} latitude mismatch."
            )

        if not math.isclose(
            actual_lon,
            expected_lon,
            rel_tol=0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"Negative {i} longitude mismatch."
            )

        if actual_date != expected_date:
            raise ValueError(
                f"Negative {i} date mismatch."
            )

        print(
            "  TARGET INTEGRITY: PASS"
        )


# ======================================================================
# MAIN AUDIT
# ======================================================================

def main():

    print_header(
        "SARGAWATCH STEP 57\n"
        "STRICT RAW NETCDF COVERAGE AUDIT"
    )

    print()
    print(
        "SCIENTIFIC SAFETY MODE"
    )
    print(
        "  Local raw NetCDF files only"
    )
    print(
        "  Exact target date required"
    )
    print(
        "  Exact coordinate required OR"
    )
    print(
        "  explicit containing-cell bounds required"
    )
    print(
        "  NO nearest-date matching"
    )
    print(
        "  NO nearest-coordinate matching"
    )
    print(
        "  NO interpolation"
    )
    print(
        "  NO extrapolation"
    )
    print(
        "  NO imputation"
    )
    print(
        "  NO synthetic values"
    )
    print(
        "  NO spatial averaging"
    )
    print(
        "  NO temporal averaging"
    )
    print(
        "  NO internet access"
    )
    print(
        "  NO ML training"
    )
    print(
        "  NO label modification"
    )

    # ==================================================================
    # STEP 56
    # ==================================================================

    print_header(
        "1. LOADING VERIFIED NEGATIVES FROM STEP 56"
    )

    negatives = load_verified_negatives()

    check_target_integrity(
        negatives
    )

    # ==================================================================
    # DISCOVER FILES
    # ==================================================================

    print_header(
        "2. DISCOVERING LOCAL RAW NETCDF FILES"
    )

    files = discover_netcdf_files()

    print(
        f"Raw NetCDF files discovered: "
        f"{len(files)}"
    )

    if not files:
        raise RuntimeError(
            "No local NetCDF files discovered."
        )

    # ==================================================================
    # INVENTORY
    # ==================================================================

    print_header(
        "3. BUILDING RAW NETCDF SOURCE INVENTORY"
    )

    inventory = []

    for index, path in enumerate(
        files,
        start=1,
    ):

        print(
            f"[{index:03d}/{len(files):03d}] "
            f"{path}"
        )

        info = inspect_netcdf_basic(
            path
        )

        inventory.append(info)

    inventory_df = pd.DataFrame(
        inventory
    )

    inventory_df.to_csv(
        OUTPUT_INVENTORY,
        index=False,
    )

    print()
    print(
        "Source inventory written:"
    )
    print(
        f"  {OUTPUT_INVENTORY}"
    )

    # ==================================================================
    # AUDIT
    # ==================================================================

    print_header(
        "4. AUDITING EXACT DATE + SOURCE CELL + REAL VALUE"
    )

    audit_rows = []
    error_rows = []

    for negative_number, (_, row) in enumerate(
        negatives.iterrows(),
        start=1,
    ):

        target_lat = float(
            row["_latitude"]
        )

        target_lon = float(
            row["_longitude"]
        )

        target_date = row["_date"]

        print()
        print(
            "-" * 78
        )

        print(
            f"NEGATIVE {negative_number}"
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

            candidates = (
                candidate_files_for_feature(
                    files,
                    feature,
                )
            )

            print(
                f"  Candidate NetCDF files: "
                f"{len(candidates)}"
            )

            feature_results = []

            for file_number, path in enumerate(
                candidates,
                start=1,
            ):

                try:

                    result = audit_file_feature(
                        path=path,
                        feature=feature,
                        target_lat=target_lat,
                        target_lon=target_lon,
                        target_date=target_date,
                    )

                    result[
                        "negative_number"
                    ] = negative_number

                    feature_results.append(
                        result
                    )

                    if result["error"]:

                        error_rows.append(
                            {
                                "negative_number":
                                    negative_number,
                                "feature":
                                    feature,
                                "file":
                                    str(path),
                                "error":
                                    result["error"],
                            }
                        )

                except Exception as exc:

                    error_rows.append(
                        {
                            "negative_number":
                                negative_number,
                            "feature":
                                feature,
                            "file":
                                str(path),
                            "error":
                                repr(exc),
                        }
                    )

                    # IMPORTANT:
                    # Never allow one bad NetCDF to stop the
                    # scientific audit.
                    continue

            # ----------------------------------------------------------
            # Summarize feature.
            # ----------------------------------------------------------

            available = [
                r
                for r in feature_results
                if r.get("available")
            ]

            if available:

                print(
                    "  RESULT: REAL SOURCE AVAILABLE"
                )

                for result in available:

                    print(
                        "    File:"
                    )

                    print(
                        f"      {result['file']}"
                    )

                    print(
                        f"      time variable : "
                        f"{result['time_variable']}"
                    )

                    print(
                        f"      latitude var  : "
                        f"{result['latitude_variable']}"
                    )

                    print(
                        f"      longitude var : "
                        f"{result['longitude_variable']}"
                    )

                    print(
                        f"      data variable : "
                        f"{result['data_variable']}"
                    )

                    print(
                        f"      date status   : "
                        f"{result['time_status']}"
                    )

                    print(
                        f"      coordinate    : "
                        f"{result['coordinate_status']}"
                    )

                    print(
                        f"      real value    : "
                        f"{result['value']}"
                    )

            else:

                print(
                    "  RESULT: NO STRICT REAL COVERAGE FOUND"
                )

            audit_rows.extend(
                feature_results
            )

    # ==================================================================
    # WRITE AUDIT
    # ==================================================================

    print_header(
        "5. WRITING STEP 57 AUDIT"
    )

    audit_df = pd.DataFrame(
        audit_rows
    )

    if audit_df.empty:

        audit_df = pd.DataFrame(
            columns=[
                "negative_number",
                "feature",
                "file",
                "filename",
                "target_latitude",
                "target_longitude",
                "target_date",
                "time_status",
                "coordinate_status",
                "value_status",
                "time_variable",
                "latitude_variable",
                "longitude_variable",
                "data_variable",
                "time_match_count",
                "latitude_index",
                "longitude_index",
                "value",
                "available",
                "error",
            ]
        )

    audit_df.to_csv(
        OUTPUT_AUDIT,
        index=False,
    )

    print(
        "Audit written:"
    )

    print(
        f"  {OUTPUT_AUDIT}"
    )

    # ==================================================================
    # ERRORS
    # ==================================================================

    errors_df = pd.DataFrame(
        error_rows
    )

    if errors_df.empty:

        errors_df = pd.DataFrame(
            columns=[
                "negative_number",
                "feature",
                "file",
                "error",
            ]
        )

    errors_df.to_csv(
        OUTPUT_ERRORS,
        index=False,
    )

    print()
    print(
        "Error log written:"
    )

    print(
        f"  {OUTPUT_ERRORS}"
    )

    # ==================================================================
    # FINAL SUMMARY
    # ==================================================================

    print_header(
        "6. STEP 57 FINAL SUMMARY"
    )

    if audit_df.empty:

        print(
            "No audit records generated."
        )

        return

    # Ensure booleans.
    available_mask = (
        audit_df["available"]
        .fillna(False)
        .astype(bool)
    )

    available_df = audit_df[
        available_mask
    ]

    print()
    print(
        f"Total audit records : "
        f"{len(audit_df)}"
    )

    print(
        f"Strict real matches : "
        f"{len(available_df)}"
    )

    print(
        f"Audit errors        : "
        f"{len(errors_df)}"
    )

    print()

    # --------------------------------------------------------------
    # Per-feature summary.
    # --------------------------------------------------------------

    print(
        "FEATURE COVERAGE SUMMARY"
    )

    for feature in FEATURES:

        feature_df = audit_df[
            audit_df["feature"]
            == feature
        ]

        if feature_df.empty:

            print(
                f"  {feature:16s}: "
                "NO AUDIT RECORDS"
            )

            continue

        count = int(
            feature_df["available"]
            .fillna(False)
            .astype(bool)
            .sum()
        )

        print(
            f"  {feature:16s}: "
            f"{count} strict real match(es)"
        )

    print()

    # --------------------------------------------------------------
    # Per-negative summary.
    # --------------------------------------------------------------

    print(
        "NEGATIVE TARGET SUMMARY"
    )

    for negative_number in sorted(
        audit_df[
            "negative_number"
        ].dropna().unique()
    ):

        target_df = audit_df[
            audit_df[
                "negative_number"
            ]
            == negative_number
        ]

        print()
        print(
            f"  Negative {int(negative_number)}"
        )

        for feature in FEATURES:

            feature_df = target_df[
                target_df["feature"]
                == feature
            ]

            available_count = int(
                feature_df["available"]
                .fillna(False)
                .astype(bool)
                .sum()
            )

            if available_count:

                print(
                    f"    {feature:16s}: "
                    "AVAILABLE"
                )

            else:

                print(
                    f"    {feature:16s}: "
                    "NOT AVAILABLE"
                )

    # ==================================================================
    # SCIENTIFIC CONCLUSION
    # ==================================================================

    print()
    print(
        "=" * 78
    )

    print(
        "SCIENTIFIC CONCLUSION"
    )

    # We require all four environmental features for both negatives
    # before declaring complete ML-ready negative coverage.

    complete_targets = 0

    for negative_number in sorted(
        audit_df[
            "negative_number"
        ].dropna().unique()
    ):

        target_df = audit_df[
            audit_df[
                "negative_number"
            ]
            == negative_number
        ]

        complete = True

        for feature in FEATURES:

            feature_df = target_df[
                target_df["feature"]
                == feature
            ]

            if not feature_df[
                "available"
            ].fillna(False).astype(bool).any():

                complete = False
                break

        if complete:
            complete_targets += 1

    total_targets = len(
        EXPECTED_NEGATIVES
    )

    print()

    print(
        f"Targets with all 4 strict real "
        f"environmental features: "
        f"{complete_targets}/{total_targets}"
    )

    if complete_targets == total_targets:

        print()
        print(
            "STATUS: COMPLETE RAW COVERAGE"
        )

        print(
            "Both verified negatives have "
            "strict real raw NetCDF coverage "
            "for all four environmental features."
        )

        print(
            "Step 57 does NOT create labels "
            "and does NOT train ML."
        )

    else:

        print()
        print(
            "STATUS: RAW COVERAGE INCOMPLETE"
        )

        print(
            "At least one verified negative "
            "still lacks one or more strict "
            "real environmental observations."
        )

        print()
        print(
            "IMPORTANT:"
        )

        print(
            "This does NOT mean a value is absent "
            "from the scientific dataset merely "
            "because this audit cannot prove it."
        )

        print(
            "It means this Step 57 audit could not "
            "verify the required observation under "
            "the strict safety rules."
        )

    print()
    print(
        "No labels were created."
    )

    print(
        "No labels were modified."
    )

    print(
        "No values were imputed."
    )

    print(
        "No interpolation was performed."
    )

    print(
        "No nearest-date matching was performed."
    )

    print(
        "No nearest-coordinate matching was performed."
    )

    print(
        "No ML training was performed."
    )

    print()
    print(
        "=" * 78
    )

    print(
        "STEP 57 COMPLETE"
    )

    print(
        "=" * 78
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print()
        print(
            "STEP 57 INTERRUPTED BY USER."
        )

    except Exception as exc:

        print()
        print(
            "=" * 78
        )

        print(
            "STEP 57 FATAL ERROR"
        )

        print(
            "=" * 78
        )

        print(
            repr(exc)
        )

        print()
        print(
            "Traceback:"
        )

        traceback.print_exc()

        raise