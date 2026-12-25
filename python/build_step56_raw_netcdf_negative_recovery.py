"""
======================================================================
SARGAWATCH STEP 56
RAW NETCDF HISTORICAL NEGATIVE ENVIRONMENTAL RECOVERY
======================================================================

PURPOSE
-------
Recover missing REAL historical environmental features for the
two already-verified GBIF negative observations by directly inspecting
LOCAL RAW NETCDF environmental datasets.

CURRENT VERIFIED NEGATIVES
--------------------------

Negative 1:
    Latitude  : 1.5770
    Longitude : 98.7581
    Date      : 2015-02-01

Negative 2:
    Latitude  : 1.5745
    Longitude : 98.7585
    Date      : 2015-02-01

MISSING FEATURES
----------------
    SST
    Current speed
    Kd_490

======================================================================
SCIENTIFIC SAFETY MODE
======================================================================

1. Existing verified labels only.
2. No labels are created.
3. No labels are modified.
4. Only local raw NetCDF files are inspected.
5. Exact target date is required.
6. Target coordinate must fall inside a source grid cell.
7. No nearest-date matching.
8. No temporal interpolation.
9. No spatial interpolation.
10. No extrapolation.
11. No imputation.
12. No synthetic values.
13. No spatial averaging.
14. No temporal averaging.
15. No internet access.
16. Positive records are preserved unchanged.
17. Existing negative environmental values are preserved.
18. ML training is NOT performed.
19. Conflicting source values are not averaged.
20. Unsupported variables are not treated as equivalent features.

======================================================================
IMPORTANT GRID-CELL RULE
======================================================================

Satellite/ocean NetCDF data are normally gridded.

Therefore this step does NOT require:

    source_lat == target_lat
    source_lon == target_lon

Instead:

    target coordinate must fall inside a valid source grid cell.

For a regular 1-D latitude/longitude grid, the source cell containing
the target coordinate is identified.

The value at that source grid cell is used directly.

No interpolation is performed.

======================================================================
CURRENT SPEED RULE
======================================================================

For currents, this script accepts:

    current_speed
    speed
    velocity

OR, when both current components are present:

    u + v

then:

    current_speed = sqrt(u^2 + v^2)

This is a DERIVED PHYSICAL QUANTITY from the same source grid cell.

It is NOT spatial interpolation or averaging.

======================================================================
DATE RULE
======================================================================

The source must contain 2015-02-01.

For time-dependent NetCDF data:

    source time == 2015-02-01

is required.

No nearest date is accepted.

For datasets with no time dimension:

    the dataset is treated as temporally static.

However, a static dataset is NOT accepted for a feature that requires
historical temporal coverage unless the script can establish that the
dataset itself represents the requested historical date.

Therefore static datasets are conservatively rejected for the
historical recovery unless their metadata explicitly identifies
2015-02-01.

======================================================================
OUTPUTS
======================================================================

step56_raw_netcdf_negative_recovery.csv

step56_raw_netcdf_recovery_audit.csv

step56_raw_netcdf_matches.csv

step56_raw_netcdf_unresolved.csv

step56_raw_netcdf_summary.csv

======================================================================
"""

from __future__ import annotations

import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import xarray as xr
except ImportError:
    xr = None


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"

INPUT_FILE = (
    PROCESSED_DIR
    / "step55_targeted_negative_historical_acquisition.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR
    / "step56_raw_netcdf_negative_recovery.csv"
)

AUDIT_FILE = (
    PROCESSED_DIR
    / "step56_raw_netcdf_recovery_audit.csv"
)

MATCHES_FILE = (
    PROCESSED_DIR
    / "step56_raw_netcdf_matches.csv"
)

UNRESOLVED_FILE = (
    PROCESSED_DIR
    / "step56_raw_netcdf_unresolved.csv"
)

SUMMARY_FILE = (
    PROCESSED_DIR
    / "step56_raw_netcdf_summary.csv"
)


FEATURES = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
]

TARGET_FEATURES = [
    "sst",
    "current_speed",
    "Kd_490",
]


# ======================================================================
# LOCAL RAW SOURCE ROOTS
# ======================================================================

LOCAL_SOURCE_ROOTS = [
    BASE_DIR / "datasets",
    BASE_DIR / "raw_data",
    BASE_DIR / "data",
    BASE_DIR / "outputs",
]


# ======================================================================
# EXCLUSIONS
# ======================================================================

EXCLUDED_DIR_NAMES = {
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
}


EXCLUDED_FILE_PATTERNS = [
    "step56_",
]


# ======================================================================
# TARGETS
# ======================================================================

EXPECTED_NEGATIVES = [
    {
        "latitude": 1.5770,
        "longitude": 98.7581,
        "date": "2015-02-01",
    },
    {
        "latitude": 1.5745,
        "longitude": 98.7585,
        "date": "2015-02-01",
    },
]


TARGET_DATE = pd.Timestamp(
    "2015-02-01",
    tz="UTC",
)


# ======================================================================
# FEATURE VARIABLE ALIASES
# ======================================================================

FEATURE_ALIASES = {

    "sst": [
        "sst",
        "analysed_sst",
        "analysis_sst",
        "sea_surface_temperature",
        "sea_surface_temp",
        "sea_surface_temperature_kelvin",
        "tos",
        "thetao",
    ],

    "Kd_490": [
        "kd_490",
        "kd490",
        "kd490_1",
        "kd_490_1",
        "diffuse_attenuation",
        "diffuse_attenuation_coefficient",
        "kd",
    ],

    "current_speed": [
        "current_speed",
        "currentspeed",
        "speed",
        "velocity",
    ],

    "u_current": [
        "uo",
        "u",
        "u_current",
        "eastward_sea_water_velocity",
        "eastward_current",
        "current_u",
    ],

    "v_current": [
        "vo",
        "v",
        "v_current",
        "northward_sea_water_velocity",
        "northward_current",
        "current_v",
    ],
}


# ======================================================================
# VARIABLE NAME NORMALIZATION
# ======================================================================

def normalize_name(name: str) -> str:

    value = str(name).strip().lower()

    value = value.replace("-", "_")
    value = value.replace(" ", "_")
    value = value.replace("/", "_")
    value = value.replace(".", "_")

    return value


def clean_name(name: str) -> str:

    value = normalize_name(name)

    value = re.sub(
        r"[^a-z0-9_]",
        "",
        value,
    )

    return value


# ======================================================================
# PRINTING
# ======================================================================

def print_header(title: str) -> None:

    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def print_section(title: str) -> None:

    print()
    print("-" * 78)
    print(title)
    print("-" * 78)


# ======================================================================
# NUMERIC SAFETY
# ======================================================================

def safe_float(value) -> Optional[float]:

    try:

        if value is None:
            return None

        if pd.isna(value):
            return None

        value = float(value)

        if not np.isfinite(value):
            return None

        return value

    except Exception:

        return None


def finite_value(value) -> bool:

    return safe_float(value) is not None


# ======================================================================
# FILE DISCOVERY
# ======================================================================

def is_excluded_file(path: Path) -> bool:

    name = path.name.lower()

    for pattern in EXCLUDED_FILE_PATTERNS:

        if pattern.lower() in name:
            return True

    return False


def discover_netcdf_files() -> List[Path]:

    files = set()

    for root in LOCAL_SOURCE_ROOTS:

        if not root.exists():
            continue

        for extension in [
            "*.nc",
            "*.nc4",
            "*.cdf",
            "*.netcdf",
        ]:

            for path in root.rglob(extension):

                if not path.is_file():
                    continue

                if any(
                    part in EXCLUDED_DIR_NAMES
                    for part in path.parts
                ):
                    continue

                if is_excluded_file(path):
                    continue

                files.add(path.resolve())

    return sorted(files)


# ======================================================================
# XARRAY CHECK
# ======================================================================

def require_xarray() -> None:

    if xr is None:

        raise RuntimeError(
            "\n"
            "xarray is required for Step 56.\n\n"
            "Install it inside the sargawatch environment:\n\n"
            "    pip install xarray netCDF4 h5netcdf\n"
        )


# ======================================================================
# COORDINATE DETECTION
# ======================================================================

def find_coordinate_name(
    ds,
    candidates: List[str],
) -> Optional[str]:

    all_names = list(ds.coords) + list(ds.dims)

    normalized = {}

    for name in all_names:

        normalized[clean_name(name)] = name

    for candidate in candidates:

        key = clean_name(candidate)

        if key in normalized:
            return normalized[key]

    return None


def detect_latitude_name(ds) -> Optional[str]:

    return find_coordinate_name(
        ds,
        [
            "lat",
            "latitude",
            "nav_lat",
            "y",
        ],
    )


def detect_longitude_name(ds) -> Optional[str]:

    return find_coordinate_name(
        ds,
        [
            "lon",
            "longitude",
            "nav_lon",
            "x",
        ],
    )


def detect_time_name(ds) -> Optional[str]:

    return find_coordinate_name(
        ds,
        [
            "time",
            "datetime",
            "date",
            "observation_time",
            "valid_time",
            "time_counter",
        ],
    )


# ======================================================================
# VARIABLE DETECTION
# ======================================================================

def find_variable(
    ds,
    aliases: List[str],
) -> Optional[str]:

    variables = list(ds.data_vars)

    normalized = {}

    for variable in variables:

        normalized[clean_name(variable)] = variable

    # Exact aliases first
    for alias in aliases:

        key = clean_name(alias)

        if key in normalized:

            return normalized[key]

    # Conservative suffix / containment matching
    for variable in variables:

        var_key = clean_name(variable)

        for alias in aliases:

            alias_key = clean_name(alias)

            if (
                var_key == alias_key
                or var_key.endswith("_" + alias_key)
                or var_key.startswith(alias_key + "_")
            ):

                return variable

    return None


# ======================================================================
# VARIABLE DESCRIPTION
# ======================================================================

def variable_attributes(
    ds,
    variable: str,
) -> Dict[str, Any]:

    try:

        return dict(
            ds[variable].attrs
        )

    except Exception:

        return {}


def variable_units(
    ds,
    variable: str,
) -> str:

    attrs = variable_attributes(
        ds,
        variable,
    )

    units = attrs.get(
        "units",
        "",
    )

    return str(units)


# ======================================================================
# DATE DETECTION
# ======================================================================

def parse_timestamp(
    value,
) -> Optional[pd.Timestamp]:

    try:

        result = pd.to_datetime(
            value,
            errors="coerce",
            utc=True,
        )

        if pd.isna(result):
            return None

        return pd.Timestamp(result)

    except Exception:

        return None


def extract_exact_time_indices(
    ds,
    time_name: str,
    target_date: pd.Timestamp,
) -> Tuple[List[int], str]:

    try:

        time_values = ds[time_name].values

    except Exception:

        return [], "TIME_READ_FAILED"

    if np.ndim(time_values) == 0:

        parsed = parse_timestamp(
            time_values.item()
        )

        if parsed is None:
            return [], "TIME_PARSE_FAILED"

        if parsed.normalize() == target_date:

            return [0], "EXACT_DATE"

        return [], "NO_EXACT_DATE"

    matches = []

    for index, value in enumerate(
        np.asarray(time_values).reshape(-1)
    ):

        parsed = parse_timestamp(value)

        if parsed is None:
            continue

        if parsed.normalize() == target_date:

            matches.append(index)

    if matches:

        return matches, "EXACT_DATE"

    return [], "NO_EXACT_DATE"


# ======================================================================
# STATIC DATASET DATE CHECK
# ======================================================================

def static_dataset_explicitly_identifies_target_date(
    ds,
) -> bool:

    text_parts = []

    try:

        text_parts.append(
            str(ds.attrs)
        )

    except Exception:
        pass

    try:

        text_parts.append(
            str(ds.encoding)
        )

    except Exception:
        pass

    text = " ".join(
        text_parts
    ).lower()

    normalized_target = "2015-02-01"

    compact_target = "20150201"

    return (
        normalized_target in text
        or compact_target in text
    )


# ======================================================================
# GRID INDEXING
# ======================================================================

def coordinate_array(
    ds,
    coordinate_name: str,
) -> Optional[np.ndarray]:

    try:

        values = np.asarray(
            ds[coordinate_name].values
        )

        values = np.squeeze(values)

        if values.ndim != 1:
            return None

        values = values.astype(float)

        return values

    except Exception:

        return None


def normalize_longitude(
    longitude: float,
    source_longitudes: np.ndarray,
) -> float:

    lon_min = np.nanmin(
        source_longitudes
    )

    lon_max = np.nanmax(
        source_longitudes
    )

    # Source uses 0..360
    if lon_min >= 0 and lon_max > 180:

        if longitude < 0:
            longitude = longitude % 360.0

    # Source uses -180..180
    elif lon_min < 0 and longitude > 180:

        longitude = (
            (longitude + 180.0) % 360.0
        ) - 180.0

    return longitude


def find_containing_cell_index(
    coordinate_values: np.ndarray,
    target: float,
) -> Optional[int]:

    if coordinate_values is None:
        return None

    if len(coordinate_values) == 0:
        return None

    if not np.all(
        np.isfinite(coordinate_values)
    ):
        return None

    ascending = (
        coordinate_values[-1]
        >= coordinate_values[0]
    )

    values = (
        coordinate_values
        if ascending
        else coordinate_values[::-1]
    )

    # A single-point grid is valid only if the target equals that point.
    if len(values) == 1:

        if math.isclose(
            float(values[0]),
            float(target),
            rel_tol=0.0,
            abs_tol=1e-10,
        ):

            return 0

        return None

    # Build cell boundaries halfway between grid centers.
    midpoints = (
        values[:-1] + values[1:]
    ) / 2.0

    lower = values[0] - (
        values[1] - values[0]
    ) / 2.0

    upper = values[-1] + (
        values[-1] - values[-2]
    ) / 2.0

    boundaries = np.concatenate(
        [
            [lower],
            midpoints,
            [upper],
        ]
    )

    if (
        target < boundaries[0]
        or target > boundaries[-1]
    ):

        return None

    index = int(
        np.searchsorted(
            boundaries,
            target,
            side="right",
        ) - 1
    )

    index = max(
        0,
        min(
            index,
            len(values) - 1,
        ),
    )

    if ascending:
        return index

    return len(values) - 1 - index


# ======================================================================
# DATASET SPATIAL INFORMATION
# ======================================================================

def identify_grid_cell(
    ds,
    target_lat: float,
    target_lon: float,
) -> Tuple[
    Optional[int],
    Optional[int],
    Optional[float],
    Optional[float],
    str,
]:

    lat_name = detect_latitude_name(ds)
    lon_name = detect_longitude_name(ds)

    if lat_name is None:
        return (
            None,
            None,
            None,
            None,
            "LATITUDE_COORDINATE_NOT_FOUND",
        )

    if lon_name is None:
        return (
            None,
            None,
            None,
            None,
            "LONGITUDE_COORDINATE_NOT_FOUND",
        )

    lat_values = coordinate_array(
        ds,
        lat_name,
    )

    lon_values = coordinate_array(
        ds,
        lon_name,
    )

    if lat_values is None:
        return (
            None,
            None,
            None,
            None,
            "LATITUDE_NOT_1D",
        )

    if lon_values is None:
        return (
            None,
            None,
            None,
            None,
            "LONGITUDE_NOT_1D",
        )

    source_lon = normalize_longitude(
        target_lon,
        lon_values,
    )

    lat_index = find_containing_cell_index(
        lat_values,
        target_lat,
    )

    lon_index = find_containing_cell_index(
        lon_values,
        source_lon,
    )

    if lat_index is None:

        return (
            None,
            None,
            None,
            None,
            "TARGET_LATITUDE_OUTSIDE_GRID",
        )

    if lon_index is None:

        return (
            None,
            None,
            None,
            None,
            "TARGET_LONGITUDE_OUTSIDE_GRID",
        )

    source_lat = safe_float(
        lat_values[lat_index]
    )

    source_lon_value = safe_float(
        lon_values[lon_index]
    )

    return (
        lat_index,
        lon_index,
        source_lat,
        source_lon_value,
        "GRID_CELL_FOUND",
    )


# ======================================================================
# DATA ARRAY VALUE EXTRACTION
# ======================================================================

def extract_grid_value(
    data_array,
    lat_name: str,
    lon_name: str,
    lat_index: int,
    lon_index: int,
    time_name: Optional[str] = None,
    time_index: Optional[int] = None,
) -> Tuple[
    Optional[float],
    str,
]:

    try:

        da = data_array

        if time_name is not None:

            if time_index is None:
                return (
                    None,
                    "TIME_INDEX_MISSING",
                )

            if time_name in da.dims:

                da = da.isel(
                    {
                        time_name: time_index
                    }
                )

        if lat_name not in da.dims:
            return (
                None,
                "LATITUDE_DIMENSION_NOT_IN_VARIABLE",
            )

        if lon_name not in da.dims:
            return (
                None,
                "LONGITUDE_DIMENSION_NOT_IN_VARIABLE",
            )

        da = da.isel(
            {
                lat_name: lat_index,
                lon_name: lon_index,
            }
        )

        # --------------------------------------------------------------
        # The remaining dimensions must be singleton.
        # We do not choose arbitrary depth/band/member dimensions.
        # --------------------------------------------------------------

        for dimension in da.dims:

            size = da.sizes.get(
                dimension,
                1,
            )

            if size != 1:

                return (
                    None,
                    "NON_SINGLETON_EXTRA_DIMENSION",
                )

        value = np.asarray(
            da.values
        ).squeeze()

        if np.size(value) != 1:

            return (
                None,
                "NON_SCALAR_GRID_VALUE",
            )

        value = safe_float(
            np.asarray(value).item()
        )

        if value is None:

            return (
                None,
                "VALUE_MISSING_OR_NONFINITE",
            )

        return (
            value,
            "VALUE_RECOVERED",
        )

    except Exception as exc:

        return (
            None,
            f"VALUE_EXTRACTION_ERROR:{type(exc).__name__}",
        )


# ======================================================================
# FEATURE EXTRACTION FROM ONE NETCDF FILE
# ======================================================================

def extract_feature_from_dataset(
    ds,
    path: Path,
    feature: str,
    target_lat: float,
    target_lon: float,
    target_date: pd.Timestamp,
) -> Tuple[
    Optional[float],
    Optional[Dict],
    str,
]:

    lat_name = detect_latitude_name(ds)
    lon_name = detect_longitude_name(ds)
    time_name = detect_time_name(ds)

    if lat_name is None:
        return (
            None,
            None,
            "LATITUDE_COORDINATE_NOT_FOUND",
        )

    if lon_name is None:
        return (
            None,
            None,
            "LONGITUDE_COORDINATE_NOT_FOUND",
        )

    # --------------------------------------------------------------
    # Determine exact date index.
    # --------------------------------------------------------------

    time_indices = []

    if time_name is not None:

        time_indices, date_status = (
            extract_exact_time_indices(
                ds,
                time_name,
                target_date,
            )
        )

        if not time_indices:

            return (
                None,
                None,
                date_status,
            )

    else:

        # Static datasets are conservatively accepted only if the
        # metadata explicitly identifies the target date.
        if not static_dataset_explicitly_identifies_target_date(
            ds
        ):

            return (
                None,
                None,
                "NO_TIME_DIMENSION_TARGET_DATE_NOT_ESTABLISHED",
            )

        time_indices = [None]

    # --------------------------------------------------------------
    # Determine containing grid cell.
    # --------------------------------------------------------------

    (
        lat_index,
        lon_index,
        source_lat,
        source_lon,
        grid_status,
    ) = identify_grid_cell(
        ds,
        target_lat,
        target_lon,
    )

    if lat_index is None or lon_index is None:

        return (
            None,
            None,
            grid_status,
        )

    # --------------------------------------------------------------
    # Determine variable.
    # --------------------------------------------------------------

    variable = None

    if feature == "sst":

        variable = find_variable(
            ds,
            FEATURE_ALIASES["sst"],
        )

    elif feature == "Kd_490":

        variable = find_variable(
            ds,
            FEATURE_ALIASES["Kd_490"],
        )

    elif feature == "current_speed":

        variable = find_variable(
            ds,
            FEATURE_ALIASES["current_speed"],
        )

    if variable is not None:

        values_found = []

        for time_index in time_indices:

            value, value_status = (
                extract_grid_value(
                    ds[variable],
                    lat_name,
                    lon_name,
                    lat_index,
                    lon_index,
                    time_name,
                    time_index,
                )
            )

            if value is not None:

                values_found.append(
                    value
                )

            else:

                return (
                    None,
                    None,
                    value_status,
                )

        # ----------------------------------------------------------
        # Multiple exact timestamps on same day.
        #
        # DO NOT average.
        #
        # Accept only if values are identical.
        # ----------------------------------------------------------

        if len(values_found) > 1:

            first = values_found[0]

            identical = all(
                math.isclose(
                    first,
                    value,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
                for value in values_found[1:]
            )

            if not identical:

                return (
                    None,
                    None,
                    "CONFLICTING_EXACT_DATE_VALUES",
                )

        value = values_found[0]

        match = {
            "source_file": str(path),
            "feature": feature,
            "variable": variable,
            "source_latitude": source_lat,
            "source_longitude": source_lon,
            "target_latitude": target_lat,
            "target_longitude": target_lon,
            "target_date": target_date.date().isoformat(),
            "match_type": (
                "EXACT_DATE_CONTAINING_GRID_CELL"
            ),
            "time_dimension": (
                time_name
                if time_name is not None
                else ""
            ),
            "grid_latitude_dimension": lat_name,
            "grid_longitude_dimension": lon_name,
            "grid_latitude_index": lat_index,
            "grid_longitude_index": lon_index,
            "candidate_time_count": len(
                time_indices
            ),
            "units": variable_units(
                ds,
                variable,
            ),
        }

        return (
            value,
            match,
            "RECOVERED",
        )

    # ==================================================================
    # CURRENT SPEED FROM U + V
    # ==================================================================

    if feature == "current_speed":

        u_variable = find_variable(
            ds,
            FEATURE_ALIASES["u_current"],
        )

        v_variable = find_variable(
            ds,
            FEATURE_ALIASES["v_current"],
        )

        if (
            u_variable is None
            or v_variable is None
        ):

            return (
                None,
                None,
                "CURRENT_SPEED_VARIABLE_NOT_FOUND",
            )

        speed_values = []

        for time_index in time_indices:

            u_value, u_status = (
                extract_grid_value(
                    ds[u_variable],
                    lat_name,
                    lon_name,
                    lat_index,
                    lon_index,
                    time_name,
                    time_index,
                )
            )

            if u_value is None:

                return (
                    None,
                    None,
                    f"U_CURRENT:{u_status}",
                )

            v_value, v_status = (
                extract_grid_value(
                    ds[v_variable],
                    lat_name,
                    lon_name,
                    lat_index,
                    lon_index,
                    time_name,
                    time_index,
                )
            )

            if v_value is None:

                return (
                    None,
                    None,
                    f"V_CURRENT:{v_status}",
                )

            speed = math.sqrt(
                (u_value ** 2)
                + (v_value ** 2)
            )

            if not np.isfinite(speed):

                return (
                    None,
                    None,
                    "CURRENT_SPEED_NONFINITE",
                )

            speed_values.append(
                float(speed)
            )

        if len(speed_values) > 1:

            first = speed_values[0]

            identical = all(
                math.isclose(
                    first,
                    value,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
                for value in speed_values[1:]
            )

            if not identical:

                return (
                    None,
                    None,
                    "CONFLICTING_EXACT_DATE_CURRENT_VALUES",
                )

        speed = speed_values[0]

        match = {
            "source_file": str(path),
            "feature": feature,
            "variable": (
                f"{u_variable}+{v_variable}"
            ),
            "u_variable": u_variable,
            "v_variable": v_variable,
            "source_latitude": source_lat,
            "source_longitude": source_lon,
            "target_latitude": target_lat,
            "target_longitude": target_lon,
            "target_date": target_date.date().isoformat(),
            "match_type": (
                "EXACT_DATE_CONTAINING_GRID_CELL_UV_DERIVED_SPEED"
            ),
            "time_dimension": (
                time_name
                if time_name is not None
                else ""
            ),
            "grid_latitude_dimension": lat_name,
            "grid_longitude_dimension": lon_name,
            "grid_latitude_index": lat_index,
            "grid_longitude_index": lon_index,
            "candidate_time_count": len(
                time_indices
            ),
            "u_units": variable_units(
                ds,
                u_variable,
            ),
            "v_units": variable_units(
                ds,
                v_variable,
            ),
        }

        return (
            speed,
            match,
            "RECOVERED",
        )

    return (
        None,
        None,
        "UNSUPPORTED_FEATURE",
    )


# ======================================================================
# OPEN DATASET SAFELY
# ======================================================================

def open_dataset(
    path: Path,
):

    try:

        ds = xr.open_dataset(
            path,
            decode_times=True,
            mask_and_scale=True,
        )

        return (
            ds,
            "OPENED",
        )

    except Exception as exc:

        return (
            None,
            f"OPEN_FAILED:{type(exc).__name__}",
        )


# ======================================================================
# SOURCE FEATURE SEARCH
# ======================================================================

def search_feature_in_raw_netcdf(
    paths: List[Path],
    feature: str,
    target_lat: float,
    target_lon: float,
    target_date: pd.Timestamp,
) -> Tuple[
    Optional[float],
    Optional[Dict],
    List[Dict],
]:

    attempts = []

    for path in paths:

        print(
            f"    Inspecting: {path}"
        )

        ds, open_status = (
            open_dataset(path)
        )

        if ds is None:

            attempts.append(
                {
                    "source_file": str(path),
                    "feature": feature,
                    "reason": open_status,
                }
            )

            continue

        try:

            value, match, reason = (
                extract_feature_from_dataset(
                    ds=ds,
                    path=path,
                    feature=feature,
                    target_lat=target_lat,
                    target_lon=target_lon,
                    target_date=target_date,
                )
            )

            attempts.append(
                {
                    "source_file": str(path),
                    "feature": feature,
                    "reason": reason,
                }
            )

            if value is not None:

                return (
                    value,
                    match,
                    attempts,
                )

        finally:

            try:
                ds.close()
            except Exception:
                pass

    return (
        None,
        None,
        attempts,
    )


# ======================================================================
# SOURCE SUMMARY
# ======================================================================

def inspect_netcdf_structure(
    path: Path,
) -> Optional[Dict]:

    ds, status = open_dataset(
        path
    )

    if ds is None:
        return None

    try:

        lat_name = detect_latitude_name(ds)
        lon_name = detect_longitude_name(ds)
        time_name = detect_time_name(ds)

        detected_features = {}

        for feature in [
            "sst",
            "Kd_490",
            "current_speed",
        ]:

            direct = find_variable(
                ds,
                FEATURE_ALIASES[feature],
            )

            detected_features[
                feature
            ] = direct

        u_variable = find_variable(
            ds,
            FEATURE_ALIASES["u_current"],
        )

        v_variable = find_variable(
            ds,
            FEATURE_ALIASES["v_current"],
        )

        return {
            "path": str(path),
            "latitude_coordinate": lat_name,
            "longitude_coordinate": lon_name,
            "time_coordinate": time_name,
            "sst_variable": detected_features[
                "sst"
            ],
            "kd490_variable": detected_features[
                "Kd_490"
            ],
            "current_speed_variable": detected_features[
                "current_speed"
            ],
            "u_current_variable": u_variable,
            "v_current_variable": v_variable,
            "data_variables": ",".join(
                map(
                    str,
                    ds.data_vars,
                )
            ),
        }

    finally:

        try:
            ds.close()
        except Exception:
            pass


# ======================================================================
# TARGET VALIDATION
# ======================================================================

def get_verified_negatives(
    df: pd.DataFrame,
) -> pd.DataFrame:

    if "sargassum_label" not in df.columns:

        raise RuntimeError(
            "sargassum_label column missing."
        )

    labels = pd.to_numeric(
        df["sargassum_label"],
        errors="coerce",
    )

    negatives = df.loc[
        labels == 0
    ].copy()

    return negatives


def resolve_target_metadata(
    row: pd.Series,
) -> Tuple[
    Optional[float],
    Optional[float],
    Optional[pd.Timestamp],
]:

    lat = None
    lon = None
    date = None

    for column in [
        "latitude",
        "target_latitude",
    ]:

        if column in row.index:

            lat = safe_float(
                row[column]
            )

            if lat is not None:
                break

    for column in [
        "longitude",
        "target_longitude",
    ]:

        if column in row.index:

            lon = safe_float(
                row[column]
            )

            if lon is not None:
                break

    for column in [
        "observation_date",
        "eventDate",
        "event_date",
        "date",
    ]:

        if column in row.index:

            date = parse_timestamp(
                row[column]
            )

            if date is not None:

                date = date.normalize()

                break

    return (
        lat,
        lon,
        date,
    )


# ======================================================================
# OUTPUT INITIALIZATION
# ======================================================================

def initialize_output_columns(
    df: pd.DataFrame,
) -> pd.DataFrame:

    defaults = {

        "step56_sst_recovered": False,

        "step56_current_speed_recovered": False,

        "step56_kd490_recovered": False,

        "step56_recovery_complete": False,

        "step56_recovery_status": "",

        "step56_unresolved_features": "",

        "step56_sst_source": "",

        "step56_current_speed_source": "",

        "step56_kd490_source": "",

        "step56_sst_match_type": "",

        "step56_current_speed_match_type": "",

        "step56_kd490_match_type": "",

        "step56_sst_provenance": "",

        "step56_current_speed_provenance": "",

        "step56_kd490_provenance": "",
    }

    for column, default in defaults.items():

        if column not in df.columns:

            df[column] = default

    return df


# ======================================================================
# FEATURE METADATA UPDATE
# ======================================================================

def apply_recovery_metadata(
    output: pd.DataFrame,
    idx,
    feature: str,
    value: float,
    match: Dict,
) -> None:

    output.loc[
        idx,
        feature,
    ] = value

    if feature == "sst":

        output.loc[
            idx,
            "step56_sst_recovered",
        ] = True

        output.loc[
            idx,
            "step56_sst_source",
        ] = match["source_file"]

        output.loc[
            idx,
            "step56_sst_match_type",
        ] = match["match_type"]

        output.loc[
            idx,
            "step56_sst_provenance",
        ] = (
            "REAL_RAW_NETCDF_EXACT_DATE_CONTAINING_GRID_CELL"
        )

    elif feature == "current_speed":

        output.loc[
            idx,
            "step56_current_speed_recovered",
        ] = True

        output.loc[
            idx,
            "step56_current_speed_source",
        ] = match["source_file"]

        output.loc[
            idx,
            "step56_current_speed_match_type",
        ] = match["match_type"]

        output.loc[
            idx,
            "step56_current_speed_provenance",
        ] = (
            "REAL_RAW_NETCDF_EXACT_DATE_CONTAINING_GRID_CELL"
        )

    elif feature == "Kd_490":

        output.loc[
            idx,
            "step56_kd490_recovered",
        ] = True

        output.loc[
            idx,
            "step56_kd490_source",
        ] = match["source_file"]

        output.loc[
            idx,
            "step56_kd490_match_type",
        ] = match["match_type"]

        output.loc[
            idx,
            "step56_kd490_provenance",
        ] = (
            "REAL_RAW_NETCDF_EXACT_DATE_CONTAINING_GRID_CELL"
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    start_time = time.time()

    print_header(
        "SARGAWATCH STEP 56\n"
        "RAW NETCDF HISTORICAL NEGATIVE ENVIRONMENTAL RECOVERY"
    )

    print()
    print("SCIENTIFIC SAFETY MODE")
    print("  Existing verified labels only")
    print("  Raw local NetCDF files only")
    print("  Exact target date required")
    print("  Target coordinate must fall inside source grid cell")
    print("  No nearest-date matching")
    print("  No interpolation")
    print("  No extrapolation")
    print("  No imputation")
    print("  No synthetic values")
    print("  No spatial averaging")
    print("  No temporal averaging")
    print("  No internet")
    print("  No ML training")
    print()

    require_xarray()

    # ==================================================================
    # 1. LOAD STEP 55
    # ==================================================================

    print_header(
        "1. LOADING STEP 55 DATASET"
    )

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"\n"
            f"Step 55 input not found:\n"
            f"{INPUT_FILE}\n\n"
            f"Run Step 55 first, then run Step 56."
        )

    output = pd.read_csv(
        INPUT_FILE,
        low_memory=False,
    )

    original = output.copy(
        deep=True
    )

    print(
        f"Input file:\n  {INPUT_FILE}"
    )

    print(
        f"Rows loaded: {len(output)}"
    )

    # ==================================================================
    # 2. VALIDATE LABELS
    # ==================================================================

    print_header(
        "2. VALIDATING VERIFIED LABELS"
    )

    if "sargassum_label" not in output.columns:

        raise RuntimeError(
            "sargassum_label is missing."
        )

    labels = pd.to_numeric(
        output["sargassum_label"],
        errors="coerce",
    )

    invalid_labels = (
        labels.notna()
        & ~labels.isin([0, 1])
    )

    print(
        f"Invalid labels: "
        f"{int(invalid_labels.sum())}"
    )

    if invalid_labels.any():

        raise RuntimeError(
            "Invalid binary labels detected."
        )

    positive_count = int(
        (labels == 1).sum()
    )

    negative_count = int(
        (labels == 0).sum()
    )

    print(
        f"Verified positive labels: {positive_count}"
    )

    print(
        f"Verified negative labels: {negative_count}"
    )

    if negative_count != 2:

        raise RuntimeError(
            "Step 56 expects exactly 2 verified negative records."
        )

    # ==================================================================
    # 3. DISCOVER RAW NETCDF
    # ==================================================================

    print_header(
        "3. DISCOVERING RAW NETCDF DATASETS"
    )

    netcdf_files = (
        discover_netcdf_files()
    )

    print(
        f"Raw NetCDF files discovered: "
        f"{len(netcdf_files)}"
    )

    if not netcdf_files:

        raise RuntimeError(
            "No local NetCDF files were discovered."
        )

    # ==================================================================
    # 4. INSPECT NETCDF STRUCTURE
    # ==================================================================

    print_header(
        "4. INSPECTING RAW NETCDF STRUCTURE"
    )

    source_structure = []

    for number, path in enumerate(
        netcdf_files,
        start=1,
    ):

        print()
        print(
            f"[NETCDF {number}/{len(netcdf_files)}]"
        )

        print(
            f"  {path}"
        )

        info = inspect_netcdf_structure(
            path
        )

        if info is None:

            print(
                "  Could not inspect."
            )

            continue

        source_structure.append(
            info
        )

        print(
            f"  latitude  : "
            f"{info['latitude_coordinate']}"
        )

        print(
            f"  longitude : "
            f"{info['longitude_coordinate']}"
        )

        print(
            f"  time      : "
            f"{info['time_coordinate']}"
        )

        print(
            f"  SST       : "
            f"{info['sst_variable']}"
        )

        print(
            f"  Kd_490    : "
            f"{info['kd490_variable']}"
        )

        print(
            f"  current   : "
            f"{info['current_speed_variable']}"
        )

        print(
            f"  U current : "
            f"{info['u_current_variable']}"
        )

        print(
            f"  V current : "
            f"{info['v_current_variable']}"
        )

    # ==================================================================
    # 5. INITIALIZE
    # ==================================================================

    print_header(
        "5. INITIALIZING RECOVERY"
    )

    output = initialize_output_columns(
        output
    )

    negatives = get_verified_negatives(
        output
    )

    print(
        f"Verified negatives selected: "
        f"{len(negatives)}"
    )

    audit_records = []
    match_records = []
    unresolved_records = []

    # ==================================================================
    # 6. PROCESS NEGATIVES
    # ==================================================================

    print_header(
        "6. RAW NETCDF HISTORICAL RECOVERY"
    )

    for idx in negatives.index:

        (
            target_lat,
            target_lon,
            target_date,
        ) = resolve_target_metadata(
            output.loc[idx]
        )

        print_section(
            f"NEGATIVE RECORD INDEX {idx}"
        )

        print(
            f"Target latitude  : {target_lat}"
        )

        print(
            f"Target longitude : {target_lon}"
        )

        print(
            f"Target date      : {target_date}"
        )

        # --------------------------------------------------------------
        # Metadata validation
        # --------------------------------------------------------------

        if (
            target_lat is None
            or target_lon is None
            or target_date is None
        ):

            output.loc[
                idx,
                "step56_recovery_status",
            ] = (
                "TARGET_METADATA_INCOMPLETE"
            )

            output.loc[
                idx,
                "step56_unresolved_features",
            ] = ",".join(
                TARGET_FEATURES
            )

            unresolved_records.append(
                {
                    "row_index": idx,
                    "latitude": target_lat,
                    "longitude": target_lon,
                    "target_date": (
                        str(target_date)
                        if target_date is not None
                        else ""
                    ),
                    "feature": "ALL",
                    "reason": (
                        "TARGET_METADATA_INCOMPLETE"
                    ),
                }
            )

            continue

        # --------------------------------------------------------------
        # Require exact target date
        # --------------------------------------------------------------

        if target_date != TARGET_DATE:

            output.loc[
                idx,
                "step56_recovery_status",
            ] = (
                "UNEXPECTED_TARGET_DATE"
            )

            unresolved_records.append(
                {
                    "row_index": idx,
                    "latitude": target_lat,
                    "longitude": target_lon,
                    "target_date": target_date.date().isoformat(),
                    "feature": "ALL",
                    "reason": (
                        "EXPECTED_2015_02_01"
                    ),
                }
            )

            continue

        unresolved_features = []

        # ==============================================================
        # FEATURE LOOP
        # ==============================================================

        for feature in TARGET_FEATURES:

            print()
            print(
                f"  SEARCHING FEATURE: {feature}"
            )

            # ----------------------------------------------------------
            # Preserve existing real value
            # ----------------------------------------------------------

            existing_value = None

            if feature in output.columns:

                existing_value = safe_float(
                    output.loc[
                        idx,
                        feature,
                    ]
                )

            if existing_value is not None:

                print(
                    f"    Existing value preserved: "
                    f"{existing_value}"
                )

                audit_records.append(
                    {
                        "row_index": idx,
                        "latitude": target_lat,
                        "longitude": target_lon,
                        "target_date": target_date.date().isoformat(),
                        "feature": feature,
                        "status": (
                            "EXISTING_VALUE_PRESERVED"
                        ),
                        "value": existing_value,
                        "source_file": "",
                        "match_type": (
                            "EXISTING_TARGET_VALUE"
                        ),
                    }
                )

                continue

            # ----------------------------------------------------------
            # Search raw NetCDF
            # ----------------------------------------------------------

            (
                value,
                match,
                attempts,
            ) = search_feature_in_raw_netcdf(
                paths=netcdf_files,
                feature=feature,
                target_lat=target_lat,
                target_lon=target_lon,
                target_date=target_date,
            )

            # ----------------------------------------------------------
            # Recovery success
            # ----------------------------------------------------------

            if (
                value is not None
                and match is not None
            ):

                print()
                print(
                    "    [RECOVERED]"
                )

                print(
                    f"    Value       : {value}"
                )

                print(
                    f"    Source      : "
                    f"{match['source_file']}"
                )

                print(
                    f"    Variable    : "
                    f"{match['variable']}"
                )

                print(
                    f"    Match type  : "
                    f"{match['match_type']}"
                )

                print(
                    f"    Grid cell   : "
                    f"lat index={match['grid_latitude_index']} "
                    f"lon index={match['grid_longitude_index']}"
                )

                print(
                    f"    Source cell : "
                    f"({match['source_latitude']}, "
                    f"{match['source_longitude']})"
                )

                apply_recovery_metadata(
                    output=output,
                    idx=idx,
                    feature=feature,
                    value=value,
                    match=match,
                )

                match_records.append(
                    {
                        **match,
                        "row_index": idx,
                        "value": value,
                    }
                )

                audit_records.append(
                    {
                        "row_index": idx,
                        "latitude": target_lat,
                        "longitude": target_lon,
                        "target_date": target_date.date().isoformat(),
                        "feature": feature,
                        "status": "RECOVERED",
                        "value": value,
                        "source_file": match[
                            "source_file"
                        ],
                        "match_type": match[
                            "match_type"
                        ],
                    }
                )

            # ----------------------------------------------------------
            # Recovery failed
            # ----------------------------------------------------------

            else:

                unresolved_features.append(
                    feature
                )

                reasons = sorted(
                    set(
                        attempt["reason"]
                        for attempt in attempts
                    )
                )

                reason_text = (
                    ";".join(reasons)
                    if reasons
                    else "NO_RAW_NETCDF_MATCH"
                )

                print()
                print(
                    f"    [NOT RECOVERED]"
                )

                print(
                    f"    Reason: "
                    f"{reason_text}"
                )

                unresolved_records.append(
                    {
                        "row_index": idx,
                        "latitude": target_lat,
                        "longitude": target_lon,
                        "target_date": target_date.date().isoformat(),
                        "feature": feature,
                        "reason": reason_text,
                    }
                )

                audit_records.append(
                    {
                        "row_index": idx,
                        "latitude": target_lat,
                        "longitude": target_lon,
                        "target_date": target_date.date().isoformat(),
                        "feature": feature,
                        "status": "UNRESOLVED",
                        "value": "",
                        "source_file": "",
                        "match_type": reason_text,
                    }
                )

        # ==============================================================
        # COMPLETENESS
        # ==============================================================

        unresolved_after = []

        for feature in FEATURES:

            value = safe_float(
                output.loc[
                    idx,
                    feature,
                ]
                if feature in output.columns
                else None
            )

            if value is None:

                unresolved_after.append(
                    feature
                )

        if not unresolved_after:

            output.loc[
                idx,
                "step56_recovery_complete",
            ] = True

            output.loc[
                idx,
                "step56_recovery_status",
            ] = (
                "COMPLETE_REAL_FEATURES"
            )

            output.loc[
                idx,
                "step56_unresolved_features",
            ] = ""

            print()
            print(
                "  >>> NEGATIVE RECORD COMPLETE"
            )

        else:

            output.loc[
                idx,
                "step56_recovery_complete",
            ] = False

            output.loc[
                idx,
                "step56_recovery_status",
            ] = (
                "INCOMPLETE_REAL_FEATURES"
            )

            output.loc[
                idx,
                "step56_unresolved_features",
            ] = ",".join(
                unresolved_after
            )

            print()
            print(
                "  >>> NEGATIVE RECORD STILL INCOMPLETE"
            )

            print(
                f"  Missing: "
                f"{','.join(unresolved_after)}"
            )

    # ==================================================================
    # 7. SCIENTIFIC VALIDATION
    # ==================================================================

    print_header(
        "7. SCIENTIFIC VALIDATION"
    )

    # ------------------------------------------------------------------
    # Row preservation
    # ------------------------------------------------------------------

    rows_preserved = (
        len(output)
        == len(original)
    )

    print(
        f"Original rows : {len(original)}"
    )

    print(
        f"Output rows   : {len(output)}"
    )

    print(
        f"Rows preserved: "
        f"{'YES' if rows_preserved else 'NO'}"
    )

    if not rows_preserved:

        raise RuntimeError(
            "Row count changed."
        )

    # ------------------------------------------------------------------
    # Labels preserved
    # ------------------------------------------------------------------

    original_labels = pd.to_numeric(
        original[
            "sargassum_label"
        ],
        errors="coerce",
    )

    output_labels = pd.to_numeric(
        output[
            "sargassum_label"
        ],
        errors="coerce",
    )

    labels_preserved = (
        original_labels.equals(
            output_labels
        )
    )

    print(
        f"Labels preserved: "
        f"{'YES' if labels_preserved else 'NO'}"
    )

    if not labels_preserved:

        raise RuntimeError(
            "Labels changed."
        )

    # ------------------------------------------------------------------
    # Positive values preserved
    # ------------------------------------------------------------------

    positive_indices = original.index[
        original_labels == 1
    ]

    positives_unchanged = True

    for idx in positive_indices:

        for feature in FEATURES:

            old = safe_float(
                original.loc[
                    idx,
                    feature,
                ]
                if feature in original.columns
                else None
            )

            new = safe_float(
                output.loc[
                    idx,
                    feature,
                ]
                if feature in output.columns
                else None
            )

            if old is None and new is None:
                continue

            if old is None or new is None:

                positives_unchanged = False
                break

            if not math.isclose(
                old,
                new,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):

                positives_unchanged = False
                break

        if not positives_unchanged:
            break

    print(
        f"Positive values preserved: "
        f"{'YES' if positives_unchanged else 'NO'}"
    )

    if not positives_unchanged:

        raise RuntimeError(
            "Positive environmental values changed."
        )

    # ------------------------------------------------------------------
    # Negative labels preserved
    # ------------------------------------------------------------------

    negative_indices = output.index[
        output_labels == 0
    ]

    print(
        f"Negative records after Step 56: "
        f"{len(negative_indices)}"
    )

    # ==================================================================
    # 8. COMPLETE RECORD COUNTS
    # ==================================================================

    print_header(
        "8. FINAL FEATURE COMPLETENESS"
    )

    complete_positive = 0
    complete_negative = 0

    for idx in output.index:

        complete = all(
            finite_value(
                output.loc[
                    idx,
                    feature,
                ]
            )
            for feature in FEATURES
            if feature in output.columns
        )

        if not complete:
            continue

        label = output_labels.loc[
            idx
        ]

        if label == 1:

            complete_positive += 1

        elif label == 0:

            complete_negative += 1

    print(
        f"Complete positive records: "
        f"{complete_positive}"
    )

    print(
        f"Complete negative records: "
        f"{complete_negative}"
    )

    # ==================================================================
    # 9. BINARY ML STATUS
    # ==================================================================

    binary_ml_ready = (
        complete_positive >= 2
        and complete_negative >= 2
        and (
            complete_positive
            + complete_negative
        ) >= 8
    )

    print()
    print(
        "Binary ML readiness:"
    )

    if binary_ml_ready:

        print(
            "[READY]"
        )

    else:

        print(
            "[STILL BLOCKED]"
        )

    # ==================================================================
    # 10. WRITE OUTPUTS
    # ==================================================================

    print_header(
        "10. WRITING STEP 56 OUTPUTS"
    )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    pd.DataFrame(
        audit_records
    ).to_csv(
        AUDIT_FILE,
        index=False,
    )

    pd.DataFrame(
        match_records
    ).to_csv(
        MATCHES_FILE,
        index=False,
    )

    pd.DataFrame(
        unresolved_records
    ).to_csv(
        UNRESOLVED_FILE,
        index=False,
    )

    # ==================================================================
    # 11. SUMMARY
    # ==================================================================

    total_verified = len(output)

    total_positive = int(
        (output_labels == 1).sum()
    )

    total_negative = int(
        (output_labels == 0).sum()
    )

    summary = pd.DataFrame(
        [
            {
                "step": 56,
                "input_file": str(
                    INPUT_FILE
                ),
                "output_file": str(
                    OUTPUT_FILE
                ),
                "raw_netcdf_files_discovered": len(
                    netcdf_files
                ),
                "raw_netcdf_files_inspected": len(
                    source_structure
                ),
                "total_verified_records": total_verified,
                "verified_positive_records": total_positive,
                "verified_negative_records": total_negative,
                "complete_positive_records": complete_positive,
                "complete_negative_records": complete_negative,
                "required_complete_negative_records": 2,
                "binary_ml_ready": binary_ml_ready,
                "rows_preserved": rows_preserved,
                "labels_preserved": labels_preserved,
                "positive_values_preserved": positives_unchanged,
                "synthetic_values": 0,
                "imputation": 0,
                "interpolation": 0,
                "extrapolation": 0,
                "nearest_date_matching": 0,
                "nearest_coordinate_matching": 0,
                "spatial_averaging": 0,
                "temporal_averaging": 0,
                "internet_access": 0,
                "ml_training_performed": 0,
                "status": (
                    "READY_FOR_STEP57"
                    if binary_ml_ready
                    else "ML_STILL_BLOCKED"
                ),
            }
        ]
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    # ==================================================================
    # 12. FINAL REPORT
    # ==================================================================

    print_header(
        "STEP 56 COMPLETE"
    )

    print()
    print(
        "RAW NETCDF RECOVERY RESULT"
    )

    print(
        "-" * 78
    )

    print(
        f"Raw NetCDF files discovered : "
        f"{len(netcdf_files)}"
    )

    print(
        f"Verified negatives          : "
        f"{total_negative}"
    )

    print(
        f"Complete negatives          : "
        f"{complete_negative}"
    )

    print(
        f"Required complete negatives: "
        f"2"
    )

    print()

    if binary_ml_ready:

        print(
            "[SUCCESS]"
        )

        print(
            "Both verified negative records contain "
            "all four real environmental features."
        )

        print()
        print(
            "NEXT:"
        )

        print(
            "Proceed to Step 57 final negative validation."
        )

    else:

        print(
            "[ML STILL BLOCKED]"
        )

        print(
            "The raw local NetCDF datasets did not produce "
            "complete real environmental feature vectors "
            "for both verified negatives."
        )

        print()
        print(
            "DO NOT:"
        )

        print(
            "  - create artificial values"
        )

        print(
            "  - interpolate"
        )

        print(
            "  - use another date"
        )

        print(
            "  - use unrelated coordinates"
        )

        print(
            "  - delete the negative records"
        )

        print(
            "  - train a binary classifier"
        )

    print()
    print(
        "SCIENTIFIC SAFETY"
    )

    print(
        "-" * 78
    )

    print(
        f"Rows preserved              : "
        f"{'YES' if rows_preserved else 'NO'}"
    )

    print(
        f"Labels preserved            : "
        f"{'YES' if labels_preserved else 'NO'}"
    )

    print(
        f"Positive values preserved   : "
        f"{'YES' if positives_unchanged else 'NO'}"
    )

    print(
        "Synthetic values            : 0"
    )

    print(
        "Imputation                  : 0"
    )

    print(
        "Interpolation               : 0"
    )

    print(
        "Extrapolation               : 0"
    )

    print(
        "Nearest-date matching       : 0"
    )

    print(
        "Nearest-coordinate matching : 0"
    )

    print(
        "Spatial averaging           : 0"
    )

    print(
        "Temporal averaging          : 0"
    )

    print(
        "Internet access             : 0"
    )

    print(
        "ML training                 : 0"
    )

    print()

    print(
        "OUTPUT FILES"
    )

    print(
        "-" * 78
    )

    print(
        f"Recovery:\n  {OUTPUT_FILE}"
    )

    print(
        f"Audit:\n  {AUDIT_FILE}"
    )

    print(
        f"Matches:\n  {MATCHES_FILE}"
    )

    print(
        f"Unresolved:\n  {UNRESOLVED_FILE}"
    )

    print(
        f"Summary:\n  {SUMMARY_FILE}"
    )

    elapsed = (
        time.time()
        - start_time
    )

    print()
    print(
        f"Elapsed time: "
        f"{elapsed:.3f} seconds"
    )

    print()
    print(
        "=" * 78
    )
    print(
        "STEP 56 FINISHED"
    )
    print(
        "=" * 78
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    main()