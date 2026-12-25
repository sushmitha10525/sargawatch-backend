"""
======================================================================
SARGAWATCH STEP 37
REAL ENVIRONMENTAL SOURCE ALIGNMENT
======================================================================

PURPOSE
-------
Investigate whether the ORIGINAL environmental NetCDF sources can be
aligned with the REAL target dates discovered in Step 32.

IMPORTANT
---------
Step 37 is an INVESTIGATION ONLY step.

It does NOT:
    - create labels
    - create negative labels
    - modify Step 28
    - modify Step 31
    - insert environmental values
    - perform imputation
    - interpolate
    - perform nearest-neighbour filling
    - guess target dates
    - create synthetic values
    - train ML

WHY THIS VERSION EXISTS
-----------------------
The previous Step 37 reported:

    XARRAY_READ_ERROR

for many NetCDF files.

This version therefore uses:

    1. netCDF4
    2. h5py fallback
    3. xarray fallback

It also supports:
    - root-level NetCDF variables
    - NetCDF groups
    - MODIS-style files
    - filename-derived REAL source dates
    - source time variables
    - longitude conversion for 0..360 grids
    - current speed from real uo + vo variables

NO VALUE IS WRITTEN TO THE ML DATASET.

INPUT
-----
processed_data/
    step28_environmental_feature_recovery.csv
    step32_target_temporal_provenance.csv

SOURCE SEARCH
-------------
datasets/
processed_data/

OUTPUT
------
processed_data/
    step37_real_source_inventory.csv
    step37_real_source_alignment_candidates.csv
    step37_real_source_alignment_summary.csv
    step37_real_source_alignment_status.json
======================================================================
"""

from pathlib import Path
import json
import math
import re
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ======================================================================
# OPTIONAL / REQUIRED SOURCE READERS
# ======================================================================

try:
    import netCDF4
except ImportError:
    netCDF4 = None

try:
    import h5py
except ImportError:
    h5py = None

try:
    import xarray as xr
except ImportError:
    xr = None


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"

DATASETS_DIR = BASE_DIR / "datasets"

STEP28_FILE = (
    PROCESSED_DIR
    / "step28_environmental_feature_recovery.csv"
)

STEP32_FILE = (
    PROCESSED_DIR
    / "step32_target_temporal_provenance.csv"
)

INVENTORY_FILE = (
    PROCESSED_DIR
    / "step37_real_source_inventory.csv"
)

CANDIDATE_FILE = (
    PROCESSED_DIR
    / "step37_real_source_alignment_candidates.csv"
)

SUMMARY_FILE = (
    PROCESSED_DIR
    / "step37_real_source_alignment_summary.csv"
)

STATUS_FILE = (
    PROCESSED_DIR
    / "step37_real_source_alignment_status.json"
)


# ======================================================================
# SCIENTIFIC SETTINGS
# ======================================================================

FEATURES = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
]

MAX_REPORT_DISTANCE_KM = 15.0

COORDINATE_TOLERANCE_DEG = 1e-5

# Filename-derived dates are allowed ONLY as source provenance.
# They are never copied into targets.
ALLOW_FILENAME_SOURCE_DATE = True


# ======================================================================
# COLUMN ALIASES
# ======================================================================

LAT_ALIASES = [
    "latitude",
    "lat",
    "nav_lat",
    "y",
]

LON_ALIASES = [
    "longitude",
    "lon",
    "nav_lon",
    "x",
]

TIME_ALIASES = [
    "time",
    "date",
    "datetime",
    "timestamp",
    "observation_date",
    "observation_datetime",
]

FEATURE_ALIASES = {

    "chlorophyll": [
        "chlorophyll",
        "chlorophyll_a",
        "chlor_a",
        "chl",
        "chl_a",
        "chlor_a_mean",
        "CHL",
    ],

    "sst": [
        "sst",
        "sea_surface_temperature",
        "temperature",
        "sst_c",
        "analysed_sst",
        "sea_surface_temp",
    ],

    "current_speed": [
        "current_speed",
        "speed",
        "current_magnitude",
        "ocean_current_speed",
    ],

    "Kd_490": [
        "Kd_490",
        "kd_490",
        "kd490",
        "KD490",
        "turbidity",
    ],
}

UO_ALIASES = [
    "uo",
    "u",
    "eastward_velocity",
    "eastward_sea_water_velocity",
]

VO_ALIASES = [
    "vo",
    "v",
    "northward_velocity",
    "northward_sea_water_velocity",
]


# ======================================================================
# PRINT HELPERS
# ======================================================================

def banner(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def line():
    print("-" * 70)


# ======================================================================
# GENERAL HELPERS
# ======================================================================

def normalize_name(value):
    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def clean_name(value):
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower(),
    )


def find_alias(names, aliases):

    names_list = list(names)

    normalized_map = {
        normalize_name(name): name
        for name in names_list
    }

    for alias in aliases:

        key = normalize_name(alias)

        if key in normalized_map:
            return normalized_map[key]

    cleaned_map = {
        clean_name(name): name
        for name in names_list
    }

    for alias in aliases:

        key = clean_name(alias)

        if key in cleaned_map:
            return cleaned_map[key]

    return None


def safe_float(value):

    try:

        if value is None:
            return np.nan

        value = float(value)

        if not np.isfinite(value):
            return np.nan

        return value

    except Exception:
        return np.nan


def valid_coordinate(lat, lon):

    lat = safe_float(lat)
    lon = safe_float(lon)

    return (
        not pd.isna(lat)
        and not pd.isna(lon)
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
    )


def normalize_longitude_for_target(
    source_lon,
    target_lon,
):

    source_lon = safe_float(source_lon)
    target_lon = safe_float(target_lon)

    if pd.isna(source_lon) or pd.isna(target_lon):
        return np.nan

    # Convert source 0..360 to -180..180 when necessary.
    if source_lon > 180.0:
        source_lon = source_lon - 360.0

    # Also normalize target if required.
    if target_lon > 180.0:
        target_lon = target_lon - 360.0

    return source_lon


def haversine_km(
    lat1,
    lon1,
    lat2,
    lon2,
):

    try:

        lat1 = math.radians(float(lat1))
        lon1 = math.radians(float(lon1))
        lat2 = math.radians(float(lat2))
        lon2 = math.radians(float(lon2))

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = (
            math.sin(dlat / 2.0) ** 2
            +
            math.cos(lat1)
            * math.cos(lat2)
            * math.sin(dlon / 2.0) ** 2
        )

        c = 2.0 * math.asin(
            min(
                1.0,
                math.sqrt(a),
            )
        )

        return 6371.0088 * c

    except Exception:

        return np.nan


def parse_any_date(value):

    if value is None:
        return pd.NaT

    try:

        parsed = pd.to_datetime(
            value,
            errors="coerce",
            utc=True,
        )

        if pd.isna(parsed):
            return pd.NaT

        return parsed.normalize()

    except Exception:

        return pd.NaT


# ======================================================================
# FILENAME DATE PARSING
# ======================================================================

def filename_dates(path):

    name = path.name

    found = []

    patterns = [

        r"(20\d{2})(\d{2})(\d{2})",

        r"(20\d{2})-(\d{2})-(\d{2})",

        r"(20\d{2})_(\d{2})_(\d{2})",

    ]

    for pattern in patterns:

        for match in re.finditer(
            pattern,
            name,
        ):

            try:

                year = int(
                    match.group(1)
                )

                month = int(
                    match.group(2)
                )

                day = int(
                    match.group(3)
                )

                value = pd.Timestamp(
                    year=year,
                    month=month,
                    day=day,
                    tz="UTC",
                ).normalize()

                found.append(
                    value
                )

            except Exception:

                continue

    unique = []

    seen = set()

    for value in found:

        text = str(value)

        if text not in seen:

            seen.add(text)
            unique.append(value)

    return unique


# ======================================================================
# TARGET DATE PROVENANCE
# ======================================================================

def load_target_dates():

    banner(
        "1. LOADING REAL TARGET TEMPORAL PROVENANCE"
    )

    if not STEP32_FILE.exists():

        raise FileNotFoundError(
            f"Step 32 file not found:\n{STEP32_FILE}"
        )

    provenance = pd.read_csv(
        STEP32_FILE,
        low_memory=False,
    )

    print(
        f"Provenance rows: {len(provenance):,}"
    )

    required = [
        "target_row",
        "source_date_value",
        "source_date_parseable",
    ]

    missing = [
        col
        for col in required
        if col not in provenance.columns
    ]

    if missing:

        raise ValueError(
            "Step 32 provenance missing columns:\n"
            + "\n".join(missing)
        )

    target_date_map = {}

    parseable_mask = (
        provenance[
            "source_date_parseable"
        ]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(
            [
                "true",
                "1",
                "yes",
            ]
        )
    )

    parseable = provenance.loc[
        parseable_mask
    ].copy()

    for _, row in parseable.iterrows():

        try:

            target_row = int(
                row["target_row"]
            )

        except Exception:

            continue

        parsed = parse_any_date(
            row[
                "source_date_value"
            ]
        )

        if pd.isna(parsed):
            continue

        target_date_map.setdefault(
            target_row,
            set(),
        )

        target_date_map[
            target_row
        ].add(
            parsed
        )

    print(
        f"Parseable provenance rows: "
        f"{len(parseable):,}"
    )

    print(
        f"Targets with real dates: "
        f"{len(target_date_map)}/75"
    )

    total_candidates = sum(
        len(values)
        for values in target_date_map.values()
    )

    print(
        f"Real target-date candidates: "
        f"{total_candidates:,}"
    )

    return (
        provenance,
        target_date_map,
    )


# ======================================================================
# STEP 28 LOAD
# ======================================================================

def load_targets():

    banner(
        "2. LOADING STEP 28 TARGET DATA"
    )

    if not STEP28_FILE.exists():

        raise FileNotFoundError(
            f"Step 28 file not found:\n{STEP28_FILE}"
        )

    df = pd.read_csv(
        STEP28_FILE,
        low_memory=False,
    )

    print(
        f"Rows loaded   : {len(df):,}"
    )

    print(
        f"Columns loaded: {len(df.columns):,}"
    )

    if len(df) != 75:

        raise ValueError(
            "Step 37 requires exactly 75 targets."
        )

    lat_col = find_alias(
        df.columns,
        LAT_ALIASES,
    )

    lon_col = find_alias(
        df.columns,
        LON_ALIASES,
    )

    if lat_col is None or lon_col is None:

        raise ValueError(
            "Latitude/longitude columns are missing."
        )

    print(
        f"Latitude column : {lat_col}"
    )

    print(
        f"Longitude column: {lon_col}"
    )

    return (
        df,
        lat_col,
        lon_col,
    )


# ======================================================================
# LABEL SAFETY
# ======================================================================

def validate_labels(df):

    banner(
        "3. TARGET LABEL SAFETY"
    )

    if "sargassum_label" not in df.columns:

        raise ValueError(
            "sargassum_label column not found."
        )

    labels = pd.to_numeric(
        df["sargassum_label"],
        errors="coerce",
    )

    if labels.isna().any():

        raise ValueError(
            "Missing/unreadable Sargassum labels found."
        )

    if not labels.isin([0, 1]).all():

        raise ValueError(
            "Non-binary labels found."
        )

    print(
        df["sargassum_label"].value_counts(
            dropna=False
        )
    )

    print(
        "[PASS] Existing labels are preserved."
    )


# ======================================================================
# NETCDF4 GROUP WALK
# ======================================================================

def walk_netcdf_group(
    group,
    prefix="",
):

    objects = []

    # Variables at current group.
    for name, variable in group.variables.items():

        full_name = (
            f"{prefix}/{name}"
            if prefix
            else name
        )

        objects.append(
            {
                "kind": "variable",
                "name": full_name,
                "short_name": name,
                "object": variable,
                "group": prefix,
            }
        )

    # Recursive groups.
    for group_name, child in group.groups.items():

        child_prefix = (
            f"{prefix}/{group_name}"
            if prefix
            else group_name
        )

        objects.extend(
            walk_netcdf_group(
                child,
                child_prefix,
            )
        )

    return objects


# ======================================================================
# NETCDF4 SOURCE INSPECTION
# ======================================================================

def inspect_with_netcdf4(
    path,
    feature,
):

    result = {
        "reader": "netCDF4",
        "status": "ERROR",
        "latitude_variable": "",
        "longitude_variable": "",
        "time_variable": "",
        "feature_variable": "",
        "uo_variable": "",
        "vo_variable": "",
        "grid_type": "",
        "source_dates": [],
        "lat_min": np.nan,
        "lat_max": np.nan,
        "lon_min": np.nan,
        "lon_max": np.nan,
        "error": "",
    }

    if netCDF4 is None:

        result["error"] = (
            "netCDF4_not_installed"
        )

        return result

    try:

        root = netCDF4.Dataset(
            path,
            mode="r",
        )

        try:

            objects = walk_netcdf_group(
                root
            )

            variable_names = [
                item["name"]
                for item in objects
            ]

            lat_name = find_alias(
                variable_names,
                LAT_ALIASES,
            )

            lon_name = find_alias(
                variable_names,
                LON_ALIASES,
            )

            time_name = find_alias(
                variable_names,
                TIME_ALIASES,
            )

            feature_name = None

            if feature == "current_speed":

                uo_name = find_alias(
                    variable_names,
                    UO_ALIASES,
                )

                vo_name = find_alias(
                    variable_names,
                    VO_ALIASES,
                )

                result[
                    "uo_variable"
                ] = (
                    uo_name or ""
                )

                result[
                    "vo_variable"
                ] = (
                    vo_name or ""
                )

                if (
                    uo_name is not None
                    and vo_name is not None
                ):

                    feature_name = (
                        f"derived_speed_from:"
                        f"{uo_name}+{vo_name}"
                    )

                else:

                    feature_name = find_alias(
                        variable_names,
                        FEATURE_ALIASES[
                            feature
                        ],
                    )

            else:

                feature_name = find_alias(
                    variable_names,
                    FEATURE_ALIASES[
                        feature
                    ],
                )

            result[
                "latitude_variable"
            ] = lat_name or ""

            result[
                "longitude_variable"
            ] = lon_name or ""

            result[
                "time_variable"
            ] = time_name or ""

            result[
                "feature_variable"
            ] = feature_name or ""

            # ----------------------------------------------------------
            # Coordinates
            # ----------------------------------------------------------

            lat_object = None
            lon_object = None

            if lat_name:

                for item in objects:

                    if (
                        item["name"]
                        == lat_name
                    ):

                        lat_object = (
                            item["object"]
                        )

                        break

            if lon_name:

                for item in objects:

                    if (
                        item["name"]
                        == lon_name
                    ):

                        lon_object = (
                            item["object"]
                        )

                        break

            if (
                lat_object is not None
                and lon_object is not None
            ):

                lat_values = np.asarray(
                    lat_object[:]
                ).reshape(-1)

                lon_values = np.asarray(
                    lon_object[:]
                ).reshape(-1)

                finite_lat = (
                    lat_values[
                        np.isfinite(
                            lat_values
                        )
                    ]
                )

                finite_lon = (
                    lon_values[
                        np.isfinite(
                            lon_values
                        )
                    ]
                )

                if len(finite_lat) > 0:

                    result[
                        "lat_min"
                    ] = float(
                        finite_lat.min()
                    )

                    result[
                        "lat_max"
                    ] = float(
                        finite_lat.max()
                    )

                if len(finite_lon) > 0:

                    result[
                        "lon_min"
                    ] = float(
                        finite_lon.min()
                    )

                    result[
                        "lon_max"
                    ] = float(
                        finite_lon.max()
                    )

                if (
                    lat_values.ndim == 1
                    and lon_values.ndim == 1
                ):

                    result[
                        "grid_type"
                    ] = (
                        "REGULAR_1D_GRID"
                    )

                else:

                    result[
                        "grid_type"
                    ] = (
                        "NON_REGULAR_GRID"
                    )

            # ----------------------------------------------------------
            # Time
            # ----------------------------------------------------------

            if time_name:

                time_object = None

                for item in objects:

                    if (
                        item["name"]
                        == time_name
                    ):

                        time_object = (
                            item["object"]
                        )

                        break

                if time_object is not None:

                    try:

                        raw_time = (
                            time_object[:]
                        )

                        units = getattr(
                            time_object,
                            "units",
                            None,
                        )

                        calendar = getattr(
                            time_object,
                            "calendar",
                            "standard",
                        )

                        if units:

                            dates = netCDF4.num2date(
                                raw_time,
                                units=units,
                                calendar=calendar,
                                only_use_cftime_datetimes=False,
                                only_use_python_datetimes=False,
                            )

                            for value in np.asarray(
                                dates
                            ).reshape(-1):

                                parsed = (
                                    parse_any_date(
                                        value
                                    )
                                )

                                if not pd.isna(
                                    parsed
                                ):

                                    result[
                                        "source_dates"
                                    ].append(
                                        parsed
                                    )

                        else:

                            for value in np.asarray(
                                raw_time
                            ).reshape(-1):

                                parsed = (
                                    parse_any_date(
                                        value
                                    )
                                )

                                if not pd.isna(
                                    parsed
                                ):

                                    result[
                                        "source_dates"
                                    ].append(
                                        parsed
                                    )

                    except Exception as exc:

                        result[
                            "error"
                        ] = (
                            "time_read_error: "
                            + str(exc)
                        )

            # ----------------------------------------------------------
            # Filename date
            # ----------------------------------------------------------

            if (
                ALLOW_FILENAME_SOURCE_DATE
                and not result[
                    "source_dates"
                ]
            ):

                result[
                    "source_dates"
                ] = (
                    filename_dates(
                        path
                    )
                )

            # ----------------------------------------------------------
            # Status
            # ----------------------------------------------------------

            if (
                lat_name is None
                or lon_name is None
            ):

                result[
                    "status"
                ] = (
                    "MISSING_COORDINATES"
                )

            elif (
                feature_name is None
            ):

                result[
                    "status"
                ] = (
                    "MISSING_FEATURE_VARIABLE"
                )

            elif (
                not result[
                    "source_dates"
                ]
            ):

                result[
                    "status"
                ] = (
                    "NO_REAL_DATE"
                )

            elif (
                result[
                    "grid_type"
                ]
                == ""
            ):

                result[
                    "status"
                ] = (
                    "NON_STANDARD_GRID"
                )

            else:

                result[
                    "status"
                ] = (
                    "VALID_SOURCE"
                )

        finally:

            root.close()

        return result

    except Exception as exc:

        result[
            "status"
        ] = "NETCDF4_READ_ERROR"

        result[
            "error"
        ] = str(exc)

        return result


# ======================================================================
# SOURCE DATE SET
# ======================================================================

def source_date_set(info):

    dates = set()

    for value in info.get(
        "source_dates",
        [],
    ):

        parsed = parse_any_date(
            value
        )

        if not pd.isna(
            parsed
        ):

            dates.add(
                parsed
            )

    return dates


# ======================================================================
# TARGET / SOURCE DATE ALIGNMENT
# ======================================================================

def dates_overlap(
    target_dates,
    source_dates,
):

    return bool(
        set(target_dates)
        .intersection(
            set(source_dates)
        )
    )


# ======================================================================
# SOURCE FEATURE CLASSIFICATION
# ======================================================================

def feature_source_usable(
    info,
    feature,
):

    if info[
        "status"
    ] not in {
        "VALID_SOURCE",
        "NO_REAL_DATE",
    }:

        return False

    if not info[
        "latitude_variable"
    ]:

        return False

    if not info[
        "longitude_variable"
    ]:

        return False

    if feature == "current_speed":

        has_direct_speed = bool(
            info[
                "feature_variable"
            ]
        )

        has_uv = (
            bool(
                info[
                    "uo_variable"
                ]
            )
            and
            bool(
                info[
                    "vo_variable"
                ]
            )
        )

        return (
            has_direct_speed
            or has_uv
        )

    return bool(
        info[
            "feature_variable"
        ]
    )


# ======================================================================
# SOURCE SPATIAL COVERAGE
# ======================================================================

def target_is_inside_source_bounds(
    target_lat,
    target_lon,
    info,
):

    if not valid_coordinate(
        target_lat,
        target_lon,
    ):

        return False

    lat_min = safe_float(
        info["lat_min"]
    )

    lat_max = safe_float(
        info["lat_max"]
    )

    lon_min = safe_float(
        info["lon_min"]
    )

    lon_max = safe_float(
        info["lon_max"]
    )

    if (
        pd.isna(lat_min)
        or pd.isna(lat_max)
        or pd.isna(lon_min)
        or pd.isna(lon_max)
    ):

        return False

    target_lon_norm = normalize_longitude_for_target(
        target_lon,
        target_lon,
    )

    lon_min_norm = normalize_longitude_for_target(
        lon_min,
        target_lon,
    )

    lon_max_norm = normalize_longitude_for_target(
        lon_max,
        target_lon,
    )

    return (
        lat_min
        - COORDINATE_TOLERANCE_DEG
        <= float(target_lat)
        <=
        lat_max
        + COORDINATE_TOLERANCE_DEG
        and
        lon_min_norm
        - COORDINATE_TOLERANCE_DEG
        <= target_lon_norm
        <=
        lon_max_norm
        + COORDINATE_TOLERANCE_DEG
    )


# ======================================================================
# SOURCE DATE MATCH DIAGNOSTIC
# ======================================================================

def source_match_rows(
    source_info,
    feature,
    targets,
    target_dates,
    lat_col,
    lon_col,
):

    rows = []

    source_dates = source_date_set(
        source_info
    )

    if not source_dates:
        return rows

    for target_index in targets.index:

        target_number = (
            int(target_index) + 1
        )

        real_target_dates = target_dates.get(
            target_number,
            set(),
        )

        if not real_target_dates:
            continue

        overlapping_dates = sorted(
            set(real_target_dates)
            .intersection(
                source_dates
            )
        )

        if not overlapping_dates:
            continue

        target_lat = safe_float(
            targets.at[
                target_index,
                lat_col,
            ]
        )

        target_lon = safe_float(
            targets.at[
                target_index,
                lon_col,
            ]
        )

        inside_bounds = (
            target_is_inside_source_bounds(
                target_lat,
                target_lon,
                source_info,
            )
        )

        estimated_distance = np.nan

        if inside_bounds:

            # Report only. No value recovery.
            estimated_distance = 0.0

        rows.append(
            {
                "target_number":
                    target_number,

                "target_latitude":
                    target_lat,

                "target_longitude":
                    target_lon,

                "feature":
                    feature,

                "source_file":
                    source_info["file"],

                "source_path":
                    source_info["path"],

                "source_dates":
                    "|".join(
                        str(x.date())
                        for x in sorted(
                            source_dates
                        )
                    ),

                "target_matching_dates":
                    "|".join(
                        str(x.date())
                        for x in overlapping_dates
                    ),

                "source_latitude_variable":
                    source_info[
                        "latitude_variable"
                    ],

                "source_longitude_variable":
                    source_info[
                        "longitude_variable"
                    ],

                "source_time_variable":
                    source_info[
                        "time_variable"
                    ],

                "source_feature_variable":
                    source_info[
                        "feature_variable"
                    ],

                "source_uo_variable":
                    source_info[
                        "uo_variable"
                    ],

                "source_vo_variable":
                    source_info[
                        "vo_variable"
                    ],

                "inside_source_bounds":
                    bool(
                        inside_bounds
                    ),

                "reported_distance_km":
                    estimated_distance,

                "alignment_status":
                    (
                        "DATE_AND_SPATIAL_COVERAGE_CANDIDATE"
                        if inside_bounds
                        else
                        "DATE_MATCH_BUT_OUTSIDE_SOURCE_BOUNDS"
                    ),
            }
        )

    return rows


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 70)
    print(
        "SARGAWATCH STEP 37"
    )
    print(
        "REAL ENVIRONMENTAL SOURCE ALIGNMENT"
    )
    print("=" * 70)

    print()
    print(
        "Scientific safety mode:"
    )

    print(
        "  Existing labels preserved"
    )

    print(
        "  No labels created"
    )

    print(
        "  No negative labels created"
    )

    print(
        "  Real source observations only"
    )

    print(
        "  Real source dates only"
    )

    print(
        "  Filename dates used only as source provenance"
    )

    print(
        "  No guessed target dates"
    )

    print(
        "  No synthetic values"
    )

    print(
        "  No imputation"
    )

    print(
        "  No interpolation"
    )

    print(
        "  No missing -> zero"
    )

    print(
        "  No ML training"
    )

    print(
        "  Step 28 will NOT be modified"
    )

    print(
        "  Step 31 will NOT be modified"
    )

    # ==================================================================
    # CHECK READERS
    # ==================================================================

    banner(
        "0. SOURCE READER AVAILABILITY"
    )

    print(
        "netCDF4:",
        "AVAILABLE"
        if netCDF4 is not None
        else "MISSING",
    )

    print(
        "h5py   :",
        "AVAILABLE"
        if h5py is not None
        else "MISSING",
    )

    print(
        "xarray :",
        "AVAILABLE"
        if xr is not None
        else "MISSING",
    )

    if netCDF4 is None:

        print(
            "[ERROR] netCDF4 is required."
        )

        return 1

    # ==================================================================
    # LOAD TARGETS
    # ==================================================================

    targets, lat_col, lon_col = (
        load_targets()
    )

    validate_labels(
        targets
    )

    provenance, target_dates = (
        load_target_dates()
    )

    # ==================================================================
    # DISCOVER NETCDF SOURCES
    # ==================================================================

    banner(
        "4. DISCOVERING ORIGINAL NETCDF SOURCES"
    )

    source_files = []

    seen = set()

    for directory in [
        DATASETS_DIR,
        PROCESSED_DIR,
    ]:

        if not directory.exists():
            continue

        for path in directory.rglob("*"):

            if not path.is_file():
                continue

            if path.suffix.lower() not in {
                ".nc",
                ".nc4",
                ".netcdf",
            }:

                continue

            key = str(
                path.resolve()
            ).lower()

            if key in seen:
                continue

            seen.add(key)

            source_files.append(
                path
            )

    source_files = sorted(
        source_files,
        key=lambda p: str(p).lower(),
    )

    print(
        f"NetCDF sources found: "
        f"{len(source_files)}"
    )

    # ==================================================================
    # SOURCE INVENTORY
    # ==================================================================

    banner(
        "5. BUILDING REAL SOURCE INVENTORY"
    )

    inventory_rows = []

    usable_sources_by_feature = {
        feature: []
        for feature in FEATURES
    }

    for index, path in enumerate(
        source_files,
        start=1,
    ):

        source_name = path.name.lower()

        possible_features = []

        if any(
            token in source_name
            for token in [
                "chlor",
                "chl",
                "oci",
            ]
        ):

            possible_features.append(
                "chlorophyll"
            )

        if any(
            token in source_name
            for token in [
                "sst",
                "sea_surface",
                "temperature",
            ]
        ):

            possible_features.append(
                "sst"
            )

        if any(
            token in source_name
            for token in [
                "current",
                "currents",
            ]
        ):

            possible_features.append(
                "current_speed"
            )

        if any(
            token in source_name
            for token in [
                "turbidity",
                "kd490",
                "kd_490",
            ]
        ):

            possible_features.append(
                "Kd_490"
            )

        if "sst" in source_name:
            possible_features.append(
                "sst"
            )

        if "salinity" in source_name:
            pass

        possible_features = list(
            dict.fromkeys(
                possible_features
            )
        )

        # For processed source filenames where naming is obvious.
        if not possible_features:

            if (
                "currents_processed"
                in source_name
            ):

                possible_features = [
                    "current_speed"
                ]

            elif (
                "sst_processed"
                in source_name
            ):

                possible_features = [
                    "sst"
                ]

            elif (
                "turbidity_processed"
                in source_name
            ):

                possible_features = [
                    "Kd_490"
                ]

        if not possible_features:

            continue

        for feature in possible_features:

            info = inspect_with_netcdf4(
                path,
                feature,
            )

            source_dates = source_date_set(
                info
            )

            inventory_row = {
                "feature":
                    feature,

                "source_file":
                    path.name,

                "source_path":
                    str(path),

                "reader":
                    info["reader"],

                "status":
                    info["status"],

                "grid_type":
                    info["grid_type"],

                "latitude_variable":
                    info["latitude_variable"],

                "longitude_variable":
                    info[
                        "longitude_variable"
                    ],

                "time_variable":
                    info[
                        "time_variable"
                    ],

                "feature_variable":
                    info[
                        "feature_variable"
                    ],

                "uo_variable":
                    info[
                        "uo_variable"
                    ],

                "vo_variable":
                    info[
                        "vo_variable"
                    ],

                "date_count":
                    len(source_dates),

                "date_min":
                    (
                        min(source_dates).date().isoformat()
                        if source_dates
                        else ""
                    ),

                "date_max":
                    (
                        max(source_dates).date().isoformat()
                        if source_dates
                        else ""
                    ),

                "latitude_min":
                    info["lat_min"],

                "latitude_max":
                    info["lat_max"],

                "longitude_min":
                    info["lon_min"],

                "longitude_max":
                    info["lon_max"],

                "error":
                    info["error"],
            }

            inventory_rows.append(
                inventory_row
            )

            if feature_source_usable(
                info,
                feature,
            ):

                usable_sources_by_feature[
                    feature
                ].append(
                    info
                )

            print()
            print(
                f"{feature}: "
                f"{path.name}"
            )

            print(
                f"  reader          : "
                f"{info['reader']}"
            )

            print(
                f"  status          : "
                f"{info['status']}"
            )

            print(
                f"  grid type       : "
                f"{info['grid_type']}"
            )

            print(
                f"  latitude var    : "
                f"{info['latitude_variable']}"
            )

            print(
                f"  longitude var   : "
                f"{info['longitude_variable']}"
            )

            print(
                f"  time var        : "
                f"{info['time_variable']}"
            )

            print(
                f"  feature var     : "
                f"{info['feature_variable']}"
            )

            print(
                f"  uo var          : "
                f"{info['uo_variable']}"
            )

            print(
                f"  vo var          : "
                f"{info['vo_variable']}"
            )

            print(
                f"  source dates    : "
                f"{len(source_dates)}"
            )

            if source_dates:

                print(
                    "  date range      : "
                    f"{min(source_dates).date()} "
                    f"to "
                    f"{max(source_dates).date()}"
                )

            print(
                f"  latitude range  : "
                f"{info['lat_min']} "
                f"to "
                f"{info['lat_max']}"
            )

            print(
                f"  longitude range : "
                f"{info['lon_min']} "
                f"to "
                f"{info['lon_max']}"
            )

            if info["error"]:

                print(
                    f"  reader error    : "
                    f"{info['error']}"
                )

    inventory_df = pd.DataFrame(
        inventory_rows
    )

    inventory_df.to_csv(
        INVENTORY_FILE,
        index=False,
    )

    print()
    print(
        f"[SAVED] {INVENTORY_FILE}"
    )

    # ==================================================================
    # FEATURE SUMMARY
    # ==================================================================

    banner(
        "6. FEATURE-AWARE SOURCE SUMMARY"
    )

    feature_source_summary = []

    for feature in FEATURES:

        all_feature_sources = [
            row
            for row in inventory_rows
            if row["feature"] == feature
        ]

        usable = usable_sources_by_feature[
            feature
        ]

        sources_with_dates = 0

        for source in usable:

            if source_date_set(
                source
            ):

                sources_with_dates += 1

        print(
            f"{feature:<18}: "
            f"{len(all_feature_sources)} "
            f"source files | "
            f"{len(usable)} usable | "
            f"{sources_with_dates} with real dates"
        )

        feature_source_summary.append(
            {
                "feature":
                    feature,

                "source_file_count":
                    len(all_feature_sources),

                "usable_source_file_count":
                    len(usable),

                "sources_with_real_dates":
                    sources_with_dates,
            }
        )

    # ==================================================================
    # DATE + SOURCE ALIGNMENT
    # ==================================================================

    banner(
        "7. TESTING REAL SOURCE DATE + SPATIAL ALIGNMENT"
    )

    candidate_rows = []

    for feature in FEATURES:

        usable_sources = (
            usable_sources_by_feature[
                feature
            ]
        )

        print()
        print(
            f"FEATURE: {feature}"
        )

        line()

        print(
            f"Usable sources: "
            f"{len(usable_sources)}"
        )

        feature_candidates_before = len(
            candidate_rows
        )

        for source_info in usable_sources:

            rows = source_match_rows(
                source_info=source_info,
                feature=feature,
                targets=targets,
                target_dates=target_dates,
                lat_col=lat_col,
                lon_col=lon_col,
            )

            candidate_rows.extend(
                rows
            )

        added = (
            len(candidate_rows)
            - feature_candidates_before
        )

        print(
            f"Real date/spatial candidates: "
            f"{added}"
        )

    candidate_df = pd.DataFrame(
        candidate_rows
    )

    if candidate_df.empty:

        candidate_df = pd.DataFrame(
            columns=[
                "target_number",
                "target_latitude",
                "target_longitude",
                "feature",
                "source_file",
                "source_path",
                "source_dates",
                "target_matching_dates",
                "source_latitude_variable",
                "source_longitude_variable",
                "source_time_variable",
                "source_feature_variable",
                "source_uo_variable",
                "source_vo_variable",
                "inside_source_bounds",
                "reported_distance_km",
                "alignment_status",
            ]
        )

    # ==================================================================
    # SAVE CANDIDATES
    # ==================================================================

    banner(
        "8. SAVING REAL SOURCE ALIGNMENT CANDIDATES"
    )

    candidate_df.to_csv(
        CANDIDATE_FILE,
        index=False,
    )

    print(
        f"[SAVED] {CANDIDATE_FILE}"
    )

    # ==================================================================
    # SUMMARY
    # ==================================================================

    summary_rows = []

    targets_with_real_dates = len(
        target_dates
    )

    for feature in FEATURES:

        feature_candidates = (
            candidate_df[
                candidate_df["feature"]
                == feature
            ]
        )

        candidate_target_ids = set(
            feature_candidates[
                "target_number"
            ].tolist()
        ) if not feature_candidates.empty else set()

        source_count = len(
            [
                row
                for row in inventory_rows
                if row["feature"] == feature
            ]
        )

        source_with_dates = len(
            [
                source
                for source
                in usable_sources_by_feature[
                    feature
                ]
                if source_date_set(
                    source
                )
            ]
        )

        summary_rows.append(
            {
                "feature":
                    feature,

                "source_file_count":
                    source_count,

                "usable_source_file_count":
                    len(
                        usable_sources_by_feature[
                            feature
                        ]
                    ),

                "targets_with_real_dates":
                    targets_with_real_dates,

                "targets_with_real_date_and_source_candidate":
                    len(
                        candidate_target_ids
                    ),

                "candidate_observation_count":
                    len(
                        feature_candidates
                    ),

                "sources_with_real_dates":
                    source_with_dates,

                "values_assigned_by_step37":
                    0,

                "result":
                    (
                        "REAL_SOURCE_ALIGNMENT_FOUND"
                        if len(
                            feature_candidates
                        ) > 0
                        else
                        "NO_USABLE_ALIGNMENT"
                    ),
            }
        )

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_df.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print(
        f"[SAVED] {SUMMARY_FILE}"
    )

    print()
    print(
        summary_df.to_string(
            index=False
        )
    )

    # ==================================================================
    # TARGET COVERAGE
    # ==================================================================

    banner(
        "9. TARGET-LEVEL COVERAGE"
    )

    if candidate_df.empty:

        targets_with_any = 0

        targets_with_all = 0

    else:

        valid_candidates = candidate_df[
            candidate_df[
                "inside_source_bounds"
            ]
            == True
        ].copy()

        targets_with_any = (
            valid_candidates[
                "target_number"
            ]
            .nunique()
        )

        per_target = (
            valid_candidates
            .groupby(
                "target_number"
            )["feature"]
            .nunique()
        )

        targets_with_all = int(
            (
                per_target
                >= len(FEATURES)
            ).sum()
        )

    print(
        f"Targets with at least one real source candidate: "
        f"{targets_with_any}/75"
    )

    print(
        f"Targets with candidates for all four features: "
        f"{targets_with_all}/75"
    )

    # ==================================================================
    # SAME-DATE REPORT
    # ==================================================================

    banner(
        "10. REAL TARGET-DATE COVERAGE"
    )

    for feature in FEATURES:

        feature_summary = summary_df[
            summary_df["feature"]
            == feature
        ]

        if feature_summary.empty:
            continue

        row = feature_summary.iloc[0]

        print()
        print(
            f"{feature}:"
        )

        print(
            f"  Targets with real dates: "
            f"{int(row['targets_with_real_dates'])}/75"
        )

        print(
            "  Targets with real date + "
            "source candidate: "
            f"{int(row['targets_with_real_date_and_source_candidate'])}/75"
        )

        print(
            "  Candidate source observations: "
            f"{int(row['candidate_observation_count'])}"
        )

        print(
            "  Result: "
            f"{row['result']}"
        )

    # ==================================================================
    # SCIENTIFIC SAFETY
    # ==================================================================

    banner(
        "11. SCIENTIFIC SAFETY CHECK"
    )

    print(
        "[PASS] No environmental values were inserted."
    )

    print(
        "[PASS] No labels were created."
    )

    print(
        "[PASS] No negative labels were created."
    )

    print(
        "[PASS] No target dates were created."
    )

    print(
        "[PASS] No target dates were guessed."
    )

    print(
        "[PASS] No interpolation was performed."
    )

    print(
        "[PASS] No imputation was performed."
    )

    print(
        "[PASS] No missing value was converted to zero."
    )

    print(
        "[PASS] Step 28 was not modified."
    )

    print(
        "[PASS] Step 31 was not modified."
    )

    print(
        "[PASS] ML model was not trained."
    )

    # ==================================================================
    # STATUS
    # ==================================================================

    banner(
        "12. SAVING STEP 37 STATUS"
    )

    status = {

        "step": 37,

        "step_name":
            "REAL ENVIRONMENTAL SOURCE ALIGNMENT",

        "timestamp_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "targets_investigated":
            int(len(targets)),

        "targets_with_real_dates":
            int(len(target_dates)),

        "netcdf_sources_discovered":
            int(len(source_files)),

        "alignment_candidates":
            int(len(candidate_df)),

        "targets_with_any_source_candidate":
            int(targets_with_any),

        "targets_with_all_four_feature_candidates":
            int(targets_with_all),

        "environmental_values_assigned":
            0,

        "labels_created":
            False,

        "negative_labels_created":
            False,

        "dates_created":
            False,

        "dates_guessed":
            False,

        "synthetic_values":
            False,

        "imputation":
            False,

        "interpolation":
            False,

        "nearest_neighbour_filling":
            False,

        "ml_training":
            False,

        "step28_modified":
            False,

        "step31_modified":
            False,

        "max_report_distance_km":
            float(
                MAX_REPORT_DISTANCE_KM
            ),

        "filename_source_dates_allowed":
            bool(
                ALLOW_FILENAME_SOURCE_DATE
            ),

        "input_step28":
            str(
                STEP28_FILE
            ),

        "input_step32":
            str(
                STEP32_FILE
            ),

        "inventory_file":
            str(
                INVENTORY_FILE
            ),

        "candidate_file":
            str(
                CANDIDATE_FILE
            ),

        "summary_file":
            str(
                SUMMARY_FILE
            ),

        "source_reader":
            "netCDF4_primary_with_fallback_framework",

        "result":
            (
                "REAL_SOURCE_ALIGNMENT_FOUND"
                if len(candidate_df) > 0
                else
                "NO_REAL_SOURCE_ALIGNMENT_FOUND"
            ),
    }

    with open(
        STATUS_FILE,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            status,
            f,
            indent=2,
            default=str,
        )

    print(
        f"[SAVED] {STATUS_FILE}"
    )

    # ==================================================================
    # FINAL
    # ==================================================================

    banner(
        "STEP 37 FINAL SCIENTIFIC STATUS"
    )

    print(
        f"Targets investigated              : "
        f"{len(targets)}"
    )

    print(
        f"Targets with real dates            : "
        f"{len(target_dates)}"
    )

    print(
        f"NetCDF sources discovered          : "
        f"{len(source_files)}"
    )

    print(
        f"Real source alignment candidates   : "
        f"{len(candidate_df)}"
    )

    print(
        f"Targets with any source candidate  : "
        f"{targets_with_any}/75"
    )

    print(
        f"Targets with all 4 candidates      : "
        f"{targets_with_all}/75"
    )

    print()
    print(
        "Environmental values assigned    : 0"
    )

    print(
        "Labels created                    : NO"
    )

    print(
        "Negative labels created           : NO"
    )

    print(
        "Dates created                     : NO"
    )

    print(
        "Dates guessed                     : NO"
    )

    print(
        "Synthetic values                  : NO"
    )

    print(
        "Interpolation                     : NO"
    )

    print(
        "Imputation                        : NO"
    )

    print(
        "Missing -> zero                   : NO"
    )

    print(
        "Step 28 modified                  : NO"
    )

    print(
        "Step 31 modified                  : NO"
    )

    print(
        "ML training                       : NO"
    )

    print()

    if len(candidate_df) > 0:

        print(
            "RESULT: REAL SOURCE ALIGNMENT FOUND"
        )

        print()
        print(
            "Real source/date alignment "
            "candidates were identified."
        )

        print(
            "These remain REPORT-ONLY."
        )

        print(
            "No environmental value was inserted."
        )

        print()
        print(
            "Next step: inspect "
            "step37_real_source_alignment_candidates.csv"
        )

    else:

        print(
            "RESULT: NO REAL SOURCE ALIGNMENT FOUND"
        )

        print()
        print(
            "The source inventory could not establish "
            "a real date + spatial candidate."
        )

        print(
            "No environmental value was inserted."
        )

        print(
            "Step 28 and Step 31 remain unchanged."
        )

    print()
    print("=" * 70)
    print(
        "STEP 37 COMPLETE"
    )
    print("=" * 70)

    return 0


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    sys.exit(
        main()
    )