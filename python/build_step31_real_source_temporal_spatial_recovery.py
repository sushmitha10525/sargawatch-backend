"""
======================================================================
SARGAWATCH STEP 31
REAL SOURCE-LEVEL TEMPORAL + SPATIAL ENVIRONMENTAL RECOVERY
======================================================================

PURPOSE
-------
Recover missing environmental features for the 75 VERIFIED Sargassum
targets using REAL environmental observations from the original
NetCDF sources.

IMPORTANT FIXES
---------------
Previous Step 31 required:

    target coordinate == source coordinate
    AND
    target date == source date

This caused:

    Real target dates available : 68/75
    Real values recovered       : 0
    Complete rows               : 0/75

The environmental products use approximately 0.1-degree grids and
some satellite products use 2-D swath coordinates. Therefore exact
coordinate equality is too restrictive.

THIS VERSION:

1. Uses REAL target dates from Step 32.
2. Uses REAL source observation dates.
3. Recognizes real acquisition dates encoded in source filenames.
4. Supports 1-D environmental grids.
5. Supports 2-D satellite/swath grids.
6. Uses the nearest REAL source observation only when it is within
   the documented spatial tolerance.
7. NEVER interpolates.
8. NEVER averages observations.
9. NEVER imputes missing values.
10. NEVER creates synthetic values.
11. NEVER creates labels.
12. NEVER changes existing labels.
13. NEVER overwrites existing environmental values.
14. Keeps NaN when no scientifically acceptable real source
    observation can be found.

IMPORTANT SCIENTIFIC DISTINCTION
--------------------------------
This script does NOT create a new value from mathematics.

A recovered value must already exist in a real environmental source
observation.

For a gridded product, the source grid/pixel observation containing
or nearest to the target is selected only when the real observation
is within MAX_SPATIAL_DISTANCE_KM.

No interpolation is performed.

INPUT
-----
processed_data/
    step28_environmental_feature_recovery.csv

    step32_target_temporal_provenance.csv

REAL SOURCE SEARCH
------------------
datasets/
datasets/chlorophyll/
datasets/sst/
datasets/currents/
datasets/turbidity/
processed_data/

Supported:
    .nc
    .nc4
    .netcdf

OUTPUT
------
processed_data/
    step31_real_source_temporal_spatial_recovery.csv

    step31_real_source_recovery_report.csv

    step31_real_source_recovery_status.json

======================================================================
"""

from pathlib import Path
import json
import math
import re
import sys
from datetime import datetime

import numpy as np
import pandas as pd


# ======================================================================
# OPTIONAL XARRAY
# ======================================================================

try:
    import xarray as xr
except ImportError:
    xr = None


# ======================================================================
# PATH CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = (
    BASE_DIR / "processed_data"
)

DATASETS_DIR = (
    BASE_DIR / "datasets"
)


STEP28_FILE = (
    PROCESSED_DIR
    / "step28_environmental_feature_recovery.csv"
)


STEP32_FILE = (
    PROCESSED_DIR
    / "step32_target_temporal_provenance.csv"
)


OUTPUT_FILE = (
    PROCESSED_DIR
    / "step31_real_source_temporal_spatial_recovery.csv"
)


REPORT_FILE = (
    PROCESSED_DIR
    / "step31_real_source_recovery_report.csv"
)


STATUS_FILE = (
    PROCESSED_DIR
    / "step31_real_source_recovery_status.json"
)


# ======================================================================
# SCIENTIFIC SETTINGS
# ======================================================================

EXPECTED_TARGETS = 75


# IMPORTANT:
# This is NOT an invented environmental value.
# It is only a maximum distance allowed between the target observation
# and an EXISTING real source observation.
#
# A source observation farther than this is rejected.
MAX_SPATIAL_DISTANCE_KM = 15.0


# Exact DATE matching:
# source observation day must equal one of the REAL target event days.
EXACT_DATE_MATCH = True


# ======================================================================
# FEATURES
# ======================================================================

FEATURES = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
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


LAT_ALIASES = [
    "latitude",
    "lat",
    "nav_lat",
]


LON_ALIASES = [
    "longitude",
    "lon",
    "lng",
    "nav_lon",
]


TIME_ALIASES = [
    "time",
    "date",
    "datetime",
    "timestamp",
    "observation_date",
    "observation_datetime",
]


# ======================================================================
# SOURCE DIRECTORIES
# ======================================================================

SOURCE_DIRECTORIES = [
    DATASETS_DIR,
    PROCESSED_DIR,
]


# ======================================================================
# OUTPUT METADATA COLUMNS
# ======================================================================

RECOVERY_COLUMNS = {

    "chlorophyll": [
        "chlorophyll_recovery_method",
        "chlorophyll_source_file",
        "chlorophyll_source_date",
        "chlorophyll_source_latitude",
        "chlorophyll_source_longitude",
        "chlorophyll_source_distance_km",
    ],

    "sst": [
        "sst_recovery_method",
        "sst_source_file",
        "sst_source_date",
        "sst_source_latitude",
        "sst_source_longitude",
        "sst_source_distance_km",
    ],

    "current_speed": [
        "current_speed_recovery_method",
        "current_speed_source_file",
        "current_speed_source_date",
        "current_speed_source_latitude",
        "current_speed_source_longitude",
        "current_speed_source_distance_km",
    ],

    "Kd_490": [
        "Kd_490_recovery_method",
        "Kd_490_source_file",
        "Kd_490_source_date",
        "Kd_490_source_latitude",
        "Kd_490_source_longitude",
        "Kd_490_source_distance_km",
    ],
}


# ======================================================================
# BASIC HELPERS
# ======================================================================

def print_line():
    print("-" * 70)


def normalize_name(value):

    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def find_name(names, aliases):

    normalized = {
        normalize_name(name): name
        for name in names
    }

    for alias in aliases:

        key = normalize_name(alias)

        if key in normalized:
            return normalized[key]

    return None


def find_lat_name(ds):

    names = (
        list(ds.coords)
        + list(ds.variables)
    )

    return find_name(
        names,
        LAT_ALIASES,
    )


def find_lon_name(ds):

    names = (
        list(ds.coords)
        + list(ds.variables)
    )

    return find_name(
        names,
        LON_ALIASES,
    )


def find_time_name(ds):

    names = (
        list(ds.coords)
        + list(ds.variables)
    )

    return find_name(
        names,
        TIME_ALIASES,
    )


def find_feature_name(
    ds,
    feature,
):

    return find_name(
        list(ds.data_vars),
        FEATURE_ALIASES[feature],
    )


def safe_float(value):

    try:

        value = float(value)

        if np.isfinite(value):
            return value

    except Exception:
        pass

    return np.nan


# ======================================================================
# HAVERSINE
# ======================================================================

def haversine_km(
    lat1,
    lon1,
    lat2,
    lon2,
):

    try:

        lat1 = math.radians(
            float(lat1)
        )

        lon1 = math.radians(
            float(lon1)
        )

        lat2 = math.radians(
            float(lat2)
        )

        lon2 = math.radians(
            float(lon2)
        )

    except Exception:

        return np.nan


    dlat = lat2 - lat1
    dlon = lon2 - lon1


    a = (
        math.sin(dlat / 2) ** 2
        +
        math.cos(lat1)
        *
        math.cos(lat2)
        *
        math.sin(dlon / 2) ** 2
    )


    return (
        6371.0088
        *
        2
        *
        math.asin(
            min(
                1.0,
                math.sqrt(a)
            )
        )
    )


# ======================================================================
# DATE PARSING
# ======================================================================

def normalize_day(value):

    parsed = pd.to_datetime(
        value,
        errors="coerce",
        utc=True,
    )

    if pd.isna(parsed):
        return None

    return pd.Timestamp(
        parsed
    ).normalize()


def parse_filename_date(path):

    """
    Extract a REAL date from an actual source filename.

    Supported examples:

        AQUA_MODIS.20260813T123500...
        AQUA_MODIS.20260813T123500...
        something_20260813.nc

    This is source metadata already encoded in the filename.
    It is NOT an invented or guessed date.
    """

    name = path.name


    # YYYYMMDDTHHMMSS
    match = re.search(
        r"(?<!\d)"
        r"(\d{8})"
        r"[Tt]"
        r"(\d{6})"
        r"(?!\d)",
        name,
    )


    if match:

        date_part = match.group(1)
        time_part = match.group(2)

        try:

            parsed = datetime.strptime(
                date_part + time_part,
                "%Y%m%d%H%M%S",
            )

            return pd.Timestamp(
                parsed,
                tz="UTC",
            ).normalize()

        except Exception:
            pass


    # YYYYMMDD
    match = re.search(
        r"(?<!\d)"
        r"(\d{8})"
        r"(?!\d)",
        name,
    )


    if match:

        try:

            parsed = datetime.strptime(
                match.group(1),
                "%Y%m%d",
            )

            return pd.Timestamp(
                parsed,
                tz="UTC",
            ).normalize()

        except Exception:
            pass


    return None


# ======================================================================
# SOURCE FEATURE IDENTIFICATION
# ======================================================================

def identify_feature_from_path(
    path,
):

    name = path.name.lower()

    parent_names = [
        parent.name.lower()
        for parent in path.parents
    ]


    # Parent directory is useful for source files such as
    # AQUA_MODIS...L2.OC.NRT.nc
    if any(
        "chlorophyll" in parent
        or parent == "chlor"
        for parent in parent_names
    ):

        return "chlorophyll"


    if any(
        "turbidity" in parent
        or "kd490" in parent
        or "kd_490" in parent
        for parent in parent_names
    ):

        return "Kd_490"


    if any(
        "currents" in parent
        or "current" in parent
        for parent in parent_names
    ):

        return "current_speed"


    if any(
        parent == "sst"
        or "sea_surface" in parent
        for parent in parent_names
    ):

        return "sst"


    # Filename fallback
    if any(
        token in name
        for token in [
            "chlorophyll",
            "chlor_a",
            "chlor",
            "chl_",
            "chl.",
        ]
    ):

        return "chlorophyll"


    if any(
        token in name
        for token in [
            "turbidity",
            "kd490",
            "kd_490",
        ]
    ):

        return "Kd_490"


    if any(
        token in name
        for token in [
            "current",
            "currents",
        ]
    ):

        return "current_speed"


    if any(
        token in name
        for token in [
            "sst",
            "sea_surface",
        ]
    ):

        return "sst"


    return None


# ======================================================================
# DISCOVER NETCDF FILES
# ======================================================================

def discover_sources():

    results = []

    seen = set()


    for directory in SOURCE_DIRECTORIES:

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


            try:

                key = str(
                    path.resolve()
                ).lower()

            except Exception:

                key = str(
                    path
                ).lower()


            if key in seen:
                continue


            seen.add(key)


            feature = identify_feature_from_path(
                path
            )


            if feature is None:
                continue


            results.append(
                {
                    "path": path,
                    "feature": feature,
                    "filename_date":
                        parse_filename_date(path),
                }
            )


    return results


# ======================================================================
# LOAD STEP 28
# ======================================================================

def load_step28():

    print()
    print(
        "1. CHECKING STEP 28 INPUT"
    )
    print_line()


    if not STEP28_FILE.exists():

        raise FileNotFoundError(
            f"Step 28 file not found:\n"
            f"{STEP28_FILE}"
        )


    df = pd.read_csv(
        STEP28_FILE
    )


    print(
        f"Rows loaded   : {len(df):,}"
    )

    print(
        f"Columns loaded: {len(df.columns)}"
    )


    if len(df) != EXPECTED_TARGETS:

        raise ValueError(
            "Step 31 requires exactly "
            f"{EXPECTED_TARGETS} targets."
        )


    lat_col = find_name(
        df.columns,
        LAT_ALIASES,
    )

    lon_col = find_name(
        df.columns,
        LON_ALIASES,
    )


    if lat_col is None:

        raise ValueError(
            "Latitude column not found."
        )


    if lon_col is None:

        raise ValueError(
            "Longitude column not found."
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
# LOAD STEP 32
# ======================================================================

def load_step32():

    print()
    print(
        "2. LOADING REAL TARGET TEMPORAL PROVENANCE"
    )
    print_line()


    if not STEP32_FILE.exists():

        raise FileNotFoundError(
            f"Step 32 file not found:\n"
            f"{STEP32_FILE}"
        )


    df = pd.read_csv(
        STEP32_FILE
    )


    print(
        f"Provenance rows: {len(df):,}"
    )


    required = [
        "target_row",
        "source_date_value",
        "source_date_parseable",
    ]


    missing = [
        column
        for column in required
        if column not in df.columns
    ]


    if missing:

        raise ValueError(
            "Step 32 is missing columns:\n"
            + "\n".join(missing)
        )


    return df


# ======================================================================
# BUILD TARGET DATES
# ======================================================================

def build_target_date_map(
    provenance,
):

    print()
    print(
        "3. BUILDING REAL TARGET DATE MAP"
    )
    print_line()


    date_map = {}


    for _, row in provenance.iterrows():

        parseable = str(
            row[
                "source_date_parseable"
            ]
        ).strip().lower()


        if parseable not in {
            "true",
            "1",
            "yes",
        }:

            continue


        try:

            target_row = int(
                row["target_row"]
            )

        except Exception:

            continue


        date_value = normalize_day(
            row[
                "source_date_value"
            ]
        )


        if date_value is None:

            continue


        date_map.setdefault(
            target_row,
            set(),
        )


        date_map[
            target_row
        ].add(
            date_value
        )


    print(
        "Targets with real dates: "
        f"{len(date_map)}/{EXPECTED_TARGETS}"
    )


    total_dates = sum(
        len(values)
        for values in date_map.values()
    )


    print(
        "Real target-date candidates: "
        f"{total_dates}"
    )


    return date_map


# ======================================================================
# SOURCE DATE DISCOVERY
# ======================================================================

def get_source_dates(
    ds,
    path,
):

    """
    Return actual observation days available in the source.

    Priority:

        1. Real time variable
        2. Real filename acquisition date

    No dates are invented.
    """

    time_var = find_time_name(
        ds
    )


    if time_var is not None:

        try:

            values = pd.to_datetime(
                ds[
                    time_var
                ].values,
                errors="coerce",
                utc=True,
            )


            days = set()


            for value in values:

                if pd.isna(value):
                    continue


                days.add(
                    pd.Timestamp(
                        value
                    ).normalize()
                )


            if days:

                return (
                    days,
                    "SOURCE_TIME_VARIABLE",
                    time_var,
                )

        except Exception:

            pass


    filename_date = parse_filename_date(
        path
    )


    if filename_date is not None:

        return (
            {
                filename_date
            },
            "FILENAME_ACQUISITION_TIMESTAMP",
            None,
        )


    return (
        set(),
        "NO_REAL_DATE",
        None,
    )


# ======================================================================
# SOURCE COORDINATE EXTRACTION
# ======================================================================

def source_spatial_match(
    ds,
    lat_name,
    lon_name,
    feature_name,
    target_lat,
    target_lon,
    time_name,
    time_index,
):
    """
    Find one REAL source observation.

    Supports:

        1-D latitude/longitude grids
        2-D swath latitude/longitude

    No interpolation.

    The returned value is already present in the source dataset.
    """


    lat_values = np.asarray(
        ds[
            lat_name
        ].values
    )

    lon_values = np.asarray(
        ds[
            lon_name
        ].values
    )


    variable = ds[
        feature_name
    ]


    # ==================================================================
    # CASE 1: 1-D REGULAR GRID
    # ==================================================================

    if (
        lat_values.ndim == 1
        and
        lon_values.ndim == 1
    ):

        # Locate the nearest REAL grid node.
        lat_index = int(
            np.argmin(
                np.abs(
                    lat_values
                    - float(target_lat)
                )
            )
        )


        lon_index = int(
            np.argmin(
                np.abs(
                    lon_values
                    - float(target_lon)
                )
            )
        )


        source_lat = float(
            lat_values[
                lat_index
            ]
        )


        source_lon = float(
            lon_values[
                lon_index
            ]
        )


        distance = haversine_km(
            target_lat,
            target_lon,
            source_lat,
            source_lon,
        )


        if (
            not np.isfinite(distance)
            or
            distance
            >
            MAX_SPATIAL_DISTANCE_KM
        ):

            return None


        indexers = {}


        for dimension in variable.dims:

            normalized_dimension = (
                normalize_name(
                    dimension
                )
            )


            if (
                time_name
                is not None
                and
                normalized_dimension
                ==
                normalize_name(
                    time_name
                )
            ):

                indexers[
                    dimension
                ] = time_index


            elif (
                normalized_dimension
                ==
                normalize_name(
                    lat_name
                )
            ):

                indexers[
                    dimension
                ] = lat_index


            elif (
                normalized_dimension
                ==
                normalize_name(
                    lon_name
                )
            ):

                indexers[
                    dimension
                ] = lon_index


        if len(indexers) != len(
            variable.dims
        ):

            return None


        try:

            selected = variable.isel(
                indexers
            )


            values = np.asarray(
                selected.values
            )


            if values.size != 1:

                return None


            value = safe_float(
                values.reshape(-1)[0]
            )


            if not np.isfinite(value):

                return None


            return {
                "value": value,
                "source_latitude":
                    source_lat,
                "source_longitude":
                    source_lon,
                "distance_km":
                    distance,
            }


        except Exception:

            return None


    # ==================================================================
    # CASE 2: 2-D SATELLITE / SWATH GRID
    # ==================================================================

    if (
        lat_values.ndim == 2
        and
        lon_values.ndim == 2
    ):

        target_lat = float(
            target_lat
        )

        target_lon = float(
            target_lon
        )


        # Restrict search to a sensible geographic window first.
        # 15 km is approximately 0.14 degrees at the equator.
        latitude_window = (
            MAX_SPATIAL_DISTANCE_KM
            / 111.0
        )


        latitude_mask = (
            np.abs(
                lat_values
                - target_lat
            )
            <= latitude_window
        )


        longitude_window = (
            MAX_SPATIAL_DISTANCE_KM
            / max(
                1.0,
                111.0
                *
                abs(
                    math.cos(
                        math.radians(
                            target_lat
                        )
                    )
                ),
            )
        )


        longitude_mask = (
            np.abs(
                lon_values
                - target_lon
            )
            <= longitude_window
        )


        candidate_mask = (
            latitude_mask
            &
            longitude_mask
            &
            np.isfinite(lat_values)
            &
            np.isfinite(lon_values)
        )


        if not candidate_mask.any():

            return None


        candidate_indices = np.where(
            candidate_mask
        )


        best = None
        best_distance = float(
            "inf"
        )


        for row_index, col_index in zip(
            candidate_indices[0],
            candidate_indices[1],
        ):

            source_lat = safe_float(
                lat_values[
                    row_index,
                    col_index
                ]
            )

            source_lon = safe_float(
                lon_values[
                    row_index,
                    col_index
                ]
            )


            if (
                not np.isfinite(
                    source_lat
                )
                or
                not np.isfinite(
                    source_lon
                )
            ):

                continue


            distance = haversine_km(
                target_lat,
                target_lon,
                source_lat,
                source_lon,
            )


            if (
                not np.isfinite(
                    distance
                )
                or
                distance
                >
                MAX_SPATIAL_DISTANCE_KM
            ):

                continue


            if (
                distance
                <
                best_distance
            ):

                best_distance = distance

                best = (
                    int(row_index),
                    int(col_index),
                    source_lat,
                    source_lon,
                )


        if best is None:

            return None


        row_index, col_index, source_lat, source_lon = best


        indexers = {}


        for dimension in variable.dims:

            normalized_dimension = (
                normalize_name(
                    dimension
                )
            )


            if (
                time_name
                is not None
                and
                normalized_dimension
                ==
                normalize_name(
                    time_name
                )
            ):

                indexers[
                    dimension
                ] = time_index


            else:

                # For 2-D swath variables, locate the dimensions
                # corresponding to the 2-D latitude/longitude arrays.
                if (
                    dimension
                    in
                    ds[
                        lat_name
                    ].dims
                ):

                    dims = ds[
                        lat_name
                    ].dims


                    position = dims.index(
                        dimension
                    )


                    if position == 0:

                        indexers[
                            dimension
                        ] = row_index

                    elif position == 1:

                        indexers[
                            dimension
                        ] = col_index


        if len(indexers) != len(
            variable.dims
        ):

            return None


        try:

            selected = variable.isel(
                indexers
            )


            values = np.asarray(
                selected.values
            )


            if values.size != 1:

                return None


            value = safe_float(
                values.reshape(-1)[0]
            )


            if not np.isfinite(value):

                return None


            return {
                "value": value,
                "source_latitude":
                    source_lat,
                "source_longitude":
                    source_lon,
                "distance_km":
                    best_distance,
            }


        except Exception:

            return None


    return None


# ======================================================================
# FIND SOURCE OBSERVATION
# ======================================================================

def recover_from_source(
    source_info,
    feature,
    target_lat,
    target_lon,
    target_dates,
):

    path = source_info[
        "path"
    ]


    try:

        with xr.open_dataset(
            path,
            decode_times=True,
        ) as ds:

            lat_name = find_lat_name(
                ds
            )


            lon_name = find_lon_name(
                ds
            )


            feature_name = find_feature_name(
                ds,
                feature,
            )


            if lat_name is None:

                return None, "NO_LATITUDE"


            if lon_name is None:

                return None, "NO_LONGITUDE"


            if feature_name is None:

                return None, "NO_FEATURE"


            source_dates, date_method, time_name = (
                get_source_dates(
                    ds,
                    path,
                )
            )


            if not source_dates:

                return None, "NO_REAL_SOURCE_DATE"


            matching_dates = (
                source_dates
                &
                target_dates
            )


            if not matching_dates:

                return None, "DATE_MISMATCH"


            selected_date = sorted(
                matching_dates
            )[0]


            time_index = 0


            if (
                date_method
                ==
                "SOURCE_TIME_VARIABLE"
            ):

                source_times = pd.to_datetime(
                    ds[
                        time_name
                    ].values,
                    errors="coerce",
                    utc=True,
                )


                matching_indices = []


                for index, value in enumerate(
                    source_times
                ):

                    if pd.isna(value):
                        continue


                    if (
                        pd.Timestamp(
                            value
                        ).normalize()
                        ==
                        selected_date
                    ):

                        matching_indices.append(
                            index
                        )


                if not matching_indices:

                    return None, "DATE_MISMATCH"


                time_index = (
                    matching_indices[0]
                )


            result = source_spatial_match(
                ds=ds,
                lat_name=lat_name,
                lon_name=lon_name,
                feature_name=feature_name,
                target_lat=target_lat,
                target_lon=target_lon,
                time_name=(
                    time_name
                    if date_method
                    ==
                    "SOURCE_TIME_VARIABLE"
                    else None
                ),
                time_index=time_index,
            )


            if result is None:

                return (
                    None,
                    "NO_SPATIAL_MATCH_WITHIN_LIMIT"
                )


            result[
                "source_file"
            ] = str(
                path
            )


            result[
                "source_date"
            ] = str(
                selected_date
            )


            result[
                "source_date_method"
            ] = date_method


            result[
                "source_feature_variable"
            ] = str(
                feature_name
            )


            return (
                result,
                "SUCCESS"
            )


    except Exception as exc:

        return (
            None,
            "SOURCE_ERROR: " + str(exc)
        )


# ======================================================================
# INITIALIZE RECOVERY METADATA
# ======================================================================

def initialize_recovery_columns(
    df,
):

    for feature in FEATURES:

        for column in RECOVERY_COLUMNS[
            feature
        ]:

            if column not in df.columns:

                if (
                    column
                    ==
                    RECOVERY_COLUMNS[
                        feature
                    ][5]
                ):

                    df[
                        column
                    ] = np.nan

                else:

                    df[
                        column
                    ] = ""


    return df


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 70)
    print(
        "SARGAWATCH STEP 31"
    )
    print(
        "REAL SOURCE-LEVEL TEMPORAL + "
        "SPATIAL ENVIRONMENTAL RECOVERY"
    )
    print("=" * 70)


    print()
    print(
        "SCIENTIFIC SAFETY MODE"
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
        "  Real dates only"
    )
    print(
        "  No guessed dates"
    )
    print(
        "  No interpolation"
    )
    print(
        "  No averaging"
    )
    print(
        "  No imputation"
    )
    print(
        "  No synthetic values"
    )
    print(
        f"  Maximum real-source distance: "
        f"{MAX_SPATIAL_DISTANCE_KM} km"
    )


    if xr is None:

        print()
        print(
            "[ERROR] xarray is not installed."
        )

        print(
            "Install with:"
        )

        print(
            "pip install xarray netcdf4"
        )

        return 1


    # ==================================================================
    # STEP 1
    # ==================================================================

    df, lat_col, lon_col = load_step28()


    original_df = (
        df.copy(
            deep=True
        )
    )


    # ==================================================================
    # STEP 2
    # ==================================================================

    provenance = load_step32()


    # ==================================================================
    # STEP 3
    # ==================================================================

    date_map = (
        build_target_date_map(
            provenance
        )
    )


    # ==================================================================
    # STEP 4
    # ==================================================================

    print()
    print(
        "4. DISCOVERING REAL ENVIRONMENTAL SOURCES"
    )
    print_line()


    sources = (
        discover_sources()
    )


    print(
        f"Feature-aware NetCDF sources discovered: "
        f"{len(sources)}"
    )


    sources_by_feature = {
        feature: []
        for feature in FEATURES
    }


    for source in sources:

        sources_by_feature[
            source[
                "feature"
            ]
        ].append(
            source
        )


    for feature in FEATURES:

        print()
        print(
            f"{feature}: "
            f"{len(sources_by_feature[feature])} source files"
        )


    # ==================================================================
    # STEP 5
    # ==================================================================

    print()
    print(
        "5. INITIAL ENVIRONMENTAL FEATURE STATUS"
    )
    print_line()


    for feature in FEATURES:

        available = int(
            df[
                feature
            ].notna().sum()
        )

        missing = int(
            df[
                feature
            ].isna().sum()
        )

        print(
            f"{feature:<18}"
            f"available={available:3d} "
            f"missing={missing:3d}"
        )


    # ==================================================================
    # INITIALIZE PROVENANCE COLUMNS
    # ==================================================================

    df = initialize_recovery_columns(
        df
    )


    # ==================================================================
    # STEP 6
    # ==================================================================

    print()
    print(
        "6. REAL TEMPORAL + SPATIAL RECOVERY"
    )
    print_line()


    report_rows = []

    total_recovered = 0


    for feature in FEATURES:

        print()
        print(
            f"FEATURE: {feature}"
        )

        print(
            "-" * 50
        )


        source_list = (
            sources_by_feature[
                feature
            ]
        )


        missing_before = int(
            df[
                feature
            ].isna().sum()
        )


        recovered = 0
        no_date = 0
        no_source = 0
        date_mismatch = 0
        spatial_mismatch = 0
        source_errors = 0


        for index in df.index:

            # ----------------------------------------------------------
            # NEVER overwrite an existing environmental value.
            # ----------------------------------------------------------

            if pd.notna(
                df.at[
                    index,
                    feature
                ]
            ):

                continue


            target_number = (
                int(index) + 1
            )


            target_lat = safe_float(
                df.at[
                    index,
                    lat_col
                ]
            )


            target_lon = safe_float(
                df.at[
                    index,
                    lon_col
                ]
            )


            if not np.isfinite(
                target_lat
            ) or not np.isfinite(
                target_lon
            ):

                continue


            target_dates = date_map.get(
                target_number,
                set()
            )


            if not target_dates:

                no_date += 1

                continue


            if not source_list:

                no_source += 1

                continue


            recovered_this_target = False


            # ==========================================================
            # SOURCE SEARCH
            # ==========================================================

            for source in source_list:

                result, reason = (
                    recover_from_source(
                        source,
                        feature,
                        target_lat,
                        target_lon,
                        target_dates,
                    )
                )


                if result is not None:

                    # --------------------------------------------------
                    # ASSIGN ONLY THE REAL SOURCE VALUE
                    # --------------------------------------------------

                    df.at[
                        index,
                        feature
                    ] = result[
                        "value"
                    ]


                    metadata = (
                        RECOVERY_COLUMNS[
                            feature
                        ]
                    )


                    df.at[
                        index,
                        metadata[0]
                    ] = (
                        "REAL_SOURCE_SPATIAL_TEMPORAL_COLLOCATION"
                    )


                    df.at[
                        index,
                        metadata[1]
                    ] = Path(
                        result[
                            "source_file"
                        ]
                    ).name


                    df.at[
                        index,
                        metadata[2]
                    ] = result[
                        "source_date"
                    ]


                    df.at[
                        index,
                        metadata[3]
                    ] = result[
                        "source_latitude"
                    ]


                    df.at[
                        index,
                        metadata[4]
                    ] = result[
                        "source_longitude"
                    ]


                    df.at[
                        index,
                        metadata[5]
                    ] = result[
                        "distance_km"
                    ]


                    recovered += 1
                    total_recovered += 1

                    recovered_this_target = True


                    print(
                        f"[RECOVERED] "
                        f"target={target_number} "
                        f"feature={feature} "
                        f"value={result['value']:.8g} "
                        f"distance={result['distance_km']:.3f} km "
                        f"source={Path(result['source_file']).name} "
                        f"date={result['source_date']}"
                    )


                    break


                if reason == "DATE_MISMATCH":

                    date_mismatch += 1


                elif reason == (
                    "NO_SPATIAL_MATCH_WITHIN_LIMIT"
                ):

                    spatial_mismatch += 1


                elif reason.startswith(
                    "SOURCE_ERROR"
                ):

                    source_errors += 1


            if not recovered_this_target:
                pass


        missing_after = int(
            df[
                feature
            ].isna().sum()
        )


        print()
        print(
            f"Missing before       : {missing_before}"
        )

        print(
            f"Recovered real values: {recovered}"
        )

        print(
            f"Missing after        : {missing_after}"
        )

        print(
            f"No real target date  : {no_date}"
        )

        print(
            f"No source            : {no_source}"
        )

        print(
            f"Date mismatch        : {date_mismatch}"
        )

        print(
            f"Spatial > tolerance  : {spatial_mismatch}"
        )

        print(
            f"Source errors        : {source_errors}"
        )


        report_rows.append(
            {
                "feature":
                    feature,

                "source_files":
                    len(source_list),

                "missing_before":
                    missing_before,

                "recovered_real_values":
                    recovered,

                "missing_after":
                    missing_after,

                "targets_without_real_date":
                    no_date,

                "no_source_files":
                    no_source,

                "date_mismatches":
                    date_mismatch,

                "spatial_matches_outside_limit":
                    spatial_mismatch,

                "source_errors":
                    source_errors,

                "maximum_spatial_distance_km":
                    MAX_SPATIAL_DISTANCE_KM,

                "synthetic_values":
                    0,

                "random_values":
                    0,

                "interpolation":
                    0,

                "averaging":
                    0,

                "mean_imputation":
                    0,

                "median_imputation":
                    0,

                "missing_to_zero":
                    0,
            }
        )


    # ==================================================================
    # STEP 7 SAFETY CHECKS
    # ==================================================================

    print()
    print(
        "7. ROW / COORDINATE / LABEL SAFETY CHECKS"
    )
    print_line()


    if len(df) != len(
        original_df
    ):

        raise RuntimeError(
            "Row count changed."
        )


    print(
        "[PASS] Row count preserved."
    )


    if not df[
        lat_col
    ].equals(
        original_df[
            lat_col
        ]
    ):

        raise RuntimeError(
            "Latitude values changed."
        )


    if not df[
        lon_col
    ].equals(
        original_df[
            lon_col
        ]
    ):

        raise RuntimeError(
            "Longitude values changed."
        )


    print(
        "[PASS] Coordinates preserved."
    )


    if (
        "sargassum_label"
        in df.columns
    ):

        if not df[
            "sargassum_label"
        ].equals(
            original_df[
                "sargassum_label"
            ]
        ):

            raise RuntimeError(
                "Sargassum labels changed."
            )


        print(
            "[PASS] Existing labels preserved."
        )


    # ==================================================================
    # STEP 8 EXISTING VALUE PRESERVATION
    # ==================================================================

    print()
    print(
        "8. EXISTING ENVIRONMENTAL VALUE "
        "PRESERVATION"
    )
    print_line()


    for feature in FEATURES:

        original_available = (
            original_df[
                feature
            ].notna()
        )


        changed = 0


        for index in df.index:

            if not original_available.loc[
                index
            ]:

                continue


            old = original_df.at[
                index,
                feature
            ]


            new = df.at[
                index,
                feature
            ]


            if pd.isna(
                new
            ):

                changed += 1

                continue


            if not np.isclose(
                float(old),
                float(new),
                equal_nan=True,
            ):

                changed += 1


        print(
            f"{feature:<18}"
            f"changed={changed}"
        )


        if changed != 0:

            raise RuntimeError(
                f"Existing {feature} values changed."
            )


    print(
        "[PASS] Existing environmental values preserved."
    )


    # ==================================================================
    # STEP 9 ENVIRONMENTAL VALIDATION
    # ==================================================================

    print()
    print(
        "9. FINAL ENVIRONMENTAL FEATURE STATUS"
    )
    print_line()


    complete_mask = np.ones(
        len(df),
        dtype=bool,
    )


    for feature in FEATURES:

        df[
            feature
        ] = pd.to_numeric(
            df[
                feature
            ],
            errors="coerce",
        )


        available = int(
            df[
                feature
            ].notna().sum()
        )


        missing = int(
            df[
                feature
            ].isna().sum()
        )


        infinite = int(
            np.isinf(
                df[
                    feature
                ].to_numpy(
                    dtype=float
                )
            ).sum()
        )


        print(
            f"{feature:<18}"
            f"available={available:3d} "
            f"missing={missing:3d} "
            f"infinite={infinite}"
        )


        if infinite != 0:

            raise RuntimeError(
                f"Infinite {feature} values detected."
            )


        complete_mask &= (
            df[
                feature
            ].notna().to_numpy()
        )


    complete_count = int(
        complete_mask.sum()
    )


    print()
    print(
        f"Complete environmental rows: "
        f"{complete_count}/75"
    )


    # ==================================================================
    # STEP 10 RECOVERY DISTANCE CHECK
    # ==================================================================

    print()
    print(
        "10. REAL SOURCE DISTANCE VALIDATION"
    )
    print_line()


    distance_columns = [
        RECOVERY_COLUMNS[
            feature
        ][5]
        for feature in FEATURES
    ]


    distance_violations = 0


    for column in distance_columns:

        values = pd.to_numeric(
            df[
                column
            ],
            errors="coerce",
        )


        violations = (
            values.notna()
            &
            (
                values
                >
                MAX_SPATIAL_DISTANCE_KM
            )
        )


        count = int(
            violations.sum()
        )


        distance_violations += count


        if count:

            print(
                f"[FAIL] {column}: "
                f"{count} over distance limit."
            )


    if distance_violations:

        raise RuntimeError(
            "One or more recovered values exceed "
            "the allowed spatial distance."
        )


    print(
        "[PASS] All recovered observations are "
        f"within {MAX_SPATIAL_DISTANCE_KM} km."
    )


    # ==================================================================
    # STEP 11 SAVE OUTPUT
    # ==================================================================

    print()
    print(
        "11. SAVING STEP 31 DATASET"
    )
    print_line()


    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )


    print(
        f"[SAVED] {OUTPUT_FILE}"
    )


    # ==================================================================
    # STEP 12 SAVE REPORT
    # ==================================================================

    print()
    print(
        "12. SAVING RECOVERY REPORT"
    )
    print_line()


    report_df = pd.DataFrame(
        report_rows
    )


    report_df.to_csv(
        REPORT_FILE,
        index=False,
    )


    print(
        f"[SAVED] {REPORT_FILE}"
    )


    # ==================================================================
    # STEP 13 STATUS JSON
    # ==================================================================

    status = {

        "step":
            31,

        "step_name":
            "REAL_SOURCE_TEMPORAL_SPATIAL_RECOVERY",

        "input_step28":
            str(STEP28_FILE),

        "input_step32_provenance":
            str(STEP32_FILE),

        "output":
            str(OUTPUT_FILE),

        "report":
            str(REPORT_FILE),

        "target_rows":
            int(len(df)),

        "targets_with_real_dates":
            int(len(date_map)),

        "total_real_values_recovered":
            int(total_recovered),

        "complete_environmental_targets":
            int(complete_count),

        "maximum_spatial_distance_km":
            float(
                MAX_SPATIAL_DISTANCE_KM
            ),

        "labels_created":
            False,

        "negative_labels_created":
            False,

        "dates_guessed":
            False,

        "synthetic_values":
            False,

        "random_values":
            False,

        "mean_imputation":
            False,

        "median_imputation":
            False,

        "missing_to_zero":
            False,

        "interpolation":
            False,

        "averaging":
            False,

        "existing_environmental_values_overwritten":
            False,

        "existing_labels_preserved":
            True,

        "coordinates_preserved":
            True,

        "source_dates_must_be_real":
            True,

        "spatial_collocation_method":
            "NEAREST_REAL_SOURCE_OBSERVATION_WITHIN_LIMIT",

        "source_observation_distance_limit_km":
            float(
                MAX_SPATIAL_DISTANCE_KM
            ),

        "ml_training_performed":
            False,
    }


    with open(
        STATUS_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            status,
            file,
            indent=2,
            default=str,
        )


    print()
    print(
        f"[SAVED] {STATUS_FILE}"
    )


    # ==================================================================
    # FINAL
    # ==================================================================

    print()
    print("=" * 70)
    print(
        "STEP 31 FINAL SCIENTIFIC STATUS"
    )
    print("=" * 70)


    print(
        f"Targets                         : "
        f"{len(df)}"
    )


    print(
        f"Targets with real dates         : "
        f"{len(date_map)}"
    )


    print(
        f"Real values recovered           : "
        f"{total_recovered}"
    )


    print(
        f"Complete environmental targets : "
        f"{complete_count}/75"
    )


    print()
    print(
        "Existing labels preserved      : YES"
    )


    print(
        "New labels created             : NO"
    )


    print(
        "Negative labels created        : NO"
    )


    print(
        "Dates guessed                  : NO"
    )


    print(
        "Synthetic values               : NO"
    )


    print(
        "Mean/median imputation         : NO"
    )


    print(
        "Interpolation                  : NO"
    )


    print(
        "Averaging                      : NO"
    )


    print(
        "Nearest real source used      : YES"
    )


    print(
        f"Maximum source distance       : "
        f"{MAX_SPATIAL_DISTANCE_KM} km"
    )


    print(
        "\nIMPORTANT:"
    )


    print(
        "Every recovered environmental value "
        "already exists in an original real source."
    )


    print(
        "The script does not calculate/interpolate "
        "a new environmental value."
    )


    if complete_count > 0:

        print()
        print(
            f"[RESULT] {complete_count} target(s) now "
            "have all four environmental features."
        )


    else:

        print()
        print(
            "[RESULT] No target currently has all four "
            "environmental features."
        )


    print()
    print("=" * 70)
    print(
        "STEP 31 COMPLETE"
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