"""
======================================================================
SARGAWATCH STEP 43.4
LOCAL REAL ENVIRONMENTAL RECOVERY FOR VERIFIED NEGATIVES
======================================================================

PURPOSE
-------
Recover missing environmental features for the TWO verified GBIF
EXPLICIT-ABSENT records using ONLY REAL LOCAL DATA already present
inside the SARGAWATCH project.

IMPORTANT
---------
This version is optimized to avoid opening hundreds of unrelated
large NetCDF files.

It first determines which local files are scientifically eligible
for the target date and feature, then opens only those files.

SCIENTIFIC SAFETY
-----------------
1. Only verified class-0 records from Step 42.3 are used.
2. Existing class-0 labels are preserved.
3. Existing environmental values are preserved.
4. No labels are created.
5. No negative labels are created.
6. Missing data never becomes a negative.
7. No-record never becomes a negative.
8. No synthetic values.
9. No interpolation.
10. No imputation.
11. No spatial averaging.
12. No distance expansion.
13. SST requires exact target date.
14. Kd_490 requires exact target date.
15. Current speed allows +/- 3 days.
16. Actual source coordinate must be <= 15 km.
17. Only finite source values are accepted.
18. Unknown source dates are NOT accepted.
19. No ML training occurs in Step 43.4.

FEATURES
--------
chlorophyll
sst
Kd_490
current_speed

OUTPUTS
-------
processed_data/
    step43_4_local_negative_environmental_recovery.csv
    step43_4_local_negative_environmental_report.csv
    step43_4_local_negative_environmental_query_log.csv
    step43_4_local_negative_environmental_status.json

ML READINESS
------------
The status JSON explicitly reports whether the two verified
negative records contain complete environmental features.

No ML model is trained here.
"""


from pathlib import Path
from datetime import datetime, timezone
import json
import math
import re
import sys

import numpy as np
import pandas as pd
import xarray as xr


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"
DATASETS_DIR = BASE_DIR / "datasets"

NEGATIVE_FILE = (
    PROCESSED_DIR /
    "step42_3_verified_gbif_negative_labels.csv"
)

STEP43_3_FILE = (
    PROCESSED_DIR /
    "step43_3_alternative_negative_source_recovery.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR /
    "step43_4_local_negative_environmental_recovery.csv"
)

REPORT_FILE = (
    PROCESSED_DIR /
    "step43_4_local_negative_environmental_report.csv"
)

QUERY_LOG_FILE = (
    PROCESSED_DIR /
    "step43_4_local_negative_environmental_query_log.csv"
)

STATUS_FILE = (
    PROCESSED_DIR /
    "step43_4_local_negative_environmental_status.json"
)


# ======================================================================
# SCIENTIFIC SETTINGS
# ======================================================================

EXPECTED_NEGATIVES = 2

MAX_DISTANCE_KM = 15.0

DAILY_TOLERANCE_DAYS = 0.0

CURRENT_TOLERANCE_DAYS = 3.0

ENVIRONMENTAL_FEATURES = [
    "chlorophyll",
    "sst",
    "Kd_490",
    "current_speed",
]

RECOVERY_FEATURES = [
    "sst",
    "Kd_490",
    "current_speed",
]


# ======================================================================
# DISPLAY
# ======================================================================

def banner(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def line():
    print("-" * 70)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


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


def safe_float(value):
    try:
        value = float(value)

        if not np.isfinite(value):
            return np.nan

        return value

    except Exception:
        return np.nan


def parse_date(value):
    if value is None or pd.isna(value):
        return pd.NaT

    try:
        return pd.to_datetime(
            value,
            errors="coerce",
            utc=True,
            format="mixed",
        )
    except Exception:
        return pd.NaT


def normalize_day(value):
    parsed = parse_date(value)

    if pd.isna(parsed):
        return pd.NaT

    return parsed.normalize()


def haversine_km(lat1, lon1, lat2, lon2):

    try:
        lat1 = math.radians(float(lat1))
        lon1 = math.radians(float(lon1))

        lat2 = math.radians(float(lat2))
        lon2 = math.radians(float(lon2))

    except Exception:
        return np.nan

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2.0) ** 2
        +
        math.cos(lat1)
        *
        math.cos(lat2)
        *
        math.sin(dlon / 2.0) ** 2
    )

    c = (
        2.0
        *
        math.asin(
            min(
                1.0,
                math.sqrt(a),
            )
        )
    )

    return 6371.0088 * c


def find_column(df, candidates):

    mapping = {
        normalize_name(column): column
        for column in df.columns
    }

    for candidate in candidates:

        key = normalize_name(candidate)

        if key in mapping:
            return mapping[key]

    return None


# ======================================================================
# DATE FROM FILENAME
# ======================================================================

def extract_date_from_filename(path):

    name = path.name

    # Example:
    # oisst-avhrr-v02r01.20150201.nc
    match = re.search(
        r"(19|20)\d{6}",
        name,
    )

    if match:

        token = match.group(0)

        try:
            return pd.Timestamp(
                datetime.strptime(
                    token,
                    "%Y%m%d",
                ),
                tz="UTC",
            )

        except Exception:
            pass

    # Example:
    # AQUA_MODIS.20150201T123500...
    match = re.search(
        r"(19|20)\d{6}T\d{6}",
        name,
    )

    if match:

        token = match.group(0)

        try:
            return pd.Timestamp(
                datetime.strptime(
                    token,
                    "%Y%m%dT%H%M%S",
                ),
                tz="UTC",
            )

        except Exception:
            pass

    return pd.NaT


# ======================================================================
# LOAD VERIFIED NEGATIVES
# ======================================================================

def load_negatives():

    banner(
        "1. LOADING VERIFIED NEGATIVES"
    )

    if not NEGATIVE_FILE.exists():

        raise FileNotFoundError(
            f"Missing:\n{NEGATIVE_FILE}"
        )

    df = pd.read_csv(
        NEGATIVE_FILE,
        low_memory=False,
    )

    if len(df) != EXPECTED_NEGATIVES:

        raise ValueError(
            f"Expected {EXPECTED_NEGATIVES} "
            f"verified negatives, found {len(df)}."
        )

    label_col = find_column(
        df,
        [
            "sargassum_label",
            "label",
        ],
    )

    lat_col = find_column(
        df,
        [
            "latitude",
            "decimalLatitude",
            "_latitude",
            "lat",
        ],
    )

    lon_col = find_column(
        df,
        [
            "longitude",
            "decimalLongitude",
            "_longitude",
            "lon",
        ],
    )

    date_col = find_column(
        df,
        [
            "event_date",
            "eventDate",
            "_event_date",
            "date",
        ],
    )

    id_col = find_column(
        df,
        [
            "negative_id",
            "gbifID",
            "gbif_id",
            "key",
            "id",
        ],
    )

    required = {
        "label": label_col,
        "latitude": lat_col,
        "longitude": lon_col,
        "date": date_col,
        "id": id_col,
    }

    missing = [
        key
        for key, value in required.items()
        if value is None
    ]

    if missing:

        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    labels = pd.to_numeric(
        df[label_col],
        errors="coerce",
    )

    if not (labels == 0).all():

        raise ValueError(
            "Verified negative file contains "
            "non-zero labels."
        )

    df["_negative_id"] = (
        df[id_col]
        .astype(str)
        .str.strip()
    )

    df["_target_lat"] = pd.to_numeric(
        df[lat_col],
        errors="coerce",
    )

    df["_target_lon"] = pd.to_numeric(
        df[lon_col],
        errors="coerce",
    )

    df["_target_date"] = (
        df[date_col]
        .apply(parse_date)
    )

    if df["_target_lat"].isna().any():
        raise ValueError(
            "Invalid negative latitude."
        )

    if df["_target_lon"].isna().any():
        raise ValueError(
            "Invalid negative longitude."
        )

    if df["_target_date"].isna().any():
        raise ValueError(
            "Invalid negative event date."
        )

    print(
        f"Verified negatives: {len(df)}"
    )

    for _, row in df.iterrows():

        print(
            f"  negative={row['_negative_id']} "
            f"lat={row['_target_lat']} "
            f"lon={row['_target_lon']} "
            f"date={row['_target_date']}"
        )

    return df


# ======================================================================
# IMPORT STEP 43.3 VALUES
# ======================================================================

def import_existing_values(df):

    banner(
        "2. IMPORTING STEP 43.3 VALUES"
    )

    for feature in ENVIRONMENTAL_FEATURES:

        if feature not in df.columns:
            df[feature] = np.nan

    if not STEP43_3_FILE.exists():

        print(
            "[INFO] Step 43.3 file not found."
        )

        return df

    old = pd.read_csv(
        STEP43_3_FILE,
        low_memory=False,
    )

    old_id_col = find_column(
        old,
        [
            "negative_id",
            "gbifID",
            "gbif_id",
            "key",
            "id",
        ],
    )

    if old_id_col is None:

        print(
            "[WARNING] Step 43.3 ID column not found."
        )

        return df

    old["_negative_id"] = (
        old[old_id_col]
        .astype(str)
        .str.strip()
    )

    for feature in ENVIRONMENTAL_FEATURES:

        if feature not in old.columns:
            continue

        lookup = (
            old[
                [
                    "_negative_id",
                    feature,
                ]
            ]
            .drop_duplicates(
                "_negative_id"
            )
            .set_index(
                "_negative_id"
            )[feature]
        )

        for index in df.index:

            negative_id = df.at[
                index,
                "_negative_id",
            ]

            if negative_id not in lookup.index:
                continue

            value = safe_float(
                lookup.loc[negative_id]
            )

            if pd.notna(value):

                # IMPORTANT:
                # Existing real values are preserved.
                df.at[
                    index,
                    feature,
                ] = value

    print(
        "Existing real values preserved."
    )

    return df


# ======================================================================
# LOCAL FILE DISCOVERY
# ======================================================================

def discover_local_files():

    banner(
        "3. DISCOVERING LOCAL REAL DATA"
    )

    extensions = {
        ".nc",
        ".nc4",
        ".netcdf",
        ".csv",
    }

    files = []

    for root in [
        DATASETS_DIR,
        PROCESSED_DIR,
    ]:

        if not root.exists():
            continue

        for path in root.rglob("*"):

            if not path.is_file():
                continue

            if path.suffix.lower() not in extensions:
                continue

            files.append(path)

    files = sorted(
        set(files)
    )

    print(
        f"Local candidate files found: {len(files)}"
    )

    print(
        "IMPORTANT: files will NOT all be opened."
    )

    return files


# ======================================================================
# FILE PRIORITIZATION
# ======================================================================

def prioritize_files(
    files,
    feature,
    target_date,
):

    target_day = normalize_day(
        target_date
    )

    target_date_string = (
        target_day.strftime("%Y%m%d")
        if pd.notna(target_day)
        else ""
    )

    candidates = []

    for path in files:

        name = path.name.lower()

        score = 1000

        # --------------------------------------------------------------
        # Feature hints
        # --------------------------------------------------------------

        if feature == "sst":

            if (
                "oisst" in name
                or "sst" in name
            ):
                score -= 500
            else:
                score += 300

        elif feature == "Kd_490":

            if (
                "kd_490" in name
                or "kd490" in name
                or "turbid" in name
            ):
                score -= 500
            else:
                score += 300

        elif feature == "current_speed":

            if (
                "current" in name
                or "currents" in name
                or "velocity" in name
            ):
                score -= 500
            else:
                score += 300

        # --------------------------------------------------------------
        # Exact filename date
        # --------------------------------------------------------------

        if target_date_string:

            if target_date_string in name:
                score -= 700

            # Historical OISST style
            compact = (
                target_day.strftime(
                    "%Y%m%d"
                )
            )

            if compact in name:
                score -= 700

        candidates.append(
            (
                score,
                path,
            )
        )

    candidates.sort(
        key=lambda item: item[0]
    )

    return [
        path
        for _, path in candidates
    ]


# ======================================================================
# NETCDF VARIABLE CLASSIFICATION
# ======================================================================

def classify_dataset(ds):

    names = [
        str(name)
        for name in ds.variables
    ]

    normalized = {
        normalize_name(name): name
        for name in names
    }

    result = {
        "lat": None,
        "lon": None,
        "time": None,
        "sst": None,
        "kd490": None,
        "u": None,
        "v": None,
    }

    # Coordinates

    for candidate in [
        "lat",
        "latitude",
    ]:

        if candidate in normalized:

            result["lat"] = normalized[
                candidate
            ]

            break

    for candidate in [
        "lon",
        "longitude",
    ]:

        if candidate in normalized:

            result["lon"] = normalized[
                candidate
            ]

            break

    # Time

    for candidate in [
        "time",
        "date",
        "datetime",
        "time_coverage_start",
    ]:

        if candidate in normalized:

            result["time"] = normalized[
                candidate
            ]

            break

    # SST

    for candidate in [
        "sst",
        "analysed_sst",
        "sea_surface_temperature",
        "sea_surface_temp",
    ]:

        if normalize_name(candidate) in normalized:

            result["sst"] = normalized[
                normalize_name(candidate)
            ]

            break

    # Kd490

    for candidate in [
        "kd_490",
        "kd490",
        "kd_490_uncertainty",
    ]:

        if normalize_name(candidate) in normalized:

            result["kd490"] = normalized[
                normalize_name(candidate)
            ]

            break

    # Current U

    for candidate in [
        "u",
        "uo",
        "water_u",
        "eastward_sea_water_velocity",
    ]:

        if normalize_name(candidate) in normalized:

            result["u"] = normalized[
                normalize_name(candidate)
            ]

            break

    # Current V

    for candidate in [
        "v",
        "vo",
        "water_v",
        "northward_sea_water_velocity",
    ]:

        if normalize_name(candidate) in normalized:

            result["v"] = normalized[
                normalize_name(candidate)
            ]

            break

    return result


# ======================================================================
# TIME EXTRACTION
# ======================================================================

def get_dataset_date(
    ds,
    time_name,
    path,
):

    # --------------------------------------------------------------
    # First: dataset time variable
    # --------------------------------------------------------------

    if time_name is not None:

        try:

            values = np.asarray(
                ds[time_name].values
            ).reshape(-1)

            parsed = pd.to_datetime(
                values,
                errors="coerce",
                utc=True,
            )

            valid = parsed[
                ~pd.isna(parsed)
            ]

            if len(valid) > 0:

                return valid[0]

        except Exception:
            pass

    # --------------------------------------------------------------
    # Second: filename date
    # --------------------------------------------------------------

    filename_date = extract_date_from_filename(
        path
    )

    if pd.notna(filename_date):

        return filename_date

    # --------------------------------------------------------------
    # IMPORTANT:
    # Unknown date remains unknown.
    # Never assume date_difference = 0.
    # --------------------------------------------------------------

    return pd.NaT


# ======================================================================
# COORDINATE EXTRACTION
# ======================================================================

def get_coordinate_values(
    ds,
    variable_name,
):

    if variable_name is None:
        return None

    try:

        values = np.asarray(
            ds[variable_name].values
        ).reshape(-1)

        values = values.astype(
            float
        )

        values = values[
            np.isfinite(values)
        ]

        if len(values) == 0:
            return None

        return values

    except Exception:

        return None


# ======================================================================
# FIND NEAREST VALID GRID INDEX
# ======================================================================

def nearest_index(
    values,
    target,
    longitude=False,
):

    if values is None or len(values) == 0:
        return None

    values = np.asarray(
        values,
        dtype=float,
    )

    if longitude:

        difference = np.abs(
            (
                (
                    values
                    -
                    target
                    +
                    180.0
                )
                % 360.0
            )
            -
            180.0
        )

    else:

        difference = np.abs(
            values - target
        )

    finite = np.isfinite(
        difference
    )

    if not finite.any():
        return None

    masked = np.where(
        finite,
        difference,
        np.inf,
    )

    return int(
        np.argmin(masked)
    )


# ======================================================================
# TIME COMPATIBILITY
# ======================================================================

def temporal_difference(
    source_date,
    target_date,
):

    if pd.isna(source_date):
        return np.nan

    if pd.isna(target_date):
        return np.nan

    try:

        return abs(
            (
                normalize_day(
                    source_date
                )
                -
                normalize_day(
                    target_date
                )
            ).total_seconds()
        ) / 86400.0

    except Exception:

        return np.nan


# ======================================================================
# CHECK TEMPORAL RULE
# ======================================================================

def valid_time_for_feature(
    feature,
    source_date,
    target_date,
):

    gap = temporal_difference(
        source_date,
        target_date,
    )

    # UNKNOWN DATE MUST NEVER MATCH
    if not np.isfinite(gap):

        return False, np.nan

    if feature in [
        "sst",
        "Kd_490",
    ]:

        return (
            gap <= DAILY_TOLERANCE_DAYS,
            gap,
        )

    if feature == "current_speed":

        return (
            gap <= CURRENT_TOLERANCE_DAYS,
            gap,
        )

    return False, gap


# ======================================================================
# OPEN LOCAL NETCDF
# ======================================================================

def search_netcdf(
    path,
    feature,
    target_date,
    target_lat,
    target_lon,
):

    try:

        ds = xr.open_dataset(
            path,
            decode_times=True,
            mask_and_scale=True,
        )

    except Exception:

        return None

    try:

        variables = classify_dataset(
            ds
        )

        lat_name = variables["lat"]
        lon_name = variables["lon"]

        if lat_name is None or lon_name is None:

            return None

        # --------------------------------------------------------------
        # Determine source date BEFORE expensive value extraction
        # --------------------------------------------------------------

        source_date = get_dataset_date(
            ds,
            variables["time"],
            path,
        )

        time_ok, date_gap = (
            valid_time_for_feature(
                feature,
                source_date,
                target_date,
            )
        )

        if not time_ok:
            return None

        # --------------------------------------------------------------
        # Feature variable
        # --------------------------------------------------------------

        if feature == "sst":

            value_name = variables["sst"]

            if value_name is None:
                return None

        elif feature == "Kd_490":

            value_name = variables["kd490"]

            if value_name is None:
                return None

        elif feature == "current_speed":

            u_name = variables["u"]
            v_name = variables["v"]

            if (
                u_name is None
                or
                v_name is None
            ):
                return None

        else:

            return None

        # --------------------------------------------------------------
        # Coordinates
        # --------------------------------------------------------------

        lat_values = get_coordinate_values(
            ds,
            lat_name,
        )

        lon_values = get_coordinate_values(
            ds,
            lon_name,
        )

        if (
            lat_values is None
            or
            lon_values is None
        ):
            return None

        # Require one-dimensional coordinate arrays.
        # Do not attempt interpolation on 2-D swath data.
        if len(ds[lat_name].dims) != 1:
            return None

        if len(ds[lon_name].dims) != 1:
            return None

        lat_dim = ds[
            lat_name
        ].dims[0]

        lon_dim = ds[
            lon_name
        ].dims[0]

        lat_index = nearest_index(
            lat_values,
            target_lat,
            longitude=False,
        )

        lon_index = nearest_index(
            lon_values,
            target_lon,
            longitude=True,
        )

        if (
            lat_index is None
            or
            lon_index is None
        ):
            return None

        source_lat = float(
            ds[lat_name].values[
                lat_index
            ]
        )

        source_lon = float(
            ds[lon_name].values[
                lon_index
            ]
        )

        distance = haversine_km(
            target_lat,
            target_lon,
            source_lat,
            source_lon,
        )

        if not np.isfinite(distance):
            return None

        if distance > MAX_DISTANCE_KM:
            return None

        # --------------------------------------------------------------
        # Value extraction
        # --------------------------------------------------------------

        if feature == "current_speed":

            u_data = ds[u_name]
            v_data = ds[v_name]

            kwargs_u = {
                lat_dim: lat_index,
                lon_dim: lon_index,
            }

            kwargs_v = {
                lat_dim: lat_index,
                lon_dim: lon_index,
            }

            # Handle time dimension if present.
            if variables["time"] is not None:

                time_dim = variables[
                    "time"
                ]

                if time_dim in u_data.dims:

                    kwargs_u[
                        time_dim
                    ] = 0

                if time_dim in v_data.dims:

                    kwargs_v[
                        time_dim
                    ] = 0

            u_value = float(
                np.asarray(
                    u_data.isel(
                        **kwargs_u
                    ).values
                ).reshape(-1)[0]
            )

            v_value = float(
                np.asarray(
                    v_data.isel(
                        **kwargs_v
                    ).values
                ).reshape(-1)[0]
            )

            if (
                not np.isfinite(u_value)
                or
                not np.isfinite(v_value)
            ):
                return None

            value = math.sqrt(
                u_value ** 2
                +
                v_value ** 2
            )

        else:

            data = ds[
                value_name
            ]

            kwargs = {
                lat_dim: lat_index,
                lon_dim: lon_index,
            }

            if variables["time"] is not None:

                time_dim = variables[
                    "time"
                ]

                if time_dim in data.dims:

                    kwargs[
                        time_dim
                    ] = 0

            raw = np.asarray(
                data.isel(
                    **kwargs
                ).values
            ).reshape(-1)

            if len(raw) == 0:
                return None

            value = safe_float(
                raw[0]
            )

        if not np.isfinite(value):
            return None

        return {
            "value": float(value),
            "source_latitude": source_lat,
            "source_longitude": source_lon,
            "distance_km": float(distance),
            "date_difference_days": float(date_gap),
            "source_date": str(
                source_date
            ),
            "source_file": str(path),
        }

    except Exception:

        return None

    finally:

        try:
            ds.close()
        except Exception:
            pass


# ======================================================================
# LOCAL CSV SEARCH
# ======================================================================

def search_csv(
    path,
    feature,
    target_date,
    target_lat,
    target_lon,
):

    try:

        df = pd.read_csv(
            path,
            low_memory=False,
        )

    except Exception:

        return None

    lat_col = find_column(
        df,
        [
            "latitude",
            "lat",
            "decimalLatitude",
            "source_latitude",
        ],
    )

    lon_col = find_column(
        df,
        [
            "longitude",
            "lon",
            "decimalLongitude",
            "source_longitude",
        ],
    )

    time_col = find_column(
        df,
        [
            "time",
            "date",
            "datetime",
            "source_date",
            "event_date",
        ],
    )

    if (
        lat_col is None
        or
        lon_col is None
        or
        time_col is None
    ):
        return None

    work = df.copy()

    work["_lat"] = pd.to_numeric(
        work[lat_col],
        errors="coerce",
    )

    work["_lon"] = pd.to_numeric(
        work[lon_col],
        errors="coerce",
    )

    work["_time"] = pd.to_datetime(
        work[time_col],
        errors="coerce",
        utc=True,
        format="mixed",
    )

    work = work[
        work["_lat"].notna()
        &
        work["_lon"].notna()
        &
        work["_time"].notna()
    ].copy()

    if work.empty:
        return None

    # --------------------------------------------------------------
    # Feature columns
    # --------------------------------------------------------------

    if feature == "sst":

        value_col = find_column(
            work,
            [
                "sst",
                "analysed_sst",
            ],
        )

        if value_col is None:
            return None

    elif feature == "Kd_490":

        value_col = find_column(
            work,
            [
                "Kd_490",
                "kd_490",
                "kd490",
            ],
        )

        if value_col is None:
            return None

    elif feature == "current_speed":

        u_col = find_column(
            work,
            [
                "u",
                "uo",
            ],
        )

        v_col = find_column(
            work,
            [
                "v",
                "vo",
            ],
        )

        if (
            u_col is None
            or
            v_col is None
        ):
            return None

    else:

        return None

    # --------------------------------------------------------------
    # Temporal filter FIRST
    # --------------------------------------------------------------

    target_day = normalize_day(
        target_date
    )

    work["_day"] = (
        work["_time"]
        .dt.normalize()
    )

    if feature in [
        "sst",
        "Kd_490",
    ]:

        work = work[
            work["_day"]
            ==
            target_day
        ].copy()

    else:

        difference = (
            (
                work["_day"]
                -
                target_day
            )
            .abs()
            .dt.total_seconds()
            /
            86400.0
        )

        work = work[
            difference
            <=
            CURRENT_TOLERANCE_DAYS
        ].copy()

    if work.empty:
        return None

    # --------------------------------------------------------------
    # Spatial filtering
    # --------------------------------------------------------------

    candidates = []

    for _, row in work.iterrows():

        distance = haversine_km(
            target_lat,
            target_lon,
            row["_lat"],
            row["_lon"],
        )

        if not np.isfinite(distance):
            continue

        if distance > MAX_DISTANCE_KM:
            continue

        date_gap = temporal_difference(
            row["_time"],
            target_date,
        )

        valid, date_gap = (
            valid_time_for_feature(
                feature,
                row["_time"],
                target_date,
            )
        )

        if not valid:
            continue

        if feature == "current_speed":

            u = safe_float(
                row[u_col]
            )

            v = safe_float(
                row[v_col]
            )

            if (
                pd.isna(u)
                or
                pd.isna(v)
            ):
                continue

            value = math.sqrt(
                u ** 2
                +
                v ** 2
            )

        else:

            value = safe_float(
                row[value_col]
            )

        if pd.isna(value):
            continue

        candidates.append(
            {
                "value": float(value),
                "source_latitude": float(
                    row["_lat"]
                ),
                "source_longitude": float(
                    row["_lon"]
                ),
                "distance_km": float(
                    distance
                ),
                "date_difference_days": float(
                    date_gap
                ),
                "source_date": str(
                    row["_time"]
                ),
                "source_file": str(
                    path
                ),
            }
        )

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: (
            item["distance_km"],
            item[
                "date_difference_days"
            ],
        )
    )

    return candidates[0]


# ======================================================================
# SEARCH ONE FEATURE
# ======================================================================

def search_feature(
    files,
    feature,
    target_date,
    target_lat,
    target_lon,
):

    prioritized = prioritize_files(
        files,
        feature,
        target_date,
    )

    inspected = 0
    matches = 0

    best = None

    target_string = normalize_day(
        target_date
    ).strftime("%Y-%m-%d")

    print(
        f"[SEARCH] feature={feature} "
        f"target_date={target_string} "
        f"lat={target_lat} "
        f"lon={target_lon}"
    )

    # --------------------------------------------------------------
    # Important:
    # We do NOT blindly open all 270 files.
    # --------------------------------------------------------------

    for path in prioritized:

        # Fast filename screening
        name = path.name.lower()

        target_compact = normalize_day(
            target_date
        ).strftime("%Y%m%d")

        filename_date = (
            extract_date_from_filename(
                path
            )
        )

        # For daily SST/Kd:
        # if filename contains an explicit date and
        # it does not equal target date, skip it.
        if feature in [
            "sst",
            "Kd_490",
        ]:

            if pd.notna(filename_date):

                if (
                    normalize_day(
                        filename_date
                    )
                    !=
                    normalize_day(
                        target_date
                    )
                ):

                    continue

        # Feature-specific fast screening

        if feature == "sst":

            if not (
                "sst" in name
                or
                "oisst" in name
            ):
                continue

        elif feature == "Kd_490":

            if not (
                "kd" in name
                or
                "490" in name
                or
                "turbid" in name
            ):
                continue

        elif feature == "current_speed":

            if not (
                "current" in name
                or
                "currents" in name
                or
                "velocity" in name
            ):
                continue

        inspected += 1

        if path.suffix.lower() in {
            ".nc",
            ".nc4",
            ".netcdf",
        }:

            result = search_netcdf(
                path,
                feature,
                target_date,
                target_lat,
                target_lon,
            )

        else:

            result = search_csv(
                path,
                feature,
                target_date,
                target_lat,
                target_lon,
            )

        if result is None:
            continue

        matches += 1

        if best is None:

            best = result

        elif (
            result["distance_km"]
            <
            best["distance_km"]
        ):

            best = result

    return (
        best,
        inspected,
        matches,
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 43.4\n"
        "LOCAL REAL ENVIRONMENTAL RECOVERY"
    )

    print(
        """
SCIENTIFIC SAFETY MODE

  Verified explicit ABSENT records only
  Existing class-0 labels preserved

  LOCAL REAL DATA ONLY
  No internet requests
  No synthetic values
  No imputation
  No interpolation
  No spatial averaging
  No distance expansion

  Maximum source-target distance:
      15.0 km

  SST:
      exact target day

  Kd_490:
      exact target day

  Current speed:
      +/- 3 days

  UNKNOWN SOURCE DATE:
      REJECTED

NO ML TRAINING IN STEP 43.4
"""
    )

    # --------------------------------------------------------------
    # STEP 1
    # --------------------------------------------------------------

    negatives = load_negatives()

    # --------------------------------------------------------------
    # STEP 2
    # --------------------------------------------------------------

    negatives = import_existing_values(
        negatives
    )

    # --------------------------------------------------------------
    # STEP 3
    # --------------------------------------------------------------

    local_files = discover_local_files()

    # --------------------------------------------------------------
    # INITIAL STATUS
    # --------------------------------------------------------------

    banner(
        "4. INITIAL NEGATIVE FEATURE STATUS"
    )

    for feature in ENVIRONMENTAL_FEATURES:

        values = pd.to_numeric(
            negatives[feature],
            errors="coerce",
        )

        print(
            f"{feature:<18}"
            f"available={values.notna().sum()} "
            f"missing={values.isna().sum()}"
        )

    # --------------------------------------------------------------
    # RECOVERY
    # --------------------------------------------------------------

    banner(
        "5. LOCAL REAL-SOURCE RECOVERY"
    )

    query_rows = []
    report_rows = []

    total_recovered = 0

    for feature in RECOVERY_FEATURES:

        print()
        print(
            f"FEATURE: {feature}"
        )
        line()

        recovered = 0
        no_match = 0

        inspected_total = 0
        match_total = 0

        distances = []
        date_gaps = []

        for index in negatives.index:

            # Existing value must be preserved.
            existing = safe_float(
                negatives.at[
                    index,
                    feature,
                ]
            )

            if pd.notna(existing):

                print(
                    f"[PRESERVED] "
                    f"negative="
                    f"{negatives.at[index, '_negative_id']} "
                    f"feature={feature} "
                    f"value={existing:.8g}"
                )

                continue

            negative_id = negatives.at[
                index,
                "_negative_id",
            ]

            target_lat = float(
                negatives.at[
                    index,
                    "_target_lat",
                ]
            )

            target_lon = float(
                negatives.at[
                    index,
                    "_target_lon",
                ]
            )

            target_date = negatives.at[
                index,
                "_target_date",
            ]

            (
                result,
                inspected,
                matches,
            ) = search_feature(
                local_files,
                feature,
                target_date,
                target_lat,
                target_lon,
            )

            inspected_total += inspected
            match_total += matches

            if result is None:

                no_match += 1

                print(
                    f"[NO MATCH] "
                    f"negative={negative_id} "
                    f"feature={feature}"
                )

                query_rows.append(
                    {
                        "negative_id":
                            negative_id,
                        "feature":
                            feature,
                        "target_date":
                            str(target_date),
                        "target_latitude":
                            target_lat,
                        "target_longitude":
                            target_lon,
                        "status":
                            "NO_LOCAL_REAL_MATCH",
                        "source_file":
                            "",
                        "source_latitude":
                            np.nan,
                        "source_longitude":
                            np.nan,
                        "source_date":
                            "",
                        "date_difference_days":
                            np.nan,
                        "distance_km":
                            np.nan,
                        "value":
                            np.nan,
                        "files_inspected":
                            inspected,
                        "files_with_candidate":
                            matches,
                    }
                )

                continue

            # ----------------------------------------------------------
            # Safety checks
            # ----------------------------------------------------------

            distance = safe_float(
                result[
                    "distance_km"
                ]
            )

            date_gap = safe_float(
                result[
                    "date_difference_days"
                ]
            )

            value = safe_float(
                result[
                    "value"
                ]
            )

            if (
                pd.isna(distance)
                or
                distance > MAX_DISTANCE_KM
            ):

                raise RuntimeError(
                    "15 km spatial rule violated."
                )

            if pd.isna(date_gap):

                raise RuntimeError(
                    "Unknown source date accepted."
                )

            if feature in [
                "sst",
                "Kd_490",
            ]:

                if date_gap != 0:

                    raise RuntimeError(
                        "Exact daily temporal rule violated."
                    )

            elif feature == "current_speed":

                if (
                    date_gap
                    >
                    CURRENT_TOLERANCE_DAYS
                ):

                    raise RuntimeError(
                        "Current temporal rule violated."
                    )

            if pd.isna(value):

                raise RuntimeError(
                    "Non-finite local source value."
                )

            # ----------------------------------------------------------
            # Store recovered real value
            # ----------------------------------------------------------

            negatives.at[
                index,
                feature,
            ] = value

            recovered += 1
            total_recovered += 1

            distances.append(
                distance
            )

            date_gaps.append(
                date_gap
            )

            print(
                f"[RECOVERED] "
                f"negative={negative_id} "
                f"feature={feature} "
                f"value={value:.8g} "
                f"source_date="
                f"{result['source_date']} "
                f"distance="
                f"{distance:.3f} km"
            )

            print(
                f"            source="
                f"{result['source_file']}"
            )

            query_rows.append(
                {
                    "negative_id":
                        negative_id,
                    "feature":
                        feature,
                    "target_date":
                        str(target_date),
                    "target_latitude":
                        target_lat,
                    "target_longitude":
                        target_lon,
                    "status":
                        "REAL_LOCAL_SOURCE_MATCH",
                    "source_file":
                        result[
                            "source_file"
                        ],
                    "source_latitude":
                        result[
                            "source_latitude"
                        ],
                    "source_longitude":
                        result[
                            "source_longitude"
                        ],
                    "source_date":
                        result[
                            "source_date"
                        ],
                    "date_difference_days":
                        date_gap,
                    "distance_km":
                        distance,
                    "value":
                        value,
                    "files_inspected":
                        inspected,
                    "files_with_candidate":
                        matches,
                }
            )

        # --------------------------------------------------------------
        # Feature summary
        # --------------------------------------------------------------

        values_after = pd.to_numeric(
            negatives[feature],
            errors="coerce",
        )

        available_after = int(
            values_after.notna().sum()
        )

        missing_after = (
            len(negatives)
            -
            available_after
        )

        print()
        print(
            f"Recovered real values : "
            f"{recovered}"
        )

        print(
            f"Available after       : "
            f"{available_after}/{len(negatives)}"
        )

        print(
            f"Missing after         : "
            f"{missing_after}"
        )

        print(
            f"No local real match   : "
            f"{no_match}"
        )

        print(
            f"Files actually opened : "
            f"{inspected_total}"
        )

        print(
            f"Files with matches    : "
            f"{match_total}"
        )

        if distances:

            print(
                f"Maximum distance      : "
                f"{max(distances):.3f} km"
            )

        if date_gaps:

            print(
                f"Maximum date gap     : "
                f"{max(date_gaps):.3f} days"
            )

        report_rows.append(
            {
                "feature":
                    feature,
                "recovered_real_values":
                    recovered,
                "available_after":
                    available_after,
                "missing_after":
                    missing_after,
                "no_local_real_match":
                    no_match,
                "files_actually_opened":
                    inspected_total,
                "files_with_candidate":
                    match_total,
                "maximum_allowed_distance_km":
                    MAX_DISTANCE_KM,
                "maximum_recovered_distance_km":
                    (
                        max(distances)
                        if distances
                        else np.nan
                    ),
                "maximum_date_difference_days":
                    (
                        max(date_gaps)
                        if date_gaps
                        else np.nan
                    ),
            }
        )

    # ==================================================================
    # FINAL SAFETY
    # ==================================================================

    banner(
        "6. FINAL SAFETY CHECKS"
    )

    # --------------------------------------------------------------
    # Label integrity
    # --------------------------------------------------------------

    label_col = find_column(
        negatives,
        [
            "sargassum_label",
            "label",
        ],
    )

    if label_col is None:

        raise RuntimeError(
            "Label column disappeared."
        )

    labels = pd.to_numeric(
        negatives[label_col],
        errors="coerce",
    )

    if not (labels == 0).all():

        raise RuntimeError(
            "Negative labels changed."
        )

    print(
        "[PASS] All verified negative labels remain 0."
    )

    # --------------------------------------------------------------
    # No infinite values
    # --------------------------------------------------------------

    for feature in ENVIRONMENTAL_FEATURES:

        values = pd.to_numeric(
            negatives[feature],
            errors="coerce",
        )

        numeric = values.to_numpy(
            dtype=float
        )

        if np.isinf(
            numeric
        ).any():

            raise RuntimeError(
                f"Infinite {feature} values found."
            )

    print(
        "[PASS] No infinite environmental values."
    )

    # ==================================================================
    # FINAL COMPLETENESS
    # ==================================================================

    banner(
        "7. FINAL NEGATIVE ENVIRONMENTAL STATUS"
    )

    complete_mask = (
        negatives[
            ENVIRONMENTAL_FEATURES
        ]
        .notna()
        .all(axis=1)
    )

    complete_count = int(
        complete_mask.sum()
    )

    for feature in ENVIRONMENTAL_FEATURES:

        values = pd.to_numeric(
            negatives[feature],
            errors="coerce",
        )

        print(
            f"{feature:<18}"
            f"available={values.notna().sum()} "
            f"missing={values.isna().sum()}"
        )

    print()

    print(
        f"Complete verified negatives: "
        f"{complete_count}/{len(negatives)}"
    )

    # ==================================================================
    # DISTANCE VALIDATION
    # ==================================================================

    banner(
        "8. REAL LOCAL SOURCE DISTANCE VALIDATION"
    )

    accepted_matches = [
        row
        for row in query_rows
        if (
            row.get("status")
            ==
            "REAL_LOCAL_SOURCE_MATCH"
            and
            pd.notna(
                row.get(
                    "distance_km"
                )
            )
        )
    ]

    if accepted_matches:

        maximum_distance = max(
            float(
                row[
                    "distance_km"
                ]
            )
            for row in accepted_matches
        )

        print(
            f"Maximum accepted distance: "
            f"{maximum_distance:.3f} km"
        )

        if (
            maximum_distance
            >
            MAX_DISTANCE_KM
        ):

            raise RuntimeError(
                "Distance rule violated."
            )

        print(
            "[PASS] All accepted local observations "
            "are within 15 km."
        )

    else:

        print(
            "[INFO] No new local source matches."
        )

    # ==================================================================
    # ML READINESS
    # ==================================================================

    banner(
        "9. ML READINESS CHECK"
    )

    complete_negative_dataset = (
        complete_count
        ==
        len(negatives)
    )

    if complete_negative_dataset:

        ml_status = (
            "READY_FOR_NEXT_STEP"
        )

        print(
            "[PASS] Both verified negatives "
            "have all environmental features."
        )

        print(
            "ML readiness: READY_FOR_NEXT_STEP"
        )

    else:

        ml_status = (
            "NEGATIVES_INCOMPLETE"
        )

        print(
            "[WARNING] Verified negatives are "
            "still environmentally incomplete."
        )

        print(
            "ML readiness: NEGATIVES_INCOMPLETE"
        )

        print(
            "No synthetic or imputed values were added."
        )

    # ==================================================================
    # SAVE DATASET
    # ==================================================================

    banner(
        "10. SAVING STEP 43.4 OUTPUT"
    )

    output_df = negatives.drop(
        columns=[
            "_target_lat",
            "_target_lon",
            "_target_date",
            "_negative_id",
        ],
        errors="ignore",
    )

    output_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print(
        f"[SAVED] {OUTPUT_FILE}"
    )

    # ==================================================================
    # SAVE REPORT
    # ==================================================================

    pd.DataFrame(
        report_rows
    ).to_csv(
        REPORT_FILE,
        index=False,
    )

    print(
        f"[SAVED] {REPORT_FILE}"
    )

    # ==================================================================
    # SAVE QUERY LOG
    # ==================================================================

    pd.DataFrame(
        query_rows
    ).to_csv(
        QUERY_LOG_FILE,
        index=False,
    )

    print(
        f"[SAVED] {QUERY_LOG_FILE}"
    )

    # ==================================================================
    # STATUS JSON
    # ==================================================================

    status = {
        "step": "43.4",
        "step_name":
            "LOCAL REAL ENVIRONMENTAL RECOVERY",

        "timestamp_utc":
            utc_now(),

        "verified_negative_records":
            int(len(negatives)),

        "real_values_recovered":
            int(total_recovered),

        "complete_negative_records":
            int(complete_count),

        "environmental_features":
            ENVIRONMENTAL_FEATURES,

        "ml_readiness":
            ml_status,

        "scientific_safety": {

            "labels_created":
                False,

            "labels_changed":
                False,

            "negative_labels_created":
                False,

            "missing_as_negative":
                False,

            "no_record_as_negative":
                False,

            "synthetic_values":
                False,

            "imputation":
                False,

            "interpolation":
                False,

            "spatial_averaging":
                False,

            "distance_expansion":
                False,

            "unknown_date_accepted":
                False,

            "ml_training":
                False,
        },

        "rules": {

            "maximum_distance_km":
                MAX_DISTANCE_KM,

            "sst_date_tolerance_days":
                DAILY_TOLERANCE_DAYS,

            "kd490_date_tolerance_days":
                DAILY_TOLERANCE_DAYS,

            "current_date_tolerance_days":
                CURRENT_TOLERANCE_DAYS,
        },

        "outputs": {

            "dataset":
                str(OUTPUT_FILE),

            "report":
                str(REPORT_FILE),

            "query_log":
                str(QUERY_LOG_FILE),

            "status":
                str(STATUS_FILE),
        },
    }

    with open(
        STATUS_FILE,
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            status,
            handle,
            indent=2,
        )

    print(
        f"[SAVED] {STATUS_FILE}"
    )

    # ==================================================================
    # FINAL
    # ==================================================================

    banner(
        "STEP 43.4 FINAL SCIENTIFIC STATUS"
    )

    print(
        f"Verified negative records : "
        f"{len(negatives)}"
    )

    print(
        f"Real values recovered     : "
        f"{total_recovered}"
    )

    print(
        f"Complete negatives        : "
        f"{complete_count}/{len(negatives)}"
    )

    print()

    print(
        "Labels changed            : NO"
    )

    print(
        "Synthetic values          : NO"
    )

    print(
        "Imputation                : NO"
    )

    print(
        "Interpolation             : NO"
    )

    print(
        "Spatial averaging         : NO"
    )

    print(
        "Distance expansion        : NO"
    )

    print(
        "Unknown dates accepted    : NO"
    )

    print(
        "ML training               : NO"
    )

    print()

    if complete_negative_dataset:

        print(
            "RESULT: BOTH VERIFIED "
            "NEGATIVES ARE COMPLETE"
        )

        print(
            "NEXT STATUS: READY FOR "
            "THE NEXT ML STEP"
        )

    else:

        print(
            "RESULT: VERIFIED NEGATIVES "
            "ARE STILL INCOMPLETE"
        )

        print(
            "NEXT STATUS: DO NOT INVENT "
            "MISSING ENVIRONMENTAL VALUES"
        )

    print()
    print("=" * 70)
    print(
        "STEP 43.4 COMPLETE"
    )
    print("=" * 70)

    return 0


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    try:

        sys.exit(
            main()
        )

    except KeyboardInterrupt:

        print(
            "\n[STOPPED] "
            "Step 43.4 interrupted."
        )

        sys.exit(1)

    except Exception as exc:

        print(
            "\n[ERROR] Step 43.4 failed:"
        )

        print(
            str(exc)
        )

        sys.exit(1)