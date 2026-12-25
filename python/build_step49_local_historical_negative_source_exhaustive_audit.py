"""
======================================================================
SARGAWATCH STEP 49
LOCAL HISTORICAL NEGATIVE SOURCE EXHAUSTIVE AUDIT
======================================================================

PURPOSE
-------
Perform a READ-ONLY exhaustive audit of all locally available
historical environmental data sources against the ALREADY VERIFIED
negative Sargassum targets.

IMPORTANT
---------
This step DOES NOT:

    - create labels
    - modify labels
    - recover environmental values
    - perform interpolation
    - perform imputation
    - perform spatial averaging
    - perform distance expansion
    - train ML
    - make predictions
    - access the internet

This step ONLY determines whether locally available environmental
sources contain spatial/date coverage that could potentially align
with the already VERIFIED negative targets.

======================================================================
SCIENTIFIC SAFETY MODE
======================================================================

1. READ-ONLY AUDIT.
2. EXISTING NEGATIVE LABELS PRESERVED.
3. NO LABELS CREATED.
4. NO POSITIVE LABELS CREATED.
5. NO NEGATIVE LABELS CREATED.
6. NO SYNTHETIC VALUES.
7. NO RANDOM VALUES.
8. NO IMPUTATION.
9. NO INTERPOLATION.
10. NO EXTRAPOLATION.
11. NO SPATIAL AVERAGING.
12. NO DISTANCE EXPANSION.
13. NO THRESHOLD LABELING.
14. NO ML TRAINING.
15. NO PREDICTION.
16. NO INTERNET ACCESS.
17. MISSING OBSERVATION != ABSENCE.
18. SOURCE COVERAGE != OBSERVATION VALUE.
19. SOURCE OBSERVATION != SARGASSUM ABSENCE.
20. CANDIDATE SOURCE RECORD != RECOVERED FEATURE.
21. EXISTING VERIFIED NEGATIVE EVIDENCE REMAINS UNCHANGED.

======================================================================
INPUT
======================================================================

Primary verified negative target file:

    processed_data/step42_3_verified_gbif_negative_labels.csv

Expected target columns:

    latitude
    longitude
    eventDate
    sargassum_label

======================================================================
OUTPUT
======================================================================

    processed_data/
        step49_local_historical_negative_source_audit.csv

        step49_local_historical_negative_source_summary.csv

        step49_local_historical_negative_source_errors.csv

        step49_negative_source_record_audit.csv

        step49_local_historical_negative_source_checkpoint.csv

======================================================================
IMPORTANT FIXES IN THIS VERSION
======================================================================

FIX 1
-----
Empty CSV files are classified as:

    EMPTY

instead of:

    ERROR

This prevents empty Step 46 / Step 47 candidate artifacts from
being incorrectly reported as scientific source failures.

FIX 2
-----
NetCDF coordinate discovery now supports:

    root-level latitude/longitude
    root-level lat/lon
    NetCDF groups
    MODIS Level-2 navigation_data group
    common geolocation variable names

FIX 3
-----
For 2-D latitude/longitude arrays, latitude and longitude are treated
as PAIRED geolocation fields.

This avoids the unsafe situation where:

    target latitude exists somewhere
    AND
    target longitude exists somewhere

but they do not belong to the same geographic pixel.

FIX 4
-----
If a NetCDF file has no usable time coordinate, a date encoded in the
filename is used ONLY as source-date metadata.

The filename date does NOT itself create a recovered environmental
observation.

FIX 5
-----
Individual source failures do not stop the complete audit.

======================================================================
"""

from __future__ import annotations

import sys
import re
import traceback
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ======================================================================
# CONFIGURATION
# ======================================================================

SCRIPT_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = SCRIPT_DIR / "processed_data"
DATASETS_DIR = SCRIPT_DIR / "datasets"

NEGATIVE_INPUT = (
    PROCESSED_DIR /
    "step42_3_verified_gbif_negative_labels.csv"
)

OUTPUT_AUDIT = (
    PROCESSED_DIR /
    "step49_local_historical_negative_source_audit.csv"
)

OUTPUT_SUMMARY = (
    PROCESSED_DIR /
    "step49_local_historical_negative_source_summary.csv"
)

OUTPUT_ERRORS = (
    PROCESSED_DIR /
    "step49_local_historical_negative_source_errors.csv"
)

OUTPUT_RECORD_AUDIT = (
    PROCESSED_DIR /
    "step49_negative_source_record_audit.csv"
)

CHECKPOINT = (
    PROCESSED_DIR /
    "step49_local_historical_negative_source_checkpoint.csv"
)


# ======================================================================
# SCIENTIFIC AUDIT SETTINGS
# ======================================================================

# Floating-point protection only.
#
# This does NOT expand spatial coverage.
COORD_EPSILON = 1e-6


# Maximum coordinate values inspected from one variable.
MAX_COORD_VALUES_TO_INSPECT = 2_000_000


# Maximum detailed target/source records retained for one source.
MAX_RECORD_AUDIT_PER_SOURCE = 100_000


SUPPORTED_EXTENSIONS = {
    ".csv",
    ".nc",
    ".nc4",
    ".cdf",
}


# ======================================================================
# OPTIONAL NETCDF IMPORT
# ======================================================================

try:
    import xarray as xr

    XR_AVAILABLE = True

except Exception:
    xr = None
    XR_AVAILABLE = False


# Optional netCDF4 support for group discovery.
try:
    import netCDF4

    NETCDF4_AVAILABLE = True

except Exception:
    netCDF4 = None
    NETCDF4_AVAILABLE = False


# ======================================================================
# CONSOLE HELPERS
# ======================================================================

def print_header(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def safe_print(text: str = "") -> None:
    try:
        print(text)
    except Exception:
        pass


# ======================================================================
# NORMALIZATION
# ======================================================================

def normalize_column_name(name) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace(" ", "")
        .replace("-", "")
        .replace("_", "")
        .replace(".", "")
    )


def normalized_name(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace("_", "")
        .replace("-", "")
        .replace(".", "")
        .replace(" ", "")
    )


# ======================================================================
# COLUMN IDENTIFICATION
# ======================================================================

def find_column(
    df: pd.DataFrame,
    candidates: list[str],
) -> str | None:

    normalized = {
        normalize_column_name(col): col
        for col in df.columns
    }

    # Exact normalized match.
    for candidate in candidates:

        key = normalize_column_name(candidate)

        if key in normalized:
            return normalized[key]

    # Partial match.
    for candidate in candidates:

        key = normalize_column_name(candidate)

        for norm_col, original in normalized.items():

            if key in norm_col or norm_col in key:
                return original

    return None


def identify_target_columns(
    df: pd.DataFrame,
) -> dict:

    latitude_col = find_column(
        df,
        [
            "latitude",
            "lat",
            "decimalLatitude",
            "decimal_latitude",
        ],
    )

    longitude_col = find_column(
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
            "eventDate",
            "event_date",
            "eventdate",
            "observation_date",
            "observationdate",
            "date",
            "datetime",
            "observation_datetime",
        ],
    )

    label_col = find_column(
        df,
        [
            "sargassum_label",
            "label",
            "class",
            "target",
        ],
    )

    return {
        "latitude": latitude_col,
        "longitude": longitude_col,
        "date": date_col,
        "label": label_col,
    }


# ======================================================================
# DATE HANDLING
# ======================================================================

def parse_target_date(value):

    if value is None:
        return pd.NaT

    try:
        if pd.isna(value):
            return pd.NaT
    except Exception:
        pass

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


def parse_date_from_filename(path: Path):

    """
    Attempts to extract a real calendar date from the filename.

    Examples:

        AQUA_MODIS.20260810T090501.L2.OC.NRT.nc

        oisst-avhrr-v02r01.20160223.nc

        AQUA_MODIS.20020704_20250228.L3m.CU.CHL.chlor_a.9km.nc

    IMPORTANT
    ---------
    This is ONLY source-date metadata.

    It does NOT create an environmental observation.
    """

    name = path.name

    # --------------------------------------------------------------
    # First preference: YYYYMMDD
    # --------------------------------------------------------------

    matches = re.findall(
        r"(?:19|20)\d{2}[01]\d[0-3]\d",
        name,
    )

    for item in matches:

        try:

            return pd.Timestamp(
                datetime.strptime(
                    item,
                    "%Y%m%d",
                )
            ).tz_localize("UTC")

        except Exception:
            continue

    return pd.NaT


# ======================================================================
# VERIFIED NEGATIVE TARGET LOADING
# ======================================================================

def load_verified_negative_targets():

    print_header(
        "LOADING VERIFIED NEGATIVE TARGETS"
    )

    if not NEGATIVE_INPUT.exists():

        raise FileNotFoundError(
            "Verified negative target file not found:\n"
            f"{NEGATIVE_INPUT}"
        )

    df = pd.read_csv(
        NEGATIVE_INPUT,
        low_memory=False,
    )

    print(
        f"\nInput rows: {len(df)}"
    )

    print("\nColumns:")

    for col in df.columns:
        print(f"  {col}")

    columns = identify_target_columns(df)

    print()
    print("TARGET COLUMNS")
    print("-" * 70)

    print(
        f"  Latitude : {columns['latitude']}"
    )

    print(
        f"  Longitude: {columns['longitude']}"
    )

    print(
        f"  Date     : {columns['date']}"
    )

    print(
        f"  Label    : {columns['label']}"
    )

    # --------------------------------------------------------------
    # Required columns
    # --------------------------------------------------------------

    if columns["latitude"] is None:

        raise ValueError(
            "Could not identify target latitude column."
        )

    if columns["longitude"] is None:

        raise ValueError(
            "Could not identify target longitude column."
        )

    if columns["date"] is None:

        raise ValueError(
            "Could not identify target observation date column."
        )

    if columns["label"] is None:

        raise ValueError(
            "Could not identify target label column."
        )

    # --------------------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------------------

    df["_step49_latitude"] = pd.to_numeric(
        df[columns["latitude"]],
        errors="coerce",
    )

    df["_step49_longitude"] = pd.to_numeric(
        df[columns["longitude"]],
        errors="coerce",
    )

    df["_step49_date"] = df[
        columns["date"]
    ].apply(
        parse_target_date
    )

    df["_step49_label"] = pd.to_numeric(
        df[columns["label"]],
        errors="coerce",
    )

    # --------------------------------------------------------------
    # Existing labels
    # --------------------------------------------------------------

    print(
        "\nExisting label values:"
    )

    values = sorted(
        df["_step49_label"]
        .dropna()
        .unique()
        .tolist()
    )

    for value in values:
        print(
            f"  {value:g}"
        )

    # --------------------------------------------------------------
    # STRICT NEGATIVE CHECK
    # --------------------------------------------------------------

    nonzero = df[
        df["_step49_label"].notna()
        &
        (df["_step49_label"] != 0)
    ]

    if len(nonzero) > 0:

        raise ValueError(
            "Input contains labels other than 0. "
            "Step 49 refuses to audit a mixed-label target file."
        )

    # --------------------------------------------------------------
    # Coordinate validation
    # --------------------------------------------------------------

    invalid_coordinates = df[
        df["_step49_latitude"].isna()
        |
        df["_step49_longitude"].isna()
    ]

    if len(invalid_coordinates) > 0:

        raise ValueError(
            f"{len(invalid_coordinates)} target rows have invalid "
            "coordinates."
        )

    # --------------------------------------------------------------
    # Date validation
    # --------------------------------------------------------------

    invalid_dates = df[
        df["_step49_date"].isna()
    ]

    if len(invalid_dates) > 0:

        raise ValueError(
            f"{len(invalid_dates)} target rows have invalid "
            "eventDate values."
        )

    print(
        f"\nVerified negative targets: {len(df)}"
    )

    return df, columns


# ======================================================================
# LOCAL SOURCE DISCOVERY
# ======================================================================

def discover_local_sources():

    print_header(
        "DISCOVERING LOCAL HISTORICAL ENVIRONMENTAL SOURCES"
    )

    sources = []

    search_roots = [
        DATASETS_DIR,
        PROCESSED_DIR,
    ]

    for root in search_roots:

        if not root.exists():
            continue

        for path in root.rglob("*"):

            if not path.is_file():
                continue

            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue

            lower_name = path.name.lower()

            # Never audit Step 49 outputs.
            if lower_name.startswith(
                "step49_"
            ):
                continue

            sources.append(
                path
            )

    sources = sorted(
        set(
            p.resolve()
            for p in sources
        ),
        key=lambda x: str(x).lower(),
    )

    print(
        f"\nLocal candidate files discovered: {len(sources)}"
    )

    for path in sources:

        try:
            relative = path.relative_to(
                SCRIPT_DIR
            )

        except Exception:

            relative = path

        print(
            f"  {relative}"
        )

    return sources


# ======================================================================
# SOURCE TYPE
# ======================================================================

def source_type(path: Path) -> str:

    suffix = path.suffix.lower()

    if suffix == ".csv":
        return "CSV"

    if suffix in {
        ".nc",
        ".nc4",
        ".cdf",
    }:
        return "NETCDF"

    return "OTHER"


# ======================================================================
# EMPTY FILE DETECTION
# ======================================================================

def file_is_empty(path: Path) -> bool:

    try:

        if path.stat().st_size == 0:
            return True

    except Exception:
        pass

    return False


# ======================================================================
# NUMERIC ARRAY UTILITIES
# ======================================================================

def flatten_numeric_values(
    values,
):

    try:

        arr = np.asarray(
            values
        )

    except Exception:

        return np.array(
            [],
            dtype=float,
        )

    if arr.size == 0:

        return np.array(
            [],
            dtype=float,
        )

    if arr.size > MAX_COORD_VALUES_TO_INSPECT:

        try:

            flat = arr.reshape(-1)

            indices = np.linspace(
                0,
                flat.size - 1,
                MAX_COORD_VALUES_TO_INSPECT,
                dtype=np.int64,
            )

            arr = flat[
                indices
            ]

        except Exception:

            return np.array(
                [],
                dtype=float,
            )

    try:

        return pd.to_numeric(
            pd.Series(
                arr.reshape(-1)
            ),
            errors="coerce",
        ).dropna().to_numpy(
            dtype=float
        )

    except Exception:

        return np.array(
            [],
            dtype=float,
        )


def coordinate_range(values):

    numeric = flatten_numeric_values(
        values
    )

    if numeric.size == 0:

        return np.nan, np.nan

    return (
        float(np.nanmin(numeric)),
        float(np.nanmax(numeric)),
    )


# ======================================================================
# COORDINATE MATCHING
# ======================================================================

def exact_coordinate_present(
    values,
    target_value: float,
) -> bool:

    numeric = flatten_numeric_values(
        values
    )

    if numeric.size == 0:
        return False

    try:

        return bool(
            np.any(
                np.isclose(
                    numeric,
                    target_value,
                    rtol=0.0,
                    atol=COORD_EPSILON,
                )
            )
        )

    except Exception:

        return False


def exact_paired_coordinate_present(
    lat_values,
    lon_values,
    target_lat,
    target_lon,
) -> bool:

    """
    Checks whether latitude and longitude occur as a PAIR.

    This is important for 2-D satellite geolocation arrays.

    It does NOT perform interpolation.
    It does NOT search neighboring cells.
    It does NOT expand distance.
    """

    try:

        lat_arr = np.asarray(
            lat_values
        )

        lon_arr = np.asarray(
            lon_values
        )

    except Exception:

        return False

    if lat_arr.size == 0:
        return False

    if lon_arr.size == 0:
        return False

    if lat_arr.shape != lon_arr.shape:

        return False

    try:

        lat_flat = pd.to_numeric(
            pd.Series(
                lat_arr.reshape(-1)
            ),
            errors="coerce",
        ).to_numpy()

        lon_flat = pd.to_numeric(
            pd.Series(
                lon_arr.reshape(-1)
            ),
            errors="coerce",
        ).to_numpy()

        valid = (
            pd.notna(lat_flat)
            &
            pd.notna(lon_flat)
        )

        if not np.any(valid):
            return False

        lat_flat = lat_flat[
            valid
        ].astype(float)

        lon_flat = lon_flat[
            valid
        ].astype(float)

        match = (
            np.isclose(
                lat_flat,
                target_lat,
                rtol=0.0,
                atol=COORD_EPSILON,
            )
            &
            np.isclose(
                lon_flat,
                target_lon,
                rtol=0.0,
                atol=COORD_EPSILON,
            )
        )

        return bool(
            np.any(match)
        )

    except Exception:

        return False


# ======================================================================
# NETCDF VARIABLE NAME SETS
# ======================================================================

LAT_NAMES = {
    "lat",
    "latitude",
    "nav_lat",
    "ylat",
    "geolat",
    "geolatitude",
    "latitude1",
    "latitudes",
}

LON_NAMES = {
    "lon",
    "longitude",
    "nav_lon",
    "xlon",
    "geolon",
    "geolongitude",
    "longitude1",
    "longitudes",
}

TIME_NAMES = {
    "time",
    "date",
    "datetime",
    "observationtime",
    "observationdate",
    "starttime",
    "timeutc",
}


# ======================================================================
# NETCDF COORDINATE NAME IDENTIFICATION
# ======================================================================

def identify_netcdf_coordinate_name(
    names,
    candidates,
):

    normalized_candidates = {
        normalized_name(x)
        for x in candidates
    }

    # Exact match.
    for name in names:

        norm = normalized_name(
            name
        )

        if norm in normalized_candidates:

            return name

    # Partial match.
    for name in names:

        norm = normalized_name(
            name
        )

        for candidate in normalized_candidates:

            if (
                candidate in norm
                or
                norm in candidate
            ):

                return name

    return None


# ======================================================================
# NETCDF GROUP DISCOVERY
# ======================================================================

def discover_netcdf_groups(
    path: Path,
):

    """
    Discover NetCDF groups.

    MODIS Level-2 files frequently organize geolocation inside
    NetCDF groups rather than exposing latitude/longitude directly
    at the root dataset.

    This function is READ-ONLY.
    """

    groups = [
        ""
    ]

    if not NETCDF4_AVAILABLE:

        return groups

    root = None

    try:

        root = netCDF4.Dataset(
            str(path),
            mode="r",
        )

        def visit(group, prefix=""):

            for name in group.groups:

                if prefix:

                    full_name = (
                        prefix
                        + "/"
                        + name
                    )

                else:

                    full_name = name

                groups.append(
                    full_name
                )

                visit(
                    group.groups[name],
                    full_name,
                )

        visit(
            root
        )

    except Exception:

        pass

    finally:

        if root is not None:

            try:
                root.close()
            except Exception:
                pass

    # Remove duplicates while preserving order.
    return list(
        dict.fromkeys(
            groups
        )
    )


# ======================================================================
# NETCDF TIME EXTRACTION
# ======================================================================

def extract_netcdf_time_values(
    ds,
    time_name,
):

    if time_name is None:
        return []

    try:

        values = ds[
            time_name
        ].values

    except Exception:

        return []

    if values is None:
        return []

    # --------------------------------------------------------------
    # Normal datetime handling
    # --------------------------------------------------------------

    try:

        parsed = pd.to_datetime(
            np.asarray(
                values
            ).reshape(-1),
            errors="coerce",
            utc=True,
        )

        valid = parsed[
            ~pd.isna(parsed)
        ]

        if len(valid) > 0:

            return [
                pd.Timestamp(
                    x
                ).normalize()
                for x in valid
            ]

    except Exception:

        pass

    # --------------------------------------------------------------
    # CF time decoding
    # --------------------------------------------------------------

    try:

        units = ds[
            time_name
        ].attrs.get(
            "units",
            "",
        )

        calendar = ds[
            time_name
        ].attrs.get(
            "calendar",
            "standard",
        )

        if (
            units
            and XR_AVAILABLE
        ):

            decoded = (
                xr.coding.times.decode_cf_datetime(
                    values,
                    units=units,
                    calendar=calendar,
                )
            )

            parsed = pd.to_datetime(
                np.asarray(
                    decoded
                ).reshape(-1),
                errors="coerce",
                utc=True,
            )

            valid = parsed[
                ~pd.isna(parsed)
            ]

            return [
                pd.Timestamp(
                    x
                ).normalize()
                for x in valid
            ]

    except Exception:

        pass

    return []


# ======================================================================
# BASE NETCDF RESULT
# ======================================================================

def make_netcdf_result(
    path,
    target_count,
):

    return {
        "source_file": str(path),
        "source_type": "NETCDF",
        "status": "UNKNOWN",
        "error": "",
        "latitude_variable": "",
        "longitude_variable": "",
        "time_variable": "",
        "netcdf_group": "",
        "source_lat_min": np.nan,
        "source_lat_max": np.nan,
        "source_lon_min": np.nan,
        "source_lon_max": np.nan,
        "source_date_min": "",
        "source_date_max": "",
        "source_time_count": 0,
        "target_count": target_count,
        "spatial_bbox_target_count": 0,
        "exact_coordinate_target_count": 0,
        "exact_date_target_count": 0,
        "exact_spatial_and_date_target_count": 0,
        "candidate_records": 0,
    }


# ======================================================================
# NETCDF TARGET RECORD
# ======================================================================

def build_netcdf_record(
    target_index,
    target_lat,
    target_lon,
    target_date,
    path,
    lat_name,
    lon_name,
    time_name,
    group_name,
    lat_min,
    lat_max,
    lon_min,
    lon_max,
    source_date_min,
    source_date_max,
    bbox_match,
    exact_lat,
    exact_lon,
    exact_spatial,
    exact_date,
    exact_spatial_date,
    candidate_type,
):

    return {
        "target_row_index": int(
            target_index
        ),
        "target_latitude": target_lat,
        "target_longitude": target_lon,
        "target_event_date": str(
            target_date
        ),
        "existing_negative_label": 0,
        "source_file": str(path),
        "source_type": "NETCDF",
        "latitude_variable": lat_name or "",
        "longitude_variable": lon_name or "",
        "time_variable": time_name or "",
        "netcdf_group": group_name or "",
        "source_lat_min": lat_min,
        "source_lat_max": lat_max,
        "source_lon_min": lon_min,
        "source_lon_max": lon_max,
        "source_date_min": source_date_min,
        "source_date_max": source_date_max,
        "bbox_spatial_coverage": bbox_match,
        "exact_latitude_coordinate": exact_lat,
        "exact_longitude_coordinate": exact_lon,
        "exact_spatial_coverage": exact_spatial,
        "exact_date_coverage": exact_date,
        "exact_spatial_and_date_coverage":
            exact_spatial_date,
        "candidate_type": candidate_type,
        "scientific_interpretation":
            "AUDIT_ONLY_NOT_RECOVERY",
    }


# ======================================================================
# NETCDF AUDIT
# ======================================================================

def audit_netcdf_source(
    path: Path,
    targets: pd.DataFrame,
):

    result = make_netcdf_result(
        path,
        len(targets),
    )

    records = []

    if not XR_AVAILABLE:

        result["status"] = "ERROR"

        result["error"] = (
            "xarray is not installed; "
            "NetCDF source could not be audited."
        )

        return result, records

    ds_objects = []

    try:

        # ----------------------------------------------------------
        # Discover groups.
        # ----------------------------------------------------------

        groups = discover_netcdf_groups(
            path
        )

        # ----------------------------------------------------------
        # Root dataset + discovered groups.
        # ----------------------------------------------------------

        for group_name in groups:

            try:

                if group_name:

                    ds = xr.open_dataset(
                        path,
                        group=group_name,
                        decode_times=False,
                        mask_and_scale=False,
                        cache=False,
                    )

                else:

                    ds = xr.open_dataset(
                        path,
                        decode_times=False,
                        mask_and_scale=False,
                        cache=False,
                    )

                ds_objects.append(
                    (
                        group_name,
                        ds,
                    )
                )

            except Exception:

                continue

        if not ds_objects:

            result["status"] = "ERROR"

            result["error"] = (
                "Could not open NetCDF root dataset "
                "or any discovered NetCDF group."
            )

            return result, records

        # ----------------------------------------------------------
        # Find geolocation dataset.
        # ----------------------------------------------------------

        selected = None

        for group_name, ds in ds_objects:

            names = list(
                ds.variables.keys()
            )

            lat_name = (
                identify_netcdf_coordinate_name(
                    names,
                    LAT_NAMES,
                )
            )

            lon_name = (
                identify_netcdf_coordinate_name(
                    names,
                    LON_NAMES,
                )
            )

            if (
                lat_name is not None
                and
                lon_name is not None
            ):

                selected = (
                    group_name,
                    ds,
                    lat_name,
                    lon_name,
                )

                # Prefer navigation/geolocation groups.
                lower_group = (
                    group_name.lower()
                )

                if (
                    "navigation" in lower_group
                    or
                    "geolocation" in lower_group
                    or
                    "navigation_data" in lower_group
                ):

                    break

        # ----------------------------------------------------------
        # If root/group names were not recognized, inspect variable
        # attributes for standard_name / long_name.
        # ----------------------------------------------------------

        if selected is None:

            for group_name, ds in ds_objects:

                for variable_name in ds.variables:

                    variable = ds[
                        variable_name
                    ]

                    attrs_text = " ".join(
                        [
                            str(
                                variable.attrs.get(
                                    "standard_name",
                                    "",
                                )
                            ),
                            str(
                                variable.attrs.get(
                                    "long_name",
                                    "",
                                )
                            ),
                            str(
                                variable.attrs.get(
                                    "description",
                                    "",
                                )
                            ),
                        ]
                    ).lower()

                    if (
                        "latitude" in attrs_text
                        or
                        "longitude" in attrs_text
                    ):

                        candidate_lat = None
                        candidate_lon = None

                        for other_name in ds.variables:

                            other = ds[
                                other_name
                            ]

                            other_attrs = " ".join(
                                [
                                    str(
                                        other.attrs.get(
                                            "standard_name",
                                            "",
                                        )
                                    ),
                                    str(
                                        other.attrs.get(
                                            "long_name",
                                            "",
                                        )
                                    ),
                                    str(
                                        other.attrs.get(
                                            "description",
                                            "",
                                        )
                                    ),
                                ]
                            ).lower()

                            name_norm = normalized_name(
                                other_name
                            )

                            if (
                                "latitude" in other_attrs
                                or
                                name_norm in LAT_NAMES
                            ):

                                candidate_lat = (
                                    other_name
                                )

                            if (
                                "longitude" in other_attrs
                                or
                                name_norm in LON_NAMES
                            ):

                                candidate_lon = (
                                    other_name
                                )

                        if (
                            candidate_lat is not None
                            and
                            candidate_lon is not None
                        ):

                            selected = (
                                group_name,
                                ds,
                                candidate_lat,
                                candidate_lon,
                            )

                            break

                if selected is not None:
                    break

        # ----------------------------------------------------------
        # No coordinates.
        # ----------------------------------------------------------

        if selected is None:

            result["status"] = (
                "NO_COORDINATES"
            )

            result["error"] = (
                "No recognizable latitude/longitude variables "
                "were found in the NetCDF root or discovered groups."
            )

            return result, records

        (
            selected_group,
            selected_ds,
            lat_name,
            lon_name,
        ) = selected

        result[
            "latitude_variable"
        ] = lat_name or ""

        result[
            "longitude_variable"
        ] = lon_name or ""

        result[
            "netcdf_group"
        ] = selected_group or ""

        # ----------------------------------------------------------
        # Read coordinate arrays.
        # ----------------------------------------------------------

        try:

            lat_values = (
                selected_ds[
                    lat_name
                ].values
            )

            lon_values = (
                selected_ds[
                    lon_name
                ].values
            )

        except Exception as exc:

            result["status"] = "ERROR"

            result["error"] = (
                "Could not read latitude/longitude arrays: "
                f"{type(exc).__name__}: {exc}"
            )

            return result, records

        # ----------------------------------------------------------
        # Coordinate ranges.
        # ----------------------------------------------------------

        lat_min, lat_max = coordinate_range(
            lat_values
        )

        lon_min, lon_max = coordinate_range(
            lon_values
        )

        result[
            "source_lat_min"
        ] = lat_min

        result[
            "source_lat_max"
        ] = lat_max

        result[
            "source_lon_min"
        ] = lon_min

        result[
            "source_lon_max"
        ] = lon_max

        # ----------------------------------------------------------
        # Time variable.
        # ----------------------------------------------------------

        all_source_dates = []

        # Search selected group first.
        selected_names = list(
            selected_ds.variables.keys()
        )

        time_name = (
            identify_netcdf_coordinate_name(
                selected_names,
                TIME_NAMES,
            )
        )

        if time_name is not None:

            result[
                "time_variable"
            ] = time_name

            all_source_dates.extend(
                extract_netcdf_time_values(
                    selected_ds,
                    time_name,
                )
            )

        # Search root/group datasets if no time found.
        if not all_source_dates:

            for group_name, ds in ds_objects:

                names = list(
                    ds.variables.keys()
                )

                candidate_time = (
                    identify_netcdf_coordinate_name(
                        names,
                        TIME_NAMES,
                    )
                )

                if candidate_time is None:
                    continue

                values = (
                    extract_netcdf_time_values(
                        ds,
                        candidate_time,
                    )
                )

                if values:

                    result[
                        "time_variable"
                    ] = (
                        f"{group_name}/"
                        f"{candidate_time}"
                        if group_name
                        else candidate_time
                    )

                    all_source_dates.extend(
                        values
                    )

                    break

        # ----------------------------------------------------------
        # Filename date fallback.
        # ----------------------------------------------------------

        if not all_source_dates:

            filename_date = (
                parse_date_from_filename(
                    path
                )
            )

            if not pd.isna(
                filename_date
            ):

                all_source_dates = [
                    pd.Timestamp(
                        filename_date
                    ).normalize()
                ]

        unique_dates = sorted(
            set(
                all_source_dates
            )
        )

        result[
            "source_time_count"
        ] = len(
            unique_dates
        )

        if unique_dates:

            result[
                "source_date_min"
            ] = unique_dates[
                0
            ].strftime(
                "%Y-%m-%d"
            )

            result[
                "source_date_max"
            ] = unique_dates[
                -1
            ].strftime(
                "%Y-%m-%d"
            )

        source_date_set = {
            pd.Timestamp(
                x
            ).date()
            for x in unique_dates
        }

        # ----------------------------------------------------------
        # Determine whether coordinates are paired.
        # ----------------------------------------------------------

        coordinates_are_paired = (
            np.asarray(
                lat_values
            ).shape
            ==
            np.asarray(
                lon_values
            ).shape
        )

        # ----------------------------------------------------------
        # Target-level audit.
        # ----------------------------------------------------------

        for target_index, target in targets.iterrows():

            target_lat = float(
                target[
                    "_step49_latitude"
                ]
            )

            target_lon = float(
                target[
                    "_step49_longitude"
                ]
            )

            target_date = pd.Timestamp(
                target[
                    "_step49_date"
                ]
            ).date()

            # ------------------------------------------------------
            # Bounding box.
            # ------------------------------------------------------

            bbox_match = False

            if (
                not pd.isna(lat_min)
                and
                not pd.isna(lat_max)
                and
                not pd.isna(lon_min)
                and
                not pd.isna(lon_max)
            ):

                bbox_match = (
                    target_lat >= lat_min
                    and
                    target_lat <= lat_max
                    and
                    target_lon >= lon_min
                    and
                    target_lon <= lon_max
                )

            # ------------------------------------------------------
            # Individual coordinate presence.
            # ------------------------------------------------------

            exact_lat = (
                exact_coordinate_present(
                    lat_values,
                    target_lat,
                )
            )

            exact_lon = (
                exact_coordinate_present(
                    lon_values,
                    target_lon,
                )
            )

            # ------------------------------------------------------
            # IMPORTANT:
            # If coordinates are paired, exact spatial coverage
            # requires the target pair to actually occur together.
            # ------------------------------------------------------

            if coordinates_are_paired:

                exact_spatial = (
                    exact_paired_coordinate_present(
                        lat_values,
                        lon_values,
                        target_lat,
                        target_lon,
                    )
                )

            else:

                exact_spatial = (
                    exact_lat
                    and
                    exact_lon
                )

            # ------------------------------------------------------
            # Exact date.
            # ------------------------------------------------------

            exact_date = (
                target_date
                in
                source_date_set
            )

            exact_spatial_date = (
                exact_spatial
                and
                exact_date
            )

            if bbox_match:

                result[
                    "spatial_bbox_target_count"
                ] += 1

            if exact_spatial:

                result[
                    "exact_coordinate_target_count"
                ] += 1

            if exact_date:

                result[
                    "exact_date_target_count"
                ] += 1

            if exact_spatial_date:

                result[
                    "exact_spatial_and_date_target_count"
                ] += 1

            # ------------------------------------------------------
            # Candidate classification.
            # ------------------------------------------------------

            candidate_type = (
                "NO_MATCH"
            )

            if exact_spatial_date:

                candidate_type = (
                    "EXACT_SPATIAL_AND_DATE_COVERAGE"
                )

            elif exact_spatial:

                candidate_type = (
                    "EXACT_SPATIAL_ONLY"
                )

            elif (
                bbox_match
                and
                exact_date
            ):

                candidate_type = (
                    "BBOX_AND_DATE_COVERAGE"
                )

            elif bbox_match:

                candidate_type = (
                    "BBOX_ONLY"
                )

            elif exact_date:

                candidate_type = (
                    "DATE_ONLY"
                )

            records.append(
                build_netcdf_record(
                    target_index,
                    target_lat,
                    target_lon,
                    target_date,
                    path,
                    lat_name,
                    lon_name,
                    result[
                        "time_variable"
                    ],
                    selected_group,
                    lat_min,
                    lat_max,
                    lon_min,
                    lon_max,
                    result[
                        "source_date_min"
                    ],
                    result[
                        "source_date_max"
                    ],
                    bbox_match,
                    exact_lat,
                    exact_lon,
                    exact_spatial,
                    exact_date,
                    exact_spatial_date,
                    candidate_type,
                )
            )

        result[
            "candidate_records"
        ] = sum(
            1
            for row in records
            if row[
                "candidate_type"
            ]
            != "NO_MATCH"
        )

        result["status"] = (
            "AUDITED"
        )

    except Exception as exc:

        result["status"] = (
            "ERROR"
        )

        result["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

    finally:

        for group_name, ds in ds_objects:

            try:
                ds.close()
            except Exception:
                pass

    return result, records


# ======================================================================
# BASE CSV RESULT
# ======================================================================

def make_csv_result(
    path,
    target_count,
):

    return {
        "source_file": str(path),
        "source_type": "CSV",
        "status": "UNKNOWN",
        "error": "",
        "latitude_variable": "",
        "longitude_variable": "",
        "time_variable": "",
        "netcdf_group": "",
        "source_lat_min": np.nan,
        "source_lat_max": np.nan,
        "source_lon_min": np.nan,
        "source_lon_max": np.nan,
        "source_date_min": "",
        "source_date_max": "",
        "source_time_count": 0,
        "target_count": target_count,
        "spatial_bbox_target_count": 0,
        "exact_coordinate_target_count": 0,
        "exact_date_target_count": 0,
        "exact_spatial_and_date_target_count": 0,
        "candidate_records": 0,
    }


# ======================================================================
# CSV AUDIT
# ======================================================================

def audit_csv_source(
    path: Path,
    targets: pd.DataFrame,
):

    result = make_csv_result(
        path,
        len(targets),
    )

    records = []

    try:

        # ----------------------------------------------------------
        # IMPORTANT FIX:
        # Empty CSV is NOT an error.
        # ----------------------------------------------------------

        if file_is_empty(path):

            result["status"] = (
                "EMPTY"
            )

            result["error"] = (
                "CSV file is empty and contains no rows or columns. "
                "This is an empty artifact, not a scientific "
                "source-data failure."
            )

            return result, records

        # ----------------------------------------------------------
        # Read CSV.
        # ----------------------------------------------------------

        try:

            df = pd.read_csv(
                path,
                low_memory=False,
            )

        except pd.errors.EmptyDataError:

            result["status"] = (
                "EMPTY"
            )

            result["error"] = (
                "CSV file is empty and contains no rows or columns. "
                "This is an empty artifact, not a scientific "
                "source-data failure."
            )

            return result, records

        # ----------------------------------------------------------
        # Empty dataframe.
        # ----------------------------------------------------------

        if df.empty:

            result["status"] = (
                "EMPTY"
            )

            result["error"] = (
                "CSV contains headers but no data rows."
            )

            return result, records

        # ----------------------------------------------------------
        # Coordinates.
        # ----------------------------------------------------------

        lat_name = find_column(
            df,
            [
                "latitude",
                "lat",
                "decimalLatitude",
            ],
        )

        lon_name = find_column(
            df,
            [
                "longitude",
                "lon",
                "lng",
                "decimalLongitude",
            ],
        )

        date_name = find_column(
            df,
            [
                "eventDate",
                "event_date",
                "date",
                "datetime",
                "time",
                "observation_date",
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
        ] = date_name or ""

        if (
            lat_name is None
            or
            lon_name is None
        ):

            result["status"] = (
                "NO_COORDINATES"
            )

            result["error"] = (
                "CSV contains no recognizable latitude/longitude "
                "columns."
            )

            return result, records

        # ----------------------------------------------------------
        # Numeric coordinates.
        # ----------------------------------------------------------

        lat_values = pd.to_numeric(
            df[
                lat_name
            ],
            errors="coerce",
        )

        lon_values = pd.to_numeric(
            df[
                lon_name
            ],
            errors="coerce",
        )

        valid = (
            lat_values.notna()
            &
            lon_values.notna()
        )

        if not valid.any():

            result["status"] = (
                "NO_VALID_COORDINATES"
            )

            result["error"] = (
                "Latitude/longitude columns exist but contain "
                "no valid numeric coordinates."
            )

            return result, records

        lat_values_valid = (
            lat_values[
                valid
            ]
        )

        lon_values_valid = (
            lon_values[
                valid
            ]
        )

        result[
            "source_lat_min"
        ] = float(
            lat_values_valid.min()
        )

        result[
            "source_lat_max"
        ] = float(
            lat_values_valid.max()
        )

        result[
            "source_lon_min"
        ] = float(
            lon_values_valid.min()
        )

        result[
            "source_lon_max"
        ] = float(
            lon_values_valid.max()
        )

        # ----------------------------------------------------------
        # Dates.
        # ----------------------------------------------------------

        source_dates = set()

        if date_name is not None:

            parsed_dates = pd.to_datetime(
                df[
                    date_name
                ],
                errors="coerce",
                utc=True,
            )

            valid_dates = parsed_dates[
                parsed_dates.notna()
            ]

            for value in valid_dates:

                try:

                    source_dates.add(
                        pd.Timestamp(
                            value
                        ).date()
                    )

                except Exception:

                    pass

        # ----------------------------------------------------------
        # Filename date fallback.
        # ----------------------------------------------------------

        if not source_dates:

            filename_date = (
                parse_date_from_filename(
                    path
                )
            )

            if not pd.isna(
                filename_date
            ):

                source_dates.add(
                    pd.Timestamp(
                        filename_date
                    ).date()
                )

        if source_dates:

            sorted_dates = sorted(
                source_dates
            )

            result[
                "source_time_count"
            ] = len(
                sorted_dates
            )

            result[
                "source_date_min"
            ] = str(
                sorted_dates[
                    0
                ]
            )

            result[
                "source_date_max"
            ] = str(
                sorted_dates[
                    -1
                ]
            )

        source_date_set = source_dates

        # ----------------------------------------------------------
        # Arrays for exact paired coordinate checking.
        # ----------------------------------------------------------

        lat_array = (
            lat_values_valid
            .to_numpy(
                dtype=float
            )
        )

        lon_array = (
            lon_values_valid
            .to_numpy(
                dtype=float
            )
        )

        # ----------------------------------------------------------
        # Target audit.
        # ----------------------------------------------------------

        for target_index, target in targets.iterrows():

            target_lat = float(
                target[
                    "_step49_latitude"
                ]
            )

            target_lon = float(
                target[
                    "_step49_longitude"
                ]
            )

            target_date = pd.Timestamp(
                target[
                    "_step49_date"
                ]
            ).date()

            # ------------------------------------------------------
            # Bounding box.
            # ------------------------------------------------------

            bbox_match = (
                target_lat >=
                result[
                    "source_lat_min"
                ]
                and
                target_lat <=
                result[
                    "source_lat_max"
                ]
                and
                target_lon >=
                result[
                    "source_lon_min"
                ]
                and
                target_lon <=
                result[
                    "source_lon_max"
                ]
            )

            # ------------------------------------------------------
            # Exact paired coordinate.
            # ------------------------------------------------------

            exact_spatial = (
                exact_paired_coordinate_present(
                    lat_array,
                    lon_array,
                    target_lat,
                    target_lon,
                )
            )

            exact_lat = (
                exact_coordinate_present(
                    lat_array,
                    target_lat,
                )
            )

            exact_lon = (
                exact_coordinate_present(
                    lon_array,
                    target_lon,
                )
            )

            exact_date = (
                target_date
                in
                source_date_set
            )

            exact_spatial_date = (
                exact_spatial
                and
                exact_date
            )

            if bbox_match:

                result[
                    "spatial_bbox_target_count"
                ] += 1

            if exact_spatial:

                result[
                    "exact_coordinate_target_count"
                ] += 1

            if exact_date:

                result[
                    "exact_date_target_count"
                ] += 1

            if exact_spatial_date:

                result[
                    "exact_spatial_and_date_target_count"
                ] += 1

            candidate_type = (
                "NO_MATCH"
            )

            if exact_spatial_date:

                candidate_type = (
                    "EXACT_SPATIAL_AND_DATE_COVERAGE"
                )

            elif exact_spatial:

                candidate_type = (
                    "EXACT_SPATIAL_ONLY"
                )

            elif (
                bbox_match
                and
                exact_date
            ):

                candidate_type = (
                    "BBOX_AND_DATE_COVERAGE"
                )

            elif bbox_match:

                candidate_type = (
                    "BBOX_ONLY"
                )

            elif exact_date:

                candidate_type = (
                    "DATE_ONLY"
                )

            records.append(
                {
                    "target_row_index":
                        int(target_index),

                    "target_latitude":
                        target_lat,

                    "target_longitude":
                        target_lon,

                    "target_event_date":
                        str(target_date),

                    "existing_negative_label":
                        0,

                    "source_file":
                        str(path),

                    "source_type":
                        "CSV",

                    "latitude_variable":
                        lat_name or "",

                    "longitude_variable":
                        lon_name or "",

                    "time_variable":
                        date_name or "",

                    "netcdf_group":
                        "",

                    "source_lat_min":
                        result[
                            "source_lat_min"
                        ],

                    "source_lat_max":
                        result[
                            "source_lat_max"
                        ],

                    "source_lon_min":
                        result[
                            "source_lon_min"
                        ],

                    "source_lon_max":
                        result[
                            "source_lon_max"
                        ],

                    "source_date_min":
                        result[
                            "source_date_min"
                        ],

                    "source_date_max":
                        result[
                            "source_date_max"
                        ],

                    "bbox_spatial_coverage":
                        bbox_match,

                    "exact_latitude_coordinate":
                        exact_lat,

                    "exact_longitude_coordinate":
                        exact_lon,

                    "exact_spatial_coverage":
                        exact_spatial,

                    "exact_date_coverage":
                        exact_date,

                    "exact_spatial_and_date_coverage":
                        exact_spatial_date,

                    "candidate_type":
                        candidate_type,

                    "scientific_interpretation":
                        "AUDIT_ONLY_NOT_RECOVERY",
                }
            )

        result[
            "candidate_records"
        ] = sum(
            1
            for row in records
            if row[
                "candidate_type"
            ]
            != "NO_MATCH"
        )

        result["status"] = (
            "AUDITED"
        )

    except Exception as exc:

        result["status"] = (
            "ERROR"
        )

        result["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

    return result, records


# ======================================================================
# SOURCE AUDIT DISPATCHER
# ======================================================================

def audit_source(
    path: Path,
    targets: pd.DataFrame,
):

    stype = source_type(
        path
    )

    if stype == "NETCDF":

        return audit_netcdf_source(
            path,
            targets,
        )

    if stype == "CSV":

        return audit_csv_source(
            path,
            targets,
        )

    result = {
        "source_file": str(path),
        "source_type": stype,
        "status": "UNSUPPORTED",
        "error": "",
        "latitude_variable": "",
        "longitude_variable": "",
        "time_variable": "",
        "netcdf_group": "",
        "source_lat_min": np.nan,
        "source_lat_max": np.nan,
        "source_lon_min": np.nan,
        "source_lon_max": np.nan,
        "source_date_min": "",
        "source_date_max": "",
        "source_time_count": 0,
        "target_count": len(targets),
        "spatial_bbox_target_count": 0,
        "exact_coordinate_target_count": 0,
        "exact_date_target_count": 0,
        "exact_spatial_and_date_target_count": 0,
        "candidate_records": 0,
    }

    return result, []


# ======================================================================
# CHECKPOINT
# ======================================================================

def write_checkpoint(
    audit_rows: list[dict],
):

    if not audit_rows:
        return

    try:

        checkpoint_df = pd.DataFrame(
            audit_rows
        )

        checkpoint_df.to_csv(
            CHECKPOINT,
            index=False,
        )

    except Exception as exc:

        safe_print(
            "  WARNING: Could not write checkpoint: "
            f"{exc}"
        )


# ======================================================================
# SUMMARY
# ======================================================================

def build_summary(
    audit_df: pd.DataFrame,
    targets: pd.DataFrame,
):

    total_sources = len(
        audit_df
    )

    audited = int(
        (
            audit_df[
                "status"
            ]
            ==
            "AUDITED"
        ).sum()
    )

    empty_sources = int(
        (
            audit_df[
                "status"
            ]
            ==
            "EMPTY"
        ).sum()
    )

    errors = int(
        (
            audit_df[
                "status"
            ]
            ==
            "ERROR"
        ).sum()
    )

    no_coordinates = int(
        (
            audit_df[
                "status"
            ]
            ==
            "NO_COORDINATES"
        ).sum()
    )

    no_valid_coordinates = int(
        (
            audit_df[
                "status"
            ]
            ==
            "NO_VALID_COORDINATES"
        ).sum()
    )

    total_bbox = int(
        audit_df[
            "spatial_bbox_target_count"
        ].sum()
    )

    total_exact_spatial = int(
        audit_df[
            "exact_coordinate_target_count"
        ].sum()
    )

    total_exact_date = int(
        audit_df[
            "exact_date_target_count"
        ].sum()
    )

    total_exact_spatial_date = int(
        audit_df[
            "exact_spatial_and_date_target_count"
        ].sum()
    )

    total_candidates = int(
        audit_df[
            "candidate_records"
        ].sum()
    )

    summary_rows = [
        {
            "step":
                49,

            "audit_name":
                "LOCAL_HISTORICAL_NEGATIVE_SOURCE_EXHAUSTIVE_AUDIT",

            "verified_negative_target_count":
                len(targets),

            "local_source_count":
                total_sources,

            "successfully_audited_sources":
                audited,

            "empty_sources":
                empty_sources,

            "source_errors":
                errors,

            "sources_without_coordinates":
                no_coordinates,

            "sources_with_no_valid_coordinates":
                no_valid_coordinates,

            "total_bbox_target_source_hits":
                total_bbox,

            "total_exact_coordinate_target_source_hits":
                total_exact_spatial,

            "total_exact_date_target_source_hits":
                total_exact_date,

            "total_exact_spatial_and_date_target_hits":
                total_exact_spatial_date,

            "total_audit_candidate_records":
                total_candidates,

            "labels_created":
                0,

            "positive_labels_created":
                0,

            "negative_labels_created":
                0,

            "synthetic_values_created":
                0,

            "imputation_performed":
                0,

            "interpolation_performed":
                0,

            "extrapolation_performed":
                0,

            "spatial_averaging_performed":
                0,

            "distance_expansion_performed":
                0,

            "ml_training_performed":
                0,

            "prediction_performed":
                0,

            "internet_access_used":
                0,

            "scientific_interpretation":
                "LOCAL_SOURCE_AVAILABILITY_AUDIT_ONLY",
        }
    ]

    return pd.DataFrame(
        summary_rows
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    start_time = datetime.now()

    print_header(
        "SARGAWATCH STEP 49"
    )

    print(
        "LOCAL HISTORICAL NEGATIVE SOURCE EXHAUSTIVE AUDIT"
    )

    print_header(
        "SCIENTIFIC SAFETY MODE"
    )

    print(
        """
  Read-only audit
  Existing negative labels preserved
  No labels created
  No positive labels created
  No negative labels created
  No synthetic values
  No imputation
  No interpolation
  No extrapolation
  No spatial averaging
  No distance expansion
  No ML training
  No prediction
  No internet access

  Missing observation != absence
  Candidate source record != recovered feature
  Environmental availability != Sargassum absence

  EMPTY CSV != source ERROR
  MODIS Level-2 NetCDF groups are inspected
  Paired latitude/longitude coordinates are checked together
"""
    )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------------
    # LOAD VERIFIED NEGATIVES
    # --------------------------------------------------------------

    targets, target_columns = (
        load_verified_negative_targets()
    )

    # --------------------------------------------------------------
    # DISCOVER SOURCES
    # --------------------------------------------------------------

    sources = (
        discover_local_sources()
    )

    if not sources:

        raise RuntimeError(
            "No local environmental source files were discovered."
        )

    # --------------------------------------------------------------
    # AUDIT
    # --------------------------------------------------------------

    print_header(
        "RUNNING EXHAUSTIVE LOCAL SOURCE AUDIT"
    )

    audit_rows = []
    record_rows = []
    error_rows = []

    total_sources = len(
        sources
    )

    for position, source in enumerate(
        sources,
        start=1,
    ):

        print()

        print(
            f"[{position}/{total_sources}] Auditing:"
        )

        print(
            f"  {source}"
        )

        try:

            result, records = audit_source(
                source,
                targets,
            )

            # ------------------------------------------------------
            # Audit result.
            # ------------------------------------------------------

            audit_rows.append(
                result
            )

            # ------------------------------------------------------
            # Detailed records.
            # ------------------------------------------------------

            if records:

                if (
                    len(records)
                    >
                    MAX_RECORD_AUDIT_PER_SOURCE
                ):

                    records = records[
                        :MAX_RECORD_AUDIT_PER_SOURCE
                    ]

                record_rows.extend(
                    records
                )

            # ------------------------------------------------------
            # Console.
            # ------------------------------------------------------

            print(
                f"  Status: "
                f"{result['status']}"
            )

            print(
                f"  Candidate records: "
                f"{result['candidate_records']}"
            )

            # ------------------------------------------------------
            # Empty files are NOT errors.
            # ------------------------------------------------------

            if result[
                "status"
            ] == "EMPTY":

                print(
                    "  INFO: Empty CSV/artifact; "
                    "not treated as source failure."
                )

            # ------------------------------------------------------
            # Genuine source errors.
            # ------------------------------------------------------

            if result[
                "status"
            ] == "ERROR":

                print(
                    "  ERROR: "
                    f"{result['error']}"
                )

                error_rows.append(
                    {
                        "source_file":
                            str(source),

                        "source_type":
                            source_type(source),

                        "error":
                            result[
                                "error"
                            ],

                        "position":
                            position,
                    }
                )

            # ------------------------------------------------------
            # No coordinate information.
            # ------------------------------------------------------

            if result[
                "status"
            ] == "NO_COORDINATES":

                print(
                    "  INFO: No recognizable "
                    "latitude/longitude structure found."
                )

        except KeyboardInterrupt:

            print()

            print(
                "Keyboard interrupt received."
            )

            print(
                "Writing checkpoint before stopping..."
            )

            write_checkpoint(
                audit_rows
            )

            raise

        except Exception as exc:

            # ------------------------------------------------------
            # Never stop entire audit.
            # ------------------------------------------------------

            error_text = (
                f"{type(exc).__name__}: {exc}"
            )

            print(
                "  UNEXPECTED SOURCE ERROR: "
                f"{error_text}"
            )

            error_row = {
                "source_file":
                    str(source),

                "source_type":
                    source_type(source),

                "error":
                    error_text,

                "position":
                    position,
            }

            error_rows.append(
                error_row
            )

            audit_rows.append(
                {
                    "source_file":
                        str(source),

                    "source_type":
                        source_type(source),

                    "status":
                        "ERROR",

                    "error":
                        error_text,

                    "latitude_variable":
                        "",

                    "longitude_variable":
                        "",

                    "time_variable":
                        "",

                    "netcdf_group":
                        "",

                    "source_lat_min":
                        np.nan,

                    "source_lat_max":
                        np.nan,

                    "source_lon_min":
                        np.nan,

                    "source_lon_max":
                        np.nan,

                    "source_date_min":
                        "",

                    "source_date_max":
                        "",

                    "source_time_count":
                        0,

                    "target_count":
                        len(targets),

                    "spatial_bbox_target_count":
                        0,

                    "exact_coordinate_target_count":
                        0,

                    "exact_date_target_count":
                        0,

                    "exact_spatial_and_date_target_count":
                        0,

                    "candidate_records":
                        0,
                }
            )

        # ----------------------------------------------------------
        # CHECKPOINT AFTER EVERY SOURCE.
        # ----------------------------------------------------------

        write_checkpoint(
            audit_rows
        )

    # ==================================================================
    # FINAL DATAFRAMES
    # ==================================================================

    print_header(
        "FINALIZING STEP 49 AUDIT"
    )

    audit_df = pd.DataFrame(
        audit_rows
    )

    record_df = pd.DataFrame(
        record_rows
    )

    error_df = pd.DataFrame(
        error_rows
    )

    # ==================================================================
    # EXPECTED AUDIT COLUMNS
    # ==================================================================

    expected_audit_columns = [
        "source_file",
        "source_type",
        "status",
        "error",
        "latitude_variable",
        "longitude_variable",
        "time_variable",
        "netcdf_group",
        "source_lat_min",
        "source_lat_max",
        "source_lon_min",
        "source_lon_max",
        "source_date_min",
        "source_date_max",
        "source_time_count",
        "target_count",
        "spatial_bbox_target_count",
        "exact_coordinate_target_count",
        "exact_date_target_count",
        "exact_spatial_and_date_target_count",
        "candidate_records",
    ]

    for col in expected_audit_columns:

        if col not in audit_df.columns:

            audit_df[col] = np.nan

    audit_df = audit_df[
        expected_audit_columns
    ]

    # ==================================================================
    # SAVE AUDIT
    # ==================================================================

    audit_df.to_csv(
        OUTPUT_AUDIT,
        index=False,
    )

    # ==================================================================
    # SAVE DETAILED RECORD AUDIT
    # ==================================================================

    if record_df.empty:

        record_df = pd.DataFrame(
            columns=[
                "target_row_index",
                "target_latitude",
                "target_longitude",
                "target_event_date",
                "existing_negative_label",
                "source_file",
                "source_type",
                "latitude_variable",
                "longitude_variable",
                "time_variable",
                "netcdf_group",
                "source_lat_min",
                "source_lat_max",
                "source_lon_min",
                "source_lon_max",
                "source_date_min",
                "source_date_max",
                "bbox_spatial_coverage",
                "exact_latitude_coordinate",
                "exact_longitude_coordinate",
                "exact_spatial_coverage",
                "exact_date_coverage",
                "exact_spatial_and_date_coverage",
                "candidate_type",
                "scientific_interpretation",
            ]
        )

    record_df.to_csv(
        OUTPUT_RECORD_AUDIT,
        index=False,
    )

    # ==================================================================
    # SAVE ERRORS
    # ==================================================================

    if error_df.empty:

        error_df = pd.DataFrame(
            columns=[
                "source_file",
                "source_type",
                "error",
                "position",
            ]
        )

    error_df.to_csv(
        OUTPUT_ERRORS,
        index=False,
    )

    # ==================================================================
    # SUMMARY
    # ==================================================================

    summary_df = build_summary(
        audit_df,
        targets,
    )

    summary_df.to_csv(
        OUTPUT_SUMMARY,
        index=False,
    )

    # ==================================================================
    # FINAL STATISTICS
    # ==================================================================

    total_sources = len(
        audit_df
    )

    audited_sources = int(
        (
            audit_df[
                "status"
            ]
            ==
            "AUDITED"
        ).sum()
    )

    empty_sources = int(
        (
            audit_df[
                "status"
            ]
            ==
            "EMPTY"
        ).sum()
    )

    error_sources = int(
        (
            audit_df[
                "status"
            ]
            ==
            "ERROR"
        ).sum()
    )

    no_coordinate_sources = int(
        (
            audit_df[
                "status"
            ]
            ==
            "NO_COORDINATES"
        ).sum()
    )

    bbox_hits = int(
        audit_df[
            "spatial_bbox_target_count"
        ].sum()
    )

    exact_spatial_hits = int(
        audit_df[
            "exact_coordinate_target_count"
        ].sum()
    )

    exact_date_hits = int(
        audit_df[
            "exact_date_target_count"
        ].sum()
    )

    exact_spatial_date_hits = int(
        audit_df[
            "exact_spatial_and_date_target_count"
        ].sum()
    )

    candidate_records = int(
        audit_df[
            "candidate_records"
        ].sum()
    )

    elapsed = (
        datetime.now()
        -
        start_time
    )

    # ==================================================================
    # FINAL REPORT
    # ==================================================================

    print_header(
        "STEP 49 COMPLETE"
    )

    print(
        f"""
Verified negative targets:
  {len(targets)}

Local source files discovered:
  {total_sources}

Successfully audited:
  {audited_sources}

Empty source/artifact files:
  {empty_sources}

Genuine source errors:
  {error_sources}

Sources without recognizable coordinates:
  {no_coordinate_sources}

------------------------------------------------------------
SOURCE COVERAGE AUDIT
------------------------------------------------------------

Bounding-box target/source hits:
  {bbox_hits}

Exact paired-coordinate target/source hits:
  {exact_spatial_hits}

Exact date target/source hits:
  {exact_date_hits}

Exact spatial + date target/source hits:
  {exact_spatial_date_hits}

Total audit candidate records:
  {candidate_records}

------------------------------------------------------------
SCIENTIFIC SAFETY
------------------------------------------------------------

Labels created:
  0

Positive labels created:
  0

Negative labels created:
  0

Synthetic values:
  0

Imputation:
  0

Interpolation:
  0

Extrapolation:
  0

Spatial averaging:
  0

Distance expansion:
  0

ML training:
  0

Prediction:
  0

Internet access:
  0

------------------------------------------------------------
OUTPUT FILES
------------------------------------------------------------

Audit:
  {OUTPUT_AUDIT}

Detailed target/source audit:
  {OUTPUT_RECORD_AUDIT}

Summary:
  {OUTPUT_SUMMARY}

Errors:
  {OUTPUT_ERRORS}

Checkpoint:
  {CHECKPOINT}

Elapsed time:
  {elapsed}

============================================================
SCIENTIFIC INTERPRETATION
============================================================

Step 49 is an availability audit only.

An EMPTY CSV is an empty artifact, not a scientific source error.

A source candidate does NOT create a negative label.

A source observation does NOT prove Sargassum absence.

Missing environmental data does NOT mean Sargassum absence.

Bounding-box coverage does NOT mean an exact observation exists.

Exact coordinate coverage does NOT mean an environmental value
has been recovered.

Exact spatial + date coverage identifies a SOURCE CANDIDATE ONLY.

Existing verified negative labels remain unchanged.

No ML training or prediction was performed.
"""
    )

    # ==================================================================
    # ERROR REPORT
    # ==================================================================

    if error_sources > 0:

        print()

        print(
            "WARNING:"
        )

        print(
            f"  {error_sources} genuine source file(s) "
            "could not be fully audited."
        )

        print(
            "  See:"
        )

        print(
            f"  {OUTPUT_ERRORS}"
        )

        print(
            "  The audit continued rather than stopping."
        )

    else:

        print()

        print(
            "NO GENUINE SOURCE ERRORS DETECTED."
        )

        print(
            "Empty CSV artifacts were classified as EMPTY."
        )

    print()

    print(
        "Step 49 finished successfully."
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
            "=" * 70
        )

        print(
            "STEP 49 INTERRUPTED BY USER"
        )

        print(
            "=" * 70
        )

        print(
            "The latest checkpoint was preserved."
        )

        sys.exit(1)

    except Exception as exc:

        print()

        print(
            "=" * 70
        )

        print(
            "STEP 49 FAILED"
        )

        print(
            "=" * 70
        )

        print(
            f"\n{type(exc).__name__}: {exc}"
        )

        traceback.print_exc()

        sys.exit(1)