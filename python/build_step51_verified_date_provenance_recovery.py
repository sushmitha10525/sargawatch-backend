"""
======================================================================
SARGAWATCH STEP 51
VERIFIED OBSERVATION DATE PROVENANCE ENRICHMENT
======================================================================

PURPOSE
-------
Enrich verified Sargassum records with explicit observation dates
available in existing LOCAL biological/occurrence provenance files.

IMPORTANT CHANGE
----------------
STEP 51 IS NO LONGER A GLOBAL ML DATE BLOCKER.

Missing observation dates do NOT cause the entire verified dataset
to be discarded.

Instead:

    DATE AVAILABLE
        -> explicit verified/provenance-supported date

    DATE UNRESOLVED
        -> record is preserved, but no date is invented

The final ML decision must be based on the actual availability and
scientific validity of the ML feature rows.

SCIENTIFIC SAFETY
-----------------
This step NEVER:

    - creates labels
    - changes labels
    - invents dates
    - guesses dates
    - uses today's date
    - uses file modification dates
    - uses filename dates
    - uses environmental timestamps as Sargassum dates
    - selects nearest dates
    - selects nearest coordinates
    - interpolates dates
    - extrapolates dates
    - performs spatial averaging
    - performs ML training
    - performs prediction
    - accesses the internet

DATE PROVENANCE
---------------
Accepted biological date fields include:

    observation_date
    observation_date_utc
    eventDate
    event_date
    sample_date
    sampling_date
    survey_date
    collection_date
    observation_datetime
    event_datetime
    occurrence_date
    recorded_date
    date_observed
    date_observation

Generic date fields are NOT accepted unless the source itself contains
explicit Sargassum identity and the field is demonstrably the
biological record date.

ENVIRONMENTAL DATA
------------------
Environmental timestamps are NEVER used as Sargassum observation dates.

Examples:

    SST time              -> NOT accepted
    chlorophyll time      -> NOT accepted
    current time          -> NOT accepted
    turbidity time        -> NOT accepted
    filename date         -> NOT accepted
    file modification     -> NOT accepted

MATCHING
--------
Source record matches target only when:

    1. Explicit biological observation date exists.
    2. Latitude exists.
    3. Longitude exists.
    4. Latitude exactly matches after numeric normalization.
    5. Longitude exactly matches after numeric normalization.
    6. Date parses to a valid calendar date.
    7. Source is biological/occurrence provenance.
    8. No nearest-coordinate matching is used.

CONFLICTS
---------
Same explicit date from multiple legitimate sources:

    -> RECOVERED

Different explicit dates:

    -> CONFLICTING_DATES

No arbitrary date selection is performed.

EXISTING DATE
-------------
Existing valid verified observation dates are preserved.

OUTPUTS
-------
    processed_data/step51_verified_date_provenance_recovery.csv
    processed_data/step51_date_recovery_audit.csv
    processed_data/step51_date_recovery_summary.csv
    processed_data/step51_unresolved_date_records.csv
    processed_data/step51_date_source_matches.csv

ML PRINCIPLE
------------
Step 51 enriches provenance.

It does NOT decide that the entire ML dataset is unusable merely
because some records have no observation date.

The ML training step should select scientifically valid rows based
on actual feature availability and alignment.

======================================================================
"""

from __future__ import annotations

import os
import re
import json
import hashlib
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed_data"

POSITIVE_FILE = (
    PROCESSED_DIR / "step45_complete_positive_records.csv"
)

NEGATIVE_FILE = (
    PROCESSED_DIR / "step42_3_verified_gbif_negative_labels.csv"
)

STEP50_AUDIT_FILE = (
    PROCESSED_DIR / "step50_final_ml_readiness_audit.csv"
)

OUTPUT_RECOVERY = (
    PROCESSED_DIR / "step51_verified_date_provenance_recovery.csv"
)

OUTPUT_AUDIT = (
    PROCESSED_DIR / "step51_date_recovery_audit.csv"
)

OUTPUT_SUMMARY = (
    PROCESSED_DIR / "step51_date_recovery_summary.csv"
)

OUTPUT_UNRESOLVED = (
    PROCESSED_DIR / "step51_unresolved_date_records.csv"
)

OUTPUT_MATCHES = (
    PROCESSED_DIR / "step51_date_source_matches.csv"
)


# ======================================================================
# SAFETY SETTINGS
# ======================================================================

MAX_FILES = 5000

COORD_DECIMALS = 6

MIN_LAT = -90.0
MAX_LAT = 90.0

MIN_LON = -180.0
MAX_LON = 180.0


# ======================================================================
# SOURCE EXCLUSION
# ======================================================================

EXCLUDED_FILENAMES = {
    POSITIVE_FILE.name,
    NEGATIVE_FILE.name,
    STEP50_AUDIT_FILE.name,

    OUTPUT_RECOVERY.name,
    OUTPUT_AUDIT.name,
    OUTPUT_SUMMARY.name,
    OUTPUT_UNRESOLVED.name,
    OUTPUT_MATCHES.name,
}


# ======================================================================
# ENVIRONMENTAL KEYWORDS
# ======================================================================

ENVIRONMENTAL_KEYWORDS = {
    "sst",
    "oisst",
    "sea_surface_temperature",
    "temperature",
    "chlorophyll",
    "chl",
    "kd_490",
    "kd490",
    "turbidity",
    "current",
    "currents",
    "velocity",
    "wind",
    "wave",
    "salinity",
    "grid",
    "era5",
    "modis",
    "viirs",
    "pace",
    "sentinel",
    "landsat",
    "environment",
    "environmental",
}


# ======================================================================
# BIOLOGICAL SOURCE KEYWORDS
# ======================================================================

BIOLOGICAL_KEYWORDS = {
    "sargassum",
    "gbif",
    "obis",
    "occurrence",
    "specimen",
    "biodiversity",
    "biological",
    "species",
    "survey",
    "taxonomy",
    "marine_species",
}


# ======================================================================
# COLUMN DEFINITIONS
# ======================================================================

LATITUDE_COLUMNS = [
    "latitude",
    "lat",
    "decimalLatitude",
    "decimal_latitude",
    "Latitude",
    "LATITUDE",
]

LONGITUDE_COLUMNS = [
    "longitude",
    "lon",
    "lng",
    "decimalLongitude",
    "decimal_longitude",
    "Longitude",
    "LONGITUDE",
]

SAFE_DATE_COLUMNS = [
    "observation_date",
    "observation_date_utc",
    "eventDate",
    "event_date",
    "eventdate",
    "sample_date",
    "sampling_date",
    "survey_date",
    "collection_date",
    "observation_datetime",
    "event_datetime",
    "occurrence_date",
    "recorded_date",
    "date_observed",
    "date_observation",
]

GENERIC_DATE_COLUMNS = [
    "date",
    "Date",
    "DATE",
    "datetime",
    "date_time",
    "timestamp",
    "time",
    "Time",
    "TIME",
    "observation_time",
]

ID_COLUMNS = [
    "record_id",
    "record_index",
    "id",
    "gbifID",
    "gbifid",
    "occurrenceID",
    "occurrence_id",
    "eventID",
    "event_id",
]


# ======================================================================
# HASH
# ======================================================================

def sha256_file(path: Path) -> str:

    h = hashlib.sha256()

    try:

        with open(path, "rb") as f:

            for chunk in iter(
                lambda: f.read(1024 * 1024),
                b"",
            ):
                h.update(chunk)

        return h.hexdigest()

    except Exception:

        return ""


# ======================================================================
# COLUMN NORMALIZATION
# ======================================================================

def normalize_column_name(value) -> str:

    if value is None:
        return ""

    text = str(value).strip().lower()

    text = re.sub(
        r"[^a-z0-9]+",
        "_",
        text,
    )

    text = re.sub(
        r"_+",
        "_",
        text,
    )

    return text.strip("_")


def find_column(columns, candidates):

    normalized = {
        normalize_column_name(c): c
        for c in columns
    }

    for candidate in candidates:

        key = normalize_column_name(candidate)

        if key in normalized:

            return normalized[key]

    return None


def find_coordinate_columns(df):

    lat_col = find_column(
        df.columns,
        LATITUDE_COLUMNS,
    )

    lon_col = find_column(
        df.columns,
        LONGITUDE_COLUMNS,
    )

    return lat_col, lon_col


# ======================================================================
# DATE COLUMN DETECTION
# ======================================================================

def find_safe_date_columns(df):

    matches = []

    normalized = {
        normalize_column_name(c): c
        for c in df.columns
    }

    for candidate in SAFE_DATE_COLUMNS:

        key = normalize_column_name(candidate)

        if key in normalized:

            col = normalized[key]

            if col not in matches:
                matches.append(col)

    return matches


def find_generic_date_columns(df):

    matches = []

    normalized = {
        normalize_column_name(c): c
        for c in df.columns
    }

    for candidate in GENERIC_DATE_COLUMNS:

        key = normalize_column_name(candidate)

        if key in normalized:

            col = normalized[key]

            if col not in matches:
                matches.append(col)

    return matches


# ======================================================================
# COORDINATE NORMALIZATION
# ======================================================================

def normalize_coordinate(value):

    try:

        if pd.isna(value):
            return np.nan

        value = float(value)

        if not np.isfinite(value):
            return np.nan

        return round(
            value,
            COORD_DECIMALS,
        )

    except Exception:

        return np.nan


def valid_coordinate(lat, lon):

    if pd.isna(lat) or pd.isna(lon):
        return False

    try:

        lat = float(lat)
        lon = float(lon)

    except Exception:

        return False

    return (
        MIN_LAT <= lat <= MAX_LAT
        and
        MIN_LON <= lon <= MAX_LON
    )


# ======================================================================
# DATE NORMALIZATION
# ======================================================================

def normalize_date(value):

    if value is None:
        return None

    try:

        if pd.isna(value):
            return None

    except Exception:
        pass

    text = str(value).strip()

    if not text:
        return None

    lowered = text.lower()

    invalid_tokens = {
        "",
        "nan",
        "nat",
        "none",
        "null",
        "missing",
        "unknown",
        "unknown date",
        "not available",
        "not_applicable",
        "n/a",
        "na",
        "-",
        "--",
    }

    if lowered in invalid_tokens:
        return None

    try:

        parsed = pd.to_datetime(
            text,
            errors="coerce",
            utc=True,
        )

        if pd.isna(parsed):
            return None

        return parsed.strftime(
            "%Y-%m-%d"
        )

    except Exception:

        return None


# ======================================================================
# SOURCE CLASSIFICATION
# ======================================================================

def classify_source_path(path: Path):

    text = str(path).lower()

    tokens = set(
        re.findall(
            r"[a-z0-9]+",
            text,
        )
    )

    environmental_hit = (
        len(
            tokens &
            ENVIRONMENTAL_KEYWORDS
        )
        > 0
    )

    biological_hit = (
        len(
            tokens &
            BIOLOGICAL_KEYWORDS
        )
        > 0
    )

    if environmental_hit:
        return "ENVIRONMENTAL"

    if biological_hit:
        return "BIOLOGICAL"

    return "UNKNOWN"


# ======================================================================
# SARGASSUM IDENTITY
# ======================================================================

def source_has_sargassum_identity(df):

    identity_keywords = [
        "scientific_name",
        "scientificname",
        "accepted_scientific_name",
        "acceptedscientificname",
        "species",
        "taxon",
        "taxon_name",
        "accepted_name",
        "organism",
        "organism_name",
        "vernacular",
        "common_name",
        "genus",
    ]

    candidate_columns = []

    for col in df.columns:

        normalized = normalize_column_name(
            col
        )

        if any(
            key in normalized
            for key in identity_keywords
        ):

            candidate_columns.append(col)

    for col in candidate_columns:

        try:

            values = (
                df[col]
                .dropna()
                .astype(str)
                .str.lower()
            )

            if values.str.contains(
                r"\bsargassum\b",
                regex=True,
                na=False,
            ).any():

                return True

        except Exception:

            continue

    return False


# ======================================================================
# SOURCE ALLOWANCE
# ======================================================================

def source_is_allowed_for_date(path, df):

    classification = classify_source_path(
        path
    )

    # --------------------------------------------------------------
    # Environmental files are NEVER accepted.
    # --------------------------------------------------------------

    if classification == "ENVIRONMENTAL":

        return (
            False,
            "ENVIRONMENTAL_SOURCE_EXCLUDED",
        )

    # --------------------------------------------------------------
    # Explicit Sargassum identity in the data
    # is strongest evidence.
    # --------------------------------------------------------------

    explicit_identity = (
        source_has_sargassum_identity(df)
    )

    if explicit_identity:

        return (
            True,
            "EXPLICIT_SARGASSUM_IDENTITY",
        )

    # --------------------------------------------------------------
    # Known occurrence sources can be accepted
    # only when the path itself clearly identifies
    # the biological source.
    # --------------------------------------------------------------

    if classification == "BIOLOGICAL":

        return (
            True,
            "BIOLOGICAL_OCCURRENCE_SOURCE",
        )

    return (
        False,
        "UNKNOWN_SOURCE_WITHOUT_EXPLICIT_IDENTITY",
    )


# ======================================================================
# SAFE DATE COLUMN
# ======================================================================

def choose_safe_date_column(
    df,
    allowed_reason,
):

    # --------------------------------------------------------------
    # First priority: explicit biological date names.
    # --------------------------------------------------------------

    safe_columns = find_safe_date_columns(
        df
    )

    for candidate in safe_columns:

        sample = (
            df[candidate]
            .head(1000)
        )

        valid_count = sum(
            1
            for value in sample
            if normalize_date(value)
        )

        if valid_count > 0:

            return (
                candidate,
                "EXPLICIT_SAFE_DATE_COLUMN",
            )

    # --------------------------------------------------------------
    # Generic date accepted ONLY when the actual
    # data explicitly demonstrates Sargassum identity.
    # --------------------------------------------------------------

    if allowed_reason == (
        "EXPLICIT_SARGASSUM_IDENTITY"
    ):

        generic_columns = (
            find_generic_date_columns(df)
        )

        for candidate in generic_columns:

            sample = (
                df[candidate]
                .head(1000)
            )

            valid_count = sum(
                1
                for value in sample
                if normalize_date(value)
            )

            if valid_count > 0:

                return (
                    candidate,
                    "GENERIC_DATE_WITH_EXPLICIT_SARGASSUM_IDENTITY",
                )

    return (
        None,
        None,
    )


# ======================================================================
# TXT READER
# ======================================================================

def read_txt_source(path):

    encodings = [
        "utf-8",
        "utf-8-sig",
        "latin1",
    ]

    for encoding in encodings:

        try:

            with open(
                path,
                "r",
                encoding=encoding,
                errors="ignore",
            ) as f:

                text = f.read()

            if not text.strip():
                return None

            # Try CSV-like TXT.
            for separator in [
                ",",
                "\t",
                ";",
                "|",
            ]:

                try:

                    from io import StringIO

                    df = pd.read_csv(
                        StringIO(text),
                        sep=separator,
                        low_memory=False,
                    )

                    if (
                        df is not None
                        and not df.empty
                        and len(df.columns) > 1
                    ):

                        return df

                except Exception:
                    continue

            return None

        except Exception:

            continue

    return None


# ======================================================================
# TABULAR READER
# ======================================================================

def read_tabular_source(path: Path):

    suffix = path.suffix.lower()

    try:

        if suffix == ".csv":

            return pd.read_csv(
                path,
                low_memory=False,
            )

        if suffix == ".txt":

            return read_txt_source(
                path
            )

        if suffix == ".json":

            try:

                return pd.read_json(
                    path,
                    lines=False,
                )

            except Exception:

                with open(
                    path,
                    "r",
                    encoding="utf-8",
                    errors="ignore",
                ) as f:

                    obj = json.load(f)

                if isinstance(obj, list):

                    return pd.DataFrame(
                        obj
                    )

                if isinstance(obj, dict):

                    if (
                        "data" in obj
                        and isinstance(
                            obj["data"],
                            list,
                        )
                    ):

                        return pd.DataFrame(
                            obj["data"]
                        )

                    if (
                        "results" in obj
                        and isinstance(
                            obj["results"],
                            list,
                        )
                    ):

                        return pd.DataFrame(
                            obj["results"]
                        )

                    return pd.DataFrame(
                        [obj]
                    )

        if suffix in {
            ".jsonl",
            ".ndjson",
        }:

            return pd.read_json(
                path,
                lines=True,
            )

    except Exception:

        return None

    return None


# ======================================================================
# TABULAR SOURCE AUDIT
# ======================================================================

def audit_tabular_source(
    path,
    targets,
    matches,
    audit_rows,
):

    df = read_tabular_source(
        path
    )

    if df is None or df.empty:
        return

    lat_col, lon_col = (
        find_coordinate_columns(df)
    )

    if lat_col is None or lon_col is None:

        return

    allowed, reason = (
        source_is_allowed_for_date(
            path,
            df,
        )
    )

    if not allowed:

        audit_rows.append({

            "source_file": str(path),

            "source_type":
                path.suffix.lower(),

            "status":
                "EXCLUDED",

            "source_date_column":
                "",

            "target_record_index":
                "",

            "match_type":
                "",

            "exclusion_reason":
                reason,
        })

        return

    date_col, date_method = (
        choose_safe_date_column(
            df,
            reason,
        )
    )

    if date_col is None:

        audit_rows.append({

            "source_file": str(path),

            "source_type":
                path.suffix.lower(),

            "status":
                "NO_EXPLICIT_ACCEPTABLE_DATE",

            "source_date_column":
                "",

            "target_record_index":
                "",

            "match_type":
                "",

            "exclusion_reason":
                "",
        })

        return

    source_work = df[
        [
            lat_col,
            lon_col,
            date_col,
        ]
    ].copy()

    source_work[
        "_source_lat"
    ] = (
        source_work[
            lat_col
        ].apply(
            normalize_coordinate
        )
    )

    source_work[
        "_source_lon"
    ] = (
        source_work[
            lon_col
        ].apply(
            normalize_coordinate
        )
    )

    source_work[
        "_source_date"
    ] = (
        source_work[
            date_col
        ].apply(
            normalize_date
        )
    )

    source_work = source_work[
        source_work[
            "_source_date"
        ].notna()
    ]

    source_work = source_work[
        source_work[
            "_source_lat"
        ].notna()
        &
        source_work[
            "_source_lon"
        ].notna()
    ]

    if source_work.empty:
        return

    source_index = {}

    for source_idx, row in (
        source_work.iterrows()
    ):

        key = (
            row["_source_lat"],
            row["_source_lon"],
        )

        source_index.setdefault(
            key,
            [],
        ).append(
            (
                source_idx,
                row["_source_date"],
            )
        )

    # --------------------------------------------------------------
    # Match targets.
    # --------------------------------------------------------------

    for _, target in (
        targets.iterrows()
    ):

        target_idx = int(
            target[
                "_target_record_index"
            ]
        )

        # Existing date always preserved.
        if target[
            "_existing_observation_date"
        ]:

            continue

        lat = target[
            "_target_lat"
        ]

        lon = target[
            "_target_lon"
        ]

        if not valid_coordinate(
            lat,
            lon,
        ):

            continue

        key = (
            lat,
            lon,
        )

        candidates = (
            source_index.get(
                key,
                [],
            )
        )

        for (
            source_idx,
            source_date,
        ) in candidates:

            matches.append({

                "target_record_index":
                    target_idx,

                "source_class":
                    int(
                        target[
                            "source_class"
                        ]
                    ),

                "target_latitude":
                    lat,

                "target_longitude":
                    lon,

                "recovered_date":
                    source_date,

                "source_file":
                    str(path),

                "source_file_sha256":
                    sha256_file(path),

                "source_row_index":
                    source_idx,

                "source_latitude_column":
                    lat_col,

                "source_longitude_column":
                    lon_col,

                "source_date_column":
                    date_col,

                "match_type":
                    "EXACT_COORDINATE_EXPLICIT_DATE",

                "date_provenance":
                    "EXPLICIT_BIOLOGICAL_LOCAL_SOURCE_DATE",

                "source_classification":
                    reason,

                "date_detection_method":
                    date_method,
            })

            audit_rows.append({

                "source_file":
                    str(path),

                "source_type":
                    path.suffix.lower(),

                "status":
                    "MATCHED",

                "source_date_column":
                    date_col,

                "target_record_index":
                    target_idx,

                "match_type":
                    "EXACT_COORDINATE_EXPLICIT_DATE",

                "exclusion_reason":
                    "",
            })


# ======================================================================
# NETCDF
# ======================================================================

def audit_netcdf_source(
    path,
    targets,
    matches,
    audit_rows,
):

    classification = (
        classify_source_path(path)
    )

    # --------------------------------------------------------------
    # Environmental NetCDF NEVER allowed.
    # --------------------------------------------------------------

    if classification == "ENVIRONMENTAL":

        audit_rows.append({

            "source_file":
                str(path),

            "source_type":
                "NETCDF",

            "status":
                "EXCLUDED",

            "source_date_column":
                "",

            "target_record_index":
                "",

            "match_type":
                "",

            "exclusion_reason":
                "ENVIRONMENTAL_NETCDF_EXCLUDED",
        })

        return

    # --------------------------------------------------------------
    # NetCDF is accepted ONLY when filename/path clearly identifies
    # a biological source AND the dataset itself contains explicit
    # Sargassum identity metadata/variables.
    #
    # We intentionally do NOT use generic multidimensional
    # environmental time axes as biological dates.
    # --------------------------------------------------------------

    try:

        import xarray as xr

    except ImportError:

        return

    try:

        ds = xr.open_dataset(
            path,
            decode_times=True,
            mask_and_scale=False,
        )

    except Exception:

        return

    try:

        # Require biological identity in metadata.
        metadata_text = []

        for key, value in ds.attrs.items():

            metadata_text.append(
                str(key)
            )

            metadata_text.append(
                str(value)
            )

        for variable in ds.variables:

            metadata_text.append(
                str(variable)
            )

            try:

                metadata_text.extend(
                    [
                        str(k)
                        for k in ds[
                            variable
                        ].attrs.keys()
                    ]
                )

                metadata_text.extend(
                    [
                        str(v)
                        for v in ds[
                            variable
                        ].attrs.values()
                    ]
                )

            except Exception:
                pass

        metadata_text = " ".join(
            metadata_text
        ).lower()

        if "sargassum" not in metadata_text:

            audit_rows.append({

                "source_file":
                    str(path),

                "source_type":
                    "NETCDF",

                "status":
                    "EXCLUDED",

                "source_date_column":
                    "",

                "target_record_index":
                    "",

                "match_type":
                    "",

                "exclusion_reason":
                    "NETCDF_WITHOUT_EXPLICIT_SARGASSUM_IDENTITY",
            })

            return

        variables = list(
            ds.variables
        )

        lat_name = None
        lon_name = None
        date_name = None

        # ----------------------------------------------------------
        # Only explicit biological date names.
        # ----------------------------------------------------------

        normalized_safe_dates = {
            normalize_column_name(x)
            for x in SAFE_DATE_COLUMNS
        }

        normalized_lats = {
            normalize_column_name(x)
            for x in LATITUDE_COLUMNS
        }

        normalized_lons = {
            normalize_column_name(x)
            for x in LONGITUDE_COLUMNS
        }

        for name in variables:

            normalized = (
                normalize_column_name(name)
            )

            if (
                lat_name is None
                and normalized
                in normalized_lats
            ):

                lat_name = name

            if (
                lon_name is None
                and normalized
                in normalized_lons
            ):

                lon_name = name

            if (
                date_name is None
                and normalized
                in normalized_safe_dates
            ):

                date_name = name

        if (
            lat_name is None
            or lon_name is None
            or date_name is None
        ):

            audit_rows.append({

                "source_file":
                    str(path),

                "source_type":
                    "NETCDF",

                "status":
                    "NO_EXPLICIT_ACCEPTABLE_DATE",

                "source_date_column":
                    str(date_name or ""),

                "target_record_index":
                    "",

                "match_type":
                    "",

                "exclusion_reason":
                    "REQUIRES_EXPLICIT_BIOLOGICAL_DATE_VARIABLE",
            })

            return

        lat_values = np.asarray(
            ds[lat_name].values
        )

        lon_values = np.asarray(
            ds[lon_name].values
        )

        date_values = np.asarray(
            ds[date_name].values
        )

        # ----------------------------------------------------------
        # Require record-level 1D coordinates/date.
        # ----------------------------------------------------------

        if (
            lat_values.ndim != 1
            or lon_values.ndim != 1
            or date_values.ndim != 1
        ):

            audit_rows.append({

                "source_file":
                    str(path),

                "source_type":
                    "NETCDF",

                "status":
                    "NOT_USED_MULTIDIMENSIONAL_RECORDS",

                "source_date_column":
                    str(date_name),

                "target_record_index":
                    "",

                "match_type":
                    "",

                "exclusion_reason":
                    "NO_SAFE_RECORD_LEVEL_COORDINATE_DATE_MAPPING",
            })

            return

        if not (
            len(lat_values)
            == len(lon_values)
            == len(date_values)
        ):

            return

        for i in range(
            len(lat_values)
        ):

            lat = normalize_coordinate(
                lat_values[i]
            )

            lon = normalize_coordinate(
                lon_values[i]
            )

            date = normalize_date(
                date_values[i]
            )

            if not valid_coordinate(
                lat,
                lon,
            ):

                continue

            if not date:

                continue

            target_mask = (
                (
                    targets[
                        "_target_lat"
                    ]
                    == lat
                )
                &
                (
                    targets[
                        "_target_lon"
                    ]
                    == lon
                )
                &
                (
                    targets[
                        "_existing_observation_date"
                    ].isna()
                )
            )

            candidate_targets = targets[
                target_mask
            ]

            for _, target in (
                candidate_targets.iterrows()
            ):

                target_idx = int(
                    target[
                        "_target_record_index"
                    ]
                )

                matches.append({

                    "target_record_index":
                        target_idx,

                    "source_class":
                        int(
                            target[
                                "source_class"
                            ]
                        ),

                    "target_latitude":
                        lat,

                    "target_longitude":
                        lon,

                    "recovered_date":
                        date,

                    "source_file":
                        str(path),

                    "source_file_sha256":
                        sha256_file(path),

                    "source_row_index":
                        i,

                    "source_latitude_column":
                        lat_name,

                    "source_longitude_column":
                        lon_name,

                    "source_date_column":
                        date_name,

                    "match_type":
                        "EXACT_COORDINATE_EXPLICIT_NETCDF_RECORD_DATE",

                    "date_provenance":
                        "EXPLICIT_BIOLOGICAL_NETCDF_RECORD_DATE",

                    "source_classification":
                        "BIOLOGICAL_NETCDF",

                    "date_detection_method":
                        "EXPLICIT_RECORD_LEVEL_DATE",
                })

                audit_rows.append({

                    "source_file":
                        str(path),

                    "source_type":
                        "NETCDF",

                    "status":
                        "MATCHED",

                    "source_date_column":
                        date_name,

                    "target_record_index":
                        target_idx,

                    "match_type":
                        "EXACT_COORDINATE_EXPLICIT_NETCDF_RECORD_DATE",

                    "exclusion_reason":
                        "",
                })

    finally:

        try:
            ds.close()
        except Exception:
            pass


# ======================================================================
# LOAD VERIFIED TARGETS
# ======================================================================

def load_verified_targets():

    print("\n" + "=" * 70)
    print("1. LOADING VERIFIED TARGET RECORDS")
    print("-" * 70)

    if not POSITIVE_FILE.exists():

        raise FileNotFoundError(
            f"Missing positive input:\n{POSITIVE_FILE}"
        )

    if not NEGATIVE_FILE.exists():

        raise FileNotFoundError(
            f"Missing negative input:\n{NEGATIVE_FILE}"
        )

    positive = pd.read_csv(
        POSITIVE_FILE,
        low_memory=False,
    )

    negative = pd.read_csv(
        NEGATIVE_FILE,
        low_memory=False,
    )

    positive["source_class"] = 1
    negative["source_class"] = 0

    positive[
        "_verified_source_file"
    ] = str(POSITIVE_FILE)

    negative[
        "_verified_source_file"
    ] = str(NEGATIVE_FILE)

    combined = pd.concat(
        [
            positive,
            negative,
        ],
        ignore_index=True,
        sort=False,
    )

    lat_col, lon_col = (
        find_coordinate_columns(
            combined
        )
    )

    if lat_col is None or lon_col is None:

        raise RuntimeError(
            "Could not identify latitude/longitude "
            "columns."
        )

    combined[
        "_target_lat"
    ] = (
        combined[
            lat_col
        ].apply(
            normalize_coordinate
        )
    )

    combined[
        "_target_lon"
    ] = (
        combined[
            lon_col
        ].apply(
            normalize_coordinate
        )
    )

    combined[
        "_target_record_index"
    ] = np.arange(
        len(combined)
    )

    # --------------------------------------------------------------
    # Existing date.
    # --------------------------------------------------------------

    existing_date_column = None

    safe_columns = (
        find_safe_date_columns(
            combined
        )
    )

    for candidate in safe_columns:

        valid_count = sum(
            1
            for value in (
                combined[
                    candidate
                ].head(1000)
            )
            if normalize_date(value)
        )

        if valid_count > 0:

            existing_date_column = (
                candidate
            )

            break

    if existing_date_column:

        combined[
            "_existing_observation_date"
        ] = (
            combined[
                existing_date_column
            ].apply(
                normalize_date
            )
        )

    else:

        combined[
            "_existing_observation_date"
        ] = pd.Series(
            [None] * len(combined),
            dtype="object",
        )

    print(
        f"Positive records: {len(positive)}"
    )

    print(
        f"Negative records: {len(negative)}"
    )

    print(
        f"Total verified records: {len(combined)}"
    )

    print(
        f"Latitude column: {lat_col}"
    )

    print(
        f"Longitude column: {lon_col}"
    )

    if existing_date_column:

        print(
            f"Existing date column: "
            f"{existing_date_column}"
        )

        print(
            "Existing valid dates preserved: "
            f"{combined['_existing_observation_date'].notna().sum()}"
        )

    else:

        print(
            "Existing date column: NONE"
        )

    return (
        combined,
        lat_col,
        lon_col,
    )


# ======================================================================
# DISCOVERY
# ======================================================================

def discover_local_files():

    print("\n" + "=" * 70)
    print("2. DISCOVERING LOCAL PROVENANCE FILES")
    print("-" * 70)

    files = []

    for root, dirs, filenames in os.walk(
        BASE_DIR
    ):

        dirs[:] = [
            d
            for d in dirs
            if d not in {
                "__pycache__",
                ".git",
                ".venv",
                "venv",
                "node_modules",
            }
        ]

        for filename in filenames:

            if filename in EXCLUDED_FILENAMES:
                continue

            path = (
                Path(root)
                / filename
            )

            if path.suffix.lower() in {
                ".csv",
                ".txt",
                ".json",
                ".jsonl",
                ".ndjson",
                ".nc",
                ".nc4",
            }:

                files.append(path)

            if len(files) >= MAX_FILES:
                break

        if len(files) >= MAX_FILES:
            break

    print(
        f"Candidate files: {len(files)}"
    )

    return files


# ======================================================================
# SEARCH
# ======================================================================

def search_sources(targets):

    print("\n" + "=" * 70)
    print("3. SEARCHING BIOLOGICAL DATE PROVENANCE")
    print("-" * 70)

    files = discover_local_files()

    matches = []
    audit_rows = []

    total = len(files)

    for position, path in enumerate(
        files,
        start=1,
    ):

        print(
            f"[{position}/{total}] {path}"
        )

        suffix = path.suffix.lower()

        if suffix in {
            ".csv",
            ".txt",
            ".json",
            ".jsonl",
            ".ndjson",
        }:

            audit_tabular_source(
                path,
                targets,
                matches,
                audit_rows,
            )

        elif suffix in {
            ".nc",
            ".nc4",
        }:

            audit_netcdf_source(
                path,
                targets,
                matches,
                audit_rows,
            )

    print(
        "\nExplicit biological date matches: "
        f"{len(matches)}"
    )

    return (
        matches,
        audit_rows,
    )


# ======================================================================
# RESOLVE
# ======================================================================

def resolve_matches(
    targets,
    matches,
):

    print("\n" + "=" * 70)
    print("4. RESOLVING DATE PROVENANCE")
    print("-" * 70)

    result = targets.copy()

    result[
        "observation_date"
    ] = None

    result[
        "date_recovery_status"
    ] = "DATE_UNRESOLVED"

    result[
        "date_recovery_source"
    ] = None

    result[
        "date_recovery_match_type"
    ] = None

    result[
        "date_recovery_conflict"
    ] = False

    result[
        "date_recovery_provenance"
    ] = None

    # --------------------------------------------------------------
    # Preserve existing dates.
    # --------------------------------------------------------------

    existing_mask = (
        result[
            "_existing_observation_date"
        ].notna()
    )

    result.loc[
        existing_mask,
        "observation_date",
    ] = result.loc[
        existing_mask,
        "_existing_observation_date",
    ]

    result.loc[
        existing_mask,
        "date_recovery_status",
    ] = (
        "EXISTING_VERIFIED_DATE_PRESERVED"
    )

    result.loc[
        existing_mask,
        "date_recovery_source",
    ] = result.loc[
        existing_mask,
        "_verified_source_file",
    ]

    result.loc[
        existing_mask,
        "date_recovery_match_type",
    ] = "EXISTING_TARGET_DATE"

    result.loc[
        existing_mask,
        "date_recovery_provenance",
    ] = "ORIGINAL_VERIFIED_RECORD"

    if not matches:

        return result

    match_df = pd.DataFrame(
        matches
    )

    if match_df.empty:

        return result

    grouped = match_df.groupby(
        "target_record_index"
    )

    for target_idx, group in grouped:

        target_mask = (
            result[
                "_target_record_index"
            ]
            == int(target_idx)
        )

        # Existing dates always win.
        if result.loc[
            target_mask,
            "_existing_observation_date",
        ].notna().any():

            continue

        dates = sorted(
            set(
                group[
                    "recovered_date"
                ]
                .dropna()
                .astype(str)
            )
        )

        # ----------------------------------------------------------
        # One unique explicit date.
        # ----------------------------------------------------------

        if len(dates) == 1:

            recovered_date = dates[0]

            source_files = "; ".join(
                sorted(
                    set(
                        group[
                            "source_file"
                        ].astype(str)
                    )
                )
            )

            match_types = "; ".join(
                sorted(
                    set(
                        group[
                            "match_type"
                        ].astype(str)
                    )
                )
            )

            provenance_types = "; ".join(
                sorted(
                    set(
                        group[
                            "date_provenance"
                        ].astype(str)
                    )
                )
            )

            result.loc[
                target_mask,
                "observation_date",
            ] = recovered_date

            result.loc[
                target_mask,
                "date_recovery_status",
            ] = "RECOVERED"

            result.loc[
                target_mask,
                "date_recovery_source",
            ] = source_files

            result.loc[
                target_mask,
                "date_recovery_match_type",
            ] = match_types

            result.loc[
                target_mask,
                "date_recovery_provenance",
            ] = provenance_types

            result.loc[
                target_mask,
                "date_recovery_conflict",
            ] = False

        # ----------------------------------------------------------
        # Conflicting dates.
        # ----------------------------------------------------------

        elif len(dates) > 1:

            source_files = "; ".join(
                sorted(
                    set(
                        group[
                            "source_file"
                        ].astype(str)
                    )
                )
            )

            result.loc[
                target_mask,
                "date_recovery_status",
            ] = "CONFLICTING_DATES"

            result.loc[
                target_mask,
                "date_recovery_source",
            ] = source_files

            result.loc[
                target_mask,
                "date_recovery_match_type",
            ] = "MULTIPLE_EXPLICIT_DATES"

            result.loc[
                target_mask,
                "date_recovery_provenance",
            ] = "CONFLICTING_LOCAL_PROVENANCE"

            result.loc[
                target_mask,
                "date_recovery_conflict",
            ] = True

    return result


# ======================================================================
# OUTPUTS
# ======================================================================

def write_outputs(
    result,
    audit_rows,
    matches,
):

    print("\n" + "=" * 70)
    print("5. WRITING STEP 51 OUTPUTS")
    print("-" * 70)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = result.copy()

    # --------------------------------------------------------------
    # Internal columns removed.
    # --------------------------------------------------------------

    output.drop(
        columns=[
            "_target_lat",
            "_target_lon",
            "_target_record_index",
            "_existing_observation_date",
            "_verified_source_file",
        ],
        inplace=True,
        errors="ignore",
    )

    output.to_csv(
        OUTPUT_RECOVERY,
        index=False,
    )

    # --------------------------------------------------------------
    # Audit.
    # --------------------------------------------------------------

    audit_df = pd.DataFrame(
        audit_rows
    )

    if audit_df.empty:

        audit_df = pd.DataFrame(
            columns=[
                "source_file",
                "source_type",
                "status",
                "source_date_column",
                "target_record_index",
                "match_type",
                "exclusion_reason",
            ]
        )

    audit_df.to_csv(
        OUTPUT_AUDIT,
        index=False,
    )

    # --------------------------------------------------------------
    # Matches.
    # --------------------------------------------------------------

    matches_df = pd.DataFrame(
        matches
    )

    if matches_df.empty:

        matches_df = pd.DataFrame(
            columns=[
                "target_record_index",
                "source_class",
                "target_latitude",
                "target_longitude",
                "recovered_date",
                "source_file",
                "source_file_sha256",
                "source_row_index",
                "source_latitude_column",
                "source_longitude_column",
                "source_date_column",
                "match_type",
                "date_provenance",
                "source_classification",
                "date_detection_method",
            ]
        )

    matches_df.to_csv(
        OUTPUT_MATCHES,
        index=False,
    )

    # --------------------------------------------------------------
    # Unresolved + conflicting.
    #
    # Both are preserved for transparency.
    # --------------------------------------------------------------

    unresolved = output[
        output[
            "date_recovery_status"
        ].isin(
            [
                "DATE_UNRESOLVED",
                "CONFLICTING_DATES",
            ]
        )
    ].copy()

    unresolved.to_csv(
        OUTPUT_UNRESOLVED,
        index=False,
    )

    # --------------------------------------------------------------
    # Summary.
    # --------------------------------------------------------------

    total = len(output)

    positives = int(
        (
            output[
                "source_class"
            ] == 1
        ).sum()
    )

    negatives = int(
        (
            output[
                "source_class"
            ] == 0
        ).sum()
    )

    recovered = int(
        (
            output[
                "date_recovery_status"
            ] == "RECOVERED"
        ).sum()
    )

    existing = int(
        (
            output[
                "date_recovery_status"
            ]
            ==
            "EXISTING_VERIFIED_DATE_PRESERVED"
        ).sum()
    )

    unresolved_count = int(
        (
            output[
                "date_recovery_status"
            ]
            ==
            "DATE_UNRESOLVED"
        ).sum()
    )

    conflicts = int(
        (
            output[
                "date_recovery_status"
            ]
            ==
            "CONFLICTING_DATES"
        ).sum()
    )

    positive_dates = int(
        (
            (
                output[
                    "source_class"
                ] == 1
            )
            &
            (
                output[
                    "observation_date"
                ].notna()
            )
        ).sum()
    )

    negative_dates = int(
        (
            (
                output[
                    "source_class"
                ] == 0
            )
            &
            (
                output[
                    "observation_date"
                ].notna()
            )
        ).sum()
    )

    summary = pd.DataFrame([
        {

            "step": 51,

            "audit_name":
                "VERIFIED_OBSERVATION_DATE_"
                "PROVENANCE_ENRICHMENT",

            "total_verified_records":
                total,

            "verified_positive_records":
                positives,

            "verified_negative_records":
                negatives,

            "existing_verified_dates_preserved":
                existing,

            "dates_recovered":
                recovered,

            "positive_records_with_dates":
                positive_dates,

            "negative_records_with_dates":
                negative_dates,

            "dates_unresolved":
                unresolved_count,

            "conflicting_date_records":
                conflicts,

            "all_verified_records_preserved":
                1,

            "labels_created":
                0,

            "positive_labels_created":
                0,

            "negative_labels_created":
                0,

            "dates_created":
                0,

            "date_imputation_performed":
                0,

            "date_interpolation_performed":
                0,

            "date_extrapolation_performed":
                0,

            "nearest_date_selection":
                0,

            "nearest_coordinate_selection":
                0,

            "spatial_averaging_performed":
                0,

            "distance_expansion_performed":
                0,

            "environmental_dates_used_as_observation_dates":
                0,

            "filename_dates_used":
                0,

            "file_modification_dates_used":
                0,

            "today_date_used":
                0,

            "internet_access_used":
                0,

            "ml_training_performed":
                0,

            "prediction_performed":
                0,

            "scientific_interpretation":
                "DATE_PROVENANCE_ENRICHMENT_ONLY",

            "ml_global_block_on_missing_dates":
                0,
        }
    ])

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False,
    )

    print(
        f"\nRecovery output:\n"
        f"  {OUTPUT_RECOVERY}"
    )

    print(
        f"Audit:\n"
        f"  {OUTPUT_AUDIT}"
    )

    print(
        f"Matches:\n"
        f"  {OUTPUT_MATCHES}"
    )

    print(
        f"Unresolved/conflicting:\n"
        f"  {OUTPUT_UNRESOLVED}"
    )

    print(
        f"Summary:\n"
        f"  {OUTPUT_SUMMARY}"
    )


# ======================================================================
# FINAL REPORT
# ======================================================================

def print_final_report(result):

    print("\n" + "=" * 70)
    print("STEP 51 COMPLETE")
    print("=" * 70)

    total = len(result)

    positives = int(
        (
            result[
                "source_class"
            ] == 1
        ).sum()
    )

    negatives = int(
        (
            result[
                "source_class"
            ] == 0
        ).sum()
    )

    existing = int(
        (
            result[
                "date_recovery_status"
            ]
            ==
            "EXISTING_VERIFIED_DATE_PRESERVED"
        ).sum()
    )

    recovered = int(
        (
            result[
                "date_recovery_status"
            ]
            == "RECOVERED"
        ).sum()
    )

    unresolved = int(
        (
            result[
                "date_recovery_status"
            ]
            == "DATE_UNRESOLVED"
        ).sum()
    )

    conflicts = int(
        (
            result[
                "date_recovery_status"
            ]
            == "CONFLICTING_DATES"
        ).sum()
    )

    positive_dates = int(
        (
            (
                result[
                    "source_class"
                ] == 1
            )
            &
            (
                result[
                    "observation_date"
                ].notna()
            )
        ).sum()
    )

    negative_dates = int(
        (
            (
                result[
                    "source_class"
                ] == 0
            )
            &
            (
                result[
                    "observation_date"
                ].notna()
            )
        ).sum()
    )

    print("\nVERIFIED DATASET")
    print("-" * 70)

    print(
        f"Total verified records:       {total}"
    )

    print(
        f"Verified positive records:    {positives}"
    )

    print(
        f"Verified negative records:    {negatives}"
    )

    print("\nDATE STATUS")
    print("-" * 70)

    print(
        f"Existing dates preserved:     {existing}"
    )

    print(
        f"New dates recovered:           {recovered}"
    )

    print(
        f"Positive records with dates:   "
        f"{positive_dates}/{positives}"
    )

    print(
        f"Negative records with dates:   "
        f"{negative_dates}/{negatives}"
    )

    print(
        f"Dates unresolved:              {unresolved}"
    )

    print(
        f"Conflicting date records:      {conflicts}"
    )

    print("\nDATA PRESERVATION")
    print("-" * 70)

    print(
        "All verified records preserved: YES"
    )

    print(
        "Labels modified:               NO"
    )

    print(
        "Labels created:                NO"
    )

    print(
        "Dates invented:                NO"
    )

    print(
        "Environmental timestamps used: NO"
    )

    print(
        "Nearest-date matching:         NO"
    )

    print(
        "Nearest-coordinate matching:  NO"
    )

    print(
        "Date interpolation:            NO"
    )

    print(
        "Date extrapolation:            NO"
    )

    print(
        "Internet access:               NO"
    )

    print(
        "ML training:                   NO"
    )

    print(
        "Prediction:                    NO"
    )

    print("\nML PIPELINE STATUS")
    print("-" * 70)

    print(
        "Missing dates DO NOT globally block ML."
    )

    print(
        "Step 51 is an observation-date provenance "
        "ENRICHMENT step."
    )

    print(
        "Rows without dates remain available for "
        "independent feature/readiness evaluation."
    )

    print(
        "Step 52 / ML training must evaluate actual "
        "feature completeness and scientific alignment."
    )

    print("\n" + "=" * 70)
    print("STEP 51 FINISHED SUCCESSFULLY")
    print("=" * 70)


# ======================================================================
# MAIN
# ======================================================================

def main():

    start_time = datetime.now()

    print("\n" + "=" * 70)
    print("SARGAWATCH STEP 51")
    print("VERIFIED OBSERVATION DATE PROVENANCE ENRICHMENT")
    print("=" * 70)

    print("\nSCIENTIFIC SAFETY MODE")

    print(
        "  Existing labels preserved"
    )

    print(
        "  All verified records preserved"
    )

    print(
        "  No labels created"
    )

    print(
        "  No dates invented"
    )

    print(
        "  No date imputation"
    )

    print(
        "  No date interpolation"
    )

    print(
        "  No date extrapolation"
    )

    print(
        "  No nearest-date selection"
    )

    print(
        "  No nearest-coordinate selection"
    )

    print(
        "  No environmental-date substitution"
    )

    print(
        "  No filename-date inference"
    )

    print(
        "  No file-modification-date use"
    )

    print(
        "  No internet access"
    )

    print(
        "  No ML training"
    )

    print(
        "  No prediction"
    )

    (
        targets,
        lat_col,
        lon_col,
    ) = load_verified_targets()

    (
        matches,
        audit_rows,
    ) = search_sources(
        targets
    )

    result = resolve_matches(
        targets,
        matches,
    )

    write_outputs(
        result,
        audit_rows,
        matches,
    )

    print_final_report(
        result
    )

    elapsed = (
        datetime.now()
        - start_time
    )

    print(
        f"\nElapsed time: {elapsed}"
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    main()