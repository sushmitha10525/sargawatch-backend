"""
======================================================================
SARGAWATCH STEP 36
ENVIRONMENTAL SOURCE DATE + SPATIAL COVERAGE INVENTORY
======================================================================

PURPOSE
-------
Investigate the REAL environmental NetCDF sources and compare their
actual temporal/spatial coverage with the REAL Sargassum observation
dates discovered in Step 32.

THIS STEP DOES NOT:
    - create labels
    - create negative labels
    - modify Step 23
    - modify Step 28
    - modify Step 31
    - recover environmental values
    - interpolate
    - average
    - impute
    - create dates
    - guess dates
    - use nearest-neighbour values for ML
    - train an ML model

THIS STEP ONLY INVESTIGATES SOURCE COVERAGE.

INPUT
-----
processed_data/
    step32_target_temporal_provenance.csv

REAL SOURCE SEARCH
------------------
datasets/
    chlorophyll/
    sst/
    currents/
    turbidity/

processed_data/

SUPPORTED
---------
.nc
.nc4
.netcdf

OUTPUT
------
processed_data/
    step36_environmental_source_inventory.csv

    step36_target_date_source_coverage.csv

    step36_environmental_source_coverage_summary.csv

    step36_environmental_source_date_inventory_status.json

======================================================================
"""

from pathlib import Path
import json
import math
import re
import sys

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
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = (
    BASE_DIR / "processed_data"
)

DATASETS_DIR = (
    BASE_DIR / "datasets"
)

STEP32_FILE = (
    PROCESSED_DIR
    / "step32_target_temporal_provenance.csv"
)

INVENTORY_FILE = (
    PROCESSED_DIR
    / "step36_environmental_source_inventory.csv"
)

TARGET_COVERAGE_FILE = (
    PROCESSED_DIR
    / "step36_target_date_source_coverage.csv"
)

SUMMARY_FILE = (
    PROCESSED_DIR
    / "step36_environmental_source_coverage_summary.csv"
)

STATUS_FILE = (
    PROCESSED_DIR
    / "step36_environmental_source_date_inventory_status.json"
)


# ======================================================================
# EXPECTED TARGET COUNT
# ======================================================================

EXPECTED_TARGETS = 75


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
        "uo",
        "vo",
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
# HELPERS
# ======================================================================

def normalize_name(value):
    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def find_name(names, aliases):

    mapping = {
        normalize_name(name): name
        for name in names
    }

    for alias in aliases:

        key = normalize_name(alias)

        if key in mapping:

            return mapping[key]

    return None


def print_line():
    print("-" * 70)


def parse_filename_date(path):

    """
    Extract a REAL date from the filename when it is explicitly present.

    Examples:
        AQUA_MODIS.20260813T123500...
        something_20260813.nc

    This is source metadata, not a guessed date.
    """

    name = path.name


    # --------------------------------------------------------------
    # YYYYMMDDTHHMMSS
    # --------------------------------------------------------------

    match = re.search(
        r"(?<!\d)"
        r"(\d{8})"
        r"[Tt]"
        r"(\d{6})"
        r"(?!\d)",
        name,
    )


    if match:

        try:

            parsed = pd.to_datetime(
                match.group(1)
                + match.group(2),
                format="%Y%m%d%H%M%S",
                utc=True,
            )

            return pd.Timestamp(
                parsed
            ).normalize()

        except Exception:
            pass


    # --------------------------------------------------------------
    # YYYYMMDD
    # --------------------------------------------------------------

    match = re.search(
        r"(?<!\d)"
        r"(\d{8})"
        r"(?!\d)",
        name,
    )


    if match:

        try:

            parsed = pd.to_datetime(
                match.group(1),
                format="%Y%m%d",
                utc=True,
            )

            return pd.Timestamp(
                parsed
            ).normalize()

        except Exception:
            pass


    return pd.NaT


def identify_feature(path):

    """
    Conservative feature identification.

    First inspect parent directory names, then filename.
    """

    name = path.name.lower()

    parents = [
        parent.name.lower()
        for parent in path.parents
    ]


    # --------------------------------------------------------------
    # CHLOROPHYLL
    # --------------------------------------------------------------

    if any(
        (
            "chlorophyll" in parent
            or parent == "chlor"
        )
        for parent in parents
    ):

        return "chlorophyll"


    if any(
        token in name
        for token in [
            "chlorophyll",
            "chlor_a",
            "chlor",
            "chl_",
        ]
    ):

        return "chlorophyll"


    # --------------------------------------------------------------
    # TURBIDITY
    # --------------------------------------------------------------

    if any(
        (
            "turbidity" in parent
            or "kd490" in parent
            or "kd_490" in parent
        )
        for parent in parents
    ):

        return "Kd_490"


    if any(
        token in name
        for token in [
            "turbidity",
            "kd490",
            "kd_490",
        ]
    ):

        return "Kd_490"


    # --------------------------------------------------------------
    # CURRENTS
    # --------------------------------------------------------------

    if any(
        (
            "currents" in parent
            or parent == "current"
        )
        for parent in parents
    ):

        return "current_speed"


    if any(
        token in name
        for token in [
            "current",
            "currents",
        ]
    ):

        return "current_speed"


    # --------------------------------------------------------------
    # SST
    # --------------------------------------------------------------

    if any(
        (
            parent == "sst"
            or "sea_surface" in parent
        )
        for parent in parents
    ):

        return "sst"


    if any(
        token in name
        for token in [
            "sst",
            "sea_surface",
        ]
    ):

        return "sst"


    return None


def discover_netcdf_files():

    found = []
    seen = set()

    for directory in SOURCE_DIRECTORIES:

        if not directory.exists():
            continue

        try:
            candidates = directory.rglob("*")
        except Exception:
            continue

        for path in candidates:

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
                key = str(path).lower()

            if key in seen:
                continue

            seen.add(key)

            feature = identify_feature(path)

            if feature is None:
                continue

            found.append(path)

    return sorted(
        found,
        key=lambda p: str(p).lower()
    )


def find_lat_name(ds):

    names = (
        list(ds.coords)
        + list(ds.variables)
    )

    return find_name(
        names,
        LAT_ALIASES
    )


def find_lon_name(ds):

    names = (
        list(ds.coords)
        + list(ds.variables)
    )

    return find_name(
        names,
        LON_ALIASES
    )


def find_time_name(ds):

    names = (
        list(ds.coords)
        + list(ds.variables)
    )

    return find_name(
        names,
        TIME_ALIASES
    )


def find_feature_name(
    ds,
    feature,
):

    return find_name(
        list(ds.data_vars),
        FEATURE_ALIASES[feature],
    )


def safe_numeric_range(values):

    try:

        array = np.asarray(
            values,
            dtype=float
        )

        array = array[
            np.isfinite(array)
        ]

        if array.size == 0:
            return np.nan, np.nan

        return (
            float(array.min()),
            float(array.max()),
        )

    except Exception:

        return np.nan, np.nan


def parse_target_date(value):

    parsed = pd.to_datetime(
        value,
        errors="coerce",
        utc=True,
    )

    if pd.isna(parsed):
        return pd.NaT

    return pd.Timestamp(
        parsed
    ).normalize()


def discover_target_dates():

    print()
    print(
        "1. CHECKING STEP 32 TARGET TEMPORAL PROVENANCE"
    )
    print_line()


    if not STEP32_FILE.exists():

        raise FileNotFoundError(
            f"Step 32 provenance file not found:\n"
            f"{STEP32_FILE}"
        )


    provenance = pd.read_csv(
        STEP32_FILE
    )


    print(
        f"Rows in Step 32 provenance: "
        f"{len(provenance):,}"
    )


    required = [
        "target_row",
        "source_date_value",
        "source_date_parseable",
    ]


    missing = [
        column
        for column in required
        if column not in provenance.columns
    ]


    if missing:

        raise ValueError(
            "Step 32 is missing required columns:\n"
            + "\n".join(missing)
        )


    target_dates = {}


    for _, row in provenance.iterrows():

        flag = str(
            row[
                "source_date_parseable"
            ]
        ).strip().lower()


        if flag not in {
            "true",
            "1",
            "yes",
        }:

            continue


        try:

            target_row = int(
                row[
                    "target_row"
                ]
            )

        except Exception:

            continue


        parsed = parse_target_date(
            row[
                "source_date_value"
            ]
        )


        if pd.isna(parsed):
            continue


        target_dates.setdefault(
            target_row,
            set()
        )


        target_dates[
            target_row
        ].add(parsed)


    return (
        provenance,
        target_dates
    )


# ======================================================================
# SOURCE INSPECTION
# ======================================================================

def inspect_source(
    path,
    feature,
):

    result = {

        "feature": feature,

        "source_file":
            path.name,

        "source_path":
            str(path),

        "filename_date":
            str(
                parse_filename_date(
                    path
                )
            ),

        "opened":
            False,

        "latitude_variable":
            "",

        "longitude_variable":
            "",

        "time_variable":
            "",

        "feature_variable":
            "",

        "latitude_dimensions":
            "",

        "longitude_dimensions":
            "",

        "feature_dimensions":
            "",

        "grid_type":
            "",

        "time_count":
            0,

        "source_date_count":
            0,

        "source_dates":
            "",

        "minimum_date":
            "",

        "maximum_date":
            "",

        "latitude_min":
            np.nan,

        "latitude_max":
            np.nan,

        "longitude_min":
            np.nan,

        "longitude_max":
            np.nan,

        "date_source":
            "",

        "status":
            "",

        "error":
            "",
    }


    if xr is None:

        result[
            "status"
        ] = "XARRAY_NOT_INSTALLED"

        return result


    try:

        with xr.open_dataset(
            path,
            decode_times=True,
        ) as ds:

            result[
                "opened"
            ] = True


            lat_name = (
                find_lat_name(ds)
            )


            lon_name = (
                find_lon_name(ds)
            )


            time_name = (
                find_time_name(ds)
            )


            feature_name = (
                find_feature_name(
                    ds,
                    feature
                )
            )


            if lat_name is not None:

                result[
                    "latitude_variable"
                ] = str(
                    lat_name
                )


                result[
                    "latitude_dimensions"
                ] = ",".join(
                    ds[
                        lat_name
                    ].dims
                )


                lat_min, lat_max = (
                    safe_numeric_range(
                        ds[
                            lat_name
                        ].values
                    )
                )


                result[
                    "latitude_min"
                ] = lat_min


                result[
                    "latitude_max"
                ] = lat_max


            if lon_name is not None:

                result[
                    "longitude_variable"
                ] = str(
                    lon_name
                )


                result[
                    "longitude_dimensions"
                ] = ",".join(
                    ds[
                        lon_name
                    ].dims
                )


                lon_min, lon_max = (
                    safe_numeric_range(
                        ds[
                            lon_name
                        ].values
                    )
                )


                result[
                    "longitude_min"
                ] = lon_min


                result[
                    "longitude_max"
                ] = lon_max


            if time_name is not None:

                result[
                    "time_variable"
                ] = str(
                    time_name
                )


                result[
                    "time_count"
                ] = int(
                    np.asarray(
                        ds[
                            time_name
                        ].values
                    ).size
                )


            if feature_name is not None:

                result[
                    "feature_variable"
                ] = str(
                    feature_name
                )


                result[
                    "feature_dimensions"
                ] = ",".join(
                    ds[
                        feature_name
                    ].dims
                )


            # ----------------------------------------------------------
            # GRID TYPE
            # ----------------------------------------------------------

            if (
                lat_name is not None
                and
                lon_name is not None
            ):

                lat_ndim = (
                    np.asarray(
                        ds[
                            lat_name
                        ].values
                    ).ndim
                )


                lon_ndim = (
                    np.asarray(
                        ds[
                            lon_name
                        ].values
                    ).ndim
                )


                if (
                    lat_ndim == 1
                    and
                    lon_ndim == 1
                ):

                    result[
                        "grid_type"
                    ] = "REGULAR_1D_GRID"


                elif (
                    lat_ndim == 2
                    and
                    lon_ndim == 2
                ):

                    result[
                        "grid_type"
                    ] = "2D_SWATH_GRID"


                else:

                    result[
                        "grid_type"
                    ] = (
                        "OTHER"
                    )


            # ----------------------------------------------------------
            # REAL SOURCE DATES
            # ----------------------------------------------------------

            source_dates = []


            if time_name is not None:

                try:

                    values = pd.to_datetime(
                        ds[
                            time_name
                        ].values,
                        errors="coerce",
                        utc=True,
                    )


                    for value in values:

                        if pd.isna(value):
                            continue


                        source_dates.append(
                            pd.Timestamp(
                                value
                            ).normalize()
                        )

                except Exception:

                    pass


            filename_date = (
                parse_filename_date(
                    path
                )
            )


            if (
                not source_dates
                and
                pd.notna(
                    filename_date
                )
            ):

                source_dates = [
                    filename_date
                ]

                result[
                    "date_source"
                ] = (
                    "FILENAME_ACQUISITION_TIMESTAMP"
                )

            elif source_dates:

                result[
                    "date_source"
                ] = (
                    "NETCDF_TIME_VARIABLE"
                )


            # ----------------------------------------------------------
            # UNIQUE DATES
            # ----------------------------------------------------------

            source_dates = sorted(
                set(
                    source_dates
                )
            )


            result[
                "source_date_count"
            ] = len(
                source_dates
            )


            if source_dates:

                result[
                    "source_dates"
                ] = ";".join(
                    str(
                        value.date()
                    )
                    for value in source_dates
                )


                result[
                    "minimum_date"
                ] = str(
                    source_dates[0].date()
                )


                result[
                    "maximum_date"
                ] = str(
                    source_dates[-1].date()
                )


            # ----------------------------------------------------------
            # FINAL SOURCE STATUS
            # ----------------------------------------------------------

            if (
                lat_name is None
                or
                lon_name is None
            ):

                result[
                    "status"
                ] = "MISSING_COORDINATES"

            elif feature_name is None:

                result[
                    "status"
                ] = "MISSING_FEATURE_VARIABLE"

            elif not source_dates:

                result[
                    "status"
                ] = "NO_REAL_DATE"

            else:

                result[
                    "status"
                ] = "VALID_SOURCE"


    except Exception as exc:

        result[
            "error"
        ] = str(exc)

        result[
            "status"
        ] = "SOURCE_ERROR"


    return result


# ======================================================================
# SOURCE DATE SET
# ======================================================================

def source_dates_from_inventory(
    inventory_row,
):

    text = str(
        inventory_row[
            "source_dates"
        ]
    )


    if (
        not text
        or
        text.lower() == "nan"
    ):

        return set()


    result = set()


    for item in text.split(";"):

        parsed = pd.to_datetime(
            item.strip(),
            errors="coerce",
            utc=True,
        )


        if pd.isna(parsed):
            continue


        result.add(
            pd.Timestamp(
                parsed
            ).normalize()
        )


    return result


# ======================================================================
# TARGET COVERAGE TABLE
# ======================================================================

def build_target_coverage(
    provenance,
    target_dates,
    inventory_df,
):

    print()
    print(
        "5. COMPARING REAL TARGET DATES "
        "WITH REAL ENVIRONMENTAL DATES"
    )
    print_line()


    rows = []


    # --------------------------------------------------------------
    # Build a source list for each feature.
    # --------------------------------------------------------------

    sources_by_feature = {
        feature: []
        for feature in FEATURES
    }


    for index, source in inventory_df.iterrows():

        feature = source[
            "feature"
        ]


        if feature in sources_by_feature:

            sources_by_feature[
                feature
            ].append(
                (
                    index,
                    source_dates_from_inventory(
                        source
                    )
                )
            )


    # --------------------------------------------------------------
    # Target rows come directly from Step 32.
    # target_row in Step 32 is 1-based.
    # --------------------------------------------------------------

    all_targets = set(
        range(
            1,
            EXPECTED_TARGETS + 1
        )
    )


    for target_row in sorted(
        all_targets
    ):

        dates = target_dates.get(
            target_row,
            set()
        )


        if dates:

            target_date_values = sorted(
                dates
            )

        else:

            target_date_values = [
                pd.NaT
            ]


        for target_date in (
            target_date_values
        ):

            for feature in FEATURES:

                feature_sources = (
                    sources_by_feature[
                        feature
                    ]
                )


                matching_sources = []


                if pd.notna(
                    target_date
                ):

                    for (
                        source_index,
                        source_dates
                    ) in feature_sources:

                        if target_date in source_dates:

                            matching_sources.append(
                                source_index
                            )


                rows.append(
                    {
                        "target_row":
                            target_row,

                        "target_date":
                            (
                                str(
                                    target_date.date()
                                )
                                if pd.notna(
                                    target_date
                                )
                                else ""
                            ),

                        "feature":
                            feature,

                        "source_files_available":
                            len(
                                feature_sources
                            ),

                        "sources_with_same_date":
                            len(
                                matching_sources
                            ),

                        "same_date_available":
                            bool(
                                len(
                                    matching_sources
                                ) > 0
                            ),

                        "matching_source_file_count":
                            len(
                                matching_sources
                            ),
                    }
                )


    coverage_df = pd.DataFrame(
        rows
    )


    return coverage_df


# ======================================================================
# SUMMARY
# ======================================================================

def build_summary(
    inventory_df,
    coverage_df,
    target_dates,
):

    rows = []


    for feature in FEATURES:

        feature_inventory = (
            inventory_df[
                inventory_df[
                    "feature"
                ]
                ==
                feature
            ]
        )


        feature_coverage = (
            coverage_df[
                coverage_df[
                    "feature"
                ]
                ==
                feature
            ]
        )


        real_target_count = len(
            target_dates
        )


        same_date_count = int(
            feature_coverage[
                "same_date_available"
            ]
            .groupby(
                feature_coverage[
                    "target_row"
                ]
            )
            .any()
            .sum()
        )


        no_date_target_count = (
            EXPECTED_TARGETS
            -
            len(
                set(
                    target_dates.keys()
                )
            )
        )


        rows.append(
            {
                "feature":
                    feature,

                "source_file_count":
                    int(
                        len(
                            feature_inventory
                        )
                    ),

                "targets_with_real_dates":
                    int(
                        real_target_count
                    ),

                "targets_with_at_least_one_same_date_source":
                    int(
                        same_date_count
                    ),

                "targets_without_real_dates":
                    int(
                        no_date_target_count
                    ),

                "sources_with_real_dates":
                    int(
                        (
                            feature_inventory[
                                "source_date_count"
                            ]
                            > 0
                        ).sum()
                    ),

                "sources_without_real_dates":
                    int(
                        (
                            feature_inventory[
                                "source_date_count"
                            ]
                            == 0
                        ).sum()
                    ),
            }
        )


    return pd.DataFrame(
        rows
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 70)
    print(
        "SARGAWATCH STEP 36"
    )
    print(
        "ENVIRONMENTAL SOURCE DATE + "
        "SPATIAL COVERAGE INVENTORY"
    )
    print("=" * 70)


    print()
    print(
        "SCIENTIFIC SAFETY MODE"
    )
    print(
        "  Investigation only"
    )
    print(
        "  No labels created"
    )
    print(
        "  No negative labels created"
    )
    print(
        "  No environmental values assigned"
    )
    print(
        "  No dates created"
    )
    print(
        "  No dates guessed"
    )
    print(
        "  No imputation"
    )
    print(
        "  No interpolation"
    )
    print(
        "  No ML training"
    )


    if xr is None:

        print()
        print(
            "[ERROR] xarray is not installed."
        )

        print(
            "Run:"
        )

        print(
            "pip install xarray netcdf4"
        )

        return 1


    # ==================================================================
    # STEP 1
    # ==================================================================

    (
        provenance,
        target_dates
    ) = discover_target_dates()


    print()
    print(
        "Targets with real dates: "
        f"{len(target_dates)}/{EXPECTED_TARGETS}"
    )


    total_target_date_candidates = sum(
        len(values)
        for values in target_dates.values()
    )


    print(
        "Real target-date candidates: "
        f"{total_target_date_candidates}"
    )


    # ==================================================================
    # STEP 2
    # ==================================================================

    print()
    print(
        "2. DISCOVERING ENVIRONMENTAL NETCDF SOURCES"
    )
    print_line()


    files = (
        discover_netcdf_files()
    )


    print(
        f"Feature-aware NetCDF files found: "
        f"{len(files):,}"
    )


    feature_counts = {
        feature: 0
        for feature in FEATURES
    }


    for path in files:

        feature = identify_feature(
            path
        )

        if feature is not None:

            feature_counts[
                feature
            ] += 1


    for feature in FEATURES:

        print(
            f"{feature:<18}: "
            f"{feature_counts[feature]} files"
        )


    # ==================================================================
    # STEP 3
    # ==================================================================

    print()
    print(
        "3. INSPECTING REAL ENVIRONMENTAL SOURCES"
    )
    print_line()


    inventory_rows = []


    for number, path in enumerate(
        files,
        start=1,
    ):

        feature = identify_feature(
            path
        )


        if feature is None:
            continue


        print()
        print(
            f"[{number}/{len(files)}] "
            f"{feature}: "
            f"{path.name}"
        )


        result = inspect_source(
            path,
            feature,
        )


        inventory_rows.append(
            result
        )


        print(
            f"  status       : "
            f"{result['status']}"
        )

        print(
            f"  grid type    : "
            f"{result['grid_type']}"
        )

        print(
            f"  time variable: "
            f"{result['time_variable'] or 'NONE'}"
        )

        print(
            f"  feature var  : "
            f"{result['feature_variable'] or 'NONE'}"
        )

        print(
            f"  date count   : "
            f"{result['source_date_count']}"
        )

        print(
            f"  date range   : "
            f"{result['minimum_date']} "
            f"to "
            f"{result['maximum_date']}"
        )

        print(
            f"  lat range    : "
            f"{result['latitude_min']} "
            f"to "
            f"{result['latitude_max']}"
        )

        print(
            f"  lon range    : "
            f"{result['longitude_min']} "
            f"to "
            f"{result['longitude_max']}"
        )


    inventory_df = pd.DataFrame(
        inventory_rows
    )


    # ==================================================================
    # STEP 4 SAVE INVENTORY
    # ==================================================================

    print()
    print(
        "4. SAVING ENVIRONMENTAL SOURCE INVENTORY"
    )
    print_line()


    inventory_df.to_csv(
        INVENTORY_FILE,
        index=False,
    )


    print(
        f"[SAVED] {INVENTORY_FILE}"
    )


    # ==================================================================
    # STEP 5 COVERAGE
    # ==================================================================

    coverage_df = (
        build_target_coverage(
            provenance,
            target_dates,
            inventory_df,
        )
    )


    coverage_df.to_csv(
        TARGET_COVERAGE_FILE,
        index=False,
    )


    print(
        f"[SAVED] {TARGET_COVERAGE_FILE}"
    )


    # ==================================================================
    # STEP 6 SUMMARY
    # ==================================================================

    print()
    print(
        "6. BUILDING ENVIRONMENTAL "
        "COVERAGE SUMMARY"
    )
    print_line()


    summary_df = (
        build_summary(
            inventory_df,
            coverage_df,
            target_dates,
        )
    )


    print(
        summary_df.to_string(
            index=False
        )
    )


    summary_df.to_csv(
        SUMMARY_FILE,
        index=False,
    )


    print()
    print(
        f"[SAVED] {SUMMARY_FILE}"
    )


    # ==================================================================
    # STEP 7 HUMAN-READABLE DIAGNOSTIC
    # ==================================================================

    print()
    print(
        "7. TARGET-DATE COVERAGE DIAGNOSTIC"
    )
    print_line()


    for feature in FEATURES:

        subset = coverage_df[
            coverage_df[
                "feature"
            ]
            ==
            feature
        ]


        target_same_date = (
            subset
            .groupby(
                "target_row"
            )[
                "same_date_available"
            ]
            .any()
        )


        same_date_targets = int(
            target_same_date.sum()
        )


        print()
        print(
            f"{feature}:"
        )

        print(
            f"  Targets with "
            f"same-date source: "
            f"{same_date_targets}/"
            f"{EXPECTED_TARGETS}"
        )


        if same_date_targets == 0:

            print(
                "  RESULT: NO same-date "
                "environmental source found."
            )

        elif same_date_targets < len(
            target_dates
        ):

            print(
                "  RESULT: PARTIAL same-date "
                "environmental coverage."
            )

        else:

            print(
                "  RESULT: Same-date coverage "
                "exists for all dated targets."
            )


    # ==================================================================
    # STEP 8 SAFETY CHECK
    # ==================================================================

    print()
    print(
        "8. SCIENTIFIC SAFETY CHECK"
    )
    print_line()


    print(
        "[PASS] No environmental values were assigned."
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
        "[PASS] No dates were guessed."
    )

    print(
        "[PASS] No interpolation was performed."
    )

    print(
        "[PASS] No imputation was performed."
    )

    print(
        "[PASS] No ML model was trained."
    )


    # ==================================================================
    # STEP 9 STATUS
    # ==================================================================

    valid_source_count = int(
        (
            inventory_df[
                "status"
            ]
            ==
            "VALID_SOURCE"
        ).sum()
    )


    source_with_dates_count = int(
        (
            inventory_df[
                "source_date_count"
            ]
            >
            0
        ).sum()
    )


    status = {

        "step":
            36,

        "step_name":
            "ENVIRONMENTAL_SOURCE_DATE_SPATIAL_COVERAGE_INVENTORY",

        "target_count":
            EXPECTED_TARGETS,

        "targets_with_real_dates":
            len(target_dates),

        "real_target_date_candidates":
            total_target_date_candidates,

        "netcdf_files_discovered":
            len(files),

        "valid_environmental_sources":
            valid_source_count,

        "sources_with_real_dates":
            source_with_dates_count,

        "values_assigned":
            0,

        "labels_created":
            False,

        "negative_labels_created":
            False,

        "dates_created":
            False,

        "dates_guessed":
            False,

        "environmental_values_created":
            False,

        "imputation":
            False,

        "interpolation":
            False,

        "nearest_neighbour_ml_filling":
            False,

        "step28_modified":
            False,

        "step31_modified":
            False,

        "ml_training_performed":
            False,

        "inventory_file":
            str(INVENTORY_FILE),

        "target_coverage_file":
            str(TARGET_COVERAGE_FILE),

        "summary_file":
            str(SUMMARY_FILE),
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
        "STEP 36 FINAL SCIENTIFIC STATUS"
    )
    print("=" * 70)


    print(
        f"Targets investigated       : "
        f"{EXPECTED_TARGETS}"
    )


    print(
        f"Targets with real dates    : "
        f"{len(target_dates)}"
    )


    print(
        f"NetCDF sources discovered  : "
        f"{len(files)}"
    )


    print(
        f"Valid environmental sources: "
        f"{valid_source_count}"
    )


    print(
        f"Sources with real dates    : "
        f"{source_with_dates_count}"
    )


    print(
        "Environmental values assigned: 0"
    )


    print(
        "Labels created               : NO"
    )


    print(
        "Negative labels created     : NO"
    )


    print(
        "Dates guessed               : NO"
    )


    print(
        "Synthetic values            : NO"
    )


    print(
        "Interpolation               : NO"
    )


    print(
        "Imputation                  : NO"
    )


    print(
        "ML training                 : NO"
    )


    print()
    print(
        "IMPORTANT:"
    )


    print(
        "Step 36 is investigation only."
    )


    print(
        "Its purpose is to identify exactly"
    )


    print(
        "which real environmental sources"
    )


    print(
        "can support the real target dates."
    )


    print()
    print(
        "NEXT:"
    )


    print(
        "Use the Step 36 output before modifying"
    )


    print(
        "Step 31 again."
    )


    print("=" * 70)
    print(
        "STEP 36 COMPLETE"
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