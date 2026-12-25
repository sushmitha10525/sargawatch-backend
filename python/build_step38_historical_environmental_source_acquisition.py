"""
======================================================================
SARGAWATCH STEP 38
HISTORICAL ENVIRONMENTAL SOURCE ACQUISITION
======================================================================

PURPOSE
-------
Determine which REAL historical environmental sources can support
the real observation dates associated with the 75 verified
Sargassum targets.

IMPORTANT SCIENTIFIC RULES
--------------------------
Step 38 is ONLY a historical source and temporal-coverage
investigation step.

This step does NOT:

    - create labels
    - create negative labels
    - modify Step 23
    - modify Step 28
    - modify Step 31
    - assign environmental values to targets
    - interpolate environmental values
    - impute missing values
    - use nearest-neighbour filling
    - convert missing values to zero
    - guess dates
    - create dates
    - modify existing dates
    - train ML models

INPUT
-----
processed_data/
    step32_target_temporal_provenance.csv

REAL ENVIRONMENTAL FEATURE FAMILIES
-----------------------------------
    SST
    chlorophyll
    current_speed
    Kd_490

VERIFIED PUBLIC HISTORICAL PERIODS
----------------------------------
SST:
    1981-09-01 to 2100-01-01

Chlorophyll:
    2002-07-04 to 2100-01-01

Current speed:
    1992-10-21 to 2018-11-21

Kd_490:
    2002-07-04 to 2022-05-31

IMPORTANT
---------
The above periods describe SOURCE COVERAGE ONLY.

They do NOT mean that an environmental observation exists
for every location and every date in those periods.

Step 39 must perform real spatial alignment.

OUTPUT
------
processed_data/
    step38_historical_environmental_source_inventory.csv

    step38_target_historical_coverage.csv

    step38_historical_source_status.json

    step38_historical_sources/

No target environmental values are inserted.
======================================================================
"""

from pathlib import Path
import json
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests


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

OUTPUT_DIR = (
    PROCESSED_DIR
    / "step38_historical_sources"
)

INVENTORY_FILE = (
    PROCESSED_DIR
    / "step38_historical_environmental_source_inventory.csv"
)

TARGET_COVERAGE_FILE = (
    PROCESSED_DIR
    / "step38_target_historical_coverage.csv"
)

STATUS_FILE = (
    PROCESSED_DIR
    / "step38_historical_source_status.json"
)


# ======================================================================
# FEATURES
# ======================================================================

FEATURES = [
    "sst",
    "chlorophyll",
    "current_speed",
    "Kd_490",
]


# ======================================================================
# EXPECTED TARGET COUNT
# ======================================================================

EXPECTED_TARGETS = 75


# ======================================================================
# VERIFIED HISTORICAL SOURCE PERIODS
# ======================================================================
#
# These dates describe source availability only.
#
# They DO NOT create observations.
# They DO NOT imply spatial coverage.
# They DO NOT assign values to targets.
# ======================================================================

SOURCE_PERIODS = {

    "sst": {
        "start": pd.Timestamp(
            "1981-09-01",
            tz="UTC",
        ),
        "end": pd.Timestamp(
            "2100-01-01",
            tz="UTC",
        ),
    },

    "chlorophyll": {
        "start": pd.Timestamp(
            "2002-07-04",
            tz="UTC",
        ),
        "end": pd.Timestamp(
            "2100-01-01",
            tz="UTC",
        ),
    },

    "current_speed": {
        "start": pd.Timestamp(
            "1992-10-21",
            tz="UTC",
        ),
        "end": pd.Timestamp(
            "2018-11-21",
            tz="UTC",
        ),
    },

    "Kd_490": {
        "start": pd.Timestamp(
            "2002-07-04",
            tz="UTC",
        ),
        "end": pd.Timestamp(
            "2022-05-31",
            tz="UTC",
        ),
    },
}


# ======================================================================
# PUBLIC ERDDAP SOURCES
# ======================================================================

ERDDAP_SOURCES = {

    "sst": {
        "server":
            "https://coastwatch.pfeg.noaa.gov/erddap",

        "dataset":
            "ncdcOisst21Agg",

        "description":
            "NOAA OISST v2.1 daily SST",
    },

    "chlorophyll": {
        "server":
            "https://oceanwatch.pifsc.noaa.gov/erddap",

        "dataset":
            "OceanWatch_aqua_chla_monthly",

        "description":
            "Aqua MODIS chlorophyll-a",
    },

    "current_speed": {
        "server":
            "https://oceanwatch.pifsc.noaa.gov/erddap",

        "dataset":
            "yearly_336c_0b32_9cd3",

        "description":
            "OSCAR surface currents",
    },

    "Kd_490": {
        "server":
            "https://oceanwatch.pifsc.noaa.gov/erddap",

        "dataset":
            "aqua_kd490_1d_2018_0",

        "description":
            "Aqua MODIS Kd_490",
    },
}


# ======================================================================
# LOCAL SOURCE FILES
# ======================================================================

LOCAL_FEATURE_FILES = {

    "sst": [

        PROCESSED_DIR
        / "sargawatch_grid_sst.csv",

        PROCESSED_DIR
        / "sst_clean.csv",

        DATASETS_DIR
        / "sst"
        / "sst.day.mean.2026.nc",
    ],

    "chlorophyll": [

        PROCESSED_DIR
        / "sargawatch_grid_chlorophyll.csv",

        PROCESSED_DIR
        / "chlorophyll_clean.csv",
    ],

    "current_speed": [

        PROCESSED_DIR
        / "sargawatch_grid_currents.csv",

        DATASETS_DIR
        / "currents"
        / "indian_ocean_currents.nc",

        PROCESSED_DIR
        / "indian_ocean_currents_processed.nc",
    ],

    "Kd_490": [

        PROCESSED_DIR
        / "sargawatch_grid_turbidity.csv",

        DATASETS_DIR
        / "turbidity",

        PROCESSED_DIR
        / "indian_ocean_turbidity_processed.nc",
    ],
}


# ======================================================================
# HTTP CONFIGURATION
# ======================================================================

REQUEST_TIMEOUT = 60

MAX_RETRIES = 2

REQUEST_DELAY = 0.5


# ======================================================================
# DISPLAY HELPERS
# ======================================================================

def banner(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def line():

    print("-" * 70)


# ======================================================================
# COLUMN HELPERS
# ======================================================================

def normalize_name(value):

    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def find_column(df, candidates):

    normalized = {
        normalize_name(column): column
        for column in df.columns
    }

    for candidate in candidates:

        key = normalize_name(candidate)

        if key in normalized:

            return normalized[key]

    return None


# ======================================================================
# DATE PARSER
# ======================================================================

def parse_date(value):

    if pd.isna(value):

        return pd.NaT

    try:

        parsed = pd.to_datetime(
            value,
            errors="coerce",
            utc=True,
        )

        if pd.isna(parsed):

            return pd.NaT

        return parsed

    except Exception:

        return pd.NaT


# ======================================================================
# HTTP JSON REQUEST
# ======================================================================

def request_json(url):

    headers = {
        "User-Agent":
            "SARGAWATCH historical environmental source checker"
    }

    for attempt in range(
        1,
        MAX_RETRIES + 1
    ):

        try:

            response = requests.get(
                url,
                headers=headers,
                timeout=REQUEST_TIMEOUT,
            )

            response.raise_for_status()

            return response.json()

        except Exception as exc:

            print(
                f"[WARNING] Request failed "
                f"(attempt {attempt}/{MAX_RETRIES}): "
                f"{exc}"
            )

            if attempt < MAX_RETRIES:

                time.sleep(attempt)

    return None


# ======================================================================
# STEP 1
# LOAD REAL TARGET TEMPORAL PROVENANCE
# ======================================================================

def load_target_dates():

    banner(
        "1. LOADING REAL TARGET TEMPORAL PROVENANCE"
    )

    if not STEP32_FILE.exists():

        raise FileNotFoundError(
            "\nStep 32 file not found:\n"
            + str(STEP32_FILE)
        )

    df = pd.read_csv(
        STEP32_FILE,
        low_memory=False,
    )

    print(
        f"Rows in Step 32 provenance: "
        f"{len(df):,}"
    )

    required_columns = [
        "target_row",
        "source_date_value",
        "source_date_parseable",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            "\nMissing required Step 32 columns:\n"
            + "\n".join(
                missing_columns
            )
        )

    # --------------------------------------------------------------
    # Identify parseable provenance rows
    # --------------------------------------------------------------

    parseable_mask = (
        df[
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

    parseable = df.loc[
        parseable_mask
    ].copy()

    # --------------------------------------------------------------
    # Parse real dates
    # --------------------------------------------------------------

    parseable[
        "parsed_date"
    ] = parseable[
        "source_date_value"
    ].apply(
        parse_date
    )

    parseable = parseable.loc[
        parseable[
            "parsed_date"
        ].notna()
    ].copy()

    # --------------------------------------------------------------
    # Normalize to UTC calendar day
    # --------------------------------------------------------------

    parseable[
        "target_date"
    ] = (
        parseable[
            "parsed_date"
        ]
        .dt
        .normalize()
    )

    # --------------------------------------------------------------
    # Build target -> real date map
    # --------------------------------------------------------------

    date_map = {}

    invalid_target_rows = 0

    for _, row in parseable.iterrows():

        try:

            target_number = int(
                row[
                    "target_row"
                ]
            )

        except Exception:

            invalid_target_rows += 1

            continue

        target_date = row[
            "target_date"
        ]

        if pd.isna(target_date):

            continue

        date_map.setdefault(
            target_number,
            set()
        )

        date_map[
            target_number
        ].add(
            target_date
        )

    # --------------------------------------------------------------
    # Report
    # --------------------------------------------------------------

    print(
        f"Parseable real provenance rows: "
        f"{len(parseable):,}"
    )

    print(
        f"Invalid target identifiers skipped: "
        f"{invalid_target_rows}"
    )

    print(
        f"Targets with one or more real dates: "
        f"{len(date_map)}/{EXPECTED_TARGETS}"
    )

    total_dates = sum(
        len(values)
        for values in date_map.values()
    )

    print(
        f"Unique real target-date candidates: "
        f"{total_dates}"
    )

    if date_map:

        all_dates = sorted(
            {
                date
                for dates in date_map.values()
                for date in dates
            }
        )

        print(
            f"Earliest real target date: "
            f"{all_dates[0].date()}"
        )

        print(
            f"Latest real target date: "
            f"{all_dates[-1].date()}"
        )

    return df, date_map


# ======================================================================
# STEP 2
# CHECK LOCAL ENVIRONMENTAL SOURCES
# ======================================================================

def inspect_local_sources():

    banner(
        "2. CHECKING EXISTING LOCAL ENVIRONMENTAL SOURCES"
    )

    rows = []

    for feature in FEATURES:

        print()
        print(
            f"FEATURE: {feature}"
        )

        line()

        for path in LOCAL_FEATURE_FILES[
            feature
        ]:

            exists = path.exists()

            if exists:

                if path.is_file():

                    source_kind = "FILE"

                elif path.is_dir():

                    source_kind = "DIRECTORY"

                else:

                    source_kind = "OTHER"

            else:

                source_kind = "MISSING"

            print(
                f"{path.name:55}"
                f"exists={exists}"
                f" type={source_kind}"
            )

            rows.append(
                {
                    "feature":
                        feature,

                    "source_type":
                        "LOCAL",

                    "source_file":
                        str(path),

                    "exists":
                        bool(exists),

                    "status":
                        (
                            "FOUND"
                            if exists
                            else
                            "NOT_FOUND"
                        ),

                    "source_kind":
                        source_kind,
                }
            )

    return rows


# ======================================================================
# STEP 3
# CHECK PUBLIC ERDDAP SOURCE METADATA
# ======================================================================

def inspect_public_sources():

    banner(
        "3. CHECKING PUBLIC HISTORICAL SOURCE METADATA"
    )

    rows = []

    for feature in FEATURES:

        config = ERDDAP_SOURCES[
            feature
        ]

        server = config[
            "server"
        ]

        dataset = config[
            "dataset"
        ]

        url = (
            server
            + "/info/"
            + dataset
            + "/index.json"
        )

        print()
        print(
            f"FEATURE: {feature}"
        )

        line()

        print(
            f"Dataset: {dataset}"
        )

        print(
            f"Description: "
            f"{config['description']}"
        )

        print(
            f"Metadata URL: {url}"
        )

        metadata = request_json(
            url
        )

        accessible = (
            metadata is not None
        )

        if accessible:

            print(
                "[PASS] Public metadata accessible."
            )

        else:

            print(
                "[WARNING] Public metadata "
                "not accessible from this network."
            )

        source_start = (
            SOURCE_PERIODS[
                feature
            ][
                "start"
            ]
        )

        source_end = (
            SOURCE_PERIODS[
                feature
            ][
                "end"
            ]
        )

        rows.append(
            {
                "feature":
                    feature,

                "source_type":
                    "PUBLIC_ERDDAP",

                "source_file":
                    dataset,

                "server":
                    server,

                "metadata_accessible":
                    bool(accessible),

                "source_start":
                    str(
                        source_start.date()
                    ),

                "source_end":
                    str(
                        source_end.date()
                    ),

                "description":
                    config[
                        "description"
                    ],
            }
        )

        time.sleep(
            REQUEST_DELAY
        )

    return rows


# ======================================================================
# STEP 4
# COMPARE REAL TARGET DATES WITH SOURCE PERIODS
# ======================================================================

def build_target_coverage(
    date_map
):

    banner(
        "4. COMPARING REAL TARGET DATES WITH SOURCE PERIODS"
    )

    rows = []

    for target_number in range(
        1,
        EXPECTED_TARGETS + 1
    ):

        target_dates = sorted(
            date_map.get(
                target_number,
                set()
            )
        )

        for feature in FEATURES:

            source_start = (
                SOURCE_PERIODS[
                    feature
                ][
                    "start"
                ]
            )

            source_end = (
                SOURCE_PERIODS[
                    feature
                ][
                    "end"
                ]
            )

            supported = []

            unsupported = []

            for target_date in target_dates:

                # --------------------------------------------------
                # Both target_date and source periods are UTC-aware.
                # --------------------------------------------------

                if (
                    source_start
                    <= target_date
                    <= source_end
                ):

                    supported.append(
                        target_date
                    )

                else:

                    unsupported.append(
                        target_date
                    )

            rows.append(
                {
                    "target_row":
                        target_number,

                    "feature":
                        feature,

                    "real_target_date_count":
                        len(target_dates),

                    "supported_date_count":
                        len(supported),

                    "unsupported_date_count":
                        len(unsupported),

                    "source_start":
                        source_start.date(),

                    "source_end":
                        source_end.date(),

                    "supported_dates":
                        ";".join(
                            str(
                                value.date()
                            )
                            for value
                            in supported
                        ),

                    "unsupported_dates":
                        ";".join(
                            str(
                                value.date()
                            )
                            for value
                            in unsupported
                        ),

                    "source_period_support":
                        bool(
                            len(supported)
                            > 0
                        ),
                }
            )

    coverage_df = pd.DataFrame(
        rows
    )

    print()
    print(
        f"Coverage rows generated: "
        f"{len(coverage_df):,}"
    )

    return coverage_df


# ======================================================================
# STEP 5
# SOURCE YEAR SUMMARY
# ======================================================================

def build_source_year_summary(
    date_map
):

    banner(
        "5. BUILDING HISTORICAL YEAR COVERAGE SUMMARY"
    )

    all_dates = sorted(
        {
            date
            for dates in date_map.values()
            for date in dates
        }
    )

    rows = []

    for feature in FEATURES:

        start = (
            SOURCE_PERIODS[
                feature
            ][
                "start"
            ]
        )

        end = (
            SOURCE_PERIODS[
                feature
            ][
                "end"
            ]
        )

        supported_dates = [
            date
            for date in all_dates
            if (
                start
                <= date
                <= end
            )
        ]

        years = sorted(
            {
                int(
                    date.year
                )
                for date
                in supported_dates
            }
        )

        print()
        print(
            f"{feature}:"
        )

        print(
            f"  source period: "
            f"{start.date()} "
            f"to "
            f"{end.date()}"
        )

        print(
            f"  supported target dates: "
            f"{len(supported_dates)}"
        )

        print(
            f"  years: {years}"
        )

        rows.append(
            {
                "feature":
                    feature,

                "source_start":
                    start.date(),

                "source_end":
                    end.date(),

                "supported_target_date_count":
                    len(
                        supported_dates
                    ),

                "supported_years":
                    ",".join(
                        str(year)
                        for year
                        in years
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


# ======================================================================
# STEP 6
# BUILD FINAL STATUS
# ======================================================================

def build_status(
    date_map,
    local_inventory,
    public_inventory,
    coverage_df,
    year_summary_df,
):

    total_targets_with_dates = len(
        date_map
    )

    all_dates = sorted(
        {
            date
            for dates
            in date_map.values()
            for date
            in dates
        }
    )

    if all_dates:

        earliest = str(
            all_dates[
                0
            ].date()
        )

        latest = str(
            all_dates[
                -1
            ].date()
        )

    else:

        earliest = None
        latest = None

    # --------------------------------------------------------------
    # Determine which targets have at least one real date that falls
    # inside ALL FOUR SOURCE PERIODS.
    #
    # This is temporal overlap only.
    # It is NOT spatial coverage.
    # --------------------------------------------------------------

    targets_supported_by_all_features = []

    for target_number in range(
        1,
        EXPECTED_TARGETS + 1
    ):

        target_dates = date_map.get(
            target_number,
            set()
        )

        if not target_dates:

            continue

        support_all = True

        for feature in FEATURES:

            start = (
                SOURCE_PERIODS[
                    feature
                ][
                    "start"
                ]
            )

            end = (
                SOURCE_PERIODS[
                    feature
                ][
                    "end"
                ]
            )

            feature_supported = any(
                (
                    start
                    <= target_date
                    <= end
                )
                for target_date
                in target_dates
            )

            if not feature_supported:

                support_all = False

                break

        if support_all:

            targets_supported_by_all_features.append(
                target_number
            )

    # --------------------------------------------------------------
    # Count local/public inventory
    # --------------------------------------------------------------

    inventory_rows = (
        len(local_inventory)
        +
        len(public_inventory)
    )

    # --------------------------------------------------------------
    # Scientific safety declaration
    # --------------------------------------------------------------

    scientific_safety = {

        "labels_created":
            False,

        "negative_labels_created":
            False,

        "environmental_values_assigned":
            False,

        "synthetic_values_created":
            False,

        "random_values_created":
            False,

        "mean_imputation":
            False,

        "median_imputation":
            False,

        "interpolation":
            False,

        "nearest_neighbour_filling":
            False,

        "missing_to_zero":
            False,

        "dates_created":
            False,

        "dates_guessed":
            False,

        "step28_modified":
            False,

        "step31_modified":
            False,

        "ml_training":
            False,
    }

    status = {

        "step":
            38,

        "step_name":
            "HISTORICAL_ENVIRONMENTAL_SOURCE_ACQUISITION",

        "timestamp_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "input":
            str(
                STEP32_FILE
            ),

        "targets":
            EXPECTED_TARGETS,

        "targets_with_real_dates":
            int(
                total_targets_with_dates
            ),

        "earliest_real_target_date":
            earliest,

        "latest_real_target_date":
            latest,

        "targets_supported_by_all_feature_periods":
            int(
                len(
                    targets_supported_by_all_features
                )
            ),

        "target_rows_supported_by_all_features":
            [
                int(value)
                for value
                in targets_supported_by_all_features
            ],

        "source_inventory_rows":
            int(
                inventory_rows
            ),

        "coverage_rows":
            int(
                len(coverage_df)
            ),

        "source_year_summary_rows":
            int(
                len(year_summary_df)
            ),

        "scientific_safety":
            scientific_safety,

        "historical_period_overlap_only":
            True,

        "spatial_alignment_performed":
            False,

        "environmental_values_recovered":
            False,

        "next_step":
            (
                "STEP39_HISTORICAL_ENVIRONMENTAL_SPATIAL_ALIGNMENT"
            ),
    }

    return status


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 38"
        "\nHISTORICAL ENVIRONMENTAL SOURCE ACQUISITION"
    )

    print(
        """
Scientific safety mode:

  Real target dates only
  Real historical source periods only

  No labels created
  No negative labels created
  No environmental values assigned

  No imputation
  No interpolation
  No nearest-neighbour filling
  No missing -> zero

  No guessed dates
  No created dates

  Step 28 unchanged
  Step 31 unchanged

  No ML training
"""
    )

    # ==================================================================
    # 0. VALIDATE DIRECTORIES
    # ==================================================================

    banner(
        "0. CHECKING DIRECTORIES"
    )

    print(
        f"Base directory:"
    )

    print(
        BASE_DIR
    )

    print()

    print(
        f"Processed-data directory:"
    )

    print(
        PROCESSED_DIR
    )

    print()

    print(
        f"Datasets directory:"
    )

    print(
        DATASETS_DIR
    )

    # ==================================================================
    # OUTPUT DIRECTORY
    # ==================================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()

    print(
        f"[PASS] Output directory ready:"
    )

    print(
        OUTPUT_DIR
    )

    # ==================================================================
    # STEP 1
    # TARGET DATES
    # ==================================================================

    (
        _provenance,
        date_map
    ) = load_target_dates()

    # ==================================================================
    # STEP 2
    # LOCAL SOURCES
    # ==================================================================

    local_inventory = (
        inspect_local_sources()
    )

    # ==================================================================
    # STEP 3
    # PUBLIC SOURCES
    # ==================================================================

    public_inventory = (
        inspect_public_sources()
    )

    # ==================================================================
    # STEP 4
    # TARGET COVERAGE
    # ==================================================================

    coverage_df = (
        build_target_coverage(
            date_map
        )
    )

    coverage_df.to_csv(
        TARGET_COVERAGE_FILE,
        index=False,
    )

    print()

    print(
        f"[SAVED] "
        f"{TARGET_COVERAGE_FILE}"
    )

    # ==================================================================
    # STEP 5
    # YEAR SUMMARY
    # ==================================================================

    year_summary_df = (
        build_source_year_summary(
            date_map
        )
    )

    # ==================================================================
    # STEP 6
    # SAVE INVENTORY
    # ==================================================================

    banner(
        "6. SAVING HISTORICAL SOURCE INVENTORY"
    )

    inventory_df = pd.concat(
        [
            pd.DataFrame(
                local_inventory
            ),
            pd.DataFrame(
                public_inventory
            ),
        ],
        ignore_index=True,
        sort=False,
    )

    inventory_df.to_csv(
        INVENTORY_FILE,
        index=False,
    )

    print(
        f"[SAVED] "
        f"{INVENTORY_FILE}"
    )

    # ==================================================================
    # STEP 7
    # SOURCE PERIOD SUMMARY
    # ==================================================================

    banner(
        "7. HISTORICAL SOURCE PERIOD SUMMARY"
    )

    if not year_summary_df.empty:

        print(
            year_summary_df.to_string(
                index=False
            )
        )

    else:

        print(
            "No historical year summary available."
        )

    # ==================================================================
    # STEP 8
    # FINAL STATUS
    # ==================================================================

    status = build_status(
        date_map,
        local_inventory,
        public_inventory,
        coverage_df,
        year_summary_df,
    )

    with open(
        STATUS_FILE,
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            status,
            handle,
            indent=2,
            default=str,
        )

    print()

    print(
        f"[SAVED] "
        f"{STATUS_FILE}"
    )

    # ==================================================================
    # FINAL SCIENTIFIC REPORT
    # ==================================================================

    banner(
        "STEP 38 FINAL SCIENTIFIC STATUS"
    )

    print(
        f"Targets investigated             : "
        f"{EXPECTED_TARGETS}"
    )

    print(
        f"Targets with real dates           : "
        f"{status['targets_with_real_dates']}"
    )

    print(
        f"Earliest real target date         : "
        f"{status['earliest_real_target_date']}"
    )

    print(
        f"Latest real target date            : "
        f"{status['latest_real_target_date']}"
    )

    print(
        f"Targets supported by ALL "
        f"four source periods               : "
        f"{status['targets_supported_by_all_feature_periods']}"
    )

    print()

    print(
        "Environmental values assigned     : NO"
    )

    print(
        "Labels created                     : NO"
    )

    print(
        "Negative labels created            : NO"
    )

    print(
        "Dates created                      : NO"
    )

    print(
        "Dates guessed                      : NO"
    )

    print(
        "Synthetic values                   : NO"
    )

    print(
        "Random values                      : NO"
    )

    print(
        "Interpolation                      : NO"
    )

    print(
        "Mean/median imputation             : NO"
    )

    print(
        "Nearest-neighbour filling          : NO"
    )

    print(
        "Missing -> zero                    : NO"
    )

    print(
        "Step 28 modified                   : NO"
    )

    print(
        "Step 31 modified                   : NO"
    )

    print(
        "Spatial alignment                  : NO"
    )

    print(
        "Environmental recovery             : NO"
    )

    print(
        "ML training                        : NO"
    )

    print()

    # ==================================================================
    # RESULT
    # ==================================================================

    if (
        status[
            "targets_supported_by_all_feature_periods"
        ]
        > 0
    ):

        print(
            "RESULT: HISTORICAL PERIOD OVERLAP EXISTS"
        )

        print()

        print(
            "This means that at least one REAL target date"
        )

        print(
            "falls inside the historical source period"
        )

        print(
            "of all four environmental feature families."
        )

        print()

        print(
            "IMPORTANT:"
        )

        print(
            "This is TEMPORAL overlap only."
        )

        print(
            "It does NOT prove that environmental values"
        )

        print(
            "exist at the target coordinates."
        )

        print()

        print(
            "NEXT:"
        )

        print(
            "Run STEP 39 for REAL spatial alignment."
        )

    else:

        print(
            "RESULT: NO COMPLETE HISTORICAL PERIOD OVERLAP"
        )

        print()

        print(
            "Do NOT assign environmental values."
        )

        print(
            "Do NOT train ML."
        )

    # ==================================================================
    # OUTPUT FILES
    # ==================================================================

    print()

    print(
        "OUTPUT FILES"
    )

    line()

    print(
        "Inventory:"
    )

    print(
        INVENTORY_FILE
    )

    print()

    print(
        "Target historical coverage:"
    )

    print(
        TARGET_COVERAGE_FILE
    )

    print()

    print(
        "Status:"
    )

    print(
        STATUS_FILE
    )

    print()

    print(
        "Historical-source directory:"
    )

    print(
        OUTPUT_DIR
    )

    # ==================================================================
    # COMPLETE
    # ==================================================================

    print()

    print(
        "=" * 70
    )

    print(
        "STEP 38 COMPLETE"
    )

    print(
        "=" * 70
    )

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
            "\n[STOPPED] Step 38 interrupted."
        )

        sys.exit(1)

    except FileNotFoundError as exc:

        print()

        print(
            "[ERROR] Required file not found:"
        )

        print(
            str(exc)
        )

        sys.exit(1)

    except ValueError as exc:

        print()

        print(
            "[ERROR] Invalid input:"
        )

        print(
            str(exc)
        )

        sys.exit(1)

    except Exception as exc:

        print()

        print(
            "[ERROR] Step 38 failed:"
        )

        print(
            f"{type(exc).__name__}: {exc}"
        )

        sys.exit(1)