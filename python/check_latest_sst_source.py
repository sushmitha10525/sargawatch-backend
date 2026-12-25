"""
======================================================================
SARGAWATCH - STEP 1B
NOAA SST SOURCE DATE CHECKER
======================================================================

Purpose:
    Check the latest REAL NOAA OISST v2.1 observation.

This file ONLY checks the source.

NO:
    - downloading
    - processing
    - interpolation
    - imputation
    - averaging
    - resampling
    - synthetic values
    - modification of existing SST data
======================================================================
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from io import StringIO

import pandas as pd
import requests


# =====================================================================
# NOAA ERDDAP
# =====================================================================

ERDDAP_BASE_URL = (
    "https://coastwatch.pfeg.noaa.gov/erddap"
)

NRT_DATASET = (
    "ncdcOisst21NrtAgg"
)

FINAL_DATASET = (
    "ncdcOisst21Agg"
)


# =====================================================================
# UTF-8
# =====================================================================

try:
    sys.stdout.reconfigure(
        encoding="utf-8"
    )

    sys.stderr.reconfigure(
        encoding="utf-8"
    )

except Exception:
    pass


# =====================================================================
# UTC
# =====================================================================

def utc_now():

    return datetime.now(
        timezone.utc
    )


# =====================================================================
# METADATA
# =====================================================================

def get_dataset_metadata(
    dataset_id: str
):

    url = (
        f"{ERDDAP_BASE_URL}/info/"
        f"{dataset_id}/index.csv"
    )

    print(
        f"\nChecking NOAA dataset: {dataset_id}"
    )

    print(
        f"Metadata URL: {url}"
    )

    response = requests.get(
        url,
        timeout=60
    )

    response.raise_for_status()

    metadata = pd.read_csv(
        StringIO(
            response.content.decode(
                "ISO-8859-1"
            )
        )
    )

    metadata.columns = (
        metadata.columns
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(
            " ",
            "_",
            regex=False
        )
    )

    return metadata


# =====================================================================
# GET EXACT LATEST SOURCE TIMESTAMP
# =====================================================================

def get_latest_timestamp(
    dataset_id: str
):

    metadata = get_dataset_metadata(
        dataset_id
    )

    required = [
        "row_type",
        "variable_name",
        "attribute_name",
        "value",
    ]

    for column in required:

        if column not in metadata.columns:

            raise RuntimeError(
                f"Required NOAA metadata column missing: {column}"
            )

    matches = metadata[
        (
            metadata["row_type"]
            .astype(str)
            .str.lower()
            == "attribute"
        )
        &
        (
            metadata["variable_name"]
            .astype(str)
            .str.lower()
            == "nc_global"
        )
        &
        (
            metadata["attribute_name"]
            .astype(str)
            .str.lower()
            == "time_coverage_end"
        )
    ]

    if matches.empty:

        raise RuntimeError(
            "NOAA time_coverage_end was not found."
        )

    raw_timestamp = (
        matches.iloc[0]["value"]
    )

    if pd.isna(
        raw_timestamp
    ):

        raise RuntimeError(
            "NOAA returned an empty time_coverage_end."
        )

    timestamp = str(
        raw_timestamp
    ).strip()

    if not timestamp:

        raise RuntimeError(
            "NOAA returned an empty time_coverage_end."
        )

    latest = pd.to_datetime(
        timestamp,
        utc=True
    )

    # ---------------------------------------------------------------
    # Future-date protection
    # ---------------------------------------------------------------

    now = pd.Timestamp(
        utc_now()
    )

    if latest > now:

        raise RuntimeError(
            "NOAA returned a future observation: "
            f"{latest.isoformat()}"
        )

    return latest


# =====================================================================
# CHECK NOAA
# =====================================================================

def check_noaa():

    print("")
    print("=" * 70)
    print("SARGAWATCH - STEP 1B - NOAA SST")
    print("=" * 70)

    selected_dataset = None
    latest_timestamp = None

    # ---------------------------------------------------------------
    # NRT
    # ---------------------------------------------------------------

    try:

        latest_timestamp = (
            get_latest_timestamp(
                NRT_DATASET
            )
        )

        selected_dataset = NRT_DATASET

        print(
            "\nNOAA NRT latest REAL observation:"
        )

        print(
            latest_timestamp.isoformat()
        )

    except Exception as nrt_error:

        print(
            "\nNRT source check failed:"
        )

        print(
            nrt_error
        )

        print(
            "\nTrying NOAA FINAL..."
        )

        # -----------------------------------------------------------
        # FINAL
        # -----------------------------------------------------------

        try:

            latest_timestamp = (
                get_latest_timestamp(
                    FINAL_DATASET
                )
            )

            selected_dataset = FINAL_DATASET

            print(
                "\nNOAA FINAL latest REAL observation:"
            )

            print(
                latest_timestamp.isoformat()
            )

        except Exception as final_error:

            print(
                "\nERROR: Both NOAA source checks failed."
            )

            print(
                "NRT:",
                nrt_error
            )

            print(
                "FINAL:",
                final_error
            )

            print(
                "\nSARGAWATCH_RESULT=FAILED"
            )

            sys.exit(1)

    # ---------------------------------------------------------------
    # FINAL RESULT
    # ---------------------------------------------------------------

    print("")
    print("=" * 70)
    print("NOAA SST SOURCE CHECK SUCCESS")
    print("=" * 70)

    print(
        "Source dataset:",
        selected_dataset
    )

    print(
        "Latest REAL observation:",
        latest_timestamp.isoformat()
    )

    print(
        "Future observation accepted: NO"
    )

    print(
        "Download performed: NO"
    )

    print(
        "Processing performed: NO"
    )

    print(
        "Interpolation: NO"
    )

    print(
        "Imputation: NO"
    )

    print(
        "Synthetic values: NO"
    )

    print(
        "Spatial averaging: NO"
    )

    print(
        "Resampling: NO"
    )

    print(
        "\nSARGAWATCH_RESULT=NOAA_SST_SOURCE_DATE_PASS"
    )


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    check_noaa()