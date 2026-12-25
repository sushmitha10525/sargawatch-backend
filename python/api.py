from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import xarray as xr
import numpy as np
import os
import json
import hashlib
import secrets
from datetime import datetime, timedelta


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


app = FastAPI(
    title="SARGAWATCH API",
    description="Sargassum Bloom Detection System",
    version="1.0"
)

print("==============================================")
print("          SARGAWATCH API")
print("==============================================")
print("Starting SARGAWATCH API...")


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# CORS
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# FILE PATHS
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PREDICTION_FILE = os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_latest_full_roi_sargassum_detections.csv"
)

STATUS_FILE = os.path.join(
    BASE_DIR,
    "dataset_status.json"
)

BLOOM_MAP_FILE = os.path.join(
    BASE_DIR,
    "processed_data",
    "indian_ocean_bloom_prediction_map.png"
)



# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# HISTORICAL REAL SARGASSUM OBSERVATIONS
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
HISTORICAL_SARGASSUM_FILES = [
    os.path.join(
        BASE_DIR,
        "processed_data",
        "step100_real_sentinel2",
        "historical_20230517_WA",
        "S2B_20230517_WA_sargassum_detections.csv"
    )
]

# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# ENVIRONMENTAL DATA FILES
# STEP 43.3
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

# Authoritative Step 42 processed environmental datasets.
# This layer only locates real processed data.
# No synthetic values, interpolation, imputation,
# resampling, spatial averaging, coordinate modification,
# date fabrication, or label modification is performed.

ENVIRONMENTAL_DATA_DIR = os.path.join(
    BASE_DIR, "processed_data"
)

ENVIRONMENTAL_FILES = {

    "chlorophyll": {
        "file": "chlorophyll_clean.csv",
        "format": "csv",
        "variables": [
            "latitude",
            "longitude",
            "chlorophyll",
            "chlorophyll_normalized"
        ]
    },

    "sst": {
        "file": "indian_ocean_sst_processed.nc",
        "format": "netcdf",
        "variables": ["sst"]
    },

    "currents": {
        "file": "indian_ocean_currents_processed.nc",
        "format": "netcdf",
        "variables": [
            "uo",
            "vo",
            "current_speed",
            "current_direction",
            "source_time"
        ]
    },

    "wind": {
        "file": "indian_ocean_wind_processed.nc",
        "format": "netcdf",
        "variables": [
            "wind_speed",
            "wind_direction",
            "eastward_wind",
            "northward_wind"
        ]
    },

    "waves": {
        "file": "indian_ocean_wave_height_processed.nc",
        "format": "netcdf",
        "variables": [
            "latitude",
            "longitude",
            "time",
            "wave_height"
        ]
    },

    "salinity": {
        "file": "indian_ocean_salinity_processed.nc",
        "format": "netcdf",
        "variables": ["salinity"]
    },

    "ssh": {
        "file": "indian_ocean_ssh_processed.nc",
        "format": "netcdf",
        "variables": ["zos"]
    },

    "nutrients": {
        "file": "indian_ocean_nutrients_processed.nc",
        "format": "netcdf",
        "variables": [
            "latitude",
            "longitude",
            "nitrate",
            "phosphate",
            "silicate"
        ]
    },

    "eddy": {
        "file": "indian_ocean_eddy_processed.nc",
        "format": "netcdf",
        "variables": [
            "eddy_activity_proxy",
            "latitude",
            "longitude",
            "sea_surface_height",
            "source_time",
            "ssh_gradient_lat",
            "ssh_gradient_lon",
            "ssh_gradient_magnitude"
        ]
    },

    "turbidity": {
        "file": "indian_ocean_turbidity_processed.nc",
        "format": "netcdf",
        "variables": [
            "Kd_490",
            "latitude",
            "longitude",
            "observation_date",
            "observation_time",
            "source_file"
        ]
    }
}


def get_environmental_file(dataset_name):

    if dataset_name not in ENVIRONMENTAL_FILES:
        raise ValueError(
            f"Unknown environmental dataset: {dataset_name}"
        )

    filename = ENVIRONMENTAL_FILES[dataset_name]["file"]

    candidates = [
        os.path.join(ENVIRONMENTAL_DATA_DIR, filename),
        os.path.join(BASE_DIR, "processed_data", filename),
    ]

    for filepath in dict.fromkeys(candidates):
        if os.path.isfile(filepath):
            return filepath

    searched = "; ".join(dict.fromkeys(candidates))
    raise FileNotFoundError(
        f"Processed dataset not found. Searched: {searched}"
    )


def get_environmental_metadata():

    result = {}

    for dataset_name, config in ENVIRONMENTAL_FILES.items():
        try:
            filepath = get_environmental_file(dataset_name)
            exists = os.path.isfile(filepath)
        except FileNotFoundError:
            exists = False

        result[dataset_name] = {
            "name": dataset_name,
            "file": config["file"],
            "format": config["format"],
            "exists": exists,
            "variables": config["variables"]
        }

    return result

# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# AUTH FILES
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

USERS_FILE = os.path.join(
    BASE_DIR,
    "users.json"
)

OTP_FILE = os.path.join(
    BASE_DIR,
    "otp_data.json"
)


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# AUTH MODELS
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

class LoginRequest(BaseModel):
    identifier: str
    password: str


class PreSignupRequest(BaseModel):
    name: str
    email: str
    phone: str
    password: str
    verificationMethod: str


class IdentifierRequest(BaseModel):
    identifier: str


class OTPRequest(BaseModel):
    identifier: str
    otp: str


class ResetPasswordRequest(BaseModel):
    identifier: str
    otp: str
    newPassword: str


class FinalSignupRequest(BaseModel):
    email: str
    phone: str
    otp: str


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# HELPER FUNCTIONS
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

def hash_password(password):
    return hashlib.sha256(
        password.encode("utf-8")
    ).hexdigest()


def load_json_file(path, default):
    if not os.path.exists(path):
        return default

    try:
        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:
            return json.load(file)

    except Exception:
        return default


def save_json_file(path, data):
    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4
        )


def normalize_identifier(identifier):

    identifier = identifier.strip()

    if "@" in identifier:
        return identifier.lower()

    digits = "".join(
        character
        for character in identifier
        if character.isdigit()
    )

    if len(digits) == 10:
        return "+91" + digits

    if len(digits) > 10:
        return "+" + digits

    return identifier


def generate_token():
    return secrets.token_urlsafe(32)


def generate_otp():
    return str(
        secrets.randbelow(900000) + 100000
    )


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# HOME
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

@app.get("/")
def home():

    return {
        "project": "SARGAWATCH",
        "status": "API Running",
        "system": "Sargassum Bloom Detection System",
        "prediction_file": os.path.exists(
            PREDICTION_FILE
        )
    }


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# LOGIN
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

@app.post("/api/auth/login")
def login(request: LoginRequest):

    identifier = normalize_identifier(
        request.identifier
    )

    users = load_json_file(
        USERS_FILE,
        []
    )

    password_hash = hash_password(
        request.password
    )

    for user in users:

        user_email = normalize_identifier(
            user.get("email", "")
        )

        user_phone = normalize_identifier(
            user.get("phone", "")
        )

        if (
            identifier == user_email
            or
            identifier == user_phone
        ):

            if user.get("password") != password_hash:

                return {
                    "success": False,
                    "message": "Invalid password"
                }

            token = generate_token()

            role = user.get(
                "role",
                "user"
            )

            return {
                "success": True,
                "message": "Login successful",
                "token": token,
                "role": role,
                "identifier": identifier
            }

    return {
        "success": False,
        "message": "User not found"
    }


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# PRE SIGNUP
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

@app.post("/api/auth/pre-signup")
def pre_signup(request: PreSignupRequest):

    users = load_json_file(
        USERS_FILE,
        []
    )

    email = request.email.strip().lower()

    phone = normalize_identifier(
        request.phone
    )

    # Check existing user
    for user in users:

        if (
            user.get("email", "").lower()
            == email
        ):

            return {
                "success": False,
                "message": "Email already registered"
            }

        if (
            normalize_identifier(
                user.get("phone", "")
            )
            == phone
        ):

            return {
                "success": False,
                "message": "Phone number already registered"
            }

    # Generate OTP
    otp = generate_otp()

    otp_data = load_json_file(
        OTP_FILE,
        {}
    )

    otp_data[email] = {
        "otp": otp,
        "name": request.name,
        "email": email,
        "phone": phone,
        "password": hash_password(
            request.password
        ),
        "verificationMethod": request.verificationMethod,
        "created_at": datetime.now().isoformat()
    }

    save_json_file(
        OTP_FILE,
        otp_data
    )

    # Development mode
    print("==============================================")
    print("             SARGAWATCH OTP")
    print("==============================================")
    print("Email :", email)
    print("Phone :", phone)
    print("Method:", request.verificationMethod)
    print("OTP   :", otp)
    print("==============================================")

    return {
        "success": True,
        "message": "OTP sent successfully",
        "development_otp": otp
    }


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# VERIFY OTP
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

@app.post("/api/auth/verify-otp")
def verify_otp(request: OTPRequest):

    identifier = normalize_identifier(
        request.identifier
    )

    otp_data = load_json_file(
        OTP_FILE,
        {}
    )

    record = None

    # Search by email or phone
    for email, data in otp_data.items():

        if (
            normalize_identifier(email) == identifier
            or
            normalize_identifier(
                data.get("phone", "")
            ) == identifier
        ):

            record = data
            break

    if record is None:

        return {
            "success": False,
            "message": "OTP request not found"
        }

    if record.get("otp") != request.otp.strip():

        return {
            "success": False,
            "message": "Invalid OTP"
        }

    # OTP valid for 10 minutes
    try:

        created_at = datetime.fromisoformat(
            record["created_at"]
        )

        if datetime.now() - created_at > timedelta(
            minutes=10
        ):

            return {
                "success": False,
                "message": "OTP expired"
            }

    except Exception:
        pass

    return {
        "success": True,
        "message": "OTP verified successfully"
    }


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# FINAL SIGNUP
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

@app.post("/api/auth/final-signup")
def final_signup(request: FinalSignupRequest):

    email = request.email.strip().lower()

    phone = normalize_identifier(
        request.phone
    )

    otp_data = load_json_file(
        OTP_FILE,
        {}
    )

    record = otp_data.get(email)

    if record is None:

        return {
            "success": False,
            "message": "Signup request not found"
        }

    if record.get("otp") != request.otp.strip():

        return {
            "success": False,
            "message": "Invalid or expired OTP"
        }

    # Check OTP expiry
    try:

        created_at = datetime.fromisoformat(
            record["created_at"]
        )

        if datetime.now() - created_at > timedelta(
            minutes=10
        ):

            return {
                "success": False,
                "message": "OTP expired"
            }

    except Exception:
        pass

    users = load_json_file(
        USERS_FILE,
        []
    )

    new_user = {
        "id": len(users) + 1,
        "name": record.get(
            "name",
            "User"
        ),
        "email": email,
        "phone": phone,
        "password": record.get("password"),
        "role": "user",
        "created_at": datetime.now().isoformat()
    }

    users.append(new_user)

    save_json_file(
        USERS_FILE,
        users
    )

    # Remove OTP after successful signup
    if email in otp_data:
        del otp_data[email]

    save_json_file(
        OTP_FILE,
        otp_data
    )

    return {
        "success": True,
        "message": "Account created successfully"
    }


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# REQUEST OTP - FORGOT PASSWORD
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

@app.post("/api/auth/request-otp")
def request_otp(request: IdentifierRequest):

    identifier = normalize_identifier(
        request.identifier
    )

    users = load_json_file(
        USERS_FILE,
        []
    )

    found_user = None

    for user in users:

        if (
            normalize_identifier(
                user.get("email", "")
            ) == identifier
            or
            normalize_identifier(
                user.get("phone", "")
            ) == identifier
        ):

            found_user = user
            break

    if found_user is None:

        return {
            "success": False,
            "message": "Account not found"
        }

    otp = generate_otp()

    otp_data = load_json_file(
        OTP_FILE,
        {}
    )

    email = found_user.get(
        "email",
        ""
    ).lower()

    otp_data[email] = {
        "otp": otp,
        "email": email,
        "phone": found_user.get("phone"),
        "created_at": datetime.now().isoformat()
    }

    save_json_file(
        OTP_FILE,
        otp_data
    )

    print("==============================================")
    print("          SARGAWATCH PASSWORD OTP")
    print("==============================================")
    print("Identifier:", identifier)
    print("OTP:", otp)
    print("==============================================")

    return {
        "success": True,
        "message": "OTP sent successfully",
        "development_otp": otp
    }


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# RESET PASSWORD
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

@app.post("/api/auth/reset-password")
def reset_password(
    request: ResetPasswordRequest
):

    identifier = normalize_identifier(
        request.identifier
    )

    otp_data = load_json_file(
        OTP_FILE,
        {}
    )

    matching_email = None
    record = None

    for email, data in otp_data.items():

        if (
            normalize_identifier(email) == identifier
            or
            normalize_identifier(
                data.get("phone", "")
            ) == identifier
        ):

            matching_email = email
            record = data
            break

    if record is None:

        return {
            "success": False,
            "message": "OTP request not found"
        }

    if record.get("otp") != request.otp.strip():

        return {
            "success": False,
            "message": "Invalid OTP"
        }

    # Check OTP expiry
    try:

        created_at = datetime.fromisoformat(
            record["created_at"]
        )

        if datetime.now() - created_at > timedelta(
            minutes=10
        ):

            return {
                "success": False,
                "message": "OTP expired"
            }

    except Exception:
        pass

    users = load_json_file(
        USERS_FILE,
        []
    )

    updated = False

    for user in users:

        if (
            user.get("email", "").lower()
            == matching_email
        ):

            user["password"] = hash_password(
                request.newPassword
            )

            updated = True
            break

    if not updated:

        return {
            "success": False,
            "message": "User not found"
        }

    save_json_file(
        USERS_FILE,
        users
    )

    if matching_email in otp_data:
        del otp_data[matching_email]

    save_json_file(
        OTP_FILE,
        otp_data
    )

    return {
        "success": True,
        "message": "Password reset successful"
    }


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# LOGIN WITH OTP
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

@app.post("/api/auth/login-with-otp")
def login_with_otp(request: OTPRequest):

    identifier = normalize_identifier(
        request.identifier
    )

    otp_data = load_json_file(
        OTP_FILE,
        {}
    )

    matching_email = None
    record = None

    for email, data in otp_data.items():

        if (
            normalize_identifier(email) == identifier
            or
            normalize_identifier(
                data.get("phone", "")
            ) == identifier
        ):

            matching_email = email
            record = data
            break

    if record is None:

        return {
            "success": False,
            "message": "OTP request not found"
        }

    if record.get("otp") != request.otp.strip():

        return {
            "success": False,
            "message": "Invalid OTP"
        }

    # Check OTP expiry
    try:

        created_at = datetime.fromisoformat(
            record["created_at"]
        )

        if datetime.now() - created_at > timedelta(
            minutes=10
        ):

            return {
                "success": False,
                "message": "OTP expired"
            }

    except Exception:
        pass

    users = load_json_file(
        USERS_FILE,
        []
    )

    for user in users:

        if (
            user.get("email", "").lower()
            == matching_email
        ):

            token = generate_token()

            # Remove OTP after successful login
            del otp_data[matching_email]

            save_json_file(
                OTP_FILE,
                otp_data
            )

            return {
                "success": True,
                "message": "OTP login successful",
                "token": token,
                "role": user.get(
                    "role",
                    "user"
                )
            }

    return {
        "success": False,
        "message": "User not found"
    }


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# SST STATUS
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================


def get_sst_checked_at():
    status_path = os.path.join(
        os.path.dirname(__file__),
        "processed_data",
        "sst_source_status.json"
    )
    try:
        with open(status_path, "r", encoding="utf-8") as status_file:
            status_data = json.load(status_file)
        return status_data.get("checked_at_utc")
    except (OSError, ValueError, TypeError):
        return None
@app.get("/sst")
def get_sst():

    sst_file = ENVIRONMENTAL_FILES["sst"]["file"]
    sst_path = os.path.join(
        ENVIRONMENTAL_DATA_DIR,
        sst_file
    )

    if not os.path.exists(sst_path):
        return {
            "name": "Sea Surface Temperature",
            "status": "unavailable",
            "observation_date": None,
            "source": "NOAA",
            "processed_file": None,
            "checked_at": None,
            "error": "Processed SST file not found"
        }

    try:
        with xr.open_dataset(sst_path) as ds:

            if "sst" not in ds.data_vars:
                return {
                    "name": "Sea Surface Temperature",
                    "status": "error",
                    "observation_date": None,
                    "source": "NOAA",
                    "processed_file": sst_path,
                    "checked_at": None,
                    "error": "SST variable not found in processed file"
                }

            sst_var = ds["sst"]

            observation_time = sst_var.attrs.get(
                "observation_time"
            )

            source = sst_var.attrs.get(
                "source",
                "NOAA"
            )

            return {
                "name": "Sea Surface Temperature",
                "status": "available",
                "observation_date": observation_time,
                "source": source,
                "processed_file": sst_path,
                "checked_at": get_sst_checked_at()
            }

    except Exception as error:
        return {
            "name": "Sea Surface Temperature",
            "status": "error",
            "observation_date": None,
            "source": "NOAA",
            "processed_file": sst_path,
            "checked_at": None,
            "error": str(error)
        }


@app.get("/datasets")
def get_datasets():

    if not os.path.exists(STATUS_FILE):

        return {
            "error": "dataset_status.json not found"
        }

    try:

        with open(
            STATUS_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        return data

    except Exception as error:

        return {
            "error": str(error)
        }


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# LOAD REAL ML PREDICTIONS
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

def load_predictions():

    if not os.path.exists(
        PREDICTION_FILE
    ):

        return None

    return pd.read_csv(
        PREDICTION_FILE
    )


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# PREDICTIONS
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

@app.get("/historical-sargassum")
def historical_sargassum():
    observations = []

    for file_path in HISTORICAL_SARGASSUM_FILES:
        if not os.path.exists(file_path):
            continue

        df = pd.read_csv(file_path)
        required = ["latitude", "longitude", "class_id"]
        if any(column not in df.columns for column in required):
            continue

        df["class_id"] = pd.to_numeric(df["class_id"], errors="coerce")
        df = df.dropna(subset=["latitude", "longitude", "class_id"])
        df["class_id"] = df["class_id"].astype(int)
        df = df[df["class_id"].isin([2, 3])].copy()

        observations.append({
            "source_file": os.path.basename(file_path),
            "observation_date": "2023-05-17",
            "detection_count": int(len(df)),
            "data": df.to_dict(orient="records")
        })

    return {
        "status": "success",
        "observations": observations
    }

@app.get("/predictions")
def get_predictions():

    df = load_predictions()

    if df is None:
        return {
            "error": "Prediction file not found",
            "file": PREDICTION_FILE
        }

    required_columns = [
        "latitude",
        "longitude",
        "class_id"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        return {
            "error": "Required columns missing",
            "missing_columns": missing_columns
        }

    df = df.replace(
        [float("inf"), float("-inf")],
        pd.NA
    )

    df = df.dropna(
        subset=[
            "latitude",
            "longitude",
            "class_id"
        ]
    )

    df["class_id"] = pd.to_numeric(
        df["class_id"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["class_id"]
    )

    df["class_id"] = df["class_id"].astype(int)

    sargassum = df[
        df["class_id"].isin([2, 3])
    ].copy()

    return {
        "status": "success",
        "total_points": int(len(sargassum)),
        "bloom_points": int(len(sargassum)),
        "message": (
            "No Sargassum classified in this processed "
            "satellite observation."
            if len(sargassum) == 0
            else "Real Sargassum classifications from the processed satellite observation."
        ),
        "data": sargassum.head(1000).to_dict(
            orient="records"
        )
    }

# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# BLOOM MAP
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

@app.get("/bloom-map")
def bloom_map():

    df = load_predictions()

    if df is None:
        return {
            "error": "Prediction file not found",
            "file": PREDICTION_FILE
        }

    required_columns = [
        "latitude",
        "longitude",
        "class_id"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        return {
            "error": "Required columns missing",
            "missing_columns": missing_columns
        }

    df = df.replace(
        [float("inf"), float("-inf")],
        pd.NA
    )

    df = df.dropna(
        subset=[
            "latitude",
            "longitude",
            "class_id"
        ]
    )

    df["class_id"] = pd.to_numeric(
        df["class_id"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["class_id"]
    )

    df["class_id"] = df["class_id"].astype(int)

    sargassum = df[
        df["class_id"].isin([2, 3])
    ].copy()

    data = sargassum.to_dict(
        orient="records"
    )

    return {
        "status": "success",
        "total_points": int(len(data)),
        "bloom_points": int(len(data)),
        "message": (
            "No Sargassum classified in this processed "
            "satellite observation."
            if len(data) == 0
            else "Real Sargassum classifications from the processed satellite observation."
        ),
        "data": data,
        "map": "processed_data/indian_ocean_bloom_prediction_map.png"
    }

# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# STATISTICS
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

@app.get("/stats")
def statistics():

    df = load_predictions()

    if df is None:
        return {
            "error": "Prediction file not found",
            "file": PREDICTION_FILE
        }

    required_columns = [
        "latitude",
        "longitude",
        "class_id"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        return {
            "error": "Required columns missing",
            "missing_columns": missing_columns
        }

    df = df.replace(
        [float("inf"), float("-inf")],
        pd.NA
    )

    df = df.dropna(
        subset=[
            "latitude",
            "longitude",
            "class_id"
        ]
    )

    df["class_id"] = pd.to_numeric(
        df["class_id"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["class_id"]
    )

    df["class_id"] = df["class_id"].astype(int)

    sargassum = df[
        df["class_id"].isin([2, 3])
    ]

    return {
        "status": "success",
        "total_classified_sargassum": int(len(sargassum)),
        "class_2_points": int(
            (sargassum["class_id"] == 2).sum()
        ),
        "class_3_points": int(
            (sargassum["class_id"] == 3).sum()
        ),
        "message": (
            "No Sargassum classified in this processed "
            "satellite observation."
            if len(sargassum) == 0
            else "Statistics from real Sargassum classifications."
        )
    }

# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# HEALTH CHECK
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

@app.get("/health")
def health():

    return {

        "api": "online",

        "prediction_file":
            os.path.exists(
                PREDICTION_FILE
            ),

        "status_file":
            os.path.exists(
                STATUS_FILE
            ),

        "bloom_map":
            os.path.exists(
                BLOOM_MAP_FILE
            ),

        "users_file":
            os.path.exists(
                USERS_FILE
            ),

        "checked_at":
            datetime.now().isoformat(
                timespec="seconds"
            )
    }


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# STARTUP INFORMATION
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

print("")
print("Available endpoints:")
print("/")
print("/sst")
print("/datasets")
print("/predictions")
print("/stats")
print("/bloom-map")
print("/health")
print("")
print("Authentication endpoints:")
print("/api/auth/login")
print("/api/auth/pre-signup")
print("/api/auth/final-signup")
print("/api/auth/request-otp")
print("/api/auth/verify-otp")
print("/api/auth/reset-password")
print("/api/auth/login-with-otp")
print("")
print("SST automatic update is enabled.")
print("Real ML prediction data is enabled.")
print("")
print("==============================================")



# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# STEP 43.4
# ENVIRONMENTAL API ENDPOINTS
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================

# STEP 43.7
# SAFE ENVIRONMENTAL DATE HANDLING
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================


def get_environmental_observation_date(dataset_name, ds=None):
    """
    Return an observation date only when it is explicitly available
    from the processed source-backed dataset metadata.

    No date is fabricated.
    No time interpolation is performed.
    No date is inferred from file modification time.
    """

    if dataset_name == "chlorophyll":
        inventory_paths = [
            os.path.join(ENVIRONMENTAL_DATA_DIR, "chlorophyll_granule_inventory.csv"),
            os.path.join(BASE_DIR, "processed_data", "chlorophyll_granule_inventory.csv"),
        ]

        inventory_path = next(
            (candidate for candidate in inventory_paths if os.path.isfile(candidate)),
            None
        )
        if inventory_path is None:
            return None

        try:
            inventory = pd.read_csv(inventory_path)
            required = {"status", "valid_chlorophyll_pixels", "time_coverage_end"}
            if not required.issubset(inventory.columns):
                return None

            valid = inventory[
                inventory["status"].astype(str).str.upper().eq("SUCCESS")
                & (pd.to_numeric(
                    inventory["valid_chlorophyll_pixels"], errors="coerce"
                ) > 0)
            ].copy()

            times = pd.to_datetime(
                valid["time_coverage_end"], utc=True, errors="coerce"
            ).dropna()

            if times.empty:
                return None

            return times.max().isoformat().replace("+00:00", "Z")
        except Exception:
            return None

    if ds is None:
        return None

    # 1. Global observation_date attribute
    value = ds.attrs.get("observation_date")

    if value is not None:
        return str(value)

    # 2. SST: observation_time is stored on the SST variable
    if dataset_name == "sst" and "sst" in ds.variables:
        value = ds["sst"].attrs.get("observation_time")

        if value is not None:
            return str(value)

    # 3. Nutrients: source observation time
    if dataset_name == "nutrients":
        value = ds.attrs.get("source_observation_time")

        if value is not None:
            return str(value)

    # 4. Currents, Waves and Eddy: decode source-backed CF time
    if dataset_name in ("currents", "waves", "eddy"):
        time_variable = None

        if dataset_name in ("currents", "waves") and "time" in ds.variables:
            time_variable = ds["time"]

        elif dataset_name == "eddy" and "source_time" in ds.variables:
            time_variable = ds["source_time"]

        if time_variable is not None:
            try:
                time_values = time_variable.values
                time_units = time_variable.attrs.get("units")
                time_calendar = time_variable.attrs.get(
                    "calendar",
                    "standard"
                )

                if time_units:
                    decoded = xr.coding.times.decode_cf_datetime(
                        time_values,
                        units=time_units,
                        calendar=time_calendar
                    )

                    decoded_values = np.asarray(decoded).reshape(-1)

                    if decoded_values.size > 0:
                        return str(decoded_values[0])

            except Exception:
                return None

    # 5. Turbidity: use the final source-backed observation timestamp.
    # Read only the last entry; do not load all observation points.
    if dataset_name == "turbidity":
        if "observation_time" in ds.variables:
            time_variable = ds["observation_time"]
            if time_variable.size > 0:
                try:
                    value = time_variable.isel(
                        {time_variable.dims[0]: -1}
                    ).values
                    if isinstance(value, bytes):
                        value = value.decode("utf-8").rstrip("\\x00")
                    elif hasattr(value, "item"):
                        value = value.item()
                        if isinstance(value, bytes):
                            value = value.decode("utf-8").rstrip("\\x00")
                    if value:
                        return str(value)
                except Exception:
                    pass

        if "observation_date" in ds.variables:
            date_variable = ds["observation_date"]
            if date_variable.size > 0:
                try:
                    value = date_variable.isel(
                        {date_variable.dims[0]: -1}
                    ).values
                    if isinstance(value, bytes):
                        value = value.decode("utf-8").rstrip("\\x00")
                    elif hasattr(value, "item"):
                        value = value.item()
                        if isinstance(value, bytes):
                            value = value.decode("utf-8").rstrip("\\x00")
                    if value:
                        return str(value)
                except Exception:
                    pass

    # 6. No verified source-backed observation date
    return None
def validate_requested_date(requested_date):
    """
    Validate API date input as YYYY-MM-DD.

    This validates only the request format.
    It does not create or alter any dataset date.
    """
    if requested_date is None:
        return None

    try:
        parsed = datetime.strptime(requested_date, "%Y-%m-%d")
        return parsed.strftime("%Y-%m-%d")
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid date format. Use YYYY-MM-DD."
        )


def date_matches_observation(requested_date, observation_date):
    """
    Exact date comparison only.

    No nearest-date matching.
    No date substitution.
    """
    if requested_date is None:
        return True

    if observation_date is None:
        return False

    return str(observation_date)[:10] == requested_date



from fastapi import HTTPException


@app.get("/environment")
def environment_metadata():

    return {
        "status": "success",
        "datasets": get_environmental_metadata()
    }


@app.get("/environment/{dataset_name}")
def environment_dataset_info(dataset_name: str):
    if dataset_name not in ENVIRONMENTAL_FILES:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown environmental dataset: {dataset_name}"
        )

    try:
        filepath = get_environmental_file(dataset_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    config = ENVIRONMENTAL_FILES[dataset_name]
    observation_date = None
    source = None

    if config["format"] == "netcdf":
        try:
            with xr.open_dataset(filepath, decode_times=False) as ds:
                observation_date = get_environmental_observation_date(dataset_name, ds)
                source = (
                    ds.attrs.get("source_dataset")
                    or ds.attrs.get("source")
                    or ds.attrs.get("source_dataset_id")
                )
        except Exception:
            observation_date = None
    elif dataset_name == "chlorophyll":
        observation_date = get_environmental_observation_date(dataset_name)
        if observation_date is not None:
            source = "NASA Aqua MODIS Level-2 Ocean Color NRT"

    return {
        "status": "success",
        "dataset": dataset_name,
        "file": config["file"],
        "format": config["format"],
        "variables": config["variables"],
        "exists": True,
        "observation_date": observation_date,
        "date_status": "verified" if observation_date is not None else "unavailable",
        "source": source
    }


@app.get("/environment/{dataset_name}/point")
def environment_point(
    dataset_name: str,
    latitude: float,
    longitude: float,
    date: str | None = None
):

    if dataset_name not in ENVIRONMENTAL_FILES:

        raise HTTPException(
            status_code=404,
            detail=f"Unknown environmental dataset: {dataset_name}"
        )

    # STEP 43.7: validate requested date format
    requested_date = validate_requested_date(date)

    try:

        filepath = get_environmental_file(
            dataset_name
        )

    except FileNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        )

    config = ENVIRONMENTAL_FILES[
        dataset_name
    ]

    try:

        # --------------------------------------------------
        # CHLOROPHYLL CSV
        # --------------------------------------------------

        if config["format"] == "csv":

            if requested_date is not None:
                raise HTTPException(
                    status_code=404,
                    detail="No source-backed observation date is available for dataset 'chlorophyll'. Date filtering cannot be performed safely."
                )

            best_distance = float("inf")
            row = None
            found_coordinates = False

            for chunk in pd.read_csv(filepath, chunksize=250000):

                if (
                    "latitude" not in chunk.columns
                    or "longitude" not in chunk.columns
                ):
                    raise HTTPException(
                        status_code=500,
                        detail="Dataset does not contain latitude/longitude"
                    )

                found_coordinates = True

                lats = chunk["latitude"].to_numpy(dtype=np.float64)
                lons = chunk["longitude"].to_numpy(dtype=np.float64)

                valid = np.isfinite(lats) & np.isfinite(lons)
                if not valid.any():
                    continue

                positions = np.flatnonzero(valid)
                distances = (
                    (lats[valid] - latitude) ** 2
                    + (lons[valid] - longitude) ** 2
                )

                nearest_position = int(np.argmin(distances))
                distance = float(distances[nearest_position])

                if distance < best_distance:
                    best_distance = distance
                    row = chunk.iloc[int(positions[nearest_position])].copy()

            if not found_coordinates:
                raise HTTPException(
                    status_code=500,
                    detail="Dataset does not contain latitude/longitude"
                )

            if row is None:
                raise HTTPException(
                    status_code=404,
                    detail="No valid source coordinates found in chlorophyll dataset"
                )

            result = {}

            for column in row.index:

                value = row[column]

                if pd.isna(value):

                    result[column] = None

                else:

                    result[column] = (
                        value.item()
                        if hasattr(value, "item")
                        else value
                    )

            return {
                "status": "success",
                "dataset": dataset_name,
                "selection": "nearest_actual_source_point",
                "interpolation": False,
                "requested_latitude": latitude,
                "requested_longitude": longitude,
                "actual_latitude": float(row["latitude"]),
                "actual_longitude": float(row["longitude"]),
                "result": result
            }


        # --------------------------------------------------
        # TURBIDITY FLATTENED SOURCE POINTS
        # --------------------------------------------------

        if dataset_name == "turbidity":

            from netCDF4 import Dataset

            with Dataset(filepath, "r") as nc:

                lat_var = nc.variables["latitude"]
                lon_var = nc.variables["longitude"]
                kd_var = nc.variables["Kd_490"]
                date_var = nc.variables["observation_date"]
                time_var = nc.variables["observation_time"]
                source_var = nc.variables["source_file"]

                total = len(lat_var)
                chunk_size = 250000
                best_index = None
                best_distance = None

                # Search the complete actual source-backed turbidity dataset.
                # No hard-coded date or fixed row range is used.
                search_start = 0
                search_end = total

                for start_index in range(
                    search_start,
                    search_end,
                    chunk_size
                ):

                    end_index = min(
                        start_index + chunk_size,
                        search_end
                    )

                    lats = np.asarray(
                        lat_var[start_index:end_index],
                        dtype=np.float64
                    )

                    lons = np.asarray(
                        lon_var[start_index:end_index],
                        dtype=np.float64
                    )

                    if requested_date is not None:

                        raw_dates = np.asarray(
                            date_var[start_index:end_index]
                        )

                        date_strings = (
                            raw_dates
                            .view("S10")
                            .reshape(-1)
                            .astype(str)
                        )

                        mask = date_strings == requested_date

                        if not np.any(mask):
                            continue

                        local_indices = np.flatnonzero(mask)

                        candidate_lats = lats[
                            local_indices
                        ]

                        candidate_lons = lons[
                            local_indices
                        ]

                    else:

                        local_indices = np.arange(
                            end_index - start_index
                        )

                        candidate_lats = lats
                        candidate_lons = lons

                    distances = (
                        (candidate_lats - latitude) ** 2
                        +
                        (candidate_lons - longitude) ** 2
                    )

                    local_best = int(
                        np.argmin(distances)
                    )

                    distance = float(
                        distances[local_best]
                    )

                    actual_index = (
                        start_index
                        +
                        int(
                            local_indices[local_best]
                        )
                    )

                    if (
                        best_distance is None
                        or
                        distance < best_distance
                    ):

                        best_distance = distance
                        best_index = actual_index

                if best_index is None:

                    if requested_date is not None:

                        raise HTTPException(
                            status_code=404,
                            detail=(
                                f"No observation available for dataset "
                                f"'turbidity' on requested date "
                                f"'{requested_date}'."
                            )
                        )

                    raise HTTPException(
                        status_code=404,
                        detail="No Turbidity source point is available."
                    )

                def turbidity_value(value):

                    if isinstance(value, bytes):

                        return value.decode(
                            "utf-8",
                            errors="replace"
                        ).rstrip("\x00").strip()

                    if isinstance(value, np.ndarray):

                        if value.dtype.kind == "S":

                            parts = value.reshape(-1).tolist()

                            return b"".join(
                                part
                                for part in parts
                                if isinstance(part, bytes)
                            ).decode(
                                "utf-8",
                                errors="replace"
                            ).rstrip("\x00").strip()

                        if value.dtype.kind == "U":

                            return "".join(
                                value.reshape(-1).tolist()
                            ).rstrip("\x00").strip()

                        if value.size == 1:

                            value = value.reshape(-1)[0]

                    if hasattr(value, "item"):

                        value = value.item()

                    if isinstance(value, bytes):

                        return value.decode(
                            "utf-8",
                            errors="replace"
                        ).rstrip("\x00").strip()

                    if isinstance(value, float) and not np.isfinite(value):

                        return None

                    return value

                actual_latitude = float(
                    lat_var[best_index]
                )

                actual_longitude = float(
                    lon_var[best_index]
                )

                result = {

                    "Kd_490": turbidity_value(
                        kd_var[best_index]
                    ),

                    "latitude": actual_latitude,

                    "longitude": actual_longitude,

                    "observation_date": turbidity_value(
                        date_var[best_index]
                    ),

                    "observation_time": turbidity_value(
                        time_var[best_index]
                    ),

                    "source_file": turbidity_value(
                        source_var[best_index]
                    )
                }

                return {

                    "status": "success",

                    "dataset": "turbidity",

                    "selection": "nearest_actual_source_point",

                    "interpolation": False,

                    "requested_latitude": latitude,

                    "requested_longitude": longitude,

                    "actual_latitude": actual_latitude,

                    "actual_longitude": actual_longitude,

                    "result": result
                }


        # --------------------------------------------------
        # NETCDF
        # --------------------------------------------------

        with xr.open_dataset(
            filepath,
            decode_times=False
        ) as ds:

            # --------------------------------------------------
            # STEP 43.7: EXACT OBSERVATION-DATE MATCHING
            # --------------------------------------------------

            observation_date = get_environmental_observation_date(
                dataset_name,
                ds
            )

            if requested_date is not None:

                if observation_date is None:

                    raise HTTPException(
                        status_code=404,
                        detail=(
                            f"No source-backed observation date is available "
                            f"for dataset '{dataset_name}'. "
                            f"Date filtering cannot be performed safely."
                        )
                    )

                if not date_matches_observation(
                    requested_date,
                    observation_date
                ):

                    raise HTTPException(
                        status_code=404,
                        detail=(
                            f"No observation available for dataset "
                            f"'{dataset_name}' on requested date "
                            f"'{requested_date}'. "
                            f"Available observation date: "
                            f"'{str(observation_date)[:10]}'."
                        )
                    )

            if (
                "latitude" not in ds.variables
                or
                "longitude" not in ds.variables
            ):

                raise HTTPException(
                    status_code=500,
                    detail="Dataset does not contain latitude/longitude"
                )

            lat_values = np.asarray(
                ds["latitude"].values
            )

            lon_values = np.asarray(
                ds["longitude"].values
            )

            lat_index = int(
                np.abs(
                    lat_values - latitude
                ).argmin()
            )

            lon_index = int(
                np.abs(
                    lon_values - longitude
                ).argmin()
            )

            actual_latitude = float(
                lat_values[lat_index]
            )

            actual_longitude = float(
                lon_values[lon_index]
            )

            # Wind-only fallback: use the nearest grid point with
            # complete, finite source measurements when needed.
            if dataset_name == "wind":
                wind_variables = [
                    "wind_speed",
                    "wind_direction",
                    "eastward_wind",
                    "northward_wind",
                ]

                if all(name in ds.variables for name in wind_variables):
                    wind_arrays = {
                        name: np.asarray(ds[name].values, dtype=float)
                        for name in wind_variables
                    }

                    valid_wind = np.ones(
                        wind_arrays["wind_speed"].shape, dtype=bool
                    )

                    for values in wind_arrays.values():
                        valid_wind &= np.isfinite(values)

                    if (
                        valid_wind.ndim == 2
                        and valid_wind.shape == (
                            len(lat_values), len(lon_values)
                        )
                        and not valid_wind[lat_index, lon_index]
                    ):
                        distance = (
                            (lat_values[:, None] - latitude) ** 2
                            + (lon_values[None, :] - longitude) ** 2
                        )
                        distance[~valid_wind] = np.inf

                        if np.isfinite(distance).any():
                            lat_index, lon_index = np.unravel_index(
                                np.argmin(distance), distance.shape
                            )
                            actual_latitude = float(lat_values[lat_index])
                            actual_longitude = float(lon_values[lon_index])

            result = {}

            for variable in config["variables"]:

                if variable not in ds.variables:
                    continue

                data = ds[variable]

                try:

                    # Resolve the real spatial dimensions. The coordinate
                    # variables may use latitude/longitude or phony dimensions.
                    latitude_coord = ds["latitude"]
                    longitude_coord = ds["longitude"]
                    latitude_dim = latitude_coord.dims[0]
                    longitude_dim = longitude_coord.dims[0]

                    # Default to the requested point's nearest grid cell.
                    variable_lat_index = lat_index
                    variable_lon_index = lon_index

                    # Keep related vector/current and nutrient measurements
                    # on one common cell with complete finite source values.
                    valid_groups = {
                        "currents": [
                            "uo", "vo", "current_speed", "current_direction"
                        ],
                        "nutrients": ["nitrate", "phosphate", "silicate"],
                    }
                    group = valid_groups.get(dataset_name, [])
                    if (
                        variable in group
                        and all(name in ds.variables for name in group)
                        and latitude_coord.ndim == 1
                        and longitude_coord.ndim == 1
                    ):
                        group_arrays = []
                        group_ok = True
                        for name in group:
                            member = ds[name]
                            if (
                                latitude_dim not in member.dims
                                or longitude_dim not in member.dims
                            ):
                                group_ok = False
                                break
                            try:
                                arr = np.asarray(
                                    member.transpose(
                                        latitude_dim, longitude_dim
                                    ).values,
                                    dtype=float,
                                )
                            except Exception:
                                group_ok = False
                                break
                            if arr.shape != (
                                latitude_coord.size, longitude_coord.size
                            ):
                                group_ok = False
                                break
                            group_arrays.append(arr)

                        if group_ok:
                            valid = np.ones(group_arrays[0].shape, dtype=bool)
                            for arr in group_arrays:
                                valid &= np.isfinite(arr)

                            if not valid[lat_index, lon_index] and valid.any():
                                lat_grid = np.asarray(
                                    latitude_coord.values, dtype=float
                                )
                                lon_grid = np.asarray(
                                    longitude_coord.values, dtype=float
                                )
                                distance = (
                                    (lat_grid[:, None] - latitude) ** 2
                                    + (lon_grid[None, :] - longitude) ** 2
                                )
                                distance[~valid] = np.inf
                                variable_lat_index, variable_lon_index = (
                                    np.unravel_index(
                                        np.argmin(distance), distance.shape
                                    )
                                )

                    # For independent measurements, search for that variable's
                    # nearest finite source cell without filling missing data.
                    data = ds[variable]
                    if (
                        variable not in (
                            "latitude", "longitude", "source_time", "time",
                            "observation_date", "observation_time", "source_file"
                        )
                        and latitude_coord.ndim == 1
                        and longitude_coord.ndim == 1
                        and latitude_dim in data.dims
                        and longitude_dim in data.dims
                    ):
                        try:
                            spatial_data = data.transpose(
                                latitude_dim, longitude_dim
                            )
                            array = np.asarray(spatial_data.values, dtype=float)
                            expected_shape = (
                                latitude_coord.size, longitude_coord.size
                            )
                            if array.shape == expected_shape:
                                if dataset_name == "currents":
                                    # All current components must share a cell.
                                    pass
                                elif dataset_name == "nutrients":
                                    # All nutrient components must share a cell.
                                    pass
                                else:
                                    valid = np.isfinite(array)
                                    if (
                                        not valid[variable_lat_index,
                                                  variable_lon_index]
                                        and valid.any()
                                    ):
                                        lat_grid = np.asarray(
                                            latitude_coord.values, dtype=float
                                        )
                                        lon_grid = np.asarray(
                                            longitude_coord.values, dtype=float
                                        )
                                        distance = (
                                            (lat_grid[:, None] - latitude) ** 2
                                            + (lon_grid[None, :] - longitude) ** 2
                                        )
                                        distance[~valid] = np.inf
                                        variable_lat_index, variable_lon_index = (
                                            np.unravel_index(
                                                np.argmin(distance), distance.shape
                                            )
                                        )
                        except (TypeError, ValueError):
                            pass

                    if variable == "latitude":
                        value = data.isel(
                            {latitude_dim: lat_index}
                        ).values
                    elif variable == "longitude":
                        value = data.isel(
                            {longitude_dim: lon_index}
                        ).values
                    elif (
                        latitude_dim in data.dims
                        and longitude_dim in data.dims
                    ):
                        value = data.isel(
                            {
                                latitude_dim: variable_lat_index,
                                longitude_dim: variable_lon_index,
                            }
                        ).values
                    else:
                        value = data.values

                    # Record the source grid cell used for this variable.
                    # Different variables may select different valid cells.
                    variable_coordinates = {
                        "latitude": float(
                            latitude_coord.values[variable_lat_index]
                        ),
                        "longitude": float(
                            longitude_coord.values[variable_lon_index]
                        ),
                    }
                    result.setdefault("_variable_coordinates", {})[variable] = (
                        variable_coordinates
                    )

                    value = np.asarray(value)

                    if value.size == 1:

                        scalar = value.reshape(-1)[0]

                        # Preserve source missing/non-finite values as JSON null.
                        # This changes only the API representation.
                        if pd.isna(scalar):

                            result[variable] = None

                        elif (
                            isinstance(
                                scalar,
                                (float, np.floating)
                            )
                            and
                            not np.isfinite(scalar)
                        ):

                            result[variable] = None

                        else:

                            if isinstance(
                                scalar,
                                np.datetime64
                            ):

                                result[variable] = (
                                    pd.Timestamp(
                                        scalar
                                    ).isoformat()
                                )

                            elif variable == "source_time":

                                # Preserve the original source-backed value.
                                # No CF datetime re-decoding is performed here.
                                # This avoids unsafe datetime64 conversion while
                                # preserving the actual source value.

                                result[variable] = (
                                    scalar.item()
                                    if hasattr(
                                        scalar,
                                        "item"
                                    )
                                    else scalar
                                )

                            else:

                                result[variable] = (
                                    scalar.item()
                                    if hasattr(
                                        scalar,
                                        "item"
                                    )
                                    else scalar
                                )
                    else:

                        # Preserve source missing/non-finite values as JSON null.
                        # No imputation or dataset modification is performed.

                        safe_values = []

                        for item in value.reshape(-1):

                            if pd.isna(item):

                                safe_values.append(None)

                            elif (
                                isinstance(
                                    item,
                                    (float, np.floating)
                                )
                                and
                                not np.isfinite(item)
                            ):

                                safe_values.append(None)

                            else:

                                safe_values.append(
                                    item.item()
                                    if hasattr(
                                        item,
                                        "item"
                                    )
                                    else item
                                )

                        result[variable] = safe_values

                except Exception as exc:

                    result[variable] = {
                        "error": str(exc)
                    }

                        # Align top-level metadata with the primary measurement source cell.
            primary_variables = {
                "sst": ["sst"],
                "currents": ["current_speed", "uo"],
                "wind": ["wind_speed", "eastward_wind"],
                "waves": ["wave_height"],
                "salinity": ["salinity"],
                "ssh": ["zos"],
                "nutrients": ["nitrate", "phosphate", "silicate"],
                "eddy": ["eddy_activity_proxy", "sea_surface_height"],
                "turbidity": ["Kd_490"],
            }

            variable_coordinates = result.get("_variable_coordinates", {})
            for primary_variable in primary_variables.get(dataset_name, []):
                selected_coords = variable_coordinates.get(primary_variable, {})
                if (
                    selected_coords.get("latitude") is not None
                    and selected_coords.get("longitude") is not None
                ):
                    actual_latitude = float(selected_coords["latitude"])
                    actual_longitude = float(selected_coords["longitude"])
                    lat_index = int(np.argmin(np.abs(
                        np.asarray(ds["latitude"].values, dtype=float) - actual_latitude
                    )))
                    lon_index = int(np.argmin(np.abs(
                        np.asarray(ds["longitude"].values, dtype=float) - actual_longitude
                    )))
                    break
            return {

                "status": "success",

                "dataset": dataset_name,

                "selection": "nearest_actual_source_point",

                "interpolation": False,

                "requested_latitude": latitude,

                "requested_longitude": longitude,

                "actual_latitude": actual_latitude,

                "actual_longitude": actual_longitude,

                "latitude_index": int(lat_index),

                "longitude_index": int(lon_index),

                "observation_date":
                    get_environmental_observation_date(
                        dataset_name,
                        ds
                    ),

                "result": result
            }

    except HTTPException:

        raise

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )


# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================
# END STEP 43.4
# ==========================================================
# SARGAWATCH DATA EXPORT DOWNLOADS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "..",
    "datasets",
    "sentinel2",
    "l1c",
    "S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip"
))

PROCESSED_SATELLITE_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
))

DETECTION_CSV_FILE = os.path.abspath(os.path.join(
    BASE_DIR,
    "processed_data",
    "step100_real_sentinel2",
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
))


@app.get("/api/download/raw-satellite")
def download_raw_satellite():
    if not os.path.isfile(RAW_SATELLITE_FILE):
        return {"status": "error", "message": "Raw satellite file not found."}

    return FileResponse(
        RAW_SATELLITE_FILE,
        media_type="application/zip",
        filename=os.path.basename(RAW_SATELLITE_FILE)
    )


@app.get("/api/download/processed-data")
def download_processed_data():
    if not os.path.isfile(PROCESSED_SATELLITE_FILE):
        return {"status": "error", "message": "Processed satellite file not found."}

    return FileResponse(
        PROCESSED_SATELLITE_FILE,
        media_type="image/tiff",
        filename=os.path.basename(PROCESSED_SATELLITE_FILE)
    )


@app.get("/api/download/detection-csv")
def download_detection_csv():
    if not os.path.isfile(DETECTION_CSV_FILE):
        return {"status": "error", "message": "Detection CSV file not found."}

    return FileResponse(
        DETECTION_CSV_FILE,
        media_type="text/csv",
        filename=os.path.basename(DETECTION_CSV_FILE)
    )

# ==========================================================




















# ==========================================================
# SARGAWATCH LIVE RAINFALL DATA â€” OPEN-METEO
# ==========================================================
import requests
from fastapi import Query


@app.get("/rainfall/point")
def rainfall_point(
    latitude: float = Query(..., ge=-90, le=90),
    longitude: float = Query(..., ge=-180, le=180),
):
    """Return selected-location weather and daily summaries from Open-Meteo."""
    try:
        response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current": (
                    "temperature_2m,relative_humidity_2m,apparent_temperature,"
                    "is_day,precipitation,rain,weather_code,cloud_cover,"
                    "wind_speed_10m,wind_direction_10m,wind_gusts_10m"
                ),
                "daily": (
                    "precipitation_sum,rain_sum,sunshine_duration,sunrise,sunset,"
                    "precipitation_probability_max,temperature_2m_max,"
                    "temperature_2m_min,weather_code"
                ),
                "past_days": 1,
                "forecast_days": 1,
                "timezone": "auto",
            },
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()

        current = payload.get("current") or {}
        daily = payload.get("daily") or {}
        dates = daily.get("time") or []

        def daily_value(key, index):
            values = daily.get(key) or []
            return values[index] if index < len(values) else None

        return {
            "status": "success",
            "source": "Open-Meteo Forecast API",
            "data_type": "model-based weather data, not a station observation",
            "latitude": payload.get("latitude"),
            "longitude": payload.get("longitude"),
            "timezone": payload.get("timezone", "UTC"),
            "current": {
                "time": current.get("time"),
                "temperature_2m_c": current.get("temperature_2m"),
                "feels_like_c": current.get("apparent_temperature"),
                "relative_humidity_percent": current.get("relative_humidity_2m"),
                "is_day": current.get("is_day"),
                "precipitation_mm": current.get("precipitation"),
                "rain_mm": current.get("rain"),
                "weather_code": current.get("weather_code"),
                "cloud_cover_percent": current.get("cloud_cover"),
                "wind_speed_kmh": current.get("wind_speed_10m"),
                "wind_direction_degrees": current.get("wind_direction_10m"),
                "wind_gusts_kmh": current.get("wind_gusts_10m"),
                "interval_seconds": current.get("interval"),
            },
            "daily": [
                {
                    "date": day,
                    "precipitation_sum_mm": daily_value("precipitation_sum", i),
                    "rain_sum_mm": daily_value("rain_sum", i),
                    "sunshine_duration_seconds": daily_value("sunshine_duration", i),
                    "sunrise": daily_value("sunrise", i),
                    "sunset": daily_value("sunset", i),
                    "precipitation_probability_max_percent": daily_value(
                        "precipitation_probability_max", i
                    ),
                    "temperature_max_c": daily_value("temperature_2m_max", i),
                    "temperature_min_c": daily_value("temperature_2m_min", i),
                    "weather_code": daily_value("weather_code", i),
                }
                for i, day in enumerate(dates)
            ],
        }
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail="Weather data source is temporarily unavailable.",
        ) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=502,
            detail="Weather data source returned an invalid response.",
        ) from exc


