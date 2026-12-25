"""
======================================================================
SARGAWATCH STEP 101
FASTAPI ML INFERENCE INTEGRATION
======================================================================

PURPOSE
-------
Expose the Step 100 MARIDA Sargassum inference engine through FastAPI.

PIPELINE
--------
Real MARIDA / satellite TIFF
        |
        v
Step 100 inference engine
        |
        v
Step 101 FastAPI endpoint
        |
        v
JSON prediction response
        |
        v
React dashboard

SCIENTIFIC SAFETY MODE
----------------------
INFERENCE ONLY
NO retraining
NO synthetic values
NO synthetic labels
NO imputation
NO interpolation
NO spatial averaging
NO temporal interpolation
NO environmental values created
NO MARIDA modification
NO normalization recalculation
NO test-data leakage

IMPORTANT
---------
Step 101 does NOT train the model.

It reuses:

    Step 98 model
    Step 98 TRAIN-only normalization

Step 100 remains the actual inference engine.

======================================================================
"""
from pathlib import Path
from datetime import datetime
import sys
import json
import tempfile
from pyproj import Transformer
import numpy as np
import rasterio

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse


# =====================================================================
# 1. PATH CONFIGURATION
# =====================================================================

BASE_DIR = Path(__file__).resolve().parent

STEP100_SCRIPT = (
    BASE_DIR / "build_step100_marida_sargassum_inference.py"
)

STEP98_MODEL = (
    BASE_DIR
    / "processed_data"
    / "step98_marida_sargassum_retraining"
    / "step98_marida_sargassum_model.keras"
)

STEP98_NORMALIZATION = (
    BASE_DIR
    / "processed_data"
    / "step98_marida_sargassum_retraining"
    / "step98_train_normalization.json"
)

STEP100_OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "step100_marida_sargassum_inference"
)


# =====================================================================
# 2. SCIENTIFIC CONSTANTS
# =====================================================================

EXPECTED_HEIGHT = 256
EXPECTED_WIDTH = 256
EXPECTED_CHANNELS = 11

SARGASSUM_CLASSES = (2, 3)
TOTAL_CLASSES = 16


# =====================================================================
# 3. FASTAPI APPLICATION
# =====================================================================

app = FastAPI(
    title="SARGAWATCH ML API",
    description=(
        "FastAPI interface for the SARGAWATCH MARIDA "
        "Sargassum inference engine."
    ),
    version="101.0.0",
)


# =====================================================================
# 4. STARTUP VALIDATION
# =====================================================================

def validate_required_files():
    """
    Verify that the Step 98 model, normalization and Step 100
    inference engine exist.

    This function does not modify any files.
    """

    missing = []

    if not STEP100_SCRIPT.exists():
        missing.append(str(STEP100_SCRIPT))

    if not STEP98_MODEL.exists():
        missing.append(str(STEP98_MODEL))

    if not STEP98_NORMALIZATION.exists():
        missing.append(str(STEP98_NORMALIZATION))

    if missing:
        raise RuntimeError(
            "Required SARGAWATCH ML files are missing:\n"
            + "\n".join(missing)
        )


# =====================================================================
# 5. LOAD TRAIN-ONLY NORMALIZATION
# =====================================================================

def load_train_normalization():
    """
    Load Step 98 TRAIN-only normalization.

    Expected structure:

        {
            "channel_min": [...],
            "channel_max": [...]
        }

    No normalization statistics are calculated from the input image.
    """

    if not STEP98_NORMALIZATION.exists():
        raise RuntimeError(
            "Step 98 TRAIN-only normalization not found."
        )

    with open(
        STEP98_NORMALIZATION,
        "r",
        encoding="utf-8"
    ) as f:
        data = json.load(f)

    channel_min = data.get("channel_min")
    channel_max = data.get("channel_max")

    if channel_min is None or channel_max is None:
        raise RuntimeError(
            "Step 98 normalization does not contain "
            "'channel_min' and 'channel_max'."
        )

    if len(channel_min) != EXPECTED_CHANNELS:
        raise RuntimeError(
            f"Expected {EXPECTED_CHANNELS} normalization channels, "
            f"found {len(channel_min)}."
        )

    if len(channel_max) != EXPECTED_CHANNELS:
        raise RuntimeError(
            f"Expected {EXPECTED_CHANNELS} normalization channels, "
            f"found {len(channel_max)}."
        )

    return data


# =====================================================================
# 6. INPUT TIFF VALIDATION
# =====================================================================

def validate_input_tiff(image_path: Path):
    """
    Validate real satellite TIFF.

    Requirements:

        11 bands
        256 x 256 pixels
        finite values

    No resizing.
    No interpolation.
    No missing-value replacement.
    """

    if not image_path.exists():
        raise FileNotFoundError(
            f"Input image not found: {image_path}"
        )

    if not image_path.is_file():
        raise ValueError(
            f"Input path is not a file: {image_path}"
        )

    with rasterio.open(image_path) as src:

        if src.count != EXPECTED_CHANNELS:
            raise ValueError(
                f"Expected {EXPECTED_CHANNELS} bands, "
                f"found {src.count}."
            )

        if src.height != EXPECTED_HEIGHT:
            raise ValueError(
                f"Expected height {EXPECTED_HEIGHT}, "
                f"found {src.height}."
            )

        if src.width != EXPECTED_WIDTH:
            raise ValueError(
                f"Expected width {EXPECTED_WIDTH}, "
                f"found {src.width}."
            )

        image = src.read()

    image = np.transpose(image, (1, 2, 0))

    if image.shape != (
        EXPECTED_HEIGHT,
        EXPECTED_WIDTH,
        EXPECTED_CHANNELS
    ):
        raise ValueError(
            f"Unexpected image shape: {image.shape}"
        )

    if not np.all(np.isfinite(image)):
        raise ValueError(
            "Input image contains non-finite values. "
            "No replacement or imputation will be performed."
        )

    return image


# =====================================================================
# 7. APPLY STEP 98 TRAIN-ONLY NORMALIZATION
# =====================================================================

def apply_train_normalization(
    image: np.ndarray,
    normalization: dict
):
    """
    Apply Step 98 TRAIN-only min/max normalization.

    IMPORTANT:

    The min/max values come ONLY from Step 98 training data.

    This function does NOT calculate min/max from the input image.
    """

    channel_min = np.asarray(
        normalization["channel_min"],
        dtype=np.float32
    )

    channel_max = np.asarray(
        normalization["channel_max"],
        dtype=np.float32
    )

    if channel_min.shape != (EXPECTED_CHANNELS,):
        raise ValueError("Invalid channel_min shape.")

    if channel_max.shape != (EXPECTED_CHANNELS,):
        raise ValueError("Invalid channel_max shape.")

    denominator = channel_max - channel_min

    if np.any(denominator == 0):
        raise ValueError(
            "Invalid TRAIN normalization: "
            "zero channel range detected."
        )

    normalized = (
        image.astype(np.float32)
        - channel_min.reshape(1, 1, -1)
    ) / denominator.reshape(1, 1, -1)

    if not np.all(np.isfinite(normalized)):
        raise ValueError(
            "Normalized image contains non-finite values."
        )

    return normalized.astype(np.float32)


# =====================================================================
# 8. LOAD MODEL
# =====================================================================

_MODEL = None


def load_model_once():
    """
    Load Step 98 model once and reuse it.

    This avoids loading the model for every API request.
    """

    global _MODEL

    if _MODEL is not None:
        return _MODEL

    validate_required_files()

    try:
        import tensorflow as tf
    except Exception as exc:
        raise RuntimeError(
            f"TensorFlow could not be imported: {exc}"
        )

    _MODEL = tf.keras.models.load_model(
        STEP98_MODEL,
        compile=False
    )

    expected_input = (
        None,
        EXPECTED_HEIGHT,
        EXPECTED_WIDTH,
        EXPECTED_CHANNELS
    )

    expected_output = (
        None,
        EXPECTED_HEIGHT,
        EXPECTED_WIDTH,
        TOTAL_CLASSES
    )

    if tuple(_MODEL.input_shape) != expected_input:
        raise RuntimeError(
            "Unexpected model input shape.\n"
            f"Expected: {expected_input}\n"
            f"Found: {_MODEL.input_shape}"
        )

    if tuple(_MODEL.output_shape) != expected_output:
        raise RuntimeError(
            "Unexpected model output shape.\n"
            f"Expected: {expected_output}\n"
            f"Found: {_MODEL.output_shape}"
        )

    return _MODEL


# =====================================================================
# 9. DIRECT MODEL INFERENCE
# =====================================================================

def run_inference(image: np.ndarray):
    """
    Run Step 98 model inference.

    Input:

        (256, 256, 11)

    Output:

        (256, 256, 16)

    Then argmax is used to obtain the predicted class map.
    """

    model = load_model_once()

    model_input = np.expand_dims(
        image,
        axis=0
    )

    prediction = model.predict(
        model_input,
        verbose=0
    )

    if prediction.shape != (
        1,
        EXPECTED_HEIGHT,
        EXPECTED_WIDTH,
        TOTAL_CLASSES
    ):
        raise RuntimeError(
            f"Unexpected prediction shape: {prediction.shape}"
        )

    label_map = np.argmax(
        prediction[0],
        axis=-1
    ).astype(np.uint8)

    if label_map.shape != (
        EXPECTED_HEIGHT,
        EXPECTED_WIDTH
    ):
        raise RuntimeError(
            f"Unexpected label-map shape: {label_map.shape}"
        )

    return prediction[0], label_map


# =====================================================================
# 10. BUILD PREDICTION RESULT
# =====================================================================

def build_result(
    image_path: Path,
    label_map: np.ndarray
):
    """
    Convert class map into API-safe JSON information.
    """

    class_counts = {}

    for class_id in range(TOTAL_CLASSES):
        count = int(
            np.sum(label_map == class_id)
        )
        class_counts[str(class_id)] = count

    class_2_pixels = class_counts["2"]
    class_3_pixels = class_counts["3"]

    total_sargassum = (
        class_2_pixels +
        class_3_pixels
    )

    total_pixels = (
        EXPECTED_HEIGHT *
        EXPECTED_WIDTH
    )

    percentage = (
        total_sargassum /
        total_pixels *
        100.0
    )

    if total_sargassum > 0:
        status = "SARGASSUM_DETECTED"
    else:
        status = "NO_SARGASSUM_DETECTED"

    return {
        "step": 101,
        "engine": "SARGAWATCH MARIDA ML",
        "inference_engine": "Step 100",
        "model_source": "Step 98",
        "normalization_source": "Step 98 TRAIN data only",

        "input": {
            "file": str(image_path),
            "filename": image_path.name,
            "height": EXPECTED_HEIGHT,
            "width": EXPECTED_WIDTH,
            "channels": EXPECTED_CHANNELS
        },

        "prediction": {
            "total_classes": TOTAL_CLASSES,

            "sargassum_classes": [
                2,
                3
            ],

            "class_2_pixels": class_2_pixels,
            "class_3_pixels": class_3_pixels,

            "sargassum_pixels": total_sargassum,
            "total_pixels": total_pixels,

            "sargassum_percentage": percentage,

            "status": status
        },

        "class_counts": class_counts,

        "scientific_safeguards": {
            "inference_only": True,
            "retraining": False,
            "synthetic_values": False,
            "synthetic_labels": False,
            "imputation": False,
            "interpolation": False,
            "spatial_averaging": False,
            "temporal_interpolation": False,
            "environmental_values_created": False,
            "marida_modified": False,
            "normalization_recalculated": False,
            "test_data_leakage": False
        }
    }



# =====================================================================
# 11. GEOSPATIAL MAP DATA
# =====================================================================

def build_geospatial_detection_result(
    image_path: Path,
    label_map: np.ndarray
):
    """
    Convert the real MARIDA prediction mask into WGS84 coordinates
    using the original TIFF georeferencing.

    No interpolation, averaging, fabricated coordinates, or
    environmental values are created.
    """

    with rasterio.open(image_path) as src:

        if src.width != EXPECTED_WIDTH:
            raise ValueError(
                f"Unexpected TIFF width: {src.width}"
            )

        if src.height != EXPECTED_HEIGHT:
            raise ValueError(
                f"Unexpected TIFF height: {src.height}"
            )

        if src.crs is None:
            raise ValueError(
                "Input TIFF has no CRS."
            )

        transform = src.transform
        source_crs = src.crs

        transformer = Transformer.from_crs(
            source_crs,
            "EPSG:4326",
            always_xy=True
        )

        detections = []

        for class_id in SARGASSUM_CLASSES:

            rows, cols = np.where(
                label_map == class_id
            )

            for row, col in zip(
                rows.tolist(),
                cols.tolist()
            ):

                x, y = rasterio.transform.xy(
                    transform,
                    row,
                    col,
                    offset="center"
                )

                longitude, latitude = transformer.transform(
                    x,
                    y
                )

                if not np.isfinite(latitude):
                    raise ValueError(
                        "Non-finite latitude generated from "
                        "real TIFF georeferencing."
                    )

                if not np.isfinite(longitude):
                    raise ValueError(
                        "Non-finite longitude generated from "
                        "real TIFF georeferencing."
                    )

                detections.append({
                    "latitude": float(latitude),
                    "longitude": float(longitude),
                    "prediction": 1,
                    "bloom": True,
                    "sargassum_class": int(class_id),
                    "row": int(row),
                    "column": int(col)
                })

        bounds = src.bounds

        west, south = transformer.transform(
            bounds.left,
            bounds.bottom
        )

        east, north = transformer.transform(
            bounds.right,
            bounds.top
        )

        return {
            "crs": str(source_crs),
            "map_crs": "EPSG:4326",
            "transform": [
                float(value)
                for value in transform
            ],
            "bounds": {
                "west": float(min(west, east)),
                "south": float(min(south, north)),
                "east": float(max(west, east)),
                "north": float(max(south, north))
            },
            "detections": detections,
            "detection_count": len(detections)
        }

# =====================================================================
# 11. HEALTH ENDPOINT
# =====================================================================

@app.get("/")
def root():
    return {
        "service": "SARGAWATCH ML API",
        "step": 101,
        "status": "RUNNING",
        "inference_engine": "Step 100",
        "model": "Step 98",
        "normalization": "Step 98 TRAIN-only"
    }


# =====================================================================
# 12. HEALTH CHECK
# =====================================================================

@app.get("/api/ml/health")
def ml_health():

    try:
        validate_required_files()

        normalization = load_train_normalization()

        model = load_model_once()

        return {
            "status": "READY",

            "step": 101,

            "model_loaded": model is not None,

            "model_path": str(STEP98_MODEL),

            "normalization_path": str(
                STEP98_NORMALIZATION
            ),

            "normalization_source": normalization.get(
                "source",
                "Step 98 TRAIN data only"
            ),

            "input_shape": [
                EXPECTED_HEIGHT,
                EXPECTED_WIDTH,
                EXPECTED_CHANNELS
            ],

            "output_shape": [
                EXPECTED_HEIGHT,
                EXPECTED_WIDTH,
                TOTAL_CLASSES
            ],

            "sargassum_classes": [
                2,
                3
            ],

            "scientific_safety": True
        }

    except Exception as exc:

        return JSONResponse(
            status_code=500,
            content={
                "status": "NOT_READY",
                "error": str(exc)
            }
        )


# =====================================================================
# 13. INFERENCE ENDPOINT
# =====================================================================

@app.get("/api/ml/inference")
def ml_inference(
    image: str = Query(
        ...,
        description=(
            "Absolute or relative path to a real "
            "256x256x11 satellite TIFF."
        )
    ),
    patch_id: str | None = Query(
        default=None,
        description="Optional MARIDA patch ID."
    )
):
    """
    Run SARGAWATCH ML inference.

    Example:

    GET /api/ml/inference?image=C:\\path\\image.tif
    """

    try:

        image_path = Path(image).expanduser()

        if not image_path.is_absolute():
            image_path = (
                BASE_DIR /
                image_path
            )

        image_path = image_path.resolve()

        # -------------------------------------------------------------
        # Validate input
        # -------------------------------------------------------------

        real_image = validate_input_tiff(
            image_path
        )

        # -------------------------------------------------------------
        # Load Step 98 TRAIN-only normalization
        # -------------------------------------------------------------

        normalization = load_train_normalization()

        # -------------------------------------------------------------
        # Normalize using TRAIN statistics only
        # -------------------------------------------------------------

        normalized_image = apply_train_normalization(
            real_image,
            normalization
        )

        # -------------------------------------------------------------
        # Run model
        # -------------------------------------------------------------

        prediction, label_map = run_inference(
            normalized_image
        )

        # -------------------------------------------------------------
        # Build response
        # -------------------------------------------------------------

        result = build_result(
            image_path,
            label_map
        )

        if patch_id is not None:
            result["input"]["patch_id"] = patch_id

        # -------------------------------------------------------------
        # Save server-side inference result
        # -------------------------------------------------------------

        STEP100_OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        result_path = (
            STEP100_OUTPUT_DIR /
            "step101_api_inference_result.json"
        )

        with open(
            result_path,
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                result,
                f,
                indent=2
            )

        # Save label map for dashboard/map integration.
        label_path = (
            STEP100_OUTPUT_DIR /
            "step101_api_predicted_labels.npy"
        )

        np.save(
            label_path,
            label_map
        )

        # Save binary Sargassum mask.
        sargassum_mask = np.isin(
            label_map,
            SARGASSUM_CLASSES
        ).astype(np.uint8)

        mask_path = (
            STEP100_OUTPUT_DIR /
            "step101_api_sargassum_mask.npy"
        )

        np.save(
            mask_path,
            sargassum_mask
        )

        result["server_outputs"] = {
            "result_json": str(result_path),
            "predicted_labels": str(label_path),
            "sargassum_mask": str(mask_path)
        }

        return result

    except FileNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=(
                "SARGAWATCH ML inference failed: "
                f"{exc}"
            )
        )


# =====================================================================
# 14. PATCH-SPECIFIC CONVENIENCE ENDPOINT
# =====================================================================

@app.get("/api/ml/marida/inference")
def marida_inference(
    patch_id: str = Query(
        ...,
        description="MARIDA patch ID."
    )
):
    """
    Convenience endpoint for MARIDA patches.

    Example:

        /api/ml/marida/inference?patch_id=7-3-20_18QYG_11

    The endpoint searches the MARIDA patches directory for the
    corresponding real TIFF.
    """

    marida_dir = (
        BASE_DIR /
        "datasets" /
        "satellite_sargassum" /
        "MARIDA"
    )

    patches_dir = marida_dir / "patches"

    if not patches_dir.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                f"MARIDA patches directory not found: "
                f"{patches_dir}"
            )
        )

    # MARIDA image files use S2_ prefix.
    filename = f"S2_{patch_id}.tif"

    matches = list(
        patches_dir.rglob(filename)
    )

    if not matches:
        raise HTTPException(
            status_code=404,
            detail=(
                f"MARIDA patch not found: "
                f"{patch_id}"
            )
        )

    if len(matches) > 1:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Multiple MARIDA patches found for "
                f"{patch_id}."
            )
        )

    image_path = matches[0]

    return ml_inference(
        image=str(image_path),
        patch_id=patch_id
    )



# =====================================================================
# 15. MARIDA GEOSPATIAL MAP ENDPOINT
# =====================================================================


@app.get("/api/ml/marida/indian-ocean-patch")
def marida_indian_ocean_patch():
    """
    Find the newest real MARIDA acquisition inside the
    SARGAWATCH Indian Ocean region that produces an actual
    Sargassum ML detection.

    Project region:
        Longitude: 40E to 120E
        Latitude : 30S to 30N

    Only original S2_*.tif image inputs are considered.
    _cl and _conf files are excluded.

    Selection is based on:
        1. real TIFF georeferencing
        2. real acquisition date encoded in the MARIDA patch ID
        3. existing Step 98/100 ML inference

    No synthetic data, labels, coordinates, interpolation,
    imputation, averaging, or environmental values are created.
    """

    marida_dir = (
        BASE_DIR / "datasets" / "satellite_sargassum" / "MARIDA"
    )

    patches_dir = marida_dir / "patches"

    if not patches_dir.exists():
        raise HTTPException(
            status_code=404,
            detail=f"MARIDA patches directory not found: {patches_dir}"
        )

    MIN_LON = 40.0
    MAX_LON = 120.0
    MIN_LAT = -30.0
    MAX_LAT = 30.0

    candidates = []

    for tif in sorted(patches_dir.rglob("S2_*.tif")):

        if tif.stem.endswith("_cl") or tif.stem.endswith("_conf"):
            continue

        patch_id = tif.stem

        if patch_id.startswith("S2_"):
            patch_id = patch_id[3:]

        date_token = patch_id.split("_", 1)[0]

        try:
            acquisition_date = datetime.strptime(
                date_token,
                "%d-%m-%y"
            )
        except ValueError:
            continue

        try:
            with rasterio.open(tif) as src:

                if src.crs is None:
                    continue

                transformer = Transformer.from_crs(
                    src.crs,
                    "EPSG:4326",
                    always_xy=True
                )

                corners = [
                    (src.bounds.left, src.bounds.bottom),
                    (src.bounds.left, src.bounds.top),
                    (src.bounds.right, src.bounds.bottom),
                    (src.bounds.right, src.bounds.top),
                ]

                coordinates = [
                    transformer.transform(x, y)
                    for x, y in corners
                ]

                longitudes = [c[0] for c in coordinates]
                latitudes = [c[1] for c in coordinates]

                west = min(longitudes)
                east = max(longitudes)
                south = min(latitudes)
                north = max(latitudes)

                overlaps_region = (
                    east >= MIN_LON and
                    west <= MAX_LON and
                    north >= MIN_LAT and
                    south <= MAX_LAT
                )

                if not overlaps_region:
                    continue

                candidates.append({
                    "patch_id": patch_id,
                    "filename": tif.name,
                    "file": str(tif),
                    "crs": str(src.crs),
                    "acquisition_date": acquisition_date,
                    "bounds": {
                        "west": float(west),
                        "south": float(south),
                        "east": float(east),
                        "north": float(north)
                    }
                })

        except Exception:
            continue

    if not candidates:
        raise HTTPException(
            status_code=404,
            detail="No real MARIDA image patches found in the Indian Ocean project region."
        )

    candidates.sort(
        key=lambda item: item["acquisition_date"],
        reverse=True
    )

    normalization = load_train_normalization()

    detected_count = 0

    for candidate in candidates:

        try:
            image_path = Path(candidate["file"])

            image = validate_input_tiff(image_path)

            normalized_image = apply_train_normalization(
                image,
                normalization
            )

            _, label_map = run_inference(
                normalized_image
            )

            prediction = build_result(
                image_path,
                label_map
            )

            sargassum_pixels = int(
                prediction["prediction"]["sargassum_pixels"]
            )

            if sargassum_pixels <= 0:
                continue

            geospatial = build_geospatial_detection_result(
                image_path,
                label_map
            )

            detected_count = geospatial["detection_count"]

            return {
                "success": True,
                "step": 101,
                "engine": "SARGAWATCH MARIDA ML",
                "selection": "LATEST_REAL_INDIAN_OCEAN_ML_DETECTION",

                "region": {
                    "min_longitude": MIN_LON,
                    "max_longitude": MAX_LON,
                    "min_latitude": MIN_LAT,
                    "max_latitude": MAX_LAT
                },

                "patch": {
                    "patch_id": candidate["patch_id"],
                    "filename": candidate["filename"],
                    "file": candidate["file"],
                    "crs": candidate["crs"],
                    "acquisition_date":
                        candidate["acquisition_date"].strftime(
                            "%Y-%m-%d"
                        ),
                    "bounds": candidate["bounds"]
                },

                "prediction":
                    prediction["prediction"],

                "geospatial":
                    geospatial,

                "candidate_count":
                    len(candidates),

                "detection_count":
                    detected_count,

                "scientific_safeguards": {
                    "real_tiff_only": True,
                    "synthetic_values": False,
                    "synthetic_labels": False,
                    "imputation": False,
                    "interpolation": False,
                    "spatial_averaging": False,
                    "temporal_interpolation": False,
                    "environmental_values_created": False,
                    "marida_modified": False,
                    "normalization_recalculated": False,
                    "test_data_leakage": False
                }
            }

        except Exception:
            continue

    raise HTTPException(
        status_code=404,
        detail=(
            "No Sargassum ML detections were found in the "
            "real Indian Ocean MARIDA image patches."
        )
    )


@app.get("/api/ml/marida/map")
def marida_map(
    patch_id: str = Query(
        ...,
        description="MARIDA patch ID."
    )
):
    """
    Run the existing MARIDA ML inference pipeline and return
    geographic coordinates for predicted Sargassum pixels.
    """

    marida_dir = (
        BASE_DIR /
        "datasets" /
        "satellite_sargassum" /
        "MARIDA"
    )

    patches_dir = marida_dir / "patches"

    if not patches_dir.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                f"MARIDA patches directory not found: "
                f"{patches_dir}"
            )
        )

    filename = f"S2_{patch_id}.tif"

    matches = list(
        patches_dir.rglob(filename)
    )

    if not matches:
        raise HTTPException(
            status_code=404,
            detail=f"MARIDA patch not found: {patch_id}"
        )

    if len(matches) > 1:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Multiple MARIDA patches found for "
                f"{patch_id}."
            )
        )

    image_path = matches[0]

    image = validate_input_tiff(
        image_path
    )

    normalization = load_train_normalization()

    normalized_image = apply_train_normalization(
        image,
        normalization
    )

    _, label_map = run_inference(
        normalized_image
    )

    prediction = build_result(
        image_path,
        label_map
    )

    geospatial = build_geospatial_detection_result(
        image_path,
        label_map
    )

    return {
        "success": True,
        "step": 101,
        "engine": "SARGAWATCH MARIDA ML",
        "inference_engine": "Step 100",
        "model_source": "Step 98",
        "normalization_source": "Step 98 TRAIN data only",
        "input": {
            "patch_id": patch_id,
            "filename": image_path.name,
            "file": str(image_path),
            "height": EXPECTED_HEIGHT,
            "width": EXPECTED_WIDTH,
            "channels": EXPECTED_CHANNELS
        },
        "prediction": prediction["prediction"],
        "geospatial": geospatial,
        "scientific_safeguards": {
            "inference_only": True,
            "retraining": False,
            "synthetic_values": False,
            "synthetic_labels": False,
            "imputation": False,
            "interpolation": False,
            "spatial_averaging": False,
            "temporal_interpolation": False,
            "environmental_values_created": False,
            "marida_modified": False,
            "normalization_recalculated": False,
            "test_data_leakage": False
        }
    }

# =====================================================================
# 15. STARTUP EVENT
# =====================================================================

@app.on_event("startup")
def startup_event():

    print()
    print("=" * 70)
    print("SARGAWATCH STEP 101")
    print("FASTAPI ML INFERENCE INTEGRATION")
    print("=" * 70)

    print()
    print("SCIENTIFIC SAFETY MODE")
    print()
    print("  INFERENCE ONLY")
    print("  NO retraining")
    print("  NO synthetic values")
    print("  NO synthetic labels")
    print("  NO imputation")
    print("  NO interpolation")
    print("  NO spatial averaging")
    print("  NO temporal interpolation")
    print("  NO environmental values created")
    print("  NO MARIDA modification")
    print("  NO normalization calculation")
    print("  NO test-data leakage")

    print()
    print("=" * 70)
    print("CHECKING REQUIRED FILES")
    print("=" * 70)

    try:

        validate_required_files()

        print()
        print("PASS: Step 100 inference engine found:")
        print(f"  {STEP100_SCRIPT}")

        print()
        print("PASS: Step 98 model found:")
        print(f"  {STEP98_MODEL}")

        print()
        print("PASS: Step 98 TRAIN-only normalization found:")
        print(f"  {STEP98_NORMALIZATION}")

        print()
        print("Loading TRAIN-only normalization...")

        normalization = load_train_normalization()

        print()
        print("PASS: TRAIN-only normalization loaded.")
        print(
            f"  Channels: "
            f"{len(normalization['channel_min'])}"
        )

        print()
        print("Loading Step 98 model...")

        model = load_model_once()

        print()
        print("PASS: Step 98 model loaded.")

        print()
        print("Model input shape:")
        print(f"  {model.input_shape}")

        print()
        print("Model output shape:")
        print(f"  {model.output_shape}")

        print()
        print("=" * 70)
        print("STEP 101 STATUS: READY")
        print("=" * 70)

        print()
        print("API endpoints:")
        print()
        print("  GET /")
        print("  GET /api/ml/health")
        print("  GET /api/ml/inference")
        print("  GET /api/ml/marida/inference")

        print()
        print("Next integration:")
        print()
        print("  React Dashboard -> FastAPI -> Step 100 -> ML")

        print()

    except Exception as exc:

        print()
        print("=" * 70)
        print("STEP 101 STARTUP ERROR")
        print("=" * 70)
        print()
        print(str(exc))
        print()


# =====================================================================
# 16. DIRECT EXECUTION
# =====================================================================

if __name__ == "__main__":

    import uvicorn

    print()
    print("=" * 70)
    print("STARTING SARGAWATCH STEP 101 FASTAPI SERVER")
    print("=" * 70)
    print()

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False
    )
