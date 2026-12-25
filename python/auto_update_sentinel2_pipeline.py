import os
import re
import json
import csv
import shutil
import zipfile
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import requests
import numpy as np
import tensorflow as tf
import h5netcdf


# ============================================================
# SARGAWATCH AUTOMATIC SENTINEL-2 PIPELINE
# ============================================================

ROOT = Path(r"C:\sargawatch\sargawatch-backend")
PYTHON = ROOT / "python"

MICROMAMBA = Path(r"C:\sargawatch\micromamba\micromamba.exe")
ACOLITE_PY = Path(r"C:\sargawatch\acolite\launch_acolite.py")

ENV_FILE = ROOT / ".env"

S2_ROOT = ROOT / "datasets" / "sentinel2"
L1C_DIR = S2_ROOT / "l1c"
EXTRACT_DIR = L1C_DIR / "extracted"
ACOLITE_DIR = S2_ROOT / "acolite_auto"

MODEL = PYTHON / "processed_data" / "step98_marida_sargassum_retraining" / "step98_marida_sargassum_model.keras"
NORM = PYTHON / "processed_data" / "step98_marida_sargassum_retraining" / "step98_train_normalization.json"

OUTDIR = PYTHON / "processed_data" / "step100_real_sentinel2"
OUTDIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTDIR / "S2C_latest_full_roi_sargassum_detections.csv"

BANDS = [
    "rhos_444",
    "rhos_489",
    "rhos_561",
    "rhos_667",
    "rhos_707",
    "rhos_741",
    "rhos_785",
    "rhos_835",
    "rhos_866",
    "rhos_1612",
    "rhos_2191",
]

# Monitoring area used by the successful real-data test.

# Sentinel-2B ACOLITE band mapping to the Step-98 model channels.
S2B_BAND_MAP = {
    "rhos_444": "rhos_444",
    "rhos_489": "rhos_489",
    "rhos_561": "rhos_561",
    "rhos_667": "rhos_667",
    "rhos_707": "rhos_707",
    "rhos_741": "rhos_741",
    "rhos_785": "rhos_785",
    "rhos_835": "rhos_835",
    "rhos_866": "rhos_866",
    "rhos_1612": "rhos_1612",
    "rhos_2191": "rhos_2191",
}
_DEFAULT_ROI = [113.30, -22.40, 113.90, -22.00]
_roi_override = os.environ.get("SARGAWATCH_SCAN_ROI")
if _roi_override:
    try:
        ROI = [float(value) for value in json.loads(_roi_override)]
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("Invalid SARGAWATCH_SCAN_ROI configuration.") from exc

    if (
        len(ROI) != 4
        or not all(np.isfinite(value) for value in ROI)
        or not (-180 <= ROI[0] < ROI[2] <= 180)
        or not (-90 <= ROI[1] < ROI[3] <= 90)
    ):
        raise RuntimeError("ROI must contain valid west, south, east, north coordinates.")
else:
    ROI = _DEFAULT_ROI

TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/"
    "auth/realms/CDSE/protocol/openid-connect/token"
)

STAC_URL = "https://stac.dataspace.copernicus.eu/v1/search"

ODATA_URL = (
    "https://catalogue.dataspace.copernicus.eu/"
    "odata/v1/Products"
)

DOWNLOAD_BASE = (
    "https://download.dataspace.copernicus.eu/"
    "odata/v1/Products"
)


def load_env(path):
    values = {}

    if not path.exists():
        raise RuntimeError(f".env file not found: {path}")

    for line in path.read_text(encoding="utf-8").splitlines():

        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()

        if (
            len(value) >= 2
            and value[0] == '"'
            and value[-1] == '"'
        ):
            value = value[1:-1]

        values[key] = value

    return values


def get_token(username, password):

    r = requests.post(
        TOKEN_URL,
        data={
            "grant_type": "password",
            "username": username,
            "password": password,
            "client_id": "cdse-public",
        },
        timeout=60,
    )

    r.raise_for_status()

    token = r.json().get("access_token")

    if not token:
        raise RuntimeError("CDSE access token was not returned.")

    return token


def find_latest_product():

    body = {
        "collections": ["sentinel-2-l1c"],
        "bbox": ROI,
        "limit": 50,
        "query": {
            "eo:cloud_cover": {
                "lt": 20
            }
        },
        "sortby": [
            {
                "field": "datetime",
                "direction": "desc"
            }
        ],
    }

    r = requests.post(
        STAC_URL,
        json=body,
        timeout=60,
    )

    r.raise_for_status()

    features = r.json().get("features", [])

    if not features:
        raise RuntimeError(
            "No Sentinel-2 L1C product returned for the configured ROI."
        )

    roi_min_lon, roi_min_lat, roi_max_lon, roi_max_lat = ROI

    for item in features:

        props = item.get("properties", {})
        cloud = props.get("eo:cloud_cover")

        if cloud is not None and float(cloud) >= 20:
            continue

        # Prefer the STAC bbox because it gives the actual product extent.
        item_bbox = item.get("bbox")

        if item_bbox and len(item_bbox) >= 4:

            scene_min_lon = float(item_bbox[0])
            scene_min_lat = float(item_bbox[1])
            scene_max_lon = float(item_bbox[2])
            scene_max_lat = float(item_bbox[3])

            covers_roi = (
                scene_min_lon <= roi_min_lon
                and scene_max_lon >= roi_max_lon
                and scene_min_lat <= roi_min_lat
                and scene_max_lat >= roi_max_lat
            )

            if not covers_roi:
                print(
                    "Skipping scene - footprint does not fully cover ROI:",
                    item.get("id")
                )
                continue

        product_name = item.get("id")

        if product_name:
            print("Selected scene:", product_name)

            if item_bbox:
                print(
                    "Scene bbox:",
                    item_bbox
                )

            return product_name

    raise RuntimeError(
        "No Sentinel-2 scene fully covers the configured Indian-Ocean ROI."
    )

def product_uuid(product_name):

    exact_name = (
        product_name
        if product_name.endswith(".SAFE")
        else product_name + ".SAFE"
    )

    params = {
        "$filter": f"Name eq '{exact_name}'",
        "$select": "Id,Name,ContentDate"
    }

    r = requests.get(
        ODATA_URL,
        params=params,
        timeout=60,
    )

    r.raise_for_status()

    values = r.json().get("value", [])

    if not values:

        raise RuntimeError(
            f"CDSE OData product not found: {exact_name}"
        )

    return values[0]["Id"]


def safe_filename(name):
    return re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        name
    )


def download_product(token, product_name, uuid):

    L1C_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = L1C_DIR / (
        safe_filename(product_name) + ".zip"
    )

    if zip_path.exists() and zip_path.stat().st_size > 0:

        print("Using existing downloaded product:")
        print(zip_path)
        return zip_path

    url = f"{DOWNLOAD_BASE}({uuid})/%24value"

    print("Downloading:")
    print(product_name)

    with requests.get(
        url,
        headers={
            "Authorization": f"Bearer {token}"
        },
        stream=True,
        timeout=120,
    ) as r:

        r.raise_for_status()

        with open(zip_path, "wb") as f:

            for chunk in r.iter_content(
                chunk_size=1024 * 1024
            ):

                if chunk:
                    f.write(chunk)

    print("Downloaded:", zip_path)
    return zip_path


def extract_product(zip_path, product_name):

    EXTRACT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    safe_name = safe_filename(product_name)
    safe_dir = EXTRACT_DIR / safe_name

    if safe_dir.exists():

        print("Using existing extraction:")
        print(safe_dir)

        return safe_dir

    print("Extracting...")

    with zipfile.ZipFile(zip_path, "r") as z:

        z.extractall(EXTRACT_DIR)

    matches = list(
        EXTRACT_DIR.glob(
            product_name + ".SAFE"
        )
    )

    if not matches:

        matches = [
            p for p in EXTRACT_DIR.iterdir()
            if p.is_dir() and product_name in p.name
        ]

    if not matches:

        raise RuntimeError(
            "Extracted Sentinel-2 SAFE product not found."
        )

    return matches[0]


def run_acolite(safe_path, run_dir):

    run_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    settings = run_dir / "settings.txt"

    settings.write_text(
        "\n".join([
            "sensor=S2C_MSI",
            f"limit={ROI[1]},{ROI[0]},{ROI[3]},{ROI[2]}",
            "l1r_crop=True",
            "s2_target_res=10",
            "output_geometry=False",
            "resolved_geometry=False",
            "output_geolocation=True",
            "l2w_parameters=Rhos_*",
            "output_xy=False",
            "s2_write_vaa=False",
            "s2_write_saa=False",
            "dsf_aot_estimate=tiled",
            "dsf_spectrum_option=intercept",
            "dsf_wave_range=400,900",
            "dsf_tile_dimensions=600,600",
            "copy_datasets=lon,lat,sza,vza,raa,rhot_*",
            "rgb_rhot=False",
            "rgb_rhos=False",
        ]),
        encoding="utf-8"
    )

    existing_l2r = list(
        run_dir.glob("*_L2R*.nc")
    )

    if existing_l2r:
        required_bands = set(BANDS)
        for candidate in existing_l2r:
            try:
                import h5py
                with h5py.File(candidate, "r") as check_ds:
                    available = set(check_ds.keys())
                if required_bands.issubset(available):
                    print("Using existing ACOLITE L2R with all required bands:")
                    print(candidate)
                    return candidate
            except Exception as exc:
                print(f"Skipping invalid ACOLITE L2R: {candidate} ({exc})")

    cmd = [
        str(MICROMAMBA),
        "run",
        "-n",
        "acolite",
        "python",
        str(ACOLITE_PY),
        "--cli",
        "--settings",
        str(settings),
        "--inputfile",
        str(safe_path),
        "--output",
        str(run_dir),
    ]

    print("Running ACOLITE...")

    result = subprocess.run(
        cmd,
        cwd=str(ROOT / "python"),
        text=True,
        capture_output=True,
    )

    for line in (result.stdout or "").splitlines():
        print(line, flush=True)

    for line in (result.stderr or "").splitlines():
        print(line, flush=True)

    if result.returncode != 0:
        details = "\n".join(
            (result.stderr or "").splitlines()[-30:]
            + (result.stdout or "").splitlines()[-30:]
        )
        raise RuntimeError(
            f"ACOLITE failed with code {result.returncode}:\n{details[-8000:]}"
        )

    outputs = list(
        run_dir.glob("*_L2R*.nc")
    )

    required_bands = set(BANDS)
    valid_outputs = []

    for candidate in outputs:
        try:
            import h5py
            with h5py.File(candidate, "r") as check_ds:
                available = set(check_ds.keys())
            if required_bands.issubset(available):
                valid_outputs.append(candidate)
            else:
                print(f"Skipping incomplete ACOLITE L2R: {candidate}")
        except Exception as exc:
            print(f"Skipping invalid ACOLITE L2R: {candidate} ({exc})")

    if not valid_outputs:
        raise RuntimeError(
            "ACOLITE completed but no L2R NetCDF with all required bands was found."
        )

    return valid_outputs[0]


def run_ml(l2r_path, product):

    with open(NORM, "r", encoding="utf-8") as f:
        norm = json.load(f)

    mn = np.asarray(
        norm["channel_min"],
        dtype=np.float32
    )

    mx = np.asarray(
        norm["channel_max"],
        dtype=np.float32
    )

    model = tf.keras.models.load_model(
        MODEL,
        compile=False
    )

    ds = h5netcdf.File(
        str(l2r_path),
        "r"
    )

    lat = ds.variables["lat"][:]
    lon = ds.variables["lon"][:]

    H, W = lat.shape
    tile = 256

    ys = list(
        range(
            0,
            H - tile + 1,
            tile
        )
    )

    xs = list(
        range(
            0,
            W - tile + 1,
            tile
        )
    )

    if ys[-1] != H - tile:
        ys.append(H - tile)

    if xs[-1] != W - tile:
        xs.append(W - tile)

    detections = {}

    processed = 0

    for y0 in ys:

        for x0 in xs:

            arr = np.stack(
                [
                    np.asarray(
                        ds.variables[S2B_BAND_MAP.get(b, b)][
                            y0:y0+tile,
                            x0:x0+tile
                        ],
                        dtype=np.float32
                    )
                    for b in BANDS
                ],
                axis=-1
            )

            if not np.isfinite(arr).all():
                continue

            z = np.clip(
                (arr - mn) / (mx - mn),
                0.0,
                1.0
            ).astype(np.float32)

            prediction = model(
                z[None, ...],
                training=False
            ).numpy()

            labels = np.argmax(
                prediction[0],
                axis=-1
            )

            mask = (
                (labels == 2) |
                (labels == 3)
            )

            yy, xx = np.where(mask)

            for r, c in zip(yy, xx):

                rr = y0 + int(r)
                cc = x0 + int(c)

                detections[(rr, cc)] = (
                    rr,
                    cc,
                    float(lat[rr, cc]),
                    float(lon[rr, cc]),
                    int(labels[r, c])
                )

            processed += 1

            del arr
            del z
            del prediction
            del labels

    ds.close()

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "row",
            "col",
            "latitude",
            "longitude",
            "class_id"
        ])

        writer.writerows(
            detections.values()
        )

    SUMMARY_JSON = OUTDIR / "S2C_latest_full_roi_sargassum_summary.json"

    match = re.search(r"_([0-9]{8})T[0-9]{6}_", product)
    scene_date = match.group(1) if match else None

    summary = {
        "scene_date": scene_date,
        "product": product,
        "roi": {
            "west": ROI[0],
            "south": ROI[1],
            "east": ROI[2],
            "north": ROI[3]
        },
        "roi_shape": [
            int(H),
            int(W)
        ],
        "model": str(MODEL),
        "normalization": str(NORM),
        "sargassum_classes": [2, 3],
        "processed_complete_patches": int(processed),
        "patches_with_sargassum": 1 if len(detections) > 0 else 0,
        "sargassum_pixels": int(len(detections)),
        "detection_csv": str(OUTPUT_CSV)
    }

    with open(
        SUMMARY_JSON,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            summary,
            f,
            indent=2
        )

    print("Summary:", SUMMARY_JSON)

    print()
    print("=" * 70)
    print("AUTOMATIC SENTINEL-2 ML RESULT")
    print("=" * 70)
    print("L2R:", l2r_path)
    print("ROI:", H, "x", W)
    print("Processed:", processed)
    print("Sargassum pixels:", len(detections))
    print("CSV:", OUTPUT_CSV)

    return len(detections)


def main():

    print()
    print("=" * 70)
    print("SARGAWATCH AUTOMATIC SENTINEL-2 UPDATE")
    print("=" * 70)

    env = load_env(ENV_FILE)

    username = env.get("CDSE_USERNAME")
    password = env.get("CDSE_PASSWORD")

    if not username or not password:

        raise RuntimeError(
            "CDSE_USERNAME/CDSE_PASSWORD missing from .env"
        )

    token = get_token(
        username,
        password
    )

    product = find_latest_product()

    print("Latest product:", product)

    uuid = product_uuid(product)

    zip_path = download_product(
        token,
        product,
        uuid
    )

    safe_path = extract_product(
        zip_path,
        product
    )

    run_name = (
        datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + safe_filename(product)
    )

    run_dir = ACOLITE_DIR / run_name

    l2r = run_acolite(
        safe_path,
        run_dir
    )

    count = run_ml(
        l2r,
        product
    )

    print()
    print("SARGAWATCH AUTOMATIC UPDATE COMPLETE")
    print("Sargassum detections:", count)


if __name__ == "__main__":
    main()






