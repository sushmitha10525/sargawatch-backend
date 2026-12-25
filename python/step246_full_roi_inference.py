import os, json, csv
import numpy as np
from netCDF4 import Dataset
import tensorflow as tf

NC = r"C:\sargawatch\sargawatch-backend\datasets\sentinel2\acolite_smallroi\S2C_MSI_2026_09_19_02_59_13_T49MGQ_L2R.nc"
MODEL = r"C:\sargawatch\sargawatch-backend\python\processed_data\step98_marida_sargassum_retraining\step98_marida_sargassum_model.keras"
NORM = r"C:\sargawatch\sargawatch-backend\python\processed_data\step98_marida_sargassum_retraining\step98_train_normalization.json"

OUTDIR = r"C:\sargawatch\sargawatch-backend\python\processed_data\step100_real_sentinel2"
os.makedirs(OUTDIR, exist_ok=True)

BANDS = [
    "rhos_444","rhos_489","rhos_561","rhos_667","rhos_707",
    "rhos_741","rhos_785","rhos_835","rhos_866","rhos_1612","rhos_2191"
]

with open(NORM, "r", encoding="utf-8") as f:
    norm = json.load(f)

mn = np.asarray(norm["channel_min"], dtype=np.float32)
mx = np.asarray(norm["channel_max"], dtype=np.float32)

model = tf.keras.models.load_model(MODEL, compile=False)

ds = Dataset(NC, "r")
lat = ds.variables["lat"][:]
lon = ds.variables["lon"][:]

H, W = lat.shape
tile = 256

detections = []
total_sarg = 0
total_valid = 0
patches_done = 0
patches_with_sarg = 0

print("=" * 78)
print("SARGAWATCH FULL REAL SENTINEL-2 ROI INFERENCE")
print("=" * 78)
print(f"ROI size: {H} x {W}")
print(f"Model input: {model.input_shape}")
print(f"Model output: {model.output_shape}")
print()

for y0 in range(0, H - tile + 1, tile):
    for x0 in range(0, W - tile + 1, tile):

        arr = np.stack([
            np.asarray(ds.variables[b][y0:y0+tile, x0:x0+tile], dtype=np.float32)
            for b in BANDS
        ], axis=-1)

        valid = np.isfinite(arr).all(axis=-1)

        if not valid.all():
            patches_done += 1
            print(f"Patch ({y0},{x0}) skipped: non-finite pixels")
            continue

        norm_arr = (arr - mn) / (mx - mn)
        norm_arr = np.clip(norm_arr, 0.0, 1.0)

        pred = model.predict(norm_arr[None, ...], verbose=0)
        labels = np.argmax(pred[0], axis=-1)

        mask = (labels == 2) | (labels == 3)
        count = int(mask.sum())

        patches_done += 1
        total_valid += tile * tile

        if count > 0:
            patches_with_sarg += 1
            total_sarg += count

            yy, xx = np.where(mask)

            for r, c in zip(yy.tolist(), xx.tolist()):
                rr = y0 + r
                cc = x0 + c

                detections.append({
                    "row": rr,
                    "col": cc,
                    "latitude": float(lat[rr, cc]),
                    "longitude": float(lon[rr, cc]),
                    "class_id": int(labels[r, c])
                })

            print(f"Patch ({y0},{x0}): Sargassum pixels = {count}")

print()
print("=" * 78)
print("FULL ROI RESULT")
print("=" * 78)
print(f"ROI pixels: {H * W}")
print(f"Complete 256x256 patches processed: {patches_done}")
print(f"Patches with class 2/3: {patches_with_sarg}")
print(f"Total class 2/3 pixels: {total_sarg}")

csv_path = os.path.join(
    OUTDIR,
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
)

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["row","col","latitude","longitude","class_id"]
    )
    writer.writeheader()
    writer.writerows(detections)

summary = {
    "scene_date": "2026-09-19",
    "tile": "T49MGQ",
    "roi_shape": [H, W],
    "model": MODEL,
    "normalization": NORM,
    "sargassum_classes": [2, 3],
    "processed_complete_patches": patches_done,
    "patches_with_sargassum": patches_with_sarg,
    "sargassum_pixels": total_sarg,
    "detection_csv": csv_path
}

json_path = os.path.join(
    OUTDIR,
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_summary.json"
)

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

ds.close()

print(f"Detection CSV: {csv_path}")
print(f"Summary JSON:   {json_path}")
