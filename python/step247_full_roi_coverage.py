import os, json, csv
import numpy as np
from netCDF4 import Dataset
import tensorflow as tf

NC = r"C:\sargawatch\sargawatch-backend\datasets\sentinel2\acolite_smallroi\S2C_MSI_2026_09_19_02_59_13_T49MGQ_L2R.nc"
MODEL = r"C:\sargawatch\sargawatch-backend\python\processed_data\step98_marida_sargassum_retraining\step98_marida_sargassum_model.keras"
NORM = r"C:\sargawatch\sargawatch-backend\python\processed_data\step98_marida_sargassum_retraining\step98_train_normalization.json"
OUTDIR = r"C:\sargawatch\sargawatch-backend\python\processed_data\step100_real_sentinel2"

BANDS = [
    "rhos_444","rhos_489","rhos_561","rhos_667","rhos_707",
    "rhos_741","rhos_785","rhos_835","rhos_866","rhos_1612","rhos_2191"
]

with open(NORM, "r", encoding="utf-8") as f:
    n = json.load(f)

mn = np.asarray(n["channel_min"], dtype=np.float32)
mx = np.asarray(n["channel_max"], dtype=np.float32)

model = tf.keras.models.load_model(MODEL, compile=False)
ds = Dataset(NC, "r")

lat = ds.variables["lat"][:]
lon = ds.variables["lon"][:]
H, W = lat.shape
tile = 256

ys = list(range(0, H - tile + 1, tile))
xs = list(range(0, W - tile + 1, tile))

if ys[-1] != H - tile:
    ys.append(H - tile)
if xs[-1] != W - tile:
    xs.append(W - tile)

det = {}
processed = 0
with_sarg = 0

for y0 in ys:
    for x0 in xs:
        arr = np.stack(
            [np.asarray(ds.variables[b][y0:y0+tile, x0:x0+tile], dtype=np.float32)
             for b in BANDS],
            axis=-1
        )

        if not np.isfinite(arr).all():
            continue

        z = np.clip((arr - mn) / (mx - mn), 0.0, 1.0)
        pred = model.predict(z[None, ...], verbose=0)
        labels = np.argmax(pred[0], axis=-1)

        mask = (labels == 2) | (labels == 3)
        yy, xx = np.where(mask)

        processed += 1

        if len(yy) > 0:
            with_sarg += 1

        for r, c in zip(yy, xx):
            rr = y0 + int(r)
            cc = x0 + int(c)
            det[(rr, cc)] = {
                "row": rr,
                "col": cc,
                "latitude": float(lat[rr, cc]),
                "longitude": float(lon[rr, cc]),
                "class_id": int(labels[r, c])
            }

print("=" * 70)
print("FULL ROI COVERAGE RESULT")
print("=" * 70)
print("ROI:", H, "x", W)
print("256x256 windows:", len(ys) * len(xs))
print("Processed:", processed)
print("Windows with Sargassum:", with_sarg)
print("Unique Sargassum pixels:", len(det))

csv_path = os.path.join(
    OUTDIR,
    "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
)

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(
        f,
        fieldnames=["row","col","latitude","longitude","class_id"]
    )
    w.writeheader()
    w.writerows(det.values())

ds.close()

print("Detection CSV:", csv_path)
