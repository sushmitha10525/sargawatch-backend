import sys
import json
import numpy as np
sys.path.insert(0, ".\python")

import auto_update_sentinel2_pipeline as p
import tensorflow as tf
from netCDF4 import Dataset

model = tf.keras.models.load_model(p.MODEL, compile=False)

with open(p.NORM, encoding="utf-8") as f:
    norm = json.load(f)

mn = np.asarray(norm["channel_min"], dtype=np.float32)
mx = np.asarray(norm["channel_max"], dtype=np.float32)

l2r = r".\datasets\sentinel2\acolite_positive_test\S2B_MSI_2026_09_18_02_43_57_T49KGR_L2R.nc"

ds = Dataset(l2r, "r")

lat = ds.variables["lat"][:]
H, W = lat.shape
tile = 256

ys = list(range(0, H - tile + 1, tile))
xs = list(range(0, W - tile + 1, tile))

if ys[-1] != H - tile:
    ys.append(H - tile)

if xs[-1] != W - tile:
    xs.append(W - tile)

counts = np.zeros(16, dtype=np.int64)
max_sarg = 0.0
mean_sarg = []
processed = 0
skipped = 0

bands = [p.S2B_BAND_MAP.get(b, b) for b in p.BANDS]

for y0 in ys:
    for x0 in xs:

        arr = np.stack(
            [
                np.asarray(
                    ds.variables[b][y0:y0+tile, x0:x0+tile],
                    dtype=np.float32
                )
                for b in bands
            ],
            axis=-1
        )

        if not np.isfinite(arr).all():
            skipped += 1
            continue

        z = np.clip(
            (arr - mn) / (mx - mn),
            0.0,
            1.0
        ).astype(np.float32)

        prediction = model(
            z[None, ...],
            training=False
        ).numpy()[0]

        labels = np.argmax(
            prediction,
            axis=-1
        )

        counts += np.bincount(
            labels.ravel(),
            minlength=16
        )

        sargassum_probability = (
            prediction[:, :, 2]
            +
            prediction[:, :, 3]
        )

        max_sarg = max(
            max_sarg,
            float(np.max(sargassum_probability))
        )

        mean_sarg.append(
            float(np.mean(sargassum_probability))
        )

        processed += 1

ds.close()

print()
print("==============================================")
print("REAL SENTINEL-2 MODEL DIAGNOSTIC")
print("==============================================")
print("PROCESSED:", processed)
print("SKIPPED:", skipped)
print("CLASS COUNTS:", counts.tolist())
print("CLASS 2+3 ARGMAX PIXELS:", int(counts[2] + counts[3]))
print("MAX CLASS 2+3 PROBABILITY:", max_sarg)
print("MEAN CLASS 2+3 PROBABILITY:", float(np.mean(mean_sarg)))
print("==============================================")
