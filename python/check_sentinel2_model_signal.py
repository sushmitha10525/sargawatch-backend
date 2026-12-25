import json
import numpy as np
import h5netcdf
import tensorflow as tf

p = r".\datasets\sentinel2\acolite_auto\20261001T055855Z_S2A_MSIL1C_20260925T024331_N0513_R003_T49KGR_20260925T055508\S2A_MSI_2026_09_25_02_44_12_T49KGR_L2R.nc"
m = r".\python\processed_data\step98_marida_sargassum_retraining\step98_marida_sargassum_model.keras"
n = r".\python\processed_data\step98_marida_sargassum_retraining\step98_train_normalization.json"

bands = [
    "rhos_443","rhos_492","rhos_560","rhos_665","rhos_704",
    "rhos_740","rhos_783","rhos_833","rhos_865","rhos_1614","rhos_2202"
]

z = json.load(open(n, encoding="utf-8"))
mn = np.array(z["channel_min"], dtype=np.float32)
mx = np.array(z["channel_max"], dtype=np.float32)

model = tf.keras.models.load_model(m, compile=False)
ds = h5netcdf.File(p, "r")

H, W = ds.variables["lat"].shape
tile = 256

max2 = 0.0
max3 = 0.0
maxS = 0.0
count2 = 0
count3 = 0
countS01 = 0
countS05 = 0
countS10 = 0
done = 0

ys = list(range(0, H - tile + 1, tile))
xs = list(range(0, W - tile + 1, tile))

if ys[-1] != H - tile:
    ys.append(H - tile)

if xs[-1] != W - tile:
    xs.append(W - tile)

print("PATCHES:", len(ys) * len(xs))

for y0 in ys:
    for x0 in xs:

        a = np.stack([
            np.asarray(
                ds.variables[b][y0:y0+tile, x0:x0+tile],
                dtype=np.float32
            )
            for b in bands
        ], axis=-1)

        if not np.isfinite(a).all():
            continue

        a = np.clip((a - mn) / (mx - mn), 0, 1).astype(np.float32)

        pr = model(a[None, ...], training=False).numpy()[0]

        s = np.maximum(pr[:, :, 2], pr[:, :, 3])

        max2 = max(max2, float(pr[:, :, 2].max()))
        max3 = max(max3, float(pr[:, :, 3].max()))
        maxS = max(maxS, float(s.max()))

        labels = np.argmax(pr, axis=-1)

        count2 += int(np.sum(labels == 2))
        count3 += int(np.sum(labels == 3))

        countS01 += int(np.sum(s >= 0.01))
        countS05 += int(np.sum(s >= 0.05))
        countS10 += int(np.sum(s >= 0.10))

        done += 1

print("PROCESSED:", done)
print("MAX CLASS 2 PROB:", max2)
print("MAX CLASS 3 PROB:", max3)
print("MAX SARGASSUM PROB:", maxS)
print("ARGMAX CLASS 2 PIXELS:", count2)
print("ARGMAX CLASS 3 PIXELS:", count3)
print("SARGASSUM PROB >= 0.01:", countS01)
print("SARGASSUM PROB >= 0.05:", countS05)
print("SARGASSUM PROB >= 0.10:", countS10)

ds.close()
