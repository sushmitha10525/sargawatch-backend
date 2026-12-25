import h5netcdf
import numpy as np
import tensorflow as tf
import json

p = r".\datasets\sentinel2\acolite_auto\historical_20230517_WA\S2B_MSI_2023_05_17_02_44_03_T49KGR_L2R.nc"
m = r".\python\processed_data\step98_marida_sargassum_retraining\step98_marida_sargassum_model.keras"
n = r".\python\processed_data\step98_marida_sargassum_retraining\step98_train_normalization.json"

bands = ["rhos_442","rhos_492","rhos_559","rhos_665","rhos_704","rhos_739","rhos_780","rhos_833","rhos_864","rhos_1610","rhos_2186"]

ds = h5netcdf.File(p, "r")
arr = np.stack([np.asarray(ds.variables[b][:], dtype=np.float32) for b in bands], axis=-1)
ds.close()

print("INPUT SHAPE:", arr.shape)
print("INPUT FINITE:", np.isfinite(arr).all())

with open(n, "r", encoding="utf-8") as f:
    norm = json.load(f)

mn = np.asarray(norm["channel_min"], dtype=np.float32)
mx = np.asarray(norm["channel_max"], dtype=np.float32)

z = np.clip((arr - mn) / (mx - mn), 0.0, 1.0).astype(np.float32)

model = tf.keras.models.load_model(m, compile=False)

H, W = z.shape[:2]
tile = 256

ys = list(range(0, H - tile + 1, tile))
xs = list(range(0, W - tile + 1, tile))

if ys[-1] != H - tile:
    ys.append(H - tile)
if xs[-1] != W - tile:
    xs.append(W - tile)

max_p = 0.0
argmax_pixels = 0
prob_01 = 0
prob_05 = 0
prob_10 = 0
processed = 0

for y in ys:
    for x in xs:
        patch = z[y:y+tile, x:x+tile]
        pred = model(patch[None, ...], training=False).numpy()[0]
        sp = pred[:, :, 2:4].max(axis=-1)
        labels = np.argmax(pred, axis=-1)

        max_p = max(max_p, float(sp.max()))
        argmax_pixels += int(((labels == 2) | (labels == 3)).sum())
        prob_01 += int((sp >= 0.01).sum())
        prob_05 += int((sp >= 0.05).sum())
        prob_10 += int((sp >= 0.10).sum())
        processed += 1

print("")
print("=== HISTORICAL 2023 STEP-98 TEST ===")
print("PATCHES:", processed)
print("MAX SARGASSUM PROB:", max_p)
print("ARGMAX SARGASSUM PIXELS:", argmax_pixels)
print("SARGASSUM PROB >= 0.01:", prob_01)
print("SARGASSUM PROB >= 0.05:", prob_05)
print("SARGASSUM PROB >= 0.10:", prob_10)
print("EXISTING REAL HISTORICAL DETECTIONS: 107")
