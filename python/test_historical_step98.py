import h5netcdf, numpy as np, tensorflow as tf, json

p = r".\datasets\sentinel2\acolite_auto\historical_20230517_WA\S2B_MSI_2023_05_17_02_44_03_T49KGR_L2R.nc"
m = r".\python\processed_data\step98_marida_sargassum_retraining\step98_marida_sargassum_model.keras"
n = r".\python\processed_data\step98_marida_sargassum_retraining\step98_train_normalization.json"

bands = [
    "rhos_443","rhos_492","rhos_560","rhos_665","rhos_704",
    "rhos_740","rhos_783","rhos_833","rhos_865","rhos_1614","rhos_2202"
]

ds = h5netcdf.File(p, "r")
arr = np.stack([np.asarray(ds.variables[b][:], dtype=np.float32) for b in bands], axis=-1)
ds.close()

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

print("\n=== HISTORICAL 2023 ACOLITE MODEL TEST ===")
print("SCENE:", p)
print("SHAPE:", H, "x", W)
print("PATCHES:", processed)
print("MAX SARGASSUM PROB:", max_p)
print("ARGMAX SARGASSUM PIXELS:", argmax_pixels)
print("SARGASSUM PROB >= 0.01:", prob_01)
print("SARGASSUM PROB >= 0.05:", prob_05)
print("SARGASSUM PROB >= 0.10:", prob_10)
print("EXISTING HISTORICAL DETECTIONS: 107")
