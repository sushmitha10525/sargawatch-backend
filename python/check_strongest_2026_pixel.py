import sys, json, numpy as np, h5netcdf, tensorflow as tf
sys.path.insert(0, r".\python")

p = r".\datasets\sentinel2\acolite_auto\20261001T055855Z_S2A_MSIL1C_20260925T024331_N0513_R003_T49KGR_20260925T055508\S2A_MSI_2026_09_25_02_44_12_T49KGR_L2R.nc"
model_path = r".\python\processed_data\step98_marida_sargassum_retraining\step98_marida_sargassum_model.keras"
norm_path = r".\python\processed_data\step98_marida_sargassum_retraining\step98_train_normalization.json"

bands = ["rhos_443","rhos_492","rhos_560","rhos_665","rhos_704","rhos_740","rhos_783","rhos_833","rhos_865","rhos_1614","rhos_2202"]

with open(norm_path, "r", encoding="utf-8") as f:
    norm = json.load(f)

mn = np.asarray(norm["channel_min"], dtype=np.float32)
mx = np.asarray(norm["channel_max"], dtype=np.float32)

row, col = 887, 456
tile = 256
y0 = (row // tile) * tile
x0 = (col // tile) * tile

ds = h5netcdf.File(p, "r")
arr = np.stack([
    np.asarray(ds.variables[x][y0:y0+tile, x0:x0+tile], dtype=np.float32)
    for x in bands
], axis=-1)
ds.close()

z = np.clip((arr - mn) / (mx - mn), 0.0, 1.0).astype(np.float32)

model = tf.keras.models.load_model(model_path, compile=False)
pred = model(z[None, ...], training=False).numpy()[0]

py = row - y0
px = col - x0
probs = pred[py, px]
order = np.argsort(probs)[::-1]

print("=== STEP-98 MODEL TEST ON STRONGEST 2026 PIXEL ===")
print("PIXEL ROW:", row)
print("PIXEL COL:", col)
print("TILE ORIGIN:", y0, x0)
print("MODEL ARGMAX CLASS:", int(np.argmax(probs)))
print()
print("TOP 5 CLASSES:")
for i in order[:5]:
    print(f"CLASS {int(i)} PROBABILITY: {float(probs[i]):.8f}")

print()
print("SARGASSUM CLASS 2 PROBABILITY:", float(probs[2]))
print("SARGASSUM CLASS 3 PROBABILITY:", float(probs[3]))
print("MAX SARGASSUM PROBABILITY:", float(max(probs[2], probs[3])))
