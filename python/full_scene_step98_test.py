import json
import time
import numpy as np
import xarray as xr
import tensorflow as tf

L2R = r".\datasets\sentinel2\acolite_auto\rhorc_test\S2C_MSI_2026_09_10_05_46_07_T43PBM_L2R.nc"
MODEL = r".\python\processed_data\step98_marida_sargassum_retraining\step98_marida_sargassum_model.keras"
NORM = r".\python\processed_data\step98_marida_sargassum_retraining\step98_train_normalization.json"

BANDS = ["444","489","561","667","707","741","785","835","866","1612","2191"]
TILE = 256

with open(NORM, "r", encoding="utf-8") as f:
    norm = json.load(f)

mn = np.array(norm["channel_min"], dtype=np.float32)
mx = np.array(norm["channel_max"], dtype=np.float32)

ds = xr.open_dataset(L2R, engine="h5netcdf")

H, W = ds["rhorc_444"].shape

print("FULL SCENE:", H, W)
print("TOTAL PIXELS:", H * W)

model = tf.keras.models.load_model(MODEL, compile=False)

prediction = np.zeros((H, W), dtype=np.uint8)

total_tiles = ((H + TILE - 1) // TILE) * ((W + TILE - 1) // TILE)
tiles = 0
start = time.time()

print("TOTAL TILES:", total_tiles)
print("PROCESSING...")

for y in range(0, H, TILE):
    for x in range(0, W, TILE):

        h = min(TILE, H - y)
        w = min(TILE, W - x)

        arr = np.stack(
            [
                ds[f"rhorc_{band}"].values[y:y+h, x:x+w]
                for band in BANDS
            ],
            axis=-1
        ).astype(np.float32)

        padded = np.zeros((TILE, TILE, 11), dtype=np.float32)
        padded[:h, :w, :] = arr

        padded = (padded - mn) / (mx - mn)
        padded = np.clip(padded, 0.0, 1.0)

        pred = model.predict(padded[None, ...], verbose=0)[0]
        classes = np.argmax(pred, axis=-1)

        prediction[y:y+h, x:x+w] = classes[:h, :w]

        tiles += 1

        if tiles % 25 == 0:
            sarg = int(np.sum((prediction == 2) | (prediction == 3)))
            print(
                "TILES:", tiles, "/", total_tiles,
                "| SARGASSUM:", sarg,
                "| TIME MIN:", round((time.time() - start) / 60, 2)
            )

ds.close()

np.save(
    r".\python\processed_data\step98_marida_sargassum_retraining\step98_full_scene_classes.npy",
    prediction
)

c2 = int(np.sum(prediction == 2))
c3 = int(np.sum(prediction == 3))

print()
print("========== FULL SCENE RESULT ==========")
print("PIXELS PROCESSED:", H * W)
print("CLASS 2:", c2)
print("CLASS 3:", c3)
print("SARGASSUM 2+3:", c2 + c3)
print("TIME MIN:", round((time.time() - start) / 60, 2))
print("========================================")
