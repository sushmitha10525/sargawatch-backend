import json
import numpy as np
import xarray as xr
import tensorflow as tf

L2R = r".\datasets\sentinel2\acolite_auto\\rhorc_test\S2C_MSI_2026_09_10_05_46_07_T43PBM_L2R.nc"
MODEL = r".\python\processed_data\step98_marida_sargassum_retraining\step98_marida_sargassum_model.keras"
NORM = r".\python\processed_data\step98_marida_sargassum_retraining\step98_train_normalization.json"

bands = [
    "444","489","561","667","707","741",
    "785","835","866","1612","2191"
]

with open(NORM, "r", encoding="utf-8") as f:
    norm = json.load(f)

channel_min = np.array(norm["channel_min"], dtype=np.float32)
channel_max = np.array(norm["channel_max"], dtype=np.float32)

ds = xr.open_dataset(L2R, engine="h5netcdf")

arr = np.stack(
    [ds[f"rhos_{b}"].values[:256, :256] for b in bands],
    axis=-1
).astype(np.float32)

ds.close()

for c in range(11):
    arr[:, :, c] = (
        arr[:, :, c] - channel_min[c]
    ) / (
        channel_max[c] - channel_min[c]
    )

arr = np.clip(arr, 0.0, 1.0)

model = tf.keras.models.load_model(MODEL, compile=False)

pred = model.predict(arr[None, ...], verbose=0)[0]

sarg_prob = pred[:, :, 2] + pred[:, :, 3]
argmax = np.argmax(pred, axis=-1)

print()
print("RHORC STEP98 TEST")
print("-----------------")
print("PATCH SHAPE:", arr.shape)
print("MAX SARGASSUM PROBABILITY:", float(np.max(sarg_prob)))
print("MEAN SARGASSUM PROBABILITY:", float(np.mean(sarg_prob)))
print("PIXELS >= 0.01:", int(np.sum(sarg_prob >= 0.01)))
print("PIXELS >= 0.05:", int(np.sum(sarg_prob >= 0.05)))
print("PIXELS >= 0.10:", int(np.sum(sarg_prob >= 0.10)))
print("PIXELS >= 0.20:", int(np.sum(sarg_prob >= 0.20)))
print("PIXELS >= 0.50:", int(np.sum(sarg_prob >= 0.50)))
print("ARGMAX CLASS 2+3:", int(np.sum((argmax == 2) | (argmax == 3))))
