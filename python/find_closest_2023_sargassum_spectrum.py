import numpy as np, h5netcdf, pandas as pd

p2026 = r".\datasets\sentinel2\acolite_auto\20261001T055855Z_S2A_MSIL1C_20260925T024331_N0513_R003_T49KGR_20260925T055508\S2A_MSI_2026_09_25_02_44_12_T49KGR_L2R.nc"
p2023 = r".\datasets\sentinel2\acolite_auto\historical_20230517_WA\S2B_MSI_2023_05_17_02_44_03_T49KGR_L2R.nc"
csv = r".\python\processed_data\step100_real_sentinel2\historical_20230517_WA\S2B_20230517_WA_sargassum_detections.csv"

b2026 = ["rhos_443","rhos_492","rhos_560","rhos_665","rhos_704","rhos_740","rhos_783","rhos_833","rhos_865","rhos_1614","rhos_2202"]
b2023 = ["rhos_442","rhos_492","rhos_559","rhos_665","rhos_704","rhos_739","rhos_780","rhos_833","rhos_864","rhos_1610","rhos_2186"]

# Read the 107 real historical detected pixels
d = pd.read_csv(csv)
ds = h5netcdf.File(p2023, "r")
hist = np.array([
    [float(ds.variables[b][int(r), int(c)]) for b in b2023]
    for r, c in zip(d["row"], d["col"])
], dtype=np.float32)
ds.close()

# Use only finite historical spectra
hist = hist[np.isfinite(hist).all(axis=1)]

# Read 2026 scene in 256x256 tiles
ds = h5netcdf.File(p2026, "r")
H, W = ds.variables["lat"].shape
best_dist = np.inf
best_r = best_c = -1
best_vec = None
best_hist_idx = -1

tile = 256

for y0 in range(0, H, tile):
    for x0 in range(0, W, tile):
        h = min(tile, H-y0)
        w = min(tile, W-x0)

        arr = np.stack([
            np.asarray(ds.variables[b][y0:y0+h, x0:x0+w], dtype=np.float32)
            for b in b2026
        ], axis=-1)

        valid = np.isfinite(arr).all(axis=2)
        if not valid.any():
            continue

        pixels = arr[valid]

        # Find nearest historical Sargassum spectrum for every valid 2026 pixel
        # Euclidean distance across all 11 real bands
        diff = pixels[:, None, :] - hist[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=2))
        nearest_hist = np.argmin(dist, axis=1)
        nearest_dist = dist[np.arange(len(pixels)), nearest_hist]

        k = int(np.argmin(nearest_dist))

        if float(nearest_dist[k]) < best_dist:
            coords = np.argwhere(valid)
            rr, cc = coords[k]
            best_dist = float(nearest_dist[k])
            best_r = y0 + int(rr)
            best_c = x0 + int(cc)
            best_vec = pixels[k].copy()
            best_hist_idx = int(nearest_hist[k])

ds.close()

print("=== CLOSEST 2026 SPECTRUM TO REAL 2023 DETECTIONS ===")
print("2026 ROW:", best_r)
print("2026 COL:", best_c)
print("SPECTRAL EUCLIDEAN DISTANCE:", best_dist)
print("MATCHED 2023 DETECTION INDEX:", best_hist_idx)
print("2023 ROW:", int(d.iloc[best_hist_idx]["row"]))
print("2023 COL:", int(d.iloc[best_hist_idx]["col"]))
print()

print(f"{'CHANNEL':<12}{'2026':>14}{'2023':>14}{'ABS DIFF':>14}")
print("-"*54)

ref = hist[best_hist_idx]

for name, a, b in zip(b2026, best_vec, ref):
    print(f"{name:<12}{a:>14.6f}{b:>14.6f}{abs(float(a-b)):>14.6f}")

print()
print("2026 SPECTRUM MEAN:", float(np.mean(best_vec)))
print("2023 MATCH MEAN:", float(np.mean(ref)))
