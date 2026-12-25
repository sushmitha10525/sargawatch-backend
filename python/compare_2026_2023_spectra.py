import numpy as np, h5netcdf, pandas as pd

p2026 = r".\datasets\sentinel2\acolite_auto\20261001T055855Z_S2A_MSIL1C_20260925T024331_N0513_R003_T49KGR_20260925T055508\S2A_MSI_2026_09_25_02_44_12_T49KGR_L2R.nc"
p2023 = r".\datasets\sentinel2\acolite_auto\historical_20230517_WA\S2B_MSI_2023_05_17_02_44_03_T49KGR_L2R.nc"
csv = r".\python\processed_data\step100_real_sentinel2\historical_20230517_WA\S2B_20230517_WA_sargassum_detections.csv"

b2026 = ["rhos_443","rhos_492","rhos_560","rhos_665","rhos_704","rhos_740","rhos_783","rhos_833","rhos_865","rhos_1614","rhos_2202"]
b2023 = ["rhos_442","rhos_492","rhos_559","rhos_665","rhos_704","rhos_739","rhos_780","rhos_833","rhos_864","rhos_1610","rhos_2186"]

# strongest 2026 pixel already identified
r2026, c2026 = 887, 456

d = pd.read_csv(csv)
r2023 = int(d.iloc[0]["row"])
c2023 = int(d.iloc[0]["col"])

ds = h5netcdf.File(p2026, "r")
v2026 = np.array([float(ds.variables[b][r2026,c2026]) for b in b2026])
ds.close()

ds = h5netcdf.File(p2023, "r")
v2023 = np.array([float(ds.variables[b][r2023,c2023]) for b in b2023])
ds.close()

print("=== SPECTRAL COMPARISON ===")
print("2026 PIXEL:", r2026, c2026)
print("2023 REAL HISTORICAL DETECTION:", r2023, c2023)
print()
print(f"{'CHANNEL':<12}{'2026':>14}{'2023':>14}{'2026/2023':>14}")
print("-"*54)

for name, a, b in zip(b2026, v2026, v2023):
    ratio = a/b if b != 0 else np.nan
    print(f"{name:<12}{a:>14.6f}{b:>14.6f}{ratio:>14.3f}")

print()
print("2026 MEAN:", float(np.mean(v2026)))
print("2023 MEAN:", float(np.mean(v2023)))
print("2026 MAX:", float(np.max(v2026)))
print("2023 MAX:", float(np.max(v2023)))
