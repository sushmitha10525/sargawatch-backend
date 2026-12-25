import pandas as pd
import numpy as np
import h5netcdf

csv_path = r".\python\processed_data\step100_real_sentinel2\historical_20230517_WA\S2B_20230517_WA_sargassum_detections.csv"
nc_path = r".\datasets\sentinel2\acolite_auto\historical_20230517_WA\S2B_MSI_2023_05_17_02_44_03_T49KGR_L2R.nc"

bands = [
    "rhos_442","rhos_492","rhos_559","rhos_665","rhos_704",
    "rhos_739","rhos_780","rhos_833","rhos_864","rhos_1610","rhos_2186"
]

d = pd.read_csv(csv_path)
print("DETECTION ROWS:", len(d))

ds = h5netcdf.File(nc_path, "r")

print("\nSPECTRAL MEANS AT THE 107 HISTORICAL DETECTION PIXELS:")
for b in bands:
    a = np.asarray(ds.variables[b][:], dtype=np.float32)
    vals = a[d["row"].astype(int).values, d["col"].astype(int).values]
    print(b, "mean=", float(np.mean(vals)), "min=", float(np.min(vals)), "max=", float(np.max(vals)))

ds.close()
