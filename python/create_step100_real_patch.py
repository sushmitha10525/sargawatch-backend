import os
import xarray as xr
import numpy as np
from osgeo import gdal

src = r"C:\sargawatch\sargawatch-backend\datasets\sentinel2\acolite_smallroi\S2C_MSI_2026_09_19_02_59_13_T49MGQ_L2R.nc"
outdir = r"C:\sargawatch\sargawatch-backend\python\processed_data\step100_real_sentinel2"
os.makedirs(outdir, exist_ok=True)

bands = [
    "rhos_444","rhos_489","rhos_561","rhos_667","rhos_707",
    "rhos_741","rhos_785","rhos_835","rhos_866","rhos_1612","rhos_2191"
]

ds = xr.open_dataset(src)

y0, x0 = 0, 0
h, w = 256, 256

arr = np.stack(
    [ds[b].values[y0:y0+h, x0:x0+w] for b in bands],
    axis=0
).astype(np.float32)

lat = ds["lat"].values[y0:y0+h, x0:x0+w].astype(np.float32)
lon = ds["lon"].values[y0:y0+h, x0:x0+w].astype(np.float32)

tif = os.path.join(outdir, "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif")
gdal.SetConfigOption("COMPRESS_OVERVIEW", "NONE")

driver = gdal.GetDriverByName("GTiff")
dst = driver.Create(
    tif, w, h, 11, gdal.GDT_Float32,
    options=["INTERLEAVE=PIXEL"]
)

for i in range(11):
    band = dst.GetRasterBand(i + 1)
    band.WriteArray(arr[i])
    band.SetDescription(bands[i])

dst.FlushCache()
dst = None

np.savez_compressed(
    os.path.join(outdir, "S2C_2026-09-19_T49MGQ_real_256x256_coordinates.npz"),
    lat=lat,
    lon=lon,
    row_start=y0,
    col_start=x0,
    bands=np.array(bands)
)

ds.close()

print("PATCH CREATED")
print("TIFF:", tif)
print("SHAPE:", arr.shape)
print("LAT/LON:", lat.shape, lon.shape)
print("FINITE:", bool(np.isfinite(arr).all()))
