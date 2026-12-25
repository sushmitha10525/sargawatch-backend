import xarray as xr
import numpy as np

p = r".\datasets\sentinel2\acolite_auto\rhorc_test\S2C_MSI_2026_09_10_05_46_07_T43PBM_L2R.nc"

bands = [
    "rhorc_444","rhorc_489","rhorc_561","rhorc_667","rhorc_707",
    "rhorc_741","rhorc_785","rhorc_835","rhorc_866","rhorc_1612","rhorc_2191"
]

ref = np.array([
    0.03472593,0.03532892,0.03347413,0.03153674,0.04129598,
    0.05420339,0.06282638,0.07237090,0.06658204,0.01443569,0.00812617
], dtype="float32")

ds = xr.open_dataset(p, engine="h5netcdf")
H = int(ds.sizes["y"])
W = int(ds.sizes["x"])

best = []

print("SCENE:", H, W)
print("SCANNING TILE-BY-TILE...")

for y in range(0, H, 256):
    for x in range(0, W, 256):
        h = min(256, H-y)
        w = min(256, W-x)

        a = np.stack(
            [ds[b].values[y:y+h, x:x+w].astype("float32") for b in bands],
            axis=-1
        )

        d = np.sqrt(np.sum((a-ref)**2, axis=2))

        k = min(10, d.size)
        idx = np.argpartition(d.ravel(), k-1)[:k]
        yy, xx = np.unravel_index(idx, d.shape)

        for i in range(k):
            best.append((
                float(d[yy[i], xx[i]]),
                y + int(yy[i]),
                x + int(xx[i]),
                a[yy[i], xx[i]].round(5).tolist()
            ))

        best = sorted(best, key=lambda z: z[0])[:10]

    print("ROW", y, "/", H)

print()
print("TOP 10 CLOSEST PIXELS:")
for i, z in enumerate(sorted(best, key=lambda z: z[0])):
    print(
        i+1,
        "Y=", z[1],
        "X=", z[2],
        "DIST=", z[0],
        "SPECTRUM=", z[3]
    )

ds.close()
