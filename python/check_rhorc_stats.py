import xarray as xr

p = r".\datasets\sentinel2\acolite_auto\rhorc_test\S2C_MSI_2026_09_10_05_46_07_T43PBM_L2R.nc"

ds = xr.open_dataset(p)

bands = ["444","489","561","667","707","741","785","835","866","1612","2191"]

print("BAND              P50         P95         MIN         MAX")
print("-" * 70)

for b in bands:
    v = ds[f"rhorc_{b}"]
    print(
        f"rhorc_{b:<5} "
        f"{float(v.quantile(0.50).values):10.6f} "
        f"{float(v.quantile(0.95).values):10.6f} "
        f"{float(v.min().values):10.6f} "
        f"{float(v.max().values):10.6f}"
    )

ds.close()
