import glob
import os
import xarray as xr

files = glob.glob(r".\datasets\turbidity\*.nc")

print("=" * 70)
print("SARGAWATCH TURBIDITY FILE INSPECTION")
print("=" * 70)
print()
print("TOTAL FILES:", len(files))
print()

for i, filepath in enumerate(files, 1):

    print("-" * 70)
    print(f"FILE {i}/{len(files)}")
    print("NAME:", os.path.basename(filepath))

    try:
        ds = xr.open_dataset(filepath)

        print("VARIABLES:", list(ds.data_vars))
        print("COORDINATES:", list(ds.coords))
        print("DIMENSIONS:", dict(ds.sizes))

        if "latitude" in ds and "longitude" in ds:
            lat = ds["latitude"]
            lon = ds["longitude"]

            print(
                "LATITUDE:",
                float(lat.min()),
                "to",
                float(lat.max())
            )

            print(
                "LONGITUDE:",
                float(lon.min()),
                "to",
                float(lon.max())
            )

        else:
            print("NO LATITUDE/LONGITUDE VARIABLES")

        if "Kd_490" in ds:
            kd = ds["Kd_490"]

            valid = kd.notnull().sum().item()

            print("Kd_490 VALID VALUES:", valid)

        else:
            print("NO Kd_490 VARIABLE")

        ds.close()

    except Exception as e:
        print("ERROR:", repr(e))

print()
print("=" * 70)
print("INSPECTION COMPLETE")
print("=" * 70)