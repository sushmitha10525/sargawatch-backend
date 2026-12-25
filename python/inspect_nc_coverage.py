import os
import glob
import numpy as np
import xarray as xr

print("=" * 70)
print("SARGAWATCH - NETCDF SPATIAL COVERAGE")
print("=" * 70)

files = glob.glob(
    os.path.join("datasets", "**", "*.nc"),
    recursive=True
)

print("\nTotal NetCDF files:", len(files))

for file in files:

    print("\n" + "=" * 70)
    print("FILE:", file)
    print("=" * 70)

    try:
        ds = xr.open_dataset(file)

        print("Dimensions:")
        print(dict(ds.sizes))

        print("\nCoordinates:")
        print(list(ds.coords))

        for name in ds.coords:

            name_lower = name.lower()

            if name_lower in [
                "lat",
                "latitude",
                "lon",
                "longitude"
            ]:

                values = np.asarray(ds[name].values)

                valid = values[np.isfinite(values)]

                if len(valid) > 0:
                    print(
                        f"{name}: "
                        f"{float(valid.min())} "
                        f"to "
                        f"{float(valid.max())}"
                    )

        ds.close()

    except Exception as e:
        print("Could not open normally:", e)

print("\n" + "=" * 70)
print("COVERAGE CHECK COMPLETE")
print("=" * 70)