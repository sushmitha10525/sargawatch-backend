import os
import glob
import xarray as xr

DATA_FOLDER = "datasets/chlorophyll"

files = glob.glob(os.path.join(DATA_FOLDER, "*.nc"))

print("=" * 60)
print("NASA DATASETS FOUND")
print("=" * 60)

if not files:
    print("No .nc files found.")
    exit()

for file in files:
    print("\n" + "=" * 60)
    print("FILE:")
    print(os.path.basename(file))
    print("=" * 60)

    try:
        ds = xr.open_dataset(file)

        print("\nVariables:")
        print(list(ds.variables))

        print("\nDimensions:")
        print(ds.dims)

        print("\nCoordinates:")
        print(list(ds.coords))

        if "lat" in ds:
            print("\nLatitude:")
            print(ds["lat"])

        if "lon" in ds:
            print("\nLongitude:")
            print(ds["lon"])

        if "chlor_a" in ds:
            print("\nChlorophyll:")
            print(ds["chlor_a"])

        print("\nDataset Summary:")
        print(ds)

    except Exception as e:
        print("\nCould not open this file.")
        print(e)

print("\nFinished checking all datasets.")