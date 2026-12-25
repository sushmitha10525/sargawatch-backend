from netCDF4 import Dataset

FILE = "datasets/chlorophyll/AQUA_MODIS.20260804T235500.L2.OC.NRT.nc"

nc = Dataset(FILE)

print("=" * 60)
print("ROOT GROUP")
print("=" * 60)


print(nc)

print("\nGroups found:")
print(list(nc.groups.keys()))
