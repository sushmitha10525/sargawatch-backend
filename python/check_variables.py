from netCDF4 import Dataset

FILE = "datasets/chlorophyll/AQUA_MODIS.20260804T235500.L2.OC.NRT.nc"

nc = Dataset(FILE)

print("=" * 60)
print("GEOPHYSICAL DATA VARIABLES")
print("=" * 60)

geo = nc.groups["geophysical_data"]

for var in geo.variables:
    print(var)

print("\n")

print("=" * 60)
print("NAVIGATION DATA VARIABLES")
print("=" * 60)

nav = nc.groups["navigation_data"]

for var in nav.variables:
    print(var)

nc.close()