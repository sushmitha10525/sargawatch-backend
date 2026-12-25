from netCDF4 import Dataset

FILE = "datasets/chlorophyll/AQUA_MODIS.20260804T235500.L2.OC.NRT.nc"

nc = Dataset(FILE)

geo = nc.groups["geophysical_data"]
nav = nc.groups["navigation_data"]

chlor = geo.variables["chlor_a"]
lat = nav.variables["latitude"]
lon = nav.variables["longitude"]

print("=" * 60)
print("CHLOR_A")
print("=" * 60)
print("Shape :", chlor.shape)
print("Dimensions :", chlor.dimensions)

print()

print("=" * 60)
print("LATITUDE")
print("=" * 60)
print("Shape :", lat.shape)
print("Dimensions :", lat.dimensions)

print()

print("=" * 60)
print("LONGITUDE")
print("=" * 60)
print("Shape :", lon.shape)
print("Dimensions :", lon.dimensions)

nc.close()