from netCDF4 import Dataset
import numpy as np

p = r".\processed_data\indian_ocean_turbidity_processed.nc"
target = "2026-09-13"

nc = Dataset(p, "r")
d = nc.variables["observation_date"]
n = len(d)

def get_date(i):
    return np.asarray(d[i]).view("S10").reshape(-1)[0].decode()

lo, hi = 0, n - 1
first = None

while lo <= hi:
    mid = (lo + hi) // 2
    value = get_date(mid)

    if value >= target:
        if value == target:
            first = mid
        hi = mid - 1
    else:
        lo = mid + 1

lo, hi = 0, n - 1
last = None

while lo <= hi:
    mid = (lo + hi) // 2
    value = get_date(mid)

    if value <= target:
        if value == target:
            last = mid
        lo = mid + 1
    else:
        hi = mid - 1

print("target_date:", target)
print("first_index:", first)
print("last_index:", last)
print("points_for_date:", None if first is None else last - first + 1)

nc.close()
