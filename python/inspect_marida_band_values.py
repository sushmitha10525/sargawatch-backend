import rasterio
import numpy as np

p = r".\python\datasets\satellite_sargassum\MARIDA\patches\S2_12-1-17_16PEC\S2_12-1-17_16PEC_15.tif"

with rasterio.open(p) as src:
    data = src.read().astype(np.float64)

print("MARIDA BAND DISTRIBUTION")
print("========================")
print("Shape:", data.shape)
print()

for i in range(data.shape[0]):
    b = data[i]
    print(
        f"B{i+1:02d}  "
        f"min={np.min(b):.8f}  "
        f"p50={np.percentile(b,50):.8f}  "
        f"p95={np.percentile(b,95):.8f}  "
        f"max={np.max(b):.8f}  "
        f"mean={np.mean(b):.8f}"
    )
