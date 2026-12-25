import pandas as pd
from scipy.spatial import cKDTree

p = r"C:\sargawatch\sargawatch-backend\python\processed_data"

det_file = p + r"\step100_real_sentinel2\S2C_latest_full_roi_sargassum_detections.csv"
chl_file = p + r"\chlorophyll_clean.csv"

lat1, lat2 = -22.41, -22.03
lon1, lon2 = 113.73, 113.90

print("Loading Sentinel-2 detections...")

detections = pd.read_csv(
    det_file,
    usecols=["latitude", "longitude"]
).dropna()

print("Sentinel detections:", len(detections))

print("Reading chlorophyll data in chunks...")

parts = []

for chunk in pd.read_csv(
    chl_file,
    usecols=["latitude", "longitude", "chlorophyll"],
    chunksize=20000
):
    r = chunk[
        chunk.latitude.between(lat1, lat2)
        & chunk.longitude.between(lon1, lon2)
    ]

    if len(r):
        parts.append(r)

chlorophyll = pd.concat(parts, ignore_index=True).dropna(
    subset=["latitude", "longitude", "chlorophyll"]
)

print("Target chlorophyll observations:", len(chlorophyll))

tree = cKDTree(
    chlorophyll[["latitude", "longitude"]].values
)

distances, indexes = tree.query(
    detections[["latitude", "longitude"]].values
)

print()
print("SPATIAL MATCH RESULTS")
print("---------------------")
print("Sentinel detections:", len(detections))
print("Chlorophyll observations:", len(chlorophyll))
print("Within 0.01 degree:", int((distances <= 0.01).sum()))
print("Within 0.02 degree:", int((distances <= 0.02).sum()))
print("Within 0.05 degree:", int((distances <= 0.05).sum()))
print("Within 0.10 degree:", int((distances <= 0.10).sum()))
print()
print("Nearest distance:", float(distances.min()))
print("Farthest nearest distance:", float(distances.max()))
print("Average nearest distance:", float(distances.mean()))

matched = chlorophyll.iloc[indexes].copy()
matched["distance_degrees"] = distances

print()
print("MATCHED CHLOROPHYLL RANGE")
print("Minimum:", float(matched.chlorophyll.min()))
print("Maximum:", float(matched.chlorophyll.max()))
print("Mean:", float(matched.chlorophyll.mean()))
