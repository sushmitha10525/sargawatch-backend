import pandas as pd
from scipy.spatial import cKDTree

p = r"C:\sargawatch\sargawatch-backend\python\processed_data"

det_file = p + r"\step100_real_sentinel2\S2C_latest_full_roi_sargassum_detections.csv"
chl_file = p + r"\chlorophyll_clean.csv"
out_file = p + r"\step100_real_sentinel2\S2C_latest_sargassum_chlorophyll_matched.csv"

lat1, lat2 = -22.41, -22.03
lon1, lon2 = 113.73, 113.90

print("Loading Sentinel-2 detections...")

detections = pd.read_csv(det_file).dropna(
    subset=["latitude", "longitude"]
)

print("Sentinel detections:", len(detections))

parts = []

print("Reading chlorophyll data in chunks...")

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

matched = chlorophyll.iloc[indexes].reset_index(drop=True)

detections = detections.reset_index(drop=True)

detections["chlorophyll"] = matched["chlorophyll"].values
detections["chlorophyll_latitude"] = matched["latitude"].values
detections["chlorophyll_longitude"] = matched["longitude"].values
detections["chlorophyll_distance_degrees"] = distances

detections.to_csv(out_file, index=False)

print()
print("MATCHED DATASET CREATED")
print("-----------------------")
print("Output:", out_file)
print("Rows:", len(detections))
print("Rows with chlorophyll:", detections["chlorophyll"].notna().sum())
print("Chlorophyll minimum:", detections["chlorophyll"].min())
print("Chlorophyll maximum:", detections["chlorophyll"].max())
print("Chlorophyll mean:", detections["chlorophyll"].mean())
print("Maximum matching distance:", distances.max())
print()
print("Saved successfully.")
