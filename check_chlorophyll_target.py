import pandas as pd

p = r"C:\sargawatch\sargawatch-backend\python\processed_data"
f = p + r"\chlorophyll_clean.csv"

lat1, lat2 = -22.41, -22.03
lon1, lon2 = 113.73, 113.90

parts = []

print("Reading chlorophyll data in chunks...")

for chunk in pd.read_csv(
    f,
    usecols=["latitude", "longitude", "chlorophyll", "chlorophyll_normalized"],
    chunksize=20000
):
    r = chunk[
        chunk.latitude.between(lat1, lat2)
        & chunk.longitude.between(lon1, lon2)
    ]

    if len(r):
        parts.append(r)

c = pd.concat(parts, ignore_index=True)

print()
print("TARGET AREA")
print("Latitude:", lat1, "to", lat2)
print("Longitude:", lon1, "to", lon2)
print()
print("Target rows:", len(c))
print("Valid chlorophyll:", c["chlorophyll"].notna().sum())
print("Chlorophyll minimum:", c["chlorophyll"].min())
print("Chlorophyll maximum:", c["chlorophyll"].max())
print("Chlorophyll mean:", c["chlorophyll"].mean())
