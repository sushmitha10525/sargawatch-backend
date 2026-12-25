# ==========================================
# SARGAWATCH STEP 15
# BLOOM PREDICTION MAP
# ==========================================

print("===================================")
print("SARGAWATCH STEP 15")
print("CREATING BLOOM PREDICTION MAP")
print("===================================")


import pandas as pd
import matplotlib.pyplot as plt
import os


# ==========================================
# File paths
# ==========================================

INPUT_FILE = "processed_data/sargawatch_predictions.csv"

OUTPUT_FILE = "processed_data/indian_ocean_bloom_prediction_map.png"


# ==========================================
# Load predictions
# ==========================================

print("\nLoading prediction data...")

df = pd.read_csv(INPUT_FILE)

print("Rows:", len(df))


# ==========================================
# Create map
# ==========================================

print("\nCreating bloom map...")


plt.figure(figsize=(12, 8))


# No Bloom points

no_bloom = df[df["prediction"] == 0]

plt.scatter(
    no_bloom["longitude"],
    no_bloom["latitude"],
    s=1,
    label="No Bloom"
)


# Bloom points

bloom = df[df["prediction"] == 1]

plt.scatter(
    bloom["longitude"],
    bloom["latitude"],
    s=3,
    label="Possible Sargassum Bloom"
)


# Map settings

plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.title(
    "SARGAWATCH - Indian Ocean Sargassum Bloom Prediction"
)

plt.xlim(40,120)
plt.ylim(-30,30)

plt.grid(True)

plt.legend()


# Save image

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)


plt.close()


print("\n✅ Bloom prediction map saved:")
print(OUTPUT_FILE)

print("\nSTEP 15 COMPLETED SUCCESSFULLY")