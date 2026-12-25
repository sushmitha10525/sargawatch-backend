# ==========================================================
# SARGAWATCH ML Feature Dataset Builder
# Combines:
# 1. Chlorophyll
# 2. SST
# 3. Ocean Current
#
# Output:
# sargawatch_features.csv
# ==========================================================

import os
import pandas as pd
import xarray as xr
import numpy as np


print("==============================================")
print("SARGAWATCH ML FEATURE DATASET BUILDER")
print("==============================================")


# ----------------------------------------------------------
# File paths
# ----------------------------------------------------------

CHL_FILE = "processed_data/chlorophyll_clean.csv"

SST_FILE = "processed_data/indian_ocean_sst_processed.nc"

CURRENT_FILE = "processed_data/indian_ocean_currents_processed.nc"

OUTPUT_FILE = "processed_data/sargawatch_features.csv"



# ----------------------------------------------------------
# Check files
# ----------------------------------------------------------

if not os.path.exists(CHL_FILE):
    print("❌ Chlorophyll file not found:")
    print(CHL_FILE)
    exit()


if not os.path.exists(SST_FILE):
    print("❌ SST file not found:")
    print(SST_FILE)
    exit()


if not os.path.exists(CURRENT_FILE):
    print("❌ Current file not found:")
    print(CURRENT_FILE)
    exit()



print("✅ All datasets found")



# ----------------------------------------------------------
# Load Chlorophyll CSV
# ----------------------------------------------------------

print("\nLoading chlorophyll data...")

chl = pd.read_csv(CHL_FILE)

print("Chlorophyll rows:", len(chl))




# ----------------------------------------------------------
# Load SST
# ----------------------------------------------------------

print("\nLoading SST data...")

sst_ds = xr.open_dataset(SST_FILE)

print(sst_ds)



sst_variable = list(sst_ds.data_vars)[0]

sst = sst_ds[sst_variable].values


sst_mean = float(np.nanmean(sst))


print("Mean SST:", sst_mean)




# ----------------------------------------------------------
# Load Current
# ----------------------------------------------------------

print("\nLoading current data...")


cur_ds = xr.open_dataset(CURRENT_FILE)


uo = cur_ds["uo"].values
vo = cur_ds["vo"].values



speed = np.sqrt(uo**2 + vo**2)


current_mean = float(np.nanmean(speed))


print("Mean Current Speed:", current_mean)




# ----------------------------------------------------------
# Add features
# ----------------------------------------------------------

print("\nCreating ML features...")


chl["sst"] = sst_mean

chl["current_speed"] = current_mean



# ----------------------------------------------------------
# Save dataset
# ----------------------------------------------------------

chl.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\n==============================================")
print("✅ ML FEATURE DATASET CREATED")
print("==============================================")

print("Saved:")
print(OUTPUT_FILE)

print("\nColumns:")
print(chl.columns)

print("\nSample:")
print(chl.head())