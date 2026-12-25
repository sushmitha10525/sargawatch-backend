import pandas as pd

print("==============================================")
print("SARGAWATCH - CHECK VALID FEATURE OVERLAP")
print("==============================================")

files = {
    "chlorophyll": "processed_data/sargawatch_grid_chlorophyll.csv",
    "turbidity": "processed_data/sargawatch_grid_turbidity.csv",
    "sst": "processed_data/sargawatch_grid_sst.csv",
    "currents": "processed_data/sargawatch_grid_currents.csv"
}

chl = pd.read_csv(files["chlorophyll"])
turb = pd.read_csv(files["turbidity"])
sst = pd.read_csv(files["sst"])
curr = pd.read_csv(files["currents"])

df = pd.DataFrame({
    "latitude": chl["latitude"],
    "longitude": chl["longitude"],
    "chlorophyll": chl["chlorophyll"],
    "Kd_490": turb["Kd_490"],
    "sst": sst["sst"],
    "current_speed": curr["current_speed"]
})

print("\n==============================================")
print("VALID FEATURE COUNTS")
print("==============================================")

for column in [
    "chlorophyll",
    "Kd_490",
    "sst",
    "current_speed"
]:
    print(
        f"{column}: "
        f"{df[column].notna().sum():,}"
    )

print("\n==============================================")
print("COMBINED VALID POINTS")
print("==============================================")

valid_all = df[
    [
        "chlorophyll",
        "Kd_490",
        "sst",
        "current_speed"
    ]
].notna().all(axis=1)

print(
    f"ALL FOUR VALID: "
    f"{valid_all.sum():,}"
)

print(
    f"Missing one or more: "
    f"{(~valid_all).sum():,}"
)

print("\n==============================================")

if valid_all.sum() > 0:

    final = df[valid_all].copy()

    print("✅ COMPLETE ML POINTS FOUND")
    print(f"Rows available: {len(final):,}")

    print("\nLatitude range:")
    print(
        final["latitude"].min(),
        "to",
        final["latitude"].max()
    )

    print("\nLongitude range:")
    print(
        final["longitude"].min(),
        "to",
        final["longitude"].max()
    )

    print("\nFirst 5 valid rows:")
    print(final.head())

else:

    print("❌ NO COMPLETE ML POINTS FOUND")

print("\n==============================================")
print("VALID OVERLAP CHECK COMPLETE")
print("==============================================")