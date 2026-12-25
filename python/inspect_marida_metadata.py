import rasterio

p = r".\python\datasets\satellite_sargassum\MARIDA\patches\S2_12-1-17_16PEC\S2_12-1-17_16PEC_15.tif"

with rasterio.open(p) as src:
    print("FILE:", p)
    print("COUNT:", src.count)
    print("DTYPE:", src.dtypes)
    print("CRS:", src.crs)
    print("TRANSFORM:", src.transform)
    print("NODATA:", src.nodata)
    print()
    print("DATASET TAGS:")
    for k, v in src.tags().items():
        print(f"{k}: {v}")
    print()
    for i in range(1, src.count + 1):
        tags = src.tags(i)
        if tags:
            print(f"BAND {i} TAGS:")
            for k, v in tags.items():
                print(f"  {k}: {v}")
