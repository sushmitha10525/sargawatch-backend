import zipfile
import os

MARIDA_ZIP = r"C:\sargawatch\sargawatch-backend\python\datasets\satellite_sargassum\downloads\MARIDA.zip"

with zipfile.ZipFile(MARIDA_ZIP, "r") as zf:
    mapping_files = [
        x for x in zf.namelist()
        if os.path.basename(x).lower() == "labels_mapping.txt"
    ]

    print("Mapping files:", mapping_files)

    if len(mapping_files) != 1:
        raise RuntimeError("Expected exactly one labels_mapping.txt")

    member = mapping_files[0]

    raw = zf.read(member)

    print("\nZIP member:")
    print(member)

    print("\nRaw byte size:")
    print(len(raw))

    print("\nFirst 2000 bytes:")
    print(repr(raw[:2000]))

    print("\nDecoded text:")
    text = raw.decode("utf-8", errors="replace")
    print(text[:5000])