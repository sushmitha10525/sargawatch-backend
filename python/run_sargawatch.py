import subprocess
import sys
from pathlib import Path
from datetime import datetime


# ==========================================================
# SARGAWATCH AUTOMATIC PIPELINE
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

DOWNLOADER = BASE_DIR / "nasa_downloader.py"
PROCESSOR = BASE_DIR / "process_chlorophyll.py"


print("==============================================")
print("      SARGAWATCH AUTOMATIC PIPELINE")
print("==============================================")

print("\nTime:")
print(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


# ==========================================================
# STEP 1 — DOWNLOAD NASA DATA
# ==========================================================

print("\n")
print("==============================================")
print(" STEP 1: NASA DATA DOWNLOAD")
print("==============================================")

result = subprocess.run(
    [sys.executable, str(DOWNLOADER)],
    cwd=str(BASE_DIR)
)


if result.returncode != 0:

    print("\nNASA download failed!")
    print("Automatic pipeline stopped.")

    sys.exit(1)


print("\nNASA data download completed successfully!")


# ==========================================================
# STEP 2 — PROCESS CHLOROPHYLL
# ==========================================================

print("\n")
print("==============================================")
print(" STEP 2: CHLOROPHYLL PROCESSING")
print("==============================================")

result = subprocess.run(
    [sys.executable, str(PROCESSOR)],
    cwd=str(BASE_DIR)
)


if result.returncode != 0:

    print("\nChlorophyll processing failed!")
    print("Automatic pipeline stopped.")

    sys.exit(1)


print("\nChlorophyll processing completed successfully!")


# ==========================================================
# FINAL
# ==========================================================

OUTPUT = BASE_DIR / "indian_ocean_chlorophyll_map.png"


print("\n")
print("==============================================")
print("       SARGAWATCH PIPELINE COMPLETE")
print("==============================================")


if OUTPUT.exists():

    print("\nLatest map created:")
    print(OUTPUT)

else:

    print("\nWARNING:")
    print("Map file was not found.")


print("\nFinished at:")
print(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

print("\n==============================================")
