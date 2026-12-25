import os
import requests

print("====================================")
print("SARGAWATCH SST Downloader")
print("====================================")

# SST folder
SAVE_FOLDER = "datasets/sst"

# Create folder if it does not exist
os.makedirs(SAVE_FOLDER, exist_ok=True)

# NOAA OISST yearly file
YEAR = "2026"

filename = f"sst.day.mean.{YEAR}.nc"

url = (
    f"https://downloads.psl.noaa.gov/"
    f"Datasets/noaa.oisst.v2.highres/"
    f"{filename}"
)

save_path = os.path.join(SAVE_FOLDER, filename)

print("SST file:")
print(filename)

print("\nDownloading from NOAA...")
print(url)

try:

    response = requests.get(url, stream=True)

    if response.status_code == 200:

        total_size = int(response.headers.get("content-length", 0))
        downloaded = 0

        with open(save_path, "wb") as file:

            for chunk in response.iter_content(
                chunk_size=1024 * 1024
            ):

                if chunk:
                    file.write(chunk)
                    downloaded += len(chunk)

                    if total_size:
                        percent = downloaded * 100 / total_size
                        print(
                            f"\rDownloading: {percent:.1f}%",
                            end=""
                        )

        print("\n\nSST download completed!")

        print("Saved at:")
        print(save_path)

    else:

        print("\nDownload failed.")
        print("Status code:", response.status_code)

except Exception as e:

    print("\nDownload error:")
    print(e)