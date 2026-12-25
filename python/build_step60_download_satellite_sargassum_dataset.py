"""
======================================================================
SARGAWATCH STEP 60
======================================================================

AUTOMATIC SATELLITE-LABELLED SARGASSUM DATASET DOWNLOAD

DATASET:
    MARIDA

SENSOR:
    Sentinel-2

SOURCE:
    Zenodo

PURPOSE
-------
Download the real MARIDA satellite dataset automatically and verify
that the downloaded archive is complete and authentic before any
extraction or ML processing.

SCIENTIFIC SAFETY MODE
----------------------
    NO RANDOM NEGATIVE CREATION
    NO SYNTHETIC VALUES
    NO IMPUTATION
    NO INTERPOLATION
    NO SPATIAL AVERAGING
    NO TEMPORAL INTERPOLATION
    NO ENVIRONMENTAL VALUES CREATED
    NO LABELS CREATED
    NO OLD VERIFIED LABELS MODIFIED
    NO ML TRAINING

DOWNLOAD SAFETY
---------------
    - Automatic Zenodo metadata retrieval
    - Automatic download URL discovery
    - HTTP Range resume support when available
    - Automatic retries
    - Connection failure recovery
    - Partial download preservation
    - Server redirect support
    - HTTP 406 handling
    - File-size verification
    - MD5 verification
    - Corrupt/incomplete archive is never accepted
    - Existing partial file is never treated as complete

IMPORTANT
---------
This step ONLY downloads and verifies MARIDA.

It does NOT:
    - extract the ZIP
    - modify existing labels
    - create negative samples
    - create positive samples
    - perform ML training
    - modify Step 23
    - modify Step 42.3
"""

import sys
import time
import json
import hashlib
import shutil
from pathlib import Path

import requests


# ======================================================================
# CONFIGURATION
# ======================================================================

STEP_NUMBER = 60

DATASET_NAME = "MARIDA"
SENSOR_NAME = "SENTINEL-2"

ZENODO_RECORD_URL = (
    "https://zenodo.org/api/records/5151941"
)

EXPECTED_FILENAME = "MARIDA.zip"

EXPECTED_SIZE = 1164612748

EXPECTED_MD5 = (
    "9bf32266f6e3711c9dfa3699b856c76f"
)

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = (
    BASE_DIR
    / "datasets"
    / "satellite_sargassum"
)

DOWNLOAD_DIR = DATASET_DIR / "downloads"

ZIP_PATH = (
    DOWNLOAD_DIR
    / EXPECTED_FILENAME
)

TEMP_PATH = (
    DOWNLOAD_DIR
    / (EXPECTED_FILENAME + ".part")
)

STATUS_PATH = (
    DATASET_DIR
    / "step60_download_status.json"
)

LOG_PATH = (
    DATASET_DIR
    / "step60_download_log.txt"
)


# ======================================================================
# DOWNLOAD SETTINGS
# ======================================================================

CHUNK_SIZE = 1024 * 1024

REQUEST_TIMEOUT = (
    30,
    120
)

MAX_RETRIES = 15

RETRY_WAIT_SECONDS = 5

MAX_406_RETRIES = 3

USER_AGENT = (
    "Mozilla/5.0 "
    "(Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 "
    "(KHTML, like Gecko) "
    "Chrome/142.0.0.0 Safari/537.36 "
    "SARGAWATCH/1.0"
)


# ======================================================================
# PRINT / LOG HELPERS
# ======================================================================

def separator():
    print("=" * 78)


def log(message=""):
    print(message)

    try:
        with open(
            LOG_PATH,
            "a",
            encoding="utf-8"
        ) as f:
            f.write(message + "\n")

    except Exception:
        pass


def fail(message):
    print()
    separator()
    print("FAIL:", message)
    separator()
    print()

    sys.exit(1)


# ======================================================================
# DIRECTORY SETUP
# ======================================================================

def setup_directories():

    DATASET_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    DOWNLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ======================================================================
# SIZE FORMAT
# ======================================================================

def format_gb(size_bytes):

    return (
        size_bytes
        / (1024 ** 3)
    )


def print_size(label, size_bytes):

    print(
        f"{label}: "
        f"{size_bytes:,} bytes "
        f"({format_gb(size_bytes):.2f} GB)"
    )


# ======================================================================
# ZENODO METADATA
# ======================================================================

def get_zenodo_metadata():

    separator()
    print("1. ACCESSING ZENODO DATASET")
    separator()

    print()
    print(
        "Downloading MARIDA metadata "
        "from Zenodo API..."
    )

    print()
    print("API:")
    print(
        " ",
        ZENODO_RECORD_URL
    )

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json"
    }

    try:

        response = requests.get(
            ZENODO_RECORD_URL,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True
        )

        response.raise_for_status()

        metadata = response.json()

    except Exception as e:

        fail(
            "Unable to access Zenodo metadata.\n"
            f"ERROR: {e}"
        )

    print()
    print(
        "PASS: Zenodo metadata received."
    )

    files = metadata.get(
        "files",
        []
    )

    if not files:

        fail(
            "Zenodo metadata contains no files."
        )

    print()
    print("Files reported by Zenodo:")
    print()

    selected_file = None

    for item in files:

        key = item.get(
            "key",
            ""
        )

        size = item.get(
            "size"
        )

        print(
            f"  {key}"
        )

        if size is not None:

            print(
                f"    size: {size}"
            )

        if (
            key.lower()
            == EXPECTED_FILENAME.lower()
        ):

            selected_file = item

    if selected_file is None:

        fail(
            f"{EXPECTED_FILENAME} was not found "
            "in the Zenodo record."
        )

    links = selected_file.get(
        "links",
        {}
    )

    download_url = (
        links.get("self")
        or links.get("download")
    )

    if not download_url:

        fail(
            "Zenodo did not provide a download "
            "URL for MARIDA.zip."
        )

    metadata_size = selected_file.get(
        "size"
    )

    if (
        metadata_size is not None
        and int(metadata_size) != EXPECTED_SIZE
    ):

        fail(
            "Zenodo reported a file size different "
            "from the expected MARIDA size.\n"
            f"Zenodo: {metadata_size}\n"
            f"Expected: {EXPECTED_SIZE}"
        )

    print()
    print(
        "MARIDA.zip download URL found."
    )

    print()
    print("Download URL:")
    print(
        " ",
        download_url
    )

    return {
        "metadata": metadata,
        "file": selected_file,
        "download_url": download_url
    }


# ======================================================================
# MD5
# ======================================================================

def calculate_md5(path):

    print()
    print(
        "Calculating MD5 checksum..."
    )

    print(
        "This may take some time."
    )

    print()

    md5 = hashlib.md5()

    total_size = path.stat().st_size

    processed = 0

    with open(
        path,
        "rb"
    ) as f:

        while True:

            chunk = f.read(
                CHUNK_SIZE
            )

            if not chunk:
                break

            md5.update(chunk)

            processed += len(chunk)

            if total_size > 0:

                percent = (
                    processed
                    / total_size
                ) * 100

                print(
                    f"\rHashing: "
                    f"{percent:6.2f}%",
                    end="",
                    flush=True
                )

    print()

    return md5.hexdigest()


# ======================================================================
# VALIDATE EXISTING ZIP
# ======================================================================

def validate_existing_zip():

    if not ZIP_PATH.exists():

        return False

    print()
    print(
        "Existing MARIDA.zip detected."
    )

    actual_size = ZIP_PATH.stat().st_size

    print_size(
        "Existing size",
        actual_size
    )

    print_size(
        "Expected size",
        EXPECTED_SIZE
    )

    if actual_size != EXPECTED_SIZE:

        print()
        print(
            "WARNING: Existing ZIP size "
            "does not match expected size."
        )

        return False

    print()
    print(
        "PASS: File size matches."
    )

    actual_md5 = calculate_md5(
        ZIP_PATH
    )

    print()
    print(
        "Expected MD5:"
    )
    print(
        " ",
        EXPECTED_MD5
    )

    print()
    print(
        "Actual MD5:"
    )
    print(
        " ",
        actual_md5
    )

    if (
        actual_md5.lower()
        == EXPECTED_MD5.lower()
    ):

        print()
        print(
            "PASS: Existing MARIDA.zip "
            "is complete and authentic."
        )

        return True

    print()
    print(
        "WARNING: Existing ZIP MD5 "
        "does not match."
    )

    return False


# ======================================================================
# RANGE TEST
# ======================================================================

def check_range_support(url):

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "*/*",
        "Range": "bytes=0-0"
    }

    try:

        response = requests.get(
            url,
            headers=headers,
            stream=True,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True
        )

        status = response.status_code

        content_range = (
            response.headers.get(
                "Content-Range"
            )
        )

        final_url = response.url

        response.close()

        if (
            status == 206
            and content_range
        ):

            return True, final_url

        return False, final_url

    except Exception:

        return False, url


# ======================================================================
# SAFE SERVER RESPONSE VALIDATION
# ======================================================================

def validate_response_for_download(
    response,
    resume_position
):

    status = response.status_code

    if status == 406:

        raise RuntimeError(
            "HTTP 406 NOT ACCEPTABLE"
        )

    if status in (
        403,
        404,
        410
    ):

        raise RuntimeError(
            f"HTTP {status}"
        )

    if (
        resume_position > 0
        and status == 200
    ):

        # Server ignored Range.
        # Appending this response would corrupt
        # the archive, so this is NEVER allowed.

        raise RuntimeError(
            "Server ignored the HTTP Range request "
            "and returned HTTP 200. "
            "Appending this response would corrupt "
            "the dataset."
        )

    if (
        resume_position > 0
        and status != 206
    ):

        raise RuntimeError(
            f"Expected HTTP 206 for resume, "
            f"received HTTP {status}."
        )

    if resume_position == 0:

        if status != 200:

            raise RuntimeError(
                f"Expected HTTP 200, "
                f"received HTTP {status}."
            )


# ======================================================================
# DOWNLOAD ONE CONNECTION
# ======================================================================

def download_connection(
    url,
    start_position
):

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "*/*",
        "Accept-Encoding": "identity",
        "Connection": "keep-alive"
    }

    if start_position > 0:

        headers["Range"] = (
            f"bytes={start_position}-"
        )

    response = requests.get(
        url,
        headers=headers,
        stream=True,
        timeout=REQUEST_TIMEOUT,
        allow_redirects=True
    )

    validate_response_for_download(
        response,
        start_position
    )

    # --------------------------------------------------------------
    # Validate Content-Range when resuming
    # --------------------------------------------------------------

    if start_position > 0:

        content_range = (
            response.headers.get(
                "Content-Range"
            )
        )

        if not content_range:

            response.close()

            raise RuntimeError(
                "Resume response did not contain "
                "Content-Range."
            )

        # Expected:
        # bytes START-END/TOTAL

        try:

            range_part, total_part = (
                content_range.split("/")
            )

            byte_part = (
                range_part
               .replace("bytes ", "")
            )

            range_start, _ = (
                byte_part.split("-")
            )

            server_start = int(
                range_start
            )

            server_total = int(
                total_part
            )

            if server_start != start_position:

                response.close()

                raise RuntimeError(
                    "Server returned an unexpected "
                    "resume position."
                )

            if server_total != EXPECTED_SIZE:

                response.close()

                raise RuntimeError(
                    "Server reported a total size "
                    "different from the expected dataset."
                )

        except ValueError:

            response.close()

            raise RuntimeError(
                "Invalid Content-Range received "
                "from server."
            )

    # --------------------------------------------------------------
    # Validate total size when starting
    # --------------------------------------------------------------

    if start_position == 0:

        content_length = (
            response.headers.get(
                "Content-Length"
            )
        )

        if content_length:

            try:

                content_length_int = int(
                    content_length
                )

                if (
                    content_length_int
                    != EXPECTED_SIZE
                ):

                    response.close()

                    raise RuntimeError(
                        "Server Content-Length does "
                        "not match expected MARIDA size."
                    )

            except ValueError:

                pass

    # --------------------------------------------------------------
    # Open partial file
    # --------------------------------------------------------------

    if start_position > 0:

        mode = "ab"

    else:

        mode = "wb"

    downloaded = start_position

    connection_start = time.time()

    with open(
        TEMP_PATH,
        mode
    ) as output_file:

        try:

            for chunk in response.iter_content(
                chunk_size=CHUNK_SIZE
            ):

                if not chunk:
                    continue

                output_file.write(
                    chunk
                )

                output_file.flush()

                downloaded += len(
                    chunk
                )

                elapsed = (
                    time.time()
                    - connection_start
                )

                if elapsed <= 0:
                    elapsed = 0.001

                current_speed = (
                    downloaded
                    - start_position
                ) / elapsed

                percent = (
                    downloaded
                    / EXPECTED_SIZE
                ) * 100

                speed_mb = (
                    current_speed
                    / (1024 * 1024)
                )

                print(
                    "\rDownloaded: "
                    f"{downloaded / (1024 ** 3):.2f} GB"
                    " / "
                    f"{EXPECTED_SIZE / (1024 ** 3):.2f} GB"
                    f" ({percent:6.2f}%) "
                    f"{speed_mb:.2f} MB/s",
                    end="",
                    flush=True
                )

        finally:

            response.close()

    print()

    return downloaded


# ======================================================================
# DOWNLOAD DATASET
# ======================================================================

def download_dataset(
    download_url
):

    separator()
    print(
        "2. DOWNLOADING REAL DATASET"
    )
    separator()

    print()
    print(
        "Dataset:"
    )
    print(
        f"  {DATASET_NAME}"
    )

    print()
    print(
        "Sensor:"
    )
    print(
        f"  {SENSOR_NAME}"
    )

    print()
    print(
        "Destination:"
    )
    print(
        f"  {ZIP_PATH}"
    )

    print()
    print_size(
        "Expected size",
        EXPECTED_SIZE
    )

    # --------------------------------------------------------------
    # Existing complete ZIP
    # --------------------------------------------------------------

    if ZIP_PATH.exists():

        if validate_existing_zip():

            return True

        print()
        print(
            "Existing MARIDA.zip is invalid."
        )

        print(
            "It will NOT be used."
        )

        try:

            ZIP_PATH.unlink()

            print(
                "Invalid MARIDA.zip removed."
            )

        except Exception as e:

            fail(
                "Could not remove invalid "
                "MARIDA.zip.\n"
                f"ERROR: {e}"
            )

    # --------------------------------------------------------------
    # Determine partial file
    # --------------------------------------------------------------

    resume_position = 0

    if TEMP_PATH.exists():

        resume_position = (
            TEMP_PATH.stat().st_size
        )

        print()
        print(
            "Partial download detected."
        )

        print()
        print(
            "Partial file:"
        )
        print(
            f"  {TEMP_PATH}"
        )

        print()
        print_size(
            "Already downloaded",
            resume_position
        )

        # ----------------------------------------------------------
        # Never allow a partial file larger than expected
        # ----------------------------------------------------------

        if resume_position > EXPECTED_SIZE:

            print()
            print(
                "WARNING: Partial file is "
                "larger than expected."
            )

            print(
                "Removing it and restarting."
            )

            TEMP_PATH.unlink()

            resume_position = 0

    # --------------------------------------------------------------
    # Test Range support
    # --------------------------------------------------------------

    print()
    print(
        "Checking server Range/resume support..."
    )

    range_supported, final_url = (
        check_range_support(
            download_url
        )
    )

    if final_url != download_url:

        print()
        print(
            "Server redirected the download "
            "request."
        )

    download_url = final_url

    if range_supported:

        print(
            "PASS: HTTP Range resume is supported."
        )

    else:

        print(
            "WARNING: HTTP Range resume "
            "is not available."
        )

        if resume_position > 0:

            print()
            print(
                "The existing partial file "
                "cannot safely be resumed."
            )

            print(
                "It will be deleted and the "
                "download will restart."
            )

            try:

                TEMP_PATH.unlink()

            except Exception:
                pass

            resume_position = 0

    # --------------------------------------------------------------
    # Download attempts
    # --------------------------------------------------------------

    retry_count = 0

    consecutive_406 = 0

    while True:

        if resume_position >= EXPECTED_SIZE:

            break

        print()
        print(
            "Starting download connection..."
        )

        print(
            f"Resume position: "
            f"{resume_position:,} bytes"
        )

        try:

            new_position = (
                download_connection(
                    download_url,
                    resume_position
                )
            )

            resume_position = (
                new_position
            )

            # ------------------------------------------------------
            # Check size immediately
            # ------------------------------------------------------

            if resume_position == EXPECTED_SIZE:

                print()
                print(
                    "Download reached expected "
                    "file size."
                )

                break

            if resume_position > EXPECTED_SIZE:

                fail(
                    "Downloaded file became "
                    "larger than the expected "
                    "MARIDA archive."
                )

            # ------------------------------------------------------
            # Connection ended before completion
            # ------------------------------------------------------

            raise ConnectionError(
                "Connection ended before the "
                "expected dataset size was reached."
            )

        except KeyboardInterrupt:

            print()
            print()
            print(
                "DOWNLOAD INTERRUPTED BY USER."
            )

            print()

            if TEMP_PATH.exists():

                print(
                    "Partial download preserved:"
                )

                print(
                    f"  {TEMP_PATH}"
                )

                print_size(
                    "Current size",
                    TEMP_PATH.stat().st_size
                )

            print()
            print(
                "Run Step 60 again later "
                "to continue."
            )

            sys.exit(1)

        except Exception as e:

            retry_count += 1

            error_text = str(e)

            print()
            print()
            print(
                "WARNING: Download connection "
                "failed."
            )

            print(
                f"ERROR: {error_text}"
            )

            if TEMP_PATH.exists():

                resume_position = (
                    TEMP_PATH.stat().st_size
                )

            else:

                resume_position = 0

            print()

            print(
                "Current partial size:"
            )

            print(
                f"  {resume_position:,} bytes"
            )

            # ------------------------------------------------------
            # Special handling for HTTP 406
            # ------------------------------------------------------

            if (
                "406" in error_text
                or "NOT ACCEPTABLE"
                in error_text.upper()
            ):

                consecutive_406 += 1

                print()
                print(
                    "HTTP 406 detected."
                )

                print(
                    "The server rejected this "
                    "download request."
                )

                if (
                    consecutive_406
                    >= MAX_406_RETRIES
                ):

                    fail(
                        "Zenodo repeatedly returned "
                        "HTTP 406 NOT ACCEPTABLE.\n\n"
                        "The dataset was NOT accepted.\n"
                        "The partial file remains preserved."
                    )

                # --------------------------------------------------
                # Re-read Zenodo metadata to obtain
                # a fresh current download URL.
                # --------------------------------------------------

                print()
                print(
                    "Refreshing Zenodo download URL..."
                )

                try:

                    fresh_info = (
                        get_zenodo_metadata()
                    )

                    download_url = (
                        fresh_info[
                            "download_url"
                        ]
                    )

                    print()
                    print(
                        "PASS: Download URL refreshed."
                    )

                except SystemExit:

                    raise

                except Exception as refresh_error:

                    print(
                        "WARNING: Could not refresh "
                        "download URL."
                    )

                    print(
                        f"ERROR: "
                        f"{refresh_error}"
                    )

            else:

                consecutive_406 = 0

            # ------------------------------------------------------
            # Maximum retries
            # ------------------------------------------------------

            if retry_count >= MAX_RETRIES:

                fail(
                    "Maximum download retries exceeded.\n"
                    "The partial file has been preserved.\n"
                    "The dataset has NOT been accepted."
                )

            wait_time = (
                RETRY_WAIT_SECONDS
                * min(
                    retry_count,
                    6
                )
            )

            print()
            print(
                f"Retry "
                f"{retry_count}/{MAX_RETRIES}"
            )

            print(
                f"Waiting {wait_time} seconds..."
            )

            time.sleep(
                wait_time
            )

            # ------------------------------------------------------
            # Re-check partial position
            # ------------------------------------------------------

            if TEMP_PATH.exists():

                resume_position = (
                    TEMP_PATH.stat().st_size
                )

            else:

                resume_position = 0

            # ------------------------------------------------------
            # If resume is unavailable, restart safely
            # ------------------------------------------------------

            if not range_supported:

                if resume_position > 0:

                    print()
                    print(
                        "Range resume unavailable."
                    )

                    print(
                        "Restarting from zero "
                        "to prevent archive corruption."
                    )

                    try:

                        TEMP_PATH.unlink()

                    except Exception:
                        pass

                    resume_position = 0

    # ==================================================================
    # FINAL TEMP FILE SIZE CHECK
    # ==================================================================

    separator()
    print(
        "3. VERIFYING DOWNLOADED FILE SIZE"
    )
    separator()

    if not TEMP_PATH.exists():

        fail(
            "Expected partial download file "
            "does not exist."
        )

    actual_size = (
        TEMP_PATH.stat().st_size
    )

    print()
    print_size(
        "Expected size",
        EXPECTED_SIZE
    )

    print()
    print_size(
        "Actual size",
        actual_size
    )

    if actual_size != EXPECTED_SIZE:

        fail(
            "Downloaded file size does not "
            "match expected MARIDA size."
        )

    print()
    print(
        "PASS: File size matches exactly."
    )

    # ==================================================================
    # MOVE TO FINAL ZIP
    # ==================================================================

    print()
    print(
        "Moving verified-size archive "
        "to final path..."
    )

    try:

        if ZIP_PATH.exists():

            ZIP_PATH.unlink()

        shutil.move(
            str(TEMP_PATH),
            str(ZIP_PATH)
        )

    except Exception as e:

        fail(
            "Unable to move verified archive "
            "to final path.\n"
            f"ERROR: {e}"
        )

    print()
    print(
        "PASS: MARIDA.zip saved."
    )

    return True


# ======================================================================
# FINAL INTEGRITY CHECK
# ======================================================================

def verify_integrity():

    separator()
    print(
        "4. FINAL MARIDA DATASET INTEGRITY CHECK"
    )
    separator()

    if not ZIP_PATH.exists():

        fail(
            "MARIDA.zip does not exist."
        )

    actual_size = (
        ZIP_PATH.stat().st_size
    )

    print()
    print_size(
        "Expected size",
        EXPECTED_SIZE
    )

    print()
    print_size(
        "Actual size",
        actual_size
    )

    if actual_size != EXPECTED_SIZE:

        fail(
            "FINAL SIZE CHECK FAILED."
        )

    print()
    print(
        "PASS: Final file size verified."
    )

    actual_md5 = calculate_md5(
        ZIP_PATH
    )

    print()
    print(
        "Expected MD5:"
    )
    print(
        f"  {EXPECTED_MD5}"
    )

    print()
    print(
        "Actual MD5:"
    )
    print(
        f"  {actual_md5}"
    )

    if (
        actual_md5.lower()
        != EXPECTED_MD5.lower()
    ):

        print()
        print(
            "DATASET INTEGRITY CHECK FAILED."
        )

        print()
        print(
            "The archive will NOT be used."
        )

        try:

            ZIP_PATH.unlink()

            print()
            print(
                "Invalid MARIDA.zip removed."
            )

        except Exception as e:

            print()
            print(
                "WARNING: Could not remove "
                "invalid archive."
            )

            print(
                f"ERROR: {e}"
            )

        fail(
            "MD5 checksum mismatch."
        )

    print()
    print(
        "PASS: MD5 checksum matches."
    )

    return actual_md5


# ======================================================================
# STATUS FILE
# ======================================================================

def write_status(
    success,
    download_url,
    actual_md5=None,
    error=None
):

    status = {

        "step": STEP_NUMBER,

        "step_name":
            "AUTOMATIC_SATELLITE_SARGASSUM_DATASET_DOWNLOAD",

        "dataset":
            DATASET_NAME,

        "sensor":
            SENSOR_NAME,

        "source":
            "Zenodo",

        "zenodo_record":
            ZENODO_RECORD_URL,

        "download_url":
            download_url,

        "output_file":
            str(ZIP_PATH),

        "expected_filename":
            EXPECTED_FILENAME,

        "expected_size_bytes":
            EXPECTED_SIZE,

        "expected_md5":
            EXPECTED_MD5,

        "actual_size_bytes":
            (
                ZIP_PATH.stat().st_size
                if ZIP_PATH.exists()
                else None
            ),

        "actual_md5":
            actual_md5,

        "download_verified":
            success,

        "scientific_safety": {

            "random_negative_creation":
                False,

            "synthetic_values":
                False,

            "imputation":
                False,

            "interpolation":
                False,

            "spatial_averaging":
                False,

            "temporal_interpolation":
                False,

            "environmental_values_created":
                False,

            "labels_created":
                False,

            "old_verified_labels_modified":
                False,

            "ml_training":
                False
        },

        "status":
            "COMPLETE"
            if success
            else "FAILED",

        "error":
            error
    }

    try:

        with open(
            STATUS_PATH,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                status,
                f,
                indent=2
            )

    except Exception as e:

        print()
        print(
            "WARNING: Could not write "
            "status file."
        )

        print(
            f"ERROR: {e}"
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    setup_directories()

    # --------------------------------------------------------------
    # Reset log
    # --------------------------------------------------------------

    try:

        with open(
            LOG_PATH,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                "SARGAWATCH STEP 60 LOG\n"
            )

            f.write(
                "=" * 78
                + "\n"
            )

    except Exception:
        pass

    # --------------------------------------------------------------
    # Header
    # --------------------------------------------------------------

    separator()

    print(
        "SARGAWATCH STEP 60"
    )

    separator()

    print()

    print(
        "AUTOMATIC SATELLITE-LABELLED "
        "SARGASSUM DATASET DOWNLOAD"
    )

    print()

    print(
        f"DATASET: {DATASET_NAME}"
    )

    print(
        f"SENSOR: {SENSOR_NAME}"
    )

    print()

    separator()

    print(
        "SCIENTIFIC SAFETY MODE"
    )

    separator()

    print(
        "  NO RANDOM NEGATIVE CREATION"
    )

    print(
        "  NO SYNTHETIC VALUES"
    )

    print(
        "  NO IMPUTATION"
    )

    print(
        "  NO INTERPOLATION"
    )

    print(
        "  NO SPATIAL AVERAGING"
    )

    print(
        "  NO TEMPORAL INTERPOLATION"
    )

    print(
        "  NO ENVIRONMENTAL VALUES CREATED"
    )

    print(
        "  NO LABELS CREATED"
    )

    print(
        "  NO OLD VERIFIED LABELS MODIFIED"
    )

    print(
        "  NO ML TRAINING"
    )

    print()

    # --------------------------------------------------------------
    # Metadata
    # --------------------------------------------------------------

    info = get_zenodo_metadata()

    download_url = (
        info["download_url"]
    )

    # --------------------------------------------------------------
    # Download + verification
    # --------------------------------------------------------------

    try:

        download_dataset(
            download_url
        )

        actual_md5 = (
            verify_integrity()
        )

        write_status(
            success=True,
            download_url=download_url,
            actual_md5=actual_md5,
            error=None
        )

    except SystemExit:

        raise

    except Exception as e:

        write_status(
            success=False,
            download_url=download_url,
            actual_md5=None,
            error=str(e)
        )

        fail(
            str(e)
        )

    # --------------------------------------------------------------
    # Final success
    # --------------------------------------------------------------

    separator()

    print(
        "STEP 60 COMPLETE"
    )

    separator()

    print()

    print(
        "PASS: REAL MARIDA DATASET "
        "DOWNLOADED AND VERIFIED."
    )

    print()

    print(
        "Dataset:"
    )

    print(
        f"  {ZIP_PATH}"
    )

    print()

    print(
        "Size:"
    )

    print(
        f"  {ZIP_PATH.stat().st_size:,} bytes"
    )

    print()

    print(
        "MD5:"
    )

    print(
        f"  {actual_md5}"
    )

    print()

    print(
        "Status:"
    )

    print(
        f"  {STATUS_PATH}"
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "  Step 60 only downloaded and "
        "verified the real dataset."
    )

    print(
        "  No labels were created."
    )

    print(
        "  No existing labels were modified."
    )

    print(
        "  No ML training was performed."
    )

    print()

    print(
        "NEXT STEP:"
    )

    print(
        "  Do NOT create Step 61 until "
        "Step 60 verification shows PASS."
    )

    print()


# ======================================================================
# RUN
# ======================================================================

if __name__ == "__main__":
    main()