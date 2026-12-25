import { promisify } from "node:util";
import { execFile } from "node:child_process";

const execFileAsync = promisify(execFile);

const PYTHON = process.env.PYTHON_EXECUTABLE || "python";
const TIMEOUT_MS = 15000;

function result(provider, status, message, latencyMs, checkedAt) {
  return { provider, status, message, latencyMs, checkedAt };
}

async function checkSentinel2() {
  const checkedAt = new Date().toISOString();
  const started = Date.now();

  const username = process.env.CDSE_USERNAME;
  const password = process.env.CDSE_PASSWORD;

  if (!username || !password) {
    return result(
      "sentinel2",
      "Not configured",
      "Copernicus credentials are not configured on the backend.",
      0,
      checkedAt
    );
  }

  try {
    const body = new URLSearchParams({
      grant_type: "password",
      username,
      password,
      client_id: "cdse-public",
    });

    const response = await fetch(
      "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token",
      {
        method: "POST",
        headers: { "Content-Type": "application/x-www-form-urlencoded" },
        body,
        signal: AbortSignal.timeout(TIMEOUT_MS),
      }
    );

    if (!response.ok) {
      return result(
        "sentinel2",
        "Unavailable",
        "Copernicus authentication was rejected or unavailable.",
        Date.now() - started,
        checkedAt
      );
    }

    const data = await response.json();

    if (!data.access_token) {
      return result(
        "sentinel2",
        "Unavailable",
        "Copernicus did not return an access token.",
        Date.now() - started,
        checkedAt
      );
    }

    return result(
      "sentinel2",
      "Connected",
      "Copernicus authentication succeeded.",
      Date.now() - started,
      checkedAt
    );
  } catch {
    return result(
      "sentinel2",
      "Unavailable",
      "Copernicus could not be reached or the request timed out.",
      Date.now() - started,
      checkedAt
    );
  }
}

async function checkModis() {
  const checkedAt = new Date().toISOString();
  const started = Date.now();

  const pythonCode = [
    "import earthaccess",
    "import os",
    "token = os.environ.get('EARTHDATA_TOKEN')",
    "if token:",
    "    try:",
    "        earthaccess.login(strategy='environment')",
    "    except Exception:",
    "        earthaccess.login(strategy='netrc')",
    "else:",
    "    earthaccess.login(strategy='netrc')",
  ].join("\n");

  try {
    await execFileAsync(PYTHON, ["-c", pythonCode], {
      timeout: TIMEOUT_MS,
      windowsHide: true,
      maxBuffer: 1024 * 1024,
      env: process.env,
    });

    return result(
      "modis",
      "Connected",
      "NASA Earthdata authentication succeeded.",
      Date.now() - started,
      checkedAt
    );
  } catch (error) {
    const stderr =
      typeof error?.stderr === "string"
        ? error.stderr.toLowerCase()
        : "";

    const notInstalled =
      error?.code === "ENOENT" ||
      stderr.includes("no module named");

    return result(
      "modis",
      notInstalled ? "Not configured" : "Unavailable",
      notInstalled
        ? "Python or the earthaccess package is unavailable."
        : "NASA Earthdata authentication failed, credentials were unavailable, or the check timed out.",
      Date.now() - started,
      checkedAt
    );
  }
}

async function checkNoaa() {
  const checkedAt = new Date().toISOString();
  const started = Date.now();

  try {
    const response = await fetch(
      "https://coastwatch.pfeg.noaa.gov/erddap/info/ncdcOisst21Agg/index.json",
      {
        signal: AbortSignal.timeout(TIMEOUT_MS),
      }
    );

    if (!response.ok) {
      return result(
        "noaa",
        "Unavailable",
        "NOAA ERDDAP metadata endpoint returned an unsuccessful response.",
        Date.now() - started,
        checkedAt
      );
    }

    const data = await response.json();
    const rows = data?.table?.rows;

    if (!Array.isArray(rows)) {
      return result(
        "noaa",
        "Unavailable",
        "NOAA responded, but the expected metadata table was not returned.",
        Date.now() - started,
        checkedAt
      );
    }

    const hasExpectedDataset = rows.some(
      (row) =>
        Array.isArray(row) &&
        row.some((value) => value === "ncdcOisst21Agg")
    );

    const hasNoaaCreator = rows.some(
      (row) =>
        Array.isArray(row) &&
        row[0] === "attribute" &&
        row[1] === "NC_GLOBAL" &&
        row[2] === "creator_name" &&
        row[4] === "NOAA NCEI"
    );

    const hasGridMetadata = rows.some(
      (row) =>
        Array.isArray(row) &&
        row[0] === "attribute" &&
        row[1] === "NC_GLOBAL" &&
        row[2] === "cdm_data_type" &&
        row[4] === "Grid"
    );

    /*
     * Accept the dataset when the expected NOAA dataset ID is present,
     * while also supporting the stricter NOAA NCEI + Grid metadata check
     * used by the main version.
     */
    const validMetadata =
      hasExpectedDataset || (hasNoaaCreator && hasGridMetadata);

    return result(
      "noaa",
      validMetadata ? "Connected" : "Unavailable",
      validMetadata
        ? "NOAA ERDDAP dataset metadata is reachable."
        : "NOAA responded, but the expected dataset metadata was not confirmed.",
      Date.now() - started,
      checkedAt
    );
  } catch {
    return result(
      "noaa",
      "Unavailable",
      "NOAA ERDDAP could not be reached or returned invalid metadata.",
      Date.now() - started,
      checkedAt
    );
  }
}

async function checkGee() {
  return result(
    "gee",
    "Not configured",
    "No authenticated Google Earth Engine integration is configured on the backend.",
    0,
    new Date().toISOString()
  );
}

const checks = {
  sentinel2: checkSentinel2,
  modis: checkModis,
  noaa: checkNoaa,
  gee: checkGee,
};

export async function getApiStatuses(req, res) {
  const entries = await Promise.all(
    Object.entries(checks).map(async ([provider, check]) => {
      try {
        return await check();
      } catch {
        return result(
          provider,
          "Unavailable",
          "The provider status check failed unexpectedly.",
          0,
          new Date().toISOString()
        );
      }
    })
  );

  const statuses = Object.fromEntries(
    entries.map((entry) => [entry.provider, entry])
  );

  return res.json({
    success: true,
    checkedAt: new Date().toISOString(),
    providers: statuses,
  });
}

export async function getApiStatus(req, res) {
  const provider = String(req.params.provider || "").toLowerCase();
  const check = checks[provider];

  if (!check) {
    return res.status(404).json({
      success: false,
      message: "Unknown API provider.",
    });
  }

  try {
    const status = await check();

    return res.json({
      success: true,
      ...status,
    });
  } catch {
    return res.status(200).json({
      success: true,
      ...result(
        provider,
        "Unavailable",
        "The provider status check failed unexpectedly.",
        0,
        new Date().toISOString()
      ),
    });
  }
}