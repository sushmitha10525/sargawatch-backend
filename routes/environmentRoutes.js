import express from "express";

const router = express.Router();

const ENVIRONMENT_API_URL =
  process.env.ENVIRONMENT_API_URL || "http://127.0.0.1:8000";

async function fetchWithTimeout(url, timeout = 30000) {
  const controller = new AbortController();

  const timer = setTimeout(() => {
    controller.abort();
  }, timeout);

  try {
    return await fetch(url, {
      signal: controller.signal,
    });
  } finally {
    clearTimeout(timer);
  }
}

// GET /api/environment
router.get("/", async (req, res) => {
  try {
    const response = await fetchWithTimeout(
      `${ENVIRONMENT_API_URL}/environment`,
      10000
    );

    const data = await response.json();

    return res.status(response.status).json(data);
  } catch (error) {
    console.error("Environment bridge error:", error.message);

    return res.status(503).json({
      success: false,
      message: "Environmental FastAPI service is unavailable",
      error: error.message,
    });
  }
});

// GET /api/environment/datasets
router.get("/datasets", async (req, res) => {
  try {
    const response = await fetchWithTimeout(`${ENVIRONMENT_API_URL}/environment`, 10000);
    const data = await response.json();
    return res.status(response.status).json(data);
  } catch (error) {
    console.error("Environment datasets bridge error:", error.message);
    return res.status(503).json({
      success: false,
      message: "Environmental FastAPI service is unavailable",
      error: error.message,
    });
  }
});

// GET /api/environment/sst
router.get("/sst", async (req, res) => {
  try {
    const response = await fetchWithTimeout(
      `${ENVIRONMENT_API_URL}/sst`,
      10000
    );

    const data = await response.json();

    return res.status(response.status).json(data);
  } catch (error) {
    console.error("SST bridge error:", error.message);

    return res.status(503).json({
      success: false,
      message: "SST FastAPI service is unavailable",
      error: error.message,
    });
  }
});

// GET /api/environment/:dataset
router.get("/:dataset", async (req, res) => {
  try {
    const dataset = String(req.params.dataset).trim();

    if (!dataset) {
      return res.status(400).json({
        success: false,
        message: "Dataset name is required",
      });
    }

    const response = await fetchWithTimeout(
      `${ENVIRONMENT_API_URL}/environment/${encodeURIComponent(dataset)}`,
      10000
    );

    const data = await response.json();

    return res.status(response.status).json(data);
  } catch (error) {
    console.error("Environment dataset bridge error:", error.message);

    return res.status(503).json({
      success: false,
      message: "Environmental FastAPI service is unavailable",
      error: error.message,
    });
  }
});

// GET /api/environment/:dataset/point
router.get("/:dataset/point", async (req, res) => {
  try {
    const dataset = String(req.params.dataset).trim();
    const { latitude, longitude, date } = req.query;

    if (!dataset || latitude === undefined || longitude === undefined) {
      return res.status(400).json({
        success: false,
        message: "dataset, latitude and longitude are required",
      });
    }

    const params = new URLSearchParams({
      latitude: String(latitude),
      longitude: String(longitude),
    });

    if (date !== undefined) {
      params.set("date", String(date));
    }

    const response = await fetchWithTimeout(
      `${ENVIRONMENT_API_URL}/environment/${encodeURIComponent(dataset)}/point?${params.toString()}`,
      60000
    );

    const data = await response.json();

    return res.status(response.status).json(data);
  } catch (error) {
    console.error("Environment point bridge error:", error.message);

    return res.status(503).json({
      success: false,
      message: "Environmental FastAPI service is unavailable",
      error: error.message,
    });
  }
});

export default router;








