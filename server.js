
import datasetRoutes from "./routes/datasetRoutes.js";
import aiRoutes from "./routes/aiRoutes.js";

import express from "express";
import mongoose from "mongoose";
import cors from "cors";
import mlBloomRoutes from "./routes/mlBloomRoutes.js";
import manualScanRoutes from "./routes/manualScanRoutes.js";
import dotenv from "dotenv";
import { spawn } from "child_process";
import path from "path";
import { fileURLToPath } from "url";

import userRoutes from "./routes/userRoutes.js";
import communityReportRoutes from "./routes/communityReportRoutes.js";
import helpRoutes from "./routes/help.js";
import authRoutes from "./routes/authRoutes.js";
import bloomRoutes from "./routes/bloomRoutes.js";
import environmentRoutes from "./routes/environmentRoutes.js";
import adminRoutes from "./routes/adminRoutes.js";
import passport from "./config/passport.js";

dotenv.config();

// ==========================================================
// PATH CONFIGURATION
// ==========================================================

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Project root:
// C:\sargawatch\sargawatch-backend
const PROJECT_ROOT = __dirname;

// Python folder:
// C:\sargawatch\sargawatch-backend\python
const PYTHON_FOLDER = path.join(
    PROJECT_ROOT,
    "python"
);

// Python automatic pipeline
const PYTHON_PIPELINE = path.join(
    PYTHON_FOLDER,
    "auto_update_sentinel2_pipeline.py"
);

// ==========================================================
// PYTHON ENVIRONMENT
// ==========================================================

const PYTHON_EXE =
    "C:\\sargawatch\\micromamba\\micromamba.exe";

// ==========================================================
// EXPRESS APP
// ==========================================================

const app = express();

// ==========================================================
// CONFIGURATION
// ==========================================================

const PORT = process.env.PORT || 5000;

// ==========================================================
// FASTAPI BRIDGE
// ==========================================================

const FASTAPI_URL = process.env.FASTAPI_URL || "http://127.0.0.1:8000";

// ==========================================================
// FASTAPI BRIDGE
// ==========================================================



// ==========================================================
// MIDDLEWARE
// ==========================================================

app.use(express.json());

// Passport OAuth initialization
app.use(passport.initialize());

app.use(
    express.urlencoded({
        extended: true
    })
);

// ==========================================================
// CORS
// ==========================================================
//
// IMPORTANT:
// These must be normal URL strings.
// Do NOT use Markdown formatting such as
// [http://localhost:5173](http://localhost:5173)
// ==========================================================

const allowedOrigins = [
    "http://localhost:5173",
    "http://localhost:5174",
    "http://localhost:5175",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:5174",
    "http://192.168.0.145:5173"
];

app.use(
    cors({
        origin: function (origin, callback) {

            // Allow requests with no origin
            // such as Postman or server-to-server requests.
            if (!origin) {
                return callback(null, true);
            }

            if (allowedOrigins.includes(origin)) {
                return callback(null, true);
            }

            console.log(
                `CORS blocked origin: ${origin}`
            );

            return callback(
                new Error("Not allowed by CORS")
            );
        },

        credentials: true,

        methods: [
            "GET",
            "POST",
            "PUT",
            "PATCH",
            "DELETE",
            "OPTIONS"
        ],

        allowedHeaders: [
            "Content-Type",
            "Authorization"
        ]
    })
);

// ==========================================================
// REQUEST LOGGER
// ==========================================================

app.use(
    (req, res, next) => {
        if (req.originalUrl.startsWith("/api")) {
            req.app.locals.apiRequestCount =
                (req.app.locals.apiRequestCount || 0) + 1;
        }

        console.log(
            `${new Date().toISOString()} - ${req.method} ${req.originalUrl}`
        );

        next();
    }
);

// ==========================================================
// SARGAWATCH DATA EXPORT DOWNLOADS
// ==========================================================

const RAW_SATELLITE_FILE = path.join(PROJECT_ROOT,"datasets","sentinel2","l1c","S2C_MSIL1C_20260919T023531_N0512_R089_T49MGQ_20260919T042941.zip");
const PROCESSED_SATELLITE_FILE = path.join(PYTHON_FOLDER,"processed_data","step100_real_sentinel2","S2C_2026-09-19_T49MGQ_real_256x256_11band.tif");
const DETECTION_CSV_FILE = path.join(PYTHON_FOLDER,"processed_data","step100_real_sentinel2","S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv");

app.get("/api/download/raw-satellite",(req,res)=>res.download(RAW_SATELLITE_FILE,path.basename(RAW_SATELLITE_FILE)));
app.get("/api/download/processed-data",(req,res)=>res.download(PROCESSED_SATELLITE_FILE,path.basename(PROCESSED_SATELLITE_FILE)));
app.get("/api/download/detection-csv",(req,res)=>res.download(DETECTION_CSV_FILE,path.basename(DETECTION_CSV_FILE)));
// ==========================================================
// MONGODB CONNECTION
// ==========================================================

mongoose.set(
    "strictQuery",
    true
);

mongoose
    .connect(process.env.MONGO_URI)

    .then(() => {

        console.log(
            "=============================================="
        );

        console.log(
            "MongoDB connected successfully"
        );

        console.log(
            "=============================================="
        );
    })

    .catch((err) => {

        console.error(
            "MongoDB connection error:",
            err.message
        );

        process.exit(1);
    });

// ==========================================================
// ROOT ROUTE
// ==========================================================

app.get(
    "/",
    (req, res) => {

        return res.json({

            project:
                "SARGAWATCH",

            status:
                "API Running",

            message:
                "SARGAWATCH Node.js backend is running"

        });
    }
);

// ==========================================================
// ==========================================================
// FASTAPI DATA BRIDGE
// ==========================================================
app.get("/api/bloom-map", async (req, res) => {
    try {
        const response = await fetch(`${FASTAPI_URL}/bloom-map`);
        const data = await response.json();
        res.status(response.status).json(data);
    } catch (error) {
        console.error("FastAPI /bloom-map error:", error.message);
        res.status(503).json({ success: false, message: "FastAPI unavailable", error: error.message });
    }
});

app.get("/api/historical-sargassum", async (req, res) => {
    try {
        const response = await fetch(`${FASTAPI_URL}/historical-sargassum`);
        const data = await response.json();
        res.status(response.status).json(data);
    } catch (error) {
        console.error("FastAPI /historical-sargassum error:", error.message);
        res.status(503).json({ success: false, message: "FastAPI unavailable", error: error.message });
    }
});

// AUTHENTICATION ROUTES
// ==========================================================

console.log(
    "Loading authentication routes..."
);

app.use(
    "/api/auth",
    authRoutes
);

console.log(
    "Authentication routes mounted at /api/auth"
);

// ==========================================================
// USER ROUTES
// ==========================================================

app.use(
    "/api/user",
    userRoutes
);

app.use("/uploads", express.static(path.join(PROJECT_ROOT, "uploads")));

app.use(
    "/api/community-reports",
    communityReportRoutes
);

// ==========================================================
// HELP ROUTES
// ==========================================================

app.use(
    "/api/help",
    helpRoutes
);

// ==========================================================
// BLOOM / ML ROUTES
// ==========================================================

app.use(
    "/api/bloom",
    bloomRoutes
);

app.use(
    "/api/environment",
    environmentRoutes
);


// ==========================================================
// ==========================================================
// ADMIN ROUTES
// ==========================================================

app.use(
    "/api/admin",
    adminRoutes
);

app.use(
    "/api/admin/datasets",
    datasetRoutes
);


// ==========================================================// TEMPORARY ROUTE DEBUG - STEP 116
// ==========================================================

app.get(
    "/api/debug/ml-routes",
    (req, res) => {

        const routes =
            app._router?.stack
                ?.filter(layer => layer.route)
                ?.map(layer => ({
                    path: layer.route.path,
                    methods: Object.keys(layer.route.methods)
                })) || [];

        const routers =
            app._router?.stack
                ?.filter(layer => layer.name === "router")
                ?.map(layer => ({
                    name: layer.name,
                    regexp: String(layer.regexp)
                })) || [];

        return res.json({
            success: true,
            debug: "STEP 116",
            direct_routes: routes,
            mounted_routers: routers
        });
    }
);

// ==========================================================
// STEP 101 FASTAPI ML BRIDGE
// ==========================================================
//
// Node.js -> FastAPI Step 101
//
// Available endpoints:
//
// GET /api/ml-bloom/health
// GET /api/ml-bloom/status
// GET /api/ml-bloom/inference?patch_id=...
//
// ==========================================================

app.use(
    "/api/ml-bloom",
    mlBloomRoutes
);
app.use("/api/ml-bloom/scan", manualScanRoutes);

app.use(
    "/api/ai",
    aiRoutes
);

console.log("AI routes mounted at /api/ai");

// ==========================================================
// AUTH ROUTE TEST
// ==========================================================

app.get(
    "/api/auth-server-test",
    (req, res) => {

        return res.json({

            success:
                true,

            message:
                "Node.js authentication server is reachable",

            authBaseRoute:
                "/api/auth"

        });
    }
);

// ==========================================================
// PYTHON AUTOMATIC DATA PIPELINE
// ==========================================================

function startPythonPipeline() {

    console.log("");
    console.log(
        "=============================================="
    );

    console.log(
        " SARGAWATCH AUTOMATIC DATA PIPELINE"
    );

    console.log(
        "=============================================="
    );

    console.log(
        "Starting Python pipeline..."
    );

    console.log(
        `Python executable: ${PYTHON_EXE}`
    );

    console.log(
        `Python folder: ${PYTHON_FOLDER}`
    );

    console.log(
        `Pipeline: ${PYTHON_PIPELINE}`
    );

    console.log(
        "=============================================="
    );

    console.log("");

    // ------------------------------------------------------
    // Verify Python executable
    // ------------------------------------------------------

    if (!PYTHON_EXE) {

        console.error(
            "Python executable path is empty."
        );

        return;
    }

    // ------------------------------------------------------
    // START PYTHON
    // ------------------------------------------------------

    const pythonProcess = spawn(
        PYTHON_EXE,
        [
            "run",
            "-n",
            "sargawatch-ml",
            "python",
            "-u",
            PYTHON_PIPELINE
        ],
        {
            cwd: PYTHON_FOLDER,

            // Do NOT use shell:true
            shell: false,

            windowsHide: false,

            env: {
                ...process.env,

                PYTHONIOENCODING:
                    "utf-8",

                PYTHONUTF8:
                    "1"
            }
        }
    );

    // ------------------------------------------------------
    // PYTHON STANDARD OUTPUT
    // ------------------------------------------------------

    pythonProcess.stdout.on(
        "data",
        (data) => {

            const output =
                data
                    .toString("utf8")
                    .trim();

            if (output) {

                console.log(
                    `[PYTHON] ${output}`
                );
            }
        }
    );

    // ------------------------------------------------------
    // PYTHON ERROR OUTPUT
    // ------------------------------------------------------

    pythonProcess.stderr.on(
        "data",
        (data) => {

            const output =
                data
                    .toString("utf8")
                    .trim();

            if (output) {

                console.error(
                    `[PYTHON ERROR] ${output}`
                );
            }
        }
    );

    // ------------------------------------------------------
    // PYTHON PROCESS ERROR
    // ------------------------------------------------------

    pythonProcess.on(
        "error",
        (error) => {

            console.error("");

            console.error(
                "=============================================="
            );

            console.error(
                "PYTHON PIPELINE FAILED TO START"
            );

            console.error(
                "=============================================="
            );

            console.error(
                error.message
            );

            console.error("");
        }
    );

    // ------------------------------------------------------
    // PYTHON PROCESS FINISHED
    // ------------------------------------------------------

    pythonProcess.on(
        "close",
        (code) => {

            console.log("");

            console.log(
                "=============================================="
            );

            if (code === 0) {

                console.log(
                    "PYTHON PIPELINE COMPLETED SUCCESSFULLY"
                );

            } else {

                console.error(
                    `PYTHON PIPELINE EXITED WITH CODE ${code}`
                );
            }

            console.log(
                "=============================================="
            );

            console.log("");
        }
    );
}

// ==========================================================
// 404 HANDLER
// MUST BE AFTER ALL ROUTES
// ==========================================================

app.use(
    (req, res) => {

        console.log(
            "ROUTE NOT FOUND:",
            req.method,
            req.originalUrl
        );

        return res.status(404).json({

            success:
                false,

            message:
                "Route not found",

            method:
                req.method,

            path:
                req.originalUrl

        });
    }
);

// ==========================================================
// ERROR HANDLER
// ==========================================================

app.use(
    (err, req, res, next) => {

        console.error(
            "SERVER ERROR:",
            err
        );

        return res.status(500).json({

            success:
                false,

            message:
                "Internal server error",

            error:
                err.message

        });
    }
);


// ==========================================================
// ENVIRONMENTAL FASTAPI SERVICE
// ==========================================================

const ENVIRONMENT_PYTHON_EXE =
    "C:\\Users\\ssush\\Miniconda3_new\\envs\\sargawatch\\python.exe";

let environmentalApiProcess = null;

async function startEnvironmentalApi() {
    const healthUrl = `${FASTAPI_URL}/health`;

    for (let attempt = 1; attempt <= 5; attempt++) {
        try {
            const response = await fetch(healthUrl, {
                signal: AbortSignal.timeout(4000)
            });

            if (response.ok) {
                console.log(
                    "[ENVIRONMENT] FastAPI is already running and healthy."
                );
                return;
            }
        } catch (error) {
            console.log(
                `[ENVIRONMENT] Health check ${attempt}/5 failed: ${error.message}`
            );
        }

        if (attempt < 5) {
            await new Promise(resolve => setTimeout(resolve, 1000));
        }
    }

    console.log(
        "[ENVIRONMENT] FastAPI health check failed after retries."
    );
    launchEnvironmentalApi();
}

function launchEnvironmentalApi() {
    if (environmentalApiProcess) return;

    console.log("[ENVIRONMENT] Starting FastAPI on port 8000...");

    environmentalApiProcess = spawn(
        ENVIRONMENT_PYTHON_EXE,
        [
            "-m", "uvicorn",
            "api:app",
            "--host", "127.0.0.1",
            "--port", "8000"
        ],
        {
            cwd: PYTHON_FOLDER,
            shell: false,
            windowsHide: true,
            env: {
                ...process.env,
                PYTHONIOENCODING: "utf-8",
                PYTHONUTF8: "1"
            }
        }
    );

    environmentalApiProcess.stdout.on("data", (data) => {
        console.log(`[ENVIRONMENT] ${data.toString("utf8").trim()}`);
    });

    environmentalApiProcess.stderr.on("data", (data) => {
        console.log(`[ENVIRONMENT] ${data.toString("utf8").trim()}`);
    });

    environmentalApiProcess.on("error", (error) => {
        console.error("[ENVIRONMENT] Failed to start:", error.message);
        environmentalApiProcess = null;
    });

    environmentalApiProcess.on("close", (code) => {
        console.log(`[ENVIRONMENT] FastAPI exited with code ${code}.`);
        environmentalApiProcess = null;
    });
}

// ==========================================================
// START SERVER
// ==========================================================

app.listen(
    PORT,
    "0.0.0.0",
    () => {

        if (process.env.RUN_ENVIRONMENT_PIPELINE !== "false") {
    startEnvironmentalApi();
} else {
    console.log("[ENVIRONMENT] FastAPI startup skipped by deployment configuration.");
}

        console.log("");

        console.log(
            "=============================================="
        );

        console.log(
            "          SARGAWATCH NODE SERVER"
        );

        console.log(
            "=============================================="
        );

        console.log(
            `Server running on port ${PORT}`
        );

        console.log(
            `Local: http://localhost:${PORT}`
        );

        console.log(
            `API: http://localhost:${PORT}/api`
        );

        console.log(
            `Auth: http://localhost:${PORT}/api/auth`
        );

        console.log(
            `Auth test: http://localhost:${PORT}/api/auth-server-test`
        );

        console.log(
            "ML Bridge: http://localhost:" +
            PORT +
            "/api/ml-bloom"
        );

        console.log(
            "=============================================="
        );

        console.log(
            "Authentication routes:"
        );

        console.log(
            "POST /api/auth/login"
        );

        console.log(
            "POST /api/auth/pre-signup"
        );

        console.log(
            "POST /api/auth/final-signup"
        );

        console.log(
            "POST /api/auth/request-otp"
        );

        console.log(
            "POST /api/auth/verify-otp"
        );

        console.log(
            "POST /api/auth/login-with-otp"
        );

        console.log(
            "POST /api/auth/reset-password"
        );

        console.log(
            "GET  /api/auth/protected"
        );

        console.log(
            "=============================================="
        );

        // ==================================================
        // START PYTHON AUTOMATION
        // ==================================================

        console.log("Automatic Sentinel-2 launch disabled; scans are started manually from the Officer Dashboard.");
    }
);
























