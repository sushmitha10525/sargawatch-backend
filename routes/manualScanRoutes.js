import express from "express";
import fs from "fs";
import path from "path";
import { spawn } from "child_process";
import { authenticate, authorizeOfficerOrAdmin } from "../middleware/auth.js";

const router = express.Router();
const root = process.cwd();
const pythonFolder = path.join(root, "python");
const pipeline = path.join(pythonFolder, "auto_update_sentinel2_pipeline.py");
const pythonExe = "C:\\sargawatch\\micromamba\\micromamba.exe";
const outputFolder = path.join(pythonFolder, "processed_data", "step100_real_sentinel2");
const detectionsFile = path.join(outputFolder, "S2C_latest_full_roi_sargassum_detections.csv");
const summaryFile = path.join(outputFolder, "S2C_latest_full_roi_sargassum_summary.json");

let child = null;
let stopRequested = false;
let stopReason = null;
let timeoutTimer = null;
const MAX_SCAN_RUNTIME_MS = 900000;

let state = {
    status: "idle",
    startedAt: null,
    finishedAt: null,
    exitCode: null,
    error: null,
    logs: [],
    resultsAvailable: false
};
let previousFiles = {};

function logLine(value) {
    state.logs.push(String(value).trim().slice(0, 1000));
    if (state.logs.length > 80) state.logs.shift();
}

function fileStamp(file) {
    try {
        return fs.statSync(file).mtimeMs;
    } catch {
        return 0;
    }
}

function readFreshResults() {
    if (state.status !== "completed" || state.exitCode !== 0) {
        throw new Error("A successful manual scan must finish before results can be loaded.");
    }

    if (
        !fs.existsSync(detectionsFile) ||
        !fs.existsSync(summaryFile) ||
        fileStamp(detectionsFile) <= previousFiles.detections ||
        fileStamp(summaryFile) <= previousFiles.summary
    ) {
        throw new Error("Fresh scan outputs were not produced. Existing detections were not reused.");
    }

    const summary = JSON.parse(fs.readFileSync(summaryFile, "utf8"));
    const expectedRoi = state.roi;
    const actualRoi = summary.roi;
    
    if (
        !expectedRoi ||
        !actualRoi ||
        actualRoi.west !== expectedRoi.west ||
        actualRoi.south !== expectedRoi.south ||
        actualRoi.east !== expectedRoi.east ||
        actualRoi.north !== expectedRoi.north
    ) {
        throw new Error("Scan results do not match the selected region.");
    }
    
    const content = fs.readFileSync(detectionsFile, "utf8").trim();
    const lines = content ? content.split(/\r?\n/) : [];
    const detections = [];

    if (lines.length > 1) {
        const headers = lines[0].split(",").map(value => value.trim());
        const index = Object.fromEntries(headers.map((name, i) => [name, i]));

        for (const line of lines.slice(1)) {
            const parts = line.split(",");
            const latitude = Number(parts[index.latitude]);
            const longitude = Number(parts[index.longitude]);
            const class_id = Number(parts[index.class_id]);

            if (
                Number.isFinite(latitude) &&
                Number.isFinite(longitude) &&
                Number.isFinite(class_id) &&
                (class_id === 2 || class_id === 3)
            ) {
                detections.push({
                    latitude,
                    longitude,
                    class_id,
                    scene_date: summary.scene_date || null,
                    product: summary.product || null,
                    prediction: 1,
                    bloom: 1,
                    is_bloom: true,
                    bloom_status: "Sargassum Detected",
                    source: "Sentinel-2 ML"
                });
            }
        }
    }

    return {
        success: true,
        scene_date: summary.scene_date || null,
        product: summary.product || null,
        detection_count: detections.length,
        detections
    };
}

router.use(authenticate, authorizeOfficerOrAdmin);

router.post("/start", (req, res) => {
    if (child || state.status === "running" || state.status === "stopping") {
        return res.status(409).json({ success: false, message: "A scan is already running.", state });
    }

    const requestedRoi = req.body?.roi;
    if (
        !Array.isArray(requestedRoi) ||
        requestedRoi.length !== 4 ||
        !requestedRoi.every(value => typeof value === "number" && Number.isFinite(value)) ||
        !(requestedRoi[0] >= -180 && requestedRoi[0] < requestedRoi[2] && requestedRoi[2] <= 180) ||
        !(requestedRoi[1] >= -90 && requestedRoi[1] < requestedRoi[3] && requestedRoi[3] <= 90)
    ) {
        return res.status(400).json({
            success: false,
            message: "Select a valid region with west, south, east and north coordinates."
        });
    }

    if (!fs.existsSync(pipeline)) {
        return res.status(500).json({ success: false, message: "Sentinel-2 pipeline script was not found." });
    }

    previousFiles = {
        detections: fileStamp(detectionsFile),
        summary: fileStamp(summaryFile)
    };

    stopRequested = false;
    stopReason = null;
    if (timeoutTimer) clearTimeout(timeoutTimer);
    timeoutTimer = null;

    state = {
        status: "running",
        startedAt: new Date().toISOString(),
        finishedAt: null,
        exitCode: null,
        error: null,
        logs: [],
        resultsAvailable: false,
        roi: {
            west: requestedRoi[0],
            south: requestedRoi[1],
            east: requestedRoi[2],
            north: requestedRoi[3]
        },
        maxRuntimeSeconds: MAX_SCAN_RUNTIME_MS / 1000
    };

    try {
        child = spawn(
            pythonExe,
            ["run", "-n", "sargawatch-ml", "python", "-u", pipeline],
            {
                cwd: pythonFolder,
                shell: false,
                windowsHide: true,
                env: {
                    ...process.env,
                    SARGAWATCH_SCAN_ROI: JSON.stringify(requestedRoi),
                    PYTHONIOENCODING: "utf-8",
                    PYTHONUTF8: "1"
                }
            }
        );

        const scanChild = child;

        scanChild.stdout.on("data", data => logLine(data.toString("utf8")));
        scanChild.stderr.on("data", data => logLine(data.toString("utf8")));

        scanChild.on("error", error => {
            if (timeoutTimer) clearTimeout(timeoutTimer);
            timeoutTimer = null;
            state.status = stopReason === "timed_out" ? "timed_out" :
                stopReason === "stopped" ? "stopped" : "failed";
            state.error = error.message;
            state.finishedAt = new Date().toISOString();
            if (child === scanChild) child = null;
        });

        scanChild.on("close", code => {
            if (timeoutTimer) clearTimeout(timeoutTimer);
            timeoutTimer = null;

            state.exitCode = code;
            state.finishedAt = new Date().toISOString();

            if (stopReason === "timed_out") {
                state.status = "timed_out";
                state.error = "The scan exceeded the five-minute runtime limit.";
            } else if (stopReason === "stopped" || stopRequested) {
                state.status = "stopped";
            } else {
                state.status = code === 0 ? "completed" : "failed";
            }

            if (state.status === "completed") {
                try {
                    readFreshResults();
                    state.resultsAvailable = true;
                } catch (error) {
                    state.status = "failed";
                    state.error = error.message;
                }
            }

            if (child === scanChild) child = null;
        });

        timeoutTimer = setTimeout(() => {
            if (child !== scanChild || !["running", "stopping"].includes(state.status)) return;

            stopReason = "timed_out";
            stopRequested = true;
            state.status = "timed_out";
            state.error = "The scan exceeded the five-minute runtime limit.";
            logLine(state.error);

            const killer = spawn("taskkill", ["/PID", String(scanChild.pid), "/T", "/F"], {
                shell: false,
                windowsHide: true
            });
            killer.on("error", error => logLine(`Timeout termination error: ${error.message}`));
        }, MAX_SCAN_RUNTIME_MS);

        return res.status(202).json({ success: true, message: "Manual Sentinel-2 scan started.", state });
    } catch (error) {
        child = null;
        state.status = "failed";
        state.error = error.message;
        state.finishedAt = new Date().toISOString();
        return res.status(500).json({ success: false, message: error.message, state });
    }
});

router.get("/status", (req, res) => {
    res.json({ success: true, state });
});

router.post("/stop", (req, res) => {
    if (!child || !["running", "stopping"].includes(state.status)) {
        return res.status(409).json({ success: false, message: "No active scan to stop.", state });
    }

    stopRequested = true;
    stopReason = "stopped";
    state.status = "stopping";
    const pid = child.pid;

    const killer = spawn("taskkill", ["/PID", String(pid), "/T", "/F"], {
        shell: false,
        windowsHide: true
    });
    killer.on("error", error => logLine(`Stop request error: ${error.message}`));

    return res.json({ success: true, message: "Scan stop requested.", state });
});

router.get("/results", (req, res) => {
    try {
        return res.json(readFreshResults());
    } catch (error) {
        return res.status(409).json({ success: false, message: error.message });
    }
});

export default router;