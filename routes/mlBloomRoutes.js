import express from "express";
import fs from "fs";
import path from "path";

const router = express.Router();

router.get("/indian-ocean-map", (req, res) => {
    try {
        const step100Dir =
            process.cwd() +
            "\\python\\processed_data\\step100_real_sentinel2";

        const csvPath =
            step100Dir +
            "\\S2C_latest_full_roi_sargassum_detections.csv";

        const chlorophyllPath =
            step100Dir +
            "\\S2C_latest_sargassum_chlorophyll_matched.csv";

        if (!fs.existsSync(csvPath)) {
            return res.status(404).json({
                success: false,
                message: "Sentinel-2 matched chlorophyll file not found",
                file: csvPath
            });
        }

        const summaryPath =
            process.cwd() +
            "\\python\\processed_data\\step100_real_sentinel2\\S2C_latest_full_roi_sargassum_summary.json";

        let summary = null;

        if (fs.existsSync(summaryPath)) {
            summary = JSON.parse(
                fs.readFileSync(summaryPath, "utf8")
            );
        }

        const text = fs.readFileSync(csvPath, "utf8").trim();
        const chlorophyllText = fs.existsSync(chlorophyllPath)
            ? fs.readFileSync(chlorophyllPath, "utf8").trim()
            : "";
        const lines = text ? text.split(/\r?\n/) : [];

        const chlorophyllByPixel = new Map();
        const chlorophyllLines = chlorophyllText
            ? chlorophyllText.split(/\r?\n/)
            : [];

        if (chlorophyllLines.length > 1) {
            const chlorophyllHeaders = chlorophyllLines[0].split(",");
            const chlorophyllIndex = {};
            chlorophyllHeaders.forEach((header, index) => {
                chlorophyllIndex[header.trim()] = index;
            });

            for (const line of chlorophyllLines.slice(1)) {
                if (!line.trim()) continue;
                const parts = line.split(",");
                const row = Number(parts[chlorophyllIndex.row]);
                const col = Number(parts[chlorophyllIndex.col]);
                const value = Number(parts[chlorophyllIndex.chlorophyll]);

                if (
                    Number.isFinite(row) &&
                    Number.isFinite(col) &&
                    Number.isFinite(value)
                ) {
                    chlorophyllByPixel.set(`${row},${col}`, {
                        chlorophyll: value,
                        latitude: Number(parts[chlorophyllIndex.chlorophyll_latitude]),
                        longitude: Number(parts[chlorophyllIndex.chlorophyll_longitude]),
                        distance: Number(parts[chlorophyllIndex.chlorophyll_distance_degrees])
                    });
                }
            }
        }

        const detections = [];

        if (lines.length > 1) {
            const headers = lines[0].split(",");

            const columnIndex = {};
            headers.forEach((header, index) => {
                columnIndex[header.trim()] = index;
            });

            for (const line of lines.slice(1)) {
                if (!line.trim()) continue;

                const parts = line.split(",");

                const row = Number(parts[columnIndex.row]);
                const col = Number(parts[columnIndex.col]);
                const latitude = Number(parts[columnIndex.latitude]);
                const longitude = Number(parts[columnIndex.longitude]);
                const class_id = Number(parts[columnIndex.class_id]);

                const matchedChlorophyll = chlorophyllByPixel.get(`${row},${col}`);
                const chlorophyll = matchedChlorophyll?.chlorophyll ?? null;
                const chlorophyll_latitude = matchedChlorophyll?.latitude;
                const chlorophyll_longitude = matchedChlorophyll?.longitude;
                const chlorophyll_distance_degrees = matchedChlorophyll?.distance;

                if (
                    Number.isFinite(row) &&
                    Number.isFinite(col) &&
                    Number.isFinite(latitude) &&
                    Number.isFinite(longitude) &&
                    Number.isFinite(class_id)
                ) {
                    detections.push({
                        row,
                        col,
                        latitude,
                        longitude,
                        class_id,
                        prediction: 1,
                        bloom: 1,
                        is_bloom: true,
                        bloom_status: "Sargassum Detected",
                        source: "Sentinel-2 ML",
                        chlorophyll: Number.isFinite(chlorophyll)
                            ? chlorophyll
                            : null,
                        chlorophyll_latitude:
                            Number.isFinite(chlorophyll_latitude)
                                ? chlorophyll_latitude
                                : null,
                        chlorophyll_longitude:
                            Number.isFinite(chlorophyll_longitude)
                                ? chlorophyll_longitude
                                : null,
                        chlorophyll_distance_degrees:
                            Number.isFinite(
                                chlorophyll_distance_degrees
                            )
                                ? chlorophyll_distance_degrees
                                : null
                    });
                }
            }
        }

        const chlorophyllValues = detections
            .map((item) => item.chlorophyll)
            .filter((value) => Number.isFinite(value));

        const chlorophyllMinimum =
            chlorophyllValues.length > 0
                ? Math.min(...chlorophyllValues)
                : null;

        const chlorophyllMaximum =
            chlorophyllValues.length > 0
                ? Math.max(...chlorophyllValues)
                : null;

        const chlorophyllMean =
            chlorophyllValues.length > 0
                ? chlorophyllValues.reduce(
                      (sum, value) => sum + value,
                      0
                  ) / chlorophyllValues.length
                : null;

        return res.json({
            success: true,
            source: "Sentinel-2 ML + real chlorophyll",
            product: summary?.product ?? null,
            scene_date: summary?.scene_date ?? null,
            roi: summary?.roi ?? null,
            roi_shape: summary?.roi_shape ?? null,
            processed_complete_patches:
                summary?.processed_complete_patches ?? 0,
            patches_with_sargassum:
                summary?.patches_with_sargassum ?? 0,
            sargassum_pixels:
                summary?.sargassum_pixels ?? detections.length,
            detection_count: detections.length,
            chlorophyll_count: chlorophyllValues.length,
            chlorophyll_range: {
                min: chlorophyllMinimum,
                max: chlorophyllMaximum,
                mean: chlorophyllMean
            },
            detections
        });
    } catch (error) {
        console.error(
            "Sentinel-2 ML + chlorophyll map route error:",
            error
        );

        return res.status(500).json({
            success: false,
            message:
                "Failed to load Sentinel-2 ML detections and chlorophyll",
            error: error.message
        });
    }
});
router.get("/performance", async (req, res) => {
    const projectRoot = process.cwd();
    const pythonDir = path.join(projectRoot, "python");
    const step98Dir = path.join(
        pythonDir,
        "processed_data",
        "step98_marida_sargassum_retraining"
    );
    const step100Dir = path.join(
        pythonDir,
        "processed_data",
        "step100_real_sentinel2"
    );

    const readJson = (filePath) => {
        try {
            if (!fs.existsSync(filePath)) {
                return { status: "MISSING", data: null };
            }
            return {
                status: "AVAILABLE",
                data: JSON.parse(fs.readFileSync(filePath, "utf8"))
            };
        } catch (error) {
            return { status: "INVALID", data: null, error: error.message };
        }
    };

    const validation = readJson(path.join(
        step98Dir,
        "step98_validation_metrics.json"
    ));
    const audit = readJson(path.join(
        step98Dir,
        "step98_training_audit.json"
    ));
    const inference = readJson(path.join(
        step100Dir,
        "S2C_latest_full_roi_sargassum_summary.json"
    ));

    let runtime;
    try {
        const response = await fetch(
            `${process.env.FASTAPI_URL || "http://127.0.0.1:8000"}/api/ml/health`
        );
        runtime = {
            status: response.ok ? "AVAILABLE" : "NOT_READY",
            http_status: response.status,
            data: await response.json()
        };
    } catch (error) {
        runtime = {
            status: "UNAVAILABLE",
            error: error.message,
            data: null
        };
    }

    const validationData = validation?.data;
    const totalValidationPixels = Number(validationData?.validation_pixels);
    const truePositive = Number(validationData?.true_positive);
    const falsePositive = Number(validationData?.false_positive);
    const falseNegative = Number(validationData?.false_negative);

    if (
        Number.isFinite(totalValidationPixels) &&
        totalValidationPixels > 0 &&
        Number.isFinite(truePositive) &&
        Number.isFinite(falsePositive) &&
        Number.isFinite(falseNegative) &&
        truePositive >= 0 &&
        falsePositive >= 0 &&
        falseNegative >= 0 &&
        truePositive + falsePositive + falseNegative <= totalValidationPixels
    ) {
        const trueNegative = totalValidationPixels - truePositive - falsePositive - falseNegative;
        validation.data.binary_accuracy = (truePositive + trueNegative) / totalValidationPixels;
    } else if (validation?.data) {
        validation.data.binary_accuracy = null;
    }

    return res.json({
        success: true,
        validation,
        training_audit: audit,
        runtime,
        latest_inference: inference,
        scope: {
            validation_metrics_are_validation_only: true,
            test_metrics_included: false,
            training_triggered: false,
            inference_triggered: false
        }
    });
});
export default router;








