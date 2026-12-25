// routes/bloomRoutes.js

import express from "express";
import fs from "fs";
import path from "path";
import csv from "csv-parser";
import { fileURLToPath } from "url";

const router = express.Router();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const csvPath = path.join(__dirname, "..", "python", "processed_data", "step100_real_sentinel2", "S2C_latest_enriched_environmental.csv");

const historicalSentinelCsvPath = path.join(
    __dirname,
    "..",
    "python",
    "processed_data",
    "step100_real_sentinel2",
    "historical_20230517_WA",
    "S2B_20230517_WA_sargassum_detections.csv"
);

// ==========================================================
// CONFIGURATION
// ==========================================================

// Maximum distance allowed for location search
const MAX_SEARCH_DISTANCE_KM = 100;

// ==========================================================
// LOAD PREDICTIONS
// ==========================================================

function loadPredictions() {

    return new Promise((resolve, reject) => {

        const data = [];

        // ------------------------------------------------------
        // Check CSV
        // ------------------------------------------------------

        if (!fs.existsSync(csvPath)) {

            return reject(
                new Error(
                    `Prediction CSV not found: ${csvPath}`
                )
            );
        }

        // ------------------------------------------------------
        // Read CSV
        // ------------------------------------------------------

        fs.createReadStream(csvPath)
            .pipe(csv())

            .on("data", (row) => {

                const latitude =
                    Number(row.latitude);

                const longitude =
                    Number(row.longitude);

                // Ignore invalid coordinates
                if (
                    !Number.isFinite(latitude) ||
                    !Number.isFinite(longitude)
                ) {
                    return;
                }

                const chlorophyll =
                    Number(row.chlorophyll);

                const chlorophyll_normalized =
                    Number(row.chlorophyll_normalized);

                const Kd_490 =
                    Number(row.Kd_490);

                const sst =
                    Number(row.sst);

                const current_speed =
                    Number(row.current_speed);

                const prediction =
                    Number(row.prediction);

                const bloom_probability =
                    Number(row.bloom_probability);

                const bloom_status =
                    row.bloom_status ||
                    "Unknown";

                const risk_level =
                    row.risk_level ||
                    "Unknown";

                data.push({

                    latitude,

                    longitude,

                    chlorophyll:
                        Number.isFinite(chlorophyll)
                            ? chlorophyll
                            : null,

                    chlorophyll_normalized:
                        Number.isFinite(
                            chlorophyll_normalized
                        )
                            ? chlorophyll_normalized
                            : null,

                    Kd_490:
                        Number.isFinite(Kd_490)
                            ? Kd_490
                            : null,

                    sst:
                        Number.isFinite(sst)
                            ? sst
                            : null,

                    current_speed:
                        Number.isFinite(current_speed)
                            ? current_speed
                            : null,

                    prediction:
                        Number.isFinite(prediction)
                            ? prediction
                            : null,

                    bloom_probability:
                        Number.isFinite(
                            bloom_probability
                        )
                            ? bloom_probability
                            : null,

                    bloom_status,

                    risk_level
                });
            })

            .on("end", () => {

                resolve(data);

            })

            .on("error", (error) => {

                reject(error);

            });
    });
}

// ==========================================================
// HAVERSINE DISTANCE
// ==========================================================

function haversineDistance(
    lat1,
    lon1,
    lat2,
    lon2
) {

    const earthRadiusKm = 6371;

    const dLat =
        ((lat2 - lat1) * Math.PI) / 180;

    const dLon =
        ((lon2 - lon1) * Math.PI) / 180;

    const lat1Rad =
        (lat1 * Math.PI) / 180;

    const lat2Rad =
        (lat2 * Math.PI) / 180;

    const a =
        Math.sin(dLat / 2) ** 2 +
        Math.cos(lat1Rad) *
        Math.cos(lat2Rad) *
        Math.sin(dLon / 2) ** 2;

    const c =
        2 *
        Math.atan2(
            Math.sqrt(a),
            Math.sqrt(1 - a)
        );

    return earthRadiusKm * c;
}

// ==========================================================
// GET CSV LAST UPDATED TIME
// ==========================================================

function getLastUpdated() {

    try {

        const stats =
            fs.statSync(csvPath);

        return stats.mtime.toISOString();

    } catch {

        return null;

    }
}

// ==========================================================
// CALCULATE DATASET COVERAGE
// ==========================================================
// IMPORTANT:
// Do NOT use Math.min(...array) or Math.max(...array)
// because a large CSV can cause:
// "Maximum call stack size exceeded"
// ==========================================================

function getCoverage(data) {

    if (!data || data.length === 0) {

        return null;
    }

    let minLatitude = Infinity;
    let maxLatitude = -Infinity;

    let minLongitude = Infinity;
    let maxLongitude = -Infinity;

    for (const point of data) {

        if (
            Number.isFinite(point.latitude)
        ) {

            if (
                point.latitude <
                minLatitude
            ) {

                minLatitude =
                    point.latitude;
            }

            if (
                point.latitude >
                maxLatitude
            ) {

                maxLatitude =
                    point.latitude;
            }
        }

        if (
            Number.isFinite(point.longitude)
        ) {

            if (
                point.longitude <
                minLongitude
            ) {

                minLongitude =
                    point.longitude;
            }

            if (
                point.longitude >
                maxLongitude
            ) {

                maxLongitude =
                    point.longitude;
            }
        }
    }

    return {

        latitude: {

            min:
                minLatitude,

            max:
                maxLatitude
        },

        longitude: {

            min:
                minLongitude,

            max:
                maxLongitude
        }
    };
}

// ==========================================================
// CHECK LOCATION INSIDE COVERAGE
// ==========================================================

function isInsideCoverage(
    latitude,
    longitude,
    coverage
) {

    if (!coverage) {

        return false;
    }

    return (

        latitude >=
            coverage.latitude.min &&

        latitude <=
            coverage.latitude.max &&

        longitude >=
            coverage.longitude.min &&

        longitude <=
            coverage.longitude.max
    );
}

const sentinel2CsvPath = path.join(
    __dirname,
    "..",
    "python",
    "processed_data",
    "step100_real_sentinel2",
    "S2C_latest_full_roi_sargassum_detections.csv"
);

function getSentinel2LastUpdated() {

    if (!fs.existsSync(sentinel2CsvPath)) {
        return null;
    }

    return fs.statSync(
        sentinel2CsvPath
    ).mtime.toISOString();
}

function loadSentinel2Predictions() {

    return new Promise((resolve, reject) => {

        const data = [];

        if (!fs.existsSync(sentinel2CsvPath)) {
            return reject(
                new Error(
                    `Sentinel-2 detection CSV not found: ${sentinel2CsvPath}`
                )
            );
        }

        fs.createReadStream(sentinel2CsvPath)
            .pipe(csv())
            .on("data", (row) => {

                const latitude = Number(row.latitude);
                const longitude = Number(row.longitude);
                const classId = Number(row.class_id);

                if (
                    !Number.isFinite(latitude) ||
                    !Number.isFinite(longitude) ||
                    !Number.isFinite(classId)
                ) {
                    return;
                }

                if (classId !== 2 && classId !== 3) {
                    return;
                }

                data.push({

                    latitude,
                    longitude,
                    class_id: classId,

                    chlorophyll: null,
                    chlorophyll_normalized: null,
                    Kd_490: null,
                    sst: null,
                    current_speed: null,

                    prediction: 1,

                    bloom_probability: null,

                    bloom_status:
                        `Sargassum detected - MARIDA class ${classId}`,

                    risk_level: null,

                    source:
                        "Sentinel-2 + ACOLITE + Step 100"
                });
            })
            .on("end", () => resolve(data))
            .on("error", reject);
    });
}
// ==========================================================
router.get(
    "/sentinel2-detections",
    async (req, res) => {
        try {
            const detections = await loadSentinel2Predictions();

            return res.json({
                success: true,
                source: "Sentinel-2 + ACOLITE + Step 100",
                prediction_status: "available",
                count: detections.length,
                detections
            });
        } catch (error) {
            console.error("Failed to load Sentinel-2 detections:", error);

            return res.status(503).json({
                success: false,
                source: "Sentinel-2 + ACOLITE + Step 100",
                prediction_status: "unavailable",
                message: "Sentinel-2 detection data unavailable"
            });
        }
    }
);

// GET /api/bloom/bloom-map
// ==========================================================

router.get(
    "/bloom-map",
    async (req, res) => {

        try {

            const data =
                await loadPredictions();

            if (!data.length) {

                return res.status(404).json({

                    success: false,

                    message:
                        "No SARGAWATCH prediction data available."
                });
            }

            // Count only records with an explicit binary model prediction.
            // Missing or unknown predictions must not be treated as no-bloom.
            const validPredictionPoints = data.filter(
                point =>
                    point.prediction === 1 ||
                    point.prediction === 0
            );

            const bloomPoints = validPredictionPoints.filter(
                point => point.prediction === 1
            );

            const noBloomPoints = validPredictionPoints.filter(
                point => point.prediction === 0
            );

            const predictionStatus =
                validPredictionPoints.length > 0
                    ? "available"
                    : "unavailable";
const coverage =
                getCoverage(data);

            console.log(
                `Valid prediction points: ${validPredictionPoints.length}`
            );

            console.log(
                `Bloom points: ${bloomPoints.length}`
            );

            console.log(
                `No-bloom points: ${noBloomPoints.length}`
            );

            return res.json({

                success: true,

                source:
                    "sargawatch_predictions.csv",

                last_updated:
                    getLastUpdated(),

                // total_points counts valid binary predictions only.
                total_points:
                    validPredictionPoints.length,

                // Keep the full input-record count separately for transparency.
                total_records:
                    data.length,

                prediction_status:
                    predictionStatus,

                // Null means unavailable, not zero.
                total_bloom_points:
                    predictionStatus === "available"
                        ? bloomPoints.length
                        : null,

                total_no_bloom_points:
                    predictionStatus === "available"
                        ? noBloomPoints.length
                        : null,

                coverage,

                data
            });

        } catch (error) {

            console.error(
                "Bloom map error:",
                error.message
            );

            return res.status(500).json({

                success: false,

                message:
                    "Failed to load SARGAWATCH predictions",

                error:
                    error.message
            });
        }
    }
);

// ==========================================================
// GET /api/bloom/search
// ==========================================================
//
// Example:
//
// /api/bloom/search?latitude=-3.45&longitude=53.80
//
// ==========================================================

router.get(
    "/search-location",
    async (req, res) => {

        try {

            const query =
                String(req.query.query || "").trim();

            if (!query) {
                return res.status(400).json({
                    success: false,
                    message: "A location name is required."
                });
            }

            if (query.length > 200) {
                return res.status(400).json({
                    success: false,
                    message: "Location search is too long."
                });
            }

            const normalizedQuery =
                query.toLowerCase();

            const locationQueries = [
                query,
                query
                    .replace(/\b(beach|sea beach|coast|coastal)\b/gi, "")
                    .replace(/\s+/g, " ")
                    .trim()
            ].filter(
                (value, index, array) =>
                    value &&
                    array.indexOf(value) === index
            );

            let results = [];

            for (const locationQuery of locationQueries) {

                const url =
                    "https://nominatim.openstreetmap.org/search?" +
                    new URLSearchParams({
                        format: "jsonv2",
                        q: locationQuery,
                        limit: "10",
                        addressdetails: "1"
                    }).toString();

                const response = await fetch(
                    url,
                    {
                        headers: {
                            "User-Agent":
                                "SargaWatch/1.0"
                        }
                    }
                );

                if (!response.ok) {
                    continue;
                }

                const locationResults =
                    await response.json();

                if (!Array.isArray(locationResults)) {
                    continue;
                }

                const validResults =
                    locationResults.filter((item) => {

                        const lat =
                            Number(item.lat);

                        const lon =
                            Number(item.lon);

                        if (
                            !Number.isFinite(lat) ||
                            !Number.isFinite(lon) ||
                            lat < -90 ||
                            lat > 90 ||
                            lon < -180 ||
                            lon > 180
                        ) {
                            return false;
                        }

                        const display =
                            String(
                                item.display_name || ""
                            ).toLowerCase();

                        const address =
                            item.address || {};

                        const country =
                            String(
                                address.country_code || ""
                            ).toLowerCase();

                        if (
                            normalizedQuery.includes("india") &&
                            country !== "in"
                        ) {
                            return false;
                        }

                        const type =
                            String(
                                item.type || ""
                            ).toLowerCase();

                        const category =
                            String(
                                item.category || ""
                            ).toLowerCase();

                        const relevantTypes = [
                            "city",
                            "town",
                            "village",
                            "municipality",
                            "suburb",
                            "beach",
                            "coastline",
                            "bay",
                            "harbour",
                            "island",
                            "place",
                            "administrative"
                        ];

                        const isRelevantType =
                            relevantTypes.includes(type) ||
                            relevantTypes.includes(category);

                        const queryWords =
                            normalizedQuery
                                .split(/[\s,]+/)
                                .filter(
                                    (word) =>
                                        word.length >= 3 &&
                                        ![
                                            "the",
                                            "beach",
                                            "sea",
                                            "coast",
                                            "coastal",
                                            "india"
                                        ].includes(word)
                                );

                        const matchesQuery =
                            queryWords.length === 0 ||
                            queryWords.some(
                                (word) =>
                                    display.includes(word)
                            );

                        return (
                            isRelevantType &&
                            matchesQuery
                        );
                    });

                if (validResults.length > 0) {
                    results = validResults
                        .sort((a, b) => Number(b.importance || 0) - Number(a.importance || 0))
                        .slice(0, 5);
                }
            }

            if (results.length === 0) {
                return res.status(404).json({
                    success: false,
                    message:
                        "Location could not be found."
                });
            }

            return res.json({
                success: true,
                query,
                locations: results.map((item) => ({
                    latitude: Number(item.lat),
                    longitude: Number(item.lon),
                    display_name: item.display_name || query
                })),
            });

        } catch (error) {

            console.error(
                "SEARCH LOCATION ERROR:",
                error
            );

            return res.status(500).json({
                success: false,
                message:
                    "Failed to search for the location.",
                error: error.message
            });
        }
    }
);
router.get(
    "/search",
    async (req, res) => {

        try {

            // --------------------------------------------------
            // READ COORDINATES
            // --------------------------------------------------

            const latitude =
                Number(req.query.latitude);

            const longitude =
                Number(req.query.longitude);

            // --------------------------------------------------
            // VALIDATE
            // --------------------------------------------------

            if (
                !Number.isFinite(latitude) ||
                !Number.isFinite(longitude)
            ) {

                return res.status(400).json({

                    success: false,

                    message:
                        "Valid latitude and longitude are required."
                });
            }

            if (
                latitude < -90 ||
                latitude > 90
            ) {

                return res.status(400).json({

                    success: false,

                    message:
                        "Latitude must be between -90 and 90."
                });
            }

            if (
                longitude < -180 ||
                longitude > 180
            ) {

                return res.status(400).json({

                    success: false,

                    message:
                        "Longitude must be between -180 and 180."
                });
            }

            // --------------------------------------------------
            // LOAD DATA
            // --------------------------------------------------

            const data =
                await loadPredictions();

            if (!data.length) {

                return res.status(404).json({

                    success: false,

                    message:
                        "No SARGAWATCH prediction data available."
                });
            }

            // --------------------------------------------------
            // COVERAGE
            // --------------------------------------------------

            const coverage =
                getCoverage(data);

            // --------------------------------------------------
            // FIND NEAREST POINT
            // --------------------------------------------------

            let nearestPoint = null;

            let nearestDistance =
                Infinity;

            for (const point of data) {

                const distance =
                    haversineDistance(
                        latitude,
                        longitude,
                        point.latitude,
                        point.longitude
                    );

                if (
                    distance <
                    nearestDistance
                ) {

                    nearestDistance =
                        distance;

                    nearestPoint =
                        point;
                }
            }

            if (!nearestPoint) {

                return res.status(404).json({

                    success: false,

                    message:
                        "No SARGAWATCH prediction point found."
                });
            }

            // --------------------------------------------------
            // CHECK COVERAGE
            // --------------------------------------------------

            const insideCoverage =
                isInsideCoverage(
                    latitude,
                    longitude,
                    coverage
                );
            // Location advisory based on actual Sentinel-2 detections.
            const riskRadiusKm = 50;
            const detectionsWithinRadius = insideCoverage
                ? data.filter((point) =>
                    haversineDistance(
                        latitude,
                        longitude,
                        point.latitude,
                        point.longitude
                    ) <= riskRadiusKm
                ).length
                : null;

            const locationRisk = !insideCoverage
                ? "Unknown"
                : detectionsWithinRadius === 0
                    ? "Low"
                    : detectionsWithinRadius <= 20
                        ? "Medium"
                        : "High";

            const locationStatus = !insideCoverage
                ? "Outside detected-data coverage"
                : detectionsWithinRadius === 0
                    ? "No detections within 50 km"
                    : "Sentinel-2 detections found within 50 km";

            // --------------------------------------------------
            // DISTANCE CHECK
            // --------------------------------------------------

            if (
                nearestDistance >
                MAX_SEARCH_DISTANCE_KM
            ) {

                console.log(
                    "SARGAWATCH SEARCH OUTSIDE COVERAGE"
                );

                console.log(
                    `Requested: ${latitude}, ${longitude}`
                );

                console.log(
                    `Nearest: ${nearestPoint.latitude}, ${nearestPoint.longitude}`
                );

                console.log(
                    `Distance: ${nearestDistance.toFixed(3)} km`
                );

                return res.status(404).json({

                    success: false,

                    message:
                        "SARGAWATCH prediction is not available for this location.",

                    searched_location: {

                        latitude,

                        longitude
                    },

                    coverage,

                    nearest_prediction: {

                        latitude:
                            nearestPoint.latitude,

                        longitude:
                            nearestPoint.longitude,

                        distance_km:
                            Number(
                                nearestDistance.toFixed(3)
                            )
                    },

                    max_search_distance_km:
                        MAX_SEARCH_DISTANCE_KM,

                    data_source: {

                        file:
                            "sargawatch_predictions.csv",

                        last_updated:
                            getLastUpdated()
                    }
                });
            }

            // --------------------------------------------------
            // LOG SUCCESS
            // --------------------------------------------------

            console.log(
                "SARGAWATCH LOCATION SEARCH"
            );

            console.log(
                `Requested: ${latitude}, ${longitude}`
            );

            console.log(
                `Nearest: ${nearestPoint.latitude}, ${nearestPoint.longitude}`
            );

            console.log(
                `Distance: ${nearestDistance.toFixed(3)} km`
            );

            // --------------------------------------------------
            // RESPONSE
            // --------------------------------------------------

            return res.json({

                success: true,

                searched_location: {

                    latitude,

                    longitude
                },

                nearest_prediction: {

                    latitude:
                        nearestPoint.latitude,

                    longitude:
                        nearestPoint.longitude,

                    distance_km:
                        Number(
                            nearestDistance.toFixed(3)
                        )
                },

                coverage: {

                    latitude:
                        coverage.latitude,

                    longitude:
                        coverage.longitude,

                    inside:
                        insideCoverage
                },

                bloom: {

                    prediction:
                        nearestPoint.prediction,

                    status: locationStatus,
                    probability: nearestPoint.bloom_probability,
                    risk: locationRisk,
                    risk_source: insideCoverage ? "sentinel2_detection_count" : "unavailable",
                    detections_within_50km: detectionsWithinRadius,
                    risk_radius_km: riskRadiusKm
                },

                ocean_data: {

                    chlorophyll:
                        nearestPoint.chlorophyll,

                    chlorophyll_normalized:
                        nearestPoint.chlorophyll_normalized,

                    Kd_490:
                        nearestPoint.Kd_490,

                    sst:
                        nearestPoint.sst,

                    current_speed:
                        nearestPoint.current_speed
                },

                data_source: {

                    file:
                        "sargawatch_predictions.csv",

                    last_updated:
                        getLastUpdated(),

                    coverage
                }
            });

        } catch (error) {

            console.error(
                "Bloom search error:",
                error.message
            );

            return res.status(500).json({

                success: false,

                message:
                    "Failed to search SARGAWATCH prediction",

                error:
                    error.message
            });
        }
    }
);

// ==========================================================
// GET /api/bloom/status/sentinel2
// ==========================================================

router.get(
    "/status/sentinel2",
    async (req, res) => {

        try {

            const exists =
                fs.existsSync(sentinel2CsvPath);

            if (!exists) {

                return res.status(404).json({

                    success: false,

                    service:
                        "Sentinel-2",

                    status:
                        "Unavailable",

                    file_exists:
                        false,

                    last_updated:
                        null,

                    message:
                        "Sentinel-2 detection CSV not found"
                });
            }

            return res.json({

                success: true,

                service:
                    "Sentinel-2",

                status:
                    "Connected",

                file_exists:
                    true,

                last_updated:
                    getSentinel2LastUpdated(),

                source:
                    "Sentinel-2 + ACOLITE + Step 100"
            });

        } catch (error) {

            console.error(
                "Sentinel-2 status error:",
                error.message
            );

            return res.status(500).json({

                success: false,

                service:
                    "Sentinel-2",

                status:
                    "Error",

                message:
                    "Failed to check Sentinel-2 status",

                error:
                    error.message
            });
        }
    }
);
// ==========================================================
// GET /api/bloom/status
// ==========================================================

router.get(
    "/status",
    async (req, res) => {

        try {

            console.log(
                "Loading SARGAWATCH prediction data..."
            );

            const data =
                await loadPredictions();

            if (!data.length) {

                return res.status(404).json({

                    success: false,

                    message:
                        "No SARGAWATCH prediction data available."
                });
            }

            // --------------------------------------------------
            // BLOOM COUNTS
            // --------------------------------------------------

            let bloomPoints = 0;
            let noBloomPoints = 0;

            let highRisk = 0;
            let mediumRisk = 0;
            let lowRisk = 0;

            for (const point of data) {

                if (point.prediction === 1) {

                    bloomPoints++;

                } else if (
                    point.prediction === 0
                ) {

                    noBloomPoints++;
                }

                const risk =
                    String(
                        point.risk_level
                    ).trim().toLowerCase();

                if (risk === "high") {

                    highRisk++;

                } else if (risk === "medium") {

                    mediumRisk++;

                } else if (risk === "low") {

                    lowRisk++;
                }
            }

            // --------------------------------------------------
            // PERCENTAGES
            // --------------------------------------------------

            const totalPoints =
                data.length;

            const bloomPercentage =
                Number(
                    (
                        bloomPoints /
                        totalPoints *
                        100
                    ).toFixed(2)
                );

            const highRiskPercentage =
                Number(
                    (
                        highRisk /
                        totalPoints *
                        100
                    ).toFixed(2)
                );

            const mediumRiskPercentage =
                Number(
                    (
                        mediumRisk /
                        totalPoints *
                        100
                    ).toFixed(2)
                );

            const lowRiskPercentage =
                Number(
                    (
                        lowRisk /
                        totalPoints *
                        100
                    ).toFixed(2)
                );

            // --------------------------------------------------
            // COVERAGE
            // --------------------------------------------------

            const coverage =
                getCoverage(data);

            // --------------------------------------------------
            // RESPONSE
            // --------------------------------------------------

            console.log(
                `Bloom status loaded successfully: ${totalPoints} points`
            );

            return res.json({

                success: true,

                source:
                    "sargawatch_predictions.csv",

                last_updated:
                    getLastUpdated(),

                total_points:
                    totalPoints,

                bloom_points:
                    bloomPoints,

                no_bloom_points:
                    noBloomPoints,

                bloom_percentage:
                    bloomPercentage,

                risk: {

                    low:
                        lowRisk,

                    medium:
                        mediumRisk,

                    high:
                        highRisk
                },

                risk_percentage: {

                    low:
                        lowRiskPercentage,

                    medium:
                        mediumRiskPercentage,

                    high:
                        highRiskPercentage
                },

                coverage
            });

        } catch (error) {

            console.error(
                "Bloom status error:",
                error.message
            );

            return res.status(500).json({

                success: false,

                message:
                    "Failed to load bloom status",

                error:
                    error.message
            });
        }
    }
);

// ==========================================================
// GET /api/bloom/data-info
// ==========================================================

router.get(
    "/data-info",
    async (req, res) => {

        try {

            const data =
                await loadPredictions();

            const lastUpdated =
                getLastUpdated();

            const coverage =
                getCoverage(data);

            return res.json({

                success: true,

                dataset:
                    "SARGAWATCH ML Predictions",

                file:
                    "sargawatch_predictions.csv",

                location:
                    csvPath,

                total_rows:
                    data.length,

                last_updated:
                    lastUpdated,

                coverage,

                automatic_pipeline:
                    true,

                pipeline:
                    "python/auto_update_pipeline.py",

                model:
                    "Random Forest",

                features: [

                    "latitude",
                    "longitude",
                    "chlorophyll",
                    "chlorophyll_normalized",
                    "Kd_490",
                    "sst",
                    "current_speed"
                ],

                message:
                    "This API reads the latest prediction CSV generated by the automatic SARGAWATCH pipeline."
            });

        } catch (error) {

            console.error(
                "Data info error:",
                error.message
            );

            return res.status(500).json({

                success: false,

                message:
                    "Prediction dataset unavailable",

                error:
                    error.message
            });
        }
    }
);


// ==========================================================
// Download actual Sargawatch satellite and detection datasets.
const officerDownloadFiles = {
    raw: {
        file: path.join(__dirname, "..", "python", "processed_data",
            "step100_real_sentinel2",
            "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"),
        name: "S2C_2026-09-19_T49MGQ_real_256x256_11band.tif"
    },
    processed: {
        file: path.join(__dirname, "..", "python", "processed_data",
            "step100_real_sentinel2",
            "S2C_latest_enriched_environmental.csv"),
        name: "S2C_latest_enriched_environmental.csv"
    },
    csv: {
        file: path.join(__dirname, "..", "python", "processed_data",
            "step100_real_sentinel2",
            "S2C_latest_full_roi_sargassum_detections.csv"),
        name: "S2C_latest_full_roi_sargassum_detections.csv"
    }
};

router.get("/download/:dataset", (req, res) => {
    const dataset = officerDownloadFiles[req.params.dataset];

    if (!dataset) {
        return res.status(404).json({ message: "Unknown dataset." });
    }

    if (!fs.existsSync(dataset.file)) {
        return res.status(404).json({ message: "Dataset file is unavailable." });
    }

    return res.download(dataset.file, dataset.name, (error) => {
        if (error) {
            console.error("Dataset download failed:", error);
            if (!res.headersSent) {
                res.status(500).json({ message: "Dataset download failed." });
            }
        }
    });
});
// HISTORICAL SENTINEL-2 DETECTIONS API
// ==========================================================

router.get("/historical-detections", async (req, res) => {
    const datasets = [
        {
            date: "2023-05-17",
            bloom_area_km2: null,
            file: historicalSentinelCsvPath
        },
        {
            date: "2026-09-19",
            bloom_area_km2: 0,
            file: path.join(
                __dirname,
                "..",
                "python",
                "processed_data",
                "step100_real_sentinel2",
                "S2C_2026-09-19_T49MGQ_full_roi_sargassum_detections.csv"
            )
        },
        {
            date: "2026-10-23",
            bloom_area_km2: null,
            file: path.join(
                __dirname,
                "..",
                "python",
                "processed_data",
                "step100_real_sentinel2",
                "S2C_latest_full_roi_sargassum_detections.csv"
            )
        }
    ];

    try {
        const detections = [];
        const summary = [];

        for (const dataset of datasets) {
            let count = 0;

            if (fs.existsSync(dataset.file)) {
                await new Promise((resolve, reject) => {
                    fs.createReadStream(dataset.file)
                        .pipe(csv())
                        .on("data", (row) => {
                            const latitude = Number(row.latitude);
                            const longitude = Number(row.longitude);

                            if (
                                Number.isFinite(latitude) &&
                                Number.isFinite(longitude)
                            ) {
                                count += 1;

                                detections.push({
                                    latitude,
                                    longitude,
                                    class_id: row.class_id,
                                    bloom_status: "Sargassum Detected",
                                    source: "Sentinel-2 ML",
                                    detection_date: dataset.date
                                });
                            }
                        })
                        .on("end", resolve)
                        .on("error", reject);
                });
            }

                        summary.push({
                detection_date: dataset.date,
                detection_count: count,
                bloom_area_km2: fs.existsSync(dataset.file) ? (dataset.date === "2026-10-23" ? Number((count * 0.0001).toFixed(6)) : dataset.bloom_area_km2) : null,
                area_unit: "km2",
                area_method: "estimated_detected_pixel_area",
                data_status: fs.existsSync(dataset.file)
                    ? "available"
                    : "missing"
            });
        }

        return res.json({
            success: true,
            source: "Sentinel-2 ML",
            summary,
            detections
        });
    } catch (error) {
        return res.status(500).json({
            success: false,
            message: "Failed to load historical Sentinel-2 detections",
            error: error.message
        });
    }
});
// ==========================================================
// EXPORT ROUTER
// ==========================================================

export default router;





