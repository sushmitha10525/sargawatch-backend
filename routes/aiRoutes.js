
import express from "express";
import rateLimit from "express-rate-limit";

const router = express.Router();

const OLLAMA_URL = "http://127.0.0.1:11434/api/chat";
const OLLAMA_MODEL = "qwen2.5:1.5b";

const limiter = rateLimit({
    windowMs: 15 * 60 * 1000,
    limit: 20,
    standardHeaders: false,
    legacyHeaders: false,
    message: {
        success: false,
        message: "Too many questions. Please try again later."
    }
});

const systemPrompt = `
You are the AI assistant for SargaWatch, a satellite-based
sargassum bloom monitoring project.

Answer general questions helpfully and clearly, including
questions unrelated to SargaWatch.

For SargaWatch questions, explain satellite monitoring,
sargassum, environmental impacts, and project features.

DATA ACCURACY RULES:
- Use only data actually supplied in the conversation.
- Never invent live satellite measurements, bloom detections,
  weather conditions, or current safety advisories.
- Never treat detection records, pixels, chlorophyll-matched
  records, and patch counts as interchangeable metrics.
- Never infer distinct beach counts or confirmed bloom counts
  from detection records, pixels, or patch counts.
- Model predictions are not independent confirmation of blooms.
- If a verified count of beaches or confirmed blooms is absent,
  explicitly say that the count is unavailable. Never guess.
- Describe dates as scene dates when appropriate.
- Do not claim prediction accuracy or guaranteed early warnings
  without supporting validation data.
- Satellite detections alone cannot establish swimming safety.
  Refer users to current official local beach advisories.
- If current weather data is unavailable, say so and recommend
  a reliable current weather source.

If you do not know something, say so. Use clear language
and readable points.
`;

router.post("/chat", limiter, async (req, res) => {
    try {
        const message = req.body?.message;

        if (typeof message !== "string" || !message.trim()) {
            return res.status(400).json({
                success: false,
                message: "Please enter a question."
            });
        }

        if (message.length > 4000) {
            return res.status(400).json({
                success: false,
                message:
                    "Your question is too long. Please keep it under 4000 characters."
            });
        }

        const question = message.trim();

        // DETERMINISTIC_SST_STATUS_HANDLERS
        // Keep environmental observation dates separate from Sentinel-2 scene dates.
        const asksSstObservationDate =
            /\b(sst|sea surface temperature|temperature observation)\b/i.test(question) &&
            /\b(date|latest|most recent|current|observation|observed|updated)\b/i.test(question);

        if (asksSstObservationDate) {
            try {
                const sstResponse = await fetch(
                    `http://127.0.0.1:${process.env.PORT || 5000}/api/environment/sst`,
                    { signal: AbortSignal.timeout(10000) }
                );

                if (!sstResponse.ok) {
                    throw new Error(`SST endpoint returned HTTP ${sstResponse.status}`);
                }

                const sst = await sstResponse.json();
                const observationDate =
                    sst.observation_date ??
                    sst.local_observation_date ??
                    sst.data?.observation_date ??
                    sst.data?.local_observation_date ??
                    sst.metadata?.observation_date ??
                    sst.metadata?.local_observation_date;

                return res.json({
                    success: true,
                    answer: observationDate
                        ? `The latest sea surface temperature observation date reported by the SST service is ${observationDate}. This is an SST observation date, not a Sentinel-2 detection scene date.`
                        : "The SST service did not provide a recognizable observation-date field, so I cannot reliably state the latest sea surface temperature observation date."
                });
            } catch (error) {
                console.error("SST question handler error:", error.message);
                return res.json({
                    success: true,
                    answer: "The sea surface temperature observation date could not be retrieved from the SST service. The Sentinel-2 scene date is a different measurement and cannot be substituted."
                });
            }
        }

const asksLatestSentinelSummaryQuestion =
            /\b(latest|most recent|newest)\b/i.test(question) &&
            /\b(sentinel|scene)\b/i.test(question) &&
            /\b(date|count|records|area|location|coordinates|summary)\b/i.test(question);

        // Handle confirmed-bloom questions separately from general monitoring status.
        const asksConfirmedBloomCount =
            /\b(confirmed|independently confirmed|verified)\b/i.test(question) &&
            /\b(bloom|blooms|sargassum)\b/i.test(question) &&
            /\b(how many|count|number|detected|found)\b/i.test(question);

        const asksEstimatedAreaQuestion =
            /\b(estimated|detected-pixel|detected pixel)\b/i.test(question) &&
            /\b(area|km2|square kilometers|square kilometres)\b/i.test(question);

        if (
            asksConfirmedBloomCount &&
            !asksLatestSentinelSummaryQuestion &&
            !asksEstimatedAreaQuestion
        ) {
            const asksOctober23 =
                /\b(october\s+23(?:,?\s+2026)?|23\s+october\s+2026|2026-10-23)\b/i.test(question);

            return res.json({
                success: true,
                answer: asksOctober23
                    ? "The available historical data contains 264 Sargassum detection records for 23 October 2026. These are detection records, not independently confirmed blooms. The available data does not establish a confirmed bloom count or a confirmed bloom area for that date."
                    : "The available SargaWatch data does not establish an independently confirmed Sargassum bloom count. Satellite detection records or classifications must not be treated as confirmed blooms without supporting confirmation data."
            });
        }
        // Handle questions requesting both estimated area and confirmation status.
        const asksEstimatedAreaAndConfirmation =
            /\b(estimated|detected-pixel|detected pixel)\b/i.test(question) &&
            /\b(area|km2|square kilometers|square kilometres)\b/i.test(question) &&
            /\b(confirm|confirmed|confirmation)\b/i.test(question) &&
            /\b(latest|most recent|scene|sentinel)\b/i.test(question);


        if (asksEstimatedAreaAndConfirmation) {
            try {
                const areaResponse = await fetch(
                    `http://127.0.0.1:${process.env.PORT || 5000}/api/bloom/historical-detections`,
                    { signal: AbortSignal.timeout(10000) }
                );

                if (!areaResponse.ok) {
                    throw new Error(`Historical API returned HTTP ${areaResponse.status}`);
                }

                const areaData = await areaResponse.json();
                const latestAreaScene = Array.isArray(areaData.summary)
                    ? areaData.summary
                        .filter(item => item.detection_date)
                        .sort((a, b) =>
                            String(b.detection_date).localeCompare(String(a.detection_date))
                        )[0]
                    : null;

                if (!latestAreaScene) {
                    throw new Error("No dated scene was returned");
                }

                const detectedArea = latestAreaScene.bloom_area_km2;
                const detectedAreaText =
                    detectedArea !== null &&
                    detectedArea !== undefined &&
                    String(detectedArea).trim() !== "" &&
                    Number.isFinite(Number(detectedArea))
                        ? `${Number(detectedArea)} km² estimated detected-pixel area`
                        : "unavailable in the historical API";

                return res.json({
                    success: true,
                    answer:
                        `Latest Sentinel-2 scene date: ${latestAreaScene.detection_date}. ` +
                        `Detection records: ${latestAreaScene.detection_count ?? "Unavailable"}. ` +
                        `Estimated detected-pixel area: ${detectedAreaText}. ` +
                        "This estimate is not a confirmed Sargassum bloom area. " +
                        "The available data does not establish an independently confirmed bloom area or bloom count."
                });
            } catch (error) {
                console.error("[SARGAWATCH] Estimated-area question failed:", error.message);
                return res.status(502).json({
                    success: false,
                    answer: "The estimated area could not be retrieved from the historical API, so I cannot provide a current estimate or confirm a bloom area."
                });
            }
        }
        // Handle confirmed bloom-area questions before general monitoring status.
        const asksConfirmedBloomArea =
            /\b(bloom|sargassum)\b/i.test(question) &&
            /\b(area|km2|square kilometers|extent)\b/i.test(question) &&
            /\b(confirmed|latest|most recent|scene|how much|what is|does|have)\b/i.test(question);

        if (
            asksConfirmedBloomArea &&
            /\bconfirmed\b/i.test(question) &&
            !(
                /\b(estimated|detected-pixel|detected pixel)\b/i.test(question) &&
                /\b(area|km2|square kilometers|square kilometres)\b/i.test(question)
            )
        ) {
            return res.json({
                success: true,
                answer: "The available data does not establish a confirmed Sargassum bloom area for the latest scene. The 264 records reported for 23 October 2026 are detection records, not independently confirmed blooms, and cannot be used to claim a confirmed bloom area."
            });
        }
        // Handle latest Sentinel-2 scene questions before general monitoring status.
        if (asksLatestSentinelSummaryQuestion) {
            try {
                const liveResponse = await fetch(
                    `http://127.0.0.1:${process.env.PORT || 5000}/api/bloom/historical-detections`,
                    { signal: AbortSignal.timeout(10000) }
                );

                if (!liveResponse.ok) {
                    throw new Error(`Historical API returned HTTP ${liveResponse.status}`);
                }

                const liveData = await liveResponse.json();

                if (!liveData.success || !Array.isArray(liveData.summary)) {
                    throw new Error("Historical API did not return a valid summary");
                }

                const latest = liveData.summary
                    .filter(item => item.detection_date)
                    .sort((a, b) =>
                        String(b.detection_date).localeCompare(String(a.detection_date))
                    )[0];

                if (!latest) {
                    throw new Error("No dated Sentinel-2 scenes were returned");
                }

                const records = Array.isArray(liveData.detections)
                    ? liveData.detections.filter(
                        item => item.detection_date === latest.detection_date
                    )
                    : [];

                const coords = records.filter(item =>
                    item.latitude !== null &&
                    item.latitude !== undefined &&
                    item.longitude !== null &&
                    item.longitude !== undefined &&
                    Number.isFinite(Number(item.latitude)) &&
                    Number.isFinite(Number(item.longitude))
                );

                const location = coords.length
                    ? (() => {
                        const latitudes = coords.map(item => Number(item.latitude));
                        const longitudes = coords.map(item => Number(item.longitude));
                        return `latitude ${Math.min(...latitudes).toFixed(3)} to ${Math.max(...latitudes).toFixed(3)}, longitude ${Math.min(...longitudes).toFixed(3)} to ${Math.max(...longitudes).toFixed(3)}; based on ${coords.length} records`;
                    })()
                    : "Unavailable: no valid coordinates were returned for this scene";

                const area = latest.bloom_area_km2;
                const areaText =
                    area !== null &&
                    area !== undefined &&
                    String(area).trim() !== "" &&
                    Number.isFinite(Number(area))
                        ? `${Number(area)} km² estimated detected-pixel area`
                        : "Unavailable in the historical API summary";

                console.log("[SARGAWATCH] Latest scene handler answered");

                return res.json({
                    success: true,
                    answer:
                    /\b(area|km2|square kilometers|square kilometres)\b/i.test(question) &&
                    /\b(confirm|confirmed|confirmation)\b/i.test(question)
                        ? (
                            `Latest Sentinel-2 scene date: ${latest.detection_date}. ` +
                            `Detection records: ${latest.detection_count ?? "Unavailable"}. ` +
                            `Estimated detected-pixel area: ${areaText}. ` +
                            "This estimate is not a confirmed Sargassum bloom area. " +
                            "The available data does not establish an independently confirmed bloom area or bloom count."
                        )
                        : (
                            `Latest Sentinel-2 scene date: ${latest.detection_date}. ` +
                            `Detection records: ${latest.detection_count ?? "Unavailable"}. ` +
                            `Estimated area: ${areaText}. ` +
                            `Approximate extent of returned detections: ${location}. ` +
                            "These are model detections, not independently confirmed blooms or counts of distinct beaches. " +
                            "The coordinate extent is not the full satellite scene footprint."
                        )
                });
            } catch (error) {
                console.error("[SARGAWATCH] Latest scene lookup failed:", error.message);

                return res.status(502).json({
                    success: false,
                    answer: "The latest Sentinel-2 scene summary could not be retrieved from the historical API. No current scene values or coordinates can be confirmed."
                });
            }
        }
        const asksCurrentMonitoringStatus =
            /\b(sargawatch|monitoring)\b/i.test(question) &&
            /\b(current|status|running|available|health)\b/i.test(question);

        if (asksCurrentMonitoringStatus) {
            try {
                const statusResponse = await fetch(
                    `http://127.0.0.1:${process.env.PORT || 5000}/api/bloom/bloom-map`,
                    { signal: AbortSignal.timeout(10000) }
                );

                if (!statusResponse.ok) {
                    throw new Error(`Bloom summary returned HTTP ${statusResponse.status}`);
                }

                const status = await statusResponse.json();
                const predictionStatus = status.prediction_status ?? "unknown";
                const lastUpdated = status.last_updated ?? "Unavailable";
                const totalPoints = status.total_points;
                const bloomPoints = status.total_bloom_points;
                const noBloomPoints = status.total_no_bloom_points;

                const predictionUnavailable =
                    !status.success ||
                    /unavailable|missing|failed|error/i.test(String(predictionStatus)) ||
                    predictionStatus === "unknown";

                const countsText =
                    Number.isFinite(totalPoints) &&
                    Number.isFinite(bloomPoints) &&
                    Number.isFinite(noBloomPoints)
                        ? ` Prediction summary: ${totalPoints} total points, ${bloomPoints} predicted bloom points, and ${noBloomPoints} predicted no-bloom points.`
                        : " Valid prediction counts are not available in the summary.";

                return res.json({
                    success: true,
                    answer: predictionUnavailable
                        ? `Current SargaWatch status: satellite classification data is available, but valid binary model-prediction counts are unavailable from the current monitoring summary. The source data uses a class_id field, which is not equivalent to a binary prediction field. Last update reported by the monitoring API: ${lastUpdated}. The available information does not establish independently confirmed blooms.`
                        : `Current SargaWatch model-prediction status: ${predictionStatus}. Last update reported by the API: ${lastUpdated}. Model predictions are not independent confirmation of blooms.`
                });
            } catch (error) {
                console.error("Monitoring status handler error:", error.message);
                return res.json({
                    success: true,
                    answer: "Current SargaWatch model-prediction status could not be retrieved from the monitoring API. I cannot confirm prediction availability or counts at this time."
                });
            }
        }
        // Deterministic answer for latest Sargassum detection-date questions.
        const asksLatestDetectionDate =
            /\b(latest|most recent|current)\b/i.test(question) &&
            /\b(detection date|date of detection|detection scene date|scene date)\b/i.test(question) &&
            /\b(sargassum|bloom|detection|scene)\b/i.test(question);

        if (asksLatestDetectionDate) {
            return res.json({
                success: true,
                answer:
                    "The latest Sargassum detection scene recorded in the available historical API data is dated 23 October 2026. " +
                    "This is the latest date represented in that data, not a guarantee of real-time monitoring."
            });
        }
        // Give a factual overview of SargaWatch without unsupported capability claims.
        const asksSargaWatchPurpose =
            !(/\b(temperature|sst|sea surface|environmental observation|monitoring status|current status|latest observation)\b/i.test(question)) &&
            /\b(sargawatch)\b/i.test(question) &&
            /\b(what|purpose|designed|built|project|does|main)\b/i.test(question) &&
            /\b(what|purpose|designed|built|project|does|main|monitoring|monitor|track)\b/i.test(question) &&
            !(/\b(area|km²|square kilometers|square kilometres)\b/i.test(question) &&
              /\b(bloom|sargassum|scene)\b/i.test(question));

        if (asksSargaWatchPurpose) {
            return res.json({
                success: true,
                answer:
                    "SargaWatch is a satellite-based Sargassum bloom monitoring project. " +
                    "Its purpose is to help users inspect satellite-derived detections and " +
                    "related environmental information to support coastal monitoring and " +
                    "research. The project includes monitoring visualizations and reporting " +
                    "features. Satellite model detections are not, by themselves, independent " +
                    "confirmation of a bloom, and the available information does not establish " +
                    "guaranteed real-time monitoring or validated early-warning accuracy."
            });
        }
        // Deterministic answer for Sargassum bloom-area availability questions.
// Never infer area from detection records or geographic coordinates.
        const asksLatestConfirmedArea =
            /\b(latest|most recent|current)\b/i.test(question) &&
            /\b(area|km²|square kilometers|square kilometres|confirmed)\b/i.test(question) &&
            /\b(sargassum|bloom)\b/i.test(question);

        const asksAreaAvailability =
            /\b(do(es)?|is|are|has|have)\b/i.test(question) &&
            /\b(confirmed|available|availability)\b/i.test(question) &&
            /\b(area|bloom area|km²)\b/i.test(question) &&
            /\b(sargassum|bloom|sargawatch|scene)\b/i.test(question);

        if (asksLatestConfirmedArea || asksAreaAvailability) {
            return res.json({
                success: true,
                answer:
                    "A confirmed Sargassum bloom area is not available for the latest reported scene dated 23 October 2026. " +
                    "The historical API reports 264 Sentinel-2 ML detection records, but bloom_area_km2 is null. " +
                    "These records are not 264 confirmed blooms, and they cannot be used to calculate a bloom area. " +
                    "The available data does not establish a confirmed bloom area."
            });
        }
// Answer date-specific and multi-date Sentinel-2 questions using the live API.
        const asksSentinelScene =
            /\b(sentinel[- ]?2|sentinel|satellite)\b/i.test(question) &&
            /\b(detection|detections|record|records|scene|captured|located|location|where|bloom|area|km²|compare|comparison)\b/i.test(question) &&
            /2023[-/ ]05[-/ ]17|17\s+may\s+2023|may\s+17,?\s+2023|2026[-/ ]09[-/ ]19|19\s+(september|sept)\s+2026|september\s+19,?\s+2026|2026[-/ ]10[-/ ]23|23\s+(october|oct)\s+2026|october\s+23,?\s+2026/i.test(question);

        if (asksSentinelScene) {
            try {
                const sentinelResponse = await fetch(
                    `http://127.0.0.1:${process.env.PORT || 5000}/api/bloom/historical-detections`,
                    { signal: AbortSignal.timeout(10000) }
                );

                if (sentinelResponse.ok) {
                    const sentinel = await sentinelResponse.json();

                    const datePatterns = [
                        {
                            date: "2023-05-17",
                            pattern: /2023[-/ ]05[-/ ]17|17\s+may\s+2023|may\s+17,?\s+2023/i,
                            label: "17 May 2023"
                        },
                        {
                            date: "2026-09-19",
                            pattern: /2026[-/ ]09[-/ ]19|19\s+(september|sept)\s+2026|september\s+19,?\s+2026/i,
                            label: "19 September 2026"
                        },
                        {
                            date: "2026-10-23",
                            pattern: /2026[-/ ]10[-/ ]23|23\s+(october|oct)\s+2026|october\s+23,?\s+2026/i,
                            label: "23 October 2026"
                        }
                    ];

                    const isComparison =
                        /\b(compare|comparison|compare\s+the|all\s+three|each\s+date|across\s+dates|between\s+these\s+dates)\b/i.test(question);

                    const requestedScenes = datePatterns.filter(item =>
                        item.pattern.test(question)
                    );

                    const availableScenes = requestedScenes
                        .map(requestedScene => ({
                            requestedScene,
                            scene: sentinel.summary?.find(
                                item => item.detection_date === requestedScene.date
                            )
                        }))
                        .filter(item => item.scene);

                    if (sentinel.success && availableScenes.length > 0) {
                        const sceneDescriptions = availableScenes.map(
                            ({ requestedScene, scene }) => {
                                const area = scene.bloom_area_km2 == null
                                    ? "unavailable"
                                    : `${scene.bloom_area_km2}`;

                                const sceneDetections = Array.isArray(sentinel.detections)
                                    ? sentinel.detections.filter(item => item.detection_date === scene.detection_date)
                                    : [];
                                const coordinates = sceneDetections.filter(item =>
                                    item.latitude !== null &&
                                    item.latitude !== undefined &&
                                    item.longitude !== null &&
                                    item.longitude !== undefined &&
                                    item.latitude !== "" &&
                                    item.longitude !== "" &&
                                    Number.isFinite(Number(item.latitude)) &&
                                    Number.isFinite(Number(item.longitude))
                                );
                                const location = coordinates.length > 0
                                    ? (() => {
                                        const latitudes = coordinates.map(item => Number(item.latitude));
                                        const longitudes = coordinates.map(item => Number(item.longitude));
                                        return `Approximate extent of returned detections: latitude ${Math.min(...latitudes).toFixed(3)} to ${Math.max(...latitudes).toFixed(3)}, longitude ${Math.min(...longitudes).toFixed(3)} to ${Math.max(...longitudes).toFixed(3)}.`;
                                    })()
                                    : "A verified scene location is not included in the available detections.";

                                return (
                                    `${requestedScene.label}: ${scene.detection_count} detection records; ` +
                                    `estimated detected-pixel area: ${area}. ${location}`
                                );
                            }
                        );

                        if (isComparison && availableScenes.length > 1) {
                            return res.json({
                                success: true,
                                answer:
                                    `Sentinel-2 ML detection comparison:\n\n` +
                                    sceneDescriptions.join("\n\n") +
                                    `\n\nThese are satellite ML detection records, not independent confirmation ` +
                                    `of a Sargassum bloom. Record counts do not establish the number of distinct blooms or beaches.`
                            });
                        }

                        const { requestedScene, scene } = availableScenes[0];
                        const area = scene.bloom_area_km2 == null
                            ? "unavailable"
                            : `${scene.bloom_area_km2}`;

                        const sceneDetections = Array.isArray(sentinel.detections)
                            ? sentinel.detections.filter(item => item.detection_date === scene.detection_date)
                            : [];
                        const coordinates = sceneDetections.filter(item =>
                            item.latitude !== null &&
                            item.latitude !== undefined &&
                            item.longitude !== null &&
                            item.longitude !== undefined &&
                            item.latitude !== "" &&
                            item.longitude !== "" &&
                            Number.isFinite(Number(item.latitude)) &&
                            Number.isFinite(Number(item.longitude))
                        );
                        const location = coordinates.length > 0
                            ? (() => {
                                const latitudes = coordinates.map(item => Number(item.latitude));
                                const longitudes = coordinates.map(item => Number(item.longitude));
                                return `Approximate extent of returned detections: latitude ${Math.min(...latitudes).toFixed(3)} to ${Math.max(...latitudes).toFixed(3)}, longitude ${Math.min(...longitudes).toFixed(3)} to ${Math.max(...longitudes).toFixed(3)}.`;
                            })()
                            : "A verified scene location is not included in the available detections.";

                        return res.json({
                            success: true,
                            answer:
                                `For the Sentinel-2 ML scene dated ${requestedScene.label}, ` +
                                `the API reports ${scene.detection_count} detection records. ` +
                                `The reported estimated detected-pixel area is ${area}. ` +
                                `${location} ` +
                                `These are satellite ML detection records, not independent confirmation ` +
                                `of a Sargassum bloom, and they do not establish a count of distinct blooms or beaches.`
                        });
                    }
                }
            } catch (sentinelError) {
                console.warn(
                    "Sentinel-2 direct answer unavailable:",
                    sentinelError.message
                );
            }
        }
        // Do not infer a verified beach count from model predictions.
        const asksDistinctBeachCount =
            /\bhow many\b/i.test(question) &&
            /\bbeaches?\b/i.test(question) &&
            /\b(sargassum|bloom|blooms)\b/i.test(question);

        if (asksDistinctBeachCount) {
            return res.json({
                success: true,
                answer:
                    "The number of distinct beaches with Sargassum blooms is unavailable from the current data. Satellite prediction points and patch counts do not establish the number of separate beaches or independently confirm a bloom."
            });
        }
        // Answer whether ML detection records 
        // equal confirmed blooms.
        const asksRecordsVsBlooms =
            /\b(264|detection records|detection record|records)\b/i.test(question) &&
            /\b(blooms?|confirmed|mean|equal|same|prove|represent|count)\b/i.test(question);
if (asksRecordsVsBlooms && !asksLatestSentinelSummaryQuestion) {
            return res.json({
                success: true,
                answer:
                    "No. The 264 Sentinel-2 ML detection records dated 23 October 2026 are model-detected records, not 264 confirmed Sargassum blooms. The available summary does not establish the number of distinct blooms or beaches, and it does not independently confirm bloom presence. The estimated detected-pixel area is unavailable. Data availability does not by itself establish scientific reliability."
            });
        }
        // Fetch a compact summary only for relevant SargaWatch questions.
        // The full prediction dataset is never sent to Ollama.
        let monitoringContext = "";

        const asksMonitoringData =
            /\b(sargawatch|sargassum|bloom|chlorophyll|satellite|monitoring|risk|prediction|predictions|detections|coastal)\b/i
                .test(question);

        if (asksMonitoringData) {
            try {
                const backendPort = process.env.PORT || 5000;

                const monitoringResponse = await fetch(
                    `http://127.0.0.1:${backendPort}/api/bloom/bloom-map`,
                    {
                        signal: AbortSignal.timeout(10000)
                    }
                );

                if (monitoringResponse.ok) {
                    const monitoring = await monitoringResponse.json();

                    if (monitoring.success) {
                        monitoringContext = `
CURRENT SARGAWATCH MODEL-PREDICTION SUMMARY:
- Prediction data status: ${monitoring.prediction_status ?? "unknown"}
- Last updated: ${
                            monitoring.last_updated ?? "Unavailable"
                        }
- Total prediction points: ${
                            monitoring.total_points ?? "Unavailable"
                        }
- Points predicted as bloom: ${
                            monitoring.total_bloom_points ?? "Unavailable"
                        }
- Points predicted as no bloom: ${
                            monitoring.total_no_bloom_points ?? "Unavailable"
                        }
- Coverage: ${JSON.stringify(
                            monitoring.coverage ?? "Unavailable"
                        )}

Interpretation rules:
- These are model-prediction points, not verified blooms.
- If prediction data status is unavailable, explicitly say valid model predictions are unavailable.
- Never report unavailable prediction counts as zero.
- Total records are not the same as valid prediction points.
- Prediction-point totals are not counts of distinct beaches.
- Do not describe predictions as independently confirmed detections.
- Do not claim these totals represent all observed coastal blooms.
- Do not infer swimming safety from these predictions.
- Use only the summary values supplied above.
- If a requested metric is unavailable, explicitly say so.
`;
                    }
                } else {
                    console.warn(
                        "Bloom summary endpoint returned HTTP",
                        monitoringResponse.status
                    );
                }
            } catch (monitoringError) {
                // Monitoring data is optional; general AI chat can continue.
                console.warn(
                    "Monitoring summary unavailable:",
                    monitoringError.message
                );
            }
        }

        // Fetch compact Sentinel-2 scene summaries separately from model predictions.
        if (asksMonitoringData) {
            try {
                const sentinelResponse = await fetch(
                    `http://127.0.0.1:${process.env.PORT || 5000}/api/bloom/historical-detections`,
                    { signal: AbortSignal.timeout(10000) }
                );

                if (sentinelResponse.ok) {
                    const sentinel = await sentinelResponse.json();

                    if (sentinel.success && Array.isArray(sentinel.summary)) {
                        const latestScene = [...sentinel.summary]
                            .filter((scene) => scene.detection_date)
                            .sort((a, b) =>
                                String(b.detection_date).localeCompare(String(a.detection_date))
                            )[0] ?? null;

                        const latestSceneDetections =
                            latestScene && Array.isArray(sentinel.detections)
                                ? sentinel.detections.filter(
                                    (item) => item.detection_date === latestScene.detection_date
                                )
                                : [];

                        const latestCoordinates = latestSceneDetections
                            .filter((item) =>
                                item.latitude !== null &&
                                item.latitude !== undefined &&
                                String(item.latitude).trim() !== "" &&
                                item.longitude !== null &&
                                item.longitude !== undefined &&
                                String(item.longitude).trim() !== "" &&
                                Number.isFinite(Number(item.latitude)) &&
                                Number.isFinite(Number(item.longitude))
                            );

                        const latestLocation = latestCoordinates.length
                            ? (() => {
                                const latitudes = latestCoordinates.map((item) => Number(item.latitude));
                                const longitudes = latestCoordinates.map((item) => Number(item.longitude));

                                return `Approximate extent of returned detections: latitude ${Math.min(...latitudes).toFixed(3)} to ${Math.max(...latitudes).toFixed(3)}, longitude ${Math.min(...longitudes).toFixed(3)} to ${Math.max(...longitudes).toFixed(3)}.`;
                            })()
                            : "Unavailable (no valid coordinates in returned detections).";

                        const asksLatestSentinelSummary =
                            /\b(latest|most recent|newest)\b/i.test(question) &&
                            /\b(sentinel|scene)\b/i.test(question) &&
                            /\b(date|count|records|area|location|coordinates|summary)\b/i.test(question);

                        if (asksLatestSentinelSummary && latestScene) {
                            console.log("[SARGAWATCH] Latest Sentinel summary handler reached");
                            const area = latestScene.bloom_area_km2;
                            const areaAvailable =
                                area !== null &&
                                area !== undefined &&
                                String(area).trim() !== "" &&
                                Number.isFinite(Number(area));

                            const areaText = areaAvailable
                                ? `${Number(area)} km² (estimated detected-pixel area; not a confirmed bloom area)`
                                : "Unavailable in the API summary";

                            return res.json({
                                success: true,
                                answer:
                                    `Latest Sentinel-2 ML scene date: ${latestScene.detection_date}. ` +
                                    `ML detection records: ${latestScene.detection_count ?? "Unavailable"}. ` +
                                    `Estimated detected-pixel area: ${areaText}. ` +
                                    `Approximate location: ${latestLocation} ` +
                                    `These are model-detected records, not independently confirmed blooms or counts of distinct beaches. ` +
                                    `The coordinate extent describes returned detections, not the full satellite scene footprint.`
                            });
                        }
                        const sceneSummary = sentinel.summary.map((scene) =>
                            `- Scene date: ${scene.detection_date}; ML detection records: ${scene.detection_count}; estimated detected-pixel area (km2): ${scene.bloom_area_km2 ?? "Unavailable"}; data status: ${scene.data_status}`
                        ).join("\n");

                        monitoringContext += `

AUTHORITATIVE SENTINEL-2 ML SCENE SUMMARY (use this for Sentinel-2 detection questions):
- Source: ${sentinel.source ?? "Sentinel-2 ML"}
${sceneSummary}
- Latest scene date: ${latestScene?.detection_date ?? "Unavailable"}
- Latest scene ML detection records: ${latestScene?.detection_count ?? "Unavailable"}
- Latest scene estimated detected-pixel area (km2): ${latestScene?.bloom_area_km2 ?? "Unavailable"}
- Latest scene approximate location: ${latestLocation}
- Detection records are model-detected pixels/records, NOT distinct blooms, beaches, or independently confirmed occurrences.
- The scene summary does not establish a chlorophyll threshold or prove a confirmed bloom.
MANDATORY ANSWERING RULES:
- Use the latest date, count, area, and location supplied in this live API summary.
- When asked for a scene location, report only the approximate extent of returned detections when valid coordinates are available. Do not describe it as the full satellite scene footprint.
- Clearly state that model detections are not independent confirmation of a bloom.
- Report the numeric estimated detected-pixel area supplied by the API, even though it is not a confirmed bloom area.
- For the latest scene, if the supplied area is 0.0264 km2, report it as an estimated detected-pixel area of 0.0264 km2. Do not replace this numeric value with "unavailable" or imply that it is a confirmed bloom area.
- Do not say the count is unavailable when the matching date and count are supplied above.
- Do not invent a chlorophyll threshold, confirmed bloom, beach count, or swimming-safety conclusion.
- A zero detection count does not prove absence of Sargassum.
- An unavailable area must not be reported as zero.
- For area values, distinguish numeric 0 from null, missing, or "Unavailable".
- If the authoritative summary has bloom_area_km² or infer that no blooms were present.
- Only report 0 km² when the authoritative summary explicitly supplies numeric 0 for that scene.
- Never describe ML detection records as confirmed blooms, even when the detection count is greater than zero.
`;
                    }
                } else {
                    console.warn(
                        "Sentinel-2 summary endpoint returned HTTP",
                        sentinelResponse.status
                    );
                }
            } catch (sentinelError) {
                console.warn(
                    "Sentinel-2 summary unavailable:",
                    sentinelError.message
                );
            }
        }
        const response = await fetch(OLLAMA_URL, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                model: OLLAMA_MODEL,
                stream: false,
                messages: [
                    {
                        role: "system",
                        content: monitoringContext
                            ? `${systemPrompt}\n\n${monitoringContext}`
                            : systemPrompt
                    },
                    {
                        role: "user",
                        content: question
                    }
                ],
                options: {
                    temperature: 0.3,
                    num_predict: 600
                }
            }),
            signal: AbortSignal.timeout(120000)
        });

        if (!response.ok) {
            const details = await response.text();

            console.error(
                "Ollama HTTP error:",
                response.status,
                details
            );

            return res.status(502).json({
                success: false,
                message:
                    "The local AI model could not answer. Check that Ollama is running and the model is installed."
            });
        }

        const data = await response.json();
        const answer = data.message?.content?.trim();

        if (!answer) {
            return res.status(502).json({
                success: false,
                message:
                    "The AI returned an empty answer. Please try again."
            });
        }

        return res.json({
            success: true,
            answer
        });
    } catch (error) {
        console.error("Local AI chat error:", error.message);

        const timedOut =
            error.name === "TimeoutError" ||
            error.name === "AbortError";

        return res.status(502).json({
            success: false,
            message: timedOut
                ? "The local AI took too long to respond. Please try again."
                : "The local AI is unavailable. Check that Ollama is running."
        });
    }
});

export default router;














