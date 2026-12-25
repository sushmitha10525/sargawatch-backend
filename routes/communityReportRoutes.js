import express from "express";
import multer from "multer";
import fs from "fs";
import path from "path";
import crypto from "crypto";
import { fileURLToPath } from "url";
import { authenticate, authorizeRole } from "../middleware/auth.js";
import CommunityReport from "../models/CommunityReport.js";

const router = express.Router();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const uploadDirectory = path.resolve(__dirname, "../uploads/community-reports");

fs.mkdirSync(uploadDirectory, { recursive: true });

const allowedImageTypes = {
  "image/jpeg": ".jpg",
  "image/png": ".png",
  "image/webp": ".webp",
  "image/gif": ".gif"
};

const upload = multer({
  storage: multer.diskStorage({
    destination: (_req, _file, callback) =>
      callback(null, uploadDirectory),
    filename: (_req, file, callback) => {
      const extension = allowedImageTypes[file.mimetype];
      callback(null, `${crypto.randomUUID()}${extension}`);
    }
  }),
  limits: { fileSize: 5 * 1024 * 1024, files: 1 },
  fileFilter: (_req, file, callback) => {
    if (!allowedImageTypes[file.mimetype]) {
      return callback(new Error("Upload a JPEG, PNG, WebP, or GIF image."));
    }
    callback(null, true);
  }
});

// Submit a report for the authenticated user.
router.post("/", authenticate, upload.single("photo"), async (req, res) => {
  try {
    const userId = req.userId || req.user?._id || req.user?.id;

    if (!userId) {
      return res.status(401).json({
        success: false,
        message: "Authenticated user not found."
      });
    }

    const location =
      typeof req.body.location === "string"
        ? req.body.location.trim()
        : "";

    const description =
      typeof req.body.description === "string"
        ? req.body.description.trim()
        : "";

    const rating = Number(req.body.rating);
    const latitude = req.body.latitude === undefined || req.body.latitude === ""
      ? null
      : Number(req.body.latitude);
    const longitude = req.body.longitude === undefined || req.body.longitude === ""
      ? null
      : Number(req.body.longitude);

    if (
      (latitude !== null && (!Number.isFinite(latitude) || latitude < -90 || latitude > 90)) ||
      (longitude !== null && (!Number.isFinite(longitude) || longitude < -180 || longitude > 180)) ||
      ((latitude === null) !== (longitude === null))
    ) {
      return res.status(400).json({
        success: false,
        message: "Valid latitude and longitude must be provided together."
      });
    }

    if (!location || !description || description.length > 3000) {
      return res.status(400).json({
        success: false,
        message: "A location and description of up to 3000 characters are required."
      });
    }

    if (!Number.isInteger(rating) || rating < 1 || rating > 5) {
      return res.status(400).json({
        success: false,
        message: "Rating must be a whole number from 1 to 5."
      });
    }

    const userName =
      req.user?.displayName ||
      req.user?.name ||
      req.user?.email ||
      "Community Contributor";

    const normalizeReportText = (value) =>
      value.trim().replace(/\s+/g, " ").toLowerCase();

    const userReports = await CommunityReport.find({ userId })
      .select("location description status createdAt")
      .lean();

    const duplicate = userReports.find(
      (existing) =>
        normalizeReportText(existing.location) === normalizeReportText(location) &&
        normalizeReportText(existing.description) === normalizeReportText(description)
    );

    if (duplicate) {
      return res.status(200).json({
        success: true,
        duplicate: true,
        message: "This report has already been submitted.",
        report: duplicate
      });
    }

    const report = await CommunityReport.create({
      userId,
      contributorName: userName,
      location,
      description,
      rating,
      latitude,
      longitude,
      photoName: req.file
        ? path.basename(req.file.originalname).slice(0, 255)
        : (typeof req.body.photoName === "string"
            ? req.body.photoName.slice(0, 255)
            : ""),
      photoUrl: req.file
        ? `/uploads/community-reports/${req.file.filename}`
        : ""
    });

    return res.status(201).json({
      success: true,
      message: "Bloom report submitted for review.",
      report
    });
  } catch (error) {
    console.error("Community report submission failed:", error);
    return res.status(500).json({
      success: false,
      message: "Unable to submit the report."
    });
  }
});

// Retrieve recent community reports for the shared feed.
router.get("/feed", authenticate, async (req, res) => {
  try {
    const reports = await CommunityReport.find({})
      .sort({ createdAt: -1 })
      .limit(50)
      .select("contributorName location description rating photoName photoUrl latitude longitude status createdAt")
      .lean();

    return res.json({ success: true, reports });
  } catch (error) {
    console.error("Community feed failed:", error);
    return res.status(500).json({
      success: false,
      message: "Unable to load the community feed."
    });
  }
});
// Retrieve only the authenticated user's reports.
router.get("/mine", authenticate, async (req, res) => {
  try {
    const userId = req.userId || req.user?._id || req.user?.id;

    if (!userId) {
      return res.status(401).json({
        success: false,
        message: "Authenticated user not found."
      });
    }

    const reports = await CommunityReport.find({ userId })
      .sort({ createdAt: -1 })
      .select("location description rating photoName photoUrl latitude longitude status createdAt updatedAt")
      .lean();

    return res.json({ success: true, reports });
  } catch (error) {
    console.error("Community report history failed:", error);
    return res.status(500).json({
      success: false,
      message: "Unable to load report history."
    });
  }
});

// Update a community report status; administrators only.
router.put("/:id/status", authenticate, authorizeRole("officer", "admin"), async (req, res) => {
  try {
    const { status } = req.body;

    if (!["Verified", "Rejected"].includes(status)) {
      return res.status(400).json({
        success: false,
        message: "Status must be Verified or Rejected."
      });
    }

    if (!/^[a-f\d]{24}$/i.test(req.params.id)) {
      return res.status(400).json({
        success: false,
        message: "Invalid community report ID."
      });
    }

    const report = await CommunityReport.findByIdAndUpdate(
      req.params.id,
      { $set: { status } },
      { new: true, runValidators: true }
    );

    if (!report) {
      return res.status(404).json({
        success: false,
        message: "Community report not found."
      });
    }

    return res.json({
      success: true,
      message: `Community report ${status.toLowerCase()}.`,
      report
    });
  } catch (error) {
    console.error("Community report status update failed:", error);
    return res.status(500).json({
      success: false,
      message: "Unable to update community report status."
    });
  }
});
// Aggregate actual report counts; do not expose individual report details.
router.get("/leaderboard", authenticate, async (req, res) => {
  try {
    const contributors = await CommunityReport.aggregate([
      {
        $group: {
          _id: "$userId",
          reportCount: { $sum: 1 },
          contributorName: { $last: "$contributorName" }
        }
      },
      { $sort: { reportCount: -1, contributorName: 1 } },
      { $limit: 10 },
      {
        $project: {
          _id: 0,
          contributorId: { $toString: "$_id" },
          contributorName: 1,
          reportCount: 1
        }
      }
    ]);

    return res.json({ success: true, contributors });
  } catch (error) {
    console.error("Community leaderboard failed:", error);
    return res.status(500).json({
      success: false,
      message: "Unable to load the contributor leaderboard."
    });
  }
});

export default router;
