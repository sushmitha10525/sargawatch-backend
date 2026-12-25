import Alert from "../models/Alert.js";
import AlertSetting from "../models/AlertSetting.js";
import User from "../models/User.js";
import { adminTransporter } from "../utils/mailer.js";

const getAdminId = (req) => req.user?.id || req.user?._id || null;

const validAudience = ["all", "users", "officers"];
const validSeverity = ["info", "low", "moderate", "high", "critical"];

export const getAlerts = async (req, res) => {
  try {
    const alerts = await Alert.find()
      .sort({ createdAt: -1 })
      .populate("createdBy", "name email");

    return res.json({ success: true, alerts });
  } catch (error) {
    console.error("GET ALERTS ERROR:", error.message);
    return res.status(500).json({
      success: false,
      message: "Failed to load alert history.",
    });
  }
};

export const createAlert = async (req, res) => {
  try {
    const title = String(req.body?.title || "").trim();
    const message = String(req.body?.message || "").trim();
    const severity = String(req.body?.severity || "info").toLowerCase();
    const audience = String(req.body?.audience || "all").toLowerCase();

    if (!title || !message) {
      return res.status(400).json({
        success: false,
        message: "Alert title and message are required.",
      });
    }

    if (title.length > 120 || message.length > 2000) {
      return res.status(400).json({
        success: false,
        message: "Alert title or message exceeds the allowed length.",
      });
    }

    if (!validSeverity.includes(severity)) {
      return res.status(400).json({
        success: false,
        message: "Invalid alert severity.",
      });
    }

    if (!validAudience.includes(audience)) {
      return res.status(400).json({
        success: false,
        message: "Invalid alert audience.",
      });
    }

    const alert = await Alert.create({
      title,
      message,
      severity,
      audience,
      status: "draft",
      createdBy: getAdminId(req),
    });

    return res.status(201).json({
      success: true,
      message: "Alert saved successfully.",
      alert,
    });
  } catch (error) {
    console.error("CREATE ALERT ERROR:", error.message);
    return res.status(500).json({
      success: false,
      message: "Failed to create alert.",
    });
  }
};

export const sendAlert = async (req, res) => {
  try {
    const alert = await Alert.findById(req.params.id);

    if (!alert) {
      return res.status(404).json({
        success: false,
        message: "Alert not found.",
      });
    }

    if (alert.status === "sent") {
      return res.status(409).json({
        success: false,
        message: "This alert has already been sent.",
      });
    }

    const roleFilter =
      alert.audience === "users"
        ? { role: "user" }
        : alert.audience === "officers"
          ? { role: "officer" }
          : { role: { $in: ["user", "officer"] } };

    const recipients = await User.find({
      ...roleFilter,
      status: "active",
      "settings.emailAlerts": true,
      email: { $exists: true, $ne: "" },
    }).select("email");

    if (!recipients.length) {
      return res.status(400).json({
        success: false,
        message: "No active recipients with email alerts enabled were found.",
      });
    }

    const results = await Promise.all(
      recipients.map(async (recipient) => {
        try {
          await adminTransporter.sendMail({
            from: process.env.ADMIN_EMAIL,
            to: recipient.email,
            subject: alert.title,
            text: alert.message,
          });

          return { success: true };
        } catch (error) {
          console.error(
            `ALERT EMAIL FAILED for ${recipient.email}:`,
            error.message
          );
          return { success: false };
        }
      })
    );

    const sentCount = results.filter((result) => result.success).length;
    const failedCount = results.length - sentCount;

    alert.status = sentCount > 0 ? "sent" : "draft";
    alert.sentAt = sentCount > 0 ? new Date() : null;
    alert.recipientCount = sentCount;
    await alert.save();

    return res.status(200).json({
      success: sentCount > 0,
      message: `Email delivery completed: ${sentCount} sent, ${failedCount} failed.`,
      sentCount,
      failedCount,
      attemptedCount: results.length,
      alert,
    });
  } catch (error) {
    console.error("SEND ALERT ERROR:", error.message);
    return res.status(500).json({
      success: false,
      message: "Failed to process alert delivery.",
    });
  }
};

export const getAlertThresholds = async (req, res) => {
  try {
    let setting = await AlertSetting.findOne({ key: "alerts" });

    if (!setting) {
      setting = await AlertSetting.create({ key: "alerts" });
    }

    return res.json({
      success: true,
      thresholds: setting.thresholds,
      updatedAt: setting.updatedAt,
    });
  } catch (error) {
    console.error("GET ALERT THRESHOLDS ERROR:", error.message);
    return res.status(500).json({
      success: false,
      message: "Failed to load alert thresholds.",
    });
  }
};

export const updateAlertThresholds = async (req, res) => {
  try {
    const { low, moderate, high } = req.body?.thresholds || req.body || {};
    const values = [low, moderate, high];

    if (
      values.some(
        (value) =>
          value === undefined ||
          value === null ||
          value === "" ||
          !Number.isFinite(Number(value)) ||
          Number(value) < 0 ||
          Number(value) > 100
      )
    ) {
      return res.status(400).json({
        success: false,
        message: "All thresholds must be numbers between 0 and 100.",
      });
    }

    const thresholds = {
      low: Number(low),
      moderate: Number(moderate),
      high: Number(high),
    };

    if (
      thresholds.low >= thresholds.moderate ||
      thresholds.moderate >= thresholds.high
    ) {
      return res.status(400).json({
        success: false,
        message: "Thresholds must satisfy low < moderate < high.",
      });
    }

    const setting = await AlertSetting.findOneAndUpdate(
      { key: "alerts" },
      {
        $set: {
          thresholds,
          updatedBy: getAdminId(req),
        },
      },
      {
        returnDocument: "after",
        upsert: true,
        setDefaultsOnInsert: true,
        runValidators: true,
      }
    );

    return res.json({
      success: true,
      message: "Alert thresholds saved successfully.",
      thresholds: setting.thresholds,
      updatedAt: setting.updatedAt,
    });
  } catch (error) {
    console.error("UPDATE ALERT THRESHOLDS ERROR:", error.message);
    return res.status(500).json({
      success: false,
      message: "Failed to save alert thresholds.",
    });
  }
};
