import SystemSetting from "../models/SystemSetting.js";

/* =========================================================
   GET SYSTEM STATUS
   GET /api/admin/system/status
========================================================= */

export const getSystemStatus = async (req, res) => {
  try {
    let setting = await SystemSetting.findOne({
      key: "system",
    });

    if (!setting) {
      setting = await SystemSetting.create({
        key: "system",
        status: "operational",
        updatedBy: req.user?.id || req.user?._id || null,
      });
    }

    return res.status(200).json({
      success: true,
      status: setting.status,
      updatedAt: setting.updatedAt,
    });
  } catch (error) {
    console.error(
      "GET SYSTEM STATUS ERROR:",
      error.message
    );

    return res.status(500).json({
      success: false,
      message: "Failed to load system status.",
    });
  }
};


/* =========================================================
   UPDATE SYSTEM STATUS
   PUT /api/admin/system/status
========================================================= */

export const updateSystemStatus = async (req, res) => {
  try {
    const requestedStatus = String(
      req.body?.status || ""
    )
      .trim()
      .toLowerCase();

    if (
      !["operational", "maintenance"].includes(
        requestedStatus
      )
    ) {
      return res.status(400).json({
        success: false,
        message:
          "Status must be operational or maintenance.",
      });
    }

    const setting =
      await SystemSetting.findOneAndUpdate(
        { key: "system" },
        {
          $set: {
            status: requestedStatus,
            updatedBy:
              req.user?.id ||
              req.user?._id ||
              null,
          },
        },
        {
          new: true,
          upsert: true,
          setDefaultsOnInsert: true,
        }
      );

    return res.status(200).json({
      success: true,
      message:
        requestedStatus === "maintenance"
          ? "Maintenance mode enabled."
          : "System returned to operational mode.",
      status: setting.status,
      updatedAt: setting.updatedAt,
    });
  } catch (error) {
    console.error(
      "UPDATE SYSTEM STATUS ERROR:",
      error.message
    );

    return res.status(500).json({
      success: false,
      message: "Failed to update system status.",
    });
  }
};
