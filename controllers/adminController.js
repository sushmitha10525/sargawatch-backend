
import bcrypt from "bcryptjs";
import fs from "fs";
import path from "path";
import User from "../models/User.js";
import Alert from "../models/Alert.js";

/* =========================================================
   SAFE USER OBJECT
   NEVER SEND PASSWORD TO FRONTEND
========================================================= */

const safeUser = (user) => ({
  id: user._id,

  name: user.name || "",

  displayName: user.displayName || "",

  email: user.email || "",

  phone: user.phone || "",

  role: user.role || "user",
  status: user.status || "active",

  gender: user.gender || "Other",

  permanentAddress: user.permanentAddress || "",

  doorNo: user.doorNo || "",

  pincode: user.pincode || "",

  profilePic:
    user.profilePic ||
    "/images/default-avatar.png",

  isVerified:
    user.isVerified || false,

  createdAt:
    user.createdAt || null,

  updatedAt:
    user.updatedAt || null,
});



const getMonitoringRegionCount = () => {
  const baseDir = path.join(
    process.cwd(),
    "python",
    "processed_data",
    "step100_real_sentinel2"
  );

  if (!fs.existsSync(baseDir)) {
    return 0;
  }

  const summaries = [];

  const scan = (dir) => {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const fullPath = path.join(dir, entry.name);

      if (entry.isDirectory()) {
        scan(fullPath);
      } else if (
        entry.name.endsWith("_summary.json") 
      ) {
        summaries.push(fullPath);
      }
    }
  };

  scan(baseDir);

  const regions = new Set();

  for (const file of summaries) {
    try {
      const summary = JSON.parse(
        fs.readFileSync(file, "utf8")
      );

      const roi = summary.roi;

      if (
        roi &&
        roi.west !== undefined &&
        roi.south !== undefined &&
        roi.east !== undefined &&
        roi.north !== undefined
      ) {
        regions.add(
          [
            roi.west,
            roi.south,
            roi.east,
            roi.north,
          ].join("|")
        );
      }
    } catch (error) {
      console.error(
        "MONITORING REGION SUMMARY ERROR:",
        file,
        error.message
      );
    }
  }

  console.log("MONITORING REGION DEBUG:", { baseDir, summaries: summaries.length, regions: regions.size }); return regions.size;
};
/* =========================================================
   ADMIN DASHBOARD
   GET /api/admin/dashboard

   Returns:
   - Total accounts
   - Total users
   - Total officers
   - Total admins
   - User accounts
   - Officer accounts
   - Admin accounts
========================================================= */

export const adminDashboard = async (req, res) => {
  try {
    const accounts = await User.find({})
      .select("-password")
      .sort({ createdAt: -1 });

    const users = accounts.filter((account) => account.role === "user");
    const officers = accounts.filter((account) => account.role === "officer");
    const admins = accounts.filter((account) => account.role === "admin");

    const activeUsers = accounts.filter(
      (account) => account.status === "active"
    ).length;

    const totalAlerts = await Alert.countDocuments();

    const weeklyAlerts = await Alert.countDocuments({
      createdAt: {
        $gte: new Date(Date.now() - 7 * 24 * 60 * 60 * 1000),
      },
    });

    return res.json({
      success: true,
      summary: {
        totalAccounts: accounts.length,
        totalUsers: users.length,
        activeUsers,
        totalOfficers: officers.length,
        totalAdmins: admins.length,
        totalRegions: getMonitoringRegionCount(),
        totalAlerts,
        weeklyAlerts,
      },
      accounts: {
        users: users.map(safeUser),
        officers: officers.map(safeUser),
        admins: admins.map(safeUser),
      },
    });
  } catch (error) {
    console.error("Admin dashboard error:", error);

    return res.status(500).json({
      success: false,
      message: "Failed to load admin dashboard data",
    });
  }
};
/* =========================================================
   CREATE OFFICER
   POST /api/admin/create-officer

   Required:
   - name
   - email
   - phone
   - password
========================================================= */

export const createUser = async (req, res) => {
  try {
    const { name, email, phone, password, role } = req.body;

    if (!name || !email || !phone || !password) {
      return res.status(400).json({
        success: false,
        message: "Name, email, phone and password are required",
      });
    }

    if (String(password).length < 6) {
      return res.status(400).json({
        success: false,
        message: "Password must contain at least 6 characters",
      });
    }

    const normalizedName = String(name).trim();
    const normalizedEmail = String(email).trim().toLowerCase();
    const normalizedPhone = String(phone).trim();

    if (await User.findOne({ email: normalizedEmail })) {
      return res.status(409).json({
        success: false,
        message: "An account with this email already exists",
      });
    }

    if (await User.findOne({ phone: normalizedPhone })) {
      return res.status(409).json({
        success: false,
        message: "An account with this phone number already exists",
      });
    }

    const hashedPassword = await bcrypt.hash(String(password), 10);

    const user = new User({
      name: normalizedName,
      displayName: normalizedName,
      email: normalizedEmail,
      phone: normalizedPhone,
      password: hashedPassword,
      role: role || "user",
      isVerified: true,
    });

    await user.save();

    return res.status(201).json({
      success: true,
      message: "User account created successfully",
      user: safeUser(user),
    });
  } catch (error) {
    console.error("CREATE USER ERROR:", error.message);

    return res.status(500).json({
      success: false,
      message: "Failed to create user",
      error: error.message,
    });
  }
};
export const createOfficer = async (req, res) => {

  try {

    const {
      name,
      email,
      phone,
      password,
    } = req.body;


    /* -----------------------------------------------------
       VALIDATE REQUIRED FIELDS
    ----------------------------------------------------- */

    if (
      !name ||
      !email ||
      !phone ||
      !password
    ) {

      return res.status(400).json({

        success: false,

        message:
          "Name, email, phone and password are required",

      });
    }


    /* -----------------------------------------------------
       NORMALIZE VALUES
    ----------------------------------------------------- */

    const normalizedName =
      String(name).trim();

    const normalizedEmail =
      String(email)
        .trim()
        .toLowerCase();

    const normalizedPhone =
      String(phone).trim();


    /* -----------------------------------------------------
       BASIC PASSWORD VALIDATION
    ----------------------------------------------------- */

    if (String(password).length < 6) {

      return res.status(400).json({

        success: false,

        message:
          "Password must contain at least 6 characters",

      });
    }


    /* -----------------------------------------------------
       CHECK DUPLICATE EMAIL
    ----------------------------------------------------- */

    const existingEmail =
      await User.findOne({
        email: normalizedEmail,
      });

    if (existingEmail) {

      return res.status(409).json({

        success: false,

        message:
          "An account with this email already exists",

      });
    }


    /* -----------------------------------------------------
       CHECK DUPLICATE PHONE
    ----------------------------------------------------- */

    const existingPhone =
      await User.findOne({
        phone: normalizedPhone,
      });

    if (existingPhone) {

      return res.status(409).json({

        success: false,

        message:
          "An account with this phone number already exists",

      });
    }


    /* -----------------------------------------------------
       HASH PASSWORD

       IMPORTANT:
       User.js does NOT hash passwords automatically.
    ----------------------------------------------------- */

    const hashedPassword =
      await bcrypt.hash(
        String(password),
        10
      );


    /* -----------------------------------------------------
       CREATE OFFICER
    ----------------------------------------------------- */

    const officer =
      new User({

        name:
          normalizedName,

        displayName:
          normalizedName,

        email:
          normalizedEmail,

        phone:
          normalizedPhone,

        password:
          hashedPassword,

        role:
          "officer",

        isVerified:
          true,

      });


    /* -----------------------------------------------------
       SAVE
    ----------------------------------------------------- */

    await officer.save();


    /* -----------------------------------------------------
       SAFE RESPONSE
       PASSWORD IS NOT RETURNED
    ----------------------------------------------------- */

    return res.status(201).json({

      success: true,

      message:
        "Officer account created successfully",

      officer:
        safeUser(officer),

    });

  } catch (error) {

    console.error(
      "CREATE OFFICER ERROR:",
      error.message
    );

    return res.status(500).json({

      success: false,

      message:
        "Failed to create officer",

      error:
        error.message,

    });
  }
};


/* =========================================================
   UPDATE USER ROLE
   PUT /api/admin/users/:id

   Body:
   {
      "role": "user"
   }

   or

   {
      "role": "officer"
   }

   or

   {
      "role": "admin"
   }
========================================================= */

export const updateUserRole = async (
  req,
  res
) => {

  try {

    const { id } =
      req.params;

    const { role, status } = req.body;


    /* -----------------------------------------------------
       ALLOWED ROLES
    ----------------------------------------------------- */

    const allowedRoles = [
      "user",
      "officer",
      "admin",
    ];


    if (!allowedRoles.includes(role)) {
  return res.status(400).json({ success: false, message: "Invalid role" });
}

const allowedStatuses = ["active", "blocked"];

if (status !== undefined && !allowedStatuses.includes(status)) {
  return res.status(400).json({ success: false, message: "Invalid status" });
}


    /* -----------------------------------------------------
       FIND ACCOUNT
    ----------------------------------------------------- */

    const user =
      await User.findById(id);

    if (!user) {

      return res.status(404).json({

        success: false,

        message:
          "User account not found",

      });
    }


    /* -----------------------------------------------------
       PREVENT ADMIN FROM CHANGING THEIR OWN ROLE
    ----------------------------------------------------- */

    const loggedInAdminId =
      req.user?.id ||
      req.user?._id;


    if (
      loggedInAdminId &&
      String(user._id) ===
        String(loggedInAdminId)
    ) {

      return res.status(400).json({

        success: false,

        message:
          "You cannot change your own admin role",

      });
    }


    /* -----------------------------------------------------
       UPDATE ROLE
    ----------------------------------------------------- */

    user.role = role;

if (status !== undefined) {
  user.status = status;
}

await user.save();


    /* -----------------------------------------------------
       RESPONSE
    ----------------------------------------------------- */

    return res.status(200).json({

      success: true,

      message:
        "User role updated successfully",

      user:
        safeUser(user),

    });

  } catch (error) {

    console.error(
      "UPDATE ROLE ERROR:",
      error.message
    );

    return res.status(500).json({

      success: false,

      message:
        "Failed to update user role",

      error:
        error.message,

    });
  }
};


/* =========================================================
   DELETE USER
   DELETE /api/admin/users/:id
========================================================= */

export const deleteUser = async (
  req,
  res
) => {

  try {

    const { id } =
      req.params;


    /* -----------------------------------------------------
       FIND ACCOUNT
    ----------------------------------------------------- */

    const user =
      await User.findById(id);

    if (!user) {

      return res.status(404).json({

        success: false,

        message:
          "User account not found",

      });
    }


    /* -----------------------------------------------------
       PREVENT SELF DELETE
    ----------------------------------------------------- */

    const loggedInAdminId =
      req.user?.id ||
      req.user?._id;


    if (
      loggedInAdminId &&
      String(user._id) ===
        String(loggedInAdminId)
    ) {

      return res.status(400).json({

        success: false,

        message:
          "You cannot delete your own admin account",

      });
    }


    /* -----------------------------------------------------
       DELETE
    ----------------------------------------------------- */

    await User.findByIdAndDelete(id);


    /* -----------------------------------------------------
       RESPONSE
    ----------------------------------------------------- */

    return res.status(200).json({

      success: true,

      message:
        "User account deleted successfully",

      deletedUserId:
        id,

    });

  } catch (error) {

    console.error(
      "DELETE USER ERROR:",
      error.message
    );

    return res.status(500).json({

      success: false,

      message:
        "Failed to delete user",

      error:
        error.message,

    });
  }
};














export const getAnalytics = async (req, res) => {
  try {
    const processedDir = path.join(
      process.cwd(),
      "python",
      "processed_data",
      "step100_real_sentinel2"
    );

    const summaryFiles = fs.existsSync(processedDir)
      ? fs
          .readdirSync(processedDir)
          .filter(
            (file) =>
              file.endsWith("_full_roi_sargassum_summary.json") &&
              file !== "S2C_latest_full_roi_sargassum_summary.json"
          )
      : [];

    const historyMap = new Map();

    for (const file of summaryFiles) {
      const filePath = path.join(processedDir, file);

      try {
        const summary = JSON.parse(
          fs.readFileSync(filePath, "utf8")
        );

        const sceneDate = summary.scene_date
          ? String(summary.scene_date)
          : null;

        if (!sceneDate) {
          continue;
        }

        historyMap.set(sceneDate, {
          date: sceneDate,
          detections:
            Number(summary.sargassum_pixels) || 0,
          blooms:
            Number(summary.patches_with_sargassum) || 0,
          processedPatches:
            Number(summary.processed_complete_patches) || 0,
        });
      } catch (fileError) {
        console.error(
          `ANALYTICS SUMMARY READ ERROR (${file}):`,
          fileError.message
        );
      }
    }

    const latestPath = path.join(
      processedDir,
      "S2C_latest_full_roi_sargassum_summary.json"
    );

    let latestSummary = {};

    if (fs.existsSync(latestPath)) {
      latestSummary = JSON.parse(
        fs.readFileSync(latestPath, "utf8")
      );

      const latestSceneDate = latestSummary.scene_date
        ? String(latestSummary.scene_date)
        : null;

      if (latestSceneDate) {
        historyMap.set(latestSceneDate, {
          date: latestSceneDate,
          detections:
            Number(latestSummary.sargassum_pixels) || 0,
          blooms:
            Number(latestSummary.patches_with_sargassum) || 0,
          processedPatches:
            Number(
              latestSummary.processed_complete_patches
            ) || 0,
        });
      }
    }

    const history = Array.from(historyMap.values()).sort(
      (a, b) =>
        String(a.date).localeCompare(
          String(b.date)
        )
    );

    return res.status(200).json({
      success: true,

      dailyDetections:
        Number(latestSummary.sargassum_pixels) || 0,

      apiRequests: Number(req.app.locals.apiRequestCount) || 0,

      monthlyBlooms:
        Number(latestSummary.patches_with_sargassum) || 0,

      sceneDate:
        latestSummary.scene_date || null,

      processedPatches:
        Number(
          latestSummary.processed_complete_patches
        ) || 0,

      history,
    });
  } catch (error) {
    console.error("GET ANALYTICS ERROR:", error);

    return res.status(500).json({
      success: false,
      message: "Failed to load analytics.",
    });
  }
};









