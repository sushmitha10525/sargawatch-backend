import { generateReport } from "../controllers/reportController.js";
import express from "express";
import {
  getAlerts,
  createAlert,
  sendAlert,
  getAlertThresholds,
  updateAlertThresholds,
} from "../controllers/alertController.js";
import { authenticate, authorizeRole } from "../middleware/auth.js";
import { getApiStatuses, getApiStatus } from "../controllers/apiStatusController.js";
import { requireFields } from "../middleware/validate.js";

import {
  createOfficer,
  createUser,
  adminDashboard,
  updateUserRole,
  deleteUser,
  getAnalytics,
} from "../controllers/adminController.js";

import {
  getSystemStatus,
  updateSystemStatus,
} from "../controllers/systemController.js";

const router = express.Router();

/* =========================================================
   ADMIN ROUTES
   ALL ROUTES REQUIRE:
   1. Authentication
   2. Admin role
========================================================= */


/* =========================================================
   ADMIN DASHBOARD
   GET /api/admin/dashboard
========================================================= */

router.get(
  "/dashboard",
  authenticate,
  authorizeRole("admin"),
  adminDashboard
);




router.get(
  "/analytics",
  authenticate,
  authorizeRole("admin"),
  getAnalytics
);

/* =========================================================
   CREATE OFFICER
   POST /api/admin/create-officer
========================================================= */

router.post(
  "/create-officer",
  authenticate,
  authorizeRole("admin"),
  requireFields([
    "email",
    "phone",
    "password",
  ]),
  createOfficer
);



router.post(
  "/users",
  authenticate,
  authorizeRole("admin"),
  requireFields([
    "name",
    "email",
    "phone",
    "password",
  ]),
  createUser
);
/* =========================================================
   UPDATE USER ROLE
   PUT /api/admin/users/:id
========================================================= */

router.put(
  "/users/:id",
  authenticate,
  authorizeRole("admin"),
  updateUserRole
);


/* =========================================================
   DELETE USER
   DELETE /api/admin/users/:id
========================================================= */

router.delete(
  "/users/:id",
  authenticate,
  authorizeRole("admin"),
  deleteUser
);



/* =========================================================
   SYSTEM CONTROLS
   GET /api/admin/system/status
========================================================= */

router.get(
  "/system/status",
  authenticate,
  authorizeRole("admin"),
  getSystemStatus
);


/* =========================================================
   SYSTEM CONTROLS
   PUT /api/admin/system/status
========================================================= */

router.put(
  "/system/status",
  authenticate,
  authorizeRole("admin"),
  updateSystemStatus
);


// Alert Management
router.get("/alerts", authenticate, authorizeRole("admin"), getAlerts);
router.post("/alerts", authenticate, authorizeRole("admin"), createAlert);
router.post("/alerts/:id/send", authenticate, authorizeRole("admin"), sendAlert);
router.get("/alerts/thresholds", authenticate, authorizeRole("admin"), getAlertThresholds);
router.put("/alerts/thresholds", authenticate, authorizeRole("admin"), updateAlertThresholds);
router.get(
  "/api-status",
  authenticate,
  authorizeRole("admin"),
  getApiStatuses
);

router.get(
  "/api-status/:provider",
  authenticate,
  authorizeRole("admin"),
  getApiStatus
);


router.post(
  "/reports/generate",
  authenticate,
  authorizeRole("admin"),
  generateReport
);

export default router;

