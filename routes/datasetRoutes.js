import express from "express";
import { authenticate, authorizeRole } from "../middleware/auth.js";

import {
  getDatasets,
  createDataset,
  getDataset,
  deleteDataset,
} from "../controllers/datasetController.js";

const router = express.Router();

router.get(
  "/",
  authenticate,
  authorizeRole("admin"),
  getDatasets
);

router.post(
  "/",
  authenticate,
  authorizeRole("admin"),
  createDataset
);

router.get(
  "/:id",
  authenticate,
  authorizeRole("admin"),
  getDataset
);

router.delete(
  "/:id",
  authenticate,
  authorizeRole("admin"),
  deleteDataset
);

export default router;
