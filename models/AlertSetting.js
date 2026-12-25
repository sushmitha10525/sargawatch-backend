import mongoose from "mongoose";

const alertSettingSchema = new mongoose.Schema(
  {
    key: {
      type: String,
      required: true,
      unique: true,
      default: "alerts",
    },
    thresholds: {
      low: { type: Number, default: 20, min: 0, max: 100 },
      moderate: { type: Number, default: 60, min: 0, max: 100 },
      high: { type: Number, default: 100, min: 0, max: 100 },
    },
    updatedBy: {
      type: mongoose.Schema.Types.ObjectId,
      ref: "User",
      default: null,
    },
  },
  { timestamps: true }
);

const AlertSetting =
  mongoose.models.AlertSetting ||
  mongoose.model("AlertSetting", alertSettingSchema);

export default AlertSetting;
