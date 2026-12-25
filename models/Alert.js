import mongoose from "mongoose";

const alertSchema = new mongoose.Schema(
  {
    title: {
      type: String,
      required: true,
      trim: true,
      maxlength: 120,
    },
    message: {
      type: String,
      required: true,
      trim: true,
      maxlength: 2000,
    },
    severity: {
      type: String,
      enum: ["info", "low", "moderate", "high", "critical"],
      default: "info",
    },
    audience: {
      type: String,
      enum: ["all", "users", "officers"],
      default: "all",
    },
    status: {
      type: String,
      enum: ["draft", "sent"],
      default: "draft",
    },
    createdBy: {
      type: mongoose.Schema.Types.ObjectId,
      ref: "User",
      default: null,
    },
    sentAt: {
      type: Date,
      default: null,
    },
    recipientCount: {
      type: Number,
      default: 0,
    },
  },
  { timestamps: true }
);

const Alert = mongoose.models.Alert || mongoose.model("Alert", alertSchema);

export default Alert;
