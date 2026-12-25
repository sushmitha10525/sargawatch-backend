import mongoose from "mongoose";

const reportSchema = new mongoose.Schema({
  officerId: { type: mongoose.Schema.Types.ObjectId, ref: "User" },
  description: { type: String, required: true },
  location: { type: String, required: true },
  status: { type: String, enum: ["open", "closed"], default: "open" }
}, { timestamps: true });

export default mongoose.model("Report", reportSchema);
