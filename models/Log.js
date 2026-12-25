import mongoose from "mongoose";

const logSchema = new mongoose.Schema({
  action: { type: String },
  userId: { type: mongoose.Schema.Types.ObjectId, ref: "User" },
  details: { type: String }
}, { timestamps: true });

export default mongoose.model("Log", logSchema);
