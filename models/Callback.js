import mongoose from "mongoose";

const callbackSchema = new mongoose.Schema({
  user: { type: mongoose.Schema.Types.ObjectId, ref: "User" },
  createdAt: { type: Date, default: Date.now }
});

// ✅ Prevent OverwriteModelError
export default mongoose.models.Callback || mongoose.model("Callback", callbackSchema);
