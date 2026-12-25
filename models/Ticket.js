import mongoose from "mongoose";

const ticketSchema = new mongoose.Schema({
  user: { type: mongoose.Schema.Types.ObjectId, ref: "User" },
  message: String,
  createdAt: { type: Date, default: Date.now }
});

// ✅ Prevent OverwriteModelError
export default mongoose.models.Ticket || mongoose.model("Ticket", ticketSchema);
