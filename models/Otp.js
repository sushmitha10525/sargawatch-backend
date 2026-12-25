import mongoose from "mongoose";

const otpSchema = new mongoose.Schema({
  name: {
    type: String,
    required: true,
    trim: true,
  },
  email: {
    type: String,
    lowercase: true,
    trim: true,
  },
  phone: {
    type: String,
    trim: true,
    match: [/^(\+91)?0?[6-9]\d{9}$/, "Invalid phone format"], 
    // ✅ accepts: 9000000003, 09741238183, +919000000003
  },
  password: {
    type: String,
    required: true, // raw password stored temporarily, will be hashed later
  },
  otp: {
    type: String, // always store as string
    required: true,
  },
  verificationMethod: {
    type: String,
    enum: ["email", "phone"],
    required: true,
  },
  expiresAt: {
    type: Date,
    required: true,
  },
  createdAt: {
    type: Date,
    default: Date.now,
  },
});

// ✅ TTL index: auto-delete expired OTPs
otpSchema.index({ expiresAt: 1 }, { expireAfterSeconds: 0 });

export default mongoose.model("Otp", otpSchema);
