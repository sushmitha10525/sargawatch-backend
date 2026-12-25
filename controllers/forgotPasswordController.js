import User from "../models/User.js";
import bcrypt from "bcryptjs";
import { sendMail } from "../utils/mailer.js";

// Generate OTP
const generateOtp = () => Math.floor(100000 + Math.random() * 900000).toString();

// Forgot password request
export const forgotPassword = async (req, res) => {
  try {
    const { identifier } = req.body; // email or phone
    const user = await User.findOne({ $or: [{ email: identifier }, { phone: identifier }] });
    if (!user) return res.status(404).json({ error: "User not found" });

    const otp = generateOtp();
    user.resetOtp = otp;
    await user.save();

    await sendMail(user.email, "Password Reset OTP", `Your OTP is ${otp}. It expires in 10 minutes.`);

    res.json({ message: "OTP sent to registered email" });
  } catch (err) {
    res.status(500).json({ error: "Failed to send OTP", details: err.message });
  }
};

// Reset password
export const resetPassword = async (req, res) => {
  try {
    const { identifier, otp, newPassword } = req.body;
    const user = await User.findOne({ $or: [{ email: identifier }, { phone: identifier }] });
    if (!user) return res.status(404).json({ error: "User not found" });

    if (user.resetOtp !== otp) return res.status(400).json({ error: "Invalid OTP" });

    user.password = await bcrypt.hash(newPassword, 10);
    user.resetOtp = null;
    await user.save();

    res.json({ message: "Password reset successful" });
  } catch (err) {
    res.status(500).json({ error: "Failed to reset password", details: err.message });
  }
};
