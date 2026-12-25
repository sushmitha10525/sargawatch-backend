import Report from "../models/Report.js";
import Officer from "../models/Officer.js";
import Otp from "../models/Otp.js"; // OTP schema
import ResetToken from "../models/ResetToken.js"; // Reset token schema
import jwt from "jsonwebtoken";
import bcrypt from "bcryptjs";
import { officerTransporter, sendOtpEmail, sendResetEmail } from "../utils/mailer.js"; // ✅ fixed path

// Officer login (password + OTP fallback)
export const officerLogin = async (req, res) => {
  const { email, password } = req.body;
  try {
    const officer = await Officer.findOne({ email });
    if (!officer) return res.status(404).json({ message: "Officer not found" });

    const isMatch = await bcrypt.compare(password, officer.password);
    if (!isMatch) {
      // Wrong password → generate OTP
      const otp = Math.floor(100000 + Math.random() * 900000).toString();
      const expiresAt = new Date(Date.now() + 5 * 60 * 1000); // 5 minutes expiry

      await Otp.create({ email, otp, expiresAt });
      await sendOtpEmail(email, otp, "Officer");

      return res.status(400).json({
        message: "Invalid password. OTP sent to officer email.",
        otpSent: true,
      });
    }

    const token = jwt.sign(
      { id: officer._id, role: "officer" },
      process.env.JWT_SECRET,
      { expiresIn: "1h" }
    );

    res.json({ message: "Login successful", token, role: "officer" });
  } catch (err) {
    console.error("Officer login error:", err);
    res.status(500).json({ message: "Server error" });
  }
};

// Verify Officer OTP
export const verifyOfficerOtp = async (req, res) => {
  const { email, otp } = req.body;
  try {
    const record = await Otp.findOne({ email, otp });
    if (!record) return res.status(401).json({ message: "Invalid or expired OTP" });

    if (record.expiresAt < new Date()) {
      return res.status(401).json({ message: "OTP expired" });
    }

    const officer = await Officer.findOne({ email });
    if (!officer) return res.status(404).json({ message: "Officer not found" });

    // Clear OTP after use
    await Otp.deleteMany({ email });

    const token = jwt.sign(
      { id: officer._id, role: "officer" },
      process.env.JWT_SECRET,
      { expiresIn: "1h" }
    );

    res.json({ message: "Login successful via OTP", token, role: "officer" });
  } catch (err) {
    console.error("Verify OTP error:", err);
    res.status(500).json({ message: "Server error" });
  }
};

// Request Officer Password Reset
export const requestOfficerReset = async (req, res) => {
  const { email } = req.body;
  try {
    const officer = await Officer.findOne({ email });
    if (!officer) return res.status(404).json({ message: "Officer not found" });

    const token = jwt.sign({ id: officer._id }, process.env.JWT_SECRET, { expiresIn: "15m" });
    const expiresAt = new Date(Date.now() + 15 * 60 * 1000);

    await ResetToken.create({ officerId: officer._id, token, expiresAt });

    const resetLink = `http://localhost:3000/officer/reset-password/${token}`;
    await sendResetEmail(email, resetLink);

    res.json({ message: "Password reset link sent to officer email" });
  } catch (err) {
    console.error("Request reset error:", err);
    res.status(500).json({ message: "Failed to send reset link" });
  }
};

// Reset Officer Password
export const resetOfficerPassword = async (req, res) => {
  const { token, newPassword } = req.body;
  try {
    const record = await ResetToken.findOne({ token });
    if (!record || record.used || record.expiresAt < new Date()) {
      return res.status(401).json({ message: "Invalid or expired token" });
    }

    const decoded = jwt.verify(token, process.env.JWT_SECRET);
    const officer = await Officer.findById(decoded.id);
    if (!officer) return res.status(404).json({ message: "Officer not found" });

    const hashedPassword = await bcrypt.hash(newPassword, 10);
    officer.password = hashedPassword;
    await officer.save();

    // Mark token as used
    record.used = true;
    await record.save();

    res.json({ message: "Password reset successful" });
  } catch (err) {
    console.error("Reset password error:", err);
    res.status(500).json({ message: "Invalid or expired token" });
  }
};

// Officer dashboard
export const officerDashboard = (req, res) => {
  res.json({ message: "Welcome Officer Dashboard", user: req.user });
};

// Report incident
export const reportIncident = async (req, res) => {
  try {
    const { description, location } = req.body;
    const report = new Report({
      officerId: req.user._id,
      description,
      location,
      status: "open",
      createdAt: new Date(),
    });
    await report.save();
    res.json({ message: "Incident report submitted", report });
  } catch (err) {
    console.error("Report incident error:", err);
    res.status(500).json({ error: "Failed to submit report", details: err.message });
  }
};

// Send alert (uses officer Gmail)
export const sendAlert = async (req, res) => {
  try {
    const { email, message } = req.body;

    await officerTransporter.sendMail({
      from: process.env.OFFICER_EMAIL,
      to: email,
      subject: "Emergency Alert",
      text: message,
    });

    res.json({ message: `Alert sent to ${email}`, content: message });
  } catch (err) {
    console.error("Send alert error:", err);
    res.status(500).json({ error: "Failed to send alert", details: err.message });
  }
};
