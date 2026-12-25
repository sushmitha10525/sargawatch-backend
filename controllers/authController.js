import bcrypt from "bcryptjs";
import jwt from "jsonwebtoken";
import User from "../models/User.js";
import { sendOtpEmail, sendResetEmail } from "../utils/mailer.js"; //  use both

// ---------------- Generate JWT ----------------
const generateToken = (id, role) => {
  return jwt.sign({ id, role }, process.env.JWT_SECRET, { expiresIn: "24h" });
};

// ---------------- ADMIN LOGIN ----------------
export const adminLogin = async (req, res) => {
  const { email, password } = req.body;

  try {
    const admin = await User.findOne({ email, role: "admin" });
    if (!admin) return res.status(404).json({ message: "Admin account not found" });

    const isMatch = await bcrypt.compare(password, admin.password);
    if (!isMatch) {
      const otp = Math.floor(100000 + Math.random() * 900000).toString();
      admin.otp = otp;
      admin.otpExpiry = new Date(Date.now() + 5 * 60 * 1000);
      await admin.save();

      await sendOtpEmail(admin.email, otp, "Admin");
      return res.status(401).json({ message: "Wrong password. OTP sent to admin email." });
    }

    const token = generateToken(admin._id, "admin");
    res.json({
      success: true,
      token,
      role: "admin",
      name: admin.name,
      email: admin.email,
      phone: admin.phone,
      permanentAddress: admin.permanentAddress,
      doorNo: admin.doorNo,
      pincode: admin.pincode,
      gender: admin.gender
    });
  } catch (err) {
    console.error("Admin login error:", err);
    res.status(500).json({ message: "Server error" });
  }
};

// ---------------- OFFICER LOGIN ----------------
export const officerLogin = async (req, res) => {
  const { email, password } = req.body;

  try {
    const officer = await User.findOne({ email, role: "officer" });
    if (!officer) return res.status(404).json({ message: "Officer account not found" });

    const isMatch = await bcrypt.compare(password, officer.password);
    if (!isMatch) {
      const otp = Math.floor(100000 + Math.random() * 900000).toString();
      officer.otp = otp;
      officer.otpExpiry = new Date(Date.now() + 5 * 60 * 1000);
      await officer.save();

      await sendOtpEmail(officer.email, otp, "Officer");
      return res.status(401).json({ message: "Wrong password. OTP sent to officer email." });
    }

    const token = generateToken(officer._id, "officer");
    res.json({
      success: true,
      token,
      role: "officer",
      name: officer.name,
      email: officer.email,
      phone: officer.phone,
      permanentAddress: officer.permanentAddress,
      doorNo: officer.doorNo,
      pincode: officer.pincode,
      gender: officer.gender
    });
  } catch (err) {
    console.error("Officer login error:", err);
    res.status(500).json({ message: "Server error" });
  }
};

// ---------------- USER LOGIN ----------------
export const userLogin = async (req, res) => {
  const { email, password } = req.body;

  try {
    const user = await User.findOne({ email, role: "user" });
    if (!user) return res.status(404).json({ message: "No account found. Please register." });

    if (String(user.status || "active").toLowerCase() === "blocked") {
      return res.status(403).json({
        success: false,
        message: "Your account has been blocked. Please contact an administrator.",
      });
    }

    const isMatch = await bcrypt.compare(password, user.password);
    if (!isMatch) {
      const otp = Math.floor(100000 + Math.random() * 900000).toString();
      user.otp = otp;
      user.otpExpiry = new Date(Date.now() + 5 * 60 * 1000);
      await user.save();

      await sendOtpEmail(user.email, otp, "User");
      return res.status(401).json({ message: "Wrong password. OTP sent to your email." });
    }

    const token = generateToken(user._id, "user");
    res.json({
      success: true,
      token,
      role: "user",
      name: user.name,
      email: user.email,
      phone: user.phone,
      permanentAddress: user.permanentAddress,
      doorNo: user.doorNo,
      pincode: user.pincode,
      gender: user.gender
    });
  } catch (err) {
    console.error("User login error:", err);
    res.status(500).json({ message: "Server error" });
  }
};

// ---------------- VERIFY OTP ----------------
export const verifyOtp = async (req, res) => {
  const { email, otp } = req.body;

  try {
    const user = await User.findOne({ email });
    if (!user) return res.status(404).json({ message: "Account not found" });

    if (!user.otp || !user.otpExpiry) return res.status(400).json({ message: "No OTP generated" });
    if (user.otp !== otp) return res.status(401).json({ message: "Invalid OTP" });
    if (user.otpExpiry < new Date()) return res.status(401).json({ message: "OTP expired" });

    user.otp = null;
    user.otpExpiry = null;
    await user.save();

    const token = generateToken(user._id, user.role);
    res.json({
      success: true,
      token,
      role: user.role,
      name: user.name,
      email: user.email,
      phone: user.phone,
      permanentAddress: user.permanentAddress,
      doorNo: user.doorNo,
      pincode: user.pincode,
      gender: user.gender
    });
  } catch (err) {
    console.error("Verify OTP error:", err);
    res.status(500).json({ message: "Server error" });
  }
};

// ---------------- REQUEST PASSWORD RESET ----------------
export const requestPasswordReset = async (req, res) => {
  const { email } = req.body;

  try {
    const user = await User.findOne({ email });
    if (!user) return res.status(404).json({ message: "Account not found" });

    const resetToken = jwt.sign({ id: user._id }, process.env.JWT_SECRET, { expiresIn: "15m" });
    const resetLink = `http://localhost:3000/reset-password/${resetToken}`;

    try {
      await sendResetEmail(user.email, resetLink); //  use reset email sender
      res.json({ message: "Password reset link sent to your email." });
    } catch (mailErr) {
      console.error("Mailer error:", mailErr);
      res.status(500).json({ message: "Error sending reset link" });
    }
  } catch (err) {
    console.error("Request reset error:", err);
    res.status(500).json({ message: "Server error" });
  }
};

// ---------------- RESET PASSWORD ----------------
export const resetPassword = async (req, res) => {
  const { token, newPassword } = req.body;

  try {
    const decoded = jwt.verify(token, process.env.JWT_SECRET);
    const user = await User.findById(decoded.id);
    if (!user) return res.status(404).json({ message: "Account not found" });

    const hashedPassword = await bcrypt.hash(newPassword, 10);
    user.password = hashedPassword;
    await user.save();

    res.json({ message: "Password reset successful" });
  } catch (err) {
    console.error("Reset password error:", err);
    res.status(500).json({ message: "Invalid or expired token" });
  }
};



