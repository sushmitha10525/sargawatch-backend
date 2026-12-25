import express from "express";
import { authenticate } from "../middleware/auth.js";
import { requireFields } from "../middleware/validate.js";
import User from "../models/User.js";
import { randomBytes } from "crypto";   // ✅ Proper ES module import
import Alert from "../models/Alert.js";
const router = express.Router();

// ---------------- USER PROFILE ROUTES ----------------

// Get Profile
router.get("/get-profile", authenticate, async (req, res) => {
  try {
    const user = await User.findById(req.user.id).select("-password");
    if (!user) return res.status(404).json({ success: false, message: "User not found" });
    res.json({ success: true, user });
  } catch (err) {
    console.error("❌ Get profile error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Update Profile
router.put("/update-profile", authenticate, async (req, res) => {
  try {
    const updates = req.body;
    const user = await User.findByIdAndUpdate(req.user.id, updates, { new: true }).select("-password");
    if (!user) return res.status(404).json({ success: false, message: "User not found" });
    res.json({ success: true, user });
  } catch (err) {
    console.error("❌ Update profile error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Dashboard
router.get("/dashboard", authenticate, async (req, res) => {
  try {
    const user = await User.findById(req.user.id).select("-password");
    if (!user) return res.status(404).json({ success: false, message: "User not found" });
    res.json({
      success: true,
      dashboard: {
        welcomeMessage: `Welcome back, ${user.displayName || user.name}!`,
        profilePic: user.profilePic,
        role: user.role,
        lastUpdated: user.updatedAt,
      },
    });
  } catch (err) {
    console.error("❌ Dashboard error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// ---------------- SAVED ITEMS ROUTES ----------------

// Get saved items
router.get("/cast", authenticate, async (req, res) => {
  try {
    const user = await User.findById(req.user.id).select("savedItems");
    if (!user) return res.status(404).json({ success: false, message: "User not found" });
    res.json({ success: true, savedItems: user.savedItems });
  } catch (err) {
    console.error("❌ Cast error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Save new item
router.post("/save", authenticate, requireFields(["text", "date", "time"]), async (req, res) => {
  try {
    const { text, date, time } = req.body;
    const user = await User.findById(req.user.id);
    if (!user) return res.status(404).json({ success: false, message: "User not found" });

    user.savedItems.push({ text, date, time });
    await user.save();

    res.json({ success: true, message: "Item saved successfully", savedItems: user.savedItems });
  } catch (err) {
    console.error("❌ Save error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Update saved item
router.put("/save/:id", authenticate, async (req, res) => {
  try {
    const { text, date, time } = req.body;
    const user = await User.findById(req.user.id);
    if (!user) return res.status(404).json({ success: false, message: "User not found" });

    const item = user.savedItems.id(req.params.id);
    if (!item) return res.status(404).json({ success: false, message: "Item not found" });

    item.text = text;
    item.date = date;
    item.time = time;
    await user.save();

    res.json({ success: true, message: "Item updated successfully", savedItems: user.savedItems });
  } catch (err) {
    console.error("❌ Update error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Delete saved item
router.delete("/save/:id", authenticate, async (req, res) => {
  try {
    const user = await User.findById(req.user.id);
    if (!user) return res.status(404).json({ success: false, message: "User not found" });

    user.savedItems.pull({ _id: req.params.id });
    await user.save();

    res.json({ success: true, message: "Item deleted successfully", savedItems: user.savedItems });
  } catch (err) {
    console.error("❌ Delete error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// ---------------- SHARE ROUTES ----------------

// Get shareable payload
router.get("/share/:id", authenticate, async (req, res) => {
  try {
    const user = await User.findById(req.user.id);
    if (!user) return res.status(404).json({ success: false, message: "User not found" });

    const item = user.savedItems.id(req.params.id);
    if (!item) return res.status(404).json({ success: false, message: "Item not found" });

    res.json({ success: true, shareable: item });
  } catch (err) {
    console.error("❌ Share error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Log a share action
router.post("/share", authenticate, requireFields(["itemId", "platform", "url"]), async (req, res) => {
  try {
    const { itemId, platform, url, recipient } = req.body;
    const user = await User.findById(req.user.id);
    if (!user) return res.status(404).json({ success: false, message: "User not found" });

    user.sharedItems.push({ itemId, platform, url, recipient, sharedAt: new Date() });
    await user.save();

    res.json({ success: true, message: "Item shared successfully", sharedItems: user.sharedItems });
  } catch (err) {
    console.error("❌ Share error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// ---------------- DOWNLOADS ROUTES ----------------

// Get all downloads
router.get("/downloads", authenticate, async (req, res) => {
  try {
    const user = await User.findById(req.user.id).select("downloads");
    if (!user) return res.status(404).json({ success: false, message: "User not found" });
    res.json({ success: true, files: user.downloads });
  } catch (err) {
    console.error("❌ Get downloads error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Add a new download
router.post("/downloads", authenticate, requireFields(["name", "type", "size", "url"]), async (req, res) => {
  try {
    const { name, type, size, url } = req.body;
    const user = await User.findById(req.user.id);
    if (!user) return res.status(404).json({ success: false, message: "User not found" });

    user.downloads.push({ name, type, size, url });
    await user.save();

    res.json({ success: true, message: "File added successfully", files: user.downloads });
  } catch (err) {
    console.error("❌ Add download error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Clear all downloads
router.delete("/downloads/clear", authenticate, async (req, res) => {
  try {
    const user = await User.findById(req.user.id);
    if (!user) return res.status(404).json({ success: false, message: "User not found" });

    user.downloads = [];
    await user.save();

    res.json({ success: true, message: "All downloads cleared", files: [] });
  } catch (err) {
    console.error("❌ Clear downloads error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Rename a file
router.put("/downloads/:id", authenticate, async (req, res) => {
  try {
    const { name } = req.body;
    const user = await User.findById(req.user.id);
    if (!user) return res.status(404).json({ success: false, message: "User not found" });

    const file = user.downloads.id(req.params.id);
    if (!file) return res.status(404).json({ success: false, message: "File not found" });

    file.name = name;
    await user.save();

        res.json({ success: true, message: "File renamed successfully", file });
  } catch (err) {
    console.error("❌ Rename error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Delete single file
router.delete("/downloads/:id", authenticate, async (req, res) => {
  try {
    const user = await User.findById(req.user.id);
    if (!user) return res.status(404).json({ success: false, message: "User not found" });

    user.downloads.pull({ _id: req.params.id });
    await user.save();

    res.json({ success: true, message: "File deleted successfully", files: user.downloads });
  } catch (err) {
    console.error("❌ Delete error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// ---------------- FAVORITES ROUTES ----------------

// Get favorites
router.get("/favorites", authenticate, async (req, res) => {
  try {
    const user = await User.findById(req.user.id).select("favorites");
    if (!user) return res.status(404).json({ success: false, message: "User not found" });
    res.json({ success: true, favorites: user.favorites });
  } catch (err) {
    console.error("❌ Get favorites error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Add to favorites
router.post("/favorites", authenticate, requireFields(["name", "type", "url"]), async (req, res) => {
  try {
    const { name, type, url } = req.body;
    const user = await User.findById(req.user.id);
    if (!user) return res.status(404).json({ success: false, message: "User not found" });

    user.favorites.push({ name, type, url });
    await user.save();

    res.json({ success: true, message: "Added to favorites", favorites: user.favorites });
  } catch (err) {
    console.error("❌ Add favorite error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Clear all favorites
router.delete("/favorites/clear", authenticate, async (req, res) => {
  try {
    const user = await User.findById(req.user.id);
    if (!user) return res.status(404).json({ success: false, message: "User not found" });

    user.favorites = [];
    await user.save();

    res.json({ success: true, message: "All favorites cleared", favorites: [] });
  } catch (err) {
    console.error("❌ Clear favorites error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Delete favorite
router.delete("/favorites/:id", authenticate, async (req, res) => {
  try {
    const user = await User.findById(req.user.id);
    if (!user) return res.status(404).json({ success: false, message: "User not found" });

    user.favorites.pull({ _id: req.params.id });
    await user.save();

    res.json({ success: true, message: "Favorite removed", favorites: user.favorites });
  } catch (err) {
    console.error("❌ Delete favorite error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});
// ---------------- HISTORY ROUTES ----------------

// Get search history
router.get("/history", authenticate, async (req, res) => {
  try {
    const user = await User.findById(req.user.id).select("history");
    if (!user) return res.status(404).json({ success: false, message: "User not found" });
    res.json({ success: true, history: user.history });
  } catch (err) {
    console.error("❌ Get history error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Add search to history
router.post("/history", authenticate, requireFields(["query"]), async (req, res) => {
  try {
    const { query } = req.body;
    const user = await User.findById(req.user.id);
    if (!user) return res.status(404).json({ success: false, message: "User not found" });

    user.history.push({ query, date: new Date() });
    await user.save();

    res.json({ success: true, message: "Search added to history", history: user.history });
  } catch (err) {
    console.error("❌ Add history error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Clear all history
router.delete("/history/clear", authenticate, async (req, res) => {
  try {
    const user = await User.findById(req.user.id);
    if (!user) return res.status(404).json({ success: false, message: "User not found" });

    user.history = [];
    await user.save();

    res.json({ success: true, message: "All history cleared", history: [] });
  } catch (err) {
    console.error("❌ Clear history error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Delete single history entry
router.delete("/history/:id", authenticate, async (req, res) => {
  try {
    const user = await User.findById(req.user.id);
    if (!user) return res.status(404).json({ success: false, message: "User not found" });

    user.history.pull({ _id: req.params.id });
    await user.save();

    res.json({ success: true, message: "History entry removed", history: user.history });
  } catch (err) {
    console.error("❌ Delete history error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// ---------------- SETTINGS ROUTES ----------------

// Theme
router.post("/settings/theme", authenticate, async (req, res) => {
  try {
    const { theme } = req.body;
    const user = await User.findByIdAndUpdate(
      req.user.id,
      { "settings.theme": theme },
      { new: true }
    );
    if (!user) return res.status(404).json({ success: false, message: "User not found" });
    res.json({ success: true, theme: user.settings.theme });
  } catch (err) {
    console.error("❌ Theme update error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Email alerts
router.post("/settings/email-alerts", authenticate, async (req, res) => {
  try {
    const { enabled } = req.body;
    const user = await User.findByIdAndUpdate(
      req.user.id,
      { "settings.emailAlerts": enabled },
      { new: true }
    );
    if (!user) return res.status(404).json({ success: false, message: "User not found" });
    res.json({ success: true, emailAlerts: user.settings.emailAlerts });
  } catch (err) {
    console.error("❌ Email alerts update error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Two-factor authentication
router.post("/settings/2fa", authenticate, async (req, res) => {
  try {
    const { enabled } = req.body;
    const user = await User.findByIdAndUpdate(
      req.user.id,
      { "settings.twoFAEnabled": enabled },
      { new: true }
    );
    if (!user) return res.status(404).json({ success: false, message: "User not found" });
    res.json({ success: true, twoFAEnabled: user.settings.twoFAEnabled });
  } catch (err) {
    console.error("❌ 2FA update error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// ---------------- ACCOUNT ROUTES ----------------

import bcrypt from "bcryptjs";

// Change password
router.post("/change-password", authenticate, async (req, res) => {
  try {
    const { current, newPass } = req.body;
    const user = await User.findById(req.user.id);
    if (!user) return res.status(404).json({ success: false, message: "User not found" });

    const isMatch = await bcrypt.compare(current, user.password);
    if (!isMatch) return res.status(400).json({ success: false, message: "Current password incorrect" });

    user.password = await bcrypt.hash(newPass, 10);
    await user.save();

    res.json({ success: true, message: "Password updated successfully" });
  } catch (err) {
    console.error("❌ Change password error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Account recovery
router.post("/recover", async (req, res) => {
  try {
    const { contact } = req.body;
    // TODO: implement email/SMS sending logic
    res.json({ success: true, message: `Recovery link sent to ${contact}` });
  } catch (err) {
    console.error("❌ Recovery error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});

// Delete account
router.delete("/delete", authenticate, async (req, res) => {
  try {
    const user = await User.findByIdAndDelete(req.user.id);
    if (!user) return res.status(404).json({ success: false, message: "User not found" });
    res.json({ success: true, message: "Account deleted successfully" });
  } catch (err) {
    console.error("❌ Delete account error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});
// ---------------- PASSKEY ROUTES ----------------

// Generate a new passkey (user must be logged in)
router.post("/generate-passkey", authenticate, async (req, res) => {
  try {
    const rawPasskey = randomBytes(16).toString("hex");   // ✅ now defined
    const hashedPasskey = await bcrypt.hash(rawPasskey, 10);

    const user = await User.findByIdAndUpdate(
      req.user.id,
      { passkey: hashedPasskey },
      { returnDocument: "after" }   // ✅ replaces deprecated new:true
    );

    if (!user) return res.status(404).json({ success: false, message: "User not found" });

    res.json({ success: true, passkey: rawPasskey });
  } catch (err) {
    console.error("❌ Generate passkey error:", err);
    res.status(500).json({ success: false, message: err.message });
  }
});
// Get sent notifications intended for users
router.get("/notifications", authenticate, async (req, res) => {
  try {
    const alerts = await Alert.find({
      status: "sent",
      audience: { $in: ["all", "users"] },
    })
      .select("title message severity audience sentAt createdAt")
      .sort({ createdAt: -1 })
      .lean();

    return res.json({
      success: true,
      notifications: alerts,
    });
  } catch (error) {
    console.error("GET USER NOTIFICATIONS ERROR:", error.message);

    return res.status(500).json({
      success: false,
      message: "Failed to load notifications.",
    });
  }
});

// ---------------- EXPORT ROUTER ----------------
export default router;
