import express from "express";
import FAQ from "../models/FAQ.js";
import Ticket from "../models/Ticket.js";
import Callback from "../models/Callback.js";
import { authenticate } from "../middleware/auth.js"; // ✅ fixed

const router = express.Router();

router.get("/faqs", async (req, res) => {
  try {
    const faqs = await FAQ.find().sort({ createdAt: -1 });
    res.json({ success: true, faqs });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

router.post("/tickets", authenticate, async (req, res) => {
  try {
    if (!req.body.message) {
      return res.status(400).json({ success: false, message: "Message is required" });
    }
    const ticket = new Ticket({ user: req.user.id, message: req.body.message });
    await ticket.save();
    res.json({ success: true, ticketId: ticket._id });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

router.post("/callback", authenticate, async (req, res) => {
  try {
    const callback = new Callback({ user: req.user.id });
    await callback.save();
    res.json({ success: true, callbackId: callback._id });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

export default router;
