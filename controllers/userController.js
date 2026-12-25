import Request from "../../models/Request.js";

// ✅ User dashboard
export const userDashboard = (req, res) => {
  res.json({ message: "Welcome User Dashboard", user: req.user });
};

// ✅ Request assistance
export const requestAssistance = async (req, res) => {
  try {
    const { issue, location } = req.body;
    const request = new Request({ userId: req.user._id, issue, location, status: "pending" });
    await request.save();
    res.json({ message: "Assistance request submitted", request });
  } catch (err) {
    res.status(500).json({ error: "Failed to submit request", details: err.message });
  }
};

// ✅ Login assistance request
export const loginAssistanceRequest = async (req, res) => {
  try {
    const { email, phone } = req.body;
    res.json({ message: "Login assistance request received", email, phone });
  } catch (err) {
    res.status(500).json({ error: "Failed to process assistance request", details: err.message });
  }
};
