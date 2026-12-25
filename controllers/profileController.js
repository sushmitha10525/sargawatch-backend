import User from "../models/User.js";

// ---------------- GET PROFILE ----------------
export const getProfile = async (req, res) => {
  try {
    const user = await User.findById(req.user.id);
    if (!user) return res.status(404).json({ message: "User not found" });

    res.json({
      success: true,
      name: user.name,
      email: user.email,
      phone: user.phone,
      role: user.role,
      permanentAddress: user.permanentAddress,
      doorNo: user.doorNo,
      pincode: user.pincode,
      gender: user.gender
    });
  } catch (err) {
    console.error("Get profile error:", err);
    res.status(500).json({ message: "Server error" });
  }
};

// ---------------- UPDATE PROFILE ----------------
export const updateProfile = async (req, res) => {
  const { permanentAddress, doorNo, pincode, gender } = req.body;

  try {
    const user = await User.findByIdAndUpdate(
      req.user.id,
      { permanentAddress, doorNo, pincode, gender },
      { new: true }
    );

    if (!user) return res.status(404).json({ message: "User not found" });

    res.json({ success: true, user });
  } catch (err) {
    console.error("Update profile error:", err);
    res.status(500).json({ message: "Server error" });
  }
};
