// validate.js

export const requireFields = (fields) => {
  return (req, res, next) => {
    // ✅ Check for missing fields
    const missing = fields.filter((f) => !req.body[f]);
    if (missing.length > 0) {
      return res.status(400).json({
        error: `Missing fields: ${missing.join(", ")}`,
      });
    }

    // ✅ Phone format validation
    if (req.body.phone) {
      // + followed by 10–15 digits (international format)
      const phoneRegex = /^\+\d{10,15}$/;
      if (!phoneRegex.test(req.body.phone.trim())) {
        return res.status(400).json({
          error:
            "Invalid phone number format. Use +<countrycode><number> (e.g., +919876543210)",
        });
      }
    }

    // ✅ Email format validation
    if (req.body.email) {
      const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
      if (!emailRegex.test(req.body.email.trim())) {
        return res.status(400).json({ error: "Invalid email format" });
      }
    }

    next();
  };
};
