import rateLimit from "express-rate-limit";

// ✅ Limit login attempts
export const loginLimiter = rateLimit({
  windowMs: 15 * 60 * 1000,
  max: 10,
  message: { error: "Too many login attempts, try again later." }
});

// ✅ Limit OTP requests
export const otpLimiter = rateLimit({
  windowMs: 15 * 60 * 1000,
  max: 5,
  message: { error: "Too many OTP requests, try again later." }
});
