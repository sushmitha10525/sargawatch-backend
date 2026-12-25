import express from "express";
import bcrypt from "bcryptjs";
import jwt from "jsonwebtoken";
import passport from "../config/passport.js";

import User from "../models/User.js";
import Otp from "../models/Otp.js";
import { authenticate } from "../middleware/auth.js";
import {
    sendOtpEmail,
    sendWelcomeEmail
} from "../utils/mailer.js";

const router = express.Router();

// ==========================================================
// HELPER - NORMALIZE PHONE
// ==========================================================

function normalizePhone(phone) {

    if (!phone) {
        return null;
    }

    let normalized = String(phone).trim();

    normalized = normalized.replace(/\D/g, "");

    normalized = normalized.slice(-10);

    if (normalized.length !== 10) {
        return null;
    }

    return "+91" + normalized;
}

// ==========================================================
// HELPER - CREATE JWT
// ==========================================================

function createToken(user) {

    if (!process.env.JWT_SECRET) {
        throw new Error("JWT_SECRET is not configured in .env");
    }

    return jwt.sign(
        {
            id: user._id,
            role: user.role
        },
        process.env.JWT_SECRET,
        {
            expiresIn: "1h"
        }
    );
}

// ==========================================================
// TEST AUTH ROUTE
// ==========================================================

router.get("/test", (req, res) => {

    return res.json({
        success: true,
        message: "Authentication routes are working"
    });

});

// ==========================================================
// LOGIN
// POST /api/auth/login
// ==========================================================

router.post("/login", async (req, res) => {

    try {

        const {
            identifier,
            password
        } = req.body;

        console.log("======================================");
        console.log("LOGIN REQUEST RECEIVED");
        console.log("Identifier:", identifier);
        console.log("======================================");

        if (!identifier || !password) {

            return res.status(400).json({
                success: false,
                message: "Identifier and password required"
            });

        }

        const rawIdentifier = String(identifier).trim();

        const isEmail = rawIdentifier.includes("@");

        const normalizedEmail = isEmail
            ? rawIdentifier.toLowerCase()
            : null;

        const normalizedPhone = !isEmail
            ? normalizePhone(rawIdentifier)
            : null;

        let user = null;

        if (normalizedEmail) {

            user = await User.findOne({
                email: normalizedEmail
            });

        } else if (normalizedPhone) {

            user = await User.findOne({
                phone: normalizedPhone
            });

        }

        if (!user) {

            console.log("LOGIN FAILED: USER NOT FOUND");

            return res.status(404).json({
                success: false,
                message: "User not found"
            });

        }

        console.log("User found:", user.email);

        if (String(user.status || "active").toLowerCase() === "blocked") {

            console.log("LOGIN BLOCKED:", user.email);

            return res.status(403).json({
                success: false,
                message: "Your account has been blocked. Please contact an administrator."
            });

        }
        if (!user.password) {

            return res.status(500).json({
                success: false,
                message: "User password is not configured"
            });

        }

        const isMatch = await bcrypt.compare(
            password,
            user.password
        );

        if (!isMatch) {

            console.log("LOGIN FAILED: INVALID PASSWORD");

            return res.status(401).json({
                success: false,
                message: "Invalid password"
            });

        }

        const token = createToken(user);

        console.log("LOGIN SUCCESS:", user.email);

        return res.json({

            success: true,

            message: "Login successful",

            token,

            role: user.role || "user",

            identifier:
                normalizedEmail ||
                normalizedPhone

        });

    } catch (err) {

        console.error(
            "LOGIN ERROR:",
            err
        );

        return res.status(500).json({

            success: false,

            message: "Login error",

            error: err.message

        });

    }

});

// ==========================================================
// PRE SIGNUP
// POST /api/auth/pre-signup
// ==========================================================

router.post("/pre-signup", async (req, res) => {

    try {

        const {
            name,
            email,
            phone,
            password,
            verificationMethod
        } = req.body;

        if (
            !name ||
            !email ||
            !phone ||
            !password
        ) {

            return res.status(400).json({

                success: false,

                message:
                    "Name, email, phone and password required"

            });

        }

        const normalizedEmail =
            email.trim().toLowerCase();

        const normalizedPhone =
            normalizePhone(phone);

        if (!normalizedPhone) {

            return res.status(400).json({

                success: false,

                message:
                    "Enter a valid 10-digit Indian phone number"

            });

        }

        // Check email separately

        const emailExists =
            await User.findOne({
                email: normalizedEmail
            });

        if (emailExists) {

            return res.status(400).json({

                success: false,

                message:
                    "Email already registered"

            });

        }

        // Check phone separately

        const phoneExists =
            await User.findOne({
                phone: normalizedPhone
            });

        if (phoneExists) {

            return res.status(400).json({

                success: false,

                message:
                    "Phone number already registered"

            });

        }

        const otp =
            Math.floor(
                100000 +
                Math.random() * 900000
            ).toString();

        await Otp.updateOne(

            {
                email: normalizedEmail
            },

            {
                name,

                email:
                    normalizedEmail,

                phone:
                    normalizedPhone,

                password,

                otp,

                verificationMethod:
                    verificationMethod || "email",

                expiresAt:
                    new Date(
                        Date.now() +
                        5 * 60 * 1000
                    )

            },

            {
                upsert: true
            }

        );

        if (
            verificationMethod === "phone"
        ) {

            console.log(
                `OTP ${otp} generated for ${normalizedPhone}`
            );

        } else {

            await sendOtpEmail(
                normalizedEmail,
                otp,
                name
            );

        }

        console.log(
            "Signup OTP generated:",
            otp
        );

        return res.json({

            success: true,

            message:
                "OTP sent. Please verify to complete signup."

        });

    } catch (err) {

        console.error(
            "PRE SIGNUP ERROR:",
            err
        );

        return res.status(500).json({

            success: false,

            message:
                "Pre-Signup error",

            error:
                err.message

        });

    }

});

// ==========================================================
// FINAL SIGNUP
// POST /api/auth/final-signup
// ==========================================================

router.post("/final-signup", async (req, res) => {

    try {

        const {
            email,
            phone,
            otp
        } = req.body;

        if (!otp) {

            return res.status(400).json({

                success: false,

                message: "OTP required"

            });

        }

        const normalizedEmail =
            email
                ? email.trim().toLowerCase()
                : null;

        const normalizedPhone =
            phone
                ? normalizePhone(phone)
                : null;

        const conditions = [];

        if (normalizedEmail) {

            conditions.push({
                email: normalizedEmail
            });

        }

        if (normalizedPhone) {

            conditions.push({
                phone: normalizedPhone
            });

        }

        const record =
            await Otp.findOne({

                otp: otp.trim(),

                $or: conditions

            });

        if (
            !record ||
            record.expiresAt < new Date()
        ) {

            return res.status(400).json({

                success: false,

                message:
                    "Invalid or expired OTP"

            });

        }

        const hashedPassword =
            await bcrypt.hash(
                record.password,
                10
            );

        const newUser =
            new User({

                name:
                    record.name,

                email:
                    record.email,

                phone:
                    normalizePhone(
                        record.phone
                    ),

                password:
                    hashedPassword,

                role:
                    "user",

                isVerified:
                    true

            });

        await newUser.save();

        await Otp.deleteOne({
            _id: record._id
        });

        try {

            await sendWelcomeEmail(
                newUser.email,
                newUser.name
            );

        } catch (mailError) {

            console.error(
                "Welcome email error:",
                mailError.message
            );

        }

        return res.json({

            success: true,

            message:
                "Account created and verified successfully!"

        });

    } catch (err) {

        console.error(
            "FINAL SIGNUP ERROR:",
            err
        );

        return res.status(500).json({

            success: false,

            message:
                "Final-Signup error",

            error:
                err.message

        });

    }

});

// ==========================================================
// REQUEST OTP - FORGOT PASSWORD
// POST /api/auth/request-otp
// ==========================================================

router.post("/request-otp", async (req, res) => {

    try {

        const {
            identifier
        } = req.body;

        if (!identifier) {

            return res.status(400).json({

                success: false,

                message:
                    "Identifier required"

            });

        }

        const rawIdentifier =
            String(identifier).trim();

        const isEmail =
            rawIdentifier.includes("@");

        const normalizedEmail =
            isEmail
                ? rawIdentifier.toLowerCase()
                : null;

        const normalizedPhone =
            !isEmail
                ? normalizePhone(rawIdentifier)
                : null;

        let user = null;

        if (normalizedEmail) {

            user =
                await User.findOne({
                    email: normalizedEmail
                });

        } else {

            user =
                await User.findOne({
                    phone: normalizedPhone
                });

        }

        if (!user) {

            return res.status(404).json({

                success: false,

                message:
                    "User not found"

            });

        }

        const otp =
            Math.floor(
                100000 +
                Math.random() * 900000
            ).toString();

        await Otp.updateOne(

            {
                email:
                    user.email
            },

            {

                name:
                    user.name,

                email:
                    user.email,

                phone:
                    user.phone,

                password:
                    user.password,

                otp,

                verificationMethod:
                    isEmail
                        ? "email"
                        : "phone",

                expiresAt:
                    new Date(
                        Date.now() +
                        5 * 60 * 1000
                    )

            },

            {
                upsert: true
            }

        );

        if (isEmail) {

            await sendOtpEmail(
                user.email,
                otp,
                user.name
            );

        } else {

            console.log(
                `Password OTP ${otp} generated for ${user.phone}`
            );

        }

        return res.json({

            success: true,

            message:
                "OTP sent successfully"

        });

    } catch (err) {

        console.error(
            "REQUEST OTP ERROR:",
            err
        );

        return res.status(500).json({

            success: false,

            message:
                "Error sending OTP",

            error:
                err.message

        });

    }

});

// ==========================================================
// VERIFY OTP
// POST /api/auth/verify-otp
// ==========================================================

router.post("/verify-otp", async (req, res) => {

    try {

        const {
            identifier,
            otp
        } = req.body;

        if (!identifier || !otp) {

            return res.status(400).json({

                success: false,

                message:
                    "Identifier and OTP required"

            });

        }

        const rawIdentifier =
            String(identifier).trim();

        const isEmail =
            rawIdentifier.includes("@");

        const normalizedEmail =
            isEmail
                ? rawIdentifier.toLowerCase()
                : null;

        const normalizedPhone =
            !isEmail
                ? normalizePhone(rawIdentifier)
                : null;

        let user = null;

        if (normalizedEmail) {

            user =
                await User.findOne({
                    email: normalizedEmail
                });

        } else {

            user =
                await User.findOne({
                    phone: normalizedPhone
                });

        }

        if (!user) {

            return res.status(404).json({

                success: false,

                message:
                    "User not found"

            });

        }

        const conditions = [];

        if (user.email) {

            conditions.push({
                email: user.email
            });

        }

        if (user.phone) {

            conditions.push({
                phone:
                    normalizePhone(
                        user.phone
                    )
            });

        }

        const record =
            await Otp.findOne({

                otp:
                    otp.trim(),

                $or:
                    conditions

            });

        if (
            !record ||
            record.expiresAt < new Date()
        ) {

            return res.status(400).json({

                success: false,

                message:
                    "Invalid or expired OTP"

            });

        }

        return res.json({

            success: true,

            message:
                "OTP verified successfully"

        });

    } catch (err) {

        console.error(
            "VERIFY OTP ERROR:",
            err
        );

        return res.status(500).json({

            success: false,

            message:
                "Error verifying OTP",

            error:
                err.message

        });

    }

});

// ==========================================================
// LOGIN WITH OTP
// POST /api/auth/login-with-otp
// ==========================================================

router.post(
    "/login-with-otp",
    async (req, res) => {

        try {

            const {
                identifier,
                otp
            } = req.body;

            if (!identifier || !otp) {

                return res.status(400).json({

                    success: false,

                    message:
                        "Identifier and OTP required"

                });

            }

            const rawIdentifier =
                String(identifier).trim();

            const isEmail =
                rawIdentifier.includes("@");

            const normalizedEmail =
                isEmail
                    ? rawIdentifier.toLowerCase()
                    : null;

            const normalizedPhone =
                !isEmail
                    ? normalizePhone(rawIdentifier)
                    : null;

            let user = null;

            if (normalizedEmail) {

                user =
                    await User.findOne({
                        email:
                            normalizedEmail
                    });

            } else {

                user =
                    await User.findOne({
                        phone:
                            normalizedPhone
                    });

            }

            if (!user) {

                return res.status(404).json({

                    success: false,

                    message:
                        "User not found"

                });

            }

            if (!user.isVerified) {

                return res.status(400).json({

                    success: false,

                    message:
                        "Account not verified"

                });

            }

            const conditions = [];

            if (user.email) {

                conditions.push({
                    email:
                        user.email
                });

            }

            if (user.phone) {

                conditions.push({
                    phone:
                        normalizePhone(
                            user.phone
                        )
                });

            }

            const record =
                await Otp.findOne({

                    otp:
                        otp.trim(),

                    $or:
                        conditions

                });

            if (
                !record ||
                record.expiresAt < new Date()
            ) {

                return res.status(400).json({

                    success: false,

                    message:
                        "Invalid or expired OTP"

                });

            }

            const token =
                createToken(user);

            await Otp.deleteOne({
                _id:
                    record._id
            });

            return res.json({

                success: true,

                message:
                    "OTP login successful",

                token,

                role:
                    user.role || "user"

            });

        } catch (err) {

            console.error(
                "LOGIN WITH OTP ERROR:",
                err
            );

            return res.status(500).json({

                success: false,

                message:
                    "Error logging in with OTP",

                error:
                    err.message

            });

        }

    }
);

// ==========================================================
// RESET PASSWORD
// POST /api/auth/reset-password
// ==========================================================

router.post(
    "/reset-password",
    async (req, res) => {

        try {

            const {
                identifier,
                otp,
                newPassword
            } = req.body;

            if (
                !identifier ||
                !otp ||
                !newPassword
            ) {

                return res.status(400).json({

                    success: false,

                    message:
                        "Identifier, OTP, and new password required"

                });

            }

            const rawIdentifier =
                String(identifier).trim();

            const isEmail =
                rawIdentifier.includes("@");

            const normalizedEmail =
                isEmail
                    ? rawIdentifier.toLowerCase()
                    : null;

            const normalizedPhone =
                !isEmail
                    ? normalizePhone(rawIdentifier)
                    : null;

            let user = null;

            if (normalizedEmail) {

                user =
                    await User.findOne({
                        email:
                            normalizedEmail
                    });

            } else {

                user =
                    await User.findOne({
                        phone:
                            normalizedPhone
                    });

            }

            if (!user) {

                return res.status(404).json({

                    success: false,

                    message:
                        "User not found"

                });

            }

            const conditions = [];

            if (user.email) {

                conditions.push({
                    email:
                        user.email
                });

            }

            if (user.phone) {

                conditions.push({
                    phone:
                        normalizePhone(
                            user.phone
                        )
                });

            }

            const record =
                await Otp.findOne({

                    otp:
                        otp.trim(),

                    $or:
                        conditions

                });

            if (
                !record ||
                record.expiresAt < new Date()
            ) {

                return res.status(400).json({

                    success: false,

                    message:
                        "Invalid or expired OTP"

                });

            }

            const hashedPassword =
                await bcrypt.hash(
                    newPassword,
                    10
                );

            user.password =
                hashedPassword;

            if (user.phone) {

                user.phone =
                    normalizePhone(
                        user.phone
                    );

            }

            await user.save();

            await Otp.deleteOne({
                _id:
                    record._id
            });

            return res.json({

                success: true,

                message:
                    "Password reset successful"

            });

        } catch (err) {

            console.error(
                "RESET PASSWORD ERROR:",
                err
            );

            return res.status(500).json({

                success: false,

                message:
                    "Error resetting password",

                error:
                    err.message

            });

        }

    }
);

// ==========================================================
// PROTECTED TEST
// GET /api/auth/protected
// ==========================================================

router.get(
    "/protected",
    authenticate,
    (req, res) => {

        return res.json({

            success: true,

            message:
                "Access granted",

            user:
                req.user

        });

    }
);

// ==========================================================
// EXPORT
// ==========================================================


/* ---------------- GOOGLE OAUTH ---------------- */

router.get(
    "/google",
    passport.authenticate("google", {
        scope: ["profile", "email"]
    })
);

router.get(
    "/google/callback",
    passport.authenticate("google", {
        session: false,
        failureRedirect: "/login"
    }),
    (req, res) => {
        try {
            const token = createToken(req.user);
            const frontendUrl = process.env.FRONTEND_URL || "http://127.0.0.1:5173";
            const role = encodeURIComponent(req.user.role || "user");

            res.redirect(
                `${frontendUrl}/oauth/callback?token=${encodeURIComponent(token)}&role=${role}`
            );
        } catch (error) {
            console.error("Google OAuth token creation error:", error);
            res.status(500).json({
                message: "Google login could not be completed."
            });
        }
    }
);

/* ---------------- MICROSOFT OAUTH ---------------- */

router.get(
    "/microsoft",
    passport.authenticate("microsoft", {
        scope: ["user.read", "openid", "profile", "email"]
    })
);

router.get(
    "/microsoft/callback",
    passport.authenticate("microsoft", {
        session: false,
        failureRedirect: "/login"
    }),
    (req, res) => {
        try {
            const token = createToken(req.user);
            const frontendUrl = process.env.FRONTEND_URL || "http://127.0.0.1:5173";
            const role = encodeURIComponent(req.user.role || "user");

            res.redirect(
                `${frontendUrl}/oauth/callback?token=${encodeURIComponent(token)}&role=${role}`
            );
        } catch (error) {
            console.error("Microsoft OAuth token creation error:", error);
            res.status(500).json({
                message: "Microsoft login could not be completed."
            });
        }
    }
);

/* ---------------- LINKEDIN OAUTH ---------------- */

router.get(
    "/linkedin",
    passport.authenticate("linkedin")
);

router.get(
    "/linkedin/callback",
    passport.authenticate("linkedin", {
        session: false,
        failureRedirect: "/login"
    }),
    (req, res) => {
        try {
            const token = createToken(req.user);
            const frontendUrl = process.env.FRONTEND_URL || "http://127.0.0.1:5173";
            const role = encodeURIComponent(req.user.role || "user");

            res.redirect(
                `${frontendUrl}/oauth/callback?token=${encodeURIComponent(token)}&role=${role}`
            );
        } catch (error) {
            console.error("LinkedIn OAuth token creation error:", error);
            res.status(500).json({
                message: "LinkedIn login could not be completed."
            });
        }
    }
);
export default router;



