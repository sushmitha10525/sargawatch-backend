// middleware/auth.js

import jwt from "jsonwebtoken";
import User from "../models/User.js";


// ==========================================================
// AUTHENTICATE USER
// ==========================================================
//
// Verifies JWT and loads the logged-in user.
//
// Supported roles:
//   - user
//   - officer
//   - admin
//   - future roles
//
// After authentication:
//
//   req.user     = complete user object without password
//   req.userId   = authenticated user's ID
//   req.userRole = authenticated user's role
//
// ==========================================================

export async function authenticate(req, res, next) {

  try {

    // ------------------------------------------------------
    // GET AUTHORIZATION HEADER
    // ------------------------------------------------------

    const authHeader = req.header("Authorization");

    if (!authHeader) {

      return res.status(401).json({
        success: false,
        error: "No token provided",
      });

    }


    // ------------------------------------------------------
    // CHECK BEARER FORMAT
    // ------------------------------------------------------

    if (!authHeader.startsWith("Bearer ")) {

      return res.status(401).json({
        success: false,
        error: "Invalid authorization format",
      });

    }


    // ------------------------------------------------------
    // EXTRACT TOKEN
    // ------------------------------------------------------

    const token = authHeader
      .replace("Bearer ", "")
      .trim();

    if (!token) {

      return res.status(401).json({
        success: false,
        error: "Invalid token",
      });

    }


    // ------------------------------------------------------
    // VERIFY JWT
    // ------------------------------------------------------

    const decoded = jwt.verify(
      token,
      process.env.JWT_SECRET
    );


    // ------------------------------------------------------
    // VALIDATE TOKEN PAYLOAD
    // ------------------------------------------------------

    if (!decoded || !decoded.id) {

      return res.status(401).json({
        success: false,
        error: "Invalid token payload",
      });

    }


    // ------------------------------------------------------
    // LOAD USER FROM DATABASE
    // ------------------------------------------------------

    const user = await User
      .findById(decoded.id)
      .select("-password");


    if (!user) {

      return res.status(401).json({
        success: false,
        error: "User not found",
      });

    }


    // ------------------------------------------------------
    // ATTACH AUTHENTICATED USER
    // ------------------------------------------------------

    req.user = user;

    req.userId = user._id;

    req.userRole = user.role;


    // ------------------------------------------------------
    // CONTINUE
    // ------------------------------------------------------

    next();

  } catch (err) {

    console.error(
      "❌ Authentication error:",
      err.message
    );


    // ------------------------------------------------------
    // TOKEN EXPIRED
    // ------------------------------------------------------

    if (err.name === "TokenExpiredError") {

      return res.status(401).json({
        success: false,
        error: "Token expired",
      });

    }


    // ------------------------------------------------------
    // INVALID JWT
    // ------------------------------------------------------

    if (err.name === "JsonWebTokenError") {

      return res.status(401).json({
        success: false,
        error: "Invalid token",
      });

    }


    // ------------------------------------------------------
    // OTHER AUTHENTICATION ERROR
    // ------------------------------------------------------

    return res.status(401).json({
      success: false,
      error: "Unauthorized",
      details: err.message,
    });

  }

}



// ==========================================================
// GENERIC ROLE AUTHORIZATION
// ==========================================================
//
// Examples:
//
// authorizeRole("admin")
//
// authorizeRole("officer")
//
// authorizeRole("officer", "admin")
//
// ==========================================================

export function authorizeRole(...roles) {

  return (req, res, next) => {

    // ------------------------------------------------------
    // AUTHENTICATION CHECK
    // ------------------------------------------------------

    if (!req.user) {

      return res.status(401).json({
        success: false,
        error: "Authentication required",
      });

    }


    // ------------------------------------------------------
    // ROLE EXISTENCE CHECK
    // ------------------------------------------------------

    if (!req.user.role) {

      return res.status(403).json({
        success: false,
        error: "User role not defined",
      });

    }


    // ------------------------------------------------------
    // ROLE AUTHORIZATION
    // ------------------------------------------------------

    const normalizedUserRole = String(req.user.role).trim().toLowerCase();
    const normalizedAllowedRoles = roles.map((role) =>
      String(role).trim().toLowerCase()
    );

    if (!normalizedAllowedRoles.includes(normalizedUserRole)) {

      console.warn(
        `⚠️ Access denied: ${
          req.user.email || req.user._id
        } attempted ${roles.join(", ")} endpoint with role ${
          req.user.role
        }`
      );

      return res.status(403).json({
        success: false,
        error: "Forbidden: insufficient role",
      });

    }


    // ------------------------------------------------------
    // AUTHORIZED
    // ------------------------------------------------------

    next();

  };

}



// ==========================================================
// ADMIN ONLY
// ==========================================================
//
// Use:
//
// router.get(
//   "/dashboard",
//   authenticate,
//   authorizeAdmin,
//   adminDashboard
// );
//
// ==========================================================

export function authorizeAdmin(req, res, next) {

  if (!req.user) {

    return res.status(401).json({
      success: false,
      error: "Authentication required",
    });

  }


  if (!req.user.role) {

    return res.status(403).json({
      success: false,
      error: "User role not defined",
    });

  }


  if (req.user.role !== "admin") {

    console.warn(
      `⚠️ Admin access denied: ${
        req.user.email || req.user._id
      } attempted admin endpoint with role ${
        req.user.role
      }`
    );

    return res.status(403).json({
      success: false,
      error: "Admin access required",
    });

  }


  next();

}



// ==========================================================
// OFFICER ONLY
// ==========================================================
//
// Use:
//
// router.get(
//   "/dashboard",
//   authenticate,
//   authorizeOfficer,
//   officerDashboard
// );
//
// ==========================================================

export function authorizeOfficer(req, res, next) {

  if (!req.user) {

    return res.status(401).json({
      success: false,
      error: "Authentication required",
    });

  }


  if (req.user.role !== "officer") {

    return res.status(403).json({
      success: false,
      error: "Officer access required",
    });

  }


  next();

}



// ==========================================================
// OFFICER + ADMIN
// ==========================================================
//
// Both Officer and Admin can access.
//
// ==========================================================

export function authorizeOfficerOrAdmin(req, res, next) {

  if (!req.user) {

    return res.status(401).json({
      success: false,
      error: "Authentication required",
    });

  }


  if (
    req.user.role !== "officer" &&
    req.user.role !== "admin"
  ) {

    return res.status(403).json({
      success: false,
      error: "Officer or admin access required",
    });

  }


  next();

}



// ==========================================================
// USER ONLY
// ==========================================================
//
// Optional reusable middleware for normal users.
//
// ==========================================================

export function authorizeUser(req, res, next) {

  if (!req.user) {

    return res.status(401).json({
      success: false,
      error: "Authentication required",
    });

  }


  if (req.user.role !== "user") {

    return res.status(403).json({
      success: false,
      error: "User access required",
    });

  }


  next();

}



// ==========================================================
// ADMIN + OFFICER + USER
// ==========================================================
//
// This middleware is useful when an endpoint should be
// accessible to any authenticated role.
//
// Usually authenticate() alone is enough.
//
// ==========================================================

export function authorizeAuthenticated(req, res, next) {

  if (!req.user) {

    return res.status(401).json({
      success: false,
      error: "Authentication required",
    });

  }


  next();

}