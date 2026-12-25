
import mongoose from "mongoose";
import dotenv from "dotenv";
import bcrypt from "bcryptjs";
import User from "../models/User.js";

dotenv.config();

// Helper: normalize phone to +91XXXXXXXXXX
const normalizePhone = (phone) => {
  if (!phone) return null;

  const digits = String(phone).replace(/\D/g, "").slice(-10);

  return digits ? `+91${digits}` : null;
};

const seedAccounts = async () => {
  try {
    // Validate required environment variables
    const requiredVariables = [
      "MONGO_URI",
      "ADMIN_EMAIL",
      "ADMIN_PASSWORD",
      "ADMIN_PHONE",
      "OFFICER_EMAIL",
      "OFFICER_PASSWORD",
      "OFFICER_PHONE",
      "TEST_USER1_EMAIL",
      "TEST_USER1_PASSWORD",
      "TEST_USER1_PHONE",
      "TEST_USER2_EMAIL",
      "TEST_USER2_PASSWORD",
      "TEST_USER2_PHONE",
    ];

    const missingVariables = requiredVariables.filter(
      (key) => !process.env[key]?.trim()
    );

    if (missingVariables.length > 0) {
      throw new Error(
        `Missing required environment variables: ${missingVariables.join(", ")}`
      );
    }

    await mongoose.connect(process.env.MONGO_URI);
    console.log("✅ MongoDB connected");

    const accounts = [
      {
        name: "Admin Account",
        email: process.env.ADMIN_EMAIL,
        password: process.env.ADMIN_PASSWORD,
        role: "admin",
        phone: process.env.ADMIN_PHONE,
      },
      {
        name: "Officer Account",
        email: process.env.OFFICER_EMAIL,
        password: process.env.OFFICER_PASSWORD,
        role: "officer",
        phone: process.env.OFFICER_PHONE,
      },
      {
        name: "Test User",
        email: process.env.TEST_USER1_EMAIL,
        password: process.env.TEST_USER1_PASSWORD,
        role: "user",
        phone: process.env.TEST_USER1_PHONE,
      },
      {
        name: "Another User",
        email: process.env.TEST_USER2_EMAIL,
        password: process.env.TEST_USER2_PASSWORD,
        role: "user",
        phone: process.env.TEST_USER2_PHONE,
      },
    ];

    for (const acc of accounts) {
      const email = acc.email.trim().toLowerCase();
      const plain = acc.password.trim();

      if (!plain) {
        throw new Error(`Empty password configured for ${acc.role}`);
      }

      const hashed = await bcrypt.hash(plain, 10);

      // Delete existing record before recreating the seeded account
      await User.deleteOne({ email });

      // Create account with hashed password
      await User.create({
        name: acc.name,
        email,
        phone: normalizePhone(acc.phone),
        password: hashed,
        role: acc.role,
        isVerified: true,
      });

      console.log(`✅ Seeded ${acc.role}: ${email}`);
    }

    console.log("✅ All four accounts seeded successfully.");

    await mongoose.disconnect();
    process.exit(0);
  } catch (err) {
    console.error("❌ Error seeding accounts:", err.message);

    if (mongoose.connection.readyState !== 0) {
      await mongoose.disconnect();
    }

    process.exit(1);
  }
};

seedAccounts();
