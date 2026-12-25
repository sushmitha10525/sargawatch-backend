import mongoose from "mongoose";
import FAQ from "../models/FAQ.js";

const faqs = [
  { q: "How do I reset my password?", a: "Go to login → Forgot Password → Follow instructions." },
  { q: "How do I contact support?", a: "Use Email, Phone, or Request Callback in Help Center." },
  { q: "Where can I find tutorials?", a: "Check Quick Links in Help Center." },
  { q: "How do I update my profile?", a: "Navigate to Profile page in dashboard and edit details." }
];

async function seedFAQs() {
  try {
    await mongoose.connect("mongodb://127.0.0.1:27017/sargawatch");

    await FAQ.deleteMany(); // clear old FAQs
    await FAQ.insertMany(faqs);

    console.log("✅ FAQs seeded successfully!");
    process.exit();
  } catch (err) {
    console.error("❌ Error seeding FAQs:", err);
    process.exit(1);
  }
}

seedFAQs();
