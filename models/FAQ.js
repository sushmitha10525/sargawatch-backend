import mongoose from "mongoose";

const faqSchema = new mongoose.Schema({
  q: { type: String, required: true },   // question
  a: { type: String, required: true },   // answer
  category: { type: String, default: "general" }, // optional category
  createdAt: { type: Date, default: Date.now }
});

const FAQ = mongoose.models.FAQ || mongoose.model("FAQ", faqSchema);
export default FAQ;
