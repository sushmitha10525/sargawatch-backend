// testMailer.js
import { adminTransporter } from "./utils/mailer.js";
import dotenv from "dotenv";

dotenv.config();

const run = async () => {
  try {
    const mailOptions = {
      from: process.env.ADMIN_EMAIL,
      to: process.env.ADMIN_EMAIL, // send to yourself
      subject: "Sargawatch Mailer Test",
      text: "Hello! This is a test email from your backend.",
    };

    await adminTransporter.sendMail(mailOptions);
    console.log("✅ Test email sent successfully");
  } catch (err) {
    console.error("❌ Error sending test email:", err.message);
  }
};

run();
