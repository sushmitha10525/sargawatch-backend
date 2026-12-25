import nodemailer from "nodemailer";
import dotenv from "dotenv";

dotenv.config();

// Admin transporter
export const adminTransporter = nodemailer.createTransport({
  service: "gmail",
  auth: {
    user: process.env.ADMIN_EMAIL,
    pass: process.env.ADMIN_APP_PASS, // Gmail App Password
  },
});

// Officer transporter
export const officerTransporter = nodemailer.createTransport({
  service: "gmail",
  auth: {
    user: process.env.OFFICER_EMAIL,
    pass: process.env.OFFICER_APP_PASS, // Gmail App Password
  },
});

// ✅ Send OTP email
export async function sendOtpEmail(recipient, otp, role = "User") {
  const transporter = role.toLowerCase() === "officer" ? officerTransporter : adminTransporter;
  const sender = role.toLowerCase() === "officer" ? process.env.OFFICER_EMAIL : process.env.ADMIN_EMAIL;

  const mailOptions = {
    from: sender,
    to: recipient,
    subject: `${role} Verification - Your OTP Code`,
    html: `
      <div style="font-family: Arial, sans-serif; padding: 20px; border: 1px solid #ddd;">
        <h2 style="color:#2c3e50; text-align:center;">Sargawatch Security System</h2>
        <h3 style="color: #2c3e50;">${role} Verification</h3>
        <p>Hello ${role},</p>
        <p>Your OTP code is:</p>
        <h1 style="color: #e74c3c; letter-spacing: 4px;">${otp}</h1>
        <p>This OTP will expire in <strong>5 minutes</strong>.</p>
        <p style="margin-top: 20px;">Stay secure,<br/>Sargawatch System</p>
      </div>
    `,
  };

  try {
    await transporter.sendMail(mailOptions);
    console.log(`✅ OTP email sent to ${recipient} (${role})`);
  } catch (error) {
    console.error("❌ Error sending OTP email:", error.message);
    throw error;
  }
}

// ✅ Send password reset link
export async function sendResetEmail(recipient, resetLink) {
  const mailOptions = {
    from: process.env.ADMIN_EMAIL,
    to: recipient,
    subject: "Password Reset Request",
    html: `
      <div style="font-family: Arial, sans-serif; padding: 20px; border: 1px solid #ddd;">
        <h2 style="color:#2c3e50; text-align:center;">Sargawatch Security System</h2>
        <h3 style="color: #2c3e50;">Password Reset</h3>
        <p>Hello,</p>
        <p>You requested a password reset. Click the button below to reset your password:</p>
        <a href="${resetLink}" style="display:inline-block; padding:10px 20px; background:#3498db; color:#fff; text-decoration:none; border-radius:5px;">Reset Password</a>
        <p style="margin-top: 15px;">This link will expire in <strong>15 minutes</strong>.</p>
        <p style="margin-top: 20px;">Stay secure,<br/>Sargawatch System</p>
      </div>
    `,
  };

  try {
    await adminTransporter.sendMail(mailOptions);
    console.log(`✅ Password reset email sent to ${recipient}`);
  } catch (error) {
    console.error("❌ Error sending reset email:", error.message);
    throw error;
  }
}
// ✅ Send welcome email after account activation
export async function sendWelcomeEmail(recipient, name) {
  const mailOptions = {
    from: process.env.ADMIN_EMAIL,
    to: recipient,
    subject: "Welcome to SARGAWATCH 🎉",
    html: `
      <div style="font-family: Arial, sans-serif; padding: 20px; border: 1px solid #ddd;">
        <h2 style="color:#2c3e50; text-align:center;">Welcome to Sargawatch</h2>
        <p>Hi <strong>${name}</strong>,</p>
        <p>Your account has been <span style="color:green;">activated successfully</span>! 🎊</p>
        <p>Here are some quick guidelines to get started:</p>
        <ul>
          <li>Log in with your email and password.</li>
          <li>Explore your dashboard for monitoring features.</li>
          <li>Keep your profile updated for better alerts.</li>
          <li>If you face issues, contact support.</li>
        </ul>
        <p style="margin-top: 20px;">We’re excited to have you onboard!<br/>— The Sargawatch Team</p>
      </div>
    `,
  };

  try {
    await adminTransporter.sendMail(mailOptions);
    console.log(`✅ Welcome email sent to ${recipient}`);
  } catch (error) {
    console.error("❌ Error sending welcome email:", error.message);
    throw error;
  }
}
