import mongoose from "mongoose";

// ---------------- SUBDOCUMENT SCHEMAS ----------------

// Saved items (bookmarks / reports / locations)
const savedItemSchema = new mongoose.Schema({
  text: { type: String, required: true },
  date: { type: String, required: true },
  time: { type: String, required: true }
}, { _id: true });

// Share logs (history of shares)
const sharedItemSchema = new mongoose.Schema({
  itemId: { type: String, required: true },   // reference to savedItem._id
  platform: { type: String, required: true }, // WhatsApp, Telegram, etc.
  url: { type: String, required: true },      // shared link
  recipient: { type: String },                // optional recipient info
  sharedAt: { type: Date, default: Date.now }
}, { _id: true });

// Downloads (reports, files, images, etc.)
const downloadSchema = new mongoose.Schema({
  name: { type: String, required: true },     // file name
  type: { type: String, required: true },     // csv, image, pdf
  size: { type: Number, required: true },     // file size in bytes
  url: { type: String, required: true },      // file URL
  createdAt: { type: Date, default: Date.now }
}, { _id: true });

// Favorites (saved files/items)
const favoriteSchema = new mongoose.Schema({
  name: { type: String, required: true },
  type: { type: String },
  url: { type: String },
  tag: { type: String },                      // optional category/tag
  important: { type: Boolean, default: false },
  addedAt: { type: Date, default: Date.now }
}, { _id: true });

// Search history (queries performed by user)
const historySchema = new mongoose.Schema({
  query: { type: String, required: true },
  date: { type: Date, default: Date.now },
  important: { type: Boolean, default: false }
}, { _id: true });

// Support tickets
const ticketSchema = new mongoose.Schema({
  message: { type: String, required: true },
  createdAt: { type: Date, default: Date.now },
  status: { type: String, enum: ["open", "closed"], default: "open" }
}, { _id: true });

// Callback requests
const callbackSchema = new mongoose.Schema({
  requestedAt: { type: Date, default: Date.now },
  status: { type: String, enum: ["pending", "done"], default: "pending" }
}, { _id: true });

// Settings (preferences)
const settingsSchema = new mongoose.Schema({
  theme: { type: String, enum: ["Light", "Dark", "Ocean"], default: "Light" },
  language: { type: String, default: "en" },
  notifications: { type: Boolean, default: true },
  autoSaveFavorites: { type: Boolean, default: false },
  emailAlerts: { type: Boolean, default: false },
  twoFAEnabled: { type: Boolean, default: false }
}, { _id: false });

// Exit logs (track logout/session end)
const exitLogSchema = new mongoose.Schema({
  reason: { type: String, default: "logout" }, // logout, timeout, forced
  timestamp: { type: Date, default: Date.now },
  device: { type: String },
  ip: { type: String }
}, { _id: true });

// ---------------- USER SCHEMA ----------------
const userSchema = new mongoose.Schema({
  name: { type: String, required: true, trim: true },
  displayName: { type: String, trim: true },
  email: { type: String, required: true, unique: true, lowercase: true },
  phone: { 
    type: String, 
    required: function () {
      return this.authProvider === "local";
    }, 
    trim: true, 
    match: [/^\+91[6-9]\d{9}$/, "Invalid phone format"] 
  },
  password: { 
    type: String, 
    required: function () {
      return this.authProvider === "local";
    }
  },
  authProvider: {
    type: String,
    enum: ["local", "google", "microsoft", "linkedin"],
    default: "local"
  },
  providerId: {
    type: String,
    default: null
  },
  role: { type: String, enum: ["user", "admin", "officer"], default: "user" },
  status: { type: String, enum: ["active", "blocked"], default: "active" },
  gender: { type: String, enum: ["Male", "Female", "Other"], default: "Other" },
  permanentAddress: { type: String, trim: true },
  doorNo: { type: String, trim: true },
  pincode: { type: String, trim: true },
  profilePic: { type: String, default: "/images/default-avatar.png" },
  otp: { type: String, default: null },
  otpExpiry: { type: Date, default: null },
  isVerified: { type: Boolean, default: false },
passkey: { type: String, default: null },

  //  Subdocument arrays
  savedItems: [savedItemSchema],
  sharedItems: [sharedItemSchema],
  downloads: [downloadSchema],
  favorites: [favoriteSchema],
  history: [historySchema],
  tickets: [ticketSchema],
  callbacks: [callbackSchema],
  exitLogs: [exitLogSchema],

  //  Settings
  settings: settingsSchema
}, { timestamps: true });

const User = mongoose.models.User || mongoose.model("User", userSchema);
export default User;




