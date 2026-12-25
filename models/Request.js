import mongoose from "mongoose";

const requestSchema = new mongoose.Schema({
  userId: { 
    type: mongoose.Schema.Types.ObjectId, 
    ref: "User", 
    required: true 
  },
  issue: { 
    type: String, 
    required: true, 
    trim: true 
  },
  location: { 
    type: String, 
    required: true, 
    trim: true 
  },
  details: { 
    type: String, 
    trim: true 
  }, // optional extra description
  status: { 
    type: String, 
    enum: ["pending", "resolved"], 
    default: "pending" 
  }
}, { 
  timestamps: true, 
  collection: "requests" // explicit collection name
});

// ✅ Index for faster queries
requestSchema.index({ userId: 1, status: 1 });

const Request = mongoose.models.Request || mongoose.model("Request", requestSchema);
export default Request;
