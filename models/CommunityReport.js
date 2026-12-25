import mongoose from "mongoose";

const communityReportSchema = new mongoose.Schema(
  {
    userId: {
      type: mongoose.Schema.Types.ObjectId,
      ref: "User",
      required: true,
      index: true
    },
    contributorName: {
      type: String,
      required: true,
      trim: true
    },
    location: {
      type: String,
      required: true,
      trim: true
    },
    description: {
      type: String,
      required: true,
      trim: true,
      maxlength: 3000
    },
    rating: {
      type: Number,
      required: true,
      min: 1,
      max: 5
    },
    photoName: {
      type: String,
      default: ""
    },
    photoUrl: {
      type: String,
      default: ""
    },
    latitude: {
      type: Number,
      default: null
    },
    longitude: {
      type: Number,
      default: null
    },
    status: {
      type: String,
      enum: ["Pending", "Submitted", "Verified", "Rejected"],
      default: "Submitted",
      index: true
    }
  },
  { timestamps: true }
);

communityReportSchema.index({ userId: 1, createdAt: -1 });

export default mongoose.model("CommunityReport", communityReportSchema);
