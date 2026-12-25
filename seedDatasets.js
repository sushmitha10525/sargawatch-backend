import "dotenv/config";
import mongoose from "mongoose";
import Dataset from "./models/Dataset.js";

const datasets = [
  {
    name: "S2_Indian_Ocean_Apr2024",
    source: "Sentinel-2",
    images: 12458,
    uploadDate: new Date("2024-04-26"),
    status: "Active",
  },
  {
    name: "MODIS_Indian_Ocean_Apr2024",
    source: "MODIS",
    images: 8932,
    uploadDate: new Date("2024-04-25"),
    status: "Active",
  },
  {
    name: "NOAA_Sea_Surface_Apr2024",
    source: "NOAA",
    images: 6720,
    uploadDate: new Date("2024-04-24"),
    status: "Active",
  },
  {
    name: "S2_Maldives_Mar2024",
    source: "Sentinel-2",
    images: 9105,
    uploadDate: new Date("2024-04-20"),
    status: "Active",
  },
];

try {
  await mongoose.connect(process.env.MONGO_URI);

  console.log("MongoDB connected for dataset seed.");

  const existing = await Dataset.countDocuments();

  if (existing > 0) {
    console.log(`Dataset collection already contains ${existing} record(s).`);
  } else {
    await Dataset.insertMany(datasets);
    console.log("4 default datasets inserted successfully.");
  }

  await mongoose.disconnect();
  process.exit(0);
} catch (error) {
  console.error("DATASET SEED ERROR:", error);
  process.exit(1);
}
