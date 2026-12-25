import Dataset from "../models/Dataset.js";

/* GET /api/admin/datasets */
export const getDatasets = async (req, res) => {
  try {
    const datasets = await Dataset.find()
      .sort({ uploadDate: -1 })
      .lean();

    return res.status(200).json({
      success: true,
      datasets,
    });
  } catch (error) {
    console.error("GET DATASETS ERROR:", error.message);

    return res.status(500).json({
      success: false,
      message: "Failed to load datasets.",
    });
  }
};

/* POST /api/admin/datasets */
export const createDataset = async (req, res) => {
  try {
    const { name, source, images, status } = req.body;

    if (!name || !source) {
      return res.status(400).json({
        success: false,
        message: "Dataset name and source are required.",
      });
    }

    const dataset = await Dataset.create({
      name: String(name).trim(),
      source: String(source).trim(),
      images: Number(images) || 0,
      status: status || "Active",
      createdBy: req.user?.id || req.user?._id || null,
    });

    return res.status(201).json({
      success: true,
      message: "Dataset created successfully.",
      dataset,
    });
  } catch (error) {
    console.error("CREATE DATASET ERROR:", error.message);

    return res.status(500).json({
      success: false,
      message: "Failed to create dataset.",
    });
  }
};

/* GET /api/admin/datasets/:id */
export const getDataset = async (req, res) => {
  try {
    const dataset = await Dataset.findById(req.params.id).lean();

    if (!dataset) {
      return res.status(404).json({
        success: false,
        message: "Dataset not found.",
      });
    }

    return res.status(200).json({
      success: true,
      dataset,
    });
  } catch (error) {
    console.error("GET DATASET ERROR:", error.message);

    return res.status(500).json({
      success: false,
      message: "Failed to load dataset.",
    });
  }
};

/* DELETE /api/admin/datasets/:id */
export const deleteDataset = async (req, res) => {
  try {
    const dataset = await Dataset.findByIdAndDelete(req.params.id);

    if (!dataset) {
      return res.status(404).json({
        success: false,
        message: "Dataset not found.",
      });
    }

    return res.status(200).json({
      success: true,
      message: "Dataset deleted successfully.",
    });
  } catch (error) {
    console.error("DELETE DATASET ERROR:", error.message);

    return res.status(500).json({
      success: false,
      message: "Failed to delete dataset.",
    });
  }
};
