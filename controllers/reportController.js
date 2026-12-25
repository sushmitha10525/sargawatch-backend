import User from "../models/User.js";
import Dataset from "../models/Dataset.js";
import PDFDocument from "pdfkit";
import ExcelJS from "exceljs";

const getReportData = async (type, startDate, endDate) => {
  const query = {};

  if (type === "Monthly") {
    const now = new Date();
    const monthStart = new Date(
      now.getFullYear(),
      now.getMonth(),
      1
    );

    const monthEnd = new Date(
      now.getFullYear(),
      now.getMonth() + 1,
      0,
      23,
      59,
      59,
      999
    );

    query.createdAt = {
      $gte: monthStart,
      $lte: monthEnd,
    };
  }

  if (type === "Custom Date") {
    if (!startDate || !endDate) {
      throw new Error("Start date and end date are required.");
    }

    const start = new Date(startDate);
    const end = new Date(endDate);

    if (Number.isNaN(start.getTime()) || Number.isNaN(end.getTime())) {
      throw new Error("Invalid date range.");
    }

    end.setHours(23, 59, 59, 999);

    if (start > end) {
      throw new Error("Start date cannot be after end date.");
    }

    query.createdAt = {
      $gte: start,
      $lte: end,
    };
  }

  const users = await User.find(query)
    .select("-password")
    .lean();

  const datasets = await Dataset.find(query)
    .lean();

  return {
    users,
    datasets,
    totals: {
      users: users.length,
      datasets: datasets.length,
    },
  };
};

export const generateReport = async (req, res) => {
  try {
    const { type, startDate, endDate } = req.body;

    const allowedTypes = [
      "PDF",
      "Excel",
      "Monthly",
      "Custom Date",
    ];

    if (!allowedTypes.includes(type)) {
      return res.status(400).json({
        success: false,
        message: "Invalid report type.",
      });
    }

    const report = await getReportData(
      type,
      startDate,
      endDate
    );

    const generatedAt = new Date();

    if (type === "Excel") {
      const workbook = new ExcelJS.Workbook();

      workbook.creator = "SARGAWATCH";
      workbook.created = generatedAt;

      const usersSheet = workbook.addWorksheet("Users");

      usersSheet.columns = [
        { header: "Name", key: "name", width: 25 },
        { header: "Email", key: "email", width: 35 },
        { header: "Role", key: "role", width: 15 },
        { header: "Status", key: "status", width: 15 },
        { header: "Created At", key: "createdAt", width: 25 },
      ];

      report.users.forEach((user) => {
        usersSheet.addRow({
          name: user.name || "",
          email: user.email || "",
          role: user.role || "",
          status: user.status || "active",
          createdAt: user.createdAt
            ? new Date(user.createdAt).toLocaleString()
            : "",
        });
      });

      const datasetsSheet = workbook.addWorksheet("Datasets");

      datasetsSheet.columns = [
        { header: "Name", key: "name", width: 35 },
        { header: "Source", key: "source", width: 30 },
        { header: "Images", key: "images", width: 15 },
        { header: "Status", key: "status", width: 15 },
        { header: "Upload Date", key: "uploadDate", width: 25 },
      ];

      report.datasets.forEach((dataset) => {
        datasetsSheet.addRow({
          name: dataset.name || "",
          source: dataset.source || "",
          images: dataset.images || 0,
          status: dataset.status || "",
          uploadDate: dataset.uploadDate
            ? new Date(dataset.uploadDate).toLocaleString()
            : "",
        });
      });

      const summarySheet = workbook.addWorksheet("Summary");

      summarySheet.addRows([
        ["SARGAWATCH REPORT"],
        ["Report Type", type],
        ["Generated At", generatedAt.toLocaleString()],
        ["Total Users", report.totals.users],
        ["Total Datasets", report.totals.datasets],
      ]);

      res.setHeader(
        "Content-Type",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
      );

      res.setHeader(
        "Content-Disposition",
        `attachment; filename="${type.replace(
          /\s+/g,
          "_"
        ).toLowerCase()}_report.xlsx"`
      );

      await workbook.xlsx.write(res);
      return res.end();
    }

    const doc = new PDFDocument({
      margin: 50,
    });

    res.setHeader("Content-Type", "application/pdf");

    res.setHeader(
      "Content-Disposition",
      `attachment; filename="${type.replace(
        /\s+/g,
        "_"
      ).toLowerCase()}_report.pdf"`
    );

    doc.pipe(res);

    doc.fontSize(20).text("SARGAWATCH REPORT", {
      align: "center",
    });

    doc.moveDown();

    doc.fontSize(12).text(`Report Type: ${type}`);
    doc.text(`Generated: ${generatedAt.toLocaleString()}`);

    doc.moveDown();

    doc.fontSize(15).text("Summary");
    doc.moveDown(0.5);

    doc.fontSize(11).text(
      `Total Users: ${report.totals.users}`
    );

    doc.text(
      `Total Datasets: ${report.totals.datasets}`
    );

    doc.moveDown();

    doc.fontSize(15).text("Users");
    doc.moveDown(0.5);

    report.users.forEach((user, index) => {
      doc.fontSize(10).text(
        `${index + 1}. ${user.name || "Unnamed"} | ${
          user.email || ""
        } | ${user.role || ""} | ${
          user.status || "active"
        }`
      );
    });

    doc.moveDown();

    doc.fontSize(15).text("Datasets");
    doc.moveDown(0.5);

    report.datasets.forEach((dataset, index) => {
      doc.fontSize(10).text(
        `${index + 1}. ${dataset.name || "Unnamed"} | ${
          dataset.source || ""
        } | Images: ${dataset.images || 0} | ${
          dataset.status || ""
        }`
      );
    });

    doc.end();
  } catch (error) {
    console.error("GENERATE REPORT ERROR:", error);

    return res.status(500).json({
      success: false,
      message:
        error.message || "Failed to generate report.",
    });
  }
};
