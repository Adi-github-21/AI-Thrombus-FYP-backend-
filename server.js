const express = require("express");
const cors = require("cors");
const multer = require("multer");
const path = require("path");
const fs = require("fs");
const { spawn } = require("child_process");

const app = express();
const PORT = process.env.PORT || 5000;

const ROOT_DIR = path.resolve(__dirname, "..");
const UPLOAD_DIR = path.join(__dirname, "uploads");
const OUTPUT_DIR = path.join(__dirname, "outputs");
const PYTHON_SCRIPT = path.join(__dirname, "services", "inference.py");
const DETECTION_MODEL = path.join(ROOT_DIR, "blood_clot_detection_model.h5");
const SEGMENTATION_MODEL = path.join(ROOT_DIR, "heart_segmentation_model.keras");

[UPLOAD_DIR, OUTPUT_DIR].forEach((dir) => {
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
  }
});

app.use(cors());
app.use(express.json());
app.use("/results", express.static(OUTPUT_DIR));

const storage = multer.diskStorage({
  destination: (_req, _file, cb) => cb(null, UPLOAD_DIR),
  filename: (_req, file, cb) => {
    const ext = path.extname(file.originalname || ".png");
    cb(null, `${Date.now()}${ext}`);
  }
});

const upload = multer({
  storage,
  fileFilter: (_req, file, cb) => {
    if ((file.mimetype || "").startsWith("image/")) {
      cb(null, true);
    } else {
      cb(new Error("Only image uploads are allowed"));
    }
  }
});

function runInference(imagePath) {
  return new Promise((resolve, reject) => {
    const pythonCmd = process.env.PYTHON_CMD || "python";
    const args = [
      PYTHON_SCRIPT,
      "--image",
      imagePath,
      "--detection_model",
      DETECTION_MODEL,
      "--segmentation_model",
      SEGMENTATION_MODEL,
      "--output_dir",
      OUTPUT_DIR
    ];

    const child = spawn(pythonCmd, args, { cwd: __dirname });
    let stdout = "";
    let stderr = "";

    child.stdout.on("data", (data) => {
      stdout += data.toString();
    });

    child.stderr.on("data", (data) => {
      stderr += data.toString();
    });

    child.on("close", (code) => {
      if (code !== 0) {
        reject(new Error(stderr || `Inference exited with code ${code}`));
        return;
      }

      try {
        const lines = stdout
          .split(/\r?\n/)
          .map((line) => line.trim())
          .filter(Boolean);
        const parsed = JSON.parse(lines[lines.length - 1] || "{}");
        resolve(parsed);
      } catch (error) {
        reject(new Error(`Invalid JSON from inference script: ${error.message}`));
      }
    });
  });
}

app.get("/api/health", (_req, res) => {
  res.json({ status: "ok" });
});

app.post("/api/analyze", upload.single("image"), async (req, res) => {
  if (!req.file) {
    res.status(400).json({ error: "No image file provided" });
    return;
  }

  if (!fs.existsSync(DETECTION_MODEL) || !fs.existsSync(SEGMENTATION_MODEL)) {
    res.status(500).json({
      error: "Model files not found in project root",
      required: [
        path.basename(DETECTION_MODEL),
        path.basename(SEGMENTATION_MODEL)
      ]
    });
    return;
  }

  try {
    const inferenceResult = await runInference(req.file.path);
    res.json({
      filename: req.file.filename,
      ...inferenceResult
    });
  } catch (error) {
    res.status(500).json({
      error: "Failed to run inference",
      details: error.message
    });
  }
});

app.use((err, _req, res, _next) => {
  res.status(400).json({ error: err.message || "Bad request" });
});

app.listen(PORT, () => {
  console.log(`Backend server running on http://localhost:${PORT}`);
});
