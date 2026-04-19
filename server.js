const express = require("express");
const axios = require("axios");
const cors = require("cors");
const multer = require("multer");
const fs = require("fs");

console.log("🔥 NEW SERVER RUNNING (LATEST CODE) 🔥");

// catch hidden crashes
process.on("uncaughtException", (err) => {
  console.error("UNCAUGHT ERROR:", err);
});
process.on("unhandledRejection", (err) => {
  console.error("UNHANDLED PROMISE:", err);
});

const app = express();
app.use(cors());
app.use(express.json());

const PORT = 5000;

// ensure uploads folder exists
if (!fs.existsSync("uploads")) {
  fs.mkdirSync("uploads");
}

// multer setup
const upload = multer({ dest: "uploads/" });

// ✅ HOME ROUTE
app.get("/", (req, res) => {
  res.send("AI Code Explainer Running 🚀");
});

// ✅ TEST ROUTE
app.post("/test", (req, res) => {
  console.log("✅ TEST HIT");
  res.send("Test working");
});

// ✅ UPLOAD ROUTE
app.post("/upload", upload.single("file"), async (req, res) => {
  try {
    console.log("✅ UPLOAD HIT");

    if (!req.file) {
      return res.status(400).json({ error: "No file uploaded" });
    }

    console.log("📁 File:", req.file.originalname);

    const filePath = req.file.path;

    const code = fs.readFileSync(filePath, "utf-8");
    const shortCode = code.slice(0, 1500);

    const response = await axios.post("http://localhost:11434/api/generate", {
      model: "mistral", // or "codellama"
      prompt: `Explain this code:\n\n${shortCode}`,
      stream: false
    });

    res.json({
      explanation: response.data.response
    });

    fs.unlinkSync(filePath);

  } catch (error) {
    console.error("❌ ERROR:", error.message);
    res.status(500).send("Server error");
  }
});

// START SERVER
app.listen(PORT, () => {
  console.log(`🚀 Server running on http://localhost:${PORT}`);
});

// keep alive (important)
setInterval(() => {}, 1000);