import bcrypt from "bcryptjs";
import jwt from "jsonwebtoken";
import User from "./models/user.js";
import authMiddleware from "./middleware/authMiddleware.js";
import multer from "multer";
import fs from "fs";
import "pdf-parse/worker";
import { PDFParse } from "pdf-parse";

import express from "express";
import cors from "cors";
import { GoogleGenerativeAI } from "@google/generative-ai";
import dotenv from "dotenv";
import connectDB from "./config/db.js";
import Document from "./models/Document.js";

dotenv.config();
connectDB();

const app = express();
const upload = multer({ dest: "uploads/" });

// ✅ MIDDLEWARE (CORS + PREFLIGHT)
const allowedOrigins = process.env.ALLOWED_ORIGINS
  ? process.env.ALLOWED_ORIGINS.split(",").map((s) => s.trim()).filter(Boolean)
  : null;

const corsOptions = {
  origin: (origin, cb) => {
    if (!origin || !allowedOrigins || allowedOrigins.includes(origin)) {
      return cb(null, true);
    }
    return cb(new Error("Not allowed by CORS"));
  },
  methods: ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
  allowedHeaders: ["Content-Type", "Authorization"],
};

app.use(cors(corsOptions));
// app.options("*", cors(corsOptions));
app.use(express.json());

// ✅ LOG ALL REQUESTS
app.use((req, res, next) => {
  console.log(`[${req.method}] ${req.url} called`);
  next();
});

// ✅ TEST ROUTE
app.get("/test", (req, res) => {
  console.log("[GET] /test called");
  res.send("Working ✅");
});

app.post("/signup", async (req, res) => {
  try {
    const { name, email, password } = req.body;

    if (!name || !email || !password) {
      return res.status(400).json({ message: "All fields required" });
    }

    const existingUser = await User.findOne({ email });

    if (existingUser) {
      return res.status(400).json({ message: "User already exists" });
    }

    const hashedPassword = await bcrypt.hash(password, 10);

    const user = await User.create({
      name,
      email,
      password: hashedPassword,
    });

    const token = jwt.sign(
      { id: user._id, email: user.email },
      process.env.JWT_SECRET,
      { expiresIn: "7d" }
    );

    res.status(201).json({
      message: "Signup successful",
      token,
      user: {
        id: user._id,
        name: user.name,
        email: user.email,
      },
    });
  } catch (err) {
    res.status(500).json({
      error: "Signup failed",
      details: err.message || err,
    });
  }
});

app.post("/login", async (req, res) => {
  try {
    const { email, password } = req.body;

    if (!email || !password) {
      return res.status(400).json({ message: "Email and password required" });
    }

    const user = await User.findOne({ email });

    if (!user) {
      return res.status(400).json({ message: "Invalid credentials" });
    }

    const isMatch = await bcrypt.compare(password, user.password);

    if (!isMatch) {
      return res.status(400).json({ message: "Invalid credentials" });
    }

    const token = jwt.sign(
      { id: user._id, email: user.email },
      process.env.JWT_SECRET,
      { expiresIn: "7d" }
    );

    res.json({
      message: "Login successful",
      token,
      user: {
        id: user._id,
        name: user.name,
        email: user.email,
      },
    });
  } catch (err) {
    res.status(500).json({
      error: "Login failed",
      details: err.message || err,
    });
  }
});

// ✅ GOOGLE AI CLIENT (GEMINI) + RETRY & FALLBACK
const genAI = new GoogleGenerativeAI(process.env.GOOGLE_API_KEY);

const PRIMARY_MODEL = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite";
const FALLBACK_MODELS = (
  process.env.GEMINI_FALLBACK_MODELS || "gemini-3.5-flash-lite,gemini-3.6-flash"
)
  .split(",")
  .map((m) => m.trim())
  .filter(Boolean);

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const getStatusCode = (err) => {
  if (typeof err?.status === "number") return err.status;
  const msg = String(err?.message || "");
  const match = msg.match(/\[(\d{3})\s*\]/);
  return match ? Number(match[1]) : null;
};

const isRetryableError = (err) => {
  const status = getStatusCode(err);
  return status === 503 || status === 429 || status === 500;
};

async function generateWithRetry(prompt, { maxRetriesPerModel = 2 } = {}) {
  const modelsToTry = [...new Set([PRIMARY_MODEL, ...FALLBACK_MODELS])];
  let lastError = null;

  for (const modelName of modelsToTry) {
    const currentModel = genAI.getGenerativeModel({ model: modelName });

    for (let attempt = 0; attempt <= maxRetriesPerModel; attempt++) {
      try {
        const result = await currentModel.generateContent(prompt);
        const response = await result.response;
        return response.text();
      } catch (err) {
        lastError = err;
        const status = getStatusCode(err);

        // Model not found / unsupported -> move to next fallback model immediately
        if (status === 404) {
          console.warn(`Model ${modelName} returned 404, trying next fallback...`);
          break;
        }

        // Auth error -> don't retry
        if (status === 401 || status === 403) {
          throw err;
        }

        if (isRetryableError(err) && attempt < maxRetriesPerModel) {
          const delayMs = 1000 * Math.pow(2, attempt); // 1s, 2s
          console.warn(
            `Gemini ${status} on ${modelName}, retrying in ${delayMs}ms (attempt ${attempt + 1}/${maxRetriesPerModel})...`
          );
          await sleep(delayMs);
          continue;
        }

        // Exhausted retries for this model -> try next fallback model
        break;
      }
    }
  }

  throw lastError;
}

// ✅ COMMON PROMPT BUILDER
const buildPrompt = (legalText) => `
You are a legal assistant AI.

Analyze the following legal text and give the response in this exact format.
Do NOT use markdown bold asterisks (**). Use plain text only.

SUMMARY:
Write a short plain-English summary.

KEY POINTS:
- Mention the most important clauses in simple language
- Mention deadlines, payment terms, obligations, restrictions if present

RISKS:
- Mention any risky, unfair, harmful, confusing, or dangerous clauses
- If there are no major risks, say "No major risks found"

SUGGESTIONS:
- Suggest safer improvements or things the user should review before signing
- If everything looks fine, say "No major suggestions"

PLAIN ENGLISH:
Rewrite the full legal text in very simple and easy language.

Legal text:
${legalText}
`;

// ✅ PDF UPLOAD API
app.post("/upload-pdf", authMiddleware, upload.single("pdf"), async (req, res) => {
  let parser = null;

  try {
    if (!req.file) {
      return res.status(400).json({ error: "PDF file is required" });
    }

    const dataBuffer = fs.readFileSync(req.file.path);

    parser = new PDFParse({ data: dataBuffer });
    const pdfData = await parser.getText();
    const extractedText = pdfData.text;
    console.log("EXTRACTED PDF TEXT:", extractedText);

    if (!extractedText || extractedText.trim().length === 0) {
      return res.status(400).json({ error: "Could not extract text from PDF" });
    }

    const prompt = buildPrompt(extractedText);
    const simplifiedText = await generateWithRetry(prompt);

    const savedDocument = await Document.create({
      userId: req.user.id,
      originalText: extractedText,
      simplifiedText,
    });

    res.json({
      message: "PDF analyzed and saved successfully",
      result: simplifiedText,
      savedDocument,
    });
  } catch (err) {
    console.error("PDF ERROR:", err);
    const status = getStatusCode(err);

    if (status === 503 || status === 429) {
      return res.status(status).json({
        error: "AI service is busy right now. Please try again in a few seconds.",
        details: err.message || err,
      });
    }

    res.status(500).json({
      error: "PDF processing failed",
      details: err.message || err,
    });
  } finally {
    try {
      if (parser) {
        await parser.destroy();
      }
    } catch (e) {
      console.error("Parser destroy error:", e.message);
    }

    try {
      if (req.file?.path && fs.existsSync(req.file.path)) {
        fs.unlinkSync(req.file.path);
      }
    } catch (e) {
      console.error("File cleanup error:", e.message);
    }
  }
});

// ✅ MAIN TEXT API
app.post("/simplify-text", authMiddleware, async (req, res) => {
  const { text } = req.body;
  console.log("Input text:", text);

  if (!text) {
    return res.status(400).json({ error: "Text is required" });
  }

  try {
    const prompt = buildPrompt(text);
    const simplifiedText = await generateWithRetry(prompt);

    console.log("Simplified text:", simplifiedText);

    const savedDocument = await Document.create({
      userId: req.user.id,
      originalText: text,
      simplifiedText,
    });

    res.json({
      message: "Text simplified and saved successfully",
      result: simplifiedText,
      savedDocument,
    });
  } catch (err) {
    console.error("AI / DB ERROR:", err);
    const status = getStatusCode(err);

    if (status === 503 || status === 429) {
      return res.status(status).json({
        error: "AI service is busy right now. Please try again in a few seconds.",
        details: err.message || err,
      });
    }

    res.status(500).json({
      error: "AI or database error",
      details: err.message || err,
    });
  }
});

// ✅ FETCH ALL SAVED DOCUMENTS
app.get("/documents", authMiddleware, async (req, res) => {
  try {
    const documents = await Document.find({ userId: req.user.id }).sort({ createdAt: -1 });
    res.json(documents);
  } catch (err) {
    console.error("FETCH ERROR:", err);
    res.status(500).json({
      error: "Failed to fetch documents",
      details: err.message || err,
    });
  }
});

// ✅ DELETE DOCUMENT
app.delete("/documents/:id", authMiddleware, async (req, res) => {
  try {
    const { id } = req.params;

    const deletedDoc = await Document.findOneAndDelete({
      _id: id,
      userId: req.user.id,
    });

    if (!deletedDoc) {
      return res.status(404).json({ message: "Document not found" });
    }

    res.json({ message: "Document deleted successfully" });
  } catch (err) {
    console.error("DELETE ERROR:", err);
    res.status(500).json({
      error: "Failed to delete document",
      details: err.message || err,
    });
  }
});

// ✅ SERVER START
const PORT = process.env.PORT || 5001;
app.listen(PORT, () => console.log(`Server running on port ${PORT} 🚀`));
