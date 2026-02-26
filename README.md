# 📚 PDF Study Assistant

An AI-powered PDF Q&A app built with **Streamlit + Gemini API + FAISS**.

---

## 🚀 Quick Setup (Step by Step)

### Step 1 — Install Python
Make sure Python 3.10+ is installed:
```bash
python --version
```

### Step 2 — Create Virtual Environment (Recommended)
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Get Your FREE Gemini API Key
1. Go to: https://aistudio.google.com/app/apikey
2. Sign in with Google
3. Click "Create API Key"
4. Copy the key

### Step 5 — (Optional) Add Key to .env File
Open `.env` file and replace:
```
GEMINI_API_KEY=your_gemini_api_key_here
```
with your actual key. Or just paste it in the app UI.

### Step 6 — Run the App
```bash
streamlit run app.py
```

The app will open at: **http://localhost:8501**

---

## 🎯 How to Use

1. **Enter API Key** → paste in the sidebar
2. **Upload PDF** → any textbook, notes, or document
3. **Ask Questions** → type or click suggestions
4. **Get Answers** → from PDF + AI extra knowledge

---

## 📁 Project Structure
```
pdf_qa_app/
│
├── app.py              ← Main Streamlit application
├── requirements.txt    ← Python dependencies
├── .env                ← API key (don't share!)
└── README.md           ← This file
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Streamlit | Web UI |
| Gemini 1.5 Flash | AI brain (LLM) |
| Gemini Embeddings | Text vectorization |
| FAISS | Vector similarity search |
| PyMuPDF | PDF text extraction |

---

## ⚙️ Your PC Compatibility
✅ Works perfectly on your specs:
- i3-7020U CPU (runs on CPU only, no GPU needed)
- 20 GB RAM (well within limits)
- No heavy local models needed (Gemini runs in the cloud)

---

## 🔧 Troubleshooting

**"ModuleNotFoundError"** → Run `pip install -r requirements.txt` again

**"API key invalid"** → Double-check key at aistudio.google.com

**"PDF processing slow"** → Large PDFs take 1-2 minutes, this is normal

**Port already in use** → Run: `streamlit run app.py --server.port 8502`
