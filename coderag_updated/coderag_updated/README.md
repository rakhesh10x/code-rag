# CodeRAG — Intelligent Code Intelligence System

Upload your code files, extract secrets/configs automatically, and chat with an LLM that uses your real credentials and context to generate accurate code.

---

## Features

- Upload multiple code files (`.py`, `.js`, `.env`, `.yaml`, `.json`, `.tf`, etc.)
- Auto-extracts API keys, credentials, config values, model names using regex
- Embeds all file content with `sentence-transformers` → stores in **FAISS**
- RAG chatbot: retrieves relevant chunks → sends to **Gemini** or **OpenAI**
- Inspector panel: view all extracted API keys, configs, models per file
- File-level filtering: ask questions scoped to a single file
- Delete files from the index

---

## Project Structure

```
coderag/
├── app.py                  # Flask entry point, all API routes
├── core/
│   ├── __init__.py
│   ├── extractor.py        # Regex-based secret/config/model extraction + chunking
│   ├── vector_store.py     # FAISS + SentenceTransformer vector DB
│   ├── meta_store.py       # JSON-backed metadata store (keys/configs/models)
│   └── chatbot.py          # RAG pipeline + LLM (OpenAI / Gemini)
├── templates/
│   └── index.html          # Full single-page UI
├── uploads/                # Uploaded files (auto-created)
├── vector_store/           # FAISS index + pickle metadata (auto-created)
├── requirements.txt
├── sample_config.env       # Demo file you can upload to test
└── sample_app.py           # Demo Python file you can upload to test
```

---

## Quickstart

### 1. Clone / download the project

```bash
git clone <your-repo-url>
cd coderag
```

### 2. Create & activate a virtual environment

```bash
python -m venv venv

# macOS/Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note on PyTorch:** If `torch` install is slow, install the CPU-only build first:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> pip install -r requirements.txt
> ```

### 4. Run the app

```bash
python app.py
```

Open: **http://localhost:5000**

---

## Usage Guide

### Step 1: Upload files
Drag-and-drop or click the upload zone. Supported: `.py .js .ts .env .yaml .yml .json .toml .cfg .ini .sh .rb .go .java .cs .cpp .c .rs .tf .md .txt`

### Step 2: Configure your LLM (bottom-right panel)
- Select **Gemini** or **OpenAI**
- Enter a model name (defaults: `gemini-1.5-flash` / `gpt-3.5-turbo`)
- Paste your API key

Get a free Gemini key: https://aistudio.google.com/app/apikey

### Step 3: Chat
Ask questions like:
- *"Generate Python code to upload a file to S3 using my AWS credentials"*
- *"Show me all API keys stored in my config"*
- *"Write a boto3 script that lists all objects in my bucket"*
- *"Create an OpenAI completion call using my stored API key and model"*

### Step 4: Inspect metadata
Use the **API Keys / Configs / Models** tabs in the right panel to view all extracted information.

### Step 5: Filter by file
Use the dropdown above the chat input to restrict questions to a specific file.

---

## Environment Variables (optional)

You can set these in a `.env` file or your shell to avoid entering the LLM key in the UI each session:

```bash
export GEMINI_API_KEY=your_key_here
export OPENAI_API_KEY=your_key_here
```

*(The app currently uses the key entered in the UI — this is for your own scripts.)*

---

## Security Note

This tool is designed for **local development use**. It stores your credentials in:
- `vector_store/meta_store.json` — extracted metadata (plaintext)
- `vector_store/faiss.index` + `metadata.pkl` — embedded chunks

**Do NOT deploy this publicly without adding authentication.**

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `faiss-cpu` install fails | Try `pip install faiss-cpu --no-cache-dir` |
| `sentence-transformers` slow to first load | It downloads the model (~90MB) on first run |
| Gemini error `400 API key invalid` | Double-check the key at aistudio.google.com |
| OpenAI error `insufficient_quota` | Check your OpenAI billing |
| Port 5000 in use | Change `port=5000` in `app.py` to another port |

---

## Tech Stack

| Layer | Tech |
|-------|------|
| Backend | Flask 3.x |
| Embeddings | `sentence-transformers` (all-MiniLM-L6-v2) |
| Vector DB | FAISS (flat L2 index) |
| LLM | Google Gemini / OpenAI GPT |
| Frontend | Vanilla HTML/CSS/JS (no framework) |
| Metadata | JSON file store |
