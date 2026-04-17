"""
app.py — CodeRAG Flask application entry point.
"""

import os
import json
from flask import Flask, request, jsonify, render_template, session
from werkzeug.utils import secure_filename

from core import extract_metadata, chunk_content, VectorStore, MetaStore, RAGChatbot

# ── Config ───────────────────────────────────────────────────────────────────

UPLOAD_DIR     = os.path.join(os.path.dirname(__file__), "uploads")
ALLOWED_EXT    = {".py", ".js", ".ts", ".txt", ".env", ".yaml", ".yml",
                  ".json", ".toml", ".cfg", ".ini", ".sh", ".rb", ".go",
                  ".java", ".cs", ".cpp", ".c", ".rs", ".tf", ".md"}
MAX_FILE_MB    = 5

os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.urandom(24)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_MB * 1024 * 1024

# ── Singletons ───────────────────────────────────────────────────────────────

vs  = VectorStore()
ms  = MetaStore()
bot = RAGChatbot(vs, ms)

# ── Helpers ──────────────────────────────────────────────────────────────────

def allowed(filename: str) -> bool:
    _, ext = os.path.splitext(filename.lower())
    return ext in ALLOWED_EXT


def read_file_safe(path: str) -> str:
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except (UnicodeDecodeError, LookupError):
            continue
    return ""   # binary / unreadable


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


# ── Upload ───────────────────────────────────────────────────────────────────

@app.route("/api/upload", methods=["POST"])
def upload():
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No files provided"}), 400

    results = []
    for f in files:
        fname = secure_filename(f.filename)
        if not fname or not allowed(fname):
            results.append({"file": fname, "status": "skipped", "reason": "unsupported extension"})
            continue

        save_path = os.path.join(UPLOAD_DIR, fname)
        f.save(save_path)
        content = read_file_safe(save_path)
        if not content.strip():
            results.append({"file": fname, "status": "skipped", "reason": "empty or binary file"})
            continue

        # Remove old vectors for this file (re-upload scenario)
        vs.delete_by_filename(fname)
        ms.delete(fname)

        # Extract metadata
        meta = extract_metadata(content, fname)
        ms.upsert(fname, meta)

        # Chunk and embed
        chunks = chunk_content(content, fname)
        vs.add_chunks(chunks)

        results.append({
            "file": fname,
            "status": "ok",
            "lines": len(content.splitlines()),
            "chunks": len(chunks),
            "api_keys": len(meta["api_keys"]),
            "configs": len(meta["configs"]),
            "models": len(meta["models"]),
        })

    return jsonify({"results": results})


# ── Chat ─────────────────────────────────────────────────────────────────────

@app.route("/api/chat", methods=["POST"])
def chat():
    body = request.get_json(force=True)
    question     = body.get("question", "").strip()
    llm_provider = body.get("llm_provider", "gemini").lower()
    llm_api_key  = body.get("llm_api_key", "").strip()
    llm_model    = body.get("llm_model", "").strip()
    filter_file  = body.get("filter_file") or None

    if not question:
        return jsonify({"error": "Empty question"}), 400
    if not llm_api_key:
        return jsonify({"error": "LLM API key is required"}), 400
    if vs.chunk_count() == 0:
        return jsonify({"error": "No files indexed yet. Please upload files first."}), 400

    # Default models
    if not llm_model:
        llm_model = "gemini-1.5-flash" if llm_provider == "gemini" else "gpt-3.5-turbo"

    result = bot.answer(
        question=question,
        llm_provider=llm_provider,
        llm_api_key=llm_api_key,
        llm_model=llm_model,
        filter_file=filter_file,
    )
    return jsonify(result)


# ── Metadata views ───────────────────────────────────────────────────────────

@app.route("/api/keys")
def view_keys():
    ff = request.args.get("file") or None
    return jsonify({"api_keys": ms.all_api_keys(ff)})


@app.route("/api/configs")
def view_configs():
    ff = request.args.get("file") or None
    return jsonify({"configs": ms.all_configs(ff)})


@app.route("/api/models")
def view_models():
    ff = request.args.get("file") or None
    return jsonify({"models": ms.all_models(ff)})


@app.route("/api/files")
def list_files():
    files = vs.list_files()
    stats = ms.stats()
    return jsonify({"files": sorted(files), "stats": stats})


@app.route("/api/delete", methods=["POST"])
def delete_file():
    body = request.get_json(force=True)
    fname = body.get("filename", "").strip()
    if not fname:
        return jsonify({"error": "filename required"}), 400
    vs.delete_by_filename(fname)
    ms.delete(fname)
    fp = os.path.join(UPLOAD_DIR, fname)
    if os.path.exists(fp):
        os.remove(fp)
    return jsonify({"deleted": fname})


# ── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n✦ CodeRAG running at http://localhost:5000\n")
    app.run(host="0.0.0.0", port=7860, debug=False)
