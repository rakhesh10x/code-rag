"""
vector_store.py — FAISS-based vector store with sentence-transformer embeddings.
Supports add, search, delete-by-file, persist, and load.
"""

import os
import json
import pickle
import numpy as np
from typing import List, Dict, Optional

import faiss
from sentence_transformers import SentenceTransformer

VECTOR_DIR = os.path.join(os.path.dirname(__file__), "..", "vector_store")
INDEX_FILE = os.path.join(VECTOR_DIR, "faiss.index")
META_FILE  = os.path.join(VECTOR_DIR, "metadata.pkl")

MODEL_NAME = "all-MiniLM-L6-v2"   # 384-dim, fast & accurate
DIM = 384

os.makedirs(VECTOR_DIR, exist_ok=True)


class VectorStore:
    def __init__(self):
        self.model = SentenceTransformer(MODEL_NAME)
        self._load_or_init()

    # ── Init / Persist ───────────────────────────────────────────────────────

    def _load_or_init(self):
        if os.path.exists(INDEX_FILE) and os.path.exists(META_FILE):
            self.index = faiss.read_index(INDEX_FILE)
            with open(META_FILE, "rb") as f:
                self.metadata: List[Dict] = pickle.load(f)
        else:
            self.index = faiss.IndexFlatL2(DIM)
            self.metadata: List[Dict] = []

    def save(self):
        faiss.write_index(self.index, INDEX_FILE)
        with open(META_FILE, "wb") as f:
            pickle.dump(self.metadata, f)

    # ── Embedding ────────────────────────────────────────────────────────────

    def _embed(self, texts: List[str]) -> np.ndarray:
        vecs = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return vecs.astype("float32")

    # ── Add ──────────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: List[Dict]):
        """
        chunks: list of dicts with at least keys: chunk_id, filename, text
        """
        if not chunks:
            return
        texts = [c["text"] for c in chunks]
        vecs = self._embed(texts)
        self.index.add(vecs)
        self.metadata.extend(chunks)
        self.save()

    # ── Search ───────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_filename: Optional[str] = None,
    ) -> List[Dict]:
        """
        Semantic search. Optionally filter by filename.
        Returns list of chunk dicts with added 'score' field.
        """
        if self.index.ntotal == 0:
            return []

        q_vec = self._embed([query])
        # Over-fetch when filtering so we can still return top_k after filter
        fetch_k = top_k * 10 if filter_filename else top_k
        fetch_k = min(fetch_k, self.index.ntotal)

        distances, indices = self.index.search(q_vec, fetch_k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            chunk = dict(self.metadata[idx])
            chunk["score"] = float(dist)
            if filter_filename and chunk.get("filename") != filter_filename:
                continue
            results.append(chunk)
            if len(results) >= top_k:
                break

        return results

    # ── Delete by file ───────────────────────────────────────────────────────

    def delete_by_filename(self, filename: str):
        """
        Remove all chunks belonging to a file.
        FAISS FlatIndex doesn't support direct deletion — we rebuild.
        """
        keep = [m for m in self.metadata if m.get("filename") != filename]
        if len(keep) == len(self.metadata):
            return  # nothing to delete

        # Rebuild index
        self.index = faiss.IndexFlatL2(DIM)
        self.metadata = []
        if keep:
            texts = [c["text"] for c in keep]
            vecs = self._embed(texts)
            self.index.add(vecs)
            self.metadata = keep
        self.save()

    # ── List files ───────────────────────────────────────────────────────────

    def list_files(self) -> List[str]:
        return list({m["filename"] for m in self.metadata})

    def chunk_count(self) -> int:
        return self.index.ntotal
