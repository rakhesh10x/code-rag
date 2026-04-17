"""
meta_store.py — Simple JSON-backed store for extracted metadata
(api_keys, configs, model_names) keyed by filename.
"""

import os
import json
from typing import Dict, List, Optional

META_PATH = os.path.join(os.path.dirname(__file__), "..", "vector_store", "meta_store.json")
os.makedirs(os.path.dirname(META_PATH), exist_ok=True)


class MetaStore:
    def __init__(self):
        self._data: Dict = self._load()

    # ── Persistence ──────────────────────────────────────────────────────────

    def _load(self) -> Dict:
        if os.path.exists(META_PATH):
            with open(META_PATH, "r") as f:
                return json.load(f)
        return {}

    def _save(self):
        with open(META_PATH, "w") as f:
            json.dump(self._data, f, indent=2)

    # ── Write ────────────────────────────────────────────────────────────────

    def upsert(self, filename: str, metadata: Dict):
        """
        metadata = { api_keys: [...], configs: [...], models: [...] }
        """
        self._data[filename] = metadata
        self._save()

    def delete(self, filename: str):
        if filename in self._data:
            del self._data[filename]
            self._save()

    # ── Read — aggregated across all files ───────────────────────────────────

    def all_api_keys(self, filter_file: Optional[str] = None) -> List[Dict]:
        return self._collect("api_keys", filter_file)

    def all_configs(self, filter_file: Optional[str] = None) -> List[Dict]:
        return self._collect("configs", filter_file)

    def all_models(self, filter_file: Optional[str] = None) -> List[Dict]:
        return self._collect("models", filter_file)

    def _collect(self, key: str, filter_file: Optional[str]) -> List[Dict]:
        out = []
        for fname, meta in self._data.items():
            if filter_file and fname != filter_file:
                continue
            out.extend(meta.get(key, []))
        return out

    # ── Summary for RAG context ───────────────────────────────────────────────

    def context_summary(self, filter_file: Optional[str] = None) -> str:
        """
        Produce a human-readable summary of all metadata for injection into LLM prompt.
        """
        parts = []

        api_keys = self.all_api_keys(filter_file)
        if api_keys:
            parts.append("=== API KEYS & CREDENTIALS ===")
            for item in api_keys:
                parts.append(f"  [{item['type'].upper()}] {item['variable']} = {item['value']}  (file: {item['file']}, line {item['line']})")

        configs = self.all_configs(filter_file)
        if configs:
            parts.append("\n=== CONFIGURATION VALUES ===")
            for item in configs:
                parts.append(f"  [{item['type'].upper()}] {item['variable']} = {item['value']}  (file: {item['file']}, line {item['line']})")

        models = self.all_models(filter_file)
        if models:
            parts.append("\n=== MODEL NAMES ===")
            for item in models:
                parts.append(f"  [{item['type'].upper()}] {item['variable']} = {item['value']}  (file: {item['file']}, line {item['line']})")

        return "\n".join(parts) if parts else "No metadata extracted yet."

    def list_files(self) -> List[str]:
        return list(self._data.keys())

    def stats(self) -> Dict:
        total_keys = sum(len(v.get("api_keys", [])) for v in self._data.values())
        total_cfg  = sum(len(v.get("configs",  [])) for v in self._data.values())
        total_mdl  = sum(len(v.get("models",   [])) for v in self._data.values())
        return {"files": len(self._data), "api_keys": total_keys, "configs": total_cfg, "models": total_mdl}
