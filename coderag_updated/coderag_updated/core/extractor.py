"""
extractor.py — Extracts API keys, credentials, configs, model names from code files.
"""

import re
from typing import Dict, List

# ── Patterns ────────────────────────────────────────────────────────────────

API_KEY_PATTERNS = [
    # OpenAI
    (r'(?i)(openai[_\-]?api[_\-]?key|OPENAI_API_KEY)\s*[=:]\s*["\']?([A-Za-z0-9\-_]{20,})["\']?', "openai"),
    # AWS Access Key
    (r'(?i)(aws[_\-]?access[_\-]?key[_\-]?id|AWS_ACCESS_KEY_ID)\s*[=:]\s*["\']?([A-Z0-9]{20})["\']?', "aws_access_key"),
    # AWS Secret
    (r'(?i)(aws[_\-]?secret[_\-]?access[_\-]?key|AWS_SECRET_ACCESS_KEY)\s*[=:]\s*["\']?([A-Za-z0-9/+=]{40})["\']?', "aws_secret"),
    # Google / Gemini
    (r'(?i)(google[_\-]?api[_\-]?key|GOOGLE_API_KEY|GEMINI_API_KEY)\s*[=:]\s*["\']?([A-Za-z0-9\-_]{30,})["\']?', "google"),
    # Stripe
    (r'(?i)(stripe[_\-]?(?:secret|api)[_\-]?key|STRIPE_SECRET_KEY)\s*[=:]\s*["\']?(sk_(?:live|test)_[A-Za-z0-9]{20,})["\']?', "stripe"),
    # GitHub token
    (r'(?i)(github[_\-]?token|GITHUB_TOKEN)\s*[=:]\s*["\']?([A-Za-z0-9_]{40})["\']?', "github"),
    # Hugging Face
    (r'(?i)(hf[_\-]?token|HUGGINGFACE_TOKEN|HF_API_TOKEN)\s*[=:]\s*["\']?([A-Za-z0-9_\-]{20,})["\']?', "huggingface"),
    # Generic secret/token
    (r'(?i)(secret[_\-]?key|api[_\-]?key|access[_\-]?token|auth[_\-]?token)\s*[=:]\s*["\']([A-Za-z0-9\-_./+=]{16,})["\']', "generic"),
]

CONFIG_PATTERNS = [
    # DB URLs
    (r'(?i)(database[_\-]?url|db[_\-]?url|DATABASE_URL)\s*[=:]\s*["\']?([^\s\'"]+)["\']?', "db_url"),
    # Host / Port
    (r'(?i)(host|HOST)\s*[=:]\s*["\']?([a-zA-Z0-9.\-_]+)["\']?', "host"),
    (r'(?i)(port|PORT)\s*[=:]\s*["\']?(\d{2,5})["\']?', "port"),
    # S3 bucket
    (r'(?i)(s3[_\-]?bucket|bucket[_\-]?name|S3_BUCKET)\s*[=:]\s*["\']?([a-z0-9.\-_]+)["\']?', "s3_bucket"),
    # Region
    (r'(?i)(aws[_\-]?region|AWS_REGION|REGION)\s*[=:]\s*["\']?([a-z0-9\-]+)["\']?', "aws_region"),
    # Redis
    (r'(?i)(redis[_\-]?url|REDIS_URL)\s*[=:]\s*["\']?([^\s\'"]+)["\']?', "redis_url"),
    # Generic URL
    (r'(?i)(api[_\-]?url|base[_\-]?url|endpoint|API_URL|BASE_URL)\s*[=:]\s*["\']?(https?://[^\s\'"]+)["\']?', "api_url"),
    # Debug / Environment
    (r'(?i)(debug|DEBUG)\s*[=:]\s*["\']?(true|false|True|False|1|0)["\']?', "debug"),
    (r'(?i)(environment|ENV|NODE_ENV|FLASK_ENV)\s*[=:]\s*["\']?([a-zA-Z]+)["\']?', "environment"),
]

MODEL_PATTERNS = [
    # OpenAI models
    (r'(?i)(model|MODEL|model_name|MODEL_NAME)\s*[=:]\s*["\']?(gpt-[a-zA-Z0-9.\-]+|text-[a-zA-Z0-9.\-]+|davinci[a-zA-Z0-9.\-]*)["\']?', "openai_model"),
    # Gemini models
    (r'(?i)(model|MODEL)\s*[=:]\s*["\']?(gemini-[a-zA-Z0-9.\-]+)["\']?', "gemini_model"),
    # Hugging Face models
    (r'(?i)(model|MODEL|model_name|MODEL_NAME)\s*[=:]\s*["\']?([a-zA-Z0-9\-_]+/[a-zA-Z0-9\-_.]+)["\']?', "hf_model"),
    # Claude models
    (r'(?i)(model|MODEL)\s*[=:]\s*["\']?(claude-[a-zA-Z0-9.\-]+)["\']?', "claude_model"),
    # Generic
    (r'(?i)(model[_\-]?id|MODEL_ID)\s*[=:]\s*["\']?([A-Za-z0-9\-_./]+)["\']?', "model_id"),
]

# ── Extractor ────────────────────────────────────────────────────────────────

def extract_metadata(content: str, filename: str) -> Dict:
    """
    Run all pattern groups over file content.
    Returns dict with api_keys, configs, models lists.
    """
    api_keys = []
    configs = []
    models = []

    lines = content.splitlines()

    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            continue

        for pattern, key_type in API_KEY_PATTERNS:
            m = re.search(pattern, line)
            if m:
                groups = m.groups()
                var_name = groups[0] if len(groups) >= 1 else ""
                value = groups[-1] if len(groups) >= 1 else ""
                api_keys.append({
                    "file": filename,
                    "line": line_no,
                    "type": key_type,
                    "variable": var_name.strip(),
                    "value": value.strip(),
                    "raw_line": stripped,
                })

        for pattern, cfg_type in CONFIG_PATTERNS:
            m = re.search(pattern, line)
            if m:
                groups = m.groups()
                var_name = groups[0] if len(groups) >= 1 else ""
                value = groups[-1] if len(groups) >= 1 else ""
                configs.append({
                    "file": filename,
                    "line": line_no,
                    "type": cfg_type,
                    "variable": var_name.strip(),
                    "value": value.strip(),
                    "raw_line": stripped,
                })

        for pattern, model_type in MODEL_PATTERNS:
            m = re.search(pattern, line)
            if m:
                groups = m.groups()
                var_name = groups[0] if len(groups) >= 1 else ""
                value = groups[-1] if len(groups) >= 1 else ""
                models.append({
                    "file": filename,
                    "line": line_no,
                    "type": model_type,
                    "variable": var_name.strip(),
                    "value": value.strip(),
                    "raw_line": stripped,
                })

    # Deduplicate by value
    def dedup(items):
        seen = set()
        out = []
        for item in items:
            key = (item["variable"], item["value"])
            if key not in seen:
                seen.add(key)
                out.append(item)
        return out

    return {
        "api_keys": dedup(api_keys),
        "configs": dedup(configs),
        "models": dedup(models),
    }


def chunk_content(content: str, filename: str, chunk_size: int = 40, overlap: int = 5) -> List[Dict]:
    """
    Split file content into overlapping line-based chunks for vector indexing.
    """
    lines = content.splitlines()
    chunks = []
    i = 0
    chunk_id = 0
    while i < len(lines):
        window = lines[i : i + chunk_size]
        text = "\n".join(window).strip()
        if text:
            chunks.append({
                "chunk_id": f"{filename}::chunk{chunk_id}",
                "filename": filename,
                "start_line": i + 1,
                "end_line": i + len(window),
                "text": text,
            })
            chunk_id += 1
        i += chunk_size - overlap
    return chunks
