"""
chatbot.py — RAG + LLM pipeline.
Supports OpenAI (GPT), Google Gemini, Groq, Oxlo.ai, and xAI Grok
"""

import os
from typing import List, Dict, Optional

SYSTEM_PROMPT = """You are an expert AI coding assistant with access to a user's private project files.
You have been given context extracted from those files including API keys, credentials, configuration values, and relevant code snippets.

Rules:
- Use the exact credentials/keys/configs provided in the context when generating code.
- Do NOT invent placeholder values — use the real values from context.
- Write clean, production-ready, well-commented code.
- If the user asks to generate code, produce a complete runnable example.
- If the requested credentials are not in the context, say so clearly.
"""

# ── OpenAI ────────────────────────────────────────────────────────────────────

def _get_openai_response(prompt: str, api_key: str, model: str = "gpt-3.5-turbo") -> str:
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"[OpenAI Error] {str(e)}"


# ── Google Gemini ─────────────────────────────────────────────────────────────

def _get_gemini_response(prompt: str, api_key: str, model: str = "gemini-1.5-flash") -> str:
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        gm = genai.GenerativeModel(
            model_name=model,
            system_instruction=SYSTEM_PROMPT,
        )
        resp = gm.generate_content(prompt)
        return resp.text.strip()
    except Exception as e:
        return f"[Gemini Error] {str(e)}"


# ── Groq ──────────────────────────────────────────────────────────────────────

def _get_groq_response(prompt: str, api_key: str, model: str = "llama3-8b-8192") -> str:
    """
    Groq uses OpenAI-compatible API. (groq.com — fast inference)
    Free models: llama3-8b-8192, llama3-70b-8192, mixtral-8x7b-32768, gemma2-9b-it
    Get your free API key at: https://console.groq.com
    """
    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"[Groq Error] {str(e)}"


# ── Oxlo.ai ───────────────────────────────────────────────────────────────────

def _get_oxlo_response(prompt: str, api_key: str, model: str = "deepseek-v3.2"):
    """
    Oxlo.ai — Request-based pricing (flat fee per API call, not per token).
    Great for RAG pipelines with long contexts — 10-100x cheaper than token-based providers.
    Models: meta-llama/Llama-3.3-70B-Instruct, deepseek-ai/DeepSeek-V3, Qwen/Qwen3-32B, etc.
    Get your API key at: https://oxlo.ai
    """
    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.oxlo.ai/v1",  # oxlo (not oklo)
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"[Oxlo Error] {str(e)}"


# ── xAI Grok ──────────────────────────────────────────────────────────────────

def _get_grok_response(prompt: str, api_key: str, model: str = "grok-3") -> str:
    """
    xAI Grok — OpenAI-compatible API.
    Models: grok-3, grok-3-fast, grok-2
    Get your API key at: https://console.x.ai
    """
    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.x.ai/v1",
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"[Grok Error] {str(e)}"


# ── Main RAG pipeline ─────────────────────────────────────────────────────────

class RAGChatbot:
    def __init__(self, vector_store, meta_store):
        self.vs = vector_store
        self.ms = meta_store

    def answer(
        self,
        question: str,
        llm_provider: str,
        llm_api_key: str,
        llm_model: str,
        filter_file: Optional[str] = None,
        top_k: int = 6,
    ) -> Dict:

        # 1. Retrieve relevant chunks
        chunks = self.vs.search(question, top_k=top_k, filter_filename=filter_file)

        # 2. Build code-context section
        code_context = ""
        if chunks:
            code_context = "\n\n--- RELEVANT CODE SNIPPETS ---\n"
            for i, c in enumerate(chunks, 1):
                code_context += (
                    f"\n[Snippet {i} | file: {c['filename']} | lines {c['start_line']}-{c['end_line']}]\n"
                    f"{c['text']}\n"
                )

        # 3. Metadata context
        meta_context = self.ms.context_summary(filter_file=filter_file)

        # 4. Build final prompt
        prompt = f"""Below is context extracted from the user's uploaded code files.

{meta_context}
{code_context}

--- USER QUESTION ---
{question}

Please provide a complete, accurate answer or code using the information above.
"""

        # 5. Call LLM based on provider
        if llm_provider == "openai":
            answer = _get_openai_response(prompt, llm_api_key, llm_model or "gpt-3.5-turbo")
        elif llm_provider == "gemini":
            answer = _get_gemini_response(prompt, llm_api_key, llm_model or "gemini-1.5-flash")
        elif llm_provider == "groq":
            answer = _get_groq_response(prompt, llm_api_key, llm_model or "llama3-8b-8192")
        elif llm_provider in ("oxlo", "oklo"):
            answer = _get_oxlo_response(prompt, llm_api_key, llm_model or "meta-llama/Llama-3.3-70B-Instruct")
        elif llm_provider == "grok":
            answer = _get_grok_response(prompt, llm_api_key, llm_model or "grok-3")
        else:
            answer = f"Unknown LLM provider: {llm_provider}. Choose: openai, gemini, groq, oxlo, grok"

        return {
            "answer": answer,
            "sources": [
                {"filename": c["filename"], "lines": f"{c['start_line']}-{c['end_line']}"}
                for c in chunks
            ],
            "meta_used": bool(meta_context.strip() and meta_context != "No metadata extracted yet."),
        }