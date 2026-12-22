"""Local LLM generator (Ollama / llama-server / offline grounded extractive) + citation verifier."""

from __future__ import annotations

import os
import re
import time
from typing import List, Optional, Tuple

import httpx

from rag.models import CitationCheck, GeneratedAnswer, PackedContext, RetrievedChunk
from rag.store import code_aware_tokenize

CITATION_RE = re.compile(r"\[([A-Za-z0-9_./\-]+):(\d+)-(\d+)\]")

SYSTEM_PROMPT = (
    "You are a precise technical assistant answering questions strictly from the provided "
    "Helios codebase and documentation excerpts. Every factual claim MUST include an exact "
    "inline citation matching the source header format [file_path:line_start-line_end]. "
    "If the provided context does not fully answer the question, respond with: "
    "'I cannot answer this based on the indexed Helios documentation.'"
)


def verify_citations(answer: str, packed_chunks: List[RetrievedChunk], abstained: bool = False) -> CitationCheck:
    """Regex-verify every [file_path:line_start-line_end] citation against retrieved chunks."""
    if abstained:
        return CitationCheck(
            total_citations=0,
            verified_citations=0,
            invalid_citations=[],
            verified_list=[],
            accuracy=1.0,
        )

    matches = CITATION_RE.findall(answer)
    if not matches:
        return CitationCheck(
            total_citations=0,
            verified_citations=0,
            invalid_citations=[],
            verified_list=[],
            accuracy=0.0,
        )

    verified: List[str] = []
    invalid: List[str] = []
    for file_path, s_str, e_str in matches:
        tag = f"[{file_path}:{s_str}-{e_str}]"
        s_line, e_line = int(s_str), int(e_str)
        if s_line > e_line or s_line < 1:
            invalid.append(tag)
            continue
        ok = False
        for rc in packed_chunks:
            c = rc.chunk
            if c.file_path == file_path and c.line_start <= e_line and s_line <= c.line_end:
                ok = True
                break
        if ok:
            verified.append(tag)
        else:
            invalid.append(tag)

    accuracy = len(verified) / max(1, len(matches))
    return CitationCheck(
        total_citations=len(matches),
        verified_citations=len(verified),
        invalid_citations=invalid,
        verified_list=verified,
        accuracy=round(accuracy, 4),
    )


def _split_evidence_units(text: str) -> List[str]:
    """Split a chunk into clean readable sentences / bullet lines / constant definitions."""
    units: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```") or line.startswith("| :---"):
            continue
        if line.startswith("#"):
            continue
        if len(line) > 220:
            for sent in re.split(r"(?<=[.!?])\s+", line):
                if sent.strip():
                    units.append(sent.strip())
        else:
            units.append(line)
    return units


def _extractive_grounded_answer(query: str, packed: PackedContext) -> str:
    """Deterministic, strictly grounded synthesizer with verified line-level citations."""
    q_toks = set(code_aware_tokenize(query, drop_stopwords=True))
    scored_lines: List[Tuple[float, str, str]] = []
    seen_texts = set()

    for rc in packed.chunks:
        c = rc.chunk
        # Slightly prefer higher-ranked chunks while rewarding exact lexical match
        rank_bonus = max(0.0, 1.5 - (rc.rank - 1) * 0.25)
        for unit in _split_evidence_units(c.text):
            if unit in seen_texts or len(unit) < 12:
                continue
            u_toks = set(code_aware_tokenize(unit, drop_stopwords=True))
            if not u_toks:
                continue
            overlap = len(q_toks & u_toks)
            exact_hits = sum(1 for qt in q_toks if ("-" in qt or "_" in qt) and qt in unit.lower())
            score = overlap * 1.6 + exact_hits * 2.5 + rank_bonus
            if score > rank_bonus:
                seen_texts.add(unit)
                scored_lines.append((score, unit, c.citation))

    scored_lines.sort(key=lambda item: item[0], reverse=True)
    selected = scored_lines[:5]

    if not selected:
        # Fall back to concise leading snippet from top chunk with exact citation.
        top = packed.chunks[0].chunk
        snippet = " ".join(top.text.splitlines()[:3]).strip()[:280]
        return f"From the top matching section:\n- {snippet} {top.citation}"

    bullets = [f"- {line.lstrip('-* ')} {cit}" for _, line, cit in selected]
    return "Based on your indexed files:\n" + "\n".join(bullets)


DEFAULT_MLX_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
_MLX_CACHE: dict[str, tuple[object, object]] = {}


def _mlx_model_is_cached(model_name: str) -> bool:
    hf_home = os.getenv("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    slug = "models--" + model_name.replace("/", "--")
    return os.path.isdir(os.path.join(hf_home, "hub", slug))


def detect_available_llm_backend(
    ollama_url: Optional[str] = None,
    llama_server_url: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    """Probe local Ollama, llama-server, or cached MLX model endpoints."""
    ol = ollama_url or os.getenv("OLLAMA_URL", "http://localhost:11434")
    ls = llama_server_url or os.getenv("LLAMA_SERVER_URL", "http://localhost:8080")
    try:
        r = httpx.get(f"{ol}/api/tags", timeout=0.6)
        if r.status_code == 200:
            models = r.json().get("models", [])
            if models:
                return "ollama", models[0].get("name")
    except Exception:
        pass
    try:
        r = httpx.get(f"{ls}/v1/models", timeout=0.6)
        if r.status_code == 200:
            data = r.json().get("data", [])
            model_id = data[0].get("id") if data else "local-model"
            return "llama_server", model_id
    except Exception:
        pass
    if os.getenv("RAG_LAB_USE_MLX", "0") == "1" and _mlx_model_is_cached(DEFAULT_MLX_MODEL):
        return "mlx", DEFAULT_MLX_MODEL
    return "extractive", None


def mlx_available() -> Tuple[bool, Optional[str]]:
    """Return (available, model_name) for Apple Silicon local MLX inference."""
    try:
        import mlx_lm  # noqa: F401
    except Exception:
        return False, None
    for candidate in (
        "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
    ):
        if _mlx_model_is_cached(candidate):
            return True, candidate
    return False, None


class LocalGenerator:
    """Generates strictly cited answers using Ollama, llama-server, local MLX, or extractive mode."""

    def __init__(
        self,
        backend: str = "auto",
        model: Optional[str] = None,
        ollama_url: str = "http://localhost:11434",
        llama_server_url: str = "http://localhost:8080",
        timeout_s: float = 45.0,
    ) -> None:
        self.ollama_url = ollama_url
        self.llama_server_url = llama_server_url
        self.timeout_s = timeout_s
        if backend == "auto":
            detected, det_model = detect_available_llm_backend(ollama_url, llama_server_url)
            self.backend = detected
            self.model = model or det_model
        else:
            self.backend = backend
            self.model = model or (DEFAULT_MLX_MODEL if backend == "mlx" else None)

    def _call_mlx(self, system_prompt: str, user_prompt: str, max_tokens: int = 320) -> str:
        from mlx_lm import generate as mlx_generate
        from mlx_lm import load as mlx_load

        model_name = self.model or DEFAULT_MLX_MODEL
        if model_name not in _MLX_CACHE:
            _MLX_CACHE[model_name] = mlx_load(model_name)
        model, tokenizer = _MLX_CACHE[model_name]
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(tokenizer, "apply_chat_template"):
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = f"{system_prompt}\n\n{user_prompt}\n\nAnswer:"
        return mlx_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False).strip()

    def _call_ollama(self, user_prompt: str) -> str:
        payload = {
            "model": self.model or "llama3.2:3b",
            "stream": False,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        r = httpx.post(f"{self.ollama_url}/api/chat", json=payload, timeout=self.timeout_s)
        r.raise_for_status()
        return r.json()["message"]["content"].strip()

    def _call_llama_server(self, user_prompt: str) -> str:
        payload = {
            "model": self.model or "local-model",
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        r = httpx.post(
            f"{self.llama_server_url}/v1/chat/completions",
            json=payload,
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()

    def complete_text(self, system: str, user: str) -> str:
        """Auxiliary helper for optional LLM contextualization / HyDE."""
        if self.backend == "ollama":
            payload = {
                "model": self.model or "llama3.2:3b",
                "stream": False,
                "options": {"temperature": 0.2},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            r = httpx.post(f"{self.ollama_url}/api/chat", json=payload, timeout=self.timeout_s)
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
        if self.backend == "llama_server":
            payload = {
                "model": self.model or "local-model",
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            r = httpx.post(
                f"{self.llama_server_url}/v1/chat/completions",
                json=payload,
                timeout=self.timeout_s,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        if self.backend == "mlx":
            return self._call_mlx(system, user, max_tokens=160)
        raise RuntimeError("No live LLM server configured")

    def generate(
        self,
        query: str,
        packed: PackedContext,
        abstained: bool = False,
        abstention_reason: str = "",
    ) -> GeneratedAnswer:
        t0 = time.perf_counter()
        if abstained or not packed.chunks:
            msg = (
                "I cannot answer this based on the indexed Helios documentation."
                + (f" ({abstention_reason})" if abstention_reason else "")
            )
            check = verify_citations(msg, [], abstained=True)
            return GeneratedAnswer(
                answer=msg,
                abstained=True,
                backend="abstained",
                citations=check,
                context_tokens=0,
                generation_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                prompt_preview="",
            )

        user_prompt = (
            f"Question: {query}\n\n"
            f"Context excerpts:\n{packed.formatted_text}\n\n"
            "Answer concisely with exact [file_path:line_start-line_end] citations."
        )
        used_backend = self.backend
        try:
            if self.backend == "ollama":
                text = self._call_ollama(user_prompt)
            elif self.backend == "llama_server":
                text = self._call_llama_server(user_prompt)
            elif self.backend == "mlx":
                text = self._call_mlx(SYSTEM_PROMPT, user_prompt)
            else:
                text = _extractive_grounded_answer(query, packed)
                used_backend = "extractive"
        except Exception:
            text = _extractive_grounded_answer(query, packed)
            used_backend = "extractive"

        is_refusal = "cannot answer this based on the indexed" in text.lower()
        check = verify_citations(text, packed.chunks, abstained=is_refusal)
        return GeneratedAnswer(
            answer=text,
            abstained=is_refusal,
            backend=used_backend,
            citations=check,
            context_tokens=packed.total_tokens,
            generation_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            prompt_preview=user_prompt[:800],
        )
