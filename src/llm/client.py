"""
LLM client with retries, timeout, circuit breaker, and caching.
Supports Google GenAI (Gemini; Vertex mode supported) and mock providers.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Optional

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

try:
    from google.api_core.exceptions import GoogleAPIError
except ImportError:
    GoogleAPIError = Exception  # no-op when SDK not installed
try:
    from pybreaker import CircuitBreakerError
except ImportError:
    CircuitBreakerError = Exception  # type: ignore

from .cache import LLMCache

logger = logging.getLogger(__name__)

# Global circuit breaker registry (shared across LLM clients)
_circuit_breaker_registry: Any | None = None

# Shared HTTP client for connection pooling (optional)
_shared_http_client: Any = None
_shared_http_client_lock = threading.Lock()


def get_shared_http_client() -> Any:
    """Return a process-wide httpx.Client with connection pooling for LLM API calls."""
    global _shared_http_client
    if _shared_http_client is not None:
        return _shared_http_client
    with _shared_http_client_lock:
        if _shared_http_client is not None:
            return _shared_http_client
        try:
            import httpx

            _shared_http_client = httpx.Client(
                limits=httpx.Limits(max_keepalive_connections=20, keepalive_expiry=30.0),
                timeout=60.0,
            )
        except ImportError:
            pass
        return _shared_http_client


def get_global_circuit_breaker_registry() -> Any | None:
    """Get or create global circuit breaker registry."""
    global _circuit_breaker_registry
    if _circuit_breaker_registry is None:
        from ..resilience import CircuitBreakerRegistry

        _circuit_breaker_registry = CircuitBreakerRegistry()
    return _circuit_breaker_registry


class LLMError(Exception):
    pass


# --- Structured output schemas for your known tasks ---
# Используем "vertex schema" стиль: OBJECT/ARRAY/STRING/INTEGER/NUMBER/BOOLEAN
_TASK_SCHEMAS: dict[str, dict[str, Any]] = {
    "verify": {
        "type": "OBJECT",
        "properties": {
            "valid": {"type": "BOOLEAN"},
            "issues": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": ["valid", "issues"],
    },
    "improve": {
        "type": "OBJECT",
        "properties": {"suggestions": {"type": "ARRAY", "items": {"type": "STRING"}}},
        "required": ["suggestions"],
    },
    "cure": {
        "type": "OBJECT",
        "properties": {"solutions": {"type": "ARRAY", "items": {"type": "STRING"}}},
        "required": ["solutions"],
    },
    "ideas": {
        "type": "OBJECT",
        "properties": {"ideas": {"type": "ARRAY", "items": {"type": "STRING"}}},
        "required": ["ideas"],
    },
"tier1_chunk": {
        "type": "OBJECT",
        "properties": {"summary": {"type": "STRING"}},
        "required": ["summary"],
    },
    "tier1_summarisation": {
        "type": "OBJECT",
        "properties": {
            "summary": {"type": "STRING"},
            "recurring_issues": {"type": "ARRAY", "items": {"type": "STRING"}},
            "top_progress": {"type": "ARRAY", "items": {"type": "STRING"}},
            "cure_highlights": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": ["summary", "recurring_issues", "top_progress", "cure_highlights"],
    },
    "decide_new_agents": {
        "type": "OBJECT",
        "properties": {
            "recommend_new": {"type": "BOOLEAN"},
            "reason": {"type": "STRING"},
            "description": {
                "type": "OBJECT",
                "properties": {
                    "disease_or_focus": {"type": "STRING"},
                    "phase": {"type": "INTEGER"},
                    "intervention": {"type": "STRING"},
                },
                "required": ["disease_or_focus", "phase", "intervention"],
            },
        },
        "required": ["recommend_new", "reason"],
    },
    "synthetic_design": {
        "type": "OBJECT",
        "properties": {
            "designs": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "disease_or_focus": {"type": "STRING"},
                        "phase": {"type": "INTEGER"},
                        "intervention": {"type": "STRING"},
                    },
                    "required": ["disease_or_focus", "phase", "intervention"],
                },
            }
        },
        "required": ["designs"],
    },
    "literature_synthesis": {
        "type": "OBJECT",
        "properties": {
            "synthesis_title": {"type": "STRING"},
            "summary": {"type": "STRING"},
        },
        "required": ["synthesis_title", "summary"],
    },
    "hypothesis_scoring": {
        "type": "OBJECT",
        "properties": {
            "hypothesis": {"type": "STRING"},
            "confidence": {"type": "NUMBER"},
            "reason": {"type": "STRING"},
        },
        "required": ["hypothesis", "confidence", "reason"],
    },
}



def _schema_for_task(task_name: str) -> dict[str, Any] | None:
    """Map arbitrary task_name strings to a known structured-output schema."""
    if not task_name:
        return None
    tn = task_name.lower()

    # Specific first
    if "aggregate_reports" in tn or "tier2" in tn:
        return _TASK_SCHEMAS.get("tier1_summarisation")
    if "tier1" in tn:
        return _TASK_SCHEMAS.get("tier1_chunk")

    if "verify" in tn:
        return _TASK_SCHEMAS.get("verify")
    if "improve" in tn:
        return _TASK_SCHEMAS.get("improve")
    if "cure" in tn or "solution" in tn:
        return _TASK_SCHEMAS.get("cure")
    if "ideas" in tn:
        return _TASK_SCHEMAS.get("ideas")
    if "decide" in tn:
        return _TASK_SCHEMAS.get("decide_new_agents")
    if "synthetic_design" in tn:
        return _TASK_SCHEMAS.get("synthetic_design")
    if "confidence" in tn or "scoring" in tn:
        return _TASK_SCHEMAS.get("hypothesis_scoring")

    return None


def _infer_expect_json(expect_json: bool | None, task_name: str, system: str | None, prompt: str) -> bool:
    """Best-effort inference: default to *not* forcing JSON unless clearly needed."""
    if expect_json is not None:
        return bool(expect_json)

    # If task_name maps to a schema, it is JSON.
    if _schema_for_task(task_name):
        return True

    combined = f"{system or ''}\n{prompt}".lower()
    # Heuristic: if the instruction explicitly asks to return JSON, treat as JSON
    if "return json" in combined or "only valid json" in combined or "output only valid json" in combined:
        return True
    return False

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_blob(text: str) -> str:
    """
    Best-effort: достать JSON, если модель вдруг обернула в ```json ...```
    или добавила лишние слова вокруг.
    """
    if not text:
        return text

    m = _JSON_FENCE_RE.search(text)
    if m:
        return m.group(1).strip()

    # Ищем первый { или [ и последний } или ]
    start_candidates = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not start_candidates:
        return text.strip()
    start = min(start_candidates)

    end_candidates = [text.rfind("}"), text.rfind("]")]
    end = max(end_candidates)
    if end == -1 or end <= start:
        return text.strip()

    return text[start : end + 1].strip()


def _escape_newlines_inside_strings(s: str) -> str:
    out = []
    in_str = False
    esc = False
    for ch in s:
        if in_str:
            if esc:
                esc = False
                out.append(ch)
                continue
            if ch == "\\":
                esc = True
                out.append(ch)
                continue
            if ch == '"':
                in_str = False
                out.append(ch)
                continue
            if ch == "\n":
                out.append("\\n")
                continue
            if ch == "\r":
                out.append("\\r")
                continue
            if ch == "\t":
                out.append("\\t")
                continue
            out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    return "".join(out)


def _find_last_complete_json(text: str) -> str | None:
    if not text:
        return None
    start_candidates = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not start_candidates:
        return None
    start = min(start_candidates)
    stack: list[str] = []
    in_str = False
    esc = False
    last_end: int | None = None

    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
            continue
        if ch in "{[":
            stack.append(ch)
            continue
        if ch in "}]":
            if stack:
                top = stack[-1]
                if (top == "{" and ch == "}") or (top == "[" and ch == "]"):
                    stack.pop()
                    if not stack:
                        last_end = i

    if last_end is None:
        return None
    return text[start : last_end + 1]


def _balance_json_brackets(text: str) -> str:
    if not text:
        return text
    out: list[str] = []
    stack: list[str] = []
    in_str = False
    esc = False

    for ch in text:
        out.append(ch)
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch in "{[":
            stack.append(ch)
            continue
        if ch in "}]":
            if stack:
                top = stack[-1]
                if (top == "{" and ch == "}") or (top == "[" and ch == "]"):
                    stack.pop()

    if in_str:
        out.append('"')
    while stack:
        opener = stack.pop()
        out.append("}" if opener == "{" else "]")
    return "".join(out)


def _normalize_json_text(text: str) -> str:
    blob = _extract_json_blob(text)
    candidates: list[str] = []
    if blob:
        candidates.append(blob)
    fixed = _escape_newlines_inside_strings(blob)
    if fixed and fixed != blob:
        candidates.append(fixed)
    trimmed = _find_last_complete_json(blob)
    if trimmed:
        candidates.append(trimmed)
        trimmed_fixed = _escape_newlines_inside_strings(trimmed)
        if trimmed_fixed != trimmed:
            candidates.append(trimmed_fixed)
    balanced = _balance_json_brackets(blob)
    if balanced and balanced != blob:
        candidates.append(balanced)
        balanced_fixed = _escape_newlines_inside_strings(balanced)
        if balanced_fixed != balanced:
            candidates.append(balanced_fixed)

    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            return json.dumps(obj, ensure_ascii=False)
        except json.JSONDecodeError:
            continue

    snippet = (candidates[-1] if candidates else blob)[:800].replace("\n", "\\n")
    raise LLMError(f"LLM returned invalid JSON: unable to repair. Snippet: {snippet}")


class LLMClient:
    """LLM client: Google GenAI (Gemini, including Vertex mode) or mock."""

    def __init__(
        self,
        provider: str = "google-genai",
        model: str = "gemini-2.5-pro",
        api_key_env: str = "OPENAI_API_KEY",  # ignored; kept for config compatibility
        timeout_seconds: int = 60,
        max_retries: int = 3,
        temperature: float = 0.3,
        cache_dir: Optional[Path | str] = None,
        use_cache: bool = True,
        circuit_breaker_registry: Optional[Any] = None,
    ):
        self.provider = provider
        self.model = model
        self.timeout = timeout_seconds
        self.max_retries = max_retries
        self.temperature = temperature
        self.use_cache = use_cache
        self.cache = LLMCache(cache_dir or "data/llm_cache") if use_cache else None
        self.circuit_breaker_registry = circuit_breaker_registry

    def complete(
            self,
            prompt: str,
            system: str | None = None,
            max_tokens: int = 2048,
            temperature: float | None = None,
            task_name: str = "unknown",
            simulation_id: str = "unknown",
            disease: str = "unknown",
            expect_json: bool | None = None,
            **_ignored: Any,
    ) -> str:
        """Send prompt to LLM with caching and circuit breaker. Retries on transient failures."""
        expect_json = _infer_expect_json(expect_json, task_name, system, prompt)
        schema = _schema_for_task(task_name) if expect_json else None

        # Check cache first (include task_name + expect_json in the key)
        cache_key_prompt = f"TASK={task_name}\nEXPECT_JSON={expect_json}\n{system or ''}\n{prompt}"
        if self.cache:
            cached = self.cache.get(task_name, simulation_id, disease, cache_key_prompt)
            if cached:
                logger.debug("LLM cache hit: %s/%s", task_name, simulation_id)
                from ..utils.prometheus_metrics import increment_llm_cache_hit
                increment_llm_cache_hit()
                return cached
            from ..utils.prometheus_metrics import increment_llm_cache_miss
            increment_llm_cache_miss()

        from ..utils.prometheus_metrics import increment_llm_calls
        increment_llm_calls()

        temp = temperature if temperature is not None else self.temperature
        # JSON mode tends to be more stable at low temperature
        if expect_json and temp is not None:
            temp = min(float(temp), 0.3)

        try:
            if self.circuit_breaker_registry:
                result = self.circuit_breaker_registry.call(
                    f"llm_{self.provider}",
                    self._complete_impl,
                    prompt,
                    system,
                    max_tokens,
                    temp,
                    expect_json,
                    schema,
                )
            else:
                result = self._complete_impl(prompt, system, max_tokens, temp, expect_json, schema)
        except CircuitBreakerError as e:
            logger.warning(
                "LLM circuit breaker open (provider=%s task=%s simulation=%s): %s",
                self.provider,
                task_name,
                simulation_id,
                e,
            )
            raise
        except Exception as e:
            logger.warning(
                "LLM request failed (provider=%s task=%s simulation=%s): %s",
                self.provider,
                task_name,
                simulation_id,
                e,
            )
            raise

        if expect_json and result:
            try:
                result = _normalize_json_text(result)
            except LLMError:
                # One repair attempt: ask the model to output corrected JSON only.
                blob = _extract_json_blob(result)[:4000]
                schema_hint = ""
                if schema:
                    schema_hint = f"\nSchema (vertex style): {json.dumps(schema)}"
                repair_system = (
                    "You are a JSON repair bot. Return ONLY valid JSON. No markdown. No explanations."
                    " Keep values concise; avoid long paragraphs; no line breaks inside strings."
                    + schema_hint
                )
                repair_prompt = (
                    "Fix the following invalid JSON so that it becomes valid JSON"
                    " (and matches the schema, if provided).\n\nINVALID_JSON:\n"
                    + blob
                )
                repaired = self._complete_impl(
                    prompt=repair_prompt,
                    system=repair_system,
                    max_tokens=max_tokens,
                    temperature=0.1,
                    expect_json=True,
                    schema=schema,
                )
                result = _normalize_json_text(repaired)

        if self.cache and result:
            self.cache.set(task_name, simulation_id, disease, cache_key_prompt, result)
        return result


    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((ConnectionError, TimeoutError, GoogleAPIError)),
        reraise=True,
    )
    def _complete_impl(
            self,
            prompt: str,
            system: str | None,
            max_tokens: int,
            temperature: float,
            expect_json: bool,
            schema: dict[str, Any] | None = None,
    ) -> str:
        """Internal implementation: send prompt to LLM."""
        provider = (self.provider or "").lower().strip()
        if provider == "mock":
            return self._mock_complete(prompt, system, expect_json, schema)
        if provider in ("google-genai", "google_genai", "genai"):
            return self._google_genai_complete(
                prompt, system, max_tokens, temperature, expect_json, schema, vertex_required=False
            )
        if provider == "vertex":
            return self._google_genai_complete(
                prompt, system, max_tokens, temperature, expect_json, schema, vertex_required=True
            )
        raise LLMError(f"Unknown provider: {self.provider}. Use 'google-genai' (or alias 'vertex') or 'mock'.")
    def _mock_complete(self, prompt: str, system: str | None, expect_json: bool, schema: dict[str, Any] | None = None) -> str:
        combined = f"{system or ''}\n{prompt}"
        if expect_json or ("valid JSON" in combined) or ("Return JSON" in combined) or ("Only valid JSON" in combined):
            if "issues" in combined and "valid" in combined:
                return '{"valid": true, "issues": []}'
            if "suggestions" in combined:
                return '{"suggestions": ["Mock improvement suggestion"]}'
            if "solutions" in combined:
                return '{"solutions": ["Mock cure hypothesis (no LLM)"]}'
            if "ideas" in combined:
                return '{"ideas": ["Mock idea (no LLM)", "Combination therapy", "Biomarker-driven design"]}'
            if "summary" in combined and "top_progress" in combined:
                return '{"summary": "Mock aggregate summary (no LLM).", "recurring_issues": [], "top_progress": ["aging"], "cure_highlights": []}'
            if "recommend_new" in combined or "description" in combined:
                return '{"recommend_new": false, "reason": "Mock mode; no new agents"}'
            if "designs" in combined:
                return '{"designs": [{"disease_or_focus": "aging", "phase": 2, "intervention": "mock"}]}'
            if "hypothesis" in combined and "confidence" in combined:
                return '{"hypothesis": "Mock hypothesis", "confidence": 0.5, "reason": "No LLM"}'
            # дефолтный JSON, чтобы json.loads не умирал
            return '{"ok": true}'
        return f"[MOCK] Response to prompt length={len(prompt)} system={bool(system)}"

    def _google_genai_complete(
            self,
            prompt: str,
            system: str | None,
            max_tokens: int,
            temperature: float,
            expect_json: bool,
            schema: dict[str, Any] | None = None,
            vertex_required: bool = False,
    ) -> str:
        try:
            from google import genai
            from google.genai import types as genai_types
        except Exception as e:
            raise LLMError(f"google-genai SDK not available: {e}") from e

        project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        location = os.environ.get("VERTEX_LOCATION", "us-central1")
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")

        if project:
            client = genai.Client(vertexai=True, project=project, location=location)
        elif api_key and not vertex_required:
            client = genai.Client(api_key=api_key)
        else:
            raise LLMError(
                "GOOGLE_CLOUD_PROJECT is required for Vertex. "
                "Set GOOGLE_API_KEY (or GEMINI_API_KEY) to use google-genai without Vertex."
            )

        full_prompt = prompt if not system else f"{system}\n\n{prompt}"
        if expect_json:
            full_prompt = "Return ONLY valid JSON. No markdown. No explanation.\n\n" + full_prompt

        cfg_kwargs: dict[str, Any] = {
            "max_output_tokens": max_tokens,
            "temperature": temperature,
        }
        if expect_json:
            cfg_kwargs["response_mime_type"] = "application/json"
            if schema:
                cfg_kwargs["response_schema"] = schema

        response = None
        try:
            config = genai_types.GenerateContentConfig(**cfg_kwargs)
            response = client.models.generate_content(model=self.model, contents=full_prompt, config=config)
        except TypeError:
            response = client.models.generate_content(
                model=self.model,
                contents=full_prompt,
                generation_config=cfg_kwargs,
            )
        except Exception as e:
            logger.warning("google-genai call failed: %s", e)
            raise

        text = getattr(response, "text", None)
        if text is None and getattr(response, "candidates", None):
            try:
                part = response.candidates[0].content.parts[0]
                text = getattr(part, "text", None)
            except Exception:
                text = None
        if not text:
            raise LLMError("Empty completion from google-genai")
        return text.strip()
