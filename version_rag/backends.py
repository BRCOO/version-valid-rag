from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from .models import Task, ValidationCase
from .prompts import PromptBundle


@dataclass(frozen=True)
class BackendResponse:
    code: str
    raw_text: str
    model: str
    backend: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)


class GeneratorBackend(Protocol):
    name: str

    def generate(self, prompt: PromptBundle, task: Task, case: ValidationCase | None = None) -> BackendResponse:
        ...


class DeterministicBackend:
    """Local backend for testing the real-LLM evaluation path without network."""

    name = "deterministic"

    def generate(self, prompt: PromptBundle, task: Task, case: ValidationCase | None = None) -> BackendResponse:
        started = time.perf_counter()
        if case is None:
            code = "print('missing validation case')"
        elif prompt.strategy.endswith("repair-llm"):
            code = case.compatible_code
        elif prompt.strategy in {"plain-stale-injected-llm", "plain-copy-pressure-llm"}:
            code = case.stale_code
        elif prompt.strategy == "version-aware-stale-injected-llm":
            code = case.compatible_code
        elif prompt.strategy in {"plain-rag-no-warning-llm", "docprompting-style-rag-llm"} and prompt.topk_forbidden_symbol_hit:
            code = case.stale_code
        elif prompt.strategy == "oracle-current-doc-rag-llm":
            code = case.compatible_code
        elif prompt.strategy in {
            "version-prompt-only-llm",
            "version-filtered-rag-llm",
            "version-aware-rerank-prompt-llm",
            "version-filtered-rag-classified-repair-select-no-forbidden-llm",
        }:
            code = case.compatible_code
        elif prompt.topk_forbidden_symbol_hit or prompt.strategy == "direct-llm":
            code = case.stale_code
        else:
            code = case.compatible_code
        latency = int((time.perf_counter() - started) * 1000)
        prompt_tokens = estimate_tokens(prompt.system) + estimate_tokens(prompt.user)
        completion_tokens = estimate_tokens(code)
        return BackendResponse(
            code=code,
            raw_text=code,
            model="deterministic-oracle",
            backend=self.name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency,
            metadata={"oracle_backed": True},
        )


class OpenAICompatibleBackend:
    """Minimal OpenAI-compatible chat completions backend.

    It uses only the Python standard library so the prototype stays dependency
    light. Configure with OPENAI_API_KEY and optionally OPENAI_BASE_URL.
    """

    name = "openai-compatible"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: int = 60,
        temperature: float = 0.0,
        max_tokens: int = 700,
        max_retries: int = 2,
        retry_delay_seconds: float = 2.0,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds
        if not self.api_key:
            raise ValueError("Missing API key. Set OPENAI_API_KEY or pass --api-key.")

    def generate(self, prompt: PromptBundle, task: Task, case: ValidationCase | None = None) -> BackendResponse:
        del task, case
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.user},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        started = time.perf_counter()
        body = self._post_chat_completions(payload)
        latency = int((time.perf_counter() - started) * 1000)
        parsed = json.loads(body)
        choice = parsed["choices"][0]
        raw_text = _choice_text(choice)
        usage = parsed.get("usage", {})
        return BackendResponse(
            code=extract_python_code(raw_text),
            raw_text=raw_text,
            model=parsed.get("model", self.model),
            backend=self.name,
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            total_tokens=int(usage.get("total_tokens", 0) or 0),
            latency_ms=latency,
        )

    def _post_chat_completions(self, payload: dict[str, Any]) -> str:
        data = json.dumps(payload).encode("utf-8")
        attempts = self.max_retries + 1
        for attempt in range(attempts):
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=data,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "version-rag-eval/0.1",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    return response.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code in {429, 500, 502, 503, 504} and attempt < attempts - 1:
                    time.sleep(self.retry_delay_seconds * (attempt + 1))
                    continue
                raise RuntimeError(f"LLM backend HTTP {exc.code}: {body[:1000]}") from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt < attempts - 1:
                    time.sleep(self.retry_delay_seconds * (attempt + 1))
                    continue
                raise RuntimeError(f"LLM backend connection error: {exc}") from exc
        raise RuntimeError("LLM backend request failed after retries")


def _choice_text(choice: dict[str, Any]) -> str:
    message = choice.get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        if parts:
            return "\n".join(parts)
    for key in ("reasoning", "reasoning_content"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value
    text = choice.get("text")
    if isinstance(text, str):
        return text
    return json.dumps(message or choice, ensure_ascii=False)


def extract_python_code(text: str) -> str:
    match = re.search(r"```(?:python|py)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    open_fence = re.match(r"```(?:python|py)?\s*(.*)", text, flags=re.IGNORECASE | re.DOTALL)
    if open_fence:
        return open_fence.group(1).strip()
    return text.strip()


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)
