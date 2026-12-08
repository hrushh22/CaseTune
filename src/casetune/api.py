"""Predictions from any OpenAI-compatible server (Groq, vLLM, llama.cpp), cached on disk.

The cache makes a run resumable and lets the repository reproduce hosted-model results without a key.
Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .prompt import messages
from .schema import Unit

Transport = Callable[[str, dict[str, str], bytes], dict[str, Any]]
MAX_WAIT = 600.0  # a longer retry-after means a daily limit: stop, and resume from the cache another day


class QuotaExhausted(RuntimeError):
    pass


def _http(url: str, headers: dict[str, str], body: bytes) -> dict[str, Any]:
    request = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        data: dict[str, Any] = json.load(response)
    return data


class Client:
    def __init__(
        self,
        base_url: str,
        model: str,
        cache: Path,
        key_env: str | None = None,
        min_interval: float = 0.0,
        extra: dict[str, Any] | None = None,
        transport: Transport = _http,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.cache, self.key_env = model, cache, key_env
        self.min_interval, self.extra, self.transport = min_interval, extra or {}, transport
        self._last = 0.0

    def complete(self, unit: Unit, shots: list[Unit]) -> dict[str, Any]:
        return self.chat(messages(unit, shots))

    def chat(self, turns: list[dict[str, str]]) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": turns,
            "temperature": 0,
            "max_tokens": 1500,
            **self.extra,
        }
        body = json.dumps(payload, sort_keys=True).encode()
        path = self.cache / f"{hashlib.sha256(body).hexdigest()[:32]}.json"
        if path.exists():
            cached: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            return cached
        result = self._send(body)
        self.cache.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result), encoding="utf-8")
        return result

    def _send(self, body: bytes, attempts: int = 6) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "User-Agent": "casetune/0.1"}
        if self.key_env:
            headers["Authorization"] = f"Bearer {os.environ[self.key_env]}"
        for attempt in range(attempts):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = start = time.monotonic()
            try:
                data = self.transport(self.url, headers, body)
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503) or attempt == attempts - 1:
                    raise
                delay = float(e.headers.get("retry-after") or 2**attempt)
                if delay > MAX_WAIT:
                    raise QuotaExhausted(f"retry after {delay:.0f} s") from e
                time.sleep(delay)
                continue
            usage = data.get("usage") or {}
            return {
                "completion": data["choices"][0]["message"].get("content") or "",
                "seconds": round(time.monotonic() - start, 3),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            }
        raise RuntimeError("unreachable")
