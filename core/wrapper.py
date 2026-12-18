"""Ollama model boundary: generation + embeddings, with rate limit, timeouts and typed errors.

All HTTP calls to Ollama go through this module. The UI and RAG code never call Ollama directly.
"""
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

import requests

from core.config import Settings
from core.errors import (
    ModelConnectionError,
    ModelResponseError,
    ModelTimeoutError,
    RateLimitError,
)


@dataclass
class GenerationResult:
    text: str
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    tokens_estimated: bool  # True when Ollama did not report real counts
    model: str

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class CappedOllamaClient:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        session: Optional[requests.Session] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.settings = settings or Settings.from_env()
        self._session = session or requests.Session()
        self._clock = clock  # injectable for tests
        self._calls: deque = deque()
        self._lock = threading.Lock()

    # ---------- public API ----------
    def generate(
        self, prompt: str, system: Optional[str] = None, options: Optional[dict] = None
    ) -> GenerationResult:
        self._check_rate_limit()
        payload = {"model": self.settings.model, "prompt": prompt, "stream": False}
        if system:
            payload["system"] = system
        if options:
            payload["options"] = options

        start = self._clock()
        data = self._post("/api/generate", payload)
        latency = self._clock() - start

        text = data.get("response")
        if not isinstance(text, str):
            raise ModelResponseError("Ollama response missing 'response' field.")

        p, c = data.get("prompt_eval_count"), data.get("eval_count")
        estimated = p is None or c is None
        if estimated:  # fall back to word-count estimate
            p = int(len((system or "").split() + prompt.split()) * 1.3)
            c = int(len(text.split()) * 1.3)
        return GenerationResult(text.strip(), latency, int(p), int(c), estimated, self.settings.model)

    def generate_stream(
        self, prompt: str, system: Optional[str] = None, options: Optional[dict] = None
    ):
        """Yield token events from Ollama, followed by a completed GenerationResult event.

        Each event is a dict: {"event": "token", "text": ...} or
        {"event": "completed", "result": GenerationResult}. Exceptions use the
        same typed errors as generate(); callers must not persist partial output.
        """
        self._check_rate_limit()
        payload = {"model": self.settings.model, "prompt": prompt, "stream": True}
        if system:
            payload["system"] = system
        if options:
            payload["options"] = options

        start = self._clock()
        response = None
        pieces = []
        prompt_tokens = completion_tokens = None
        try:
            try:
                response = self._session.post(
                    self.settings.ollama_base_url + "/api/generate",
                    json=payload, timeout=self.settings.timeout_s, stream=True,
                )
            except requests.exceptions.Timeout as exc:
                raise ModelTimeoutError(
                    f"Ollama timed out after {self.settings.timeout_s}s."
                ) from exc
            except requests.exceptions.ConnectionError as exc:
                raise ModelConnectionError(
                    f"Cannot reach Ollama at {self.settings.ollama_base_url}. Is `ollama serve` running?"
                ) from exc
            except requests.exceptions.RequestException as exc:
                raise ModelResponseError(f"Request to Ollama failed: {exc}") from exc

            if response.status_code != 200:
                hint = " (model not pulled? run `ollama pull <model>`)" if response.status_code == 404 else ""
                raise ModelResponseError(
                    f"Ollama returned HTTP {response.status_code}{hint}: {getattr(response, 'text', '')[:200]}"
                )

            try:
                for raw_line in response.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    if isinstance(raw_line, bytes):
                        raw_line = raw_line.decode("utf-8")
                    try:
                        item = __import__("json").loads(raw_line)
                    except (TypeError, ValueError) as exc:
                        raise ModelResponseError("Ollama returned an invalid streaming JSON line.") from exc
                    if item.get("error"):
                        raise ModelResponseError(f"Ollama streaming error: {item['error']}")
                    token = item.get("response", "")
                    if token:
                        pieces.append(token)
                        yield {"event": "token", "text": token}
                    if item.get("done"):
                        prompt_tokens = item.get("prompt_eval_count")
                        completion_tokens = item.get("eval_count")
            except requests.exceptions.Timeout as exc:
                raise ModelTimeoutError(
                    f"Ollama timed out after {self.settings.timeout_s}s."
                ) from exc
            except requests.exceptions.RequestException as exc:
                raise ModelConnectionError(f"Ollama streaming connection failed: {exc}") from exc

            text = "".join(pieces).strip()
            if not text:
                raise ModelResponseError("Ollama stream completed without any response text.")
            estimated = prompt_tokens is None or completion_tokens is None
            if estimated:
                prompt_tokens = int(len((system or "").split() + prompt.split()) * 1.3)
                completion_tokens = int(len(text.split()) * 1.3)
            result = GenerationResult(
                text, self._clock() - start, int(prompt_tokens), int(completion_tokens),
                estimated, self.settings.model,
            )
            yield {"event": "completed", "result": result}
        finally:
            if response is not None:
                close = getattr(response, "close", None)
                if callable(close):
                    close()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts. Not rate-limited (used for bulk ingestion)."""
        if not texts:
            return []
        data = self._post("/api/embed", {"model": self.settings.embed_model, "input": texts})
        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise ModelResponseError("Ollama returned an unexpected embeddings payload.")
        return vectors

    # ---------- internals ----------
    def _check_rate_limit(self) -> None:
        s = self.settings
        with self._lock:
            now = self._clock()
            while self._calls and now - self._calls[0] >= s.rate_limit_window_s:
                self._calls.popleft()
            if len(self._calls) >= s.rate_limit_calls:
                raise RateLimitError(s.rate_limit_window_s - (now - self._calls[0]))
            self._calls.append(now)

    def _post(self, path: str, payload: dict) -> dict:
        url = self.settings.ollama_base_url + path
        try:
            resp = self._session.post(url, json=payload, timeout=self.settings.timeout_s)
        except requests.exceptions.Timeout as e:  # check before ConnectionError (ConnectTimeout is both)
            raise ModelTimeoutError(f"Ollama timed out after {self.settings.timeout_s}s.") from e
        except requests.exceptions.ConnectionError as e:
            raise ModelConnectionError(
                f"Cannot reach Ollama at {self.settings.ollama_base_url}. Is `ollama serve` running?"
            ) from e
        except requests.exceptions.RequestException as e:
            raise ModelResponseError(f"Request to Ollama failed: {e}") from e

        if resp.status_code != 200:
            hint = " (model not pulled? run `ollama pull <model>`)" if resp.status_code == 404 else ""
            raise ModelResponseError(f"Ollama returned HTTP {resp.status_code}{hint}: {resp.text[:200]}")
        try:
            return resp.json()
        except ValueError as e:
            raise ModelResponseError("Ollama returned non-JSON body.") from e
