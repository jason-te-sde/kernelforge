"""Chat backends: the live hosted API, and a replay of recorded replies.

The key is read from the environment on each call and appears only in the Authorization header:
never in a log, a message or an exception.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import httpx

BASE_URL = "https://inference.do-ai.run/v1"
DEADLINE = "2026-12-21T23:59:59-08:00"

# What the API was seen to accept (probe, 2026-12-11): a request with `max_tokens: 16384` got HTTP
# 200 from kimi-k3.1-pro, deepseek-v4-pro-0813 and qwen3.8-max. Nothing else is sent, so every
# other parameter keeps the model's default.
ACCEPTED_EXTRA_PARAMS: dict[str, Any] = {"max_tokens": 16384}


class TransientApiError(RuntimeError):
    """The provider kept failing (overload, rate limit, timeout) through every retry."""


class ApiError(RuntimeError):
    """The provider rejected the call in a way a retry cannot fix."""


class DeadlinePassed(RuntimeError):
    """A call was attempted after the deadline the credits allow."""


class MissingApiKey(ValueError):
    """The environment variable that holds the API key is not set."""


class ReplayExhausted(RuntimeError):
    """A replay backend was asked for more replies than it recorded."""


@dataclass(frozen=True)
class ChatReply:
    text: str
    response_id: str
    prompt_tokens: int
    completion_tokens: int
    model: str
    created_at: str


class ChatBackend(Protocol):
    def complete(self, messages: list[dict], *, model: str) -> ChatReply: ...


def _now() -> datetime:
    return datetime.now(UTC)


class LiveBackend:
    """Posts to `<base_url>/chat/completions`.

    The body holds `model`, `messages` and `extra_params` only. 429, 5xx (529 included), timeouts
    and connection errors are retried with exponential backoff (1, 2, 4, 8, 16 s), never waiting
    more than `max_wait_s` in total; after that, `TransientApiError`. The deadline is checked
    before every HTTP attempt. `transport`, `clock` and `sleep` exist for tests.
    """

    def __init__(
        self,
        base_url: str = BASE_URL,
        api_key_env: str = "DO_MODEL_ACCESS_KEY",
        timeout_s: float = 180.0,
        max_retries: int = 5,
        max_wait_s: float = 300.0,
        deadline: str = DEADLINE,
        extra_params: dict[str, Any] | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], datetime] = _now,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.max_wait_s = max_wait_s
        self.deadline = datetime.fromisoformat(deadline)
        self.deadline_text = deadline
        self.extra_params = dict(extra_params or {})
        self._transport = transport
        self._clock = clock
        self._sleep = sleep

    def require_key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise MissingApiKey(f"the environment variable {self.api_key_env} is not set")
        return key

    def complete(self, messages: list[dict], *, model: str) -> ChatReply:
        body = {"model": model, "messages": messages, **self.extra_params}
        waited = 0.0
        failure = "no attempt"
        for attempt in range(self.max_retries + 1):
            if self._clock() > self.deadline:
                raise DeadlinePassed(f"no model call after {self.deadline_text}")
            key = self.require_key()
            try:
                with httpx.Client(transport=self._transport, timeout=self.timeout_s) as client:
                    response = client.post(
                        f"{self.base_url}/chat/completions",
                        json=body,
                        headers={"Authorization": f"Bearer {key}"},
                    )
            except httpx.TransportError as error:
                failure = type(error).__name__
            else:
                if response.status_code == 200:
                    return self._reply(response, model)
                if response.status_code != 429 and response.status_code < 500:
                    raise ApiError(
                        f"HTTP {response.status_code}: {response.text.replace(key, '***')[:200]}"
                    )
                failure = f"HTTP {response.status_code}"
            delay = float(2**attempt)
            if attempt == self.max_retries or waited + delay > self.max_wait_s:
                break
            self._sleep(delay)
            waited += delay
        raise TransientApiError(
            f"{model}: the call failed after {attempt + 1} attempts (last: {failure})"
        )

    @staticmethod
    def _reply(response: httpx.Response, model: str) -> ChatReply:
        try:
            data = response.json()
            choice = data["choices"][0]["message"]
            usage = data["usage"]
            created = datetime.fromtimestamp(int(data["created"]), UTC)
            response_id = data.get("id")
            if not isinstance(response_id, str) or not response_id:
                # The ledger refuses to charge an id twice, so every reply needs its own.
                raise ApiError("HTTP 200 without a usable response id")
            return ChatReply(
                text=choice.get("content") or "",
                response_id=response_id,
                prompt_tokens=int(usage["prompt_tokens"]),
                completion_tokens=int(usage["completion_tokens"]),
                model=model,  # the id the call was priced under, whatever alias the API echoes
                created_at=created.strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise ApiError(f"HTTP 200 with an unusable body ({type(error).__name__})") from None


class ReplayBackend:
    """Serves the replies recorded in a transcript or cassette, in order, without any network."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._replies: list[ChatReply] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if "reply_text" not in record:
                continue
            usage = record["usage"]
            self._replies.append(
                ChatReply(
                    record["reply_text"],
                    record["response_id"],
                    int(usage["prompt_tokens"]),
                    int(usage["completion_tokens"]),
                    record["model"],
                    record["created_at"],
                )
            )
        self._next = 0

    def complete(self, messages: list[dict], *, model: str) -> ChatReply:
        if self._next >= len(self._replies):
            raise ReplayExhausted(
                f"{self.path.name} holds {len(self._replies)} replies and all were served"
            )
        reply = self._replies[self._next]
        self._next += 1
        return reply
