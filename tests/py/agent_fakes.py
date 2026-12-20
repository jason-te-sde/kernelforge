"""Fakes shared by the agent tests: scripted and generating chat backends."""

from __future__ import annotations

import json

import numpy as np

from kernelforge.agent.client import ChatReply
from kernelforge.schedule.space import sample_raw

GOOD_REPLY_KEYS = ("schedule", "rationale", "expected_effect")


def reply_text(
    seed: int, rationale: str = "bigger tiles reuse more of B", kind: str = "gemm"
) -> str:
    """A well-formed reply proposing the random schedule of `kind` drawn with `seed`."""
    body = {
        "schedule": sample_raw(kind, np.random.default_rng(seed)),
        "rationale": rationale,
        "expected_effect": "fewer cache misses",
    }
    return json.dumps(body)


class ScriptedBackend:
    """Replies with the given texts in order; an Exception in the script is raised instead."""

    def __init__(
        self,
        script,
        model="kimi-k3.1-pro",
        prompt_tokens=1000,
        completion_tokens=500,
        prefix="resp",
    ):
        self.script = list(script)
        self.model = model
        self.prefix = prefix
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.calls: list[list[dict]] = []
        self.replies: list[ChatReply] = []

    def complete(self, messages, *, model):
        index = len(self.calls)
        self.calls.append(messages)
        item = self.script[index]
        if isinstance(item, Exception):
            raise item
        reply = ChatReply(
            text=item,
            response_id=f"{self.prefix}-{index}",
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            model=model,
            created_at="2026-12-08T00:00:00Z",
        )
        self.replies.append(reply)
        return reply


class GeneratingBackend:
    """Answers every call with a fresh valid proposal and a fixed token usage."""

    def __init__(
        self, prompt_tokens=2000, completion_tokens=2000, on_call=None, kind="gemm", prefix="gen"
    ):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.on_call = on_call
        self.kind = kind
        self.prefix = prefix
        self.count = 0
        self.replies: list[ChatReply] = []

    def complete(self, messages, *, model):
        self.count += 1
        if self.on_call is not None:
            self.on_call(self.count)
        reply = ChatReply(
            text=reply_text(self.count, kind=self.kind),
            response_id=f"{self.prefix}-{self.count}",
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            model=model,
            created_at="2026-12-08T00:00:00Z",
        )
        self.replies.append(reply)
        return reply
