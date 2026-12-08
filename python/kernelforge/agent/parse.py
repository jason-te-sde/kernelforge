"""Turns a model reply into one proposal, or says exactly what is wrong with it."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

KEYS = ("schedule", "rationale", "expected_effect")


class ReplyFormatError(ValueError):
    """The reply is not one JSON object with exactly the three required keys."""


@dataclass(frozen=True)
class ParsedProposal:
    schedule: dict[str, Any]
    rationale: str
    expected_effect: str


def _holds_object(text: str, start: int) -> bool:
    """True when a JSON object decodes anywhere after `start`; stray braces in prose do not."""
    decoder = json.JSONDecoder()
    position = text.find("{", start)
    while position >= 0:
        try:
            decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            position = text.find("{", position + 1)
        else:
            return True
    return False


def parse_reply(text: str) -> ParsedProposal:
    """Reads the single JSON object in `text`.

    Prose before the first `{` and after the matching `}` is dropped, and so is a code fence
    around the object. A second object, a missing or extra key, or a wrong type is an error.
    """
    start = text.find("{")
    if start < 0:
        raise ReplyFormatError("the reply holds no JSON object")
    try:
        body, end = json.JSONDecoder().raw_decode(text, start)
    except json.JSONDecodeError as error:
        raise ReplyFormatError(f"the reply is not valid JSON: {error.msg}") from None
    if _holds_object(text, end):
        raise ReplyFormatError("the reply holds more than one JSON object; send exactly one")
    missing = [k for k in KEYS if k not in body]
    extra = sorted(set(body) - set(KEYS))
    if missing:
        raise ReplyFormatError(f"missing key(s): {', '.join(missing)}")
    if extra:
        raise ReplyFormatError(f"unexpected key(s): {', '.join(extra)}")
    if not isinstance(body["schedule"], dict):
        raise ReplyFormatError("schedule must be a JSON object")
    for key in ("rationale", "expected_effect"):
        if not isinstance(body[key], str):
            raise ReplyFormatError(f"{key} must be a string")
    return ParsedProposal(body["schedule"], body["rationale"], body["expected_effect"])
