import json

import pytest

from kernelforge.agent.parse import ParsedProposal, ReplyFormatError, parse_reply

BODY = {
    "schedule": {"kind": "gemm", "mr": 8},
    "rationale": "wide tiles",
    "expected_effect": "faster",
}
TEXT = json.dumps(BODY)


def test_parse_reply_plain():
    assert parse_reply(TEXT) == ParsedProposal({"kind": "gemm", "mr": 8}, "wide tiles", "faster")


def test_parse_reply_fenced():
    assert parse_reply(f"```json\n{TEXT}\n```").rationale == "wide tiles"
    assert parse_reply(f"```\n{TEXT}\n```").expected_effect == "faster"


def test_parse_reply_with_prose():
    text = f"Here is my proposal.\n{TEXT}\nHope that helps."
    assert parse_reply(text).schedule == {"kind": "gemm", "mr": 8}


def test_parse_reply_two_objects_rejected():
    with pytest.raises(ReplyFormatError, match="more than one"):
        parse_reply(TEXT + "\n" + TEXT)


def test_parse_reply_extra_key_rejected():
    with pytest.raises(ReplyFormatError, match="unexpected.*notes"):
        parse_reply(json.dumps({**BODY, "notes": "x"}))


def test_parse_reply_missing_key_rejected():
    body = {k: v for k, v in BODY.items() if k != "rationale"}
    with pytest.raises(ReplyFormatError, match="missing.*rationale"):
        parse_reply(json.dumps(body))


def test_parse_reply_empty_rejected():
    for text in ("", "   \n", "no json here"):
        with pytest.raises(ReplyFormatError):
            parse_reply(text)


def test_parse_reply_rejects_wrong_types_and_broken_json():
    with pytest.raises(ReplyFormatError, match="schedule"):
        parse_reply(json.dumps({**BODY, "schedule": [1]}))
    with pytest.raises(ReplyFormatError, match="rationale"):
        parse_reply(json.dumps({**BODY, "rationale": 3}))
    with pytest.raises(ReplyFormatError, match="JSON"):
        parse_reply('{"schedule": {')


def test_parse_reply_allows_braces_in_trailing_prose():
    text = f"{TEXT}\nThe {{kc}} block size matters most, and {{ this }} is just prose."
    assert parse_reply(text).rationale == "wide tiles"


def test_parse_reply_rejects_a_second_object_after_brace_prose():
    with pytest.raises(ReplyFormatError, match="more than one"):
        parse_reply(f"{TEXT}\nsee {{kc}} and then {TEXT}")
