import json
from datetime import UTC, datetime

import httpx
import pytest

from kernelforge.agent.client import (
    ApiError,
    ChatReply,
    DeadlinePassed,
    LiveBackend,
    MissingApiKey,
    ReplayBackend,
    ReplayExhausted,
    TransientApiError,
)

KEY = "test-key-not-a-secret-1234"
MESSAGES = [{"role": "user", "content": "hi"}]
BEFORE = datetime(2026, 12, 8, tzinfo=UTC)
AFTER = datetime(2026, 12, 22, 8, 0, tzinfo=UTC)  # 2026-12-22 00:00 in UTC-8


def ok_body(content='{"a": 1}') -> dict:
    return {
        "id": "chatcmpl-1",
        "created": 1796688000,
        "model": "some-alias",
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
    }


def backend(handler, monkeypatch, sleeps=None, clock=lambda: BEFORE, **kw) -> LiveBackend:
    monkeypatch.setenv("DO_MODEL_ACCESS_KEY", KEY)
    log = sleeps if sleeps is not None else []
    return LiveBackend(transport=httpx.MockTransport(handler), clock=clock, sleep=log.append, **kw)


def test_complete_posts_only_model_and_messages(monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=ok_body())

    reply = backend(handler, monkeypatch).complete(MESSAGES, model="m1")
    (request,) = seen
    assert str(request.url) == "https://inference.do-ai.run/v1/chat/completions"
    assert json.loads(request.content) == {"model": "m1", "messages": MESSAGES}
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert reply == ChatReply('{"a": 1}', "chatcmpl-1", 11, 7, "m1", reply.created_at)
    assert reply.created_at.startswith("2026-12-")


def test_extra_params_are_added_to_the_body(monkeypatch):
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=ok_body())

    backend(handler, monkeypatch, extra_params={"max_tokens": 4096}).complete(MESSAGES, model="m")
    assert seen == [{"model": "m", "messages": MESSAGES, "max_tokens": 4096}]


def test_retry_on_529_then_success(monkeypatch):
    statuses = iter([529, 429, 503, 200])
    sleeps = []

    def handler(request):
        status = next(statuses)
        return httpx.Response(status, json=ok_body() if status == 200 else {"error": "busy"})

    reply = backend(handler, monkeypatch, sleeps).complete(MESSAGES, model="m")
    assert reply.response_id == "chatcmpl-1"
    assert sleeps == [1, 2, 4]


def test_timeouts_are_retried_then_raise_transient(monkeypatch):
    calls, sleeps = [], []

    def handler(request):
        calls.append(1)
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(TransientApiError, match="6 attempts"):
        backend(handler, monkeypatch, sleeps).complete(MESSAGES, model="m")
    assert len(calls) == 6
    assert sleeps == [1, 2, 4, 8, 16]


def test_total_wait_is_capped(monkeypatch):
    sleeps = []
    handler = lambda request: httpx.Response(529)  # noqa: E731
    with pytest.raises(TransientApiError):
        backend(handler, monkeypatch, sleeps, max_wait_s=5.0).complete(MESSAGES, model="m")
    assert sum(sleeps) <= 5.0


def test_other_client_errors_are_not_retried(monkeypatch):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(400, json={"error": "bad request"})

    with pytest.raises(ApiError, match="400"):
        backend(handler, monkeypatch).complete(MESSAGES, model="m")
    assert len(calls) == 1


def test_deadline_enforced(monkeypatch):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json=ok_body())

    late = backend(handler, monkeypatch, clock=lambda: AFTER)
    with pytest.raises(DeadlinePassed, match="2026-12-21"):
        late.complete(MESSAGES, model="m")
    assert calls == []  # no HTTP at all


def test_deadline_is_checked_before_every_retry(monkeypatch):
    now = [BEFORE]
    calls = []

    def handler(request):
        calls.append(1)
        now[0] = AFTER  # the deadline passes during the first attempt
        return httpx.Response(529)

    with pytest.raises(DeadlinePassed):
        backend(handler, monkeypatch, clock=lambda: now[0]).complete(MESSAGES, model="m")
    assert len(calls) == 1


def test_missing_key_is_reported_by_name_only(monkeypatch):
    monkeypatch.delenv("DO_MODEL_ACCESS_KEY", raising=False)
    # A fixed clock before the deadline: on the wall clock the deadline check would fire first.
    live = LiveBackend(
        transport=httpx.MockTransport(lambda r: httpx.Response(200)), clock=lambda: BEFORE
    )
    with pytest.raises(MissingApiKey, match="DO_MODEL_ACCESS_KEY"):
        live.require_key()
    with pytest.raises(MissingApiKey, match="DO_MODEL_ACCESS_KEY"):
        live.complete(MESSAGES, model="m")


def test_the_key_never_appears_in_an_error(monkeypatch):
    def handler(request):
        return httpx.Response(401, json={"error": "unauthorized"})

    with pytest.raises(ApiError) as caught:
        backend(handler, monkeypatch).complete(MESSAGES, model="m")
    assert KEY not in str(caught.value) and KEY not in repr(caught.value)
    with pytest.raises(TransientApiError) as transient:
        backend(lambda r: httpx.Response(529), monkeypatch).complete(MESSAGES, model="m")
    assert KEY not in str(transient.value)


def test_empty_content_comes_back_as_empty_text(monkeypatch):
    body = ok_body()
    body["choices"][0]["message"]["content"] = None
    reply = backend(lambda r: httpx.Response(200, json=body), monkeypatch).complete(
        MESSAGES, model="m"
    )
    assert reply.text == ""


def test_replay_backend_serves_recorded_replies_in_order(tmp_path):
    path = tmp_path / "cassette.jsonl"
    lines = [
        {
            "messages": MESSAGES,
            "reply_text": f"text-{i}",
            "response_id": f"r{i}",
            "usage": {"prompt_tokens": 10 + i, "completion_tokens": 5},
            "model": "m",
            "created_at": "2026-12-08T00:00:00Z",
        }
        for i in range(2)
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    replay = ReplayBackend(path)
    first = replay.complete(MESSAGES, model="m")
    assert (first.text, first.response_id, first.prompt_tokens) == ("text-0", "r0", 10)
    assert replay.complete(MESSAGES, model="m").response_id == "r1"
    with pytest.raises(ReplayExhausted):
        replay.complete(MESSAGES, model="m")


@pytest.mark.parametrize("bad_id", [None, "", 7, ["x"]])
def test_a_reply_without_a_usable_id_is_refused(monkeypatch, bad_id):
    body = ok_body()
    body["id"] = bad_id
    live = backend(lambda r: httpx.Response(200, json=body), monkeypatch)
    with pytest.raises(ApiError, match="id"):
        live.complete(MESSAGES, model="m")
    del body["id"]
    with pytest.raises(ApiError, match="id"):
        live.complete(MESSAGES, model="m")


def test_an_error_body_that_echoes_the_key_is_redacted(monkeypatch):
    def handler(request):
        return httpx.Response(400, text=f"bad header Authorization: Bearer {KEY} rejected")

    with pytest.raises(ApiError) as caught:
        backend(handler, monkeypatch).complete(MESSAGES, model="m")
    assert KEY not in str(caught.value)
    assert "***" in str(caught.value)


def test_the_params_the_api_was_seen_to_accept_are_max_tokens(monkeypatch):
    """The probe sent max_tokens=16384 to all three models and each answered 200."""
    from kernelforge import cli
    from kernelforge.agent.client import ACCEPTED_EXTRA_PARAMS

    assert ACCEPTED_EXTRA_PARAMS == {"max_tokens": 16384}
    monkeypatch.setenv("DO_MODEL_ACCESS_KEY", KEY)
    assert cli._make_agent_backend().extra_params == {"max_tokens": 16384}
    assert LiveBackend().extra_params == {}  # the class itself sends nothing extra by default
