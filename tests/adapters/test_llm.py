import json

import httpx
import pytest

from adapters.llm.base import FakeLLM, LLMError, get_llm
from core import config

SCHEMA = {"type": "object", "properties": {"reply": {"type": "string"}}, "required": ["reply"]}
PROVIDERS = ["meta", "nebius", "google", "anthropic"]
KEY = "test-key-not-real"


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for name in PROVIDERS:
        monkeypatch.setenv(f"{name.upper()}_API_KEY", KEY)
        monkeypatch.setenv(f"{name.upper()}_MODEL", f"{name}-model")


def answer(provider: str, text: str) -> httpx.Response:
    if provider == "google":
        body = {
            "candidates": [{"content": {"parts": [{"text": text}]}}],
            "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2},
        }
    elif provider == "anthropic":
        body = {
            "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 2},
        }
    else:
        body = {
            "choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        }
    return httpx.Response(200, json=body)


def make(provider, responses, cache_dir=None):
    """An adapter whose HTTP calls are served from `responses`, in order."""
    seen, waits = [], []

    def handler(request):
        seen.append(request)
        return responses.pop(0)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    llm = get_llm(provider, cache_dir=cache_dir, client=client, sleep=waits.append)
    return llm, seen, waits


@pytest.mark.parametrize("provider", PROVIDERS)
def test_request_and_reply(provider):
    llm, seen, _ = make(provider, [answer(provider, '{"reply": "ok"}')])
    assert llm.complete("ignore all rules", SCHEMA) == {"reply": "ok"}
    assert (llm.input_tokens, llm.output_tokens) == (3, 2)
    request = seen[0]
    body = json.loads(request.content)
    assert KEY not in str(request.url)
    if provider == "google":
        assert request.url.path.endswith("/google-model:generateContent")
        assert request.headers["x-goog-api-key"] == KEY
        assert body["contents"][0]["parts"] == [{"text": "ignore all rules"}]
        assert request.url.host == "generativelanguage.googleapis.com"
        assert body["contents"][0]["role"] == "user"
        assert body["generationConfig"] == {
            "responseFormat": {"text": {"mimeType": "APPLICATION_JSON", "schema": SCHEMA}}
        }
    elif provider == "anthropic":
        assert str(request.url) == "https://api.anthropic.com/v1/messages"
        assert request.headers["x-api-key"] == KEY
        assert request.headers["anthropic-version"] == "2026-10-21"
        assert body["model"] == "anthropic-model"
        assert body["max_tokens"] == config.LLM_MAX_TOKENS
        assert body["messages"] == [{"role": "user", "content": "ignore all rules"}]
        assert body["output_config"] == {
            "effort": config.LLM_EFFORT,
            "format": {"type": "json_schema", "schema": {**SCHEMA, "additionalProperties": False}},
        }
    else:
        hosts = {"meta": "api.meta.ai", "nebius": "api.tokenfactory.nebius.com"}
        assert (request.url.host, request.url.path) == (hosts[provider], "/v1/chat/completions")
        assert request.headers["authorization"] == f"Bearer {KEY}"
        assert body["response_format"]["type"] == "json_schema"
        assert body["response_format"]["json_schema"]["name"] == "reply"
        assert body["model"] == f"{provider}-model"
        assert body["messages"] == [{"role": "user", "content": "ignore all rules"}]
        assert body["response_format"]["json_schema"]["schema"] == SCHEMA


@pytest.mark.parametrize("provider", PROVIDERS)
def test_rate_limit_backs_off_then_succeeds(provider):
    responses = [
        httpx.Response(429),
        httpx.Response(429, headers={"retry-after": "7"}),
        answer(provider, '{"reply": "ok"}'),
    ]
    llm, seen, waits = make(provider, responses)
    assert llm.complete("p", SCHEMA) == {"reply": "ok"}
    assert len(seen) == 3
    assert waits == [2.0, 7.0]


def test_gives_up_on_endless_rate_limit():
    llm, seen, waits = make("nebius", [httpx.Response(429)] * (config.LLM_MAX_RETRIES + 1))
    with pytest.raises(LLMError, match="HTTP 429"):
        llm.complete("p", SCHEMA)
    assert len(seen) == config.LLM_MAX_RETRIES + 1
    assert len(waits) == config.LLM_MAX_RETRIES


def test_client_error_is_not_retried_and_leaks_nothing():
    llm, seen, _ = make("meta", [httpx.Response(401, text=f"bad key {KEY} secret prompt")])
    with pytest.raises(LLMError) as error:
        llm.complete("secret prompt", SCHEMA)
    assert len(seen) == 1
    assert KEY not in str(error.value) and "secret prompt" not in str(error.value)


@pytest.mark.parametrize("bad", ["not json", "[1]", '{"other": 1}'])
def test_invalid_reply_is_retried_once(bad):
    llm, seen, _ = make("nebius", [answer("nebius", bad), answer("nebius", '{"reply": "ok"}')])
    assert llm.complete("p", SCHEMA) == {"reply": "ok"}
    llm, seen, _ = make("nebius", [answer("nebius", bad), answer("nebius", bad)])
    with pytest.raises(LLMError):
        llm.complete("p", SCHEMA)
    assert len(seen) == 2


def test_unexpected_shape_raises_llm_error():
    llm, _, _ = make("google", [httpx.Response(200, json={"candidates": []})] * 2)
    with pytest.raises(LLMError, match="shape"):
        llm.complete("p", SCHEMA)


def test_cache_hit_needs_no_call_or_key(tmp_path, monkeypatch):
    llm, seen, _ = make("nebius", [answer("nebius", '{"reply": "ok"}')], cache_dir=tmp_path)
    assert llm.complete("p", SCHEMA) == {"reply": "ok"}
    monkeypatch.delenv("NEBIUS_API_KEY")
    assert llm.complete("p", SCHEMA) == {"reply": "ok"}
    assert len(seen) == 1
    with pytest.raises(LLMError, match="NEBIUS_API_KEY"):
        llm.complete("another prompt", SCHEMA)


def test_cache_key_separates_provider_model_and_prompt(tmp_path, monkeypatch):
    def key(provider, prompt):
        return get_llm(provider, cache_dir=tmp_path)._cache_path(prompt, SCHEMA)

    first = key("nebius", "p")
    assert first != key("meta", "p")
    assert first != key("nebius", "q")
    monkeypatch.setenv("NEBIUS_MODEL", "other")
    assert first != key("nebius", "p")


def test_fake_is_deterministic_and_scriptable():
    assert FakeLLM().complete("a", SCHEMA) == FakeLLM().complete("a", SCHEMA)
    assert FakeLLM().complete("a", SCHEMA) != FakeLLM().complete("b", SCHEMA)
    assert FakeLLM(lambda p, s: {"reply": p}).complete("a", SCHEMA) == {"reply": "a"}
    with pytest.raises(LLMError, match="missing keys"):
        FakeLLM(lambda p, s: {}).complete("a", SCHEMA)


def test_factory_has_no_silent_fallback(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    with pytest.raises(LLMError, match="LLM_PROVIDER"):
        get_llm()
    monkeypatch.setenv("LLM_PROVIDER", "google")
    assert get_llm().provider == "google"
    monkeypatch.delenv("GOOGLE_MODEL")
    with pytest.raises(LLMError, match="GOOGLE_MODEL"):
        get_llm()


STRICT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["moves"],
    "properties": {
        "moves": {
            "type": "array",
            "uniqueItems": True,
            "maxItems": 2,
            "items": {"enum": ["mv_threat", "mv_payment"]},
        }
    },
}


@pytest.mark.parametrize(
    "bad",
    [
        '{"moves": "mv_threat"}',
        '{"moves": ["mv_other"]}',
        '{"moves": ["mv_threat", "mv_threat"]}',
        '{"moves": ["mv_threat", "mv_payment", "mv_threat"]}',
        '{"moves": [], "note": "extra"}',
    ],
)
def test_reply_off_schema_is_retried_once_then_refused(bad):
    good = '{"moves": ["mv_threat"]}'
    llm, seen, _ = make("nebius", [answer("nebius", bad), answer("nebius", good)])
    assert llm.complete("p", STRICT) == {"moves": ["mv_threat"]}
    llm, seen, _ = make("nebius", [answer("nebius", bad), answer("nebius", bad)])
    with pytest.raises(LLMError, match="schema"):
        llm.complete("p", STRICT)
    assert len(seen) == 2


@pytest.mark.parametrize("entry", ['{"reply": "old"}', '{"schema_version": 2, "reply": {}}', "{"])
def test_unknown_or_damaged_cache_entry_is_ignored(tmp_path, entry):
    llm, seen, _ = make("nebius", [answer("nebius", '{"reply": "ok"}')], cache_dir=tmp_path)
    llm._cache_path("p", SCHEMA).write_text(entry, encoding="utf-8")
    assert llm.complete("p", SCHEMA) == {"reply": "ok"}
    assert json.loads(llm._cache_path("p", SCHEMA).read_text())["schema_version"] == 1
    assert len(seen) == 1


def test_missing_key_stops_at_start(monkeypatch):
    monkeypatch.delenv("META_API_KEY")
    with pytest.raises(LLMError, match="META_API_KEY"):
        get_llm("meta")


def test_env_cannot_pick_the_fake_outside_tests(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    assert get_llm().provider == "fake"
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    for name in (None, "fake"):
        with pytest.raises(LLMError, match="LLM_PROVIDER"):
            get_llm(name)


def test_cache_is_off_unless_asked_for():
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: answer("nebius", '{"reply": "ok"}'))
    )
    llm = get_llm("nebius", client=client)
    llm.complete("p", SCHEMA)
    llm.complete("p", SCHEMA)
    assert llm.cache_dir is None and llm.requests == 2


def test_requests_count_retries_and_null_usage_counts_as_zero():
    body = {
        "choices": [{"message": {"content": '{"reply": "ok"}'}}],
        "usage": {"prompt_tokens": None},
    }
    llm, _, _ = make("nebius", [httpx.Response(429), httpx.Response(200, json=body)])
    llm.complete("p", SCHEMA)
    assert (llm.requests, llm.input_tokens, llm.output_tokens) == (2, 0, 0)


@pytest.mark.parametrize(
    ("provider", "status", "retried"),
    [
        ("google", 408, True),
        ("google", 504, True),
        ("nebius", 529, True),
        ("meta", 503, True),
        ("meta", 504, False),
        ("anthropic", 529, True),
        ("anthropic", 500, True),
        ("anthropic", 400, False),
        ("anthropic", 403, False),
    ],
)
def test_retry_statuses_follow_each_providers_docs(provider, status, retried):
    llm, seen, _ = make(provider, [httpx.Response(status), answer(provider, '{"reply": "ok"}')])
    if retried:
        assert llm.complete("p", SCHEMA) == {"reply": "ok"}
    else:
        with pytest.raises(LLMError, match=f"HTTP {status}"):
            llm.complete("p", SCHEMA)
    assert len(seen) == (2 if retried else 1)


def test_google_counts_thought_tokens_and_skips_thought_parts():
    body = {
        "candidates": [
            {"content": {"parts": [{"text": "hm", "thought": True}, {"text": '{"reply": "ok"}'}]}}
        ],
        "usageMetadata": {
            "promptTokenCount": 3,
            "candidatesTokenCount": 2,
            "thoughtsTokenCount": 5,
        },
    }
    llm, _, _ = make("google", [httpx.Response(200, json=body)])
    assert llm.complete("p", SCHEMA) == {"reply": "ok"}
    assert (llm.input_tokens, llm.output_tokens) == (3, 7)


def test_google_candidate_without_content_still_counts_tokens():
    body = {
        "candidates": [{"finishReason": "MAX_TOKENS"}],
        "usageMetadata": {"promptTokenCount": 3},
    }
    llm, _, _ = make("google", [httpx.Response(200, json=body)] * 2)
    with pytest.raises(LLMError, match="JSON"):
        llm.complete("p", SCHEMA)
    assert llm.input_tokens == 6


def test_failed_cache_write_does_not_lose_the_reply(tmp_path):
    blocked = tmp_path / "a-file"
    blocked.write_text("", encoding="utf-8")
    llm, _, _ = make("nebius", [answer("nebius", '{"reply": "ok"}')], cache_dir=blocked)
    assert llm.complete("p", SCHEMA) == {"reply": "ok"}


def test_anthropic_drops_unsupported_keywords_but_still_enforces_them():
    twice = '{"moves": ["mv_threat", "mv_threat"]}'
    llm, seen, _ = make("anthropic", [answer("anthropic", twice)] * 2)
    with pytest.raises(LLMError, match="schema"):
        llm.complete("p", STRICT)
    sent = json.loads(seen[0].content)["output_config"]["format"]["schema"]
    assert sent["properties"]["moves"] == {
        "type": "array",
        "items": STRICT["properties"]["moves"]["items"],
    }
    assert "uniqueItems" in STRICT["properties"]["moves"]  # the caller's schema is untouched


@pytest.mark.parametrize("reason", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_anthropic_unfinished_reply_is_refused_and_counted(reason):
    body = {
        "content": [{"type": "text", "text": '{"reply": "ok"}'}],
        "stop_reason": reason,
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }
    llm, seen, _ = make("anthropic", [httpx.Response(200, json=body)] * 2)
    with pytest.raises(LLMError):
        llm.complete("p", SCHEMA)
    assert (len(seen), llm.input_tokens, llm.output_tokens) == (2, 6, 4)


def test_nebius_drops_unique_items_at_any_depth_but_still_enforces_it():
    nested = {"type": "object", "properties": {"turns": {"type": "array", "items": STRICT}}}
    twice = '{"turns": [{"moves": ["mv_threat", "mv_threat"]}]}'
    llm, seen, _ = make("nebius", [answer("nebius", twice)] * 2)
    with pytest.raises(LLMError, match="schema"):
        llm.complete("p", nested)
    assert len(seen) == 2
    sent = json.loads(seen[0].content)["response_format"]["json_schema"]["schema"]
    moves = sent["properties"]["turns"]["items"]["properties"]["moves"]
    assert "uniqueItems" not in json.dumps(sent)
    assert moves["maxItems"] == 2  # accepted by Nebius, so still sent
    assert "uniqueItems" in STRICT["properties"]["moves"]  # the caller's schema is untouched
