"""Provider-agnostic language-model interface (learning plane only).

`complete(prompt, schema) -> dict`. The adapter only transports: `prompt` may
quote hostile scammer text and is sent unchanged, never interpreted.
"""

import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path

import httpx

CACHE_DIR = Path(__file__).resolve().parents[2] / "scratch" / "llm_cache"
MAX_RETRIES = 4  # retries after a rate limit or transient server error
BACKOFF_SECONDS = 2.0  # first wait; doubles each time
MAX_WAIT_SECONDS = 60.0  # cap, also applied to a server's Retry-After
TIMEOUT_SECONDS = 60.0
RETRY_STATUS = {429, 500, 502, 503, 504, 529}
CACHE_VERSION = 1  # schema_version of a cache file; any other version is ignored


class LLMError(Exception):
    """A call failed or the reply was unusable. Never carries keys or prompt text."""


class _BadReply(LLMError):
    """The provider answered, but not with the JSON asked for."""


class LLM:
    """Shared cache, retry and validation. A provider supplies `_request` and `_parse`."""

    provider = ""
    needs_key = True

    def __init__(
        self,
        model: str | None = None,
        *,
        cache_dir: Path | None = CACHE_DIR,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        name = self.provider.upper()
        self.model = model or os.environ.get(f"{name}_MODEL", "")
        if not self.model:
            raise LLMError(f"no model chosen: set {name}_MODEL")
        # Stop at start, not mid-round (env.template.md 5.3). The value is read per call.
        if self.needs_key and not os.environ.get(f"{name}_API_KEY"):
            raise LLMError(f"{name}_API_KEY is not set")
        self.cache_dir = cache_dir
        self.input_tokens = 0  # live calls only; cache hits spend nothing
        self.output_tokens = 0
        self._client = client
        self._sleep = sleep

    def complete(self, prompt: str, schema: dict) -> dict:
        """Return the model's JSON object, checked against `schema`."""
        path = self._cache_path(prompt, schema)
        if path is not None:
            try:
                entry = json.loads(path.read_text(encoding="utf-8"))
                if entry["schema_version"] == CACHE_VERSION:
                    return self._check(json.dumps(entry["reply"]), schema)
            except (OSError, ValueError, KeyError, TypeError, _BadReply):
                pass  # missing or damaged entry: call the provider
        try:
            result = self._check(self._generate(prompt, schema), schema)
        except _BadReply:  # docs/prompts.md: reject and retry once
            result = self._check(self._generate(prompt, schema), schema)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            entry = {"schema_version": CACHE_VERSION, "reply": result}
            tmp.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        return result

    def _check(self, text: str, schema: dict) -> dict:
        """The validator, not the model, enforces the schema (docs/prompts.md rule 10)."""
        value = _validate(text, schema)
        if not _matches(value, schema):
            raise _BadReply("reply does not match the schema")
        return value

    def _cache_path(self, prompt: str, schema: dict) -> Path | None:
        if self.cache_dir is None:
            return None
        # The schema is part of the key: the same prompt under another schema differs.
        blob = json.dumps([self.provider, self.model, prompt, schema], sort_keys=True)
        return self.cache_dir / f"{hashlib.sha256(blob.encode()).hexdigest()}.json"

    def _generate(self, prompt: str, schema: dict) -> str:
        """One logical call to the provider, returning the raw reply text."""
        key = os.environ.get(f"{self.provider.upper()}_API_KEY", "")
        if not key:
            raise LLMError(f"{self.provider.upper()}_API_KEY is not set")
        url, headers, body = self._request(prompt, schema, key)
        data = self._post(url, headers, body)
        try:
            text, tokens_in, tokens_out = self._parse(data)
        except (KeyError, IndexError, TypeError, AttributeError):
            raise _BadReply(f"{self.provider}: unexpected response shape") from None
        self.input_tokens += tokens_in
        self.output_tokens += tokens_out
        return text

    def _post(self, url: str, headers: dict, body: dict) -> object:
        client = self._client or httpx.Client(timeout=TIMEOUT_SECONDS)
        try:
            for attempt in range(MAX_RETRIES + 1):
                wait = BACKOFF_SECONDS * 2**attempt
                try:
                    response = client.post(url, headers=headers, json=body)
                except httpx.TransportError as exc:
                    error = type(exc).__name__
                except (httpx.HTTPError, ValueError) as exc:  # e.g. a malformed key header
                    raise LLMError(f"{self.provider}: {type(exc).__name__}") from None
                else:
                    if response.status_code == 200:
                        try:
                            return response.json()
                        except ValueError:
                            raise _BadReply(f"{self.provider}: reply was not JSON") from None
                    # The body is left out on purpose: it can echo the key or the prompt.
                    error = f"HTTP {response.status_code}"
                    if response.status_code not in RETRY_STATUS:
                        raise LLMError(f"{self.provider}: {error}")
                    try:
                        wait = float(response.headers.get("retry-after", wait))
                    except ValueError:
                        pass  # an HTTP date: keep the computed wait
                if attempt < MAX_RETRIES:
                    self._sleep(min(max(wait, 0.0), MAX_WAIT_SECONDS))
            raise LLMError(f"{self.provider}: gave up after {MAX_RETRIES} retries ({error})")
        finally:
            if self._client is None:
                client.close()

    def _request(self, prompt: str, schema: dict, key: str) -> tuple[str, dict, dict]:
        raise NotImplementedError

    def _parse(self, data: dict) -> tuple[str, int, int]:
        raise NotImplementedError


class ChatCompletionsLLM(LLM):
    """Providers that speak the OpenAI-style chat completions shape."""

    url = ""

    def _request(self, prompt: str, schema: dict, key: str) -> tuple[str, dict, dict]:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": schema},
            },
        }
        return self.url, {"Authorization": f"Bearer {key}"}, body

    def _parse(self, data: dict) -> tuple[str, int, int]:
        usage = data.get("usage") or {}
        text = data["choices"][0]["message"]["content"]
        return text, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)


_EMPTY = {"number": 0, "integer": 0, "boolean": False, "array": [], "object": {}, "null": None}


class FakeLLM(LLM):
    """Deterministic stand-in for tests: no network, no key, no cache.

    Scripted replies are checked only for required keys, so a caller's own handling
    of wrong values can be tested.

    Pass `responder(prompt, schema) -> dict` to script the replies. Without one,
    each required key gets a placeholder of the declared type; strings depend on
    the prompt, so different prompts give different replies.
    """

    provider = "fake"
    needs_key = False

    def __init__(self, responder: Callable[[str, dict], dict] | None = None) -> None:
        super().__init__(model="fake", cache_dir=None)
        self.responder = responder
        self.prompts: list[str] = []

    def _check(self, text: str, schema: dict) -> dict:
        return _validate(text, schema)

    def _generate(self, prompt: str, schema: dict) -> str:
        self.prompts.append(prompt)
        if self.responder is not None:
            return json.dumps(self.responder(prompt, schema))
        tag = hashlib.sha256(prompt.encode()).hexdigest()[:8]
        reply = {}
        for name in schema.get("required", []):
            spec = schema.get("properties", {}).get(name, {})
            if "enum" in spec:
                reply[name] = spec["enum"][0]
            else:
                reply[name] = _EMPTY.get(spec.get("type"), f"fake-{tag}")
        return json.dumps(reply)


def _validate(text: str, schema: dict) -> dict:
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        raise _BadReply("reply was not JSON") from None
    if not isinstance(value, dict):
        raise _BadReply("reply was not a JSON object")
    missing = [key for key in schema.get("required", []) if key not in value]
    if missing:
        raise _BadReply(f"reply is missing keys: {', '.join(missing)}")
    return value


_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "null": type(None),
}


def _matches(value: object, schema: dict) -> bool:
    """The part of JSON Schema that this project's prompts use."""
    kind = schema.get("type")
    if kind is not None:
        if not isinstance(value, _TYPES[kind]) or (isinstance(value, bool) and kind != "boolean"):
            return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if isinstance(value, dict):
        props = schema.get("properties", {})
        if any(key not in value for key in schema.get("required", [])):
            return False
        if schema.get("additionalProperties") is False and set(value) - set(props):
            return False
        return all(_matches(value[key], spec) for key, spec in props.items() if key in value)
    if isinstance(value, list):
        if len(value) > schema.get("maxItems", len(value)):
            return False
        if schema.get("uniqueItems") and any(v in value[:i] for i, v in enumerate(value)):
            return False
        return all(_matches(item, schema.get("items", {})) for item in value)
    return True


def get_llm(name: str | None = None, **kwargs: object) -> LLM:
    """Build the adapter for `name`, or for LLM_PROVIDER. No silent fallback."""
    from adapters.llm.google import GoogleLLM
    from adapters.llm.meta import MetaLLM
    from adapters.llm.nebius import NebiusLLM

    providers = {"meta": MetaLLM, "nebius": NebiusLLM, "google": GoogleLLM, "fake": FakeLLM}
    if not name:
        name = os.environ.get("LLM_PROVIDER", "")
        # env.template.md 2.5: the variable never picks the fake outside tests.
        if name == "fake" and "PYTEST_CURRENT_TEST" not in os.environ:
            providers.pop("fake")
    if name not in providers:
        raise LLMError(f"unknown LLM provider {name!r}: set LLM_PROVIDER to meta, nebius or google")
    return providers[name](**kwargs)
