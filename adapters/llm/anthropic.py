"""Anthropic Claude Messages API. Needs ANTHROPIC_API_KEY and ANTHROPIC_MODEL.

Paid use, approved by the owner on 2026-12-26. Plain HTTPS: no SDK. Learning plane only.
"""

from adapters.llm.base import LLM
from core import config

# Confirmed against the `claude-api` skill (curl/examples.md, shared/tool-use-concepts.md
# "Structured Outputs", shared/error-codes.md; cached 2026-12-10) on 2026-12-26: URL, x-api-key
# and anthropic-version headers, output_config {effort, format {type, schema}}, content[] text
# blocks, stop_reason, usage.input_tokens / output_tokens, statuses 429, 500, 504, 529.
# No temperature (a 400 on this version) and no `thinking` field: the model's default applies.
# No server-side `fallbacks`: a reply from another model would be recorded under this name.
URL = "https://api.anthropic.com/v1/messages"
VERSION = "2026-10-21"
# JSON Schema keywords the API's structured outputs reject. LLM._check still enforces them.
_UNSUPPORTED = frozenset(
    {"uniqueItems", "maxItems", "minItems", "minLength", "maxLength", "minimum", "maximum"}
    | {"exclusiveMinimum", "exclusiveMaximum", "multipleOf"}
)


def _portable(schema: dict) -> dict:
    """The schema without unsupported keywords, and with every listed object closed."""
    out = {key: value for key, value in schema.items() if key not in _UNSUPPORTED}
    if "properties" in out:
        out["properties"] = {k: _portable(v) for k, v in out["properties"].items()}
        out["additionalProperties"] = False  # required by the API
    if "items" in out:
        out["items"] = _portable(out["items"])
    return out


class AnthropicLLM(LLM):
    provider = "anthropic"

    def _request(self, prompt: str, schema: dict, key: str) -> tuple[str, dict, dict]:
        body = {
            "model": self.model,
            "max_tokens": config.LLM_MAX_TOKENS,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {
                "effort": config.LLM_EFFORT,
                "format": {"type": "json_schema", "schema": _portable(schema)},
            },
        }
        return URL, {"x-api-key": key, "anthropic-version": VERSION}, body

    def _parse(self, data: dict) -> tuple[str, int, int]:
        usage = data.get("usage") or {}
        text = ""  # refusal, max_tokens, schema_enforcement_failed: rejected, still counted
        if data["stop_reason"] == "end_turn":
            # The JSON is in the last text block; thinking blocks come before it.
            text = [b["text"] for b in data["content"] if b["type"] == "text"][-1]
        return text, usage.get("input_tokens") or 0, usage.get("output_tokens") or 0
