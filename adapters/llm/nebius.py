"""Nebius Token Factory (OpenAI-compatible). Needs NEBIUS_API_KEY and NEBIUS_MODEL."""

from adapters.llm.base import ChatCompletionsLLM


def _portable(schema: dict) -> dict:
    """The schema without the keyword Nebius rejects. LLM._check still enforces it."""
    # Confirmed by live call 2026-12-26 (Qwen/Qwen3-30B-A3B-Instruct-2507): `uniqueItems`
    # gives HTTP 400 "Unimplemented keys"; `maxItems` is accepted, so it is still sent.
    out = {key: value for key, value in schema.items() if key != "uniqueItems"}
    if "properties" in out:
        out["properties"] = {k: _portable(v) for k, v in out["properties"].items()}
    if "items" in out:
        out["items"] = _portable(out["items"])
    return out


class NebiusLLM(ChatCompletionsLLM):
    provider = "nebius"
    # Confirmed against
    # https://docs.tokenfactory.nebius.com/api-reference/inference/create-chat-completion
    # on 2026-12-25: URL, Bearer auth, json_schema {name, schema}, choices[].message.content,
    # usage.prompt_tokens / completion_tokens, statuses 429, 500, 503, 529.
    # Confirmed against https://docs.tokenfactory.nebius.com/ai-models-inference/rate-limits
    # on 2026-12-25: HTTP 429 and Retry-After in seconds.
    url = "https://api.tokenfactory.nebius.com/v1/chat/completions"
    # VERIFY: the chosen NEBIUS_MODEL supports json_schema output (look for "JSON mode"
    # on its model card; the reference's field description also contradicts its own enum)
    # VERIFY: free credit on the owner's account: no free tier is documented (B-06)

    def _request(self, prompt: str, schema: dict, key: str) -> tuple[str, dict, dict]:
        return super()._request(prompt, _portable(schema), key)
