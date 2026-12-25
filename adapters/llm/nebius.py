"""Nebius Token Factory (OpenAI-compatible). Needs NEBIUS_API_KEY and NEBIUS_MODEL."""

from adapters.llm.base import ChatCompletionsLLM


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
