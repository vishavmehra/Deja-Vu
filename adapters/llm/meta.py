"""Meta Model API (OpenAI-style chat completions). Needs META_API_KEY and META_MODEL."""

from adapters.llm.base import ChatCompletionsLLM


class MetaLLM(ChatCompletionsLLM):
    provider = "meta"
    # Confirmed against https://dev.meta.ai/docs/features/structured-output on 2026-12-25:
    # URL, Bearer auth, response_format json_schema, choices[0].message.content.
    # The Meta docs name the key MODEL_API_KEY; this project passes META_API_KEY.
    # Confirmed against https://dev.meta.ai/docs/api-reference/chat-completions/schemas
    # on 2026-12-25: usage.prompt_tokens and completion_tokens.
    url = "https://api.meta.ai/v1/chat/completions"
    # Confirmed against https://dev.meta.ai/docs/error-handling on 2026-12-25: retry 429,
    # 500 and 503 with Retry-After; a 504 must not be resent unchanged.
    retry_status = frozenset({429, 500, 503})
    # https://dev.meta.ai/docs/pricing-rate-limits (read 2026-12-25) lists pay-as-you-go
    # prices and no free tier; this project uses no paid service (B-06).
    # VERIFY: any free credit on the owner's account, and that the owner's key works here
