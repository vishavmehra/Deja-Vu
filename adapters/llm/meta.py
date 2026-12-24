"""Meta Model API (OpenAI-style chat completions). Needs META_API_KEY and META_MODEL."""

from adapters.llm.base import ChatCompletionsLLM


class MetaLLM(ChatCompletionsLLM):
    provider = "meta"
    # Endpoint, Bearer auth, response_format: https://dev.meta.ai/docs/features/structured-output
    # The Meta docs name the key MODEL_API_KEY; this project passes META_API_KEY.
    url = "https://api.meta.ai/v1/chat/completions"
    # VERIFY IN PROVIDER DOCS: that the owner's key works on api.meta.ai (the older Llama API
    # at api.llama.com is reported retired, by a non-Meta source)
    # VERIFY IN PROVIDER DOCS: free tier or free credit; https://dev.meta.ai/docs/pricing-rate-limits
    # is reported to list per-token prices, and this project uses no paid service
