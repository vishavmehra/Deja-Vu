"""Nebius Token Factory (OpenAI-compatible). Needs NEBIUS_API_KEY and NEBIUS_MODEL."""

from adapters.llm.base import ChatCompletionsLLM


class NebiusLLM(ChatCompletionsLLM):
    provider = "nebius"
    # Endpoint, response_format json_schema:
    # https://docs.tokenfactory.nebius.com/ai-models-inference/json
    url = "https://api.tokenfactory.nebius.com/v1/chat/completions"
    # VERIFY IN PROVIDER DOCS: the chosen NEBIUS_MODEL supports json_schema output
    # VERIFY IN PROVIDER DOCS: free tier or free credit and its rate limits
