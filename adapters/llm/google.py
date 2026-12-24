"""Google Gemini API `generateContent`. Needs GOOGLE_API_KEY and GOOGLE_MODEL."""

from adapters.llm.base import LLM

# Endpoint and fields: https://aistudio.google.com/api-reference/generate-content
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


class GoogleLLM(LLM):
    provider = "google"

    def _request(self, prompt: str, schema: dict, key: str) -> tuple[str, dict, dict]:
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            # VERIFY IN PROVIDER DOCS: responseMimeType + responseJsonSchema. The reference
            # lists both; the structured-output guide shows generationConfig.responseFormat
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
            },
        }
        # The key goes in a header, never in the URL, so it cannot end up in an error or log.
        return f"{BASE_URL}/{self.model}:generateContent", {"x-goog-api-key": key}, body

    def _parse(self, data: dict) -> tuple[str, int, int]:
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        # VERIFY IN PROVIDER DOCS: usageMetadata.promptTokenCount / candidatesTokenCount
        usage = data.get("usageMetadata") or {}
        return text, usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0)
