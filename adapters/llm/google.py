"""Google Gemini API `generateContent`. Needs GOOGLE_API_KEY and GOOGLE_MODEL."""

from adapters.llm.base import LLM

# Confirmed against https://aistudio.google.com/api-reference/generate-content on 2026-12-25:
# path, contents/parts/role, candidates[].content.parts[] with `text` and `thought`,
# and the usageMetadata token counts.
# Confirmed against https://aistudio.google.com/docs/structured-output?generate-content=true
# on 2026-12-25: host, x-goog-api-key header, generationConfig.responseFormat.text.
# That guide says only a subset of JSON Schema is honoured (no uniqueItems): LLM._check
# enforces the whole schema anyway.
# VERIFY: that the chosen GOOGLE_MODEL accepts responseFormat.
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


class GoogleLLM(LLM):
    provider = "google"

    def _request(self, prompt: str, schema: dict, key: str) -> tuple[str, dict, dict]:
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseFormat": {"text": {"mimeType": "APPLICATION_JSON", "schema": schema}}
            },
        }
        # The key goes in a header, never in the URL, so it cannot end up in an error or log.
        return f"{BASE_URL}/{self.model}:generateContent", {"x-goog-api-key": key}, body

    def _parse(self, data: dict) -> tuple[str, int, int]:
        # A candidate cut off early may hold no parts; its tokens were still spent.
        parts = data["candidates"][0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = data.get("usageMetadata") or {}
        # Thought tokens are counted apart from candidate tokens.
        spent = (usage.get("candidatesTokenCount") or 0) + (usage.get("thoughtsTokenCount") or 0)
        return text, usage.get("promptTokenCount") or 0, spent
