import { API_BASE, USE_MOCK } from "../shared/env";
import { FALLBACK_REPLY } from "./fallbackReply.generated";

export type Lang = "en" | "hi" | "hi-Latn";
// `lang` is only the person's own pick: without it the server replies in the forward's language.
export type CheckRequest = { text: string; lang?: Lang; money_moved: boolean };

const TIMEOUT_MS = 20_000;
export const MAX_TEXT_CHARS = 10_000; // API_MAX_TEXT_CHARS in core/config.py

// Placeholder only. It is not advice: real sentences come from core/replies.py through the API.
const SAMPLE =
  "[SAMPLE] The first line of the API reply appears here.\n" +
  "[SAMPLE] Later lines of the reply appear here.\n" +
  "[नमूना] हिन्दी उत्तर यहाँ दिखाई देगा।";

// The refusals api/main.py answers with the fixed reply under `reply`.
const REFUSALS: Record<string, number> = { too_large: 413, invalid_request: 422, rate_limited: 429 };

/**
 * A stand-in for the API's answer. `?fail=too_large`, `invalid_request` or `rate_limited`
 * gives that refusal; `?fail=network` gives no answer at all.
 */
function mockResponse({ lang = "en", money_moved }: CheckRequest): Response {
  const fail = new URLSearchParams(location.search).get("fail") ?? "";
  if (fail === "network") throw new TypeError("sample network failure");
  const status = Object.hasOwn(REFUSALS, fail) ? REFUSALS[fail] : undefined;
  if (!status) return Response.json({ reply: SAMPLE, check_id: "sample-check" });
  // The API cannot read the language of a body it refused as too large, so it answers in English;
  // postCheck replaces that reply.
  const known = fail === "too_large" ? FALLBACK_REPLY.en.notMoved
    : FALLBACK_REPLY[lang][money_moved ? "moneyMoved" : "notMoved"];
  return Response.json({ reply: known, code: fail }, { status });
}

/**
 * The text to show for a message. Never throws. A response body with a `reply` is shown
 * whatever its status, except a refusal the API could only word in English: 413, or any refusal
 * of a request without `lang`. Otherwise this is the checker's own degraded reply in `guess`.
 */
export async function postCheck(request: CheckRequest, guess: Lang): Promise<string> {
  try {
    const res = USE_MOCK ? mockResponse(request) : await fetch(`${API_BASE}/check`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
    const body = (await res.json()) as { reply?: unknown } | null;
    if (res.status !== 413 && (res.ok || request.lang) && typeof body?.reply === "string" && body.reply) return body.reply;
  } catch {
    // unreachable, timed out or not JSON: fall through
  }
  return FALLBACK_REPLY[guess][request.money_moved ? "moneyMoved" : "notMoved"];
}
