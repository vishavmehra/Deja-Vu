// Read-only client. Every request here is a GET.
import { API_BASE, USE_MOCK } from "../shared/env";
import type { Bench, Family, FamilyGraph, MemoryPage, Page, Status, Trace } from "./types";

// The key is typed in by the operator and kept for the tab only. It is never a VITE_
// variable, because those are written into the built JavaScript (docs/env.template.md).
const KEY_STORE = "dv_console_key";
export const KEY_REJECTED = "dv-key-rejected";

export const getKey = () => sessionStorage.getItem(KEY_STORE) ?? "";
export const setKey = (k: string) => sessionStorage.setItem(KEY_STORE, k);

export class ApiError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

const MESSAGES: Record<number, string> = {
  401: "Enter the console key above. No key was given, or the server did not accept it.",
  404: "Not found.",
};

// 503 has two causes, told apart by `detail`. "Service Unavailable" is what the server sends
// when it has no console key (api/deps.py).
const UNAVAILABLE: Record<string, string> = {
  "Service Unavailable": "Console key not configured on the server.",
  store_unavailable: "The memory store is unavailable. Press Refresh to try again.",
};
const unavailable = (detail: unknown) =>
  (typeof detail === "string" && Object.hasOwn(UNAVAILABLE, detail) && UNAVAILABLE[detail]) || "Service unavailable.";

async function get<T>(path: string, sample: (m: typeof import("./mock")) => T | undefined): Promise<T> {
  if (USE_MOCK) {
    // `?fail=store_unavailable` (or any other detail) shows the matching 503 message.
    const fail = new URLSearchParams(location.search).get("fail");
    if (fail) throw new ApiError(503, unavailable(fail));
    const value = sample(await import("./mock"));
    if (value === undefined) throw new ApiError(404, "Not found in the sample data.");
    return value;
  }
  const res = await fetch(API_BASE + path, { headers: { "X-Console-Key": getKey() } }).catch(() => {
    throw new ApiError(0, `Could not reach the API at ${API_BASE}.`);
  });
  if (res.status === 401) {
    sessionStorage.removeItem(KEY_STORE);
    dispatchEvent(new Event(KEY_REJECTED));
  }
  if (res.status === 503) {
    const body = (await res.json().catch(() => null)) as { detail?: unknown } | null;
    throw new ApiError(503, unavailable(body?.detail));
  }
  if (!res.ok) throw new ApiError(res.status, MESSAGES[res.status] ?? `The API answered HTTP ${res.status}.`);
  return (await res.json()) as T;
}

const enc = encodeURIComponent;

export const getTrace = (id: string) => get<Trace>(`/check/${enc(id)}/trace`, (m) => m.trace(id));
export const getFamilies = (page: number) => get<Page<Family>>(`/families?page=${page}`, (m) => m.familyPage(page));

/** Every family, for the pickers. One request per page of 25. */
export async function getAllFamilies() {
  const all: Family[] = [];
  for (let page = 1, pages = 1; page <= pages; page++) {
    const data = await getFamilies(page);
    all.push(...data.items);
    pages = data.pages;
  }
  return all;
}
export const getGraph = (id: string) => get<FamilyGraph>(`/families/${enc(id)}/graph`, (m) => m.graph(id));
export const getBench = () => get<Bench>("/bench/latest", (m) => m.bench);

export function getMemory(family: string, status: Status | "", page: number) {
  const q = new URLSearchParams({ page: String(page) });
  if (family) q.set("family", family);
  if (status) q.set("status", status);
  return get<MemoryPage>(`/memory?${q}`, (m) => m.memory(family, status, page));
}
