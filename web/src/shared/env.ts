// Public build-time settings. No secrets belong here.
export const API_BASE: string = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000";
export const USE_MOCK: boolean = import.meta.env.VITE_USE_MOCK === "1";
