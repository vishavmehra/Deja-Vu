import type { Observation } from "./types";

/** One line saying what an observation records, from its payload. */
export function finding(o: Observation): string {
  const { from, to, given } = o.payload;
  if (o.kind === "transition" && from && to) return `${from} → ${to}${given ? ` after ${given}` : ""}`;
  return `${o.kind}: ${JSON.stringify(o.payload)}`;
}
