// SAMPLE DATA ONLY. Invented to exercise the views; no number here is a measurement.
import { MOVES, type Bench, type BenchRow, type Edge, type Family, type FamilyGraph, type MemoryPage, type Move, type Observation, type ResponseClass, type Status, type Trace } from "./types";

const family = (family_id: string, label: string, scam_class: string, sessions: number): Family => ({
  family_id, label, scam_class, sessions,
  created_at: "2026-12-24T00:00:00Z", schema_version: 1,
  missing_mass: 0.24, missing_mass_scope: "all_families", missing_mass_source: "simulated",
});

export const families: Family[] = [
  family("fam_digital_arrest", "Digital arrest (sample)", "impersonation", 42),
  { ...family("fam_investment", "Investment group (sample)", "investment", 17), missing_mass: 0.41, missing_mass_scope: "family" },
];

const paged = <T>(rows: T[], page: number) =>
  ({ items: rows.slice((page - 1) * 25, page * 25), page, pages: Math.max(1, Math.ceil(rows.length / 25)) });

export const familyPage = (page: number) => paged(families, page);

type SampleEdge = Pick<Edge, "from_move" | "to_move" | "response_class" | "count" | "shared_count">;

const e = (from_move: Move, to_move: Move, response_class: ResponseClass, count: number, shared_count: number): SampleEdge =>
  ({ from_move, to_move, response_class, count, shared_count });

const edges: Record<string, SampleEdge[]> = {
  fam_digital_arrest: [
    e("mv_authority", "mv_accusation", "rc_question", 30, 28),
    e("mv_accusation", "mv_block_verify", "rc_question", 22, 20),
    e("mv_block_verify", "mv_isolate", "rc_comply", 18, 16),
    e("mv_isolate", "mv_handoff", "rc_comply", 14, 11),
    e("mv_handoff", "mv_proof_prop", "rc_question", 10, 8),
    e("mv_proof_prop", "mv_payment", "rc_comply", 9, 7),
    e("mv_accusation", "mv_threat", "rc_refuse", 7, 5),
    e("mv_threat", "mv_urgency", "rc_refuse", 4, 0),
    e("mv_isolate", "mv_threat", "rc_family", 2, 0),
    e("mv_urgency", "mv_payment", "rc_stall", 3, 0),
  ],
  fam_investment: [
    e("mv_rapport", "mv_reward", "rc_question", 12, 9),
    e("mv_reward", "mv_proof_prop", "rc_question", 8, 6),
    e("mv_proof_prop", "mv_install", "rc_comply", 5, 0),
    e("mv_install", "mv_payment", "rc_comply", 4, 3),
  ],
};

export const graph = (id: string): FamilyGraph | undefined => {
  const list = edges[id];
  if (!list) return undefined;
  const seen = new Set(list.flatMap((x) => [x.from_move, x.to_move]));
  return {
    family_id: id,
    graph_version: 12,
    moves: MOVES.filter((m) => seen.has(m)),
    edges: list.map((x) => ({ ...x, family_id: id, weighted_count: x.count, schema_version: 1 })),
  };
};

const classes: ResponseClass[] = ["rc_comply", "rc_question", "rc_refuse", "rc_stall", "rc_verify", "rc_family"];

const observations: Observation[] = Object.entries(edges).flatMap(([family_id, list]) =>
  list.flatMap((edge, i) => {
    const payload = { from: edge.from_move, to: edge.to_move, given: edge.response_class };
    const status: Status = edge.shared_count > 0 ? "shared" : "private";
    return (status === "shared" ? [0, 1, 2] : [0]).map((k): Observation => {
      const d = ((i + k) % classes.length) + 1;
      return {
        schema_version: 1,
        obs_id: `sample-obs-${family_id.slice(4, 7)}-${i}-${k}`,
        family_id,
        kind: "transition",
        payload,
        decoy_id: `decoy_0${d}`,
        session_id: `sample-s${i}${k}`,
        status,
      };
    });
  }),
);

export function memory(family: string, status: Status | "", page: number): MemoryPage {
  const rows = observations.filter((o) => (!family || o.family_id === family) && (!status || o.status === status));
  return paged(rows, page);
}

/** `sample-check` is the auditor's explanation, `sample-check-raw` the checker's own trace. */
export function trace(id: string): Trace | undefined {
  if (id !== "sample-check" && id !== "sample-check-raw") return undefined;
  const memories = observations.filter((o) => o.family_id === "fam_digital_arrest").slice(0, 9);
  const verdict: Trace = {
    check_id: id,
    state: "match",
    family_id: "fam_digital_arrest",
    score: 1.84,
    next_moves: [["mv_handoff", 0.52], ["mv_proof_prop", 0.27], ["mv_payment", 0.14]],
    graph_version: 12,
    reply_key: "reply_match",
    memories,
    scam_scores: { fam_digital_arrest: -9.6, fam_investment: -17.2 },
    genuine_scores: { neg_bank: -16.8 },
  };
  if (id === "sample-check-raw") return { ...verdict, gate_match: 1, gate_near: 0.5, lang: "en", money_moved: false };
  return {
    ...verdict,
    moves_found: ["mv_accusation", "mv_authority", "mv_block_verify", "mv_isolate"],
    learned_by: memories.map((o) => ({ decoy_id: o.decoy_id, session_id: o.session_id, source: "simulated" })),
    trace_id: id,
    trace: { lines: 4, stage_ms: { tag: 40, candidates: 310, counts: 220, align: 6 } },
    agent_id: "checker",
    kind: "check",
    rule: { gate_match: 1, gate_near: 0.5 },
    missing_obs: [],
    decoys: [...new Set(memories.map((o) => o.decoy_id))].sort(),
  };
}

// Metric and condition names as bench/experiments.py, run.py and realeval.py write them.
const row = (source: BenchRow["source"], condition: string, metric: string, value: number, n: number, half = 0): BenchRow => ({
  run_id: `sample-${source}-run`,
  seed: 7,
  condition,
  metric,
  value,
  n,
  ci_low: value - half,
  ci_high: value + half,
  source,
  schema_version: 1,
});

const rounds = (metric: string, condition: string, values: number[], half: number) =>
  values.map((v, i) => row("simulated", condition, `${metric}@r${String(i + 1).padStart(2, "0")}`, v, 50 * (i + 1), half));

export const bench: Bench = {
  simulated: [
    ...rounds("next_top1", "shared_on", [0.3, 0.45, 0.57, 0.63, 0.68], 0.05),
    ...rounds("next_top1", "shared_off", [0.28, 0.31, 0.34, 0.35, 0.36], 0.05),
    ...rounds("missing_mass", "shared_on", [0.6, 0.44, 0.35, 0.28, 0.24], 0.04),
    ...rounds("missing_mass", "uniform", [0.62, 0.52, 0.46, 0.41, 0.37], 0.04),
    ...rounds("missing_mass", "shared_on;family=fam_investment", [0.7, 0.55, 0.41], 0.08),
    row("simulated", "shared_on-minus-shared_off", "next_top1", 0.32, 250, 0.06),
  ],
  real: [
    row("real", "move_model;train=simulated", "next_top1", 0.4, 16, 0.14),
    row("real", "move_model;train=simulated;gate=0.5", "false_alarm_rate", 0.1, 20, 0.08),
  ],
};
