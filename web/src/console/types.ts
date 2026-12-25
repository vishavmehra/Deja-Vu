// The shapes api/main.py returns.

export type Move =
  | "mv_authority" | "mv_accusation" | "mv_threat" | "mv_isolate" | "mv_urgency" | "mv_proof_prop"
  | "mv_block_verify" | "mv_reward" | "mv_rapport" | "mv_handoff" | "mv_install" | "mv_payment";

export const MOVES: Move[] = [
  "mv_authority", "mv_accusation", "mv_threat", "mv_isolate", "mv_urgency", "mv_proof_prop",
  "mv_block_verify", "mv_reward", "mv_rapport", "mv_handoff", "mv_install", "mv_payment",
];

export type ResponseClass = "rc_comply" | "rc_question" | "rc_refuse" | "rc_stall" | "rc_verify" | "rc_family";

export type Status = "private" | "shared" | "quarantined";

export type Observation = {
  schema_version: number;
  obs_id: string;
  family_id: string;
  kind: "transition" | "entity" | "slot";
  payload: Record<string, unknown>;
  decoy_id: string;
  session_id: string;
  status: Status;
};

/**
 * GET /check/{id}/trace returns one of two things: the auditor's explanation, or the raw
 * checker trace with `memories`. Fields only one of them has are optional.
 */
export type Trace = {
  family_id: string | null;
  state: string | null;
  score: number | null;
  graph_version: number | null;
  memories: Observation[];
  check_id?: string;
  next_moves?: [Move, number][];
  reply_key?: string;
  // auditor explanation
  trace_id?: string;
  agent_id?: string;
  kind?: string;
  rule?: unknown;
  missing_obs?: string[];
  decoys?: string[];
  moves_found?: Move[];
  learned_by?: { decoy_id: string; session_id: string; source: Source | null }[];
  // raw fragment score per model, console only
  scam_scores?: Record<string, number>;
  genuine_scores?: Record<string, number>;
  // The stored trace payload: top level on a raw checker trace, under `trace` when explained.
  moves?: Move[][]; // moves per line
  lines?: number;
  stage_ms?: Record<string, number>;
  reason?: string; // verifier decisions
  session_ids?: string[];
  trace?: Pick<Trace, "moves" | "lines" | "stage_ms" | "reason" | "session_ids">;
  // raw checker trace
  gate_match?: number;
  gate_near?: number;
  lang?: string;
  money_moved?: boolean;
};

export type Family = {
  family_id: string;
  label: string;
  scam_class: string;
  created_at: string;
  schema_version: number;
  sessions: number;
  missing_mass: number | null; // 0..1, null until a benchmark has measured it
  missing_mass_scope: "family" | "all_families" | null; // null when unmeasured
  missing_mass_source: Source | null;
};

export type Edge = {
  family_id: string;
  from_move: Move;
  to_move: Move;
  response_class: ResponseClass;
  count: number;
  shared_count: number;
  weighted_count: number;
  schema_version: number;
};

export type FamilyGraph = { family_id: string; graph_version: number; moves: Move[]; edges: Edge[] };

export type Page<T> = { items: T[]; page: number; pages: number };

export type MemoryPage = Page<Observation>;

export type Source = "real" | "simulated";

export type BenchRow = {
  run_id: string;
  seed: number;
  condition: string;
  metric: string; // per-round rows are `<name>@rNN`
  value: number;
  n: number;
  ci_low: number;
  ci_high: number;
  source: Source;
  schema_version: number;
};

export type Bench = Record<Source, BenchRow[]>;
