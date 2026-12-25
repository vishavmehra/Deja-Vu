import { useState, type FormEvent } from "react";
import { getTrace } from "../api";
import { finding } from "../finding";
import type { Trace } from "../types";
import { Chip, Table, useLoad, View } from "../ui";
import { USE_MOCK } from "../../shared/env";

export function TraceView({ id }: { id: string }) {
  const [input, setInput] = useState(id);
  const open = (e: FormEvent) => {
    e.preventDefault();
    location.hash = `/trace/${encodeURIComponent(input.trim())}`;
  };
  const picker = (
    <form onSubmit={open} className="controls">
      <label>Check ID <input value={input} onChange={(e) => setInput(e.target.value)} required /></label>
      <button type="submit">Open trace</button>
      {USE_MOCK && <a href="#/trace/sample-check">Open the sample trace</a>}
    </form>
  );
  return (
    <>
      {id ? <Loaded id={id} picker={picker} /> : (
        <section>
          <h1>Why was this flagged?</h1>
          <p className="muted">Enter a check ID to see the memories behind that decision.</p>
          {picker}
        </section>
      )}
    </>
  );
}

function Loaded({ id, picker }: { id: string; picker: React.ReactNode }) {
  const load = useLoad(() => getTrace(id), id);
  return (
    <View title="Why was this flagged?" intro={`Decision trace for ${id}`} load={load} controls={picker}
      notFound="No trace recorded for this check.">
      {(t: Trace) => <Decision t={t} />}
    </View>
  );
}

/** The gate used (docs/flow.md section 10), in words; any other rule is shown as stored. */
function ruleText(rule: unknown): string | undefined {
  if (rule === undefined || rule === null || typeof rule === "string") return rule ?? undefined;
  const { gate_match, gate_near } = rule as { gate_match?: number; gate_near?: number };
  return gate_match === undefined ? JSON.stringify(rule)
    : `match at a score of ${gate_match} or more, near match from ${gate_near}`;
}

function Decision({ t }: { t: Trace }) {
  // The auditor's list also names decoys that corroborated a memory.
  const decoys = t.decoys ?? [...new Set(t.memories.map((m) => m.decoy_id))].sort();
  const rule = ruleText(t.rule ?? (t.gate_match === undefined ? undefined : { gate_match: t.gate_match, gate_near: t.gate_near }));
  const stored = t.trace ?? t;
  const moves = t.moves_found ?? [...new Set(stored.moves?.flat())];
  const stages = Object.entries(stored.stage_ms ?? {});
  const scores = ([["scam family", t.scam_scores], ["ordinary contact", t.genuine_scores]] as const)
    .flatMap(([kind, map]) => Object.entries(map ?? {}).map(([model, score]) => ({ kind, model, score })))
    .sort((a, b) => b.score - a.score);
  const isCheck = t.state != null;
  return (
    <>
      <dl className="facts">
        {t.kind && <div><dt>Decision</dt><dd>{t.kind}</dd></div>}
        <div><dt>State</dt><dd>{t.state ?? "not recorded"}</dd></div>
        <div><dt>Family</dt><dd>{t.family_id ? <a href={`#/graph/${t.family_id}`}>{t.family_id}</a> : "none"}</dd></div>
        <div><dt>Confidence (log-likelihood ratio per move)</dt><dd>{t.score?.toFixed(2) ?? "not recorded"}</dd></div>
        <div><dt>Graph version</dt><dd>{t.graph_version ?? "not recorded"}</dd></div>
        {t.reply_key && <div><dt>Reply key</dt><dd>{t.reply_key}</dd></div>}
      </dl>
      {isCheck && (
        <>
          <h2>Moves found</h2>
          {moves.length ? <ul className="chips">{moves.map((m) => <li key={m}>{m}</li>)}</ul>
            : <p className="muted">No move was found.</p>}
          <Table
            caption="Scam families compared with ordinary contact"
            head={["Model", "Kind", "Raw fragment score"]}
            empty="No model scores recorded."
            rows={scores.map((s) => ({ key: `${s.kind} ${s.model}`, cells: [s.model, s.kind, s.score.toFixed(2)] }))}
          />
        </>
      )}
      {rule && <p className="muted">Rule: {rule}</p>}

      {stored.reason && <p>Reason: {stored.reason}</p>}
      {!!stored.session_ids?.length && <p className="muted">Sessions weighed: {stored.session_ids.join(", ")}</p>}

      <h2>Memory learned by {decoys.length} {decoys.length === 1 ? "decoy" : "decoys"}</h2>
      <ul className="chips">{decoys.map((d) => <li key={d}>{d}</li>)}</ul>

      <Table
        caption={`Memories used (${t.memories.length})`}
        head={["Memory", "What was learned", "Learned by", "Session", "Status"]}
        empty="No memories were used for this decision."
        rows={t.memories.map((m) => ({
          key: m.obs_id,
          cells: [m.obs_id, finding(m), m.decoy_id, m.session_id, <Chip kind={m.status} />],
        }))}
      />
      {t.learned_by && <LearnedBy rows={t.learned_by} />}
      {!!t.missing_obs?.length && <p className="error">No longer in memory: {t.missing_obs.join(", ")}</p>}

      {stored.lines !== undefined && <p className="muted">Lines read: {stored.lines}</p>}
      {stages.length > 0 && (
        <Table
          caption="Time per stage"
          head={["Stage", "Milliseconds"]}
          empty="Not yet measured."
          rows={stages.map(([stage, ms]) => ({ key: stage, cells: [stage, ms] }))}
        />
      )}

      {t.next_moves && (
        <Table
          caption="Predicted next moves"
          head={["Move", "Probability"]}
          empty="No next move above the prediction threshold."
          rows={t.next_moves.map(([move, p]) => ({ key: move, cells: [move, p.toFixed(2)] }))}
        />
      )}
    </>
  );
}

const SOURCES = [
  ["real", "Real sessions"],
  ["simulated", "Simulated, self-authored sessions"],
  [null, "Sessions with no recorded source"],
] as const;

/** One table per source, so real and simulated sessions never share one. */
function LearnedBy({ rows }: { rows: NonNullable<Trace["learned_by"]> }) {
  if (!rows.length) return <p className="muted">No sessions recorded.</p>;
  return (
    <>
      <h2>Which decoys learned it, and where</h2>
      {SOURCES.map(([source, title]) => {
        const mine = rows.filter((r) => r.source === source);
        return mine.length > 0 && (
          <Table
            key={title}
            caption={title}
            head={["Decoy", "Session", "Source"]}
            empty="No sessions recorded."
            rows={mine.map((l) => ({
              key: `${l.decoy_id} ${l.session_id}`,
              cells: [l.decoy_id, l.session_id, source ? <Chip kind={source} /> : "not recorded"],
            }))}
          />
        );
      })}
    </>
  );
}
