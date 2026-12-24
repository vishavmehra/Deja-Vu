import { useState, type FormEvent } from "react";
import { getTrace } from "../api";
import { finding } from "../finding";
import type { Trace } from "../types";
import { Table, useLoad, View } from "../ui";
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

function Decision({ t }: { t: Trace }) {
  // The auditor's list also names decoys that corroborated a memory.
  const decoys = t.decoys ?? [...new Set(t.memories.map((m) => m.decoy_id))].sort();
  const rule = (t.rule ?? { gate_match: t.gate_match, gate_near: t.gate_near }) as unknown;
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
      <p className="muted">Rule: {typeof rule === "string" ? rule : JSON.stringify(rule)}</p>

      <h2>Memory learned by {decoys.length} {decoys.length === 1 ? "decoy" : "decoys"}</h2>
      <ul className="chips">{decoys.map((d) => <li key={d}>{d}</li>)}</ul>

      <Table
        caption={`Memories used (${t.memories.length})`}
        head={["Memory", "What was learned", "Learned by", "Session", "Status"]}
        empty="No memories were used for this decision."
        rows={t.memories.map((m) => ({
          key: m.obs_id,
          cells: [m.obs_id, finding(m), m.decoy_id, m.session_id, <span className={`tag ${m.status}`}>{m.status}</span>],
        }))}
      />
      {!!t.missing_obs?.length && <p className="error">No longer in memory: {t.missing_obs.join(", ")}</p>}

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
