import { useState } from "react";
import { getFamilies, getGraph } from "../api";
import { MOVES, type Edge, type FamilyGraph, type Move, type ResponseClass } from "../types";
import { Table, useLoad, View } from "../ui";

type Pair = { from: Move; to: Move; count: number; shared: number };

const CLASSES: ResponseClass[] = ["rc_comply", "rc_question", "rc_refuse", "rc_stall", "rc_verify", "rc_family"];
const C = 360;
const R = 235;

function position(move: Move, radius = R) {
  const a = (MOVES.indexOf(move) / MOVES.length) * 2 * Math.PI - Math.PI / 2;
  return { x: C + radius * Math.cos(a), y: C + radius * Math.sin(a), cos: Math.cos(a), sin: Math.sin(a) };
}

/** At most one drawn edge per move pair; response classes are a filter. */
function pairs(edges: Edge[], filter: ResponseClass | ""): Pair[] {
  const out = new Map<string, Pair>();
  for (const e of edges) {
    if (filter && e.response_class !== filter) continue;
    const key = `${e.from_move}>${e.to_move}`;
    const p = out.get(key) ?? { from: e.from_move, to: e.to_move, count: 0, shared: 0 };
    p.count += e.count;
    p.shared += e.shared_count;
    out.set(key, p);
  }
  return [...out.values()];
}

function path({ from, to }: Pair) {
  const a = position(from);
  const b = position(to);
  if (from === to) {
    const o = position(from, R - 62);
    return `M ${a.x - a.sin * 12} ${a.y + a.cos * 12} Q ${o.x} ${o.y} ${a.x + a.sin * 12} ${a.y - a.cos * 12}`;
  }
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len = Math.hypot(dx, dy);
  // Bend left of travel so A to B and B to A stay distinct.
  const cx = (a.x + b.x) / 2 - (dy / len) * 40;
  const cy = (a.y + b.y) / 2 + (dx / len) * 40;
  // Stop at the node's rim so the arrowhead is visible.
  const trim = (p: { x: number; y: number }) => {
    const d = Math.hypot(cx - p.x, cy - p.y) || 1;
    return `${p.x + ((cx - p.x) / d) * 16} ${p.y + ((cy - p.y) / d) * 16}`;
  };
  return `M ${trim(a)} Q ${cx} ${cy} ${trim(b)}`;
}

export function GraphView({ id }: { id: string }) {
  const families = useLoad(getFamilies, "families");
  const family = id || families.data?.[0]?.family_id || "";
  if (!family) {
    return (
      <View title="Script graph" intro="Moves and transitions for a family." load={families}>
        {() => <p className="muted">No families yet.</p>}
      </View>
    );
  }
  return <Graph family={family} options={families.data ?? []} />;
}

function Graph({ family, options }: { family: string; options: { family_id: string; label: string }[] }) {
  const [filter, setFilter] = useState<ResponseClass | "">("");
  const load = useLoad(() => getGraph(family), family);
  const controls = (
    <>
      <label>Family{" "}
        <select value={family} onChange={(e) => { location.hash = `/graph/${e.target.value}`; }}>
          {!options.some((f) => f.family_id === family) && <option value={family}>{family}</option>}
          {options.map((f) => <option key={f.family_id} value={f.family_id}>{f.label}</option>)}
        </select>
      </label>
      <label>Decoy response{" "}
        <select value={filter} onChange={(e) => setFilter(e.target.value as ResponseClass | "")}>
          <option value="">All responses</option>
          {CLASSES.map((c) => <option key={c} value={c}>{c}</option>)}
        </select>
      </label>
    </>
  );
  return (
    <View title="Script graph" intro="Which move followed which. Thicker lines were seen more often." load={load} controls={controls}>
      {(g: FamilyGraph) => <Drawing g={g} list={pairs(g.edges, filter)} />}
    </View>
  );
}

function Drawing({ g, list }: { g: FamilyGraph; list: Pair[] }) {
  const max = Math.max(1, ...list.map((p) => p.count));
  // With a response filter on, only the moves that still have a line are lit.
  const active = new Set(list.length < g.edges.length ? list.flatMap((p) => [p.from, p.to]) : g.moves);
  return (
    <>
      <p className="legend">
        <span><i className="line shared" /> in shared memory</span>
        <span><i className="line unshared" /> private only, not shared</span>
        <span>{g.graph_version ? `Graph version ${g.graph_version}` : "No graph version published"}</span>
      </p>
      {!list.length && <p className="muted">No transitions for this response yet.</p>}
      <svg className="graph" viewBox={`-60 60 ${2 * C + 120} ${2 * C - 120}`} role="img"
        aria-label={`Script graph with ${list.length} transitions. The same data is in the table below.`}>
        <defs>
          {["shared", "unshared"].map((k) => (
            <marker key={k} id={`arrow-${k}`} viewBox="0 0 8 8" refX="6" refY="4" markerWidth="11" markerHeight="11"
              markerUnits="userSpaceOnUse" orient="auto">
              <path d="M0 0 L8 4 L0 8 Z" className={`head ${k}`} />
            </marker>
          ))}
        </defs>
        {list.map((p) => {
          const kind = p.shared > 0 ? "shared" : "unshared";
          return (
            <path key={`${p.from}>${p.to}`} d={path(p)} className={`edge ${kind}`} markerEnd={`url(#arrow-${kind})`}
              strokeWidth={1.5 + (p.count / max) * 5}>
              <title>{`${p.from} → ${p.to}: seen ${p.count}, shared ${p.shared}`}</title>
            </path>
          );
        })}
        {MOVES.map((m) => {
          const n = position(m);
          const l = position(m, R + 24);
          return (
            <g key={m} className={active.has(m) ? "node" : "node idle"}>
              <circle cx={n.x} cy={n.y} r="13" />
              <text x={l.x} y={l.y} dominantBaseline="middle"
                textAnchor={Math.abs(l.cos) < 0.3 ? "middle" : l.cos > 0 ? "start" : "end"}>{m}</text>
            </g>
          );
        })}
      </svg>
      <Table
        caption="Transitions"
        head={["From", "To", "Seen", "In shared memory"]}
        empty="No transitions."
        rows={[...list].sort((a, b) => b.count - a.count).map((p) => ({
          key: `${p.from}>${p.to}`,
          cells: [p.from, p.to, p.count, p.shared > 0 ? p.shared : <span className="tag private">none</span>],
        }))}
      />
    </>
  );
}
