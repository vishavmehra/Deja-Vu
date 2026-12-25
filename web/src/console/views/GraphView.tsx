import { useCallback, useState } from "react";
import { getAllFamilies, getGraph } from "../api";
import { MOVES, type Edge, type FamilyGraph, type Move, type ResponseClass } from "../types";
import { Chip, Table, useLoad, View } from "../ui";

type Pair = { from: Move; to: Move; count: number; shared: number };

const CLASSES: ResponseClass[] = ["rc_comply", "rc_question", "rc_refuse", "rc_stall", "rc_verify", "rc_family"];
const C = 360;
const R = 235;

// The graph as it was before the last Refresh, per family, so growth can be marked "new".
const loads = new Map<string, { now: FamilyGraph; before?: FamilyGraph }>();

/** Move pairs that appeared, or reached shared memory, since the previous load of this family. */
function newPairs(g: FamilyGraph): Set<string> {
  let seen = loads.get(g.family_id);
  if (seen?.now !== g) loads.set(g.family_id, (seen = { now: g, before: seen?.now }));
  if (!seen.before) return new Set();
  const before = new Map(pairs(seen.before.edges, "").map((p) => [`${p.from}>${p.to}`, p.shared > 0]));
  return new Set(
    pairs(g.edges, "")
      .map((p) => ({ key: `${p.from}>${p.to}`, shared: p.shared > 0 }))
      .filter((p) => before.get(p.key) === undefined || (p.shared && !before.get(p.key)))
      .map((p) => p.key),
  );
}

/** Decoy responses never yet followed by a next move, for each move already seen. */
function unexplored(g: FamilyGraph, filter: ResponseClass | "") {
  return g.moves
    .map((move) => ({
      move,
      missing: (filter ? [filter] : CLASSES).filter(
        (c) => !g.edges.some((e) => e.from_move === move && e.response_class === c),
      ),
    }))
    .filter((u) => u.missing.length);
}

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
  const families = useLoad(getAllFamilies, "families");
  const first = families.data?.find((f) => f.scam_class !== "genuine") ?? families.data?.[0];
  const family = id || first?.family_id || "";
  if (!family) {
    return (
      <View title="Script graph" intro="Moves and transitions for a family." load={families}>
        {() => <p className="muted">Not yet measured: no families recorded.</p>}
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
    <View title="Script graph" intro="Which move followed which. Thicker lines were seen more often." load={load} controls={controls}
      simulated>
      {(g: FamilyGraph) => <Drawing g={g} filter={filter} />}
    </View>
  );
}

function Drawing({ g, filter }: { g: FamilyGraph; filter: ResponseClass | "" }) {
  const list = pairs(g.edges, filter);
  const fresh = newPairs(g);
  const gaps = unexplored(g, filter);
  // Where the drawing is wider than the screen, open it on its middle.
  const centre = useCallback((el: HTMLDivElement | null) => {
    if (el) el.scrollLeft = (el.scrollWidth - el.clientWidth) / 2;
  }, []);
  const max = Math.max(1, ...list.map((p) => p.count));
  // With a response filter on, only the moves that still have a line are lit.
  const active = new Set(filter ? list.flatMap((p) => [p.from, p.to]) : g.moves);
  return (
    <>
      <p className="legend">
        <span><i className="line shared" /> filled: in shared memory</span>
        <span><i className="line private" /> outlined: private only</span>
        <span><i className="line gap" /> dashed: not yet explored</span>
        <span><i className="line new" /> accent and "new": added since the last Refresh</span>
        <span>{g.graph_version ? `Graph version ${g.graph_version}` : "No graph version published"}</span>
      </p>
      {!list.length && <p className="muted">Not yet measured: no transitions recorded here.</p>}
      {/* Keeps the move names readable on a phone: the drawing scrolls instead of shrinking. */}
      <div ref={centre} className="scroll" tabIndex={0} role="region" aria-label="Script graph drawing">
      <svg className="graph" viewBox={`-60 60 ${2 * C + 120} ${2 * C - 120}`} role="img"
        aria-label={`Script graph with ${list.length} transitions. The same data is in the tables below.`}>
        <defs>
          {["shared", "private", "new"].map((k) => (
            <marker key={k} id={`arrow-${k}`} viewBox="0 0 8 8" refX="6" refY="4" markerWidth="11" markerHeight="11"
              markerUnits="userSpaceOnUse" orient="auto">
              <path d="M0 0 L8 4 L0 8 Z" className={`head ${k}`} />
            </marker>
          ))}
        </defs>
        {gaps.map(({ move, missing }) => {
          const a = position(move, R - 13);
          const b = position(move, R - 42);
          return (
            <g key={move} className="stub">
              <title>{`${move}: not yet explored after ${missing.join(", ")}`}</title>
              <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} />
              <circle cx={b.x} cy={b.y} r="3" />
            </g>
          );
        })}
        {list.map((p) => {
          const key = `${p.from}>${p.to}`;
          const kind = fresh.has(key) ? "new" : p.shared > 0 ? "shared" : "private";
          const width = 1.5 + (p.count / max) * 5;
          const outline = p.shared === 0;
          const mid = position(p.from);
          const end = position(p.to);
          return (
            <g key={key}>
              <title>{`${p.from} → ${p.to}: seen ${p.count}, shared ${p.shared}`}</title>
              <path d={path(p)} className={`edge ${kind}`} markerEnd={`url(#arrow-${kind})`}
                strokeWidth={outline ? width + 3 : width} />
              {outline && <path d={path(p)} className="edge core" strokeWidth={width} />}
              {kind === "new" && (
                <text className="new-label" x={(mid.x + end.x) / 2} y={(mid.y + end.y) / 2} textAnchor="middle">new</text>
              )}
            </g>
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
      </div>
      <Table
        caption="Transitions"
        head={["From", "To", "Seen", "In shared memory"]}
        empty="Not yet measured: no transitions."
        rows={[...list].sort((a, b) => b.count - a.count).map((p) => ({
          key: `${p.from}>${p.to}`,
          cells: [
            p.from,
            <>{p.to} {fresh.has(`${p.from}>${p.to}`) && <Chip kind="new" />}</>,
            p.count,
            p.shared > 0 ? <Chip kind="shared" label={`shared · ${p.shared}`} /> : <Chip kind="private" label="private only" />,
          ],
        }))}
      />
      <Table
        caption="Not yet explored"
        head={["After move", "Decoy response never followed by a next move"]}
        empty="Every listed response has been explored for the moves seen."
        rows={gaps.map((u) => ({ key: u.move, cells: [u.move, `not explored: ${u.missing.join(", ")}`] }))}
      />
      <p className="muted">Moves with a dashed circle have not been seen in this family.</p>
    </>
  );
}
