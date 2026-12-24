import { getBench } from "../api";
import type { Bench, BenchRow, Source } from "../types";
import { Table, useLoad, View } from "../ui";

const W = 640;
const H = 260;
const PAD = { left: 56, right: 16, top: 12, bottom: 40 };
const STYLES = ["s0", "s1", "s2", "s3"];
// bench/report.py: coverage figures are measured against tagger-labelled truth.
const TRUTH = ["true_unseen_share", "missing_mass_error", "missing_mass"];
// Trims float noise for display; the values themselves are not altered.
const num = (v: number) => Number(v.toFixed(4));

type Point = BenchRow & { round: number | null };

/** `next_top1@r03` is metric `next_top1`, round 3. A name without `@r` is a final figure. */
function parse(row: BenchRow): Point & { name: string } {
  const [name = row.metric, tag] = row.metric.split("@r");
  return { ...row, name, round: tag ? Number(tag) : null };
}

/** The API returns every stored run; a curve draws the newest run of each condition. */
function newestRun(points: Point[]) {
  const newest = new Map(points.map((p) => [p.condition, p.run_id])); // rows arrive in write order
  return points.filter((p) => newest.get(p.condition) === p.run_id);
}

function Curve({ points, title }: { points: (Point & { round: number })[]; title: string }) {
  // shared_on first, so it takes the accent colour (new knowledge).
  const conditions = [...new Set(points.map((p) => p.condition))].sort(
    (a, b) => Number(b === "shared_on") - Number(a === "shared_on") || a.localeCompare(b),
  );
  const last = Math.max(...points.map((p) => p.round));
  const top = Math.max(1, ...points.map((p) => p.ci_high));
  const bottom = Math.min(0, ...points.map((p) => p.ci_low));
  const x = (v: number) => PAD.left + ((v - 1) / Math.max(last - 1, 1)) * (W - PAD.left - PAD.right);
  const y = (v: number) => H - PAD.bottom - ((v - bottom) / (top - bottom)) * (H - PAD.top - PAD.bottom);
  return (
    <figure>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title}. The values are in the table below.`}>
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const v = bottom + f * (top - bottom);
          return (
            <g key={f} className="axis">
              <line x1={PAD.left} x2={W - PAD.right} y1={y(v)} y2={y(v)} />
              <text x={PAD.left - 8} y={y(v)} textAnchor="end" dominantBaseline="middle">{v.toFixed(2)}</text>
            </g>
          );
        })}
        <g className="axis">
          <text x={x(1)} y={H - 22} textAnchor="middle">1</text>
          {last > 1 && <text x={x(last)} y={H - 22} textAnchor="end">{last}</text>}
          <text x={W / 2} y={H - 6} textAnchor="middle">round</text>
        </g>
        {conditions.map((c, i) => {
          const line = points.filter((p) => p.condition === c).sort((a, b) => a.round - b.round);
          return (
            <g key={c} className={`series ${STYLES[i % STYLES.length]}`}>
              <polyline points={line.map((p) => `${x(p.round)},${y(p.value)}`).join(" ")} />
              {line.map((p) => (
                <g key={p.round}>
                  <line x1={x(p.round)} x2={x(p.round)} y1={y(p.ci_low)} y2={y(p.ci_high)} />
                  <circle cx={x(p.round)} cy={y(p.value)} r="3.5">
                    <title>{`${c}, round ${p.round}: ${num(p.value)}, n=${p.n}, interval ${num(p.ci_low)} to ${num(p.ci_high)}`}</title>
                  </circle>
                </g>
              ))}
            </g>
          );
        })}
      </svg>
      <figcaption className="legend">
        {conditions.map((c, i) => (
          <span key={c}>
            <svg width="28" height="8" aria-hidden="true" className={`series ${STYLES[i % STYLES.length]}`}>
              <line x1="0" x2="28" y1="4" y2="4" />
            </svg> {c}
          </span>
        ))}
      </figcaption>
    </figure>
  );
}

/** One source per section; rows of the two sources are never combined. */
function Section({ source, title, rows }: { source: Source; title: string; rows: BenchRow[] }) {
  const mine = rows.map(parse);
  const names = [...new Set(mine.map((p) => p.name))];
  return (
    <section className={`source ${source}`} aria-label={title}>
      <h2>{title}</h2>
      {!mine.length && <p className="muted">No {source} results stored.</p>}
      {names.map((name) => {
        const list = mine.filter((p) => p.name === name);
        const curve = newestRun(list.filter((p) => p.round !== null)) as (Point & { round: number })[];
        return (
          <div key={name}>
            <h3>{name} ({source})</h3>
            {curve.length > 0 && <Curve points={curve} title={`${name} by round, ${source} data`} />}
            {source === "simulated" && TRUTH.includes(name) && (
              <p className="muted">Truth is tagger-labelled, simulated, self-authored scripts.</p>
            )}
            <Table
              caption={`${name}: ${source} rows`}
              head={["Condition", "Round", "Value", "n", "95% interval", "Seed", "Run"]}
              empty="No rows."
              rows={list.map((p, i) => ({
                key: `${p.run_id} ${p.condition} ${p.metric} ${i}`,
                cells: [p.condition, p.round ?? "final", num(p.value), p.n, `${num(p.ci_low)} to ${num(p.ci_high)}`, p.seed, p.run_id],
              }))}
            />
          </div>
        );
      })}
    </section>
  );
}

export function BenchView() {
  const load = useLoad(getBench, "bench");
  return (
    <View title="Benchmark" intro="Stored results, with real and simulated data kept apart. Curves show the newest run of each condition." load={load}>
      {(bench: Bench) => (
        <>
          <Section source="real" title="Real gold test split" rows={bench.real} />
          <Section source="simulated" title="Simulated, self-authored scripts" rows={bench.simulated} />
        </>
      )}
    </View>
  );
}
