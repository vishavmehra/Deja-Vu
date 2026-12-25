import { useCallback, useEffect, useState, type ReactNode } from "react";
import { ApiError } from "./api";

/** A status or source label. Always text; the colour and border are only a second signal. */
export const Chip = ({ kind, label = kind }: { kind: string; label?: string }) => (
  <span className={`tag ${kind}`}>{label}</span>
);

/** Every learning session in this build is against a simulator (docs/constraints.md). */
export const SimulatedNote = () => (
  <p className="muted">
    <Chip kind="simulated" /> Decoy sessions talk to simulated, self-authored scammers. Nothing here is a live attack.
  </p>
);

/** Load on open and on Refresh only; no polling, every read may cost Meko calls. */
export function useLoad<T>(load: () => Promise<T>, key: string) {
  const [state, setState] = useState<{ key: string; data?: T; error?: string; status?: number }>({ key });
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let live = true;
    load().then(
      (data) => live && setState({ key, data }),
      (err: unknown) =>
        live && setState({
          key,
          error: err instanceof Error ? err.message : String(err),
          status: err instanceof ApiError ? err.status : undefined,
        }),
    );
    return () => { live = false; };
  }, [key, tick]);
  const reload = useCallback(() => { setState({ key }); setTick((t) => t + 1); }, [key]);
  const current = state.key === key ? state : { key };
  return { data: current.data, error: current.error, status: current.status, reload };
}

export function View<T>({ title, intro, load, controls, notFound, footer, simulated, children }: {
  title: string;
  intro: string;
  load: ReturnType<typeof useLoad<T>>;
  controls?: ReactNode;
  notFound?: string;
  simulated?: boolean; // the view shows what decoys learned from simulators
  footer?: ReactNode; // stays mounted while data reloads, so its buttons keep focus
  children: (data: T) => ReactNode;
}) {
  return (
    <section aria-busy={!load.data && !load.error}>
      <header className="view-head">
        <div>
          <h1>{title}</h1>
          <p className="muted">{intro}</p>
          {simulated && <SimulatedNote />}
        </div>
        <button type="button" onClick={load.reload}>Refresh</button>
      </header>
      {controls && <div className="controls">{controls}</div>}
      {notFound && load.status === 404 ? <p className="notice" role="status">{notFound}</p>
        : load.error ? <p className="error" role="alert">{load.error}</p>
        : load.data === undefined ? <p className="muted" role="status">Loading…</p>
        : children(load.data)}
      {footer}
    </section>
  );
}

export function Table({ caption, head, rows, empty }: {
  caption: string;
  head: string[];
  rows: { key: string; cells: ReactNode[] }[];
  empty: string;
}) {
  if (!rows.length) return <p className="muted">{empty}</p>;
  return (
    <div className="scroll" tabIndex={0} role="region" aria-label={caption}>
      <table>
        <caption>{caption}</caption>
        <thead><tr>{head.map((h) => <th key={h} scope="col">{h}</th>)}</tr></thead>
        <tbody>
          {rows.map((r) => <tr key={r.key}>{r.cells.map((c, i) => <td key={i}>{c}</td>)}</tr>)}
        </tbody>
      </table>
    </div>
  );
}
