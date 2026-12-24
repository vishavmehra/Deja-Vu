import { getFamilies } from "../api";
import type { Family } from "../types";
import { useLoad, View } from "../ui";

const percent = (v: number | null) => (v === null ? "not measured" : `${Math.round(v * 100)}%`);

// Comparison models for ordinary contact are stored as families too (agents/checker.py).
const kind = (f: Family) => (f.scam_class === "genuine" ? "comparison model, not a scam family" : f.scam_class);

export function MapView() {
  const load = useLoad(getFamilies, "families");
  return (
    <View title="Live map" intro="Scam families, how many sessions each has, and how much of the scripts is still missing." load={load}>
      {(families: Family[]) => {
        if (!families.length) return <p className="muted">No families yet.</p>;
        const overall = families.find((f) => f.missing_mass_scope === "all_families");
        return (
          <>
            {overall && (
              <div className="overall">
                <p>Missing mass across all families, not per family: <strong>{percent(overall.missing_mass)}</strong></p>
                {overall.missing_mass !== null && <Bar missing={overall.missing_mass} />}
              </div>
            )}
            <ul className="map">
              {families.map((f) => (
                <li key={f.family_id}>
                  <h2><a href={`#/graph/${f.family_id}`}>{f.label}</a></h2>
                  <p className="muted">{f.family_id} · {kind(f)}</p>
                  <p><strong className="big">{f.sessions}</strong> sessions</p>
                  {f.missing_mass_scope !== "all_families" && (
                    <>
                      <p>Missing mass: <strong>{percent(f.missing_mass)}</strong></p>
                      {f.missing_mass !== null && <Bar missing={f.missing_mass} />}
                    </>
                  )}
                </li>
              ))}
            </ul>
          </>
        );
      }}
    </View>
  );
}

function Bar({ missing }: { missing: number }) {
  return (
    <div className="bar" aria-hidden="true">
      <div className="seen" style={{ width: `${100 - Math.round(missing * 100)}%` }} />
    </div>
  );
}
