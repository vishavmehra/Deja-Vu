import { useState } from "react";
import { getFamilies } from "../api";
import type { Family, Page } from "../types";
import { Pager, Table, useLoad, View } from "../ui";

/** A measured figure always carries its source (docs/constraints.md). */
const missingMass = (f: Family) =>
  f.missing_mass === null
    ? "not yet measured"
    : `${Math.round(f.missing_mass * 100)}% (${f.missing_mass_source === "simulated" ? "simulated, self-authored" : (f.missing_mass_source ?? "source not recorded")})`;

// Comparison models for ordinary contact are stored as families too (agents/checker.py).
const kind = (f: Family) => (f.scam_class === "genuine" ? "comparison model, not a scam family" : f.scam_class);

export function MapView() {
  const [page, setPage] = useState(1);
  const load = useLoad(() => getFamilies(page), String(page));
  return (
    <View title="Live map" intro="Scam families, how many sessions each has, and how much of the scripts is still missing."
      load={load} footer={<Pager page={page} latest={load.data?.pages} onPage={setPage} />} simulated>
      {({ items: families }: Page<Family>) => {
        if (!families.length) return <p className="muted">Not yet measured: no families recorded.</p>;
        const overall = families.find((f) => f.missing_mass_scope === "all_families");
        return (
          <>
            {overall && (
              <div className="overall">
                <p>Missing mass across all families, not per family: <strong>{missingMass(overall)}</strong></p>
                {overall.missing_mass !== null && <Bar missing={overall.missing_mass} />}
              </div>
            )}
            <Table
              caption="Families"
              head={["Family", "Kind", "Sessions", "Missing mass"]}
              empty="Not yet measured."
              rows={families.map((f) => ({
                key: f.family_id,
                cells: [
                  <><a href={`#/graph/${f.family_id}`}>{f.label}</a><br /><span className="muted">{f.family_id}</span></>,
                  kind(f),
                  f.sessions,
                  f.missing_mass_scope === "all_families" ? "all families, see above" : missingMass(f),
                ],
              }))}
            />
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
