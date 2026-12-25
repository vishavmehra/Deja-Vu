import { useState } from "react";
import { getFamilies, getMemory } from "../api";
import { finding } from "../finding";
import type { MemoryPage, Status } from "../types";
import { Chip, Table, useLoad, View } from "../ui";

export function MemoryView() {
  const [family, setFamily] = useState("");
  const [status, setStatus] = useState<Status | "">("");
  const [page, setPage] = useState(1);
  const families = useLoad(getFamilies, "families");
  const load = useLoad(() => getMemory(family, status, page), `${family}|${status}|${page}`);

  const controls = (
    <>
      <label>Family{" "}
        <select value={family} onChange={(e) => { setFamily(e.target.value); setPage(1); }}>
          <option value="">All families</option>
          {families.data?.map((f) => <option key={f.family_id} value={f.family_id}>{f.label}</option>)}
        </select>
      </label>
      <label>Status{" "}
        <select value={status} onChange={(e) => { setStatus(e.target.value as Status | ""); setPage(1); }}>
          <option value="">All</option>
          <option value="private">private</option>
          <option value="shared">shared (promoted)</option>
          <option value="quarantined">quarantined</option>
        </select>
      </label>
    </>
  );

  // The last known page count: the pager stays put while the next page loads.
  const [pages, setPages] = useState(1);
  if (load.data && load.data.pages !== pages) setPages(load.data.pages);
  const first = page <= 1;
  const last = page >= pages;
  const pager = (
    <nav className="controls" aria-label="Pages">
      <button type="button" aria-disabled={first} onClick={() => !first && setPage(page - 1)}>Previous</button>
      <span role="status">Page {page} of {pages}</span>
      <button type="button" aria-disabled={last} onClick={() => !last && setPage(page + 1)}>Next</button>
    </nav>
  );

  return (
    <View title="Memory" intro="What each decoy learned, and which notes were promoted to shared memory." load={load} controls={controls} footer={pager} simulated>
      {(data: MemoryPage) => {
        // Decoys that recorded the same finding, among the rows on this page.
        const seen = new Map<string, Set<string>>();
        for (const o of data.items) {
          const k = `${o.family_id} ${finding(o)}`;
          seen.set(k, (seen.get(k) ?? new Set()).add(o.decoy_id));
        }
        return (
          <>
            <Table
              caption="Observations"
              head={["Status", "What was learned", "Family", "Learned by", "Same finding on this page", "Session"]}
              empty="Not yet measured: no observations match these filters."
              rows={data.items.map((o) => ({
                key: o.obs_id,
                cells: [
                  <Chip kind={o.status} label={o.status === "shared" ? "shared · promoted" : o.status} />,
                  finding(o),
                  o.family_id,
                  o.decoy_id,
                  [...(seen.get(`${o.family_id} ${finding(o)}`) ?? [])].sort().join(", "),
                  o.session_id,
                ],
              }))}
            />
          </>
        );
      }}
    </View>
  );
}
