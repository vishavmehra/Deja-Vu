"""Read every stored artifact once, so that none expires before judging (U-06).

Run: python -m tools.touch_artifacts   (needs the Meko variables of .env in the shell)

On the free tier an artifact expires 30 days after its last access, and a read restarts the
clock. Playbook versions are found through the graph versions, evidence packets through the
tracer's decision traces. Only counts are printed, never content. Exit 1 if any could not be
read. Each artifact costs one Meko call, counted as "console" (docs/performance.md 4.6).
The store comes from get_store(), so the fake is refused outside tests (I-14).
"""

from __future__ import annotations

import sys

from adapters.meko.store import MekoError, Store, get_store

EVIDENCE_TRACES = "tracer:"  # trace ids written by agents/tracer.py


def hashes(store: Store) -> dict[str, set[str]]:
    """Artifact hashes the product stored, by kind."""
    playbooks = {row.artifact_hash for row in store.list_graph_versions()}
    evidence = {
        trace.payload["artifact_hash"]
        for trace in store.list_traces(prefix=EVIDENCE_TRACES)
        if "artifact_hash" in trace.payload
    }
    return {"playbook": playbooks, "evidence": evidence}


def touch(store: Store) -> dict[str, dict[str, int]]:
    """Read each artifact. `missing` is unknown to the store; `failed` is a refused read."""
    result = {}
    with store.purpose("console"):
        for kind, found in hashes(store).items():
            counts = {"read": 0, "missing": 0, "failed": 0}
            for artifact_hash in sorted(found):
                try:
                    store.get_artifact(artifact_hash)
                    counts["read"] += 1
                except KeyError:
                    counts["missing"] += 1
                except MekoError:  # one expired artifact must not stop the rest
                    counts["failed"] += 1
            result[kind] = counts
    return result


def main() -> int:
    try:
        with get_store() as store:
            result = touch(store)
    except (MekoError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for kind, counts in result.items():
        print(f"{kind}: " + ", ".join(f"{name} {n}" for name, n in counts.items()))
    return int(any(c["missing"] or c["failed"] for c in result.values()))


if __name__ == "__main__":
    sys.exit(main())
