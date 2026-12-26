"""Observation half of LiveStore: private memory, promotion, quarantine and search."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace

from adapters.meko._fake_tables import checked, validated
from adapters.meko._live_tables import LiveTables, dumps, locked
from adapters.meko.client import MekoError
from adapters.meko.records import SearchHit, SearchMeta
from core import config
from core.types import Observation, from_dict, to_dict

log = logging.getLogger(__name__)

# VERIFY IN MEKO: max search `limit` (config.MEKO_SEARCH_LIMIT)
# `search` is only used by the check path. All its calls share one deadline,
# config.CHECK_STORE_BUDGET_S.
_KB = "knowledge_base"
PROMOTE_REFUSED = {"datapack_access_denied", "read_only_access", "403"}


def _knowledge_score(row: dict) -> float:
    """Higher is more relevant."""
    # Confirmed by live call 2026-12-26: knowledge rows carry `rerank_score`; distance was about
    # 0.999 for every row
    # VERIFY IN MEKO: that `rerank_score` is documented as the relevance score, and that
    # `distance`, used only without it, is a cosine distance (lower is closer)
    rerank = row.get("rerank_score")
    return float(rerank) if rerank is not None else 1.0 - float(row.get("distance", 1.0))


class LiveMemory(LiveTables):
    # --- memory ---
    def add_private(self, obs: Observation, agent_id: str) -> str:
        if obs.status != "private":
            raise ValueError("add_private takes private observations only (I-11)")
        validated(obs)  # before the memory is sent
        self._load()
        if obs.obs_id in self._observations:
            return obs.obs_id
        pack = self._pack(obs.family_id)
        memory_id = self._remember(pack, obs, agent_id)
        self._write(
            agent_id,
            "observation",
            obs.family_id,
            "observation",
            obs.obs_id,
            to_dict(obs),
            agent_id,
            memory_id,
        )
        return obs.obs_id

    def _remember(self, pack: str, obs: Observation, agent_id: str) -> str | None:
        """The searchable (and promotable) memory of one observation. Tags live in the JSON
        and metadata: Meko has no tags parameter and no metadata filter."""
        tags = {"agent_id": agent_id, "status": obs.status}
        text = dumps({"dv": "observation", **tags, "obs": to_dict(obs)})
        return self.client.add_memory(pack, self._anchor(pack), agent_id, text, tags)

    def _current(self, obs_id: str) -> Observation:
        while obs_id in self._superseded:
            obs_id = self._superseded[obs_id]
        return self._observations[obs_id]

    def _supersede(self, old: Observation, status: str) -> tuple[str, Observation]:
        new_id = f"{old.obs_id.removesuffix(':shared')}:{status}"
        return new_id, replace(old, obs_id=new_id, status=status)

    def _write_superseding(self, old: Observation, status: str, agent_id: str) -> str:
        new_id, new = self._supersede(old, status)
        self._write(
            agent_id,
            "observation",
            old.family_id,
            "supersede",
            new_id,
            old.obs_id,
            to_dict(new),
            agent_id,
        )
        return new_id

    def promote(self, obs_ids: list[str], agent_id: str) -> list[str]:
        self._load()
        current = {o.obs_id: o for o in [self._current(i) for i in obs_ids]}
        private = [o for o in current.values() if o.status == "private"]
        by_pack: dict[str, list[Observation]] = {}
        for obs in private:
            by_pack.setdefault(self._pack(obs.family_id), []).append(obs)
        for pack, group in by_pack.items():
            ids = [self._memory_ids[o.obs_id] for o in group if o.obs_id in self._memory_ids]
            try:
                missing = (
                    set(self.client.promote(pack, self._anchor(pack), agent_id, ids))
                    if ids
                    else set()
                )
                # Confirmed by live call 2026-12-26: a memory promoted before comes back in
                # `not_found_ids` (a run that stopped before saving its own record repeats it)
                if missing:
                    missing -= self.client.promoted_ids(pack, self._anchor(pack))
            except MekoError as error:
                # VERIFY IN MEKO: U-01, the codes of a refused promotion (role or datapack)
                if error.code not in PROMOTE_REFUSED:
                    raise  # network and quota errors are not a refusal
                missing = set(ids)
            for obs in group:
                memory_id = self._memory_ids.get(obs.obs_id)
                if memory_id is None or memory_id in missing:
                    # technical-doc 7.3: write a new shared memory instead
                    log.warning("Meko did not promote %s; writing a shared memory", obs.obs_id)
                    self._remember(pack, self._supersede(obs, "shared")[1], agent_id)
        done = []
        for obs in current.values():
            if obs.status == "private":
                done.append(self._write_superseding(obs, "shared", agent_id))
            elif obs.status == "shared":
                done.append(obs.obs_id)
        return list(dict.fromkeys(done))

    def quarantine(self, obs_ids: list[str], agent_id: str) -> list[str]:
        self._load()
        current = {o.obs_id: o for o in [self._current(i) for i in obs_ids]}
        done = [
            o.obs_id
            if o.status == "quarantined"
            else self._write_superseding(o, "quarantined", agent_id)
            for o in current.values()
        ]
        return list(dict.fromkeys(done))

    def _do_observation(self, seq: int, data: dict, agent_id: str, memory_id: str | None) -> None:
        obs = from_dict(Observation, data)
        self._observations[obs.obs_id] = obs
        self._writers[obs.obs_id] = agent_id
        if memory_id:
            self._memory_ids[obs.obs_id] = memory_id

    def _do_supersede(self, seq: int, old_id: str, data: dict, agent_id: str) -> None:
        obs = from_dict(Observation, data)
        self._observations[obs.obs_id] = obs
        self._writers[obs.obs_id] = agent_id
        self._superseded[old_id] = obs.obs_id

    @locked
    def list_observations(
        self,
        family: str | None = None,
        status: str | None = None,
        kind: str | None = None,
        include_superseded: bool = False,
    ) -> list[Observation]:
        self._load()
        return [
            checked(o)
            for o in self._observations.values()
            if (include_superseded or o.obs_id not in self._superseded)
            and family in (None, o.family_id)
            and status in (None, o.status)
            and kind in (None, o.kind)
        ]

    def search(
        self, query: str, datapack: str | None = None, agent_id: str | None = None
    ) -> list[SearchHit]:
        """One metered context search per datapack searched (default: the family packs), and a
        metered knowledge search for each whose knowledge bucket comes back empty.
        `datapack` is a name (ops, a family id) or a datapack id. Raises `MekoError` after
        `config.CHECK_STORE_BUDGET_S`, without retrying."""
        # `search` is the check path's lookup, unless the caller says otherwise
        purpose = self.client.current_purpose or "check"
        with self.client.purpose(purpose), self.client.bounded(config.CHECK_STORE_BUDGET_S):
            return self._search(query, datapack, agent_id)

    def _packs(self, datapack: str | None) -> list[str]:
        if datapack is None:
            return self._family_packs()
        known = datapack.startswith("fam_") or datapack in ("ops", "intel", "negatives")
        return [self._pack(datapack) if known else datapack]

    def search_knowledge(
        self, query: str, datapack: str | None = None, agent_id: str | None = None
    ) -> list[SearchHit]:
        """One metered knowledge search per datapack. Same deadline rule as `search`."""
        hits: dict[str, SearchHit] = {}
        with self.client.bounded(config.CHECK_STORE_BUDGET_S):
            for pack in self._packs(datapack):
                for row in self.client.search_knowledge(
                    pack, self._anchor(pack), query, agent_id, config.MEKO_SEARCH_LIMIT
                ):
                    text = row.get("chunk_text", "")
                    source = (row.get("metadata_filters") or {}).get("source")
                    if source == "memory" or text.startswith(('{"dv_table"', '{"dv":')):
                        continue  # a promoted memory or one of our records, not a document
                    score = _knowledge_score(row)
                    ref = row.get("document_id") or row["id"]
                    if ref not in hits or score > hits[ref].score:
                        hits[ref] = SearchHit(ref, "knowledge", text, score)
        return sorted(hits.values(), key=lambda h: -h.score)

    def _search(self, query: str, datapack: str | None, agent_id: str | None) -> list[SearchHit]:
        self._load()
        hits: dict[str, SearchHit] = {}
        meta: list[SearchMeta] = []
        for pack, reply, knowledge in self._ask(self._packs(datapack), query, agent_id):
            results = reply["results"]
            # Confirmed by live call 2026-12-26: `match_quality` ("low" seen), a string
            # `agent_hint`, an object `token_savings`.
            # VERIFY IN MEKO: U-02, the other match_quality values
            meta.append(
                SearchMeta(
                    pack,
                    reply.get("match_quality"),
                    reply.get("agent_hint"),
                    reply.get("token_savings"),
                )
            )
            with self._lock:
                by_memory = {m: o for o, m in self._memory_ids.items()}
                for bucket, rows in (("memory", results.get("memory")), (_KB, knowledge)):
                    for row in rows or []:
                        hit = self._hit(bucket, row, by_memory, agent_id)
                        if hit and (hit.ref_id not in hits or hit.score > hits[hit.ref_id].score):
                            hits[hit.ref_id] = hit
        self.last_search = tuple(meta)
        return sorted(hits.values(), key=lambda h: -h.score)

    def _ask(
        self, packs: list[str], query: str, agent_id: str | None
    ) -> list[tuple[str, dict, list]]:
        """The network half of a search: (pack, context reply, knowledge rows) of every pack
        that answered in time, all packs asked at once under the caller's one deadline. A pack
        that fails or is too slow is left out; raises only when none answered."""
        # deadline and purpose are per thread, so each worker takes them over
        left, purpose = self.client.remaining(), self.client.current_purpose

        def one(pack: str) -> tuple[str, dict, list]:
            with self.client.purpose(purpose), self.client.bounded(left):
                anchor = self._anchor(pack)
                reply = self.client.context_search(
                    pack, anchor, query, agent_id, config.MEKO_SEARCH_LIMIT
                )
                # Confirmed by live call 2026-12-26: context_search's `knowledge_base` bucket was
                # empty (hint: "some sources failed or were not searched") for a promoted memory
                # that knowledgebase_search returned. Promoted = shared, so it must be asked too.
                knowledge = reply["results"].get(_KB) or self.client.search_knowledge(
                    pack, anchor, query, agent_id, config.MEKO_SEARCH_LIMIT
                )
                return pack, reply, knowledge

        pool = ThreadPoolExecutor(max_workers=len(packs))
        futures = [pool.submit(one, pack) for pack in packs]
        done, _ = wait(futures, timeout=left)
        pool.shutdown(wait=False)  # a straggler ends on its own HTTP timeout
        # ponytail: a pack left out can prune its families when there are more than
        # CANDIDATE_TOP_N (negatives are never pruned); report partial searches if that happens.
        answered = [f.result() for f in futures if f in done and f.exception() is None]
        if not answered:
            for future in futures:
                if future in done:
                    raise future.exception()
            raise MekoError("out of time", "timeout")
        for future in futures:
            if future not in done or future.exception() is not None:
                log.warning("a family search failed or ran out of time")
        return answered

    def _hit(
        self, bucket: str, row: dict, by_memory: dict[str, str], agent_id: str | None
    ) -> SearchHit | None:
        """Map a Meko row to our record. Visibility and status come from OUR state."""
        if bucket == "memory":
            text, score = row.get("memory", ""), float(row.get("score") or 0.0)
            memory_id = row.get("id")
        else:
            # Confirmed by live call 2026-12-26: a promoted memory's row has `chunk_text` and
            # `metadata_filters` {source: "memory", agent_id, memory_id}
            text, score = row.get("chunk_text", ""), _knowledge_score(row)
            memory_id = (row.get("metadata_filters") or {}).get("memory_id")
        if text.startswith('{"dv_table"'):
            return None  # a table record, not a search result
        obs_id = by_memory.get(memory_id)
        if obs_id is None and text.startswith('{"dv":"observation"'):
            try:
                obs_id = json.loads(text)["obs"]["obs_id"]
            except (ValueError, KeyError):
                return None  # a truncated chunk of a record
        if obs_id is not None:
            if obs_id not in self._observations:
                return None
            obs = self._current(obs_id)
            writer = self._writers[obs.obs_id]
            if obs.status != "shared" and not (obs.status == "private" and writer == agent_id):
                return None
            body = f"{obs.family_id} {obs.kind} {json.dumps(obs.payload, ensure_ascii=False)}"
            return SearchHit(obs.obs_id, "observation", body, score, obs.family_id)
        if bucket == "memory":
            return None  # another account's or an auto-extracted fact: not a record of ours
        return SearchHit(row.get("document_id") or row["id"], "knowledge", text, score)
