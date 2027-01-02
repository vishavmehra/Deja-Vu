"""Meko over plain HTTP: MCP tools and the Datapack REST API (wire details in _transport.py).

This file and `_client_extras.py` are the only ones that name Meko tools or endpoints.
Written from the public docs (research file `scratch/meko-reference.md`). Parameter names match
the live `tools/list` of 2026-12-26; a behaviour not marked "Confirmed by live call" is unverified.
The key is read from the environment here, and is never logged or put in a message.
"""

from __future__ import annotations

import json
import os
from typing import Any

from adapters.meko._client_extras import ClientExtras
from adapters.meko._transport import MekoError, reply_rows
from core import config

# Confirmed by live call 2026-12-26: the MCP URL.
# VERIFY IN MEKO: the REST base URL (documented, never called)
MCP_URL = "https://mcp.mekodata.ai/mcp"
REST_URL = "https://api.mekodata.ai/api/v1"
# VERIFY IN MEKO: requests without a User-Agent header are rejected, and any value is accepted
USER_AGENT = "deja-vu/0.1"
# Codes of a turn refused because the new conversation is not there yet.
NOT_YET_THERE = frozenset({"not_found", "agent_id_mismatch"})
# Tools that only read and are not metered: the only ones asked again after a rate limit.
READ_ONLY = frozenset(
    {
        "artifact_get",
        "conversation_get",
        "conversation_list",
        "datapack_describe",
        "datapack_list",
        "knowledgebase_document_status",
        "memory_get_all",
        "memory_get_by_id",
        "selflearning_query_log",
        "selflearning_shortfalls",
        "selflearning_status",
    }
)


class MekoClient(ClientExtras):
    def __repr__(self) -> str:
        return f"MekoClient(calls={sum(self.calls.values())})"

    def _mcp_url(self) -> str:
        return os.environ.get("MEKO_MCP_URL", "").strip() or MCP_URL

    def _headers(self) -> dict[str, str]:
        key = os.environ.get("MEKO_API_KEY", "").strip()
        if not key:
            raise MekoError("MEKO_API_KEY is not set", "no_key")
        return {"Authorization": f"Bearer {key}", "User-Agent": USER_AGENT}

    def list_tools(self) -> list[dict]:
        return self._request("tools/list", {}, count=["tools/list"])["tools"]

    def call(self, tool: str, args: dict[str, Any]) -> Any:
        return self._patient(tool in READ_ONLY, lambda: self._call(tool, args))

    def _call(self, tool: str, args: dict[str, Any]) -> Any:
        """One tool call. `None` arguments are left out (Meko refuses unknown arguments)."""
        args = {k: v for k, v in args.items() if v is not None}
        params = {"name": tool, "arguments": args}
        result = self._request("tools/call", params, count=[tool])
        content = result.get("content") or [{}]
        text = content[0].get("text", "")
        try:
            data = json.loads(text)
        except ValueError:
            # VERIFY IN MEKO: rejected arguments come back as plain text. Only the first line
            # is kept, because later lines can echo our argument values.
            first = text.splitlines()[0][:160] if text else "empty reply"
            raise MekoError(f"{tool}: {first}", "bad_reply") from None
        # an error, or a reply that is only a `detail` (the official skill: "error-shaped")
        if isinstance(data, dict) and (data.get("error") or set(data) == {"detail"}):
            code = str(data.get("error") or "detail")[:80]
            raise MekoError(f"{tool} failed: {code}", code)
        if result.get("isError"):
            raise MekoError(f"{tool} failed", "is_error")
        return data

    def rest(self, method: str, path: str, **kwargs: Any) -> Any:
        return self._patient(method == "GET", lambda: self._rest(method, path, **kwargs))

    def _rest(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self._send(method, REST_URL + path, count=[f"REST {method}"], **kwargs)
        try:
            body = response.json()
        except ValueError:
            body = {}
        if response.status_code >= 400:
            code = str((body.get("error") or {}).get("code") or response.status_code)
            raise MekoError(f"REST {method} failed: HTTP {response.status_code} {code}", code)
        return body.get("data")

    # --- conversations ---
    def open_conversation(self, pack: str, key: str, title: str, agent_id: str) -> str:
        """`key` is Meko's dedup key: the same key reconnects the same conversation."""
        # Confirmed by live call 2026-12-26: `datapack_id` is the pack's id (a name is refused with
        # datapack_access_denied), and one `session_id` gives the SAME conversation id in two
        # datapacks. So the pack is part of the key: bench conditions on separate packs reuse
        # keys, and must not share a conversation.
        data = self.call(
            "conversation_create",
            {
                "session_id": f"{key}@{pack}",
                "title": title,
                "agent_id": agent_id,
                "datapack_id": pack,
            },
        )
        return data.get("id") or data["conversation_id"]

    def add_turn(
        self,
        pack: str,
        conversation_id: str,
        agent_id: str,
        user_text: str,
        reply_text: str,
        seed: str,
        reasoning: str | None = None,
        plan: list[str] | None = None,
    ) -> None:
        # Confirmed by live call 2026-12-26: the parameter names (input, output, seed,
        # reasoning, plan). A turn is written in the background: a read right after may not show
        # it yet.
        # VERIFY IN MEKO: that a repeated seed does not store the turn twice
        args = {
            "conversation_id": conversation_id,
            "input": user_text,
            "output": reply_text,
            "agent_id": agent_id,
            "seed": seed,
            "reasoning": reasoning,
            "plan": plan,
            "datapack_id": pack,
        }
        # documented race right after create; the seed makes the retry safe
        # VERIFY IN MEKO: the race is reported with the codes not_found / agent_id_mismatch
        # VERIFY IN MEKO: how long it lasts (seen live to outlast 1 s), and whether a refused
        # try costs a conversation turn
        for wait in config.MEKO_NEW_CONVERSATION_WAITS_S:
            try:
                self.call("conversation_add_message", args)
                return
            except MekoError as error:
                if error.code not in NOT_YET_THERE:
                    raise
                self._sleep(wait)
        self.call("conversation_add_message", args)

    def conversations(self, pack: str) -> list[dict]:
        found: list[dict] = []
        # Confirmed by live call 2026-12-26: limit and offset, rows under `conversations`, a
        # `has_more` flag. A conversation with no turn is not listed.
        while True:
            data = self.call(
                "conversation_list",
                # VERIFY IN MEKO: max page size of the conversation listing (U-05)
                {"datapack_id": pack, "limit": config.MEKO_CONVERSATION_PAGE, "offset": len(found)},
            )
            rows = reply_rows("conversation_list", data, "conversations")
            found += rows
            if not data.get("has_more") or not rows:
                return found

    def turns(self, pack: str, conversation_id: str, agent_id: str | None) -> list[dict]:
        # Confirmed by live call 2026-12-26: messages carry `output`; a JSON string we sent
        # comes back parsed, as an object.
        # VERIFY IN MEKO: that another agent_id than the creator's is refused
        data = self.call(
            "conversation_get",
            {
                "conversation_id": conversation_id,
                "agent_id": agent_id,
                "include_messages": True,
                "datapack_id": pack,
            },
        )
        return data.get("messages", [])

    # --- memory ---
    def add_memory(
        self, pack: str, conversation_id: str, agent_id: str, text: str, metadata: dict
    ) -> str | None:
        """Returns the memory id, or None if Meko stored nothing."""
        # Confirmed by live call 2026-12-26: a JSON string comes back from the listing as the
        # same string.
        # VERIFY IN MEKO: the size limit of `text` and `metadata`
        data = self.call(
            "memory_add",
            {
                "text": text,
                "conversation_id": conversation_id,
                "agent_id": agent_id,
                "metadata": json.dumps(metadata),
                "datapack_id": pack,
            },
        )
        results = data.get("results") or []
        return results[0].get("id") if results else None

    def memories(self, pack: str, conversation_id: str) -> list[str]:
        """Text of every unpromoted memory of this account in the pack."""
        texts: list[str] = []
        page = 1
        while True:
            # Confirmed by live call 2026-12-26: no agent_id means all agents; conversation_id
            # does not filter
            data = self.call(
                "memory_get_all",
                {
                    "conversation_id": conversation_id,
                    "datapack_id": pack,
                    "page": page,
                    # Confirmed by live call 2026-12-26: the server caps page_size at 100 (tool
                    # description)
                    "page_size": config.MEKO_MEMORY_PAGE,
                },
            )
            # Confirmed by live call 2026-12-26: the list is `memories`, each row's text is
            # `data`, and the reply has `total_pages`
            rows = reply_rows("memory_get_all", data, "memories", "results")
            texts += [r.get("data") or r.get("memory") or "" for r in rows]
            if page >= data.get("total_pages", 1) or not rows:
                return texts
            page += 1

    def promoted_ids(self, pack: str, conversation_id: str) -> set[str]:
        """Ids of the memories already promoted in the pack."""
        found: set[str] = set()
        page = 1
        while True:
            # Confirmed by live call 2026-12-26: `promoted=True` lists under `promoted_memories`,
            # and a row's `id` is the id the memory had before promotion
            data = self.call(
                "memory_get_all",
                {
                    "conversation_id": conversation_id,
                    "datapack_id": pack,
                    "promoted": True,
                    "page": page,
                    "page_size": config.MEKO_MEMORY_PAGE,
                },
            )
            rows = reply_rows("memory_get_all", data, "promoted_memories")
            found |= {r.get("id") for r in rows}
            if page >= data.get("total_pages", 1) or not rows:
                return found
            page += 1

    def promote(
        self, pack: str, conversation_id: str, agent_id: str, memory_ids: list[str]
    ) -> list[str]:
        """Returns the ids Meko did not find."""
        # Confirmed by live call 2026-12-26: the memory keeps its id, leaves the private listing
        # and is found by knowledgebase_search.
        # VERIFY IN MEKO: U-01, another member's view; datapack owner/maintainer only
        data = self.call(
            "memory_promote",
            {
                "conversation_id": conversation_id,
                "memory_ids": memory_ids,
                "agent_id": agent_id,
                "datapack_id": pack,
            },
        )
        return data.get("not_found_ids") or []

    def context_search(
        self, pack: str, conversation_id: str, query: str, agent_id: str | None, limit: int
    ) -> dict:
        """The whole reply: `results` buckets plus `match_quality` (U-02)."""
        # Confirmed by live call 2026-12-26: the parameters; `results` is an object of buckets
        # (memory rows carry `id`, `memory`, `score`), with `match_quality`, `agent_hint`,
        # `token_savings`
        data = self.call(
            "context_search",
            {
                "query": query,
                "conversation_id": conversation_id,
                "agent_id": agent_id,
                "datapack_id": pack,
                "limit": limit,
            },
        )
        if not isinstance(data, dict) or not isinstance(data.get("results"), dict):
            raise MekoError("context_search failed: no results object", "bad_reply")
        return data

    def update_conversation(
        self, pack: str, conversation_id: str, agent_id: str, metadata: dict
    ) -> None:
        # VERIFY IN MEKO: creator's agent_id only; does metadata replace or merge? The store
        # does not rely on it: markers are its own records
        args = {"conversation_id": conversation_id, "agent_id": agent_id, "datapack_id": pack}
        self.call("conversation_update", {**args, "metadata": json.dumps(metadata)})

    def _scoped(self, tool: str, pack: str, conversation_id: str, **args: Any) -> Any:
        return self.call(tool, {**args, "conversation_id": conversation_id, "datapack_id": pack})

    # --- evidence lookup ---
    def search_memories(
        self, pack: str, conversation_id: str, query: str, limit: int = 10
    ) -> list[dict]:
        """Unpromoted memories only; agent_id does not filter (documented)."""
        # VERIFY IN MEKO: similarity floor 0.2 and the row shape
        reply = self._scoped("memory_search", pack, conversation_id, query=query, limit=limit)
        return reply_rows("memory_search", reply, "results")

    def get_memory(self, pack: str, conversation_id: str, memory_id: str) -> Any:
        # VERIFY IN MEKO: reply shape, and whether a promoted memory is still returned
        return self._scoped("memory_get_by_id", pack, conversation_id, memory_id=memory_id)
