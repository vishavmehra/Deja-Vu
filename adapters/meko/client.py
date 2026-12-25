"""Meko over plain HTTP: MCP tools and the Datapack REST API (wire details in _transport.py).

This file and `_client_extras.py` are the only ones that name Meko tools or endpoints.
Everything here comes from the public docs (research file `scratch/meko-reference.md`); NOTHING
has been run against a live account.
The key is read from the environment here, and is never logged or put in a message.
"""

from __future__ import annotations

import json
import os
from typing import Any

from adapters.meko._client_extras import ClientExtras
from adapters.meko._transport import MekoError, reply_rows
from core import config

# VERIFY IN MEKO: the MCP and REST base URLs below (documented, never called)
MCP_URL = "https://mcp.mekodata.ai/mcp"
REST_URL = "https://api.mekodata.ai/api/v1"
# VERIFY IN MEKO: requests without a User-Agent header are rejected, and any value is accepted
USER_AGENT = "deja-vu/0.1"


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
        # VERIFY IN MEKO: the dedup is per datapack. If it is per account, bench conditions on
        # separate datapacks would share conversations (same keys for the same seed).
        data = self.call(
            "conversation_create",
            {"session_id": key, "title": title, "agent_id": agent_id, "datapack_id": pack},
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
        # VERIFY IN MEKO: the parameter names of conversation_add_message (input, output, seed,
        # reasoning, plan), and that a repeated seed does not store the turn twice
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
        try:
            self.call("conversation_add_message", args)
        except MekoError as error:
            # documented race right after create; the seed makes the retry safe
            # VERIFY IN MEKO: the race is reported with the codes not_found / agent_id_mismatch
            if error.code not in {"not_found", "agent_id_mismatch"}:
                raise
            self._sleep(1.0)
            self.call("conversation_add_message", args)

    def conversations(self, pack: str) -> list[dict]:
        found: list[dict] = []
        # VERIFY IN MEKO: conversation_list takes limit and offset, and replies with its rows
        # under `conversations` and a `has_more` flag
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
        # VERIFY IN MEKO: agent_id must be the creator's, and messages carry `output`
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
        # VERIFY IN MEKO: a JSON string is stored byte for byte (docs disagree: it may pass
        # through fact extraction), and the size limit of `text` and `metadata`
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
            # VERIFY IN MEKO: no agent_id means all agents; conversation_id does not filter
            data = self.call(
                "memory_get_all",
                {
                    "conversation_id": conversation_id,
                    "datapack_id": pack,
                    "page": page,
                    # VERIFY IN MEKO: max page size of the memory listing (U-05)
                    "page_size": config.MEKO_MEMORY_PAGE,
                },
            )
            # VERIFY IN MEKO: the list is `memories` and each row's text is `data`
            rows = reply_rows("memory_get_all", data, "memories", "results")
            texts += [r.get("data") or r.get("memory") or "" for r in rows]
            if page >= data.get("total_pages", 1) or not rows:
                return texts
            page += 1

    def promote(
        self, pack: str, conversation_id: str, agent_id: str, memory_ids: list[str]
    ) -> list[str]:
        """Returns the ids Meko did not find."""
        # VERIFY IN MEKO: U-01, one-way move to shared knowledge; datapack owner/maintainer only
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
        # VERIFY IN MEKO: the context_search parameters (query, conversation_id, agent_id,
        # datapack_id, limit) and that `results` is an object of buckets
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
