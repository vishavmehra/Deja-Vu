"""Meko over plain HTTP: MCP tools and the Datapack REST API (wire details in _transport.py).

The only file that names Meko tools or endpoints. Everything here comes from the public docs
(research file `scratch/meko-reference.md`); NOTHING has been run against a live account.
The key is read from the environment here, and is never logged or put in a message.
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any

from adapters.meko._transport import MekoError, Transport

MCP_URL = "https://mcp.mekodata.ai/mcp"
REST_URL = "https://api.mekodata.ai/api/v1"
USER_AGENT = "deja-vu/0.1"  # Meko rejects requests without one
# VERIFY IN MEKO: max page sizes of the memory and conversation listings (U-05)
MEMORY_PAGE = 100
CONVERSATION_PAGE = 200


class MekoClient(Transport):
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
        self.calls["tools/list"] += 1
        return self._request("tools/list", {})["tools"]

    def call(self, tool: str, args: dict[str, Any]) -> Any:
        """One tool call. `None` arguments are left out (Meko refuses unknown arguments)."""
        self.calls[tool] += 1
        args = {k: v for k, v in args.items() if v is not None}
        result = self._request("tools/call", {"name": tool, "arguments": args})
        content = result.get("content") or [{}]
        text = content[0].get("text", "")
        try:
            data = json.loads(text)
        except ValueError:
            # VERIFY IN MEKO: rejected arguments come back as plain text. Only the first line
            # is kept, because later lines can echo our argument values.
            first = text.splitlines()[0][:160] if text else "empty reply"
            raise MekoError(f"{tool}: {first}", "bad_reply") from None
        if isinstance(data, dict) and data.get("error"):
            code = str(data["error"])[:80]
            raise MekoError(f"{tool} failed: {code}", code)
        if result.get("isError"):
            raise MekoError(f"{tool} failed", "is_error")
        return data

    def rest(self, method: str, path: str, **kwargs: Any) -> Any:
        self.calls[f"REST {method}"] += 1
        response = self._send(method, REST_URL + path, **kwargs)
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
            if error.code not in {"not_found", "agent_id_mismatch"}:
                raise
            self._sleep(1.0)
            self.call("conversation_add_message", args)

    def conversations(self, pack: str) -> list[dict]:
        found: list[dict] = []
        while True:
            data = self.call(
                "conversation_list",
                {"datapack_id": pack, "limit": CONVERSATION_PAGE, "offset": len(found)},
            )
            found += data.get("conversations", [])
            if not data.get("has_more") or not data.get("conversations"):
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
                    "page_size": MEMORY_PAGE,
                },
            )
            rows = data.get("memories") or data.get("results") or []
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

    # --- artifacts and knowledge ---
    def put_artifact(
        self, pack: str, conversation_id: str, agent_id: str, name: str, data: bytes, mime: str
    ) -> str:
        reply = self.call(
            "artifact_put",
            {
                "filename": name,
                "content_base64": base64.b64encode(data).decode(),
                "content_type": mime,
                "conversation_id": conversation_id,
                "datapack_id": pack,
                "agent_id": agent_id,
            },
        )
        return reply["content_hash"]

    def get_artifact(self, pack: str, conversation_id: str, content_hash: str) -> bytes:
        """KeyError if Meko does not know the hash."""
        try:
            reply = self.call(
                "artifact_get",
                {
                    "content_hash": content_hash,
                    "conversation_id": conversation_id,
                    "datapack_id": pack,
                },
            )
            encoded = reply.get("content_base64")
            if not encoded:  # large files: the MCP server writes a file on its side, use REST
                reply = self.rest("GET", f"/datapacks/{pack}/artifacts/{content_hash}")
                encoded = reply.get("content_base64") or reply["content_base64_large"]
        except MekoError as error:
            # VERIFY IN MEKO: error codes for an unknown or expired artifact
            if error.code.lower() in {"not_found", "404", "artifact_expired", "artifact_deleted"}:
                raise KeyError(content_hash) from None
            raise
        return base64.b64decode(encoded)

    def upload_document(
        self,
        pack: str,
        conversation_id: str,
        agent_id: str,
        name: str,
        data: bytes,
        content_hash: str,
    ) -> str:
        """Returns the document key."""
        reply = self.call(
            "knowledgebase_upload_document",
            {
                "filename": name,
                "size": len(data),
                "content_hash": content_hash,
                "conversation_id": conversation_id,
                "content_head_base64": base64.b64encode(data[:3072]).decode(),
                "datapack_id": pack,
                "agent_id": agent_id,
            },
        )
        if not reply.get("already_uploaded"):
            # presigned URL: no Authorization header; the file part goes last
            response = self._send(
                "POST",
                reply["url"],
                auth=False,
                data=reply["fields"],
                files={"file": (name, data)},
            )
            if response.status_code >= 300:
                raise MekoError(f"upload failed: HTTP {response.status_code}", "upload")
        return reply["key"]

    def decision_trace(self, pack: str, conversation_id: str, message_id: str) -> Any:
        """REST only. VERIFY IN MEKO: U-07, the response shape is undocumented. Used by the
        spike; the store reads its own trace records instead."""
        return self.rest(
            "GET",
            f"/datapacks/{pack}/conversations/{conversation_id}/messages/{message_id}"
            "/decision-trace",
        )
