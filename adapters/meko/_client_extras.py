"""The rest of `MekoClient`: knowledge base, self-learning, datapacks, artifacts, REST trace.

Mixed into `MekoClient` (client.py), which supplies `call`, `rest` and `_scoped`. Same rule as
there: from the public docs only (`scratch/meko-reference.md`), nothing run against live Meko.
"""

from __future__ import annotations

import base64
from typing import Any

from adapters.meko._transport import MekoError, Transport, reply_rows


class ClientExtras(Transport):
    # --- knowledge base ---
    def search_knowledge(
        self, pack: str, conversation_id: str, query: str, agent_id: str | None, limit: int
    ) -> list[dict]:
        """Uploaded files and promoted memories."""
        # VERIFY IN MEKO: row shape; datapack_id has no default
        reply = self._scoped(
            "knowledgebase_search",
            pack,
            conversation_id,
            query=query,
            agent_id=agent_id,
            limit=limit,
        )
        return reply_rows("knowledgebase_search", reply, "results")

    def document_status(self, pack: str, conversation_id: str, key: str) -> dict:
        # VERIFY IN MEKO: states awaiting_upload, indexing, completed, failed, abandoned, oversized
        return self._scoped(
            "knowledgebase_document_status", pack, conversation_id, document_key=key
        )

    # --- self-learning: datapack owner or maintainer only ---
    # VERIFY IN MEKO: U-02, on the free plan, and every reply shape (undocumented)
    def learning_status(self, pack: str, conversation_id: str) -> dict:
        return self._scoped("selflearning_status", pack, conversation_id)

    def learning_query_log(self, pack: str, conversation_id: str, band: str = "low") -> dict:
        return self._scoped("selflearning_query_log", pack, conversation_id, band=band)

    def learning_shortfalls(self, pack: str, conversation_id: str, todo_id: str) -> dict:
        return self._scoped("selflearning_shortfalls", pack, conversation_id, todo_id=todo_id)

    def learning_verify(self, pack: str, conversation_id: str, log_id: str) -> dict:
        return self._scoped("selflearning_verify", pack, conversation_id, log_id=log_id)

    # --- datapack setup ---
    # VERIFY IN MEKO: all need a real conversation id; reply shapes
    def create_datapack(self, conversation_id: str, name: str) -> str:
        args = {"name": name, "conversation_id": conversation_id}
        return self.call("datapack_create", args)["datapack_id"]

    def list_datapacks(self, conversation_id: str) -> Any:
        return self.call("datapack_list", {"conversation_id": conversation_id})

    def describe_datapack(self, pack: str, conversation_id: str) -> dict:
        return self._scoped("datapack_describe", pack, conversation_id)

    # --- artifacts and knowledge ---
    def put_artifact(
        self, pack: str, conversation_id: str, agent_id: str, name: str, data: bytes, mime: str
    ) -> str:
        # VERIFY IN MEKO: artifact_put takes filename, content_base64, content_type,
        # conversation_id, datapack_id, agent_id, and replies with `content_hash`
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
                # VERIFY IN MEKO: the REST route GET /datapacks/{id}/artifacts/{content_hash},
                # and that it names the body `content_base64` or `content_base64_large`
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
        # VERIFY IN MEKO: the upload flow: knowledgebase_upload_document (these parameters, the
        # first 3072 bytes as content_head_base64) replies with url, fields, key or
        # already_uploaded; then a multipart POST to url, `fields` first, `file` last, no
        # Authorization header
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
