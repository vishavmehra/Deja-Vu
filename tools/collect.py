"""Collect candidate gold transcripts and hard negatives into data/raw/ (gitignored).

Run: python -m tools.collect hf --dataset youtube_scam_calls [--limit 20]
     python -m tools.collect reddit --subreddit Scams [--limit 50]

Output is raw material, not the gold set. Numbers, addresses, links and handles are redacted
here; names and places are not. A person removes them, then sets "redacted_by", and only
then will tools.prelabel accept the record. Only counts and paths are printed.

No forum scraping: 419eater's terms forbid reproducing its material, and scamwarners answers
automated requests with a challenge (checked 2026-12-26).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import time
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from core import config
from core.entities import extract_entities
from core.types import SCHEMA_VERSION, Turn
from tools.collect_scrub import scrub

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
USER_AGENT = "research-collector/0.1"  # generic on purpose: no personal or project details
_REDDIT_LICENCE = "Reddit Data API Terms: no redistribution; model training needs permission"
_SUBREDDIT = re.compile(r"[A-Za-z0-9_]{2,21}")
# Words that make a genuine message look like a scam (bank, courier, OTP, KYC).
_LOOKALIKE = re.compile(
    r"\b(otp|one[- ]time|bank|a/c|acct|account|kyc|courier|parcel|deliver\w*|shipment"
    r"|transaction|debited|credited|verification code)\b",
    re.IGNORECASE,
)
_SPEAKER = re.compile(r"(?:^|\s)(Suspect|Innocent):\s*")
_ROLES = {"Suspect": "scammer", "Innocent": "target"}

Turns = list[tuple[str, str]]  # (speaker, text)


def _youtube_turns(row: dict[str, str]) -> Turns | None:
    parts = _SPEAKER.split(row.get("dialogue") or "")[1:]
    turns = [(_ROLES[who], said.strip()) for who, said in zip(parts[::2], parts[1::2], strict=True)]
    return [t for t in turns if t[1]] or None


def _genuine_sms(row: dict[str, str]) -> Turns | None:
    wanted = (row.get("label"), row.get("origin"), row.get("channel")) == ("safe", "real", "sms")
    text = (row.get("text") or "").strip()
    return [("unknown", text)] if wanted and _LOOKALIKE.search(text) else None


# Vetted datasets only: licence and real/synthetic were read from each page on 2026-12-26.
DATASETS: dict[str, dict[str, Any]] = {
    "youtube_scam_calls": {
        "repo": "BothBosu/youtube-scam-conversations",
        "revision": "d0b94f1e2a9522af4703154c805d02d5c596110d",
        "file": "youtube_scam_conversations.csv",
        "licence": "apache-2.0 (as stated by uploader; source videos are third-party)",
        "kind": "scam",
        "real_or_synthetic": "real",
        "turns": _youtube_turns,
    },
    "scam_shield_genuine_sms": {
        "repo": "rasheq/scam-shield-sms",
        "revision": "596ea9aab799041e8629e77b22e43909c008bc36",
        "file": "train.csv",
        "licence": "cc-by-4.0",
        "kind": "candidate_negative",
        "real_or_synthetic": "real",  # only rows with origin == real are taken
        "turns": _genuine_sms,
    },
}


class Refused(Exception):
    """The server said no (403, 429) or failed. Nothing more is requested; nothing is retried."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class Polite:
    """httpx with a per-host pause, a size cap and a stop on refusal."""

    def __init__(
        self,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = httpx.Client(
            transport=transport,
            headers={"User-Agent": USER_AGENT},
            timeout=config.COLLECT_TIMEOUT_S,
            follow_redirects=True,
        )
        self._clock, self._sleep = clock, sleep
        self._last: dict[str, float] = {}

    def request(self, method: str, url: str, **kwargs: Any) -> bytes:
        host = httpx.URL(url).host
        if host in self._last:
            wait = self._last[host] + config.COLLECT_MIN_INTERVAL_S - self._clock()
            if wait > 0:
                self._sleep(wait)
        try:
            with self._client.stream(method, url, **kwargs) as reply:
                if reply.status_code != 200:
                    raise Refused(
                        f"{host} answered {reply.status_code}; stopped", reply.status_code
                    )
                body = bytearray()
                for chunk in reply.iter_bytes():
                    body += chunk
                    if len(body) > config.COLLECT_MAX_BYTES:
                        raise Refused(f"{host} sent more than the size cap; stopped")
        except httpx.HTTPError as error:
            raise Refused(f"{host}: {type(error).__name__}; stopped") from error
        finally:
            self._last[host] = self._clock()
        return bytes(body)


def _record(
    source: str, url: str, licence: str, kind: str, real: str, turns: Turns
) -> dict[str, Any] | None:
    """One output line, scrubbed. None if the project's own extractor still finds something."""
    clean = [(speaker, scrub(text)) for speaker, text in turns]
    if extract_entities([Turn("scammer", text, "", {}) for _, text in clean]):
        return None
    digest = hashlib.sha256("\n".join(text for _, text in clean).encode()).hexdigest()
    return {
        "schema_version": SCHEMA_VERSION,
        "item_id": f"col-{digest[:12]}",
        "source": source,
        "source_url": url.split("?")[0],
        "licence": licence,
        "collected_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "kind": kind,
        "real_or_synthetic": real,
        "turns": [{"speaker": speaker, "text": text} for speaker, text in clean],
    }


def from_hf(http: Polite, name: str) -> Iterator[dict[str, Any] | None]:
    spec = DATASETS[name]
    page = f"https://huggingface.co/datasets/{spec['repo']}"
    body = http.request("GET", f"{page}/resolve/{spec['revision']}/{spec['file']}")
    for row in csv.DictReader(io.StringIO(body.decode("utf-8-sig"), newline="")):
        turns = spec["turns"](row)
        if turns:
            yield _record(
                f"hf:{spec['repo']}",
                page,
                spec["licence"],
                spec["kind"],
                spec["real_or_synthetic"],
                turns,
            )


def from_reddit(
    http: Polite, subreddit: str, env: Mapping[str, str]
) -> Iterator[dict[str, Any] | None]:
    """New posts through the official API (application-only OAuth). Authors are never read."""
    client_id = env.get("REDDIT_CLIENT_ID")
    secret = env.get("REDDIT_CLIENT_SECRET")
    if not (client_id and secret):
        print("reddit skipped: REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET are not set")
        return
    if not _SUBREDDIT.fullmatch(subreddit):
        raise ValueError("not a subreddit name")
    token = json.loads(
        http.request(
            "POST",
            "https://www.reddit.com/api/v1/access_token",
            auth=(client_id, secret),
            data={"grant_type": "client_credentials"},
        )
    )["access_token"]
    after = None
    while True:
        params = {"limit": config.COLLECT_REDDIT_PAGE, "raw_json": 1}
        if after:
            params["after"] = after
        listing = json.loads(
            http.request(
                "GET",
                f"https://oauth.reddit.com/r/{subreddit}/new",
                params=params,
                headers={"Authorization": f"bearer {token}"},
            )
        )["data"]
        for child in listing["children"]:
            post = child["data"]
            body = (post.get("selftext") or "").strip()
            if body in ("", "[removed]", "[deleted]"):
                continue
            yield _record(
                f"reddit:r/{subreddit}",
                f"https://redd.it/{post['id']}",
                _REDDIT_LICENCE,
                "scam",
                "real",
                [("unknown", f"{post.get('title', '')}\n{body}".strip())],
            )
        after = listing.get("after")
        if not after:
            return


def collect(
    records: Iterator[dict[str, Any] | None], label: str, limit: int, out_dir: Path = RAW_DIR
) -> tuple[Path | None, int, int]:
    """Write at most `limit` distinct records to a new file. Returns (path, written, dropped).

    A refusal ends the run; what was already collected is kept.
    """
    limit = max(0, min(limit, config.COLLECT_MAX_ITEMS))
    kept: dict[str, dict[str, Any]] = {}
    dropped = 0
    try:
        while len(kept) < limit:
            record = next(records, False)
            if record is False:
                break
            if record is None:
                dropped += 1
            else:
                kept[record["item_id"]] = record
    except Refused as error:
        print(error)
    if not kept:
        return None, 0, dropped
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{label}-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}.jsonl"
    with path.open("x", encoding="utf-8") as handle:
        for record in kept.values():
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path, len(kept), dropped


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Collect raw candidate data into data/raw/.")
    sources = parser.add_subparsers(dest="source", required=True)
    hf = sources.add_parser("hf")
    hf.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    reddit = sources.add_parser("reddit")
    reddit.add_argument("--subreddit", required=True)
    for each in (hf, reddit):
        each.add_argument("--limit", type=int, default=config.COLLECT_MAX_ITEMS)
    args = parser.parse_args(argv)
    http = Polite()
    if args.source == "hf":
        records, label = from_hf(http, args.dataset), args.dataset
    else:
        records = from_reddit(http, args.subreddit, os.environ)
        label = f"reddit_{args.subreddit}"
    try:
        path, written, dropped = collect(records, label, args.limit)
    except ValueError as error:
        parser.exit(1, f"error: {error}\n")
    print(f"{written} records, {dropped} dropped (still held an identifier): {path or 'no file'}")


if __name__ == "__main__":
    main()
