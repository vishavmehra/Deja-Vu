"""Scam sequences reconstructed from public reporting, traceable to the page they came from.

Run: python -m tools.collect_reports read URL [URL ...]    (robots check, then page text)
     python -m tools.collect_reports write LIST.json

LIST.json is written by whoever read the pages: a list of {url, publisher, date, title,
family, kind, lang, terms, steps: [{speaker, text, quote?, verbatim?}], place?, provenance?,
target_paid?, composite?, rejected?, final_url?}. `text` is a short paraphrase in the reader's
own words, or with `verbatim` the sender's words as printed; `quote` is a few of those words.
`write` fetches the page again and drops a record whose quoted words are not on it.
Names and places are replaced by the reader ([NAME], [PLACE]); the scrubber cannot find them.
No article text is stored: `read` prints it and writes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.robotparser import RobotFileParser

import httpx

from core import config
from tools import collect
from tools.collect_scrub import scrub

_OPTIONAL = ("place", "provenance", "target_paid", "outcome", "composite", "rejected") + (
    "final_url",
    "previous_item_id",
    "case_date",
)
# A site that shuts out any of these is left alone: the reader may be an AI agent.
AGENTS = (collect.USER_AGENT, "ClaudeBot", "Claude-User", "anthropic-ai")


class Robots:
    """One robots.txt per host. A host that refuses is not asked again in this run."""

    def __init__(self, http: collect.Polite) -> None:
        self.http = http
        self._rules: dict[str, RobotFileParser | None] = {}  # None: leave the host alone

    def allows(self, url: str) -> bool:
        parsed = httpx.URL(url)
        host = f"{parsed.scheme}://{parsed.netloc.decode()}"
        if host not in self._rules:
            rules: RobotFileParser | None = RobotFileParser()
            try:
                body = self.http.request("GET", f"{host}/robots.txt")
                rules.parse(body.decode("utf-8", "replace").splitlines())
            except collect.Refused as error:
                if error.status in (404, 410):  # no robots.txt: nothing is forbidden
                    rules.parse([])
                else:
                    rules = None
            self._rules[host] = rules
        found = self._rules[host]
        # ponytail: urllib.robotparser ignores * wildcards inside paths
        return found is not None and all(found.can_fetch(agent, url) for agent in AGENTS)

    def block(self, url: str) -> None:
        parsed = httpx.URL(url)
        self._rules[f"{parsed.scheme}://{parsed.netloc.decode()}"] = None


class _Text(HTMLParser):
    _SKIP = ("script", "style", "nav", "footer", "aside", "noscript")
    _BREAK = ("p", "li", "h1", "h2", "h3", "tr", "br", "div", "blockquote", "title")

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skipping = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._skipping += tag in self._SKIP
        if tag in self._BREAK:
            self.parts.append("\n")
        named = dict(attrs)
        if tag == "meta" and "published_time" in (named.get("property") or ""):
            self.parts.append(f"\npublished {named.get('content')}\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skipping:
            self._skipping -= 1

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self.parts.append(data)


_DATE_LINE = re.compile(r"published|created on|updated|\b20[12]\d\b", re.IGNORECASE)


def page_text(html: str, min_line: int = 90) -> str:
    """Visible lines of at least `min_line` characters (menus and headlines drop out), plus
    short lines that look like a date."""
    parser = _Text()
    parser.feed(html)
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    kept = (ln for ln in lines if len(ln) >= min_line or (ln and _DATE_LINE.search(ln)))
    return "\n".join(dict.fromkeys(kept))


def flat_text(body: bytes) -> str:
    """All text of a page or PDF on one line, to look quoted words up in."""
    if body.startswith(b"%PDF"):
        # ponytail: needs pdftotext on PATH (ships with Git); a PDF library if that ever fails
        with tempfile.TemporaryDirectory() as folder:  # some builds cannot read stdin
            page = Path(folder) / "page.pdf"
            page.write_bytes(body)
            args = ["pdftotext", "-enc", "UTF-8", str(page), "-"]
            done = subprocess.run(args, capture_output=True, check=False)
        return " ".join(done.stdout.decode("utf-8", "replace").split())  # empty if unreadable
    parser = _Text()
    parser.feed(body.decode("utf-8", "replace"))
    return " ".join("".join(parser.parts).split())


def _as_printed(entry: dict[str, Any], url: str, http: collect.Polite) -> bool:
    """True if every verbatim step and every quote is on the page, word for word."""
    wanted = [step["text"] for step in entry["steps"] if step.get("verbatim")]
    wanted += [step["quote"] for step in entry["steps"] if step.get("quote")]
    if not wanted:
        return True
    try:
        page = flat_text(http.request("GET", url))
    except collect.Refused:
        return False
    missing = [words for words in wanted if " ".join(words.split()) not in page]
    for words in missing:
        print(f"not on the page: {words[:60]}")
    return not missing


def _short(entry: dict[str, Any]) -> bool:
    """False if a step or a quote is long enough to be a copy of the article."""
    return all(
        len(step["text"]) <= config.COLLECT_MAX_STEP_CHARS
        and len(step.get("quote", "").split()) <= config.COLLECT_MAX_QUOTE_WORDS
        for step in entry["steps"]
    )


def from_reports(entries: list[dict[str, Any]], robots: Robots) -> Iterator[dict[str, Any] | None]:
    """Records for the entries. None for one that is too long, disallowed or still dirty."""
    for entry in entries:
        url = entry["url"].split("#")[0]  # "#n" marks one of several cases on a page
        if not (_short(entry) and robots.allows(url) and _as_printed(entry, url, robots.http)):
            print(f"skipped: {url}")
            yield None
            continue
        record = collect._record(
            f"report:{httpx.URL(url).host}",
            url,
            entry["terms"],
            entry["kind"],
            "reconstructed",
            [(step["speaker"], step["text"]) for step in entry["steps"]],
        )
        if record is None:
            print(f"skipped: {url}")
            yield None
            continue
        record["source_url"] = url  # the query string is the page id on government sites
        for turn, step in zip(record["turns"], entry["steps"], strict=True):
            if step.get("quote"):
                turn["quote"] = scrub(step["quote"])
            if step.get("verbatim"):
                turn["verbatim"] = True
        record.update({key: entry[key] for key in _OPTIONAL if key in entry})
        quoted = all(step.get("verbatim") for step in entry["steps"])
        record.update(
            publisher=entry["publisher"],
            date=entry["date"],
            title=scrub(entry["title"]),
            family=entry["family"],
            lang=entry["lang"],
            fidelity="verbatim" if quoted else "reconstruction",
            origin_id=f"org-{hashlib.sha256(url.encode()).hexdigest()[:10]}",
        )
        yield record


def read(urls: list[str], http: collect.Polite) -> None:
    robots = Robots(http)
    for url in urls:
        if not robots.allows(url):
            print(f"=== NOT ALLOWED (robots.txt or refusal): {url}")
            continue
        try:
            body = http.request("GET", url)
        except collect.Refused as error:
            if error.status in (403, 429):  # the host said stop; a missing page does not
                robots.block(url)
            print(f"=== REFUSED: {url}: {error}")
            continue
        text = page_text(body.decode("utf-8", "replace"))
        print(f"=== {url}\n{text[: config.COLLECT_MAX_PAGE_CHARS]}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Public reports as scam sequences.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("read").add_argument("urls", nargs="+")
    write = commands.add_parser("write")
    write.add_argument("list", type=Path)
    write.add_argument("--label", default="public_reports", help="output file name stem")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    http = collect.Polite()
    if args.command == "read":
        read(args.urls, http)
        return
    entries = json.loads(args.list.read_text(encoding="utf-8"))
    records = from_reports(entries, Robots(http))
    path, written, dropped = collect.collect(records, args.label, len(entries))
    print(f"{written} records, {dropped} dropped: {path or 'no file'}")


if __name__ == "__main__":
    main()
