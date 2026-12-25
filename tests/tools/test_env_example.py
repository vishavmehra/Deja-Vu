"""`.env.example` against the code (docs/env.template.md). Never reads `.env`."""

import re
from pathlib import Path

from tools.check_boundaries import ROOT, _py_files

SECRETS = {
    "MEKO_API_KEY", "META_API_KEY", "NEBIUS_API_KEY", "GOOGLE_API_KEY",
    "DV_ENTITY_SALT", "DV_CONSOLE_KEY",
}  # fmt: skip


def _values(path: Path) -> dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines if re.match(r"[A-Z_]+=", line))


def test_every_variable_the_code_reads_is_listed() -> None:
    name = re.compile(r"[\"']((?:DV|MEKO|LLM)_[A-Z_]*[A-Z]|(?:META|NEBIUS|GOOGLE)_[A-Z_]+)[\"']")
    used = set()
    for folder in ("adapters", "api", "orchestrate", "bench"):
        for path in _py_files(ROOT, folder):
            used.update(name.findall(path.read_text(encoding="utf-8-sig")))
    assert used - set(_values(ROOT / ".env.example")) == set()


def test_secrets_are_empty() -> None:
    values = _values(ROOT / ".env.example")
    assert {k: v for k, v in values.items() if k in SECRETS and v} == {}
    assert SECRETS <= set(values)


def test_web_example_holds_only_public_names() -> None:
    web = _values(ROOT / "web" / ".env.example")
    assert set(web) == {"VITE_API_BASE", "VITE_USE_MOCK"}
    assert web["VITE_USE_MOCK"] == ""  # sample data is switched on by hand, never by copying
