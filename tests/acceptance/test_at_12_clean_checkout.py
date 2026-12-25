"""AT-12 Clean checkout.

The full run clones the committed repository into a new folder and follows README.md. It
installs from the network, so it is opt-in (DV_AT12_CLEAN_CHECKOUT=1), and it needs what
README "What you need to bring" lists: live Meko, an LLM key and your own simulator scripts
(DV_AT12_SCRIPTS_DIR; copied, never opened here). The tagger is built from the synthetic seed
set. The benchmark gets its own empty datapack (DV_AT12_BENCH_DATAPACK), because README keeps
sample sessions and benchmark runs apart.
"""

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from adapters.meko.fake import FakeStore
from bench import run as bench_run
from orchestrate.runner import run_rounds
from tests.acceptance._support import NOW, ROOT, SALT, KeywordTagger, live, live_llm_vars

README = (ROOT / "README.md").read_text(encoding="utf-8")
CHECK = (
    "from fastapi.testclient import TestClient; import api.main\n"
    "with TestClient(api.main.create_app()) as c:\n"
    "    body = c.post('/check', json={'text': 'Hello sir'}).json()\n"
    "    assert set(body) == {'reply', 'check_id'} and body['reply']\n"
)


def test_at_12_every_command_the_readme_names_exists() -> None:
    """AT-12: "follow README only" cannot work if README names a module that is gone."""
    modules = set(re.findall(r"python -m ([a-z_]+\.[a-z_.]+)", README))
    assert modules
    assert [m for m in sorted(modules) if importlib.util.find_spec(m) is None] == []
    for path in re.findall(r"^cp (tools/\S+) ", README, re.MULTILINE):
        assert (ROOT / path).is_file(), path


def test_at_12_shipped_samples_run_a_round_and_are_refused_by_the_benchmark(
    tmp_path: Path,
) -> None:
    """AT-12: what a clone can run with its own files (README step 4), and may not report."""
    samples = ROOT / "sim" / "sample_scripts"
    store = FakeStore()
    (summary,) = run_rounds(
        store,
        rounds=1,
        seed=7,
        scripts_dir=samples,
        tagger=KeywordTagger(),
        salt=SALT,
        clock=lambda: NOW,
    )
    assert summary["skipped"] == [] and summary["round_id"] == "s7-sample-r0"
    sessions = store.list_conversations()
    assert sessions and all("-sample-" in s.session_id for s in sessions)

    with pytest.raises(SystemExit, match="sample scripts"):
        bench_run.run_benchmark(
            lambda condition: FakeStore(),
            seed=7,
            quick=True,
            llm=None,
            tagger=KeywordTagger(),
            scripts_dir=samples,
            out_dir=tmp_path,
        )


class TestFull:
    pytestmark = live(
        "DV_AT12_CLEAN_CHECKOUT",
        "DV_AT12_SCRIPTS_DIR",
        "DV_AT12_BENCH_DATAPACK",
        "MEKO_DATAPACK_INTEL",
        "MEKO_DATAPACK_NEGATIVES",
        *live_llm_vars(),
    )

    def test_at_12_new_folder_clone_and_follow_readme(self, tmp_path: Path) -> None:
        """AT-12: "New folder, clone, follow README only -> Install, pytest -q, a quick
        benchmark and one check all work"."""
        repo = tmp_path / "Deja-Vu"
        venv = tmp_path / "venv"
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        env = {k: v for k, v in os.environ.items() if k not in ("PYTEST_CURRENT_TEST", "DV_ENV")}

        def run(*command: object, with_meko: bool = True) -> None:
            used = env if with_meko else {k: v for k, v in env.items() if "MEKO" not in k}
            subprocess.run([str(c) for c in command], cwd=repo, env=used, check=True)

        subprocess.run(["git", "clone", str(ROOT), str(repo)], check=True)
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
        torch = re.search(r"pip install (torch==\S+) --index-url (\S+)", README)
        run(python, "-m", "pip", "install", torch[1], "--index-url", torch[2])
        run(python, "-m", "pip", "install", "-e", ".[dev]")
        run(python, "-m", "pytest", "-q", with_meko=False)

        run(python, "-m", "tools.make_seed_set")
        run(python, "-m", "tagger.train")
        run(python, "-m", "tools.make_negative_set")
        run(python, "-m", "tools.seed_negatives")
        run(
            python,
            "-m",
            "orchestrate.runner",
            "--rounds",
            "1",
            "--scripts-dir",
            "sim/sample_scripts",
        )
        run(python, "-c", CHECK)

        shutil.copytree(os.environ["DV_AT12_SCRIPTS_DIR"], repo / "sim" / "scripts")
        for name in [k for k in env if k.startswith("MEKO_DATAPACK_FAM_")]:
            del env[name]
        env["MEKO_DATAPACK_OPS"] = os.environ["DV_AT12_BENCH_DATAPACK"]
        run(python, "-m", "bench.run", "--quick", "--llm", "--seed", "7")
