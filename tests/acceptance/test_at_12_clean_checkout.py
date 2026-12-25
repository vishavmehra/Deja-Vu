"""AT-12 Clean checkout.

The full run clones the committed repository into a new folder and follows README.md. It
installs from the network, so it is opt-in (DV_AT12_CLEAN_CHECKOUT=1), and it needs what
README "What you need to bring" lists: live Meko on an empty datapack, an LLM key, your own
training lines (DV_AT12_TRAIN_DIR) and simulator scripts (DV_AT12_SCRIPTS_DIR). The
scripts are copied, never opened here.
"""

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from tests.acceptance._support import ROOT, live, live_llm_vars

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


class TestFull:
    pytestmark = live(
        "DV_AT12_CLEAN_CHECKOUT",
        "DV_AT12_TRAIN_DIR",
        "DV_AT12_SCRIPTS_DIR",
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

        shutil.copytree(os.environ["DV_AT12_TRAIN_DIR"], repo / "data" / "mine")
        shutil.copytree(os.environ["DV_AT12_SCRIPTS_DIR"], repo / "sim" / "scripts")
        run(python, "-m", "tagger.train", "--data", "data/mine")
        run(python, "-m", "bench.run", "--quick", "--llm", "--seed", "7")
        run(python, "-m", "tools.make_negative_set")
        run(python, "-m", "tools.seed_negatives")
        run(python, "-c", CHECK)
