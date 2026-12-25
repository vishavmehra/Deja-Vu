from pathlib import Path

import pytest

from tests.orchestrate._support import write_scripts


@pytest.fixture
def scripts(tmp_path: Path) -> Path:
    return write_scripts(tmp_path)
