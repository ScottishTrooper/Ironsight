import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="session")
def fake_root(tmp_path_factory):
    from make_fake_speedplus import make
    return make(tmp_path_factory.mktemp("speedplus"), n=24, seed=1)
