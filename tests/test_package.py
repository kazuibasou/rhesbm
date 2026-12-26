from pathlib import Path

import rhesbm

ROOT = Path(__file__).resolve().parents[1]


def test_agents_md_is_shipped_with_the_package():
    root = ROOT / "AGENTS.md"
    shipped = Path(rhesbm.__file__).with_name("AGENTS.md")
    assert shipped.read_text() == root.read_text()
    assert "AI assistants" in rhesbm.__doc__


def test_public_names():
    for name in rhesbm.__all__:
        assert hasattr(rhesbm, name)
    assert set(rhesbm.PAPER_HALF_LIVES) == {"contact", "email", "tags", "network_science", "synthetic"}


def test_import_without_docstrings():
    import os
    import subprocess
    import sys
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    out = subprocess.run([sys.executable, "-OO", "-c", "import rhesbm"], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
