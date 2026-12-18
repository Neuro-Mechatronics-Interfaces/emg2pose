"""Check both import orders in fresh interpreters, including scripts/ shadowing."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("first", ["emg2hand", "pose_studio"])
@pytest.mark.parametrize("script_path", [False, True])
def test_legacy_identity(first, script_path):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    code = """
import importlib
import sys

if sys.argv[2]:
    sys.path.insert(0, sys.argv[2])
importlib.import_module(sys.argv[1] + ".io")
import pose_studio
import emg2hand
assert pose_studio.__version__ == emg2hand.__version__ == "0.4.0"
for name in ("io", "dataset", "cli", "face_replay", "studio_gui"):
    old = importlib.import_module("emg2hand." + name)
    new = importlib.import_module("pose_studio." + name)
    assert old is new, name
assert "mujoco" not in sys.modules
assert "webview" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code, first, str(scripts) if script_path else ""],
                   check=True)


def test_legacy_cli():
    output = subprocess.check_output([sys.executable, "-m", "emg2hand.cli", "--help"], text=True)
    assert "emg2hand" in output and "inventory" in output
