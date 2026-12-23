"""The projects' own scripts run without poly-beta installed: ``python main.py`` in a
project's directory, as their READMEs say, finds the shared rules in the repository."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from polybeta.registry import find

CODE = """
import sys
sys.path = [p for p in sys.path if "polybeta" not in p and not p.rstrip("/").endswith("src")]
sys.meta_path = [f for f in sys.meta_path if "editable" not in repr(f).lower()]
try:
    import polybeta
except ModuleNotFoundError:
    pass
else:
    sys.exit("polybeta is still on the path, so this shows nothing")
import {package}
from polybeta.core import Fee
"""


@pytest.mark.parametrize(
    "project, package",
    [("spain", "lpoly"), ("italy", "calcio_edge"), ("france", "ligue_poly"), ("germany", "blpoly")],
)
def test_shared_rules_are_found_without_an_install(project, package):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = subprocess.run(
        [sys.executable, "-c", CODE.format(package=package)],
        cwd=find(project).path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
