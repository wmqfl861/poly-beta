"""Shared by the entry point's tests."""

import sys

import pytest

from polybeta import upkeep
from polybeta.registry import PROJECTS


@pytest.fixture(autouse=True)
def _own_run_log(tmp_path, monkeypatch):
    """No test writes into the real record of runs."""
    monkeypatch.setattr(upkeep, "LOGS", tmp_path / "runs")


@pytest.fixture(scope="module")
def projects_importable():
    """The projects' own packages, each from where it lives."""
    before = list(sys.path)
    sys.path += [str(p.path / path) for p in PROJECTS for path in p.python_paths]
    yield
    sys.path[:] = before
