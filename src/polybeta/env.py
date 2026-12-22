"""One ``.env`` for every project.

Each project was written with its own names for the same keys (the Zhipu key is
``NBAPOLY_GLM_API_KEY`` in nba-poly, for example). The root ``.env`` uses one name
per key (``POLY_...``); before a project's command runs, each of them is also set
under that project's own name, unless that name is already set.

Wallet keys for real orders are never passed on: see ``safety.py``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Mapping

from .safety import WALLET_NAMES, blank_wallet

__all__ = [
    "ALIASES",
    "WALLET_NAMES",
    "configured",
    "environ",
    "project_environment",
    "read_env_file",
]

# unified name -> {project key -> that project's own names}
# (england's and france's own names are filled in when their code arrives; france also
# reads its keys from projects/france/config.yaml).
ALIASES: dict[str, dict[str, tuple[str, ...]]] = {
    "POLY_GLM_API_KEY": {
        "nba": ("NBAPOLY_GLM_API_KEY",),
        "spain": ("ZHIPU_API_KEY",),
        "germany": ("ZHIPU_API_KEY",),
        "italy": ("ZHIPU_API_KEY",),
    },
    "POLY_GLM_BASE_URL": {"nba": ("NBAPOLY_GLM_BASE_URL",)},
    "POLY_ANTHROPIC_API_KEY": {"nba": ("NBAPOLY_ANTHROPIC_API_KEY",)},
    "POLY_ODDS_API_KEY": {
        "spain": ("ODDS_API_KEY",),
        "germany": ("ODDS_API_KEY",),
        "italy": ("ODDS_API_KEY",),
    },
    "POLY_FOOTBALL_DATA_ORG_TOKEN": {
        "germany": ("FOOTBALL_DATA_ORG_KEY",),
        "italy": ("FOOTBALL_DATA_ORG_KEY",),
    },
    "POLY_API_FOOTBALL_KEY": {
        "spain": ("APIFOOTBALL_KEY",),
        "germany": ("API_FOOTBALL_KEY",),
        "italy": ("API_FOOTBALL_KEY",),
    },
}


def read_env_file(path: Path) -> dict[str, str]:
    """``KEY=VALUE`` lines; blank lines and ``#`` comments are skipped (also after an
    unquoted value), and one pair of surrounding quotes is taken off. A byte order mark,
    which Windows Notepad writes, is ignored. A missing file reads as empty."""
    values: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return values
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, sep, value = line.partition("=")
        if not sep:
            continue
        key, value = key.strip(), value.strip()
        if value[:1] in ("'", '"') and value.find(value[0], 1) > 0:
            value = value[1 : value.index(value[0], 1)]
        else:
            value = re.split(r"(?:^|\s)#", value, maxsplit=1)[0].rstrip()
        if key:
            values[key] = value
    return values


def project_environment(
    project_key: str,
    base: Mapping[str, str],
    file_values: Mapping[str, str],
    *,
    allow_live: bool,
) -> dict[str, str]:
    """The environment a project's command runs with.

    ``base`` is the caller's environment, which wins over ``.env``; each unified key
    is then copied to the project's own names where those are unset. Wallet names
    are emptied unless ``allow_live``.
    """
    env = dict(file_values)
    env.update(base)
    for unified, per_project in ALIASES.items():
        value = env.get(unified)
        if not value:
            continue
        for name in per_project.get(project_key, ()):
            if not env.get(name):
                env[name] = value
    if not allow_live:
        blank_wallet(env)
    return env


def configured(names: Mapping[str, str]) -> list[str]:
    """Which unified keys have a value (names only, never values)."""
    return [name for name in ALIASES if names.get(name)]


def environ() -> dict[str, str]:
    return dict(os.environ)
