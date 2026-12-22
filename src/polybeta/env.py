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
# (france reads no variables: its keys go in projects/france/config.yaml). england's
# LLM_API_KEY is for the GLM Coding Plan, like nba's; the other three use Zhipu's
# pay-as-you-go endpoint. Someone with two keys sets the project's own name in .env.
ALIASES: dict[str, dict[str, tuple[str, ...]]] = {
    "POLY_GLM_API_KEY": {
        "nba": ("NBAPOLY_GLM_API_KEY",),
        "england": ("LLM_API_KEY",),
        "spain": ("ZHIPU_API_KEY",),
        "germany": ("ZHIPU_API_KEY",),
        "italy": ("ZHIPU_API_KEY",),
    },
    "POLY_GLM_BASE_URL": {"nba": ("NBAPOLY_GLM_BASE_URL",)},
    "POLY_ANTHROPIC_API_KEY": {"nba": ("NBAPOLY_ANTHROPIC_API_KEY",)},
    "POLY_ODDS_API_KEY": {
        "england": ("ODDS_API_KEY",),
        "spain": ("ODDS_API_KEY",),
        "germany": ("ODDS_API_KEY",),
        "italy": ("ODDS_API_KEY",),
    },
    "POLY_FOOTBALL_DATA_ORG_TOKEN": {
        "england": ("FOOTBALL_DATA_ORG_TOKEN",),
        "spain": ("FOOTBALL_DATA_ORG_KEY",),
        "germany": ("FOOTBALL_DATA_ORG_KEY",),
        "italy": ("FOOTBALL_DATA_ORG_KEY",),
    },
    "POLY_API_FOOTBALL_KEY": {
        "england": ("API_FOOTBALL_KEY",),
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
    defaults: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The environment a project's command runs with.

    ``base`` is the caller's environment, which wins over ``.env``; each unified key
    is then copied to the project's own names where those are unset. ``defaults`` are the
    settings the project's registered runs were made with, used where nothing else is set. Wallet names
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
    for name, value in (defaults or {}).items():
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
