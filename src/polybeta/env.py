"""One ``.env`` for every project.

Each project was written with its own names for the same keys (the Zhipu key is
``NBAPOLY_GLM_API_KEY`` in nba-poly, for example). The root ``.env`` uses one name
per key (``POLY_...``); before a project's command runs, each of them is also set
under that project's own name, unless that name is already set.

Wallet keys for real orders are never passed on: see ``safety.py``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping, MutableMapping

# unified name -> {project key -> that project's own names}
ALIASES: dict[str, dict[str, tuple[str, ...]]] = {
    "POLY_GLM_API_KEY": {"nba": ("NBAPOLY_GLM_API_KEY",)},
    "POLY_GLM_BASE_URL": {"nba": ("NBAPOLY_GLM_BASE_URL",)},
    "POLY_ANTHROPIC_API_KEY": {"nba": ("NBAPOLY_ANTHROPIC_API_KEY",)},
    "POLY_ODDS_API_KEY": {},
    "POLY_FOOTBALL_DATA_ORG_TOKEN": {},
    "POLY_API_FOOTBALL_KEY": {},
}

# Names that only a real-money order would need. They stay out of every project's
# environment unless POLY_ALLOW_LIVE=1 (and poly-beta itself never sets them).
WALLET_NAMES: tuple[str, ...] = (
    "POLY_PRIVATE_KEY",
    "POLY_FUNDER_ADDRESS",
    "POLY_CLOB_API_KEY",
    "POLY_CLOB_SECRET",
    "POLY_CLOB_PASSPHRASE",
)


def read_env_file(path: Path) -> dict[str, str]:
    """``KEY=VALUE`` lines; blank lines and ``#`` comments are skipped, and one pair of
    surrounding quotes is taken off a value. A missing file reads as empty."""
    values: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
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
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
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
    are dropped unless ``allow_live``.
    """
    env: MutableMapping[str, str] = dict(file_values)
    env.update(base)
    for unified, per_project in ALIASES.items():
        value = env.get(unified)
        if not value:
            continue
        for name in per_project.get(project_key, ()):
            if not env.get(name):
                env[name] = value
    if not allow_live:
        for name in WALLET_NAMES:
            env.pop(name, None)
    return dict(env)


def configured(names: Mapping[str, str]) -> list[str]:
    """Which unified keys have a value (names only, never values)."""
    return [name for name in ALIASES if names.get(name)]


def environ() -> dict[str, str]:
    return dict(os.environ)
