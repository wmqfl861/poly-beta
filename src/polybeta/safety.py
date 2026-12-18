"""No real orders through ``poly`` unless the operator says so on purpose.

Every project in poly-beta records paper trades only, and most have their own gates
before any real order (England's live gate, Spain's ``polymarket.live.enabled``,
and so on). ``poly`` adds one more, the same for all of them: a command that asks
for real trading is refused unless ``POLY_ALLOW_LIVE=1`` is set in the environment
(not in ``.env``, so that it cannot be left on by accident), and without it the
wallet keys are not passed to the project at all (``env.py``).
"""

from __future__ import annotations

from typing import Mapping, Sequence

# Words that mean "trade for real" in the projects' own command lines.
COMMON_LIVE_WORDS: tuple[str, ...] = ("--live", "--real", "--real-money")
COMMON_LIVE_PAIRS: tuple[tuple[str, str], ...] = (("--mode", "live"),)


def allow_live(environ: Mapping[str, str]) -> bool:
    return environ.get("POLY_ALLOW_LIVE", "").strip() == "1"


def live_request(argv: Sequence[str], extra_words: Sequence[str] = ()) -> str | None:
    """The argument that asks for real trading, or None."""
    words = set(COMMON_LIVE_WORDS) | set(extra_words)
    args = list(argv)
    for i, arg in enumerate(args):
        if arg in words:
            return arg
        name, sep, value = arg.partition("=")
        if sep and (name, value.lower()) in COMMON_LIVE_PAIRS:
            return arg
        if (arg, args[i + 1].lower() if i + 1 < len(args) else "") in COMMON_LIVE_PAIRS:
            return f"{arg} {args[i + 1]}"
    return None
