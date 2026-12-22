"""No real orders through ``poly`` unless the operator says so on purpose.

Every project in poly-beta records paper trades only, and most have their own gates
before any real order (England's live gate, Spain's ``polymarket.live.enabled``,
and so on). ``poly`` adds one more, the same for all of them:

- a command that asks for real trading is refused unless ``POLY_ALLOW_LIVE=1`` is set
  in the environment (not in ``.env``, so that it cannot be left on by accident);
- without it, every wallet variable, under any project's own name for it, reaches the
  project empty (``WALLET_NAMES`` here, applied in ``env.py`` and by ``poly test``).
"""

from __future__ import annotations

from typing import Mapping, MutableMapping, Sequence

# Words that mean "trade for real" in the projects' own command lines.
COMMON_LIVE_WORDS: tuple[str, ...] = ("--live", "--real", "--real-money")
COMMON_LIVE_PAIRS: tuple[tuple[str, str], ...] = (("--mode", "live"),)

# argparse takes any unambiguous beginning of an option for the whole of it, so
# ``scan --li`` trades for real just like ``scan --live``. The shortest beginning
# refused for each word; ``--re`` is left alone because it also begins --refit etc.
_SHORTEST: dict[str, int] = {"--live": 3, "--real": 5, "--real-money": 5, "--mode": 3}

# Names that only a real-money order needs: poly-beta's own, then each project's.
WALLET_NAMES: tuple[str, ...] = (
    "POLY_PRIVATE_KEY",  # also germany's
    "POLY_FUNDER_ADDRESS",
    "POLY_CLOB_API_KEY",
    "POLY_CLOB_SECRET",
    "POLY_CLOB_PASSPHRASE",
    "POLY_FUNDER",  # germany
    "POLYMARKET_PRIVATE_KEY",  # england, spain, france
    "SIGNER_PRIVATE_KEY",  # england's other name for it
    "POLYMARKET_WALLET_ADDRESS",  # england
    "POLYMARKET_FUNDER",  # spain
    "ENGPOLY_LIVE",  # england's own switch
)


def allow_live(environ: Mapping[str, str]) -> bool:
    return environ.get("POLY_ALLOW_LIVE", "").strip() == "1"


def blank_wallet(env: MutableMapping[str, str]) -> None:
    """Set every wallet name to the empty string.

    Empty, not removed: a project that reads a ``.env`` of its own (python-dotenv and
    the like) leaves a variable that is already set alone, so a key forgotten in
    ``projects/<project>/.env`` does not come back in through that file.
    """
    for name in WALLET_NAMES:
        env[name] = ""


def _means(arg: str, word: str) -> bool:
    """Whether ``arg`` is ``word`` or a beginning of it that argparse would accept."""
    if arg == word:
        return True
    shortest = _SHORTEST.get(word)
    return shortest is not None and len(arg) >= shortest and word.startswith(arg)


def live_request(argv: Sequence[str], extra_words: Sequence[str] = ()) -> str | None:
    """The argument that asks for real trading, or None."""
    words = (*COMMON_LIVE_WORDS, *extra_words)
    args = list(argv)
    for i, arg in enumerate(args):
        name, sep, value = arg.partition("=")
        if any(_means(name, word) for word in words):
            return arg
        following = value if sep else (args[i + 1] if i + 1 < len(args) else "")
        if any(_means(name, opt) and following.lower() == v for opt, v in COMMON_LIVE_PAIRS):
            return arg if sep else f"{arg} {following}"
    return None
