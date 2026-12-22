"""跨数据源球队名对齐。

不同来源写法差异很大：football-data 写 'Inter'，The Odds API 写 'Inter Milan'，
Polymarket 写 'FC Internazionale Milano'、'US Sassuolo Calcio'、'Hellas Verona FC'。
做法：先查别名表，再去掉 AC/US/FC/Calcio/年份等前后缀得到统一的“球队键”，键相同即同一支球队；
最后才做模糊匹配；匹配不上返回 None，绝不硬猜。
"""
from __future__ import annotations

import difflib
from collections.abc import Iterable

from ..news.entity import club_key, normalize

# 别名 → 统一写法（football-data.co.uk 的写法）。遇到新写法直接往这里加。
ALIASES = {
    "inter milan": "Inter",
    "internazionale": "Inter",
    "internazionale milano": "Inter",
    "fc internazionale": "Inter",
    "fc internazionale milano": "Inter",
    "ac milan": "Milan",
    "hellas verona": "Verona",
    "verona": "Verona",
    "spal 2013": "Spal",
    "feralpisalo": "FeralpiSalo",
    "feralpi salo": "FeralpiSalo",
    "suedtirol": "Sudtirol",
    "entella": "Virtus Entella",
    "l r vicenza": "Vicenza",      # Polymarket 写 'L.R. Vicenza'（Lanerossi）
    "lr vicenza": "Vicenza",
    "lanerossi vicenza": "Vicenza",
}


def team_key(name: str, aliases: dict[str, str] | None = None) -> str:
    al = aliases if aliases is not None else _ALIASES_N
    n, k = normalize(name), club_key(name)
    target = al.get(n) or al.get(k)
    return club_key(target) if target else k


_ALIASES_N = {normalize(k): v for k, v in ALIASES.items()}


class TeamMapper:
    def __init__(self, canonical: Iterable[str], aliases: dict[str, str] | None = None, cutoff: float = 0.86) -> None:
        self.aliases = {normalize(k): v for k, v in (aliases or ALIASES).items()}
        self.canonical = sorted(set(canonical))
        self.keys: dict[str, str] = {}
        for c in self.canonical:
            self.keys.setdefault(team_key(c, self.aliases), c)
        self.cutoff = cutoff
        self.misses: set[str] = set()

    def map(self, name: str) -> str | None:
        if not name:
            return None
        if name in self.canonical:
            return name
        k = team_key(name, self.aliases)
        if k in self.keys:
            return self.keys[k]
        close = difflib.get_close_matches(k, list(self.keys), n=1, cutoff=self.cutoff)
        if close:
            return self.keys[close[0]]
        self.misses.add(name)
        return None
