"""名称规范化与模糊匹配（球队、球员）。跨数据源名称差异很大，统一走这里。"""
from __future__ import annotations

import difflib
import re
import unicodedata

_TEAM_STOPWORDS = {
    "fc", "sv", "tsg", "vfb", "vfl", "bv", "sc", "spvgg", "sg", "ssv", "tsv", "fsv", "bsc", "dsc",
    "rb", "rasenballsport", "borussia", "eintracht", "ein", "fortuna", "arminia", "dynamo", "holstein",
    "preussen", "werder", "union", "jahn", "bayer", "energie", "ev", "e", "v", "club", "the",
}
_TEAM_ALIASES = {
    "bayernmunich": "bayernmunchen",
    "munich": "bayernmunchen",
    "bayern": "bayernmunchen",
    "cologne": "koln",
    "herthaberlin": "hertha",
    "mgladbach": "monchengladbach",
    "gladbach": "monchengladbach",
    "nuremberg": "nurnberg",
    "hanover": "hannover",
    "hamburger": "hamburg",
    "karlsruher": "karlsruhe",
    "erzgebirgeau": "au",
    "greutherfurth": "furth",
    "spvggfurth": "furth",
}


def strip_accents(s: str) -> str:
    s = s.replace("ß", "ss")
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def _loosen(s: str) -> str:
    """把 ae/oe/ue 拼法与 ä/ö/ü 去音标后的拼法统一（Koeln == Köln == Koln）。"""
    return s.replace("ae", "a").replace("oe", "o").replace("ue", "u")


def team_key(name: str) -> str:
    """球队名 → 规范 key。例：'BV Borussia 09 Dortmund' → 'dortmund'，'M'gladbach' → 'monchengladbach'。"""
    s = strip_accents(name).lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    tokens = [t for t in s.split() if t and not t.isdigit() and t not in _TEAM_STOPWORDS]
    key = _loosen("".join(tokens)) or _loosen("".join(s.split()))
    return _TEAM_ALIASES.get(key, key)


def person_key(name: str) -> str:
    s = _loosen(strip_accents(name).lower())
    s = re.sub(r"[^a-z ]+", " ", s)
    return " ".join(s.split())


def best_match(name: str, candidates: list[str], key=team_key, cutoff: float = 0.85) -> str | None:
    """在 candidates 中找与 name 对应的那个（先比规范 key，再做模糊匹配）。"""
    if not candidates:
        return None
    k = key(name)
    keyed = {key(c): c for c in candidates}
    if k in keyed:
        return keyed[k]
    # 球员：姓氏/全名子集、或「名字缩写 + 姓」匹配，例如 'Kane'、'H. Kane' ↔ 'Harry Kane'
    if key is person_key:
        hits = [c for ck, c in keyed.items() if _person_compatible(k.split(), ck.split())]
        if len(hits) == 1:
            return hits[0]
    m = difflib.get_close_matches(k, list(keyed), n=1, cutoff=cutoff)
    return keyed[m[0]] if m else None


def _person_compatible(a: list[str], b: list[str]) -> bool:
    """a 与 b 是否可能是同一人：姓（最后一个词）必须对上，其余词可以是首字母缩写。"""
    if not a or not b:
        return False
    if set(a) <= set(b) or set(b) <= set(a):
        return True
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    # 短姓氏只认完全相同：Smit ≠ Smith（差一个字母就是另一个人）；长姓氏允许拼写差异
    if min(len(short[-1]), len(long_[-1])) <= 5:
        if short[-1] != long_[-1]:
            return False
    elif difflib.SequenceMatcher(None, short[-1], long_[-1]).ratio() < 0.88:
        return False
    for t in short[:-1]:
        if len(t) == 1:
            if not any(x.startswith(t) for x in long_[:-1]):
                return False
        elif not any(difflib.SequenceMatcher(None, t, x).ratio() >= 0.85 for x in long_[:-1]):
            return False
    return True


def fuzzy_contains(needle: str, haystack: str, threshold: float = 0.85) -> bool:
    """证据句是否出现在原文中（容忍少量改写/空白/标点差异）。"""
    n = " ".join(person_key(needle).split())
    h = " ".join(person_key(haystack).split())
    if not n:
        return False
    if n in h:
        return True
    words = h.split()
    width = len(n.split())
    best = 0.0
    for i in range(max(1, len(words) - width + 1)):
        window = " ".join(words[i : i + width])
        best = max(best, difflib.SequenceMatcher(None, n, window).ratio())
        if best >= threshold:
            return True
    return False
