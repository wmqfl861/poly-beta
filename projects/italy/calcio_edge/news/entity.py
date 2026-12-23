"""球员 / 球队名对齐：去重音、别名表、模糊匹配（标准库 difflib）。"""
from __future__ import annotations

import difflib
import re
import unicodedata

_CLUB_TOKENS = {
    "ac", "as", "us", "ss", "ssc", "fc", "acf", "uc", "sc", "calcio", "cfc", "bc", "hellas", "delfino", "virtus",
}


def normalize(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_YEAR = re.compile(r"(18|19|20)\d\d")


def club_key(name: str) -> str:
    """'US Sassuolo Calcio' → 'sassuolo'，'Hellas Verona FC' → 'verona'，'Carrarese Calcio 1908' → 'carrarese'
    （成立年份一律去掉，不逐个列举）。"""
    toks = [t for t in normalize(name).split() if t not in _CLUB_TOKENS and not _YEAR.fullmatch(t)]
    return " ".join(toks) or normalize(name)


def resolve(name: str, candidates: dict[str, str], aliases: dict[str, str] | None = None, cutoff: float = 0.82) -> str | None:
    """把文章里的名字映射到 ID。candidates：{显示名: id}；aliases：{别名: id}。

    依次尝试：别名精确 → 全名精确 → 姓氏唯一匹配 → 模糊匹配。
    """
    key = normalize(name)
    if aliases:
        amap = {normalize(k): v for k, v in aliases.items()}
        if key in amap:
            return amap[key]
    full = {normalize(k): v for k, v in candidates.items()}
    if key in full:
        return full[key]
    surname_hits = [v for k, v in full.items() if k.split()[-1] == key.split()[-1]] if key else []
    if len(set(surname_hits)) == 1:
        return surname_hits[0]
    close = difflib.get_close_matches(key, list(full), n=1, cutoff=cutoff)
    return full[close[0]] if close else None
