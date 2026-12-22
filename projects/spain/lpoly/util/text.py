"""文本规范化与模糊匹配工具（不依赖第三方库）。"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

_PUNCT = re.compile(r"[\.\,\'\"\-\_/\(\)\[\]:;!¡?¿&]+")
_WS = re.compile(r"\s+")


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def norm(s: str | None) -> str:
    """小写、去重音、去标点、合并空白。"""
    if not s:
        return ""
    s = strip_accents(str(s)).lower().replace("ç", "c").replace("ñ", "n")
    s = _PUNCT.sub(" ", s)
    return _WS.sub(" ", s).strip()


def ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def best_match(query: str, candidates: list[str], min_ratio: float = 0.86,
               min_margin: float = 0.04) -> tuple[str | None, float]:
    """在已规范化的候选里找最相似的一个；不够像或不够唯一时返回 None。"""
    q = norm(query)
    if not q or not candidates:
        return None, 0.0
    scored = sorted(((ratio(q, c), c) for c in candidates), reverse=True)
    best_r, best_c = scored[0]
    second = scored[1][0] if len(scored) > 1 else 0.0
    if best_r >= min_ratio and best_r - second >= min_margin:
        return best_c, best_r
    return None, best_r


def contains_fuzzy(haystack: str, needle: str, min_ratio: float = 0.85) -> bool:
    """needle 是否（近似）出现在 haystack 中。用于核对大模型给出的原文证据。"""
    h, n = norm(haystack), norm(needle)
    if not n:
        return False
    if n in h:
        return True
    L = len(n)
    if L < 12 or len(h) < L:
        return False
    step = max(1, L // 4)
    best = 0.0
    for i in range(0, len(h) - L + 1, step):
        r = SequenceMatcher(None, h[i:i + L], n).ratio()
        if r > best:
            best = r
            if best >= min_ratio:
                return True
    return False
