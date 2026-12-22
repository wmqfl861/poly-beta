"""球队名统一：以 football-data.co.uk 的写法为标准名，把 API-Football、Polymarket、
The Odds API 和法语新闻里的叫法映射过来。

2026-27 赛季（football-data.co.uk 当季文件核实）：
  法甲 F1：Angers, Auxerre, Brest, Le Havre, Le Mans, Lens, Lille, Lorient, Lyon, Marseille, Monaco,
           Nice, Paris FC, Paris SG, Rennes, Strasbourg, Toulouse, Troyes
  法乙 F2：Annecy, Boulogne, Clermont, Dijon, Dunkerque, Grenoble, Guingamp, Laval, Metz, Montpellier,
           Nancy, Nantes, Pau FC, Red Star, Reims, Rodez, Sochaux, St Etienne
升降级后在 ALIASES 里补充即可；匹配不到的名字会原样返回 None 并记录日志。
"""
from __future__ import annotations

import difflib
import logging
import re
import unicodedata

log = logging.getLogger(__name__)

ALIASES: dict[str, list[str]] = {
    # ---- 法甲 2026-27 ----
    "Paris SG": ["paris saint-germain", "paris saint germain", "paris saint-germain fc", "psg", "paris sg", "le psg"],
    "Paris FC": ["paris fc", "pfc"],
    # 只在历史法乙出现过、别处没有别名的球队（FBref 的写法）
    "Tours": ["tours", "tours fc"],
    "Beziers": ["beziers", "as beziers", "beziers as"],
    "Chambly": ["chambly", "chambly oise", "fc chambly oise", "fc chambly"],
    "Marseille": ["olympique de marseille", "olympique marseille", "om", "l om", "phoceens", "marseille"],
    "Lyon": ["olympique lyonnais", "ol", "l ol", "lyon", "gones"],
    "Monaco": ["as monaco", "as monaco fc", "asm", "monaco", "monegasques"],
    "Lille": ["lille osc", "losc", "lille", "losc lille", "dogues"],
    "Lens": ["rc lens", "racing club de lens", "lens", "sang et or", "lensois"],
    "Rennes": ["stade rennais", "stade rennais fc", "stade rennais fc 1901", "rennes", "srfc", "rennais"],
    "Nice": ["ogc nice", "nice", "aiglons", "le gym"],
    "Strasbourg": ["rc strasbourg", "rc strasbourg alsace", "racing club de strasbourg", "rcsa", "strasbourg"],
    "Toulouse": ["toulouse fc", "tfc", "toulouse", "violets", "temeraires"],
    "Brest": ["stade brestois", "stade brestois 29", "brest", "sb29", "brestois"],
    "Auxerre": ["aj auxerre", "aja", "auxerre", "auxerrois"],
    "Angers": ["angers sco", "sco angers", "angers", "sco"],
    "Le Havre": ["le havre ac", "havre ac", "hac", "le havre", "havrais"],
    "Lorient": ["fc lorient", "lorient", "merlus"],
    "Le Mans": ["le mans fc", "le mans", "manceaux"],
    "Troyes": ["es troyes ac", "estac", "estac troyes", "troyes", "troyens"],
    # ---- 法乙 2026-27 ----
    "St Etienne": ["as saint-etienne", "as saint etienne", "saint-etienne", "saint etienne", "st etienne", "asse",
                   "verts", "stephanois"],
    "Nantes": ["fc nantes", "nantes", "canaris", "fcn"],
    "Metz": ["fc metz", "metz", "grenats"],
    "Reims": ["stade de reims", "reims", "remois"],
    "Montpellier": ["montpellier hsc", "montpellier", "mhsc", "pailladins"],
    "Clermont": ["clermont foot", "clermont foot 63", "clermont"],
    "Guingamp": ["en avant guingamp", "ea guingamp", "eag", "guingamp"],
    "Pau FC": ["pau fc", "pau"],
    "Laval": ["stade lavallois", "stade lavallois mayenne fc", "stade lavallois mfc", "stade laval", "laval"],
    "Annecy": ["fc annecy", "annecy"],
    "Dijon": ["dijon fco", "dijon football cote d or", "dijon"],
    "Dunkerque": ["usl dunkerque", "dunkerque"],
    "Grenoble": ["grenoble foot 38", "grenoble", "gf38"],
    "Boulogne": ["us boulogne", "us boulogne cote d opale", "boulogne", "usbco"],
    "Nancy": ["as nancy-lorraine", "as nancy lorraine", "asnl", "nancy"],
    "Red Star": ["red star fc", "red star", "red star 93", "red star fc 93"],
    "Rodez": ["rodez af", "rodez aveyron football", "rodez aveyron", "rodez"],
    "Sochaux": ["fc sochaux-montbeliard", "fc sochaux montbeliard", "sochaux"],
    # ---- 近年出现过的球队（回测用） ----
    "Bastia": ["sc bastia", "bastia"],
    "Ajaccio": ["ac ajaccio", "aca", "ajaccio"],
    "Ajaccio GFCO": ["gfc ajaccio", "gazelec ajaccio", "gazelec football club ajaccio"],
    "Evian Thonon Gaillard": ["thonon evian grand geneve fc", "evian thonon gaillard", "evian tg", "etg"],
    "Amiens": ["amiens sc", "amiens", "sc amiens"],
    "Caen": ["sm caen", "stade malherbe caen", "caen"],
    "Bordeaux": ["girondins de bordeaux", "fc girondins de bordeaux", "bordeaux"],
    "Quevilly Rouen": ["us quevilly-rouen", "us quevilly rouen", "qrm", "quevilly rouen"],
    "Valenciennes": ["valenciennes fc", "valenciennes"],
    "Niort": ["chamois niortais", "niort", "chamois niortais fc"],
    "Nimes": ["nimes olympique", "nimes"],
    "Chateauroux": ["la berrichonne de chateauroux", "chateauroux"],
    "Concarneau": ["us concarneau", "concarneau"],
    "Martigues": ["fc martigues", "martigues"],
    "Orleans": ["us orleans", "orleans"],
}

_ALIAS_INDEX: dict[str, str] = {}


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _build_index():
    _ALIAS_INDEX.clear()
    for canon, aliases in ALIASES.items():
        _ALIAS_INDEX[normalize_text(canon)] = canon
        for a in aliases:
            _ALIAS_INDEX[normalize_text(a)] = canon


_build_index()


def register_alias(canonical: str, *aliases: str) -> None:
    ALIASES.setdefault(canonical, [])
    ALIASES[canonical].extend(aliases)
    _build_index()


def canonical_team(name: str, cutoff: float = 0.86, strict: bool = False) -> str | None:
    """把任意来源的球队名映射为标准名；找不到返回 None。

    strict=True：只做别名表的精确查找（不去前后缀、不模糊匹配）。欧战、杯赛里有大量外国与业余球队，宽松匹配会把
    Rangers 认成 Angers（相似度 0.92）、CA Bastia 认成 Bastia，污染修正层的赛程密度特征（审计 P1-11）。"""
    key = normalize_text(name)
    if not key:
        return None
    if key in _ALIAS_INDEX:
        return _ALIAS_INDEX[key]
    if strict:
        return None
    # 去掉常见前后缀再试
    stripped = re.sub(r"\b(fc|sc|ac|as|us|ogc|rc|aj|es|sco|osc|hsc|af|fco|football club|olympique)\b", " ", key)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    if stripped in _ALIAS_INDEX:
        return _ALIAS_INDEX[stripped]
    match = difflib.get_close_matches(key, list(_ALIAS_INDEX), n=1, cutoff=cutoff)
    if match:
        return _ALIAS_INDEX[match[0]]
    log.debug("unmatched team name: %s", name)
    return None


# 新闻里检测球队：两字母简称只认大写原文（OM、OL），避免误伤普通单词
_SHORT_UPPER = {"OM": "Marseille", "OL": "Lyon", "PSG": "Paris SG", "ASSE": "St Etienne", "LOSC": "Lille",
                "OGC": "Nice", "RCSA": "Strasbourg", "TFC": "Toulouse", "HAC": "Le Havre", "AJA": "Auxerre",
                "SCO": "Angers", "ESTAC": "Troyes", "FCN": "Nantes", "SRFC": "Rennes", "MHSC": "Montpellier",
                "EAG": "Guingamp", "ASNL": "Nancy", "PFC": "Paris FC"}
_AMBIGUOUS = {"nice", "lens", "pau", "red star", "ol", "om", "sco", "fcn", "pfc", "aca", "eag", "raf", "verts",
              "violets", "le gym", "sang et or"}


def find_teams_in_text(text: str, restrict_to: set | None = None) -> set[str]:
    """在新闻文本里找出提到的球队（标准名）。"""
    found: set[str] = set()
    raw = str(text or "")
    for tok, canon in _SHORT_UPPER.items():
        if re.search(rf"(?<![A-Za-z]){tok}(?![A-Za-z])", raw):
            found.add(canon)
    norm = f" {normalize_text(raw)} "
    for alias, canon in _ALIAS_INDEX.items():
        if len(alias) < 4 or alias in _AMBIGUOUS:
            continue
        if f" {alias} " in norm:
            found.add(canon)
    # 含歧义的城市名（Nice / Lens / Pau）只在前面带俱乐部前缀时才算
    for pat, canon in ((r"\bogc nice\b", "Nice"), (r"\brc lens\b", "Lens"), (r"\bpau fc\b", "Pau FC"),
                       (r"\bred star fc\b", "Red Star")):
        if re.search(pat, norm):
            found.add(canon)
    if restrict_to is not None:
        found &= set(restrict_to)
    return found
