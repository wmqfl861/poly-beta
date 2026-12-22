"""球队名称统一：各数据源的叫法 → 一个规范名。

football-data.co.uk 用 "Ath Madrid"，Understat 用 "Atletico Madrid"，
Polymarket 用 "Club Atlético de Madrid"……全部映射到同一个规范名。
匹配不上的名字会记录下来，可以在 team_aliases.yaml 里补别名。
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import yaml

from .util.text import best_match, norm

log = logging.getLogger(__name__)

# 第 7.1 条（/home/claude/audit/decisions_20261215.md）：football-data 的简写里有三个是普通西语词——“director deportivo”
# “Mundo Deportivo”“Estadio Deportivo”“el técnico español”“sociedad”。新闻标题和摘要里（find_in_text(prose=True)）
# 不按单词认它们；canon()（各数据源的队名映射）和 Polymarket 盘口标题的判断（prose=False）照旧要用。
PROSE_GENERIC_ALIASES = frozenset({"deportivo", "espanol", "sociedad"})
# 新闻里单独的 “Deportivo” 只在这两种写法下算拉科鲁尼亚：前面是 el / del / al，或者在开头（“Deportivo - Real Madrid”）；
# 后面跟着的是别的 “Deportivo X”（阿拉维斯的全名、拉科鲁尼亚自己的 B 队 Fabril 和女足 Abanca、拉美的同名球队）时不算。
_DEPOR_NOT = ("alaves|fabril|abanca|aragon|cali|toluca|saprissa|tachira|riestra|espanol|quito|cuenca|pasto|"
              "maldonado|moron|armenio|lara|municipal|pereira|binacional|garcilaso|independiente|mixco|merlo|la guaira")
_DEPOR_PROSE = re.compile(r"(?:^ | (?:el|del|al) )deportivo (?!(?:" + _DEPOR_NOT + r") )")

# 规范名: [别名...]（大小写、重音、标点不敏感）
BUILTIN: dict[str, list[str]] = {
    # ---- 2026/27 西甲 ----
    "Real Madrid": ["Real Madrid", "Real Madrid CF", "R Madrid", "Real Madrid C.F."],
    "Barcelona": ["Barcelona", "FC Barcelona", "Barca", "Barça", "F.C. Barcelona"],
    "Atletico Madrid": ["Ath Madrid", "Atletico Madrid", "Atlético Madrid", "Atletico de Madrid",
                        "Atlético de Madrid", "Club Atlético de Madrid", "Atl Madrid", "Atl. Madrid", "Atleti"],
    "Athletic Club": ["Ath Bilbao", "Athletic Club", "Athletic Bilbao", "Athletic Club de Bilbao", "Athletic"],
    "Real Sociedad": ["Sociedad", "Real Sociedad", "Real Sociedad de Fútbol", "R Sociedad", "Real Sociedad de Futbol"],
    "Real Betis": ["Betis", "Real Betis", "Real Betis Balompié", "Real Betis Balompie"],
    "Villarreal": ["Villarreal", "Villarreal CF"],
    "Sevilla": ["Sevilla", "Sevilla FC"],
    "Valencia": ["Valencia", "Valencia CF"],
    "Celta Vigo": ["Celta", "Celta Vigo", "Celta de Vigo", "RC Celta", "RC Celta de Vigo", "Real Club Celta de Vigo"],
    "Osasuna": ["Osasuna", "CA Osasuna", "Club Atlético Osasuna"],
    "Getafe": ["Getafe", "Getafe CF"],
    "Rayo Vallecano": ["Vallecano", "Rayo Vallecano", "Rayo Vallecano de Madrid", "Rayo"],
    "Espanyol": ["Espanol", "Espanyol", "RCD Espanyol", "RCD Espanyol de Barcelona"],
    "Alaves": ["Alaves", "Alavés", "Deportivo Alavés", "Deportivo Alaves"],
    "Elche": ["Elche", "Elche CF"],
    "Levante": ["Levante", "Levante UD"],
    "Racing Santander": ["Santander", "Racing Santander", "Racing de Santander", "Real Racing Club",
                         "Real Racing Club de Santander", "R Racing Club", "Racing"],
    "Deportivo La Coruna": ["La Coruna", "Deportivo La Coruña", "Deportivo La Coruna", "Deportivo",
                            "RC Deportivo", "RC Deportivo de La Coruña", "Deportivo de La Coruña",
                            "Real Club Deportivo de La Coruña", "Dep La Coruna", "Depor"],
    "Malaga": ["Malaga", "Málaga", "Málaga CF", "Malaga CF"],
    # ---- 2026/27 西乙 ----
    "Mallorca": ["Mallorca", "RCD Mallorca", "Real Mallorca"],
    "Girona": ["Girona", "Girona FC"],
    "Oviedo": ["Oviedo", "Real Oviedo"],
    "Las Palmas": ["Las Palmas", "UD Las Palmas"],
    "Leganes": ["Leganes", "Leganés", "CD Leganés", "CD Leganes"],
    "Valladolid": ["Valladolid", "Real Valladolid", "Real Valladolid CF"],
    "Cadiz": ["Cadiz", "Cádiz", "Cádiz CF", "Cadiz CF"],
    "Granada": ["Granada", "Granada CF"],
    "Almeria": ["Almeria", "Almería", "UD Almería", "UD Almeria"],
    "Eibar": ["Eibar", "SD Eibar"],
    "Sporting Gijon": ["Sp Gijon", "Sporting Gijon", "Sporting Gijón", "Real Sporting", "Real Sporting de Gijón",
                       "Sporting de Gijón", "Sporting"],
    "Albacete": ["Albacete", "Albacete Balompié", "Albacete BP"],
    "Burgos": ["Burgos", "Burgos CF"],
    "Andorra": ["Andorra", "FC Andorra"],
    "Castellon": ["Castellon", "Castellón", "CD Castellón", "CD Castellon"],
    "Cordoba": ["Cordoba", "Córdoba", "Córdoba CF", "Cordoba CF"],
    "Ceuta": ["Ceuta", "AD Ceuta", "AD Ceuta FC"],
    "Real Sociedad B": ["Sociedad B", "Real Sociedad B", "R Sociedad B", "Real Sociedad II", "Sanse"],
    "Tenerife": ["Tenerife", "CD Tenerife"],
    "Eldense": ["Eldense", "CD Eldense"],
    "Sabadell": ["Sabadell", "CE Sabadell"],
    "Celta B": ["Celta B", "Celta Fortuna", "RC Celta Fortuna", "Celta de Vigo B"],
    # ---- 近几季出现过的球队（历史数据用）----
    "Huesca": ["Huesca", "SD Huesca"],
    "Zaragoza": ["Zaragoza", "Real Zaragoza"],
    "Mirandes": ["Mirandes", "Mirandés", "CD Mirandés"],
    "Cultural Leonesa": ["Leonesa", "Cultural Leonesa", "Cultural y Deportiva Leonesa", "Cultural"],
    "Cartagena": ["Cartagena", "FC Cartagena"],
    "Racing Ferrol": ["Ferrol", "Racing Ferrol", "Racing Club Ferrol", "Racing de Ferrol"],
    "Villarreal B": ["Villarreal B", "Villarreal CF B"],
    "Amorebieta": ["Amorebieta", "SD Amorebieta"],
    "Alcorcon": ["Alcorcon", "Alcorcón", "AD Alcorcón"],
    "Lugo": ["Lugo", "CD Lugo"],
    "Ibiza": ["Ibiza", "UD Ibiza"],
    "Ponferradina": ["Ponferradina", "SD Ponferradina"],
    "Fuenlabrada": ["Fuenlabrada", "CF Fuenlabrada"],
    "Logrones": ["Logrones", "UD Logroñés", "Logroñés"],
    "Numancia": ["Numancia", "CD Numancia"],
    "Extremadura": ["Extremadura", "Extremadura UD"],
    "Gimnastic": ["Gimnastic", "Gimnàstic", "Gimnàstic de Tarragona", "Nastic"],
    "Reus": ["Reus", "Reus Deportiu", "CF Reus Deportiu"],
    "Rayo Majadahonda": ["Rayo Majadahonda", "Majadahonda"],
    "Badajoz": ["Badajoz", "CD Badajoz"],
    "Barcelona B": ["Barcelona B", "Barça Atlètic", "Barca Atletic"],
    "Sevilla B": ["Sevilla B", "Sevilla Atlético"],
}

# P3-6：面向用户的报告和命令行输出用中文队名（数据库里的 label、match_key 仍是上面的英文规范名）
ZH: dict[str, str] = {
    "Real Madrid": "皇家马德里", "Barcelona": "巴塞罗那", "Atletico Madrid": "马德里竞技", "Athletic Club": "毕尔巴鄂竞技",
    "Real Sociedad": "皇家社会", "Real Betis": "皇家贝蒂斯", "Villarreal": "比利亚雷亚尔", "Sevilla": "塞维利亚",
    "Valencia": "瓦伦西亚", "Celta Vigo": "塞尔塔", "Osasuna": "奥萨苏纳", "Getafe": "赫塔费",
    "Rayo Vallecano": "巴列卡诺", "Espanyol": "西班牙人", "Alaves": "阿拉维斯", "Elche": "埃尔切", "Levante": "莱万特",
    "Racing Santander": "桑坦德竞技", "Deportivo La Coruna": "拉科鲁尼亚", "Malaga": "马拉加",
    "Mallorca": "马洛卡", "Girona": "赫罗纳", "Oviedo": "奥维耶多", "Las Palmas": "拉斯帕尔马斯", "Leganes": "莱加内斯",
    "Valladolid": "巴拉多利德", "Cadiz": "加的斯", "Granada": "格拉纳达", "Almeria": "阿尔梅里亚", "Eibar": "埃瓦尔",
    "Sporting Gijon": "希洪竞技", "Albacete": "阿尔巴塞特", "Burgos": "布尔戈斯", "Andorra": "安道尔",
    "Castellon": "卡斯特利翁", "Cordoba": "科尔多瓦", "Ceuta": "休达", "Real Sociedad B": "皇家社会B队",
    "Tenerife": "特内里费", "Eldense": "埃尔登塞", "Sabadell": "萨瓦德尔", "Celta B": "塞尔塔B队",
    "Huesca": "韦斯卡", "Zaragoza": "萨拉戈萨", "Mirandes": "米兰德斯", "Cultural Leonesa": "莱昂文化",
    "Cartagena": "卡塔赫纳", "Racing Ferrol": "费罗尔竞技", "Villarreal B": "比利亚雷亚尔B队", "Amorebieta": "阿莫雷比埃塔",
    "Alcorcon": "阿尔科孔", "Lugo": "卢戈", "Ibiza": "伊维萨", "Ponferradina": "蓬费拉迪纳", "Fuenlabrada": "富恩拉夫拉达",
    "Logrones": "洛格罗尼奥", "Numancia": "努曼西亚", "Extremadura": "埃斯特雷马杜拉", "Gimnastic": "塔拉戈纳体操",
    "Reus": "雷乌斯", "Rayo Majadahonda": "马哈达洪达", "Badajoz": "巴达霍斯", "Barcelona B": "巴塞罗那B队",
    "Sevilla B": "塞维利亚B队",
}
_ZH_WARNED: set[str] = set()


def zh(name: str | None) -> str:
    """规范名 → 中文队名；没有的返回原名并打一次 warning（在 ZH 里补上）。"""
    if not name:
        return ""
    if name in ZH:
        return ZH[name]
    if name not in _ZH_WARNED:
        _ZH_WARNED.add(name)
        log.warning("没有中文队名：%r（在 lpoly/teams.py 的 ZH 里补上）", name)
    return name


_STOP = {"cf", "fc", "ud", "cd", "rcd", "sd", "ad", "rc", "ca", "club", "de", "del", "la", "el",
         "balompie", "futbol", "sad", "c", "f"}


def _key(s: str) -> str:
    return norm(s)


def _loose(s: str) -> str:
    return " ".join(t for t in norm(s).split() if t not in _STOP)


class TeamRegistry:
    def __init__(self, extra_alias_file: str | Path | None = None):
        self.aliases: dict[str, str] = {}      # 规范化别名 -> 规范名
        self.loose: dict[str, str] = {}        # 去停用词形式 -> 规范名
        self.unmatched: set[str] = set()
        for canon, names in BUILTIN.items():
            self.add(canon, names)
        if extra_alias_file and Path(extra_alias_file).exists():
            data = yaml.safe_load(Path(extra_alias_file).read_text(encoding="utf-8")) or {}
            for canon, names in data.items():
                self.add(canon, list(names or []))

    def add(self, canon: str, names: list[str]) -> None:
        for n in [canon, *names]:
            self.aliases[_key(n)] = canon
            lo = _loose(n)
            if lo:
                # 去停用词后冲突（例如 "real"）时不登记，避免误配
                if lo in self.loose and self.loose[lo] != canon:
                    self.loose[lo] = "__ambiguous__"
                else:
                    self.loose.setdefault(lo, canon)

    def canon(self, name: str | None, strict: bool = False, quiet: bool = False) -> str | None:
        if not name:
            return None
        k = _key(name)
        if k in self.aliases:
            return self.aliases[k]
        lo = _loose(name)
        if lo in self.loose and self.loose[lo] != "__ambiguous__":
            return self.loose[lo]
        if not strict:
            cands = [c for c, v in self.loose.items() if v != "__ambiguous__"]
            hit, _ = best_match(lo, cands, min_ratio=0.86, min_margin=0.04)
            if hit:
                return self.loose[hit]
        if name not in self.unmatched and not quiet:
            log.warning("球队名未匹配：%r（可在 team_aliases.yaml 里补别名）", name)
            self.unmatched.add(name)
        return None

    def canon_or_raw(self, name: str, strict: bool = False, quiet: bool = False) -> str:
        return self.canon(name, strict=strict, quiet=quiet) or name

    def _names(self, canon: str) -> frozenset[str]:
        """这支球队可用于在文字里查找的别名（规范化后、不短于 4 个字母）。按别名表大小缓存。"""
        cache = self.__dict__.setdefault("_names_cache", {})
        key = (len(self.aliases), canon)
        if key not in cache:
            names = {a for a, c in self.aliases.items() if c == canon}
            names.add(_key(canon))
            cache[key] = frozenset(n for n in names if len(n) >= 4)
        return cache[key]

    def find_in_text(self, text: str, candidates: list[str], prose: bool = False) -> list[str]:
        """在一段文字里找出现的球队（只在给定的候选规范名里找）。别名按完整词匹配（如 "rayo" "racing" "sporting"），
        短于 4 个字母的不用。

        prose=True（新闻标题、摘要用）：不按单词认 PROSE_GENERIC_ALIASES 里的普通词（第 7.1 条）。拉科鲁尼亚仍认
        “Deportivo de La Coruña”“RC Deportivo”“Dépor”“La Coruña”，以及前面是 el / del / al 或在开头、后面不是
        “Alavés” 等别的球队的 “Deportivo”；西班牙人只认 “Espanyol”；皇家社会认 “Real Sociedad”。
        prose=False（默认，Polymarket 盘口标题等）：和以前完全一样，盘口归属的判断不受影响。"""
        t = f" {norm(text)} "
        hits = []
        for canon in candidates:
            names = self._names(canon)
            if prose:
                names = names - PROSE_GENERIC_ALIASES
            if any(f" {n} " in t for n in names):
                hits.append(canon)
            elif prose and canon == "Deportivo La Coruna" and _DEPOR_PROSE.search(t):
                hits.append(canon)
        return hits
