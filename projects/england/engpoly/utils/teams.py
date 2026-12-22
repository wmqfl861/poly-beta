"""球队名称统一。

各数据源写法不同：football-data.co.uk 写 "Man United"，Polymarket 写 "Manchester United FC"，
The Odds API 写 "Manchester United"，FPL 写 "Man Utd"。这里以 football-data.co.uk 的写法为标准名。
匹配不上的名字会记日志；在 config 里加 `team_aliases: {"别名": "标准名"}` 即可补充。
"""
from __future__ import annotations

import difflib
import logging
import re
import unicodedata
from functools import lru_cache

log = logging.getLogger(__name__)

# 标准名 -> 别名列表（标准名本身也会自动加入）
CANONICAL: dict[str, list[str]] = {
    "Arsenal": ["Arsenal FC"],
    "Aston Villa": ["Aston Villa FC", "Villa"],
    "Barnsley": ["Barnsley FC"],
    "Birmingham": ["Birmingham City", "Birmingham City FC"],
    "Blackburn": ["Blackburn Rovers", "Blackburn Rovers FC"],
    "Blackpool": ["Blackpool FC"],
    "Bolton": ["Bolton Wanderers", "Bolton Wanderers FC"],
    "Bournemouth": ["AFC Bournemouth", "Bournemouth AFC"],
    "Bradford": ["Bradford City", "Bradford City AFC"],
    "Brentford": ["Brentford FC"],
    "Brighton": ["Brighton & Hove Albion", "Brighton and Hove Albion", "Brighton & Hove Albion FC", "Brighton Hove"],
    "Bristol City": ["Bristol City FC"],
    "Burnley": ["Burnley FC"],
    "Cardiff": ["Cardiff City", "Cardiff City FC"],
    "Charlton": ["Charlton Athletic", "Charlton Athletic FC"],
    "Chelsea": ["Chelsea FC"],
    "Coventry": ["Coventry City", "Coventry City FC"],
    "Crystal Palace": ["Crystal Palace FC", "Palace"],
    "Derby": ["Derby County", "Derby County FC"],
    "Doncaster": ["Doncaster Rovers", "Doncaster Rovers FC"],
    "Everton": ["Everton FC"],
    "Fulham": ["Fulham FC"],
    "Huddersfield": ["Huddersfield Town", "Huddersfield Town AFC"],
    "Hull": ["Hull City", "Hull City AFC"],
    "Ipswich": ["Ipswich Town", "Ipswich Town FC"],
    "Leeds": ["Leeds United", "Leeds United FC", "Leeds Utd"],
    "Leicester": ["Leicester City", "Leicester City FC"],
    "Leyton Orient": ["Leyton Orient FC", "Orient"],
    "Lincoln": ["Lincoln City", "Lincoln City FC"],
    "Liverpool": ["Liverpool FC"],
    "Luton": ["Luton Town", "Luton Town FC"],
    "Man City": ["Manchester City", "Manchester City FC", "Man. City"],
    "Man United": ["Manchester United", "Manchester United FC", "Man Utd", "Man. United", "Manchester Utd"],
    "Middlesbrough": ["Middlesbrough FC", "Boro"],
    "Millwall": ["Millwall FC"],
    "Newcastle": ["Newcastle United", "Newcastle United FC", "Newcastle Utd"],
    "Norwich": ["Norwich City", "Norwich City FC"],
    "Nott'm Forest": ["Nottingham Forest", "Nottingham Forest FC", "Nottm Forest", "Nott'ham Forest", "Forest"],
    "Oxford": ["Oxford United", "Oxford United FC", "Oxford Utd"],
    "Peterborough": ["Peterborough United", "Peterborough United FC", "Peterboro"],
    "Plymouth": ["Plymouth Argyle", "Plymouth Argyle FC"],
    "Portsmouth": ["Portsmouth FC"],
    "Preston": ["Preston North End", "Preston North End FC", "PNE"],
    "QPR": ["Queens Park Rangers", "Queens Park Rangers FC", "Queen's Park Rangers"],
    "Reading": ["Reading FC"],
    "Rotherham": ["Rotherham United", "Rotherham United FC"],
    "Sheffield United": ["Sheffield United FC", "Sheffield Utd", "Sheff Utd"],
    "Sheffield Weds": ["Sheffield Wednesday", "Sheffield Wednesday FC", "Sheff Wed", "Sheffield Wed"],
    "Southampton": ["Southampton FC"],
    "Stockport": ["Stockport County", "Stockport County FC"],
    "Stoke": ["Stoke City", "Stoke City FC"],
    "Sunderland": ["Sunderland AFC"],
    "Swansea": ["Swansea City", "Swansea City AFC"],
    "Tottenham": ["Tottenham Hotspur", "Tottenham Hotspur FC", "Spurs"],
    "Watford": ["Watford FC"],
    "West Brom": ["West Bromwich Albion", "West Bromwich Albion FC", "West Bromwich"],
    "West Ham": ["West Ham United", "West Ham United FC", "West Ham Utd"],
    "Wigan": ["Wigan Athletic", "Wigan Athletic FC"],
    "Wolves": ["Wolverhampton Wanderers", "Wolverhampton Wanderers FC", "Wolverhampton"],
    "Wrexham": ["Wrexham AFC"],
    "Wycombe": ["Wycombe Wanderers", "Wycombe Wanderers FC"],
}

_STOP_TOKENS = {"fc", "afc", "cf", "the"}


def normalize(name: str) -> str:
    """小写、去重音、& → and、去标点和 FC/AFC。"""
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[’'`\.]", "", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    tokens = [t for t in s.split() if t not in _STOP_TOKENS]
    return " ".join(tokens)


class TeamResolver:
    def __init__(self, extra_aliases: dict[str, str] | None = None, cutoff: float = 0.86,
                 ignore_unmatched: list[str] | None = None):
        self.cutoff = cutoff
        # 对不上也不告警的名字（config 顶层 team_ignore_unmatched：原文，或 "re:" 开头的正则，大小写不敏感）。
        # 只影响日志，解析结果不变（例：欧冠对手，只用来算英格兰球队的休息天数）。
        self._ignore_exact = {str(x).strip().lower() for x in (ignore_unmatched or []) if not str(x).startswith("re:")}
        self._ignore_re = [re.compile(str(x)[3:], re.IGNORECASE) for x in (ignore_unmatched or [])
                           if str(x).startswith("re:")]
        self._map: dict[str, str] = {}
        for canon, aliases in CANONICAL.items():
            self._map[normalize(canon)] = canon
            for a in aliases:
                self._map.setdefault(normalize(a), canon)
        for alias, canon in (extra_aliases or {}).items():
            self._map[normalize(alias)] = canon
        self._keys = list(self._map.keys())
        self._unmatched: set[str] = set()
        self._canon: set[str] = set(CANONICAL) | set((extra_aliases or {}).values())
        self._extra_forms: dict[str, set[str]] = {}
        for alias, canon in (extra_aliases or {}).items():
            self._extra_forms.setdefault(canon, set()).add(normalize(alias))

    def is_canonical(self, name: str | None) -> bool:
        """是否是标准队名（对不上的名字 resolve 会原样返回，下单前要用这个核验）。"""
        return bool(name) and name in self._canon

    @property
    def unmatched(self) -> set[str]:
        return set(self._unmatched)

    def resolve(self, name: str | None, *, strict: bool = False) -> str | None:
        if name is None:
            return None
        key = normalize(name)
        if not key:
            return None
        hit = self._map.get(key)
        if hit:
            return hit
        close = difflib.get_close_matches(key, self._keys, n=1, cutoff=self.cutoff)
        if close:
            return self._map[close[0]]
        if name not in self._unmatched:
            self._unmatched.add(name)
            if self._ignored(name):
                log.debug("球队名未能匹配（在 team_ignore_unmatched 里，不告警）：%r", name)
            else:
                log.warning("球队名未能匹配：%r（可在 config 的 team_aliases 里补充）", name)
        return None if strict else str(name).strip()

    def _ignored(self, name: str) -> bool:
        n = str(name).strip()
        return n.lower() in self._ignore_exact or any(r.search(n) for r in self._ignore_re)

    def find_in_text(self, text: str, candidates: list[str]) -> str | None:
        """在一段文字（如市场问题）里找出出现的球队（从候选标准名里选最长匹配）。"""
        norm_text = f" {normalize(text)} "
        best: tuple[int, str] | None = None
        for canon in candidates:
            forms = ({normalize(canon)} | {normalize(a) for a in CANONICAL.get(canon, [])}
                     | self._extra_forms.get(canon, set()))
            for f in forms:
                if f and f" {f} " in norm_text:
                    if best is None or len(f) > best[0]:
                        best = (len(f), canon)
        return best[1] if best else None

    def aliases(self, canon: str) -> list[str]:
        return [canon] + CANONICAL.get(canon, [])


@lru_cache(maxsize=1)
def default_resolver() -> TeamResolver:
    return TeamResolver()


def resolver_from_settings(cfg) -> TeamResolver:
    """带上 config.yaml 里 team_aliases 的解析器；team_ignore_unmatched 里的名字对不上时不告警。"""
    extra = cfg.get("team_aliases", {}) if cfg is not None else {}
    ignore = cfg.get("team_ignore_unmatched", []) if cfg is not None else []
    return TeamResolver(extra_aliases=extra or {}, ignore_unmatched=list(ignore or []))
