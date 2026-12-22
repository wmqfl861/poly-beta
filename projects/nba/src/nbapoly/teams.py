"""The 30 NBA teams, and the names each data source uses for them.

The lowercase three-letter code is the one Polymarket uses in its market slugs
(``nba-lal-okc-2026-12-06``); it is this tool's key for a team everywhere.
ESPN uses its own abbreviations and numeric ids. Both lists were read from the
two services on 2026-12-06 and matched by nickname.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Team:
    code: str  # Polymarket slug code, e.g. "gsw"
    espn_id: int
    espn_abbr: str  # e.g. "GS"
    nickname: str  # e.g. "Warriors"; Polymarket's outcome name for the team
    name: str  # e.g. "Golden State Warriors"
    zh: str  # e.g. "勇士"


TEAMS: tuple[Team, ...] = (
    Team("atl", 1, "ATL", "Hawks", "Atlanta Hawks", "老鹰"),
    Team("bos", 2, "BOS", "Celtics", "Boston Celtics", "凯尔特人"),
    Team("nop", 3, "NO", "Pelicans", "New Orleans Pelicans", "鹈鹕"),
    Team("chi", 4, "CHI", "Bulls", "Chicago Bulls", "公牛"),
    Team("cle", 5, "CLE", "Cavaliers", "Cleveland Cavaliers", "骑士"),
    Team("dal", 6, "DAL", "Mavericks", "Dallas Mavericks", "独行侠"),
    Team("den", 7, "DEN", "Nuggets", "Denver Nuggets", "掘金"),
    Team("det", 8, "DET", "Pistons", "Detroit Pistons", "活塞"),
    Team("gsw", 9, "GS", "Warriors", "Golden State Warriors", "勇士"),
    Team("hou", 10, "HOU", "Rockets", "Houston Rockets", "火箭"),
    Team("ind", 11, "IND", "Pacers", "Indiana Pacers", "步行者"),
    Team("lac", 12, "LAC", "Clippers", "LA Clippers", "快船"),
    Team("lal", 13, "LAL", "Lakers", "Los Angeles Lakers", "湖人"),
    Team("mia", 14, "MIA", "Heat", "Miami Heat", "热火"),
    Team("mil", 15, "MIL", "Bucks", "Milwaukee Bucks", "雄鹿"),
    Team("min", 16, "MIN", "Timberwolves", "Minnesota Timberwolves", "森林狼"),
    Team("bkn", 17, "BKN", "Nets", "Brooklyn Nets", "篮网"),
    Team("nyk", 18, "NY", "Knicks", "New York Knicks", "尼克斯"),
    Team("orl", 19, "ORL", "Magic", "Orlando Magic", "魔术"),
    Team("phi", 20, "PHI", "76ers", "Philadelphia 76ers", "76人"),
    Team("phx", 21, "PHX", "Suns", "Phoenix Suns", "太阳"),
    Team("por", 22, "POR", "Trail Blazers", "Portland Trail Blazers", "开拓者"),
    Team("sac", 23, "SAC", "Kings", "Sacramento Kings", "国王"),
    Team("sas", 24, "SA", "Spurs", "San Antonio Spurs", "马刺"),
    Team("okc", 25, "OKC", "Thunder", "Oklahoma City Thunder", "雷霆"),
    Team("uta", 26, "UTAH", "Jazz", "Utah Jazz", "爵士"),
    Team("was", 27, "WSH", "Wizards", "Washington Wizards", "奇才"),
    Team("tor", 28, "TOR", "Raptors", "Toronto Raptors", "猛龙"),
    Team("mem", 29, "MEM", "Grizzlies", "Memphis Grizzlies", "灰熊"),
    Team("cha", 30, "CHA", "Hornets", "Charlotte Hornets", "黄蜂"),
)

BY_CODE: dict[str, Team] = {team.code: team for team in TEAMS}
BY_ESPN_ID: dict[int, Team] = {team.espn_id: team for team in TEAMS}
BY_NICKNAME: dict[str, Team] = {team.nickname: team for team in TEAMS}


def from_espn_id(value: object) -> Team | None:
    """The team with this ESPN id, or None for anything else (All-Star sides, guests)."""
    try:
        return BY_ESPN_ID.get(int(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def matchup(away: str, home: str) -> str:
    """A game as people say it, away side first: "太阳 @ 火箭"."""
    names = [BY_CODE[code].zh if code in BY_CODE else code.upper() for code in (away, home)]
    return f"{names[0]} @ {names[1]}"
