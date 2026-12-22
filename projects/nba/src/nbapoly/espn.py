"""Read NBA schedules, results and sportsbook lines from ESPN's public site API.

The API is undocumented and unofficial, so everything read from it is checked
and anything unexpected is skipped with a reason instead of being guessed at.
Observed on 2026-12-06:

* ``/scoreboard?dates=20261206`` lists one US game day; ``dates=202611`` a whole
  month (``limit=500`` is needed to get all of it). A ``20261101-20261107``
  range is refused.
* A finished game carries each side's points per period, which gives the score
  after regulation as well as the final one.
* An upcoming game carries one sportsbook's current spread and total. For a
  finished game those are only in ``/summary?event=<id>`` (``pickcenter``), and
  only for the current season.
* ``/injuries`` lists every team's injured players with a status ("Out",
  "Day-To-Day"), the body part and an estimated return date. A player's id is
  only to be found inside the links to his pages.
* ``/news`` gives the 50 latest articles of the league, about two days of
  them, and ``/news?team=<id>`` the 50 latest filed under one team, about
  three weeks; ``limit`` cannot raise either above 50. Each article is filed
  under the teams and players it is about, by their ids. Its ``type`` tells
  reporting ("HeadlineNews") from game previews and recaps, video and
  features.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

from .http import JsonClient
from .teams import BY_CODE, from_espn_id

BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"

#: ESPN season types that count: regular season, playoffs, play-in.
REGULAR_SEASON, PLAYOFFS, PLAY_IN = 2, 3, 5
REGULATION_PERIODS = 4
#: Most articles one ``/news`` request returns, whatever ``limit`` asks for.
NEWS_LIMIT = 50

_SIGNED = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
_TOTAL = re.compile(r"^[ou](\d+(?:\.\d+)?)$")
_ATHLETE_LINK = re.compile(r"/id/(\d+)(?:/|$)")
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class BookLine:
    """One sportsbook's spread and total for a game.

    ``home_spread`` is the handicap on the home team: -9.5 means the home team
    is favoured by 9.5. The ``_open`` values are the first lines posted.
    """

    provider: str
    home_spread: float | None
    total: float | None
    home_spread_open: float | None = None
    total_open: float | None = None
    #: Chance the book's own prices give each side once its margin is taken
    #: out; 0.5 when the prices are not known.
    p_home_cover: float = 0.5
    p_over: float = 0.5


@dataclass(frozen=True)
class EspnGame:
    espn_id: str
    start: datetime  # tip-off, UTC
    season: int  # ESPN's season year: 2027 is the 2026-27 season
    season_type: int  # 2 regular season, 3 playoffs, 5 play-in
    home: str  # team code, e.g. "okc"
    away: str
    neutral: bool
    status: str  # ESPN's status name, e.g. "STATUS_FINAL"
    completed: bool
    home_score: int | None = None  # final, overtime included
    away_score: int | None = None
    home_regulation: int | None = None  # after four quarters
    away_regulation: int | None = None
    periods: int | None = None  # 4 unless the game went to overtime
    line: BookLine | None = None

    @property
    def overtime(self) -> bool | None:
        return None if self.periods is None else self.periods > REGULATION_PERIODS


def parse_scoreboard(payload: Mapping[str, Any]) -> tuple[list[EspnGame], list[str]]:
    """Games in a scoreboard answer, and why any event was left out."""
    games: list[EspnGame] = []
    skipped: list[str] = []
    for event in payload.get("events") or []:
        try:
            games.append(parse_event(event))
        except ValueError as exc:
            skipped.append(f"{event.get('id')} {event.get('shortName')}: {exc}")
    return games, skipped


def parse_event(event: Mapping[str, Any]) -> EspnGame:
    """One scoreboard event. Raises ``ValueError`` if it is not a usable NBA game."""
    competitions = event.get("competitions") or []
    if len(competitions) != 1:
        raise ValueError("expected exactly one competition")
    competition = competitions[0]
    sides = {side.get("homeAway"): side for side in competition.get("competitors") or []}
    if set(sides) != {"home", "away"} or len(competition["competitors"]) != 2:
        raise ValueError("expected one home and one away side")
    home = from_espn_id((sides["home"].get("team") or {}).get("id"))
    away = from_espn_id((sides["away"].get("team") or {}).get("id"))
    if home is None or away is None:
        raise ValueError("not a game between two NBA teams")

    season = event.get("season") or {}
    status = (competition.get("status") or event.get("status") or {}).get("type") or {}
    completed = bool(status.get("completed"))
    try:
        start = datetime.fromisoformat(str(event["date"]).replace("Z", "+00:00"))
        season_year, season_type = int(season["year"]), int(season["type"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"missing date or season ({exc})") from exc
    if start.tzinfo is None:
        raise ValueError("start time has no time zone")

    game = dict(
        espn_id=str(event["id"]),
        start=start.astimezone(timezone.utc),
        season=season_year,
        season_type=season_type,
        home=home.code,
        away=away.code,
        neutral=bool(competition.get("neutralSite")),
        status=str(status.get("name") or ""),
        completed=completed,
        line=_first_line(competition.get("odds")),
    )
    if completed:
        game.update(_scores(sides["home"], sides["away"]))
    return EspnGame(**game)


def _scores(home: Mapping[str, Any], away: Mapping[str, Any]) -> dict[str, int]:
    """Final and regulation scores of a finished game, cross-checked."""
    out: dict[str, int] = {}
    periods = set()
    for name, side in (("home", home), ("away", away)):
        try:
            final = int(side["score"])
            by_period = [int(round(float(p["value"]))) for p in side.get("linescores") or []]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"unreadable score ({exc})") from exc
        if len(by_period) < REGULATION_PERIODS:
            raise ValueError(f"only {len(by_period)} periods of scoring listed")
        if sum(by_period) != final:
            raise ValueError(f"period scores add up to {sum(by_period)}, final says {final}")
        out[f"{name}_score"] = final
        out[f"{name}_regulation"] = sum(by_period[:REGULATION_PERIODS])
        periods.add(len(by_period))
    if len(periods) != 1:
        raise ValueError("the two sides list different numbers of periods")
    out["periods"] = periods.pop()
    went_to_overtime = out["periods"] > REGULATION_PERIODS
    tied_after_four = out["home_regulation"] == out["away_regulation"]
    if went_to_overtime != tied_after_four or out["home_score"] == out["away_score"]:
        raise ValueError("scores and overtime periods do not fit together")
    return out


def parse_summary_line(payload: Mapping[str, Any]) -> BookLine | None:
    """The sportsbook line in a ``/summary`` answer, if it has one."""
    return _first_line(payload.get("pickcenter"))


def _first_line(entries: Any) -> BookLine | None:
    for entry in entries or []:
        if isinstance(entry, Mapping):
            line = _line(entry)
            if line is not None:
                return line
    return None


def _line(entry: Mapping[str, Any]) -> BookLine | None:
    spread = entry.get("pointSpread") or {}
    total = entry.get("total") or {}
    home_spread = _handicap(spread, "close")
    if home_spread is None:
        home_spread = _number(entry.get("spread"))
    over_under = _total(total, "close")
    if over_under is None:
        over_under = _number(entry.get("overUnder"))
    if home_spread is None and over_under is None:
        return None
    return BookLine(
        provider=str((entry.get("provider") or {}).get("name") or ""),
        home_spread=home_spread,
        total=over_under,
        home_spread_open=_handicap(spread, "open"),
        total_open=_total(total, "open"),
        p_home_cover=_fair_share(spread, "home", "away"),
        p_over=_fair_share(total, "over", "under"),
    )


def _handicap(spread: Mapping[str, Any], when: str) -> float | None:
    """Home handicap from ``pointSpread``; the away side must mirror it."""
    home = _signed(((spread.get("home") or {}).get(when) or {}).get("line"))
    away = _signed(((spread.get("away") or {}).get(when) or {}).get("line"))
    if home is None or (away is not None and abs(home + away) > 1e-9):
        return None
    return home


def _total(total: Mapping[str, Any], when: str) -> float | None:
    """Points line from ``total``, written like "o221.5"; over and under must agree."""
    values = []
    for side in ("over", "under"):
        match = _TOTAL.match(str(((total.get(side) or {}).get(when) or {}).get("line") or ""))
        values.append(float(match.group(1)) if match else None)
    over, under = values
    if over is None or (under is not None and over != under):
        return None
    return over


def american_to_probability(odds: Any) -> float | None:
    """Break-even probability of American odds such as -110 or "+165"."""
    text = str(odds if odds is not None else "").strip().upper()
    if text in ("EVEN", "EV"):
        return 0.5
    if not _SIGNED.match(text):
        return None
    value = float(text)
    if abs(value) < 100:
        return None
    return -value / (-value + 100.0) if value < 0 else 100.0 / (value + 100.0)


def _fair_share(market: Mapping[str, Any], first: str, second: str) -> float:
    """Probability of ``first`` after removing the book's margin from both closing prices."""
    a = american_to_probability(((market.get(first) or {}).get("close") or {}).get("odds"))
    b = american_to_probability(((market.get(second) or {}).get("close") or {}).get("odds"))
    if a is None or b is None or a + b <= 0:
        return 0.5
    return a / (a + b)


def _signed(text: Any) -> float | None:
    text = str(text or "").strip()
    if text.upper() in ("PK", "PICK", "EVEN"):
        return 0.0
    return float(text) if _SIGNED.match(text) else None


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class TeamBox:
    """One team's counting stats for a game."""

    team: str
    fgm: int
    fga: int
    fg3m: int
    fg3a: int
    ftm: int
    fta: int
    oreb: int
    dreb: int
    ast: int
    stl: int
    blk: int
    tov: int  # all turnovers, team turnovers included
    pf: int

    @property
    def possessions(self) -> float:
        """The usual box-score estimate of possessions used."""
        return self.fga - self.oreb + self.tov + 0.44 * self.fta


@dataclass(frozen=True)
class PlayerBox:
    """One player's line in a game, including players who did not play."""

    team: str
    athlete_id: str
    name: str
    starter: bool
    played: bool
    reason: str | None  # why he did not play, as ESPN words it
    minutes: float = 0.0
    points: int = 0
    fga: int = 0
    fta: int = 0
    reb: int = 0
    ast: int = 0
    tov: int = 0
    plus_minus: int = 0


def parse_box(payload: Mapping[str, Any]) -> tuple[list[TeamBox], list[PlayerBox]]:
    """Team and player lines from a ``/summary`` answer.

    Raises ``ValueError`` when the box score is missing or not as expected.
    """
    box = payload.get("boxscore") or {}
    teams: list[TeamBox] = []
    for entry in box.get("teams") or []:
        team = from_espn_id((entry.get("team") or {}).get("id"))
        if team is None:
            raise ValueError("box score for a side that is not an NBA team")
        stats = {s.get("name"): s.get("displayValue") for s in entry.get("statistics") or []}
        try:
            fgm, fga = _pair(stats["fieldGoalsMade-fieldGoalsAttempted"])
            fg3m, fg3a = _pair(stats["threePointFieldGoalsMade-threePointFieldGoalsAttempted"])
            ftm, fta = _pair(stats["freeThrowsMade-freeThrowsAttempted"])
            teams.append(
                TeamBox(
                    team=team.code,
                    fgm=fgm, fga=fga, fg3m=fg3m, fg3a=fg3a, ftm=ftm, fta=fta,
                    oreb=int(stats["offensiveRebounds"]),
                    dreb=int(stats["defensiveRebounds"]),
                    ast=int(stats["assists"]),
                    stl=int(stats["steals"]),
                    blk=int(stats["blocks"]),
                    tov=int(stats["totalTurnovers"]),
                    pf=int(stats["fouls"]),
                )
            )  # fmt: skip
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"unreadable team box score for {team.code} ({exc!r})") from exc
    if len(teams) != 2:
        raise ValueError(f"expected two team box scores, found {len(teams)}")

    players: list[PlayerBox] = []
    for entry in box.get("players") or []:
        team = from_espn_id((entry.get("team") or {}).get("id"))
        if team is None:
            continue
        for block in entry.get("statistics") or []:
            keys = list(block.get("keys") or [])
            for row in block.get("athletes") or []:
                athlete = row.get("athlete") or {}
                if not athlete.get("id"):
                    continue
                line = dict(zip(keys, row.get("stats") or []))
                # A player who dressed but never came on is listed with "--".
                played = (
                    bool(line) and not row.get("didNotPlay") and _is_number(line.get("minutes"))
                )
                player = dict(
                    team=team.code,
                    athlete_id=str(athlete["id"]),
                    name=str(athlete.get("displayName") or ""),
                    starter=bool(row.get("starter")),
                    played=played,
                    reason=None if played else (str(row.get("reason") or "") or None),
                )
                if played:
                    try:
                        player.update(
                            minutes=float(line["minutes"]),
                            points=_count(line.get("points")),
                            fga=_pair(line.get("fieldGoalsMade-fieldGoalsAttempted") or "0-0")[1],
                            fta=_pair(line.get("freeThrowsMade-freeThrowsAttempted") or "0-0")[1],
                            reb=_count(line.get("rebounds")),
                            ast=_count(line.get("assists")),
                            tov=_count(line.get("turnovers")),
                            plus_minus=_count(str(line.get("plusMinus") or 0).replace("+", "")),
                        )
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"unreadable line for {player['name']} ({exc!r})") from exc
                players.append(PlayerBox(**player))
    return teams, players


def _pair(text: Any) -> tuple[int, int]:
    """Made and attempted from text like "45-84"."""
    made, attempted = str(text).split("-")
    return int(made), int(attempted)


def _is_number(value: Any) -> bool:
    return _number(value) is not None


def _count(value: Any) -> int:
    """A whole-number stat; ESPN writes "--" or leaves it empty when there is none."""
    text = str(value if value is not None else "").strip()
    return 0 if text in ("", "--") else int(text)


@dataclass(frozen=True)
class Injury:
    """One entry of ESPN's injury list."""

    team: str  # team code
    athlete_id: str
    name: str
    status: str  # as ESPN words it: "Out", "Day-To-Day", "Suspension"
    updated: datetime | None = None  # when the entry last changed, UTC
    body_part: str | None = None  # "Knee"
    detail: str | None = None  # "Sprain"
    return_date: str | None = None  # ESPN's estimate, "2026-12-19"
    out_for_season: bool = False
    comment: str | None = None  # one line of news
    #: ESPN marks him a game-time decision: he may play his team's next game,
    #: whatever ``status`` says.
    game_time: bool = False


def parse_injuries(payload: Mapping[str, Any]) -> tuple[list[Injury], list[str]]:
    """Entries of an ``/injuries`` answer, and why any was left out."""
    injuries: list[Injury] = []
    skipped: list[str] = []
    for group in payload.get("injuries") or []:
        team = from_espn_id(group.get("id"))
        for entry in group.get("injuries") or []:
            athlete = entry.get("athlete") or {}
            name = str(athlete.get("displayName") or "")
            athlete_id = _athlete_id(athlete)
            status = str(entry.get("status") or "").strip()
            if team is None or athlete_id is None or not name or not status:
                skipped.append(
                    f"{group.get('displayName')} / {name or '?'}: incomplete injury entry"
                )
                continue
            details = entry.get("details") or {}
            fantasy = (details.get("fantasyStatus") or {}).get("abbreviation")
            day = str(details.get("returnDate") or "")
            injuries.append(
                Injury(
                    team=team.code,
                    athlete_id=athlete_id,
                    name=name,
                    status=status,
                    updated=_moment(entry.get("date")),
                    body_part=_text(details.get("type")),
                    detail=_text(details.get("detail")),
                    return_date=day if _DAY.match(day) else None,
                    out_for_season=fantasy == "OFS",
                    comment=_text(entry.get("shortComment")),
                    game_time=fantasy == "GTD",
                )
            )
    return injuries, skipped


def parse_roster(payload: Mapping[str, Any]) -> tuple[str | None, dict[str, str]]:
    """A team's ``/teams/{id}/roster`` answer: its code, and athlete id -> name of its players.

    The code is None when the answer names no NBA team. Players without an id
    or a name are left out.
    """
    team = from_espn_id((payload.get("team") or {}).get("id"))
    players: dict[str, str] = {}
    for athlete in payload.get("athletes") or []:
        if not isinstance(athlete, Mapping):
            continue
        athlete_id = _athlete_id(athlete)
        name = str(athlete.get("fullName") or athlete.get("displayName") or "").strip()
        if athlete_id is not None and name:
            players[athlete_id] = name
    return (team.code if team is not None else None), players


def _athlete_id(athlete: Mapping[str, Any]) -> str | None:
    if athlete.get("id"):
        return str(athlete["id"])
    for link in athlete.get("links") or []:
        match = _ATHLETE_LINK.search(str((link or {}).get("href") or ""))
        if match:
            return match.group(1)
    return None


def _moment(value: Any) -> datetime | None:
    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment.astimezone(timezone.utc) if moment.tzinfo is not None else None


def _text(value: Any) -> str | None:
    text = str(value).strip() if value is not None else ""
    return text or None


@dataclass(frozen=True)
class NewsItem:
    """One article of ESPN's news feed, and whom it is filed under."""

    id: str
    kind: str  # ESPN's type: "HeadlineNews", "Story", "Recap", "Preview", "Media"
    headline: str
    published: datetime  # UTC
    description: str | None = None
    link: str | None = None
    teams: tuple[str, ...] = ()  # team codes
    athletes: tuple[tuple[str, str], ...] = ()  # (athlete id, name)


def parse_news(payload: Mapping[str, Any]) -> tuple[list[NewsItem], list[str]]:
    """Articles of a ``/news`` answer, and why any was left out.

    Teams outside the NBA that an article is filed under (a college, a team
    of another league) are dropped from it; the article itself is kept.
    """
    items: list[NewsItem] = []
    skipped: list[str] = []
    for article in payload.get("articles") or []:
        headline = _text(article.get("headline"))
        published = _moment(article.get("published"))
        if not article.get("id") or headline is None or published is None:
            skipped.append(f"{headline or article.get('id') or '?'}: incomplete article")
            continue
        teams: list[str] = []
        athletes: list[tuple[str, str]] = []
        for category in article.get("categories") or []:
            category = category or {}
            if category.get("type") == "team":
                team = from_espn_id(category.get("teamId"))
                if team is not None and team.code not in teams:
                    teams.append(team.code)
            elif category.get("type") == "athlete" and category.get("athleteId"):
                tagged = (str(category["athleteId"]), str(category.get("description") or ""))
                if tagged[1] and tagged not in athletes:
                    athletes.append(tagged)
        web = ((article.get("links") or {}).get("web") or {}).get("href")
        items.append(
            NewsItem(
                id=str(article["id"]),
                kind=str(article.get("type") or ""),
                headline=headline,
                published=published,
                description=_text(article.get("description")),
                link=_text(web),
                teams=tuple(teams),
                athletes=tuple(athletes),
            )
        )
    return items, skipped


class EspnClient:
    def __init__(self, http: JsonClient | None = None) -> None:
        # A whole month of games is a few megabytes; give it time.
        self.http = http if http is not None else JsonClient(timeout=60.0)

    def scoreboard(self, dates: str) -> tuple[list[EspnGame], list[str]]:
        """Games of one US game day (``YYYYMMDD``) or one month (``YYYYMM``)."""
        if not re.fullmatch(r"\d{6}(\d{2})?", dates):
            raise ValueError(f"dates must be YYYYMMDD or YYYYMM, got {dates!r}")
        return parse_scoreboard(
            self.http.get(f"{BASE_URL}/scoreboard", {"dates": dates, "limit": 500})
        )

    def injuries(self) -> tuple[list[Injury], list[str]]:
        """Every team's current injury list."""
        return parse_injuries(self.http.get(f"{BASE_URL}/injuries"))

    def news(self, team: str | None = None) -> tuple[list[NewsItem], list[str]]:
        """The latest articles of the league, or of one team given by its code."""
        params: dict[str, Any] = {"limit": NEWS_LIMIT}
        if team is not None:
            if team not in BY_CODE:
                raise ValueError(f"unknown team code {team!r}")
            params["team"] = BY_CODE[team].espn_id
        return parse_news(self.http.get(f"{BASE_URL}/news", params))

    def roster(self, team: str) -> dict[str, str]:
        """Athlete id -> name of everyone on a team's roster now; the team given by its code.

        Trades and signings show here the day they are done, before the
        player has played for his new team (the Nets' and the Pelicans' of
        2026-12-11 did by 2026-12-13, their first game after it).
        """
        if team not in BY_CODE:
            raise ValueError(f"unknown team code {team!r}")
        code, players = parse_roster(
            self.http.get(f"{BASE_URL}/teams/{BY_CODE[team].espn_id}/roster")
        )
        if code != team:
            raise ValueError(f"ESPN answered the roster of {code!r} when asked for {team!r}")
        return players

    def summary(self, espn_id: str) -> dict[str, Any]:
        """The raw game summary: box score, sportsbook line, injuries."""
        payload = self.http.get(f"{BASE_URL}/summary", {"event": espn_id})
        if not isinstance(payload, dict):
            raise ValueError(f"summary of {espn_id} is not an object")
        return payload
