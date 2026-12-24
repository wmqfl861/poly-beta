"""News first: what the latest news says of whether a player plays a game, as an AI reads it.

Record only, like the player model it feeds. On 2026-12-07 Ak asked that the
player model go by the news first when there is news on whether a player plays
a game, and by the official injury report and his recent games
(:data:`nbapoly.liveplayers.PLAY`) only when there is none. That day the model
had given Stephen Curry a 6% chance of playing at New Orleans, while ESPN
reported that the Warriors expected him back.

At each scan, for the games starting within 36 hours (:data:`READ_WINDOW`):

* **Whom to read about** (:func:`wanted`): regulars (usual minutes at least
  :data:`MIN_USUAL`) for whom there is news: listed doubtful, questionable or
  probable with an ESPN injury note or an article on him; named in an ESPN news
  report of the last 72 hours; or with an ESPN injury note saying he may play
  soon (day-to-day, a possible game-time decision, or a return date on or before
  the game's day). Out for the season, or listed on G League assignment: not read.
* **What is read** (:class:`Evidence`): the game, the player, what the official
  report says of him for this game and since when (:func:`status`), how many
  games in a row he has missed, ESPN's injury note on him and the news reports of
  the last 7 days that name him, each with its time.
* **The reading** (:class:`GlmReader`): Zhipu's glm-5.3-flash, thinking at max, as
  for the news morale, answers whether he plays this game (one of
  :data:`VERDICTS`), any minutes limit, the pieces it rests on and why
  (:data:`INSTRUCTIONS`). A reading is kept by what was read
  (:meth:`Evidence.digest`): the same evidence is never read twice.
* **What counts** (:func:`decide`): a verdict other than ``no_word`` sets his
  chance of playing (:data:`CHANCES`) and caps his minutes when it gives a limit
  (:data:`LIMITED_SHARE`), unless the official report said something two or more
  steps away (on the scale out, unlikely, toss_up, likely, plays) after every
  piece of news the verdict rests on: then the report stands. A verdict that says
  no more than the report's status (:data:`SAME`: questionable and toss_up, say)
  leaves the model's chance, which also knows his missed games and minutes; only a
  minutes limit in it counts. With no news, or a verdict of ``no_word``, the model
  goes by the report as before; and so it does when the only word that he plays is
  ESPN's estimated return date (:func:`date_alone`).

``docs/preregistration/players.md`` (修改记录) registers this; the scan records the
player model's margins without the news as well (``player_margins.plain_margin``)
and every decision (``player_news``), so the news's worth can be judged later.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import threading
import time
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Callable, Iterable, Iterator, Mapping, Protocol, Sequence

from .espn import Injury, NewsItem
from .injuryreport import EASTERN, KNOWN_AFTER
from .morale import (
    DEFAULT_MODEL,
    GLM_CODING_URL,
    GLM_KEY_VARIABLE,
    GLM_URL_VARIABLE,
    ScorerUnavailable,
    _json_text,
)
from .teams import BY_CODE

#: The model that reads: the one Ak chose for the news morale on 2026-12-07.
MODEL = DEFAULT_MODEL
#: The instructions' version; a reading is kept under it, and a new version reads afresh.
PROMPT_VERSION = "play-1"
#: Games read about: those starting within this long after the scan (the calling window).
READ_WINDOW = timedelta(hours=36)
#: News reports shown: those published this long before the scan, the newest
#: :data:`MAX_ARTICLES` of them.
LOOK_BACK = timedelta(days=7)
MAX_ARTICLES = 8
#: A news report this recent makes a regular worth reading about, whatever the report says.
RECENT = timedelta(hours=72)
#: Players read about: usual minutes at least this.
MIN_USUAL = 15.0
#: New readings at most per scan: the soonest games first, then the players with the most minutes.
MAX_READS = 30
#: Readings at once, and how long the scan waits for them (seconds). Those not back
#: by then are read at the next scan. In the trial of 2026-12-07, nine at once: eight
#: back within 90 seconds, one not within 4 minutes.
WORKERS = 8
BUDGET = 240.0
#: How far back the official reports are looked through for when a status began.
STATUS_LOOK_BACK = timedelta(days=4)

VERDICTS = ("plays", "likely", "toss_up", "unlikely", "out", "no_word")
#: The scale the news and the official report are compared on.
RANK = {"out": 0, "unlikely": 1, "toss_up": 2, "likely": 3, "plays": 4}
#: What each official status amounts to on that scale. "unlisted": his team's list
#: for the game is in and does not name him.
STATUS_VERDICT = {
    "out": "out",
    "doubtful": "unlikely",
    "questionable": "toss_up",
    "probable": "likely",
    "available": "plays",
    "unlisted": "plays",
}
#: The official statuses a verdict says no more than. The model's chance for them
#: (:data:`nbapoly.liveplayers.PLAY`) also knows the games he has missed and his usual
#: minutes, so the news's only goes in when it says something else. Not "available":
#: "will play" says more than that (regulars listed available after missing 6 or
#: more played 68% to 84% of the time).
SAME = {"out": "out", "doubtful": "unlikely", "questionable": "toss_up", "probable": "likely"}
#: The chance of playing a verdict sets: how often regulars (usual minutes 15 or more)
#: with the official status it amounts to played, at the scans from 48 to 1 hours
#: before tip-off of 2023-24 to 2026-27 (to 2026-12-06; ``docs/results/players.md``):
#: available having played the game before 0.970, probable 0.933, questionable 0.560,
#: doubtful 0.035, out 0.001. Fixed; not refitted during the test.
CHANCES = {"plays": 0.97, "likely": 0.933, "toss_up": 0.56, "unlikely": 0.035, "out": 0.001}
#: His minutes, as a share of his usual ones, when the news says he is limited and
#: gives no number: about the lower quartile of first games back after missing 6 or
#: more (median 0.78 to 0.84 of usual minutes, lower quartile 0.61 to 0.68).
LIMITED_SHARE = 0.7
#: The ids of the pieces that are not news reports.
REPORT_ID = "report"
ESPN_ID = "espn"
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

VERDICT_ZH = {
    "plays": "会打",
    "likely": "预计会打",
    "toss_up": "说不准",
    "unlikely": "预计不打",
    "out": "不打",
    "no_word": "没有新消息",
}

INSTRUCTIONS = """\
You read the news on one NBA player and say whether he will play in one game.

You are given the game (teams, and the tip-off in US Eastern time); the player, his \
team, his usual minutes and how many of his team's games in a row he has missed; \
what the official NBA injury report says of him for this game, and since when it has \
said so; and the news on him: ESPN's injury note and ESPN news reports that name \
him, each with an id and the time it was published or updated.

Answer with one JSON object and nothing else:
{"verdict": "...", "minutes": null, "basis": [], "reason": "..."}

verdict is one of:
- "plays": the news says he will play in this game (cleared, upgraded to available, \
will make his return tonight, will start).
- "likely": the news says he is expected to play in this game (expected back for it, \
probable, targeting it and practising fully).
- "toss_up": the news leaves it open (a game-time decision, day-to-day with no lean).
- "unlikely": the news says he is not expected to play in this game (doubtful, \
expected to miss it).
- "out": the news says he will not play in this game (ruled out, out for a stretch \
that covers it, suspended).
- "no_word": nothing beyond the official report's status speaks to whether he plays \
in this game, or the news is about other games or the past only.

Rules:
1. Judge this game only, by its date. A return set for another date speaks to this \
game only through that date.
2. Newer information beats older: compare the times. The official report's status is \
evidence too, from the time it was first given. A status first given after the news \
that says otherwise overrides the news, unless the news foresaw it (for example: the \
coach said he would be listed questionable while the team expects him to play).
3. An ESPN injury note that only repeats the official status is not news: no_word.
4. minutes: the minutes the news expects him to play in this game, or the limit he \
is under, as a number; "limited" if it says he will be on a minutes restriction or \
limited without a number; null otherwise.
5. basis: the ids of the pieces your verdict rests on; [] for no_word.
6. reason: one sentence in Simplified Chinese saying what the news says and when \
(Beijing time is not needed; give the US date)."""


def _when(moment: datetime) -> str:
    return f"{moment.astimezone(EASTERN):%a %Y-%m-%d %H:%M} ET"


def _team(code: str) -> str:
    return BY_CODE[code].name if code in BY_CODE else code.upper()


# --- what is read -----------------------------------------------------------------------


@dataclass(frozen=True)
class Piece:
    """One piece of news on a player: ESPN's injury note on him, or a news report."""

    id: str
    at: datetime | None  # when it was published or last updated (UTC)
    text: str
    #: Of ESPN's injury note only: its estimated return date, and what it says in words.
    returns: str | None = None
    comment: str = ""


@dataclass(frozen=True)
class Evidence:
    """Everything the reader is shown about one player and one game."""

    athlete: str
    name: str
    team: str
    game: Any  # nbapoly.gamemodel.GameRow: espn_id, home, away, start
    state: str  # what the official report says of him for this game (minutes.STATES)
    reason: str | None  # its reason kind, when he is listed
    since: datetime | None  # the made time of the first report in a row to say so
    missed: int  # his team's games in a row he has not played
    usual: float  # his usual minutes when he plays
    pieces: tuple[Piece, ...]

    @property
    def opponent(self) -> str:
        return self.game.away if self.team == self.game.home else self.game.home

    def piece(self, id_: str) -> Piece | None:
        return next((p for p in self.pieces if p.id == id_), None)

    def report_text(self) -> str:
        if self.state == "absent":
            return "it does not cover this game yet."
        if self.state == "unsubmitted":
            return "his team has not submitted its list for this game yet."
        if self.state == "unlisted":
            said = "his team's list for this game is in, and does not name him"
        else:
            said = self.state + (f" ({self.reason.replace('_', ' ')})" if self.reason else "")
        if self.since is not None:
            said += f", since the report made {_when(self.since)}"
        return said + "."

    def text(self) -> str:
        """The evidence as the reader is shown it. Nothing in it depends on the scan's time."""
        game = self.game
        lines = [
            f"Game: {_team(game.away)} at {_team(game.home)}, tip-off {_when(game.start)}.",
            f"Player: {self.name} ({_team(self.team)}). Usual minutes when he plays: "
            f"{self.usual:.0f}. His team's games in a row he has missed: {self.missed}.",
            f"Official NBA injury report [id {REPORT_ID}]: {self.report_text()}",
            "",
            "News on him:",
        ]
        lines += [f"[id {p.id}] {p.text}" for p in self.pieces] or ["(none)"]
        return "\n".join(lines)

    def digest(self, model: str = MODEL) -> str:
        """What a reading is kept under: the reader, its instructions and this evidence."""
        payload = json.dumps([PROMPT_VERSION, model, INSTRUCTIONS, self.text()])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def espn_piece(entry: Injury) -> Piece:
    parts = [f"status {entry.status}"]
    injury = " ".join(x for x in (entry.body_part, entry.detail) if x)
    if injury:
        parts.append(injury.lower())
    if entry.return_date:
        parts.append(f"estimated return {entry.return_date}")
    if entry.game_time:
        parts.append("ESPN marks him a possible game-time decision")
    when = f", updated {_when(entry.updated)}" if entry.updated is not None else ""
    text = f"ESPN injury note{when}: " + "; ".join(parts) + "."
    comment = (entry.comment or "").strip()
    if entry.comment:
        text += f' "{comment}"'
    return Piece(ESPN_ID, entry.updated, text, returns=entry.return_date or None, comment=comment)


def article_piece(item: NewsItem) -> Piece:
    text = f"ESPN news report, published {_when(item.published)}: {item.headline.strip()}"
    if item.description:
        text += f" -- {item.description.strip()}"
    return Piece(item.id, item.published, text)


def naming(
    articles: Iterable[NewsItem], athlete: str, name: str, moment: datetime
) -> list[NewsItem]:
    """The news reports of the last :data:`LOOK_BACK` that name him, oldest first.

    Named: filed under him, or his full name in the headline or summary as words.
    """
    needle = re.compile(rf"\b{re.escape(name.strip())}\b", re.IGNORECASE) if name.strip() else None
    out = [
        a
        for a in articles
        if moment - LOOK_BACK <= a.published <= moment
        and (
            any(who == athlete for who, _ in a.athletes)
            or (needle is not None and needle.search(f"{a.headline} {a.description or ''}"))
        )
    ]
    return sorted(out, key=lambda a: (a.published, a.id))[-MAX_ARTICLES:]


# --- the official report --------------------------------------------------------------


def _state(word: str, listed: Mapping[str, tuple], athlete: str) -> tuple[str, str | None]:
    if word != "listed":
        return word, None
    status, reason = listed.get(athlete, ("unlisted", None))
    return status, reason


def status(
    knowledge: Any, game: Any, team: str, athlete: str, moment: datetime
) -> tuple[str, str | None, datetime | None]:
    """What the report known at ``moment`` says of him for ``game``: state, reason kind, since.

    ``since`` is the made time of the first of the reports in a row, looking back
    at most :data:`STATUS_LOOK_BACK`, that said the same of him; None while the
    report does not cover the game or his team has not sent its list.
    """
    word, listed = knowledge.listing(game, team, moment)
    state, reason = _state(word, listed, athlete)
    if word != "listed":
        return state, reason, None
    reports = knowledge.reports
    made = getattr(knowledge, "_made", None) or [r.made for r in reports]
    index = bisect_right(made, moment - KNOWN_AFTER) - 1
    since = None
    while index >= 0 and reports[index].made >= moment - STATUS_LOOK_BACK:
        word_then, listed_then = knowledge.listing(game, team, reports[index].made + KNOWN_AFTER)
        if word_then != "listed" or _state(word_then, listed_then, athlete)[0] != state:
            break
        since = reports[index].made
        index -= 1
    return state, reason, since


# --- whom to read about ------------------------------------------------------------------


def wanted(
    state: str,
    reason: str | None,
    usual: float,
    entry: Injury | None,
    named: Sequence[NewsItem],
    game_day: date,
    moment: datetime,
) -> bool:
    """Whether a player is worth reading about for a game."""
    if usual < MIN_USUAL or reason == "g_league":
        return False
    if entry is not None and entry.out_for_season:
        return False
    if any(a.published >= moment - RECENT for a in named):
        return True
    if state in ("doubtful", "questionable", "probable") and (entry is not None or named):
        return True
    if entry is None:
        return False
    soon = entry.return_date is not None and entry.return_date <= game_day.isoformat()
    return entry.game_time or entry.status.strip().lower() != "out" or soon


def gather(
    context: Any,
    games: Mapping[str, Any],
    days: Mapping[str, set[date]],
    moment: datetime,
    injuries: Iterable[Injury],
    articles: Iterable[NewsItem],
) -> dict[str, list[Evidence]]:
    """The evidence on each player worth reading about, by game slug.

    ``games`` are game rows by Polymarket slug; those starting after ``moment``
    and within :data:`READ_WINDOW` are looked at. ``context`` is the player
    model's (:class:`nbapoly.liveplayers.Context`).
    """
    from .liveplayers import second_night

    by_athlete = {entry.athlete_id: entry for entry in injuries}
    pool = list({a.id: a for a in articles}.values())
    out: dict[str, list[Evidence]] = {}
    for slug, game in games.items():
        if not moment < game.start <= moment + READ_WINDOW:
            continue
        game_day = game.start.astimezone(EASTERN).date()
        for team in (game.away, game.home):
            tired = second_night(days, team, game.start)
            for candidate in context.knowledge.candidates(game, team, moment, b2b=tired):
                athlete = candidate.athlete
                usual = context.usual(athlete, moment)
                name = context.names.get(athlete, athlete)
                entry = by_athlete.get(athlete)
                named = naming(pool, athlete, name, moment)
                if not wanted(
                    candidate.state, candidate.reason, usual, entry, named, game_day, moment
                ):
                    continue
                state, reason, since = status(context.knowledge, game, team, athlete, moment)
                pieces = ([espn_piece(entry)] if entry is not None else []) + [
                    article_piece(a) for a in named
                ]
                out.setdefault(slug, []).append(
                    Evidence(
                        athlete=athlete,
                        name=name,
                        team=team,
                        game=game,
                        state=state,
                        reason=reason,
                        since=since,
                        missed=candidate.missed,
                        usual=usual,
                        pieces=tuple(pieces),
                    )
                )
    return out


# --- the reading ------------------------------------------------------------------------


@dataclass(frozen=True)
class Read:
    """What the reader made of one piece of evidence."""

    status: str  # "ok", "refused" (Zhipu's review stopped it) or "error"
    verdict: str | None = None
    minutes: float | None = None  # the minutes the news expects, or his limit
    limited: bool = False  # limited, with no number given
    basis: tuple[str, ...] = ()
    reason: str = ""
    raw: str = ""
    tokens_in: int = 0
    tokens_out: int = 0


class ReadError(ValueError):
    """An answer that is not what was asked for."""


def parse_read(text: str) -> Read:
    try:
        answer = json.loads(_json_text(text))
    except ValueError as exc:
        raise ReadError(f"not JSON: {exc}") from exc
    if not isinstance(answer, dict):
        raise ReadError("not a JSON object")
    verdict = answer.get("verdict")
    if verdict not in VERDICTS:
        raise ReadError(f"verdict {verdict!r}")
    minutes = answer.get("minutes")
    limited = False
    if isinstance(minutes, str):
        if minutes.strip().lower() != "limited":
            try:
                minutes = float(minutes)
            except ValueError as exc:
                raise ReadError(f"minutes {minutes!r}") from exc
        else:
            minutes, limited = None, True
    if isinstance(minutes, bool) or (minutes is not None and not isinstance(minutes, (int, float))):
        raise ReadError(f"minutes {minutes!r}")
    if minutes is not None and not 0 < float(minutes) <= 48:
        minutes = None
    basis = answer.get("basis") or []
    if not isinstance(basis, list):
        raise ReadError("basis is not a list")
    reason = answer.get("reason")
    return Read(
        "ok",
        verdict=verdict,
        minutes=None if minutes is None else float(minutes),
        limited=limited,
        basis=tuple(str(b) for b in basis),
        reason=str(reason or "").strip(),
        raw=text,
    )


class Reader(Protocol):
    name: str

    def read(self, evidence: Evidence) -> Read: ...


class GlmReader:
    """Reads through Zhipu's GLM chat completions, one request a player and game.

    The same endpoint and key as the news morale's :class:`nbapoly.morale.GlmScorer`:
    the GLM Coding Plan, thinking on, ``reasoning_effort`` max, JSON mode.
    """

    def __init__(
        self, model: str = MODEL, client: Any = None, *, base_url: str | None = None
    ) -> None:
        self.model = model
        self.name = f"{model}/{PROMPT_VERSION}"
        base = base_url or os.environ.get(GLM_URL_VARIABLE) or GLM_CODING_URL
        self.url = base.rstrip("/") + "/chat/completions"
        self._given = client
        self._local = threading.local()

    @property
    def client(self) -> Any:
        """The client given, or one of this thread's own (readings run in threads)."""
        if self._given is not None:
            return self._given
        client = getattr(self._local, "client", None)
        if client is None:
            import requests

            from .http import JsonClient

            session = requests.Session()
            key = os.environ.get(GLM_KEY_VARIABLE)
            if key:
                session.headers["Authorization"] = f"Bearer {key}"
            # One attempt: a reading that fails or hangs is tried again at the next scan.
            client = self._local.client = JsonClient(session, timeout=BUDGET, attempts=1)
        return client

    def request(self, evidence: Evidence) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": INSTRUCTIONS},
                {"role": "user", "content": evidence.text()},
            ],
            "thinking": {"type": "enabled"},
            "reasoning_effort": "max",
            "response_format": {"type": "json_object"},
            "max_tokens": 32768,
        }

    def read(self, evidence: Evidence) -> Read:
        from .http import BlockedHost, HttpError

        host = self.url.split("/")[2]
        try:
            data = self.client.post(self.url, self.request(evidence))
        except BlockedHost as exc:
            raise ScorerUnavailable(f"连不上 {host}（网络没放行）") from exc
        except HttpError as exc:
            body = getattr(exc, "body", "") or ""
            if exc.status in (401, 403):
                raise ScorerUnavailable(f"{host} 不认这次的 key（HTTP {exc.status}）") from exc
            if exc.status == 400 and '"1301"' in body:
                return Read("refused", raw=body)
            raise
        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices:
            return Read("error", raw=json.dumps(data, ensure_ascii=False)[:2000])
        choice = choices[0]
        text = str((choice.get("message") or {}).get("content") or "")
        usage = data.get("usage") or {}
        tokens = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
        finish = choice.get("finish_reason")
        if finish == "network_error":
            raise RuntimeError(f"{host} 推理出错（network_error）")
        if finish == "sensitive":
            return Read("refused", raw=text, tokens_in=tokens[0], tokens_out=tokens[1])
        if finish in ("length", "model_context_window_exceeded"):
            return Read("error", raw=f"{finish}: {text}", tokens_in=tokens[0], tokens_out=tokens[1])
        try:
            found = parse_read(text)
        except ReadError as exc:
            return Read("error", raw=f"{exc}: {text}", tokens_in=tokens[0], tokens_out=tokens[1])
        return Read(
            found.status,
            verdict=found.verdict,
            minutes=found.minutes,
            limited=found.limited,
            basis=found.basis,
            reason=found.reason,
            raw=text,
            tokens_in=tokens[0],
            tokens_out=tokens[1],
        )


def make_reader() -> Reader:
    """The reader the scans use."""
    return GlmReader()


# --- what counts ------------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    """What the news does to one player's chance of playing one game."""

    athlete: str
    name: str
    team: str
    state: str  # the official report's
    since: datetime | None
    verdict: str | None  # the reading's; None when he was not read
    chance: float | None  # the chance of playing the news sets; None when it sets none
    minutes: float | None  # the cap the news puts on his minutes, if any
    #: "news" (it sets the chance), "agrees" (it says what the report says: the model's
    #: chance stands), "date_alone" (only ESPN's estimated return date says he plays: the
    #: model's chance stands), "no_word", "report_newer", "unread", "refused" or "error"
    why: str
    reason: str  # the reader's, in Chinese
    basis_at: datetime | None  # the newest piece the verdict rests on
    digest: str

    @property
    def applied(self) -> bool:
        """Whether the news changes anything: his chance, or his minutes."""
        return self.chance is not None or self.minutes is not None


def date_alone(evidence: Evidence, news: Sequence[Piece]) -> bool:
    """Whether all that ``news`` says of this game is that ESPN's estimated return date has come.

    ESPN gives such a date for every player on its list, and for one ruled out of a game
    it is as a rule the day of his team's next, whether or not he is any better: "status
    Out; estimated return 2026-12-23. 'Caruso (ankle) has been ruled out for Tuesday's game
    against Detroit.'" for the game of Wednesday the 23rd. The reader took that for
    "expected back" (0.933). Of the 20 it first read so for the games of 2026-12-12 to
    12-23, 8 played; the report alone gave them 39% on average. A note whose words name
    this game's weekday speaks of the game itself, and is news like any other.
    """
    day = evidence.game.start.astimezone(EASTERN).date()
    return bool(news) and all(
        p.id == ESPN_ID
        and p.returns is not None
        and p.returns <= day.isoformat()
        and WEEKDAYS[day.weekday()] not in p.comment
        for p in news
    )


def decide(evidence: Evidence, read: Read | None, digest: str | None = None) -> Decision:
    """What a reading does to his chance of playing and his minutes (see the module's notes)."""
    digest = digest if digest is not None else evidence.digest()

    def made(
        why: str,
        chance: float | None = None,
        minutes: float | None = None,
        basis_at: datetime | None = None,
    ) -> Decision:
        return Decision(
            athlete=evidence.athlete,
            name=evidence.name,
            team=evidence.team,
            state=evidence.state,
            since=evidence.since,
            verdict=read.verdict if read is not None else None,
            chance=chance,
            minutes=minutes,
            why=why,
            reason=read.reason if read is not None else "",
            basis_at=basis_at,
            digest=digest,
        )

    if read is None:
        return made("unread")
    if read.status != "ok":
        return made(read.status)
    news = [p for p in (evidence.piece(b) for b in read.basis if b != REPORT_ID) if p is not None]
    if read.verdict in (None, "no_word") or (not news and REPORT_ID in read.basis):
        return made("no_word")
    if not news:
        news = list(evidence.pieces)
    times = [p.at for p in news if p.at is not None]
    basis_at = max(times) if times else None
    verdict = read.verdict
    official = STATUS_VERDICT.get(evidence.state)
    if (
        official is not None
        and evidence.since is not None
        and basis_at is not None
        and evidence.since > basis_at
        and abs(RANK[official] - RANK[verdict]) >= 2
    ):
        return made("report_newer", basis_at=basis_at)
    minutes = None
    if verdict in ("plays", "likely", "toss_up"):
        if read.minutes is not None:
            minutes = read.minutes
        elif read.limited:
            minutes = LIMITED_SHARE * evidence.usual
    if SAME.get(evidence.state) == verdict:
        return made("agrees", None, minutes, basis_at)
    if verdict in ("plays", "likely") and date_alone(evidence, news):
        return made("date_alone", None, minutes, basis_at)
    return made("news", CHANCES[verdict], minutes, basis_at)


# --- reading at a scan --------------------------------------------------------------------


@dataclass
class Readings:
    """The news at a scan: each player's decision by game slug, and how the reading went."""

    decisions: dict[str, dict[str, Decision]]
    read: int = 0  # read at this scan
    kept: int = 0  # read at an earlier scan, the same evidence
    waiting: int = 0  # to be read at a later scan (over the scan's share, or not back in time)
    failed: int = 0  # readings that went wrong at this scan; read again at the next
    failure: str | None = None  # the first of them
    problem: str | None = None  # why nothing (more) could be read at this scan
    reader: str | None = None


def _in_threads(
    reader: Reader, items: Sequence[Evidence], workers: int, budget: float
) -> Iterator[tuple[Evidence, Read | None, BaseException | None]]:
    """Each item read, as the readings come back, until ``budget`` seconds have passed.

    The threads are daemons: a reading still out when the scan ends is dropped.
    """
    tasks: queue.Queue[Evidence] = queue.Queue()
    for item in items:
        tasks.put(item)
    results: queue.Queue[tuple[Evidence, Read | None, BaseException | None]] = queue.Queue()
    stop = threading.Event()

    def work() -> None:
        while not stop.is_set():
            try:
                item = tasks.get_nowait()
            except queue.Empty:
                return
            try:
                results.put((item, reader.read(item), None))
            except BaseException as exc:  # noqa: BLE001 - handed to the scan's thread
                results.put((item, None, exc))

    for _ in range(max(1, min(workers, len(items)))):
        threading.Thread(target=work, daemon=True).start()
    deadline = time.monotonic() + budget
    try:
        for _ in range(len(items)):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            try:
                yield results.get(timeout=remaining)
            except queue.Empty:
                return
    finally:
        stop.set()


def read_news(
    evidence: Mapping[str, Sequence[Evidence]],
    *,
    reader: Callable[[], Reader] = make_reader,
    kept: Callable[[str], Read | None] | None = None,
    keep: Callable[[Evidence, str, str, Read], None] | None = None,
    max_reads: int = MAX_READS,
    workers: int = WORKERS,
    budget: float = BUDGET,
) -> Readings:
    """Read what has not been read; decide for every player in ``evidence``.

    ``kept(digest)`` gives a reading kept from an earlier scan, ``keep(evidence,
    digest, reader name, reading)`` keeps a new one. Readings Zhipu refused are
    kept too (the same evidence would be refused again); failed ones are not.
    """
    readings = Readings({})
    found: dict[str, Read] = {}
    digests: dict[tuple[str, str], str] = {}
    todo: dict[str, Evidence] = {}
    for slug, items in evidence.items():
        for item in items:
            digest = item.digest()
            digests[(slug, item.athlete)] = digest
            earlier = kept(digest) if kept is not None else None
            if earlier is not None:
                found[digest] = earlier
                readings.kept += 1
            else:
                todo.setdefault(digest, item)
    queued = sorted(todo.items(), key=lambda kv: (kv[1].game.start, -kv[1].usual, kv[1].athlete))
    if queued:
        try:
            active: Reader | None = reader()
        except ScorerUnavailable as exc:
            active, readings.problem = None, str(exc)
        if active is not None:
            readings.reader = getattr(active, "name", None)
            first = [item for _, item in queued[:max_reads]]
            for item, read, exc in _in_threads(active, first, workers, budget):
                if exc is None and read is not None:
                    digest = item.digest()
                    found[digest] = read
                    readings.read += 1
                    if keep is not None and read.status in ("ok", "refused"):
                        keep(item, digest, readings.reader or MODEL, read)
                elif isinstance(exc, ScorerUnavailable):
                    readings.problem = str(exc)
                    break
                else:
                    readings.failed += 1
                    readings.failure = readings.failure or f"{type(exc).__name__}: {exc}"
        readings.waiting = sum(1 for digest in todo if digest not in found)
    for slug, items in evidence.items():
        for item in items:
            digest = digests[(slug, item.athlete)]
            readings.decisions.setdefault(slug, {})[item.athlete] = decide(
                item, found.get(digest), digest
            )
    return readings


def overrides(decisions: Mapping[str, Decision]) -> dict[str, Any]:
    """The player model's overrides (``liveplayers.Override``) from the decisions that count."""
    from .liveplayers import Override

    return {
        athlete: Override(d.chance, d.minutes, d.verdict or "")
        for athlete, d in decisions.items()
        if d.applied
    }
