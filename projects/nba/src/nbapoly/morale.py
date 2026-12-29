"""News and morale: an AI reads each team's news and says what it does to the team, off the injury list.

On 2026-12-07 Ak asked whether AI could put a number on what a piece of news
does to a team's morale, and agreed to try it as a record only: every day the
news of all 30 teams is read and scored, nothing is bet on it, and after some
weeks a test registered in advance (``docs/preregistration/news-morale.md``)
says whether the scores foresee where the line goes or how the games end.
Since 2026-12-29 one paper rule has the scores in its margin, without waiting
for that test (:mod:`nbapoly.newsmargin`); the scoring, the records and the
test here are as they were.

* **What is read** (:func:`collect`): ESPN's news feed for the league and for
  each of the 30 teams, its reporting ("HeadlineNews") and its stories
  ("Story"); previews, recaps and video are left out. Measured on 2026-12-07,
  that is 10 to 15 articles a day across the league. ESPN gives a headline and
  a one- or two-sentence summary; the article itself sits on a host this
  environment cannot reach. Each article is kept as it read when first seen
  (``morale_news``), so that what was scored is what was known then.
* **The score** (:func:`score_pending`): one request per article to Zhipu's
  glm-5.3-flash (:data:`DEFAULT_MODEL`, :class:`GlmScorer`), thinking at the
  highest effort, with a fixed rubric (:data:`RUBRIC`) and a fixed answer
  format (:data:`ANSWER_SCHEMA`). Ak chose the model and the GLM Coding Plan's
  endpoint on 2026-12-07, before any article was scored (the registration's
  change log says so); Claude (:class:`ClaudeScorer`) is kept for
  ``--model claude-...``. For each team the article bears on:
  a category, and the points of margin a game it would add to or take from the
  team over its next few games through morale, focus, cohesion or the stability
  of its coaching, not through who can play: the official injury report and
  the player model (:mod:`nbapoly.playermodel`) carry that. Most articles get
  nothing. The model sees the article and nothing else, so it can be scored
  later than it was first seen without knowing what came after.
* **A team's index** (:func:`team_index`): of the scored articles first seen
  before the moment and published in the last :data:`WINDOW`, in each category
  the one with the largest effect after halving every :data:`HALF_LIFE` of
  age; the categories added up and kept within :data:`CAP` points. Taking the
  largest in a category rather than the sum keeps three articles on one coach
  firing from counting three times.

Scoring needs a way through to ``open.bigmodel.cn`` with Ak's Zhipu key: the
key in :data:`GLM_KEY_VARIABLE` (``scripts/routine_scan.sh`` sets it from the
file ``glm_key`` in the project's data folder, never kept in this public
repository), or a network secret on the cloud environment for that host (its
proxy adds the key to each request; the session never sees it). Without either the news is
still collected; the articles wait and are scored once the way is open.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from .espn import NewsItem
from .teams import BY_CODE, TEAMS

#: ESPN's article types that are scored: reporting, and stories.
SCORED_KINDS = ("HeadlineNews", "Story")
#: The model that scores, fixed for the registered test (Ak's choice, 2026-12-07).
DEFAULT_MODEL = "glm-5.3-flash"
#: The Claude model :class:`ClaudeScorer` asks when none is named.
CLAUDE_MODEL = "claude-opus-5-5"
#: Raised whenever the rubric or the answer format changes; a scorer's name carries it.
RUBRIC_VERSION = 1
#: How far back an article still counts in a team's index.
WINDOW = timedelta(days=7)
#: An article's effect halves every so often.
HALF_LIFE = timedelta(days=3)
#: The most a team's index can be, either way, in points.
CAP = 5.0
#: The most points one article can give one team, either way.
MAX_POINTS = 4.0

CATEGORIES: dict[str, str] = {
    "coach_change": "换帅",
    "front_office": "管理层变动",
    "trade_request": "球员要求交易",
    "trade_rumor": "交易传闻",
    "roster_move": "交易或签约落地",
    "locker_room": "更衣室矛盾",
    "player_discontent": "球员不满",
    "public_criticism": "公开批评",
    "off_court": "场外事件",
    "discipline": "纪律处分",
    "contract": "合同",
    "chemistry_positive": "团队气氛向好",
    "motivation": "额外动力",
    "other": "其他",
}

RUBRIC = (
    """You read one piece of NBA news and judge what it does to the teams it is about, \
through the soft side of the game only: morale, motivation, focus, cohesion, \
distraction, and the stability of the coaching staff and front office.

You do NOT judge who can play. Injuries, rest, suspensions, returns, and the \
basketball value of players arriving or leaving in a trade are measured \
elsewhere from official reports and box scores. If the article is only about \
who is available (an injury update, a player ruled out, a return date), set \
availability_only to true and give no effects. A trade, a signing, a \
suspension or a coaching change can still have a soft side (a locker room \
losing a respected veteran, a team rallying around an interim coach, a \
distraction around a suspended star): rate that side only.

For each NBA team the news clearly bears on, give one effect:
- team: the team's code from the list below.
- category: the closest of: coach_change (head coach fired, hired, resigns, \
interim named), front_office (executives or ownership change or turmoil), \
trade_request (a player asks out or makes clear he wants to leave), \
trade_rumor (reports that a team is shopping a player or a player is in talks), \
roster_move (a trade, signing or release that has happened), locker_room \
(reported conflict between players or with coaches, team meetings, \
finger-pointing), player_discontent (a player publicly unhappy with his role, \
minutes, contract or coach), public_criticism (a coach or executive publicly \
criticising players, or players criticising the coach), off_court (legal \
trouble, betting investigations, personal or family matters), discipline \
(fines or suspensions for conduct), contract (extensions, holdouts, \
disputes), chemistry_positive (reports of better chemistry, a team rallying, \
a meeting that cleared the air), motivation (a revenge game, a milestone, a \
public slight that fires a team up), other.
- points: how many points of scoring margin per game the news adds to (+) or \
takes from (-) this team over its next few games, beyond what its recent \
results and current roster already suggest. Most news is worth 0. A minor \
distraction or lift is worth about 0.5. A major event, such as a head coach \
fired in mid-season, a star publicly demanding a trade, or a reported fight in \
the locker room, is worth about 1 to 2. More than 3 should almost never happen. \
Measured effects of this kind on NBA results are small, so be conservative.
- intensity: 0 none, 1 minor, 2 moderate, 3 major.
- confidence: from 0 to 1, how sure you are of the sign and size.
- reason: one short English sentence.

Leave effects empty when the news has no soft side: game recaps, stat \
milestones with no story around them, power rankings, mock drafts, award \
races, league business, or a feature that retells events already reported \
without anything new. For a feature or follow-up about an event already \
reported, rate only what is new in it.

Also give:
- summary_zh: the news in one short line of simplified Chinese (at most 40 \
characters), naming the team or player.
- is_new: true if the article reports a development not reported before it \
(as far as you can tell from it), false for a recap, feature or opinion.
- availability_only: as above.

Judge only from the article as given and what was public when it was \
published. Do not use anything you may know about later events.

Team codes: """
    + ", ".join(f"{t.code} = {t.name}" for t in TEAMS)
    + "."
)

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary_zh": {"type": "string"},
        "is_new": {"type": "boolean"},
        "availability_only": {"type": "boolean"},
        "effects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "team": {"type": "string", "enum": [t.code for t in TEAMS]},
                    "category": {"type": "string", "enum": list(CATEGORIES)},
                    "points": {"type": "number"},
                    "intensity": {"type": "integer", "enum": [0, 1, 2, 3]},
                    "confidence": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["team", "category", "points", "intensity", "confidence", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["summary_zh", "is_new", "availability_only", "effects"],
    "additionalProperties": False,
}


def scorer_name(model: str = DEFAULT_MODEL) -> str:
    """What a score is filed under: the model and the rubric's version."""
    return f"{model}/rubric-{RUBRIC_VERSION}"


def article_text(item: NewsItem) -> str:
    """The article as the model is shown it."""
    teams = ", ".join(
        f"{code} ({BY_CODE[code].name})" if code in BY_CODE else code for code in item.teams
    )
    players = ", ".join(name for _, name in item.athletes)
    lines = [
        f"Published: {item.published.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC",
        f"Type: {'news report' if item.kind == 'HeadlineNews' else 'story or feature'}",
        f"Headline: {item.headline}",
        f"Summary: {item.description or '(none)'}",
        f"Filed under teams: {teams or '(none)'}",
        f"Filed under players: {players or '(none)'}",
    ]
    return "\n".join(lines)


# --- what an answer says -------------------------------------------------------------


@dataclass(frozen=True)
class Effect:
    team: str
    category: str
    points: float
    intensity: int
    confidence: float
    reason: str = ""


@dataclass(frozen=True)
class Reading:
    """The model's reading of one article."""

    summary: str
    is_new: bool
    availability_only: bool
    effects: tuple[Effect, ...]


class AnswerError(ValueError):
    pass


def parse_answer(text: str) -> Reading:
    """The reading in an answer, checked; anything out of range is an :class:`AnswerError`."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AnswerError(f"not JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise AnswerError("not an object")
    try:
        effects = []
        seen: set[str] = set()
        for raw in data["effects"]:
            team = str(raw["team"])
            category = str(raw["category"])
            if team not in BY_CODE:
                raise AnswerError(f"unknown team {team!r}")
            if category not in CATEGORIES:
                raise AnswerError(f"unknown category {category!r}")
            if team in seen:
                continue  # one effect per team: the first one given
            seen.add(team)
            points = float(raw["points"])
            confidence = float(raw["confidence"])
            effects.append(
                Effect(
                    team=team,
                    category=category,
                    points=max(-MAX_POINTS, min(MAX_POINTS, points)),
                    intensity=max(0, min(3, int(raw["intensity"]))),
                    confidence=max(0.0, min(1.0, confidence)),
                    reason=str(raw.get("reason", ""))[:300],
                )
            )
        availability_only = bool(data["availability_only"])
        return Reading(
            summary=str(data["summary_zh"])[:80],
            is_new=bool(data["is_new"]),
            availability_only=availability_only,
            effects=() if availability_only else tuple(effects),
        )
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, AnswerError):
            raise
        raise AnswerError(f"missing or bad field: {exc}") from exc


# --- the scorer -----------------------------------------------------------------------


@dataclass(frozen=True)
class Scored:
    """What came of asking about one article."""

    status: str  # "ok", "refused" or "error"
    reading: Reading | None
    raw: str
    input_tokens: int = 0
    output_tokens: int = 0


class Scorer(Protocol):
    name: str

    def score(self, item: NewsItem) -> Scored: ...


class ScorerUnavailable(RuntimeError):
    """No key, no package, no way through: nothing can be scored now; the articles wait."""


#: The GLM Coding Plan's endpoint (chat completions in OpenAI's form), chosen on 2026-12-07.
GLM_CODING_URL = "https://open.bigmodel.cn/api/coding/paas/v4"
#: Zhipu's pay-as-you-go endpoint, the same requests billed by the token.
GLM_METERED_URL = "https://open.bigmodel.cn/api/paas/v4"
#: The Zhipu key, where it is not a network secret of the cloud environment.
GLM_KEY_VARIABLE = "NBAPOLY_GLM_API_KEY"
#: Another endpoint than the plan's, for example :data:`GLM_METERED_URL`.
GLM_URL_VARIABLE = "NBAPOLY_GLM_BASE_URL"
#: What follows the rubric in GLM's system message: GLM has a JSON mode but no
#: schema-bound output, so the answer's schema is spelled out.
GLM_FORMAT = (
    "\n\nAnswer with one JSON object and nothing else. It must follow this JSON Schema:\n"
    + json.dumps(ANSWER_SCHEMA, ensure_ascii=False)
)


def _json_text(text: str) -> str:
    """The JSON in an answer, without a Markdown fence around it."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


class GlmScorer:
    """Scores through Zhipu's GLM chat completions, one request per article.

    Thinking is always on for glm-5.3-flash; ``reasoning_effort`` is "max", as
    Ak asked. The key is a network secret that the cloud environment's proxy
    adds to requests for open.bigmodel.cn, or :data:`GLM_KEY_VARIABLE`. An
    article Zhipu's content review stops is kept as refused; no other model is
    asked, so that every score of the registered test comes from the one model.
    """

    def __init__(
        self, model: str = DEFAULT_MODEL, client: Any = None, *, base_url: str | None = None
    ) -> None:
        self.model = model
        self.name = scorer_name(model)
        base = base_url or os.environ.get(GLM_URL_VARIABLE) or GLM_CODING_URL
        self.url = base.rstrip("/") + "/chat/completions"
        #: Whether the endpoint bills by the token (the plan's draws on its quota).
        self.metered = "/coding/" not in self.url
        if client is None:
            import requests

            from .http import JsonClient

            session = requests.Session()
            key = os.environ.get(GLM_KEY_VARIABLE)
            if key:
                session.headers["Authorization"] = f"Bearer {key}"
            client = JsonClient(session, timeout=300.0, attempts=2)
        self.client = client

    def request(self, item: NewsItem) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": RUBRIC + GLM_FORMAT},
                {"role": "user", "content": article_text(item)},
            ],
            "thinking": {"type": "enabled"},
            "reasoning_effort": "max",
            "response_format": {"type": "json_object"},
            "max_tokens": 32768,
        }

    def score(self, item: NewsItem) -> Scored:
        from .http import BlockedHost, HttpError

        host = self.url.split("/")[2]
        try:
            data = self.client.post(self.url, self.request(item))
        except BlockedHost as exc:
            raise ScorerUnavailable(
                f"连不上 {host}（网络没放行：在云环境给 {host} 加上智谱 key 的网络密钥后就通）"
            ) from exc
        except HttpError as exc:
            body = getattr(exc, "body", "") or ""
            if exc.status in (401, 403):
                raise ScorerUnavailable(
                    f"{host} 不认这次的 key（HTTP {exc.status}）：云环境里 {host} 的网络密钥"
                    f"或 {GLM_KEY_VARIABLE} 没设好"
                ) from exc
            if exc.status == 400 and '"1301"' in body:
                return Scored("refused", None, body)
            raise HttpError(f"{exc} {body[:200]}".strip(), status=exc.status, body=body) from exc
        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices:
            return Scored("error", None, json.dumps(data, ensure_ascii=False)[:2000])
        choice = choices[0]
        text = str((choice.get("message") or {}).get("content") or "")
        usage = data.get("usage") or {}
        tokens_in = int(usage.get("prompt_tokens") or 0)
        tokens_out = int(usage.get("completion_tokens") or 0)
        finish = choice.get("finish_reason")
        if finish == "network_error":
            raise RuntimeError(f"{host} 推理出错（network_error），这篇下次再读")
        if finish == "sensitive":
            return Scored("refused", None, text, tokens_in, tokens_out)
        if finish in ("length", "model_context_window_exceeded"):
            return Scored("error", None, f"{finish}: {text}", tokens_in, tokens_out)
        try:
            reading = parse_answer(_json_text(text))
        except AnswerError as exc:
            return Scored("error", None, f"{exc}: {text}", tokens_in, tokens_out)
        return Scored("ok", reading, text, tokens_in, tokens_out)


#: Where :class:`ClaudeScorer` finds its key. Not ``ANTHROPIC_API_KEY``: in a
#: cloud session Claude Code itself takes that variable and bills its own work
#: to the key. ``ANTHROPIC_API_KEY`` is still read when this one is unset, for
#: runs on a machine of one's own.
CLAUDE_KEY_VARIABLE = "NBAPOLY_ANTHROPIC_API_KEY"


def claude_key() -> str | None:
    return os.environ.get(CLAUDE_KEY_VARIABLE) or os.environ.get("ANTHROPIC_API_KEY") or None


class ClaudeScorer:
    """Scores through the Claude API, one request per article (``--model claude-...``).

    No server-side fallback to another model on a refusal: a refused article
    is kept as refused, so that every score comes from the one model named.
    """

    def __init__(self, model: str = CLAUDE_MODEL, client: Any = None) -> None:
        self.model = model
        self.name = scorer_name(model)
        if client is None:
            key = claude_key()
            if key is None:
                raise ScorerUnavailable(f"没有设置 {CLAUDE_KEY_VARIABLE}")
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise ScorerUnavailable('没有安装 anthropic（pip install -e ".[ai]"）') from exc
            client = anthropic.Anthropic(api_key=key, max_retries=3, timeout=120.0)
        self.client = client

    def score(self, item: NewsItem) -> Scored:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=8000,
            system=[{"type": "text", "text": RUBRIC, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": article_text(item)}],
            output_config={
                "effort": "low",
                "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
            },
        )
        usage = getattr(response, "usage", None)
        tokens_in = (
            int(getattr(usage, "input_tokens", 0) or 0)
            + int(getattr(usage, "cache_read_input_tokens", 0) or 0)
            + int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        )
        tokens_out = int(getattr(usage, "output_tokens", 0) or 0)
        text = "".join(
            getattr(block, "text", "") for block in response.content if block.type == "text"
        )
        if response.stop_reason == "refusal":
            return Scored("refused", None, text, tokens_in, tokens_out)
        if response.stop_reason == "max_tokens":
            return Scored("error", None, "max_tokens: " + text, tokens_in, tokens_out)
        try:
            reading = parse_answer(text)
        except AnswerError as exc:
            return Scored("error", None, f"{exc}: {text}", tokens_in, tokens_out)
        return Scored("ok", reading, text, tokens_in, tokens_out)


def make_scorer(model: str = DEFAULT_MODEL) -> Scorer:
    """The scorer for a model: the Claude API for claude-*, Zhipu's for the rest."""
    if model.startswith("claude-"):
        return ClaudeScorer(model)
    return GlmScorer(model)


# --- collecting and scoring ------------------------------------------------------------


class NewsFeed(Protocol):
    def news(self, team: str | None = None) -> tuple[list[NewsItem], list[str]]: ...


def collect(feed: NewsFeed, teams: Iterable[str] | None = None) -> tuple[list[NewsItem], list[str]]:
    """Every scored kind of article on the league's feed and each team's; and the feeds that failed."""
    from .http import BlockedHost, HttpError

    found: dict[str, NewsItem] = {}
    problems: list[str] = []
    for team in (None, *(sorted(BY_CODE) if teams is None else teams)):
        try:
            items, _ = feed.news(team)
        except BlockedHost:
            raise
        except HttpError as exc:
            problems.append(f"{'全联盟' if team is None else team.upper()}（{exc}）")
            continue
        for item in items:
            if item.kind in SCORED_KINDS:
                found.setdefault(item.id, item)
    return sorted(found.values(), key=lambda i: (i.published, i.id)), problems


@dataclass
class ScoringRun:
    scored: int = 0
    refused: int = 0
    errors: int = 0
    failed: int = 0  # requests that did not get through; those articles wait
    input_tokens: int = 0
    output_tokens: int = 0
    problems: list[str] = field(default_factory=list)


def score_pending(
    pending: Sequence[NewsItem],
    scorer: Scorer,
    record: Callable[[NewsItem, Scored], None],
    *,
    limit: int | None = None,
) -> ScoringRun:
    """Score the articles waiting, recording each answer as it comes."""
    run = ScoringRun()
    for item in list(pending)[: limit if limit is not None else len(pending)]:
        try:
            scored = scorer.score(item)
        except ScorerUnavailable:
            raise  # no way through: the run stops and every article waits
        except Exception as exc:  # noqa: BLE001 - one failed request must not stop the rest
            run.failed += 1
            run.problems.append(f"{item.id}: {type(exc).__name__}: {exc}"[:200])
            if run.failed >= 3 and run.scored == 0:
                break  # the service is down or the key is wrong: try again next run
            continue
        record(item, scored)
        run.input_tokens += scored.input_tokens
        run.output_tokens += scored.output_tokens
        if scored.status == "ok":
            run.scored += 1
        elif scored.status == "refused":
            run.refused += 1
        else:
            run.errors += 1
    return run


#: USD per million tokens, input and output (Claude API list prices, 2026-11).
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


def cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    price = PRICES.get(model)
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1e6


# --- a team's index ------------------------------------------------------------------


@dataclass(frozen=True)
class Counted:
    """One article's effect on one team, as it counts at a moment."""

    news_id: str
    team: str
    category: str
    points: float  # as scored
    weight: float  # what age leaves of it
    published: datetime
    summary: str

    @property
    def value(self) -> float:
        return self.points * self.weight


@dataclass(frozen=True)
class ScoredArticle:
    """An article with its reading, as the index reads them from the archive."""

    news_id: str
    published: datetime
    first_seen: datetime
    reading: Reading


def team_index(
    articles: Iterable[ScoredArticle], team: str, at: datetime
) -> tuple[float, list[Counted]]:
    """A team's index at ``at``, and the articles that make it up (largest first)."""
    best: dict[str, Counted] = {}
    for article in articles:
        if article.first_seen > at or article.reading.availability_only:
            continue
        age = at - article.published
        if age < timedelta(0) or age > WINDOW:
            continue
        weight = 0.5 ** (age / HALF_LIFE)
        for effect in article.reading.effects:
            if effect.team != team or effect.points == 0:
                continue
            counted = Counted(
                article.news_id,
                team,
                effect.category,
                effect.points,
                weight,
                article.published,
                article.reading.summary,
            )
            held = best.get(effect.category)
            if held is None or abs(counted.value) > abs(held.value):
                best[effect.category] = counted
    parts = sorted(best.values(), key=lambda c: -abs(c.value))
    total = sum(c.value for c in parts)
    return max(-CAP, min(CAP, total)), parts


def game_signal(
    articles: Sequence[ScoredArticle], home: str, away: str, at: datetime
) -> tuple[float, float, float]:
    """(home index, away index, home minus away) at ``at``."""
    h, _ = team_index(articles, home, at)
    a, _ = team_index(articles, away, at)
    return h, a, h - a


def reading_to_json(reading: Reading) -> str:
    return json.dumps(
        {
            "summary_zh": reading.summary,
            "is_new": reading.is_new,
            "availability_only": reading.availability_only,
            "effects": [
                {
                    "team": e.team,
                    "category": e.category,
                    "points": e.points,
                    "intensity": e.intensity,
                    "confidence": e.confidence,
                    "reason": e.reason,
                }
                for e in reading.effects
            ],
        },
        ensure_ascii=False,
    )


def pending_json(items: Sequence[NewsItem], model_name: str) -> str:
    """The articles waiting, for a scorer outside this tool (``morale import`` takes the answers)."""
    return json.dumps(
        {
            "scorer": model_name,
            "rubric": RUBRIC,
            "schema": ANSWER_SCHEMA,
            "articles": [{"id": item.id, "text": article_text(item)} for item in items],
        },
        ensure_ascii=False,
        indent=1,
    )


def parse_import(text: str) -> dict[str, Reading]:
    """Answers given outside this tool: {"answers": {article id: answer object}}."""
    data = json.loads(text)
    answers = data.get("answers") if isinstance(data, Mapping) else None
    if not isinstance(answers, Mapping):
        raise AnswerError('expected {"answers": {article id: answer}}')
    return {str(key): parse_answer(json.dumps(value)) for key, value in answers.items()}


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


# --- at a scan ------------------------------------------------------------------------

#: A game is recorded from this long before tip-off ...
EARLIEST = timedelta(hours=36)
#: ... to this long before.
LATEST = timedelta(hours=1)
#: The scan report's heading.
HEADING = "## 新闻士气（AI 打分，只记录，不建议下注）"


def in_window(start: datetime, now: datetime) -> bool:
    return now + LATEST <= start <= now + EARLIEST


@dataclass(frozen=True)
class MoraleCall:
    """A game's two indexes as one scan recorded them."""

    game: Any  # nbapoly.polymarket.Game
    start: datetime
    taken_at: datetime
    home_index: float
    away_index: float
    polymarket: float  # Polymarket's home margin
    draftkings: float | None
    home_parts: tuple[Counted, ...]
    away_parts: tuple[Counted, ...]

    @property
    def signal(self) -> float:
        """Home index minus away index: the points of home margin the news is said to be worth."""
        return self.home_index - self.away_index

    def articles_json(self) -> str:
        def part(c: Counted) -> dict[str, Any]:
            return {
                "id": c.news_id,
                "category": c.category,
                "points": c.points,
                "weight": round(c.weight, 4),
                "summary": c.summary,
            }

        return json.dumps(
            {
                "home": [part(c) for c in self.home_parts],
                "away": [part(c) for c in self.away_parts],
            },
            ensure_ascii=False,
        )


#: The news must have been read this recently for an index to be recorded.
FRESH = timedelta(hours=3)


def whole(now: datetime, waiting_articles: int, collected_at: datetime | None) -> bool:
    """Whether the indexes at ``now`` have all the news in them: it was last read
    (``collected_at``) within :data:`FRESH`, and no article waits to be scored."""
    return not waiting_articles and collected_at is not None and now - collected_at <= FRESH


def make_calls(
    games: Iterable[Any],
    articles: Sequence[ScoredArticle],
    now: datetime,
    called: Iterable[str] = (),
    *,
    waiting_articles: int = 0,
    collected_at: datetime | None = None,
) -> tuple[list[MoraleCall], int]:
    """Record every game in the window, not recorded before, whose Polymarket main spread reads.

    ``games`` are the scan's :class:`nbapoly.scan.GameScan`. An index is only
    recorded whole: nothing is recorded while articles that could count wait
    to be scored (``waiting_articles``), or when the news was last read
    (``collected_at``) more than :data:`FRESH` before. Returns the calls and
    how many games in the window wait for a later scan.
    """
    ready = whole(now, waiting_articles, collected_at)
    done = set(called)
    calls: list[MoraleCall] = []
    waiting = 0
    for scanned in sorted(games, key=lambda g: (g.start or now, g.game.slug)):
        slug = scanned.game.slug
        if slug in done or scanned.start is None or not in_window(scanned.start, now):
            continue
        if not ready or scanned.model is None or scanned.margin_gap is None:
            waiting += 1
            continue
        if scanned.line is not None and scanned.line.home_spread is not None:
            book = -scanned.line.home_spread
        else:
            book = scanned.model.mu_home - scanned.model.mu_away
        home, home_parts = team_index(articles, scanned.game.home, now)
        away, away_parts = team_index(articles, scanned.game.away, now)
        calls.append(
            MoraleCall(
                scanned.game,
                scanned.start,
                now,
                home,
                away,
                book + scanned.margin_gap,
                book if scanned.line is not None else None,
                tuple(home_parts),
                tuple(away_parts),
            )
        )
    return calls, waiting


def _zh(code: str) -> str:
    return BY_CODE[code].zh if code in BY_CODE else code.upper()


def markdown(
    games: Sequence[Any],
    articles: Sequence[ScoredArticle],
    calls: Sequence[MoraleCall],
    earlier: int,
    now: datetime,
    tz: Any,
    *,
    scorer: str,
    waiting_articles: int,
    usage: tuple[int, int, int, int] | None = None,
    collected_at: datetime | None = None,
    problem: str | None = None,
) -> str:
    """The scan report's section: each team's index for the games in the window, and the calls."""
    out = [HEADING, ""]
    out.append(
        "**只记录，不是下注建议。** 除了“自建模型加新闻影响”那条只记模拟盘的规则，不进任何模型。"
        "AI 读每支球队的新闻（ESPN 的报道和长文），"
        "只判断伤病以外的“软”影响（换帅、交易传闻、更衣室矛盾、球员不满等），给出每场比赛的净胜分加减；"
        f"一支球队的指数是最近 {WINDOW.days} 天的新闻按每 {HALF_LIFE.days} 天减半加起来，"
        f"同一类只算最大的一条，最多 ±{CAP:.0f} 分。打分模型：{scorer}。"
    )
    out.append("")
    if problem is not None:
        out += [f"这次没算成：{problem}", ""]
        return "\n".join(out)
    if usage is not None:
        read, ok, tokens_in, tokens_out = usage
        model = scorer.split("/")[0]
        spent = cost(model, tokens_in, tokens_out)
        money = f"，约 {spent:.2f} 美元" if spent is not None else ""
        out += [f"最近 24 小时 AI 读了 {read} 篇（{ok} 篇读成）{money}。", ""]
    if collected_at is None or now - collected_at > FRESH:
        when = (
            "从没读过"
            if collected_at is None
            else f"上次读是 {collected_at.astimezone(tz):%m-%d %H:%M}"
        )
        out += [f"新闻 {FRESH.seconds // 3600} 小时内没有读过（{when}），这次不记录。", ""]
    if waiting_articles:
        out += [
            f"还有 {waiting_articles} 篇最近 {WINDOW.days} 天的新闻没打分"
            "（没有 API key，或这次请求没成功），这次不记录，等打完分再记。",
            "",
        ]
    rows = []
    for scanned in sorted(games, key=lambda g: (g.start or now, g.game.slug)):
        if scanned.start is None or not in_window(scanned.start, now):
            continue
        home, home_parts = team_index(articles, scanned.game.home, now)
        away, away_parts = team_index(articles, scanned.game.away, now)
        if not home_parts and not away_parts:
            continue
        reasons = [
            f"{_zh(c.team)}：{c.summary}（{CATEGORIES.get(c.category, c.category)} {c.value:+.1f}）"
            for c in (*away_parts, *home_parts)
        ]
        rows.append(
            f"| {_zh(scanned.game.away)} @ {_zh(scanned.game.home)} "
            f"| {scanned.start.astimezone(tz):%m-%d %H:%M} | {away:+.1f} | {home:+.1f} "
            f"| {home - away:+.1f} | {'；'.join(reasons)} |"
        )
    if rows:
        out += [
            "| 比赛 | 开赛 | 客队指数 | 主队指数 | 主队净胜分加减 | 新闻 |",
            "|---|---|---|---|---|---|",
            *rows,
            "",
        ]
    else:
        out += ["开赛前 36 小时内的比赛，两队最近都没有算分的新闻。", ""]
    if calls:
        out += [f"这次新记录 {len(calls)} 场。", ""]
    if earlier:
        out += [f"之前已记录 {earlier} 场（每场只记一次）。", ""]
    out.append(
        "每场比赛只记一次：开赛前 36 到 1 小时之间，第一次能读出 Polymarket 让分主盘、"
        "而且可能算进去的新闻都已打完分的那次扫描。几周后按 docs/preregistration/news-morale.md "
        "检验它能不能预见盘口走势或赛果。"
    )
    return "\n".join(out)
