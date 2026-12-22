import json
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fakes import FakeEspn
from samples import espn_article
from test_cli import run_with, scan_inputs

from nbapoly import Store, morale
from nbapoly.espn import NewsItem
from nbapoly.http import BlockedHost, HttpError
from nbapoly.morale import (
    AnswerError,
    ClaudeScorer,
    Effect,
    GlmScorer,
    Reading,
    Scored,
    ScoredArticle,
    parse_answer,
    team_index,
)


def answer(*effects, availability_only=False, summary="火箭主帅下课"):
    return json.dumps(
        {
            "summary_zh": summary,
            "is_new": True,
            "availability_only": availability_only,
            "effects": [
                {"team": t, "category": c, "points": p, "intensity": 2, "confidence": 0.7,
                 "reason": "r"}
                for t, c, p in effects
            ],
        }
    )  # fmt: skip


def test_an_answer_is_read_and_kept_in_range():
    reading = parse_answer(
        answer(
            ("hou", "coach_change", -6.0), ("hou", "locker_room", 1.0), ("phx", "motivation", 0.5)
        )
    )
    assert reading.summary == "火箭主帅下课"
    # Points are kept within 4 either way; a second effect on the same team is dropped.
    assert [(e.team, e.category, e.points) for e in reading.effects] == [
        ("hou", "coach_change", -4.0),
        ("phx", "motivation", 0.5),
    ]


def test_news_only_about_who_can_play_counts_for_nothing():
    reading = parse_answer(answer(("hou", "other", -1.0), availability_only=True))
    assert reading.availability_only and reading.effects == ()


@pytest.mark.parametrize(
    "text",
    ["not json", "[]", answer(("xyz", "other", 1.0)), answer(("hou", "vibes", 1.0)), "{}"],
)
def test_an_answer_out_of_bounds_is_an_error(text):
    with pytest.raises(AnswerError):
        parse_answer(text)


T = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)


def scored(news_id, days_ago, *effects, seen_hours_after=1.0):
    published = T - timedelta(days=days_ago)
    reading = Reading("摘要", True, False, tuple(Effect(t, c, p, 2, 0.8) for t, c, p in effects))
    return ScoredArticle(news_id, published, published + timedelta(hours=seen_hours_after), reading)


def test_a_team_index_halves_every_three_days_and_counts_a_category_once():
    articles = [
        scored("1", 0.0, ("hou", "coach_change", -2.0)),
        scored("2", 3.0, ("hou", "coach_change", -3.0)),  # older: worth -1.5 now
        scored("3", 3.0, ("hou", "locker_room", -1.0), ("phx", "motivation", 1.0)),
        scored("4", 8.0, ("hou", "trade_request", -4.0)),  # older than a week
    ]
    index, parts = team_index(articles, "hou", T + timedelta(hours=2))
    assert [p.news_id for p in parts] == ["1", "3"]
    assert index == pytest.approx(-2.0 * 0.5 ** (2 / 72) - 0.5 * 0.5 ** (2 / 72))
    assert team_index(articles, "phx", T + timedelta(hours=2))[0] == pytest.approx(
        0.5 * 0.5 ** (2 / 72)
    )


def test_an_article_counts_only_once_it_was_seen_and_the_index_is_capped():
    late = [scored("1", 0.0, ("hou", "other", -3.0), seen_hours_after=5.0)]
    assert team_index(late, "hou", T + timedelta(hours=2)) == (0.0, [])
    many = [scored(str(i), 0.0, ("hou", c, 3.0)) for i, c in enumerate(morale.CATEGORIES)]
    assert team_index(many, "hou", T + timedelta(hours=2))[0] == morale.CAP


class FakeMessages:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        step = self.responses.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


def response(text, stop_reason="end_turn"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking="..."), SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=100, output_tokens=40, cache_read_input_tokens=1500,
                              cache_creation_input_tokens=0),
    )  # fmt: skip


ITEM = NewsItem("1", "HeadlineNews", "Rockets fire coach", T, "Description", None, ("hou",))


def test_the_scorer_asks_one_fixed_model_for_the_fixed_format():
    messages = FakeMessages(
        response(answer(("hou", "coach_change", -1.5))),
        response("", "refusal"),
        response('{"summary_zh"', "max_tokens"),
        response("not json"),
    )
    scorer = ClaudeScorer(client=SimpleNamespace(messages=messages))
    first = scorer.score(ITEM)
    assert first.status == "ok" and first.reading.effects[0].points == -1.5
    assert (first.input_tokens, first.output_tokens) == (1600, 40)
    request = messages.requests[0]
    assert request["model"] == "claude-opus-5-5"
    assert request["output_config"]["format"]["schema"] == morale.ANSWER_SCHEMA
    assert "fallbacks" not in request and "temperature" not in request
    assert "Rockets fire coach" in request["messages"][0]["content"]
    assert [scorer.score(ITEM).status for _ in range(3)] == ["refused", "error", "error"]
    assert scorer.name == "claude-opus-5-5/rubric-1"


def test_without_a_key_claude_scores_nothing(monkeypatch):
    monkeypatch.delenv(morale.CLAUDE_KEY_VARIABLE, raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(morale.ScorerUnavailable, match=morale.CLAUDE_KEY_VARIABLE):
        ClaudeScorer()


@pytest.mark.parametrize(
    ("own", "general", "used"),
    [
        ("own-key", None, "own-key"),
        ("own-key", "general-key", "own-key"),
        (None, "general-key", "general-key"),
    ],
)
def test_claude_takes_its_own_key_first(monkeypatch, own, general, used):
    made = []
    fake = SimpleNamespace(Anthropic=lambda **kwargs: made.append(kwargs) or SimpleNamespace())
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    for name, value in ((morale.CLAUDE_KEY_VARIABLE, own), ("ANTHROPIC_API_KEY", general)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    ClaudeScorer()
    assert made[0]["api_key"] == used


class FakeGlm:
    """Zhipu's chat completions: answers each request with the next scripted step."""

    def __init__(self, *steps):
        self.steps = list(steps)
        self.requests = []

    def post(self, url, body):
        self.requests.append((url, body))
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


def glm_answer(text, finish="stop"):
    return {
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "message": {"role": "assistant", "content": text, "reasoning_content": "..."},
            }
        ],
        "usage": {"prompt_tokens": 1700, "completion_tokens": 900, "total_tokens": 2600},
    }


def test_glm_is_asked_through_the_coding_plan_with_thinking_at_max(monkeypatch):
    monkeypatch.delenv(morale.GLM_URL_VARIABLE, raising=False)
    glm = FakeGlm(
        glm_answer(answer(("hou", "coach_change", -1.5))),
        glm_answer("```json\n" + answer() + "\n```"),
        glm_answer("", "sensitive"),
        glm_answer('{"summary_zh": "', "length"),
        glm_answer("not json"),
    )
    scorer = GlmScorer(client=glm)
    first = scorer.score(ITEM)
    assert first.status == "ok" and first.reading.effects[0].points == -1.5
    assert (first.input_tokens, first.output_tokens) == (1700, 900)
    url, body = glm.requests[0]
    assert url == "https://open.bigmodel.cn/api/coding/paas/v4/chat/completions"
    assert body["model"] == "glm-5.3-flash" == morale.DEFAULT_MODEL
    assert body["thinking"] == {"type": "enabled"} and body["reasoning_effort"] == "max"
    assert body["response_format"] == {"type": "json_object"}
    system, user = body["messages"]
    assert system["role"] == "system" and system["content"].startswith(morale.RUBRIC)
    assert json.dumps(morale.ANSWER_SCHEMA, ensure_ascii=False) in system["content"]
    assert user["role"] == "user" and "Rockets fire coach" in user["content"]
    assert scorer.name == "glm-5.3-flash/rubric-1" and not scorer.metered
    assert [scorer.score(ITEM).status for _ in range(4)] == ["ok", "refused", "error", "error"]


def test_glm_without_a_way_through_stops_the_run_and_every_article_waits():
    blocked = GlmScorer(client=FakeGlm(BlockedHost("open.bigmodel.cn is blocked", status=403)))
    kept = []
    with pytest.raises(morale.ScorerUnavailable, match="open.bigmodel.cn"):
        morale.score_pending([ITEM] * 5, blocked, lambda i, s: kept.append(i))
    assert kept == []
    refused_key = HttpError("HTTP 401", status=401, body='{"error": {"code": "1000"}}')
    with pytest.raises(morale.ScorerUnavailable, match=morale.GLM_KEY_VARIABLE):
        GlmScorer(client=FakeGlm(refused_key)).score(ITEM)


def test_glm_content_review_is_a_refusal_and_other_errors_name_their_code():
    review = HttpError("HTTP 400", status=400, body='{"error": {"code": "1301"}}')
    assert GlmScorer(client=FakeGlm(review)).score(ITEM).status == "refused"
    other = HttpError("HTTP 400", status=400, body='{"error": {"code": "1214"}}')
    with pytest.raises(HttpError, match="1214"):
        GlmScorer(client=FakeGlm(other)).score(ITEM)
    hiccup = GlmScorer(client=FakeGlm(glm_answer("", "network_error")))
    run = morale.score_pending([ITEM], hiccup, lambda i, s: pytest.fail("nothing to record"))
    assert run.failed == 1 and run.scored == 0


def test_glm_key_and_endpoint_come_from_the_environment(monkeypatch):
    monkeypatch.setenv(morale.GLM_KEY_VARIABLE, "zk")
    monkeypatch.setenv(morale.GLM_URL_VARIABLE, morale.GLM_METERED_URL + "/")
    metered = GlmScorer()
    assert metered.client.session.headers["Authorization"] == "Bearer zk"
    assert metered.url == "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    assert metered.metered
    monkeypatch.delenv(morale.GLM_KEY_VARIABLE)
    monkeypatch.delenv(morale.GLM_URL_VARIABLE)
    plan = GlmScorer()
    # No key here: the cloud environment's proxy adds it as a network secret.
    assert "Authorization" not in plan.client.session.headers
    assert plan.url == morale.GLM_CODING_URL + "/chat/completions"


def test_the_model_names_the_service(monkeypatch):
    assert isinstance(morale.make_scorer(), GlmScorer)
    monkeypatch.setenv(morale.CLAUDE_KEY_VARIABLE, "k")
    fake = SimpleNamespace(Anthropic=lambda **kwargs: SimpleNamespace())
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    assert isinstance(morale.make_scorer("claude-opus-5-5"), ClaudeScorer)


def test_scoring_stops_when_the_service_is_down():
    class Down:
        name = "x"

        def score(self, item):
            raise ConnectionError("down")

    kept = []
    run = morale.score_pending([ITEM] * 10, Down(), lambda i, s: kept.append(i))
    assert run.failed == 3 and run.scored == 0 and kept == []


def test_collect_reads_the_league_and_every_team_and_keeps_reporting_and_stories():
    feeds = {
        None: [espn_article(1, "League news", "2026-12-06T05:00:00Z", teams=(10,))],
        "hou": [
            espn_article(2, "Rockets story", "2026-12-06T04:00:00Z", kind="Story", teams=(10,)),
            espn_article(3, "Rockets recap", "2026-12-06T03:00:00Z", kind="Recap", teams=(10,)),
            espn_article(1, "League news", "2026-12-06T05:00:00Z", teams=(10,)),
        ],
    }
    espn = FakeEspn(news=feeds, news_errors={"lal": HttpError("lal feed down")})
    items, problems = morale.collect(espn)
    assert espn.news_asked[0] is None and len(espn.news_asked) == 31
    assert [item.id for item in items] == ["2", "1"]
    assert len(problems) == 1 and "LAL" in problems[0]


def test_the_archive_keeps_what_was_seen_first_and_what_waits(tmp_path):
    with Store(tmp_path / "scan.sqlite") as store:
        assert store.record_morale_news([ITEM], T) == 1
        rewritten = NewsItem("1", "HeadlineNews", "Rewritten", T, None, None, ("hou",))
        assert store.record_morale_news([rewritten], T + timedelta(hours=1)) == 0
        old = NewsItem("2", "Story", "Old", T - timedelta(days=9), None, None, ("phx",))
        store.record_morale_news([old], T)
        waiting = store.morale_pending("s", T - morale.WINDOW)
        assert [(i.id, i.headline) for i in waiting] == [("1", "Rockets fire coach")]
        assert store.morale_pending("s", T - morale.WINDOW, seen_by=T - timedelta(hours=1)) == []
        reading = parse_answer(answer(("hou", "coach_change", -1.5)))
        store.record_morale_score("1", "s", T, Scored("ok", reading, "{}", 1600, 40))
        assert store.morale_pending("s", T - morale.WINDOW) == []
        (article,) = store.morale_articles("s", T - morale.WINDOW)
        assert article.first_seen == T and article.reading.effects[0].points == -1.5
        assert store.morale_usage("s", T - timedelta(hours=1)) == (1, 1, 1600, 40)
        store.record_morale_collection(T, 213, 5, ["LAL（down）"])
        assert store.last_morale_collection(T + timedelta(hours=1)) == (T, 213, ["LAL（down）"])
        assert store.last_morale_collection(T - timedelta(hours=1)) is None


# --- through the command line --------------------------------------------------------------

ROCKETS_COACH = espn_article(
    50700001,
    "Rockets fire head coach after 3-15 start",
    "2026-12-06T06:00:00Z",
    teams=(10,),
    description="Houston dismissed its head coach on Saturday.",
)


def test_news_is_collected_scored_elsewhere_and_recorded_with_the_game(tmp_path, monkeypatch):
    blocked = BlockedHost("open.bigmodel.cn is blocked by the network policy", status=403)
    monkeypatch.setattr(morale, "make_scorer", lambda model: GlmScorer(model, FakeGlm(blocked)))
    db = str(tmp_path / "scan.sqlite")
    source, espn = scan_inputs(news={None: [ROCKETS_COACH], "hou": [ROCKETS_COACH]})
    # Before any news was read, nothing is recorded.
    status, text = run_with(["scan", "--db", db, "--morale"], source, espn)
    assert status == 0 and "新闻 3 小时内没有读过" in text
    status, text = run_with(["morale", "collect", "--db", db], source, espn)
    assert status == 0 and "其中 1 篇是新的" in text
    status, text = run_with(["morale", "score", "--db", db], source, espn)
    assert status == 0 and "这次没有打分：连不上 open.bigmodel.cn" in text
    status, text = run_with(["scan", "--db", db, "--morale"], source, espn)
    assert "还有 1 篇最近 7 天的新闻没打分" in text
    status, text = run_with(["morale", "pending", "--db", db], source, espn)
    pending = json.loads(text)
    assert [a["id"] for a in pending["articles"]] == ["50700001"]
    answers = tmp_path / "answers.json"
    answers.write_text(
        json.dumps({"answers": {"50700001": json.loads(answer(("hou", "coach_change", -1.5)))}})
    )
    scorer = morale.scorer_name()
    status, text = run_with(
        ["morale", "import", str(answers), "--db", db, "--scorer", scorer], source, espn
    )
    assert "读入 1 篇" in text
    status, text = run_with(["scan", "--db", db, "--morale"], source, espn)
    section = text.split(morale.HEADING, 1)[1]
    assert "| 太阳 @ 火箭 |" in section and "火箭主帅下课" in section
    assert "这次新记录 1 场" in section
    with Store(db) as store:
        (call,) = store.morale_calls(scorer).values()
    assert call["home_index"] == pytest.approx(-1.5 * 0.5 ** (2 / 72))
    assert call["away_index"] == 0.0


def test_the_morale_test_waits_for_enough_games(tmp_path):
    db = str(tmp_path / "scan.sqlite")
    Store(db).close()
    status, text = run_with(["morale", "test", "--db", db], *scan_inputs())
    assert status == 0
    assert "信号不为 0 的比赛不到 60 场" in text


def test_glm_scores_the_waiting_news_on_the_plan(tmp_path, monkeypatch):
    glm = FakeGlm(glm_answer(answer(("hou", "coach_change", -1.5))))
    monkeypatch.setattr(morale, "make_scorer", lambda model: GlmScorer(model, glm))
    db = str(tmp_path / "scan.sqlite")
    source, espn = scan_inputs(news={None: [ROCKETS_COACH], "hou": [ROCKETS_COACH]})
    run_with(["morale", "collect", "--db", db], source, espn)
    status, text = run_with(["morale", "score", "--db", db], source, espn)
    assert status == 0 and "读成 1 篇" in text and "用的是 Coding Plan 额度" in text
    with Store(db) as store:
        assert store.morale_pending(morale.scorer_name(), T - timedelta(days=7)) == []
