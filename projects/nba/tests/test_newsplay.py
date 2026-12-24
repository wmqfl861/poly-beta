import json
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pytest
from test_liveplayers import AWAY, GAME_ROW, HOME, NOW, USUAL, Chances, Context

from nbapoly import BlockedHost, HttpError, Store, liveplayers, newsplay
from nbapoly.espn import Injury, NewsItem
from nbapoly.minutes import Candidate
from nbapoly.morale import ScorerUnavailable

START = GAME_ROW.start  # 2026-12-06 20:00 UTC, a Sunday 15:00 in New York
DAY = date(2026, 12, 6)


def injury(**fields):
    values = dict(team="hou", athlete_id="star", name="STAR", status="Out")
    values.update(fields)
    return Injury(**values)


def article(id_, hours_before, headline="STAR expected back Sunday", athletes=(("star", "STAR"),)):
    return NewsItem(
        id_, "HeadlineNews", headline, NOW - timedelta(hours=hours_before), "", None, (), athletes
    )


def evidence(state="questionable", since=None, pieces=None, usual=30.0):
    pieces = (
        pieces
        if pieces is not None
        else (
            newsplay.espn_piece(injury(updated=NOW - timedelta(hours=30), comment="Out again.")),
            newsplay.article_piece(article("a1", 20)),
        )
    )
    return newsplay.Evidence(
        athlete="star",
        name="STAR",
        team="hou",
        game=GAME_ROW,
        state=state,
        reason="injury",
        since=since,
        missed=9,
        usual=usual,
        pieces=tuple(pieces),
    )


def ok(verdict, basis=("a1",), **fields):
    return newsplay.Read("ok", verdict=verdict, basis=tuple(basis), reason="理由", **fields)


# --- reading the answer ---------------------------------------------------------------


def test_an_answer_is_read_from_json_with_its_minutes():
    read = newsplay.parse_read(
        '```json\n{"verdict": "likely", "minutes": 20, "basis": ["espn"], "reason": "预计复出"}\n```'
    )
    assert (read.verdict, read.minutes, read.limited, read.basis) == (
        "likely",
        20.0,
        False,
        ("espn",),
    )
    assert read.reason == "预计复出"
    limited = newsplay.parse_read('{"verdict": "plays", "minutes": "limited", "basis": []}')
    assert limited.minutes is None and limited.limited
    assert newsplay.parse_read('{"verdict": "plays", "minutes": "18"}').minutes == 18.0
    assert newsplay.parse_read('{"verdict": "plays", "minutes": 90}').minutes is None
    for bad in ('{"verdict": "maybe"}', "[]", "not json", '{"verdict": "plays", "minutes": "x"}'):
        with pytest.raises(newsplay.ReadError):
            newsplay.parse_read(bad)


# --- what counts ----------------------------------------------------------------------


def test_news_sets_the_chance_unless_there_is_no_word():
    e = evidence()
    assert newsplay.decide(e, None).why == "unread"
    assert newsplay.decide(e, newsplay.Read("refused")).why == "refused"
    assert newsplay.decide(e, ok("no_word", basis=())).chance is None
    # A verdict resting on the official report alone is no news.
    assert newsplay.decide(e, ok("plays", basis=("report",))).why == "no_word"
    d = newsplay.decide(e, ok("likely"))
    assert d.applied and d.chance == newsplay.CHANCES["likely"] and d.why == "news"
    assert d.basis_at == NOW - timedelta(hours=20)
    # No basis given: every piece counts, the newest the time.
    assert newsplay.decide(e, ok("likely", basis=())).basis_at == NOW - timedelta(hours=20)


def test_a_newer_report_that_says_otherwise_stands():
    # The report said "out" after the news said he plays: the report stands.
    after = evidence(state="out", since=NOW - timedelta(hours=10))
    d = newsplay.decide(after, ok("plays"))
    assert d.why == "report_newer" and d.chance is None
    # Said before the news: the news goes first.
    before = evidence(state="out", since=NOW - timedelta(hours=25))
    assert newsplay.decide(before, ok("plays")).chance == newsplay.CHANCES["plays"]
    # One step apart (questionable, expected back) is no contradiction, whenever it came.
    near = evidence(state="questionable", since=NOW - timedelta(hours=10))
    assert newsplay.decide(near, ok("likely")).chance == newsplay.CHANCES["likely"]
    # A report that does not cover the game says nothing either way.
    absent = evidence(state="absent")
    assert newsplay.decide(absent, ok("out")).chance == newsplay.CHANCES["out"]


def test_news_that_says_no_more_than_the_report_leaves_the_models_chance():
    # Questionable and a game-time decision: the model also knows his missed games.
    same = newsplay.decide(evidence(state="questionable"), ok("toss_up"))
    assert (same.why, same.chance, same.applied) == ("agrees", None, False)
    assert newsplay.decide(evidence(state="probable"), ok("likely")).why == "agrees"
    assert newsplay.decide(evidence(state="doubtful"), ok("unlikely")).why == "agrees"
    # A minutes limit is still news.
    limited = newsplay.decide(evidence(state="probable"), ok("likely", minutes=22.0))
    assert (limited.chance, limited.minutes, limited.applied) == (None, 22.0, True)
    assert newsplay.overrides({"star": limited}) == {
        "star": liveplayers.Override(None, 22.0, "likely")
    }
    # "Will play" says more than "available", and anything says more than no list.
    assert newsplay.decide(evidence(state="available"), ok("plays")).why == "news"
    assert newsplay.decide(evidence(state="unlisted"), ok("plays")).why == "news"


def test_a_minutes_limit_caps_him_only_when_he_may_play():
    e = evidence(usual=30.0)
    assert newsplay.decide(e, ok("likely", minutes=20.0)).minutes == 20.0
    limited = newsplay.decide(e, ok("plays", limited=True))
    assert limited.minutes == pytest.approx(newsplay.LIMITED_SHARE * 30.0)
    assert newsplay.decide(e, ok("unlikely", minutes=20.0)).minutes is None


def dated(comment="Star (ankle) is out for Friday's game in Miami.", returns="2026-12-06", **said):
    """ESPN's note on a player ruled out of the game before: it dates his return to this one."""
    said = dict(updated=NOW - timedelta(hours=30), return_date=returns, comment=comment) | said
    return newsplay.espn_piece(injury(**said))


def test_an_estimated_return_date_alone_is_no_news_that_he_plays():
    note = dated()
    assert (note.returns, note.comment) == (
        "2026-12-06",
        "Star (ankle) is out for Friday's game in Miami.",
    )
    e = evidence(state="unsubmitted", pieces=(note,))
    for basis in (("espn",), ("espn", "report"), ()):
        d = newsplay.decide(e, ok("likely", basis=basis))
        assert (d.why, d.verdict, d.chance, d.applied) == ("date_alone", "likely", None, False)
        assert d.basis_at == NOW - timedelta(hours=30)
    assert newsplay.decide(e, ok("plays", basis=("espn",))).why == "date_alone"
    assert newsplay.overrides({"star": d}) == {}
    # The date of a game before this one is no more than that either.
    before = evidence(state="absent", pieces=(dated(returns="2026-12-05"),))
    assert newsplay.decide(before, ok("likely", basis=("espn",))).why == "date_alone"
    # A minutes limit in it still counts, and a probable player is still what the report says.
    limited = newsplay.decide(e, ok("likely", basis=("espn",), minutes=20.0))
    assert (limited.why, limited.chance, limited.minutes) == ("date_alone", None, 20.0)
    probable = evidence(state="probable", pieces=(note,))
    assert newsplay.decide(probable, ok("likely", basis=("espn",))).why == "agrees"


def test_a_note_that_speaks_of_the_game_itself_is_news():
    def decided(verdict, *pieces, basis=("espn",)):
        return newsplay.decide(
            evidence(state="unsubmitted", pieces=pieces), ok(verdict, basis=basis)
        )

    # Its words name the day of this game, a Sunday.
    sunday = dated("Star, out for Friday's game, is planning to make his debut Sunday.")
    assert decided("likely", sunday).chance == newsplay.CHANCES["likely"]
    # A news report says it too, or he is read from a note without a date.
    report = newsplay.article_piece(article("a1", 20))
    assert decided("likely", dated(), report, basis=("espn", "a1")).why == "news"
    assert decided("likely", dated(), report, basis=()).why == "news"
    assert decided("likely", dated(returns=None)).why == "news"
    # The date says he may be back: it leaves the game open, or puts him out of it.
    assert decided("toss_up", dated()).chance == newsplay.CHANCES["toss_up"]
    assert decided("out", dated(returns="2026-12-08")).chance == newsplay.CHANCES["out"]


def test_the_reader_is_shown_the_return_date_as_before():
    note = dated()
    assert note.text == (
        "ESPN injury note, updated Fri 2026-12-04 21:00 ET: status Out; estimated return "
        '2026-12-06. "Star (ankle) is out for Friday\'s game in Miami."'
    )
    # What it is compared with is not part of what is read: a reading kept still counts.
    bare = replace(note, returns=None, comment="")
    assert evidence(pieces=(note,)).digest() == evidence(pieces=(bare,)).digest()


def test_the_chances_follow_the_official_statuses_order():
    order = ["out", "unlikely", "toss_up", "likely", "plays"]
    chances = [newsplay.CHANCES[v] for v in order]
    assert chances == sorted(chances)
    assert [newsplay.RANK[v] for v in order] == list(range(5))
    assert set(newsplay.STATUS_VERDICT.values()) <= set(order)


# --- whom to read about --------------------------------------------------------------


def test_regulars_with_news_on_whether_they_play_are_read():
    late = NOW - timedelta(days=5)
    old = [article("a0", 100)]
    assert newsplay.wanted("questionable", "injury", 30.0, injury(), [], DAY, NOW)
    assert newsplay.wanted("questionable", "injury", 30.0, None, old, DAY, NOW)
    assert not newsplay.wanted("questionable", "injury", 30.0, None, [], DAY, NOW)
    assert not newsplay.wanted("questionable", "injury", 12.0, injury(), old, DAY, NOW)
    assert not newsplay.wanted("questionable", "g_league", 30.0, injury(), old, DAY, NOW)
    assert not newsplay.wanted("out", "injury", 30.0, injury(out_for_season=True), old, DAY, NOW)
    # A news report of the last 72 hours, whatever the report says.
    assert newsplay.wanted("unlisted", None, 30.0, None, [article("a1", 20)], DAY, NOW)
    # Out on ESPN's list: only when he may be back for this game.
    assert not newsplay.wanted(
        "out", "injury", 30.0, injury(return_date="2026-12-20"), [], DAY, NOW
    )
    assert newsplay.wanted("out", "injury", 30.0, injury(return_date="2026-12-06"), [], DAY, NOW)
    assert newsplay.wanted("out", "injury", 30.0, injury(game_time=True), [], DAY, NOW)
    assert newsplay.wanted("absent", None, 30.0, injury(status="Day-To-Day"), [], DAY, NOW)
    assert late < NOW


def test_the_evidence_names_the_game_the_report_and_the_news_but_not_the_scan_time():
    e = evidence(since=datetime(2026, 12, 5, 22, 30, tzinfo=timezone.utc))
    text = e.text()
    assert "Game: Phoenix Suns at Houston Rockets, tip-off Sun 2026-12-06 15:00 ET." in text
    assert "His team's games in a row he has missed: 9." in text
    assert "questionable (injury), since the report made Sat 2026-12-05 17:30 ET." in text
    assert (
        '[id espn] ESPN injury note, updated Fri 2026-12-04 21:00 ET: status Out. "Out again."'
        in text
    )
    assert "[id a1] ESPN news report, published Sat 2026-12-05 07:00 ET: STAR expected back" in text
    assert e.digest() == evidence(since=e.since).digest()
    assert e.digest() != evidence(since=e.since, pieces=e.pieces[:1]).digest()
    assert evidence(state="absent").report_text() == "it does not cover this game yet."
    assert "does not name him" in evidence(state="unlisted").report_text()


def test_articles_name_him_by_tag_or_by_name_within_the_week():
    tagged = article("a1", 20)
    named = article("a2", 30, headline="Rockets say STAR will play", athletes=())
    other = article("a3", 10, headline="Suns win", athletes=(("x", "X"),))
    stale = article("a4", 24 * 8)
    future = article("a5", -1)
    found = newsplay.naming([future, stale, other, named, tagged], "star", "STAR", NOW)
    assert [a.id for a in found] == ["a2", "a1"]


class Report:
    def __init__(self, made):
        self.made = made


class Reports:
    """A report knowledge whose listing for the star changes over time."""

    def __init__(self, said):
        self.said = said  # (made, state) oldest first
        self.reports = [Report(made) for made, _ in said]

    def listing(self, game, team, moment):
        state = None
        for made, said in self.said:
            if made <= moment - timedelta(minutes=15):
                state = said
        if state is None:
            return "absent", {}
        if state == "unsubmitted":
            return "unsubmitted", {}
        return "listed", ({} if state == "unlisted" else {"star": (state, "injury")})


def test_a_status_is_dated_from_the_first_report_in_a_row_to_give_it():
    t = [NOW - timedelta(hours=h) for h in (30, 20, 10, 5)]
    knowledge = Reports(
        [(t[0], "out"), (t[1], "questionable"), (t[2], "questionable"), (t[3], "questionable")]
    )
    assert newsplay.status(knowledge, GAME_ROW, "hou", "star", NOW) == (
        "questionable",
        "injury",
        t[1],
    )
    knowledge = Reports([(t[0], "out"), (t[1], "unsubmitted"), (t[2], "unlisted")])
    assert newsplay.status(knowledge, GAME_ROW, "hou", "star", NOW) == ("unlisted", None, t[2])
    knowledge = Reports([(t[0], "out"), (t[1], "unsubmitted")])
    assert newsplay.status(knowledge, GAME_ROW, "hou", "star", NOW) == ("unsubmitted", None, None)


def test_gather_reads_about_the_regulars_with_news_in_the_window():
    sides = {"hou": HOME, "phx": AWAY}
    context = Context(sides, USUAL)
    context.knowledge.reports = []
    context.knowledge.listing = lambda game, team, moment: (
        "listed",
        {a: (state, "injury") for a, state in sides[team] if state != "unlisted"},
    )
    games = {
        "g": GAME_ROW,
        "later": replace(GAME_ROW, espn_id="live:y", start=NOW + timedelta(hours=40)),
    }
    found = newsplay.gather(
        context,
        games,
        {},
        NOW,
        [injury(comment="Expected back.", updated=NOW - timedelta(hours=5))],
        [article("a1", 20), article("a9", 20, headline="h0 to start", athletes=(("h0", "H0"),))],
    )
    assert list(found) == ["g"]  # the later game is outside the window
    (star, h0) = sorted(found["g"], key=lambda e: e.athlete != "star")
    assert star.state == "questionable" and [p.id for p in star.pieces] == ["espn", "a1"]
    assert h0.athlete == "h0" and [p.id for p in h0.pieces] == ["a9"]


# --- reading at a scan ----------------------------------------------------------------


class FakeReader:
    name = "fake/play-1"

    def __init__(self, verdicts, fail=()):
        self.verdicts = verdicts
        self.fail = set(fail)
        self.asked = []

    def read(self, e):
        self.asked.append(e.athlete)
        if e.athlete in self.fail:
            raise HttpError("open.bigmodel.cn failed after 2 attempts: HTTP 500")
        verdict = self.verdicts.get(e.athlete, "no_word")
        return ok(verdict, basis=[p.id for p in e.pieces] if verdict != "no_word" else [])


def evidence_of(athletes):
    return {
        "g": [
            newsplay.Evidence(a, a.upper(), "hou", GAME_ROW, "questionable", "injury", None, 3,
                              30.0 - i, (newsplay.article_piece(article(f"n{a}", 5, athletes=((a, a),))),))
            for i, a in enumerate(athletes)
        ]
    }  # fmt: skip


def test_readings_are_kept_and_not_read_twice(tmp_path):
    reader = FakeReader({"star": "likely", "h0": "out"})
    with Store(tmp_path / "scan.sqlite") as store:
        first = newsplay.read_news(
            evidence_of(["star", "h0", "h1"]),
            reader=lambda: reader,
            kept=store.news_read,
            keep=store.record_news_read,
            workers=2,
        )
        assert (first.read, first.kept, first.waiting) == (3, 0, 0)
        decisions = first.decisions["g"]
        assert decisions["star"].chance == newsplay.CHANCES["likely"]
        assert decisions["h0"].chance == newsplay.CHANCES["out"]
        assert decisions["h1"].why == "no_word"
        again = newsplay.read_news(
            evidence_of(["star", "h0", "h1"]),
            reader=lambda: reader,
            kept=store.news_read,
            keep=store.record_news_read,
        )
        rows = store.news_reads()
    assert (again.read, again.kept) == (0, 3) and len(reader.asked) == 3
    assert again.decisions["g"]["star"].chance == newsplay.CHANCES["likely"]
    assert {r["verdict"] for r in rows} == {"likely", "out", "no_word"}
    star = next(r for r in rows if r["athlete"] == "star")
    assert json.loads(star["basis"]) == ["nstar"] and "STAR" in star["evidence"]


def test_a_scan_reads_at_most_its_share_and_the_rest_wait():
    reader = FakeReader({"star": "likely"})
    found = newsplay.read_news(
        evidence_of(["star", "h0", "h1"]), reader=lambda: reader, max_reads=2
    )
    assert (found.read, found.waiting) == (2, 1)
    assert reader.asked == ["star", "h0"] or sorted(reader.asked) == ["h0", "star"]
    assert found.decisions["g"]["h1"].why == "unread"


def test_failed_readings_are_counted_and_read_again_later():
    reader = FakeReader({"star": "likely"}, fail=["h0"])
    found = newsplay.read_news(evidence_of(["star", "h0"]), reader=lambda: reader)
    assert (found.read, found.failed, found.waiting) == (1, 1, 1)
    assert "HTTP 500" in found.failure and found.problem is None
    assert found.decisions["g"]["h0"].why == "unread"


def test_without_a_reader_nothing_is_read_and_the_report_stands():
    def unavailable():
        raise ScorerUnavailable("连不上 open.bigmodel.cn（网络没放行）")

    found = newsplay.read_news(evidence_of(["star"]), reader=unavailable)
    assert found.problem.startswith("连不上") and found.decisions["g"]["star"].chance is None
    assert newsplay.read_news({}, reader=unavailable).problem is None  # nothing to read, no reader


# --- the GLM reader -------------------------------------------------------------------


class Client:
    def __init__(self, answer=None, error=None):
        self.answer = answer
        self.error = error
        self.sent = []

    def post(self, url, body):
        self.sent.append((url, body))
        if self.error is not None:
            raise self.error
        return self.answer


def answer(content, finish="stop"):
    return {
        "choices": [{"message": {"content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 800, "completion_tokens": 1200},
    }


def test_the_glm_reader_asks_with_thinking_at_max_in_json_mode():
    client = Client(
        answer('{"verdict": "likely", "minutes": null, "basis": ["a1"], "reason": "r"}')
    )
    reader = newsplay.GlmReader(client=client)
    read = reader.read(evidence())
    url, body = client.sent[0]
    assert url == "https://open.bigmodel.cn/api/coding/paas/v4/chat/completions"
    assert body["model"] == "glm-5.3-flash" and body["reasoning_effort"] == "max"
    assert body["thinking"] == {"type": "enabled"}
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"][0]["content"] == newsplay.INSTRUCTIONS
    assert body["messages"][1]["content"] == evidence().text()
    assert (read.status, read.verdict, read.tokens_in, read.tokens_out) == (
        "ok",
        "likely",
        800,
        1200,
    )
    assert reader.name == "glm-5.3-flash/play-1"


def test_the_glm_reader_keeps_refusals_and_errors_and_stops_when_shut_out():
    refused = newsplay.GlmReader(client=Client(answer("", finish="sensitive"))).read(evidence())
    assert refused.status == "refused"
    review = HttpError("400", status=400, body='{"error": {"code": "1301"}}')
    assert newsplay.GlmReader(client=Client(error=review)).read(evidence()).status == "refused"
    garbled = newsplay.GlmReader(client=Client(answer("no json"))).read(evidence())
    assert garbled.status == "error"
    for error in (BlockedHost("blocked", status=403), HttpError("401", status=401)):
        with pytest.raises(ScorerUnavailable):
            newsplay.GlmReader(client=Client(error=error)).read(evidence())


# --- in the player model --------------------------------------------------------------


def test_a_view_names_the_chance_of_playing_it_was_worked_out_with():
    context = Context({"hou": HOME, "phx": AWAY}, USUAL)
    assert liveplayers.view(context, GAME_ROW, NOW, {}).play == liveplayers.PLAY_VERSION
    assert liveplayers.PLAY_VERSION == "status-1"
    first = liveplayers.view(context, GAME_ROW, NOW, {}, play=liveplayers.FIRST_PLAY)
    assert first.play is None


def test_a_minutes_limit_alone_keeps_the_reports_chance_in_the_view():
    context = Context({"hou": HOME, "phx": AWAY}, USUAL)
    said = {"star": liveplayers.Override(None, 20.0, "likely")}
    v = liveplayers.view(context, GAME_ROW, NOW, {}, play=Chances({"star": 0.9}), news=said)
    star = next(p for p in v.home.players if p.athlete == "star")
    assert (star.chance, star.report_chance, star.usual) == (0.9, 0.9, 20.0)


def test_news_sets_the_chance_and_caps_the_minutes_in_the_view():
    context = Context({"hou": HOME, "phx": AWAY}, USUAL)
    plain = liveplayers.view(context, GAME_ROW, NOW, {}, play=Chances({"star": 0.06}))
    said = {"star": liveplayers.Override(0.933, 24.0, "likely")}
    v = liveplayers.view(context, GAME_ROW, NOW, {}, play=Chances({"star": 0.06}), news=said)
    star = next(p for p in v.home.players if p.athlete == "star")
    assert star.chance == 0.933 and star.report_chance == 0.06 and star.news == "likely"
    assert star.usual == 24.0  # capped from 36
    assert v.margin > plain.margin
    kept = {p["id"]: p for p in json.loads(liveplayers.players_json(v))["home"]["players"]}
    assert (kept["star"]["news"], kept["star"]["report_chance"]) == ("likely", 0.06)
    kept = {p["id"]: p for p in json.loads(liveplayers.players_json(plain))["home"]["players"]}
    assert "news" not in kept["star"]
    assert "新闻：预计会打" in liveplayers._absences(v) and "只看报告 6%" in liveplayers._absences(
        v
    )


def test_the_overrides_are_the_decisions_that_count():
    counted = newsplay.decide(evidence(), ok("likely"))
    quiet = newsplay.decide(evidence(), ok("no_word", basis=()))
    found = newsplay.overrides({"star": counted, "h0": quiet})
    assert found == {"star": liveplayers.Override(newsplay.CHANCES["likely"], None, "likely")}


def test_the_section_shows_what_the_news_said_beside_the_report():
    context = Context({"hou": HOME, "phx": AWAY}, USUAL)
    said = {"star": liveplayers.Override(0.933, None, "likely")}
    v = liveplayers.view(context, GAME_ROW, NOW, {}, play=Chances({"star": 0.06}), news=said)
    decision = newsplay.decide(evidence(), ok("likely"))
    quiet = newsplay.decide(evidence(), ok("no_word", basis=()))
    quiet = quiet.__class__(**{**quiet.__dict__, "athlete": "h0", "name": "H0"})
    same = newsplay.decide(evidence(state="probable"), ok("likely"))
    same = same.__class__(**{**same.__dict__, "athlete": "h1", "name": "H1"})
    readings = newsplay.Readings({"g": {"star": decision, "h0": quiet, "h1": same}}, read=3)

    class Game:
        home, away = "hou", "phx"

    lines = "\n".join(liveplayers.news_markdown({"g": (Game, v)}, readings, timezone.utc))
    assert (
        "这次看了 3 名球员的新闻（新读 3 人）；1 人按新闻定上场概率；1 人新闻和伤病报告同一档，"
        "按报告算；1 人没有这场打不打的新消息，按伤病报告算。" in lines
    )
    assert "| 太阳 @ 火箭 | 火箭 STAR | 出战成疑 | 预计会打 | 93% / 6% | — | 理由 |" in lines
    assert (
        "| 太阳 @ 火箭 | 火箭 H1 | 大概率出战 | 预计会打（和伤病报告同一档，按报告算） |" in lines
    )


def test_the_section_says_when_the_return_date_was_all_there_was():
    context = Context({"hou": HOME, "phx": AWAY}, USUAL)
    v = liveplayers.view(context, GAME_ROW, NOW, {}, play=Chances({"star": 0.24}))
    decision = newsplay.decide(
        evidence(state="unsubmitted", pieces=(dated(),)), ok("likely", basis=("espn",))
    )
    readings = newsplay.Readings({"g": {"star": decision}}, read=1)

    class Game:
        home, away = "hou", "phx"

    lines = "\n".join(liveplayers.news_markdown({"g": (Game, v)}, readings, timezone.utc))
    assert "0 人按新闻定上场概率；1 人只有 ESPN 的预计复出日期，不算新消息，按伤病报告算。" in lines
    assert (
        "| 太阳 @ 火箭 | 火箭 STAR | 球队未交名单 "
        "| 预计会打（只凭 ESPN 的预计复出日期，不算新消息，按报告算） | 24% / 24% | — | 理由 |"
    ) in lines


# --- the chance of playing without news ------------------------------------------------


def candidate(state, missed, usual=30.0, hours=6.0):
    return Candidate("p", "hou", state, None, missed == 0, missed, usual, False, hours)


def test_a_regular_listed_questionable_after_a_long_absence_plays_about_half_the_time():
    # Layer 1 put him at a few per cent; regulars like him played about 6 times in 10.
    assert liveplayers.FIRST_PLAY.chance(candidate("questionable", 9)) < 0.1
    assert 0.45 < liveplayers.PLAY.chance(candidate("questionable", 9)) < 0.8
    assert 0.8 < liveplayers.PLAY.chance(candidate("probable", 9)) < 0.99
    assert liveplayers.PLAY.chance(candidate("out", 0)) < 0.02
    assert liveplayers.PLAY.chance(candidate("unlisted", 0)) > 0.9
    assert liveplayers.PLAY.chance(candidate("unlisted", 12)) < 0.15


def test_the_status_features_put_each_state_in_its_own_columns():
    x = liveplayers.status_features(candidate("questionable", 3, usual=36.0, hours=12.0))
    names = liveplayers.STATUS_FEATURES
    on = {names[i]: v for i, v in enumerate(x) if v}
    assert on == pytest.approx(
        {
            "intercept": 1.0,
            "questionable": 1.0,
            "questionable×missed_last": 1.0,
            "questionable×streak": __import__("math").log1p(3),
            "questionable×usual": 1.0,
            "questionable×missed_last×usual": 1.0,
            "questionable×streak×usual": __import__("math").log1p(3),
            "questionable×hours": 0.5,
        }
    )
    assert len(liveplayers.STATUS_WEIGHTS) == len(names)


def test_an_archive_from_before_gets_the_new_columns_and_keeps_its_rows(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite"
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE player_margins (game TEXT NOT NULL, taken_at TEXT NOT NULL,
            start TEXT NOT NULL, margin REAL NOT NULL, sd REAL NOT NULL,
            home_win REAL NOT NULL, PRIMARY KEY (game, taken_at));
        CREATE TABLE player_totals (game TEXT NOT NULL, moment TEXT NOT NULL,
            home REAL NOT NULL, away REAL NOT NULL, total REAL NOT NULL,
            PRIMARY KEY (game, moment));
        CREATE TABLE player_calls (game TEXT PRIMARY KEY, taken_at TEXT NOT NULL,
            start TEXT NOT NULL, home TEXT NOT NULL, away TEXT NOT NULL, model REAL NOT NULL,
            sd REAL NOT NULL, home_win REAL NOT NULL, polymarket REAL NOT NULL,
            draftkings REAL, b2b REAL NOT NULL, through TEXT, players TEXT NOT NULL);
        INSERT INTO player_margins VALUES ('g', '2026-12-07T06:19:00+00:00',
            '2026-12-08T01:00:00+00:00', 2.5, 14.4, 0.57);
        INSERT INTO player_totals VALUES ('401', '2026-12-01T00:00:00+00:00', 110, 108, 219);
        INSERT INTO player_calls VALUES ('g', '2026-12-07T18:21:19+00:00',
            '2026-12-09T00:00:00+00:00', 'atl', 'bos', -6.5, 14.4, 0.32, -3.8, NULL, 0,
            '2026-12-06', '{}');
        """
    )
    db.commit()
    db.close()
    with Store(path) as store:
        (old,) = store.player_margins()
        assert (old["margin"], old["plain_margin"]) == (2.5, None)
        assert list(store.player_totals().values()) == [(110, 108, 219)]
        assert store.player_totals(liveplayers.PLAY_VERSION) == {}
        assert store.player_calls()["g"]["play"] is None  # made before the play column
        then = datetime(2026, 12, 1, tzinfo=timezone.utc)
        store.record_player_totals(
            [("401", then, 111.0, 107.0, 219.5), ("402", NOW, 100.0, 99.0, 199.0)],
            liveplayers.PLAY_VERSION,
        )
        store.record_player_margins(NOW, [("h", START, 3.0, 14.4, 0.6, 1.0, 0.53)])
        assert store.player_totals(liveplayers.PLAY_VERSION) == {
            ("401", then): (111.0, 107.0, 219.5),
            ("402", NOW): (100.0, 99.0, 199.0),
        }
        # the first layer's points of the same game and moment are kept as they were
        assert store.player_totals() == {("401", then): (110, 108, 219)}
        new = next(row for row in store.player_margins() if row["game"] == "h")
        assert (new["plain_margin"], new["plain_home_win"]) == (1.0, 0.53)
