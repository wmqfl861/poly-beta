from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from test_cli import run_with, scan_inputs
from test_ownmodel import stub_player_model

from nbapoly import Store, cli
from nbapoly.combined import HEADING, add_to_report, markdown, merge, section, team
from nbapoly.liveplayers import RULE as PLAYERS_RULE
from nbapoly.ownmodel import SPREAD_RULE, TOTAL_RULE
from nbapoly.playertotals import RULE as PLAYERS_TOTAL_RULE

BEIJING = ZoneInfo("Asia/Shanghai")
TAKEN = datetime(2026, 12, 18, 14, 38, 13, tzinfo=timezone.utc)
START = datetime(2026, 12, 19, 1, 0, tzinfo=timezone.utc)


def row(game: str, label: str | None, *, ask=0.45, fair=0.5, stake=2.4, pm=-6.2, model=-2.5,
        note="", taken=TAKEN) -> dict:  # fmt: skip
    return {
        "game": game,
        "taken_at": taken.isoformat(timespec="seconds"),
        "start": START.isoformat(timespec="seconds"),
        "polymarket": pm,
        "model": model,
        "note": note or (label or "没有扣掉手续费后优势达到 1% 的让分线"),
        "token_id": None if label is None else f"tok-{game}-{label}",
        "label": label,
        "fair": None if label is None else fair,
        "best_ask": None if label is None else ask,
        "stake": None if label is None else stake,
    }


def test_a_spread_both_rules_bet_on_the_same_team_is_one_pick_marked_as_agreeing():
    calls = {
        SPREAD_RULE: {"nba-phx-mil-2026-12-18": row("nba-phx-mil-2026-12-18", "Bucks +5.5")},
        TOTAL_RULE: {"nba-phx-mil-2026-12-18": row("nba-phx-mil-2026-12-18", None)},
        PLAYERS_RULE: {
            "nba-phx-mil-2026-12-18": row("nba-phx-mil-2026-12-18", "Bucks +4.5", stake=10.0)
        },
    }
    picks, alone = merge(calls, ["nba-phx-mil-2026-12-18"])
    (pick,) = picks
    assert (pick.kind, pick.label, pick.stake, pick.agreement) == (
        "spread",
        "Bucks +5.5",
        2.4,
        "agree",
    )
    assert alone == []
    text = markdown(picks, alone, BEIJING)
    assert "| 太阳 @ 雄鹿 | 12-19 09:00 | 让分 | Bucks +5.5 | 0.45 | 50.0% | 2.40 |" in text
    assert (
        "两个模型一致：球员模型也买了 Bucks +4.5；球员模型算太阳赢 2.5 分，Polymarket 算太阳赢 6.2 分"
        in text
    )
    assert "10.00" not in text  # the stakes are not added up


def test_the_player_model_alone_is_listed_after_and_is_not_a_pick():
    game = "nba-okc-cha-2026-12-18"
    calls = {
        SPREAD_RULE: {game: row(game, None)},
        TOTAL_RULE: {game: row(game, None)},
        PLAYERS_RULE: {game: row(game, "Hornets +2.5", pm=-3.5, model=-0.4)},
    }
    picks, alone = merge(calls, [game])
    assert picks == [] and [r["label"] for r in alone] == ["Hornets +2.5"]
    text = markdown(picks, alone, BEIJING)
    assert "这次新记录的比赛里没有推荐。" in text
    assert (
        "只有球员模型看好、不算推荐的（球员模型的模拟盘照记）：雷霆 @ 黄蜂 Hornets +2.5（卖价 0.45）。"
        in text
    )


def test_totals_and_spreads_only_our_own_model_bet_on_say_why_the_player_model_did_not():
    game = "nba-nyk-was-2026-12-18"
    other = "nba-cle-det-2026-12-18"
    calls = {
        SPREAD_RULE: {other: row(other, "Pistons +1.5")},
        TOTAL_RULE: {game: row(game, "全场大 221.5", pm=219.8, model=224.2)},
        PLAYERS_RULE: {
            game: row(game, None),
            other: row(other, None, note="模型和 Polymarket 差 -2.1 分，不到 3 分"),
        },
        PLAYERS_TOTAL_RULE: {game: row(game, None, note="模型和 Polymarket 差 +3.9 分，不到 4 分")},
    }
    picks, _ = merge(calls, [game, other])
    assert [(p.game, p.kind, p.agreement) for p in picks] == [
        (other, "spread", None),
        (game, "total", None),
    ]
    text = markdown(picks, [], BEIJING)
    assert (
        "只有自建模型：球员模型没下（模型和 Polymarket 差 +3.9 分，不到 4 分）；"
        "球员模型算总分 224.2，Polymarket 算 219.8" in text
    )
    assert "只有自建模型：球员模型没下（模型和 Polymarket 差 -2.1 分，不到 3 分）" in text


def test_a_total_both_rules_bet_on_the_same_side_of_is_one_pick_marked_as_agreeing():
    game = "nba-nyk-was-2026-12-18"
    calls = {
        TOTAL_RULE: {game: row(game, "全场大 221.5", pm=219.8, model=226.2)},
        PLAYERS_RULE: {game: row(game, "Wizards +7.5")},
        PLAYERS_TOTAL_RULE: {game: row(game, "全场大 219.5", stake=10.0, pm=219.8, model=226.2)},
    }
    picks, alone = merge(calls, [game])
    (pick,) = picks
    assert (pick.kind, pick.label, pick.stake, pick.agreement) == (
        "total",
        "全场大 221.5",
        2.4,
        "agree",
    )
    # The spread only the player model bet on is still listed after it.
    assert [r["label"] for r in alone] == ["Wizards +7.5"]
    text = markdown(picks, alone, BEIJING)
    assert (
        "两个模型一致：球员模型也买了 全场大 219.5；球员模型算总分 226.2，Polymarket 算 219.8"
        in text
    )
    # The two start from the same numbers, and the section says so.
    assert "一致只说明差得多，不是多一份证据" in text
    under = {**calls, PLAYERS_TOTAL_RULE: {game: row(game, "全场小 223.5")}}
    ((pick,), _) = merge(under, [game])
    assert pick.agreement == "odds"


def test_a_total_only_the_player_model_bet_on_is_listed_after():
    game = "nba-nyk-was-2026-12-18"
    calls = {
        TOTAL_RULE: {game: row(game, None)},
        PLAYERS_TOTAL_RULE: {game: row(game, "全场小 219.5", ask=0.48)},
    }
    picks, alone = merge(calls, [game])
    text = markdown(picks, alone, BEIJING)
    assert picks == [] and "尼克斯 @ 奇才 全场小 219.5（卖价 0.48）。" in text


def test_a_rule_that_records_a_game_later_does_not_bring_back_the_picks_before_it():
    # As on the first scan with the player model's totals: our own model recorded both
    # games two hours before, and bet on the first.
    first, second = "nba-nyk-was-2026-12-18", "nba-cle-det-2026-12-18"
    earlier = TAKEN - timedelta(hours=2)
    calls = {
        TOTAL_RULE: {
            first: row(first, "全场大 221.5", taken=earlier),
            second: row(second, None, taken=earlier),
        },
        PLAYERS_TOTAL_RULE: {
            first: row(first, "全场大 219.5"),
            second: row(second, "全场小 230.5"),
        },
    }
    now = TAKEN.isoformat(timespec="seconds")
    picks, alone = merge(calls, [first, second], now)
    assert picks == [] and [r["label"] for r in alone] == ["全场小 230.5"]
    ((pick,), _) = merge(calls, [first, second])
    assert (pick.label, pick.agreement) == ("全场大 221.5", "agree")


def test_a_spread_the_two_bet_on_different_teams_is_marked_at_odds():
    game = "nba-chi-sas-2026-12-18"
    calls = {
        SPREAD_RULE: {game: row(game, "Spurs -12.5")},
        PLAYERS_RULE: {game: row(game, "Bulls +10.5")},
    }
    ((pick,), _) = merge(calls, [game])
    assert pick.agreement == "odds" and team(pick.players["label"]) == "Bulls"


def test_the_section_covers_the_games_this_scan_recorded(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    earlier = TAKEN - timedelta(hours=2)
    with Store(db) as store:
        for rule, entry in (
            (SPREAD_RULE, row("nba-phx-mil-2026-12-18", "Bucks +5.5")),
            (SPREAD_RULE, row("nba-lal-min-2026-12-18", "Lakers +1.5", taken=earlier)),
        ):
            store._db.execute(
                "INSERT INTO totals_b_calls (rule, game, taken_at, start, polymarket, model, move,"
                " b2b, note, token_id, label, fair, best_ask, stake) VALUES"
                " (?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?, ?)",
                (rule, *(entry[k] for k in ("game", "taken_at", "start", "polymarket", "model",
                 "note", "token_id", "label", "fair", "best_ask", "stake"))),
            )  # fmt: skip
        store._db.commit()
        text = section(store, TAKEN, BEIJING)
        assert section(store, TAKEN + timedelta(hours=2), BEIJING) is None
    assert text is not None and "Bucks +5.5" in text and "Lakers" not in text


def test_the_section_goes_after_the_summary_line_and_leaves_it_as_it_was():
    report = "# NBA 盘口扫描\n\n检查了 1 场比赛。模拟盘这次记了：自建模型 1 笔。\n\n## 第一版模拟盘\n\nx\n"
    text = add_to_report(report, f"{HEADING}\n\n这次新记录的比赛里没有推荐。")
    assert text.index(HEADING) < text.index("## 第一版模拟盘")
    assert text.split("\n")[2] == report.split("\n")[2]


def test_a_scan_with_both_models_opens_with_the_combined_recommendation(tmp_path, monkeypatch):
    db = tmp_path / "nbapoly.sqlite"
    stub_player_model(monkeypatch)
    # The player model's rule has tests of its own; here it records nothing.
    monkeypatch.setattr(
        cli, "_players_section", lambda *a, **k: ("## 球员模型（只记录，不建议下注）\n\n—", 0)
    )
    source, espn = scan_inputs()
    argv = ["scan", "--db", str(db), "--own", "--players", "--tz", "Asia/Shanghai"]
    status, text = run_with(argv, source, espn)
    assert status == 0
    summary = text.split("\n")[2]
    assert "自建模型 1 笔" in summary and "综合推荐" not in summary
    combined = text.split(HEADING, 1)[1].split("\n## ", 1)[0]
    assert text.index(HEADING) < text.index("## 自建模型模拟盘")
    assert "这次新记录的比赛里有 1 条推荐" in combined and "| 太阳 @ 火箭 |" in combined
    # The next scan records nothing new: no section.
    _, later = run_with(argv, source, espn, now=datetime(2026, 12, 6, 11, 0, tzinfo=timezone.utc))
    assert HEADING not in later
