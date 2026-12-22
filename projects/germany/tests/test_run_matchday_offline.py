"""把 scripts/run_matchday.py 的网络部分替换成合成数据，验证整条比赛日流程（含主客对调的盘口）。"""
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from blpoly.model.markets import MarketSpec, price
from blpoly.model.simulate import simulate_league
from blpoly.polymarket.clob import Book
from blpoly.polymarket.gamma import build_game

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("run_matchday", ROOT / "scripts" / "run_matchday.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_matchday"] = mod  # 脚本里有 dataclass，需要能在 sys.modules 里找到所属模块
    spec.loader.exec_module(mod)
    return mod


def _mk(mid, q, smt, outcomes, line=None, git=""):
    return {"id": mid, "question": q, "sportsMarketType": smt, "line": line, "groupItemTitle": git,
            "outcomes": json.dumps(outcomes), "clobTokenIds": json.dumps([f"{mid}-0", f"{mid}-1"]),
            "feeSchedule": {"rate": 0.05, "exponent": 1}}


def test_run_matchday_end_to_end(tmp_path, monkeypatch):
    hist, _ = simulate_league(seasons=3, seed=21, league="BL1")
    last = hist["date"].max()
    now = pd.Timestamp.now(tz="UTC")
    # 把合成历史平移到「现在」之前，模拟当前赛季
    hist["date"] = hist["date"] + (now.tz_localize(None).normalize() - pd.Timedelta(days=3) - last)
    ko = now + pd.Timedelta(days=2)
    fixtures = pd.DataFrame({"kickoff": [ko, ko], "home": ["Team00", "Team04"], "away": ["Team01", "Team05"],
                             "finished": [False, False]})

    def game(h, a, swap=False):
        ph, pa = (a, h) if swap else (h, a)
        main = {"slug": f"bun-x-y-{ko:%Y-%m-%d}", "title": f"{ph} vs. {pa}",
                "teams": [{"name": ph, "ordering": "home"}, {"name": pa, "ordering": "away"}],
                "markets": [_mk(f"{h}ml", f"Will {ph} win on {ko:%Y-%m-%d}?", "moneyline", ["Yes", "No"], git=ph)]}
        more = {"markets": [_mk(f"{h}tt", f"{ph} vs. {pa}: {ph} O/U 1.5", "soccer_team_totals", ["Over", "Under"], 1.5),
                            _mk(f"{h}to", f"{ph} vs. {pa}: O/U 2.5", "totals", ["Over", "Under"], 2.5)]}
        return build_game("BL1", main, [more])

    games = [game("Team00", "Team01"), game("Team04", "Team05", swap=True)]
    books = {}
    for g in games:
        for t in g.tokens:
            books[t.token_id] = Book(t.token_id, bids=[(0.30, 100)], asks=[(0.32, 100)])

    mod = _load_script()
    monkeypatch.setattr(mod, "load_history", lambda *a, **k: hist)
    monkeypatch.setattr(mod.oldb, "upcoming", lambda *a, **k: fixtures)
    monkeypatch.setattr(mod.oldb, "get_matchdata", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    import blpoly.data.dfb as dfb
    import blpoly.polymarket.clob as clob
    import blpoly.polymarket.gamma as gamma

    monkeypatch.setattr(dfb, "dfb_suspensions", lambda *a, **k: None)
    monkeypatch.setattr(gamma.GammaClient, "discover_games", lambda self, *a, **k: games)
    monkeypatch.setattr(clob.ClobPublic, "books", lambda self, toks, *a, **k: books)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"leagues: [BL1]\nseason: {now.year if now.month >= 7 else now.year - 1}\nhistory_seasons: [2025]\n"
                   f"data_dir: {tmp_path}/data\nreport_dir: {tmp_path}/reports\n"
                   "model: {use_understat: false}\napi_football: {enabled: false}\nodds_api: {enabled: false}\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_matchday.py", "--config", str(cfg), "--no-news"])
    mod.main()

    quotes = list((tmp_path / "reports").glob("*_all_quotes.csv"))
    assert quotes, "应生成报价表"
    q = pd.read_csv(quotes[0])
    assert len(q) == 12  # 2 场 × 3 个市场 × 2 个结果
    # 第二场 Polymarket 主客相反：'Team05 O/U 1.5' 必须映射成客队（Team05）的进球大小
    row = q[(q["home"] == "Team04") & (q["market"] == "Team05 进球 大 1.5")]
    assert len(row) == 1
    assert (row.iloc[0]["kind"], row.iloc[0]["team"]) == ("team_over", "away")   # F15 的新列也跟着主客对调
    assert len(q[(q["home"] == "Team04") & (q["market"] == "Team05 胜")]) == 1  # 「Will Team05 win」→ 客胜
    report = list((tmp_path / "reports").glob("*_report.md"))[0].read_text(encoding="utf-8")
    assert "Team04 vs Team05" in report


# ---------------- F3：读完新闻后重取订单簿 ----------------
import e2e_helpers as E  # noqa: E402
from blpoly import RULESET  # noqa: E402
from blpoly.polymarket.clob import Book as _Book  # noqa: E402


def _two_prices(first_ask, second_ask, fail_second=False):
    def books_fn(toks, n):
        if n >= 2 and fail_second:
            raise RuntimeError("模拟：重取订单簿失败")
        ask = first_ask if n == 1 else second_ask
        return {t: _Book(t, bids=[(ask - 0.02, 100)], asks=[(ask, 100)]) for t in toks}
    return books_fn


def test_requote_after_news_uses_second_prices(tmp_path, monkeypatch):
    r = E.run(tmp_path, monkeypatch, books_fn=_two_prices(0.25, 0.20), extra_cfg="polymarket: {requote_after_sec: 0}\nsim: {enabled: true}\n",
              extra_pairs=(("Team08", "Team09"),))
    assert len(r.book_calls) == 2
    first, second = r.book_calls
    assert not any(t.startswith("Team08") for t in first)          # 第一次只取对上赛程的比赛（F3 第 3 步）
    assert sorted(first) == sorted(second) and len(first) == 16
    q = pd.read_csv(E.latest(r.dir, "*_all_quotes.csv"))
    assert set(q["best_ask"].round(4)) == {0.20}
    d = pd.read_csv(r.dir / "data/paper/experimental.csv")
    assert len(d) > 0 and set(d["best_ask"].round(4)) == {0.20}
    rec, scan = pd.to_datetime(d["recorded_at"], format="ISO8601"), pd.to_datetime(d["scan_time"], format="ISO8601")
    assert (rec >= scan).all() and set(d["ruleset"]) == {RULESET}
    s = pd.read_csv(r.dir / "data/paper/sim_trades.csv")
    assert len(s) > 0 and set(s["best_ask"].round(4)) == {0.20} and set(s["ruleset"]) == {RULESET}


def test_requote_failure_records_nothing_new(tmp_path, monkeypatch):
    r = E.run(tmp_path, monkeypatch, books_fn=_two_prices(0.20, 0.20, fail_second=True),
              extra_cfg="polymarket: {requote_after_sec: 0}\nsim: {enabled: true}\n")
    assert len(r.book_calls) == 2
    assert not (r.dir / "data/paper/experimental.csv").exists() and not (r.dir / "data/paper/sim_trades.csv").exists()
    rep = E.latest(r.dir, "*_report.md").read_text(encoding="utf-8")
    assert "报价是读新闻前的" in rep and "本次不新记纸面、不下模拟单" in rep


def test_fresh_books_are_not_refetched(tmp_path, monkeypatch):
    r = E.run(tmp_path, monkeypatch, books_fn=_two_prices(0.20, 0.30))        # 默认 60 秒：离线测试几秒就跑完
    assert len(r.book_calls) == 1
    q = pd.read_csv(E.latest(r.dir, "*_all_quotes.csv"))
    assert set(q["best_ask"].round(4)) == {0.20}


# ---------------- F11：特征模型失败要报出来，退回 DC 的比赛不记账 ----------------
def test_model_kind_is_recorded(tmp_path, monkeypatch):
    r = E.run(tmp_path, monkeypatch, ask=0.20, extra_cfg="sim: {enabled: true}\n")
    q = pd.read_csv(E.latest(r.dir, "*_all_quotes.csv"))
    assert set(q["model_kind"]) == {"glm"}
    assert set(pd.read_csv(r.dir / "data/paper/experimental.csv")["model_kind"]) == {"glm"}
    assert set(pd.read_csv(r.dir / "data/paper/sim_trades.csv")["model_kind"]) == {"glm"}
    assert "特征模型失败" not in E.latest(r.dir, "*_report.md").read_text(encoding="utf-8")


def test_glm_failure_is_reported_and_not_recorded(tmp_path, monkeypatch):
    """审核复现 F11：以前 glm_lambdas 出错会悄悄换成 DC，纸面记录照记 8 注、看不出用的是哪个模型。"""
    import blpoly.model.goal_glm as gg

    def boom(*a, **k):
        raise ValueError("模拟：dc_wf 缓存损坏 / 特征模型拟合失败")

    monkeypatch.setattr(gg, "glm_lambdas", boom)
    r = E.run(tmp_path, monkeypatch, ask=0.20, extra_cfg="sim: {enabled: true}\n")
    q = pd.read_csv(E.latest(r.dir, "*_all_quotes.csv"))
    assert len(q) == 16 and set(q["model_kind"]) == {"dc"}                 # 报价照常输出
    rep = E.latest(r.dir, "*_report.md").read_text(encoding="utf-8")
    assert "【错误】特征模型：特征模型失败，2 场退回 DC" in rep.split("## 下注建议")[0]
    assert not (r.dir / "data/paper/experimental.csv").exists() and not (r.dir / "data/paper/sim_trades.csv").exists()


# ---------------- F15：报价表带上盘口本身（kind / line / team / negate），已有列不动 ----------------
OLD_QUOTE_COLS = ["league", "home_label", "away_label", "home", "away", "kickoff_utc", "market", "pm_type", "outcome", "token_id",
                  "q_model", "q_used", "best_bid", "best_ask", "cost", "ev", "z", "q_ref", "gap", "gap_big", "passed", "why_not"]


def test_quotes_table_has_spec_columns_at_the_end(tmp_path, monkeypatch):
    from blpoly.model.markets import MarketSpec

    r = E.run(tmp_path, monkeypatch)
    q = pd.read_csv(E.latest(r.dir, "*_all_quotes.csv"))
    from blpoly.pipeline import QUOTE_EXTRA_COLS

    batch1 = ["kind", "line", "team", "negate", "model_kind", "ref_book"]
    assert list(q.columns) == OLD_QUOTE_COLS + QUOTE_EXTRA_COLS and QUOTE_EXTRA_COLS[:6] == batch1   # 已有列的名字和顺序不动
    assert set(q["quote_src"]) == {"book"} and (q["ask_size"] == 100).all()                         # F14
    for _, x in q.iterrows():                       # 每一行都能从这四列重建出同一个中文盘口名
        spec = MarketSpec(x["kind"], None if pd.isna(x["line"]) else float(x["line"]),
                          x["team"] if isinstance(x["team"], str) else None, bool(x["negate"]))
        assert spec.label(x["home_label"], x["away_label"]) == x["market"]
    row = q[(q["home"] == "Team04") & (q["market"] == "Team04 进球 小 1.5")].iloc[0]
    assert (row["kind"], row["team"], bool(row["negate"]), row["line"]) == ("team_over", "home", True, 1.5)


# ---------------- F12：欧战踢完之后，开球前 24 / 1 小时的扫描里休息天数修正还在 ----------------
def test_rest_days_use_finished_euro_match(tmp_path, monkeypatch):
    def patch(mod):
        def euro(*a, **k):
            ko = pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=24)
            f = pd.DataFrame({"kickoff": [ko - pd.Timedelta(days=2.9)], "home": ["Foreign FC"], "away": ["Team00"], "comp": ["uel2026"]})
            f.attrs.update(source="api", failed=[])
            return f
        monkeypatch.setattr(mod.oldb, "cached_european_fixtures", euro)

    r = E.run(tmp_path, monkeypatch, patch=patch)
    rep = E.latest(r.dir, "*_report.md").read_text(encoding="utf-8")
    assert "Team00 距上一场仅 2.9 天" in rep and "欧战赛程" not in rep.split("## 下注建议")[0]


def test_euro_fixtures_never_touch_odds_api_when_oldb_works(tmp_path, monkeypatch):
    import blpoly.data.odds_api as oa

    def patch(mod):
        f = pd.DataFrame({"kickoff": [pd.Timestamp("2026-12-10T17:45Z")], "home": ["A"], "away": ["B"], "comp": ["ucl"]})
        f.attrs.update(source="cache", failed=[])
        monkeypatch.setattr(mod.oldb, "cached_european_fixtures", lambda *a, **k: f)
        monkeypatch.setattr(oa, "european_fixtures", lambda *a, **k: (_ for _ in ()).throw(AssertionError("不该走 The Odds API")))
        monkeypatch.setattr(oa, "OddsAPI", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("测试里不建 The Odds API 客户端")))

    monkeypatch.setenv("ODDS_API_KEY", "FAKE_KEY_FOR_TEST_123")
    r = E.run(tmp_path, monkeypatch, patch=patch, extra_cfg="odds_api: {enabled: true}\n")
    head = E.latest(r.dir, "*_report.md").read_text(encoding="utf-8").split("## 下注建议")[0]
    assert "欧战赛程" not in head and "不该走" not in head


# ---------------- F14：Polymarket 的开球时间 / 主客交叉核对；报价来源写进记录 ----------------
def test_pm_kickoff_already_passed_is_not_priced(tmp_path, monkeypatch):
    def patch(mod):
        import blpoly.polymarket.gamma as gm

        orig = gm.GammaClient.discover_games

        def disc(self, *a, **k):
            gs = orig(self, *a, **k)
            gs[0].kickoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=10)   # Polymarket：Team00 那场已经开球
            return gs
        monkeypatch.setattr(gm.GammaClient, "discover_games", disc)

    r = E.run(tmp_path, monkeypatch, patch=patch, ask=0.20)
    q = pd.read_csv(E.latest(r.dir, "*_all_quotes.csv"))
    assert set(q["home"]) == {"Team04"}                                     # Team00 那场不比价
    head = E.latest(r.dir, "*_report.md").read_text(encoding="utf-8").split("## 下注建议")[0]
    assert "Team00 vs Team01：Polymarket 显示已经开球" in head and "差 14" in head
    assert set(pd.read_csv(r.dir / "data/paper/experimental.csv")["home"]) == {"Team04"}


def test_pm_orientation():
    mod = E.load_script()
    from types import SimpleNamespace as NS

    tm = {"Bayern": "Bayern Munich", "Hoffenheim": "Hoffenheim", "FC Bayern München": "Bayern Munich",
          "TSG Hoffenheim": "Hoffenheim"}.get
    g = NS(home="FC Bayern München", away="TSG Hoffenheim")
    assert mod.pm_orientation(g, "FC Bayern München", "TSG Hoffenheim", "Bayern Munich", "Hoffenheim", tm) == "same"
    assert mod.pm_orientation(g, "TSG Hoffenheim", "FC Bayern München", "Hoffenheim", "Bayern Munich", tm) == "swapped"
    odd = NS(home="Xyz United", away="Abc City")
    assert mod.pm_orientation(odd, "FC Bayern München", "TSG Hoffenheim", "Bayern Munich", "Hoffenheim", lambda n: None) is None
    clash = NS(home="Bayern", away="Hoffenheim")                           # 原始队名说相同、模型队名说相反：判断不了
    flip = {"Bayern": "Hoffenheim", "Hoffenheim": "Bayern Munich"}.get
    assert mod.pm_orientation(clash, "FC Bayern München", "TSG Hoffenheim", "Bayern Munich", "Hoffenheim", flip) is None


def test_gamma_quotes_are_marked(tmp_path, monkeypatch):
    from blpoly.polymarket.clob import Book as _B, BookMap

    def books_fn(toks, n):
        out = BookMap({t: _B(t, bids=[(0.18, 100)], asks=[(0.20, 100)]) for t in toks if t.startswith("Team00")})
        out.failed_tokens = [t for t in toks if not t.startswith("Team00")]
        return out

    r = E.run(tmp_path, monkeypatch, books_fn=books_fn, gamma=(0.18, 0.20), ask=0.20)
    q = pd.read_csv(E.latest(r.dir, "*_all_quotes.csv"))
    assert set(q.loc[q["home"] == "Team00", "quote_src"]) == {"book"} and set(q.loc[q["home"] == "Team04", "quote_src"]) == {"gamma"}
    d = pd.read_csv(r.dir / "data/paper/experimental.csv")
    assert set(d.loc[d["home"] == "Team04", "quote_src"]) == {"gamma"} and d.loc[d["home"] == "Team04", "ask_size"].isna().all()
    assert set(d.loc[d["home"] == "Team00", "quote_src"]) == {"book"} and (d.loc[d["home"] == "Team00", "ask_size"] == 100).all()
    head = E.latest(r.dir, "*_report.md").read_text(encoding="utf-8").split("## 下注建议")[0]
    assert "8 / 16 个结果没取到订单簿" in head


# ---------------- F17：历史数据比 OpenLigaDB 少了已踢完的比赛时要提示（D9 没答复：默认只提示不补） ----------------
def _results_with_extra(now):
    ko = now - pd.Timedelta(hours=26)
    return pd.DataFrame({"match_id": [1], "league": ["BL1"], "season": [2026], "matchday": [15], "kickoff": [ko],
                         "home": ["Team00"], "away": ["Team01"], "finished": [True], "hg": [2], "ag": [1], "hthg": [1], "htag": [0],
                         "date": [ko.tz_convert("UTC").tz_localize(None).normalize()]})


def test_missing_results_unit():
    mod = E.load_script()
    now = pd.Timestamp("2026-12-18T12:00:00Z")
    H = pd.DataFrame({"date": pd.to_datetime(["2026-12-06", "2026-12-12"]), "home": ["Bayern Munich", "Dortmund"],
                      "away": ["Hoffenheim", "Augsburg"]})
    oldb = pd.DataFrame({"kickoff": pd.to_datetime(["2026-12-06T14:30Z", "2026-12-12T23:30Z", "2026-12-16T19:30Z", "2026-12-18T05:00Z",
                                                   "2026-12-16T19:30Z"]),
                         "home": ["FC Bayern München", "Borussia Dortmund", "SC Freiburg", "RB Leipzig", "Unbekannt"],
                         "away": ["TSG Hoffenheim", "FC Augsburg", "FSV Mainz 05", "VfB Stuttgart", "Nirgendwo"],
                         "finished": [True, True, True, True, True], "hg": [1, 2, 0, 1, 3], "ag": [0, 2, 0, 1, 3],
                         "hthg": [0, 1, 0, 0, 1], "htag": [0, 0, 0, 0, 1]})
    teams = ["Bayern Munich", "Hoffenheim", "Dortmund", "Augsburg", "Freiburg", "Mainz", "RB Leipzig", "Stuttgart"]
    m = mod.missing_results(oldb, H, teams, now, pd.Timestamp("2026-07-01"))
    # 12-12 23:30 UTC 那场英国日期是 12-12、历史里有（差 0 天）；12-18 那场离现在不到 12 小时；队名对不上的不比
    assert m[["home", "away"]].values.tolist() == [["Freiburg", "Mainz"]] and m["date"].iloc[0] == pd.Timestamp("2026-12-16")


def test_history_lag_is_reported_and_patch_switch(tmp_path, monkeypatch, caplog):
    now = pd.Timestamp.now(tz="UTC")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with caplog.at_level("INFO", logger="matchday"):
        r = E.run(tmp_path / "a", monkeypatch, results=_results_with_extra(now))
    head = E.latest(r.dir, "*_report.md").read_text(encoding="utf-8").split("## 下注建议")[0]
    assert "BL1 历史数据比 OpenLigaDB 少 1 场已踢完的比赛" in head and "只提示不补" in head
    n0 = int(next(x.getMessage() for x in caplog.records if "BL1 模型：" in x.getMessage()).split("模型：")[1].split(" 场")[0])
    caplog.clear()
    with caplog.at_level("INFO", logger="matchday"):
        r2 = E.run(tmp_path / "b", monkeypatch, results=_results_with_extra(now), extra_cfg="data: {patch_missing_results: true}\n")
    head2 = E.latest(r2.dir, "*_report.md").read_text(encoding="utf-8").split("## 下注建议")[0]
    assert "已按 data.patch_missing_results 用 OpenLigaDB 的比分补进模型" in head2
    n1 = int(next(x.getMessage() for x in caplog.records if "BL1 模型：" in x.getMessage()).split("模型：")[1].split(" 场")[0])
    assert n1 == n0 + 1


def test_all_books_failed_is_visible(tmp_path, monkeypatch):
    from blpoly.polymarket.clob import BookMap

    def books_fn(toks, n):
        out = BookMap()
        out.failed_tokens, out.failed_chunks = list(toks), 1
        return out

    r = E.run(tmp_path, monkeypatch, books_fn=books_fn, gamma=(0.18, 0.20), ask=0.20)
    head = E.latest(r.dir, "*_report.md").read_text(encoding="utf-8").split("## 下注建议")[0]
    assert "16 / 16 个结果没取到订单簿" in head
    assert set(pd.read_csv(E.latest(r.dir, "*_all_quotes.csv"))["quote_src"]) == {"gamma"}
