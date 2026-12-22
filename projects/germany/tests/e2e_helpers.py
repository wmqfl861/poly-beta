"""离线端到端的共用试验台：照 tests/test_run_matchday_offline.py 的做法跑 scripts/run_matchday.py 的 main()，
网络部分全部换成合成数据（conftest 另外把 requests 出口堵死）。审核试验台 repro/_e2e_harness.py 的测试版。"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from blpoly.model.simulate import simulate_league
from blpoly.polymarket.clob import Book
from blpoly.polymarket.gamma import build_game

ROOT = Path(__file__).resolve().parents[1]
_HIST = {}


def load_script():
    spec = importlib.util.spec_from_file_location("run_matchday", ROOT / "scripts" / "run_matchday.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_matchday"] = mod  # 脚本里有 dataclass，需要能在 sys.modules 里找到所属模块
    spec.loader.exec_module(mod)
    return mod


def _mk(mid, q, smt, outcomes, line=None, git=""):
    return {"id": mid, "question": q, "sportsMarketType": smt, "line": line, "groupItemTitle": git,
            "outcomes": json.dumps(outcomes), "clobTokenIds": json.dumps([f"{mid}-0", f"{mid}-1"]),
            "feeSchedule": {"rate": 0.05, "exponent": 1}}


def history(now: pd.Timestamp) -> pd.DataFrame:
    if "h" not in _HIST:
        _HIST["h"], _ = simulate_league(seasons=3, seed=21, league="BL1")
    hist = _HIST["h"].copy()
    hist["date"] = hist["date"] + (now.tz_localize(None).normalize() - pd.Timedelta(days=3) - hist["date"].max())
    return hist


def games_for(ko: pd.Timestamp, pairs=(("Team00", "Team01"), ("Team04", "Team05")), gamma=None):
    """gamma=(买一, 卖一)：给每个市场加上 Gamma 摘要报价 bestBid / bestAsk（订单簿取不到时的退路）。"""
    out = []
    for h, a in pairs:
        main = {"slug": f"bun-x-y-{ko:%Y-%m-%d}", "title": f"{h} vs. {a}",
                "teams": [{"name": h, "ordering": "home"}, {"name": a, "ordering": "away"}],
                "markets": [_mk(f"{h}ml", f"Will {h} win on {ko:%Y-%m-%d}?", "moneyline", ["Yes", "No"], git=h)]}
        more = {"markets": [_mk(f"{h}tt", f"{h} vs. {a}: {h} O/U 1.5", "soccer_team_totals", ["Over", "Under"], 1.5),
                            _mk(f"{h}bt", f"{h} vs. {a}: Both Teams to Score", "both_teams_to_score", ["Yes", "No"]),
                            _mk(f"{h}to", f"{h} vs. {a}: O/U 2.5", "totals", ["Over", "Under"], 2.5)]}
        if gamma:
            for m in main["markets"] + more["markets"]:
                m["bestBid"], m["bestAsk"] = gamma
        out.append(build_game("BL1", main, [more]))
    return out


def run(tmp_path: Path, monkeypatch, *, hours_to_kickoff: float = 24.0, extra_cfg: str = "", argv_extra=(), ask: float = 0.32,
        books_fn=None, patch=None, news: bool = False, gamma=None, extra_pairs=(), pm_payouts=None, results=None):
    """跑一次 main()。books_fn(toks, call_no) 可以替换订单簿（默认双边 ask−0.02 / ask，各 100 份）；
    patch(mod) 在 main() 之前再打补丁；pm_payouts：假的 Polymarket 结算结果（token → 兑付），默认空；
    results：假的 OpenLigaDB 全季数据（to_frame 的格式），默认取不到。
    返回 SimpleNamespace(dir, mod, games, ko, now, book_calls, pm_calls)。"""
    now = pd.Timestamp.now(tz="UTC")
    hist = history(now)
    ko = now + pd.Timedelta(hours=hours_to_kickoff)
    fixtures = pd.DataFrame({"kickoff": [ko, ko], "home": ["Team00", "Team04"], "away": ["Team01", "Team05"],
                             "finished": [False, False]})
    games = games_for(ko, pairs=(("Team00", "Team01"), ("Team04", "Team05"), *extra_pairs), gamma=gamma)
    calls = []

    def default_books(toks, n):
        return {t: Book(t, bids=[(ask - 0.02, 100)], asks=[(ask, 100)]) for t in toks}

    def books(self, toks, *a, **k):
        calls.append(list(toks))
        return (books_fn or default_books)(list(toks), len(calls))

    pm_calls = []

    def resolved(self, toks, *a, **k):
        pm_calls.append(list(toks))
        return dict(pm_payouts or {})

    mod = load_script()
    monkeypatch.setattr(mod, "load_history", lambda *a, **k: hist)
    monkeypatch.setattr(mod.oldb, "upcoming", lambda *a, **k: fixtures)
    if results is None:
        monkeypatch.setattr(mod.oldb, "get_matchdata", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    else:
        monkeypatch.setattr(mod.oldb, "get_matchdata", lambda lg, *a, **k: [] if lg != "BL1" else ["__frame__"])
        monkeypatch.setattr(mod.oldb, "to_frame", lambda raw, lg, *a, **k: results.copy() if raw else results.iloc[0:0].copy())
    import blpoly.data.dfb as dfb
    import blpoly.polymarket.clob as clob
    import blpoly.polymarket.gamma as gamma

    monkeypatch.setattr(dfb, "dfb_suspensions", lambda *a, **k: None)
    monkeypatch.setattr(gamma.GammaClient, "discover_games", lambda self, *a, **k: games)
    monkeypatch.setattr(gamma.GammaClient, "resolved_payouts", resolved)
    monkeypatch.setattr(clob.ClobPublic, "books", books)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"leagues: [BL1]\nseason: {now.year if now.month >= 7 else now.year - 1}\nhistory_seasons: [2025]\n"
                   f"data_dir: {tmp_path}/data\nreport_dir: {tmp_path}/reports\n"
                   "model: {use_understat: false}\napi_football: {enabled: false}\n"
                   + ("" if "odds_api:" in extra_cfg else "odds_api: {enabled: false}\n") + extra_cfg, encoding="utf-8")
    if patch:
        patch(mod)
    monkeypatch.setattr(sys, "argv", ["run_matchday.py", "--config", str(cfg), *([] if news else ["--no-news"]), *argv_extra])
    mod.main()
    return SimpleNamespace(dir=tmp_path, mod=mod, games=games, ko=ko, now=now, book_calls=calls, pm_calls=pm_calls)


def latest(dir_: Path, pattern: str) -> Path:
    files = sorted((dir_ / "reports").glob(pattern))
    assert files, f"没有找到 {pattern}"
    return files[-1]
