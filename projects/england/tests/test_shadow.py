"""影子记录：两个方案的行、盘口字段、只追加、补赛果、决策时点批次。全部离线。"""
from __future__ import annotations

import pandas as pd
import pytest

from engpoly.data.polymarket import PolyGame, PolyMarket, PolyOutcome, parse_book
from engpoly.model.dixon_coles import DCParams
from engpoly.model.markets import Selection
from engpoly.research import shadow
from engpoly.storage import DB


class Cfg:
    def __init__(self):
        self.raw = {"model": {"half_life_days": 240, "max_goals": 10}, "availability": {"x": 1}, "news": {}, "cards": {},
                    "form": {}, "llm": {"model": "glm"}}

    def get(self, k, d=None):
        cur = self.raw
        for part in k.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return d
            cur = cur[part]
        return cur

    def env(self, k):
        return None

    def llm_settings(self):
        return {"provider": "zhipu", "model": "glm"}


class Ctx:
    def __init__(self, tmp_path):
        self.cfg = Cfg()
        self.db = DB(tmp_path / "t.db")

    def leagues(self, x=None):
        return x or ["EPL"]

    def league_cfg(self, lg):
        return {"has_fpl": True}


def _game(ko):
    def mk(tok, sel, q):
        return PolyMarket(market_id=tok, condition_id=tok, slug=tok, event_slug="e", question=q, group_item_title=q,
                          market_type="moneyline", line=None, outcomes=[PolyOutcome("Yes", tok, sel)])
    g = PolyGame(base_slug="epl-ars-che-2026-12-12", sport="epl", title="Arsenal vs Chelsea", home="Arsenal",
                 away="Chelsea", kickoff_utc=ko, kickoff_source="fixtures")
    g.markets = [mk("h", Selection("home_win", label="Arsenal 胜"), "Arsenal"),
                 mk("o", Selection("total_over", line=2.5, label="大 2.5"), "O/U 2.5")]
    return g


DC = DCParams(league="EPL", mu=0.25, home_adv=0.2, attack={"Arsenal": 0.3, "Chelsea": 0.1},
              defence={"Arsenal": 0.2, "Chelsea": 0.0}, rho=-0.05, ref_date="2026-12-08", half_life_days=240,
              goals_weight=0.4, ridge=3, n_matches=500, train_cutoff="2026-12-06 16:30:00")
BOOKS = {"h": parse_book({"asset_id": "h", "bids": [{"price": "0.55", "size": "100"}, {"price": "0.52", "size": "50"}],
                          "asks": [{"price": "0.57", "size": "80"}]})}


def test_record_forecasts_writes_both_schemes_append_only(tmp_path, monkeypatch):
    from engpoly import runner
    from engpoly.model.pipeline import MatchForecast
    from engpoly.model.score_matrix import dc_matrix

    ctx = Ctx(tmp_path)
    ko = pd.Timestamp("2026-12-12 15:00", tz="UTC")
    lam = (1.9, 1.0)
    fc = MatchForecast(inputs=None, lam_base=lam, lam_model=lam, lam_market=(1.5, 1.2), lam_final=lam, rho=-0.05,
                       p_red=(0, 0), matrix=dc_matrix(*lam, -0.05, 10), uncertain=False, notes=[], items=[],
                       pricing="model")
    monkeypatch.setattr(runner, "game_forecast", lambda *a, **k: (fc, {"snapshot_utc": "2026-12-11T16:00:00Z"}, {}))
    monkeypatch.setattr(shadow, "code_version", lambda: "1.1+test")
    now = pd.Timestamp("2026-12-11 16:00", tz="UTC")
    n = shadow.record_forecasts(ctx, "decision", "EPL", {}, _game(ko), DC, None, None, {}, None, {}, BOOKS, now)
    assert n == 4                                                     # 2 个代币 × 2 个方案
    df = ctx.db.query("SELECT * FROM shadow_records")
    assert set(df["scheme"]) == {"base", "base+adj"}
    h = df[(df["token_id"] == "h") & (df["scheme"] == "base")].iloc[0]
    assert (h["bid"], h["ask"], h["bid_size"], h["ask_size"], h["bid_depth5"]) == (0.55, 0.57, 100, 80, 150)
    assert h["train_cutoff"] == "2026-12-06 16:30:00" and h["kickoff_source"] == "fixtures"
    assert h["p_book"] < h["p_model"]                                 # 庄家参考（λ 1.5/1.2）低于基础模型（λ 2.1/1.2）
    adj = df[(df["token_id"] == "h") & (df["scheme"] == "base+adj")].iloc[0]
    assert adj["p_model"] > 0.5 and adj["config_hash"] != h["config_hash"]
    o = df[(df["token_id"] == "o") & (df["scheme"] == "base")].iloc[0]
    assert pd.isna(o["bid"]) and o["sel_line"] == 2.5                 # 没有盘口时字段为空
    assert shadow.recorded(ctx, "decision", "epl-ars-che-2026-12-12")
    shadow.record_close(ctx, "EPL", _game(ko), BOOKS, ko - pd.Timedelta(minutes=5))
    assert len(ctx.db.query("SELECT * FROM shadow_records")) == 6     # 只追加


def test_backfill_results_inserts_once(tmp_path, monkeypatch):
    from engpoly import runner

    ctx = Ctx(tmp_path)
    ko = pd.Timestamp("2026-12-06 15:00", tz="UTC")
    monkeypatch.setattr(shadow, "code_version", lambda: "1.1+test")
    shadow.record_close(ctx, "EPL", _game(ko), BOOKS, ko - pd.Timedelta(minutes=5))
    m = pd.DataFrame({"date": pd.to_datetime(["2026-12-06 15:00"]), "home": ["Arsenal"], "away": ["Chelsea"],
                      "hg": [2], "ag": [2], "source": ["espn"]})
    monkeypatch.setattr(runner, "load_matches_live", lambda ctx, lg, now=None: m)
    now = pd.Timestamp("2026-12-06 20:00", tz="UTC")
    assert shadow.backfill_results(ctx, now) == 1
    assert shadow.backfill_results(ctx, now) == 0                     # 已有的不再补
    r = ctx.db.query("SELECT * FROM shadow_results").iloc[0]
    assert (r["hg"], r["ag"], r["source"]) == (2, 2, "espn")


def test_decision_batch_selects_this_decision_time(tmp_path, monkeypatch):
    from engpoly import runner
    from engpoly.data import polymarket as pm_api

    ctx = Ctx(tmp_path)
    now = pd.Timestamp("2026-12-11 16:00", tz="UTC")                  # 周五 16:00（冬令时）
    this = _game(pd.Timestamp("2026-12-12 15:00", tz="UTC"))           # 周六 → 决策时点是今天
    nxt = _game(pd.Timestamp("2026-12-15 19:45", tz="UTC"))            # 下周二 → 下一个决策时点
    nxt.base_slug = "epl-x-y-2026-12-15"
    monkeypatch.setattr(runner, "discover", lambda ctx, lg, h: [this, nxt])
    monkeypatch.setattr(runner, "fit_models", lambda ctx, lg, ref_date=None: (DC, None))
    monkeypatch.setattr(runner, "_league_players", lambda ctx, lg, lc: (pd.DataFrame(), {}, None))
    monkeypatch.setattr(pm_api, "fetch_books", lambda toks: BOOKS)
    seen = []
    monkeypatch.setattr(shadow, "record_forecasts", lambda ctx, kind, lg, lc, g, *a: seen.append((kind, g.match_key)) or 4)
    out = shadow.decision_batch(ctx, ["EPL"], now=now)
    assert seen == [("decision", "epl-ars-che-2026-12-12")] and out["EPL"] == 4


def test_config_hash_changes_with_adjustment_config(tmp_path):
    ctx = Ctx(tmp_path)
    a = shadow.config_hash(ctx, "base+adj")
    b0 = shadow.config_hash(ctx, "base")
    ctx.cfg.raw["availability"]["x"] = 2
    assert shadow.config_hash(ctx, "base+adj") != a and shadow.config_hash(ctx, "base") == b0


def test_session_tick_records_close_pre_close_and_post_lineup(tmp_path, monkeypatch):
    from engpoly import runner
    from engpoly.data import polymarket as pm_api

    ctx = Ctx(tmp_path)
    now = pd.Timestamp("2026-12-12 14:00", tz="UTC")
    g_close = _game(now + pd.Timedelta(minutes=5))                       # 该记收盘
    g_pre = _game(now + pd.Timedelta(minutes=20)); g_pre.base_slug = "epl-pre"          # 30 分钟内：记 pre_close
    g_lu = _game(now + pd.Timedelta(minutes=55)); g_lu.base_slug = "epl-lu"             # 首发已公布
    monkeypatch.setattr(runner, "discover", lambda ctx, lg, h: [g_close, g_pre, g_lu])
    monkeypatch.setattr(runner, "lineup_for", lambda ctx, h, a, ko: {h: {"starters": ["x"] * 11}, a: {"starters": ["y"] * 11}}
                        if ko > now + pd.Timedelta(minutes=40) else None)
    monkeypatch.setattr(runner, "load_models", lambda ctx, lg: (DC, None))
    monkeypatch.setattr(runner, "_league_players", lambda ctx, lg, lc: (pd.DataFrame(), {}, None))
    monkeypatch.setattr(pm_api, "fetch_books", lambda toks: BOOKS)
    monkeypatch.setattr(shadow, "code_version", lambda: "1.1+test")
    calls = []
    monkeypatch.setattr(shadow, "record_forecasts", lambda ctx, kind, lg, lc, g, *a: calls.append((kind, g.match_key)) or 4)
    out = shadow.session_tick(ctx, ["EPL"], now)
    assert out == {"post_lineup": 4, "close": 2, "pre_close": 2}
    assert calls == [("post_lineup", "epl-lu")]
    kinds = ctx.db.query("SELECT kind, match_key FROM shadow_records")
    assert set(map(tuple, kinds.drop_duplicates().to_numpy())) == {("close", g_close.match_key), ("pre_close", "epl-pre")}
    out2 = shadow.session_tick(ctx, ["EPL"], now)                       # 收盘只记一次
    assert out2["close"] == 0


def test_decision_batch_records_old_model_when_league_has_overrides(tmp_path, monkeypatch):
    from engpoly import runner
    from engpoly.data import polymarket as pm_api

    ctx = Ctx(tmp_path)
    ctx.cfg.raw["model"]["league_overrides"] = {"EPL": {"half_life_days": 365, "total_shrink": 0.85}}
    now = pd.Timestamp("2026-12-11 16:00", tz="UTC")
    this = _game(pd.Timestamp("2026-12-12 15:00", tz="UTC"))
    dc_new = DCParams(**{**DC.__dict__, "total_shrink": 0.85, "mean_total": 2.6})
    fits = []

    def fake_fit(ctx, lg, ref_date=None, save=True, use_overrides=True):
        fits.append(use_overrides)
        return (dc_new if use_overrides else DC), None

    monkeypatch.setattr(runner, "discover", lambda ctx, lg, h: [this])
    monkeypatch.setattr(runner, "fit_models", fake_fit)
    monkeypatch.setattr(runner, "_league_players", lambda ctx, lg, lc: (pd.DataFrame(), {}, None))
    monkeypatch.setattr(pm_api, "fetch_books", lambda toks: BOOKS)
    monkeypatch.setattr(shadow, "code_version", lambda: "1.1+test")
    monkeypatch.setattr(shadow, "record_forecasts", lambda ctx, kind, lg, lc, g, *a: 4)
    out = shadow.decision_batch(ctx, ["EPL"], now=now)
    assert fits == [True, False] and out["EPL"] == 4 + 2
    rows = ctx.db.query("SELECT scheme, config_hash, lam_h, lam_a FROM shadow_records")
    assert set(rows["scheme"]) == {"base_v1"}
    assert rows["lam_h"].iloc[0] == pytest.approx(DC.lambdas("Arsenal", "Chelsea")[0])   # 原模型的 λ，不收缩
    # 原模型方案的配置哈希不含联赛专用参数：和没有专用参数时一样
    no_ov = Ctx(tmp_path)
    assert rows["config_hash"].iloc[0] == shadow.config_hash(no_ov, "base_v1")


def test_config_hash_tracks_d_betting_rule_and_market(tmp_path):
    ctx = Ctx(tmp_path)
    ctx.cfg.raw["betting"] = {"min_edge": {"moneyline": 0.025}, "kelly_fraction": 0.25}
    ctx.cfg.raw["market"] = {"blend_weight_model": {"EPL": 1.0}}
    b, a, v1 = (shadow.config_hash(ctx, s) for s in ("base", "base+adj", "base_v1"))
    ctx.cfg.raw["betting"]["kelly_fraction"] = 0.5                        # 与 D 段检验无关：不变
    assert (shadow.config_hash(ctx, "base"), shadow.config_hash(ctx, "base+adj")) == (b, a)
    ctx.cfg.raw["betting"]["min_edge"]["moneyline"] = 0.02                 # 吃单门槛：两个方案都变
    assert shadow.config_hash(ctx, "base") != b and shadow.config_hash(ctx, "base+adj") != a
    assert shadow.config_hash(ctx, "base_v1") == v1
    ctx.cfg.raw["market"]["blend_weight_model"]["EPL"] = 0.5              # 融合权重：只影响 base+adj
    a2 = shadow.config_hash(ctx, "base+adj")
    ctx.cfg.raw["betting"]["min_edge"]["moneyline"] = 0.025
    assert shadow.config_hash(ctx, "base") == b and shadow.config_hash(ctx, "base+adj") != a and a2 != a
