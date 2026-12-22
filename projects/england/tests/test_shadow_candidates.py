"""A11：候选方案的并行记录（只报告）。合成数据、临时库；不访问网络。"""
from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import pytest
import yaml

from engpoly import runner
from engpoly.config import PROJECT_ROOT, Settings
from engpoly.model.availability import PlayerAvail
from engpoly.model.dixon_coles import DCParams
from engpoly.model.pipeline import MatchInputs, forecast_match
from engpoly.research import shadow_candidates as sc
from engpoly.storage import DB

KO = pd.Timestamp("2026-12-20 15:00", tz="UTC")


def _ctx(tmp_path, monkeypatch, on=True):
    raw = copy.deepcopy(yaml.safe_load((PROJECT_ROOT / "config" / "config.yaml").read_text(encoding="utf-8")))
    raw.setdefault("ops", {})["shadow_candidates"] = on
    for k in ("FOOTBALL_DATA_ORG_TOKEN", "API_FOOTBALL_KEY", "ODDS_API_KEY", "POLYMARKET_PRIVATE_KEY"):
        monkeypatch.delenv(k, raising=False)
    return runner.Context(cfg=Settings(raw=raw, root=tmp_path), db=DB(tmp_path / "t.db"))


def _dc():
    return DCParams(league="EPL", mu=0.25, home_adv=0.25, attack={"H": 0.2, "A": -0.1}, defence={"H": 0.1, "A": 0.0},
                    rho=-0.05, ref_date="2026-12-18", half_life_days=240, goals_weight=0.4, ridge=3, n_matches=500,
                    team_matches={"H": 30, "A": 30})


def _inputs(rest=(None, None)):
    hp = [PlayerAvail(name="Star", team="H", position="FWD", xgi90=0.8, minutes_share=0.9, play_prob=0.0,
                      source="fpl", note="不在名单"),
          PlayerAvail(name="Sub", team="H", position="MID", xgi90=0.3, minutes_share=0.5, play_prob=0.3, source="fpl")]
    ap = [PlayerAvail(name="Keeper", team="A", position="GK", xgi90=0.0, minutes_share=1.0, play_prob=0.0,
                      importance="key", source="news")]
    return MatchInputs("EPL", "H", "A", KO, None, hp, ap, 1.6, None, None, None, rest[0], rest[1], None)


def test_candidates_reproduce_frozen_when_nothing_to_remove(tmp_path, monkeypatch):
    """基线为 0、没有休息天数和球队事件时，两个调整层候选和冻结预测逐位相同（重算和冻结代码一致）。"""
    ctx = _ctx(tmp_path, monkeypatch)
    dc = _dc()
    fc = forecast_match(_inputs(), dc, None, ctx.cfg)
    monkeypatch.setattr(sc, "lineup_baseline", lambda c, lg, before: (0.0, 0.0, 0))
    out = sc.adjustment_candidates(ctx, "EPL", fc, dc, None, KO)
    for name in ("adj_centered", "adj_no_rest_events"):
        assert out[name]["lam"] == pytest.approx(fc.lam_final, rel=1e-12)
        assert np.allclose(out[name]["matrix"], fc.matrix, atol=1e-15)
    # 主队只休息 2 天：去掉休息天数的候选和冻结不同（λ 回到不扣休息的值），居中候选（基线 0）仍和冻结相同
    fc2 = forecast_match(_inputs(rest=(2.0, 6.0)), dc, None, ctx.cfg)
    out2 = sc.adjustment_candidates(ctx, "EPL", fc2, dc, None, KO)
    assert out2["adj_centered"]["lam"] == pytest.approx(fc2.lam_final, rel=1e-12)
    assert out2["adj_no_rest_events"]["lam"][0] == pytest.approx(fc2.lam_final[0] / (1 - 0.03) * (1 + 0.0), rel=1e-9)
    # 英超起步常数：本队进攻项减 −0.105（加回来），对手进攻项减 +0.046
    monkeypatch.setattr(sc, "lineup_baseline", lambda c, lg, before: (-0.105, 0.046, 0))
    out3 = sc.adjustment_candidates(ctx, "EPL", fc, dc, None, KO)
    assert out3["adj_centered"]["lam"][0] > fc.lam_final[0] and out3["adj_centered"]["extra"]["baseline_own"] == -0.105


def test_lineup_baseline_from_adjust_items(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch)
    assert sc.lineup_baseline(ctx, "EPL", KO) == (-0.105, 0.046, 0)           # 没有数据：英超离线常数
    rows = []
    for k in range(40):
        for team in ("X", "Y"):
            rows.append({"league": "ELC", "match_key": f"m{k}", "team": team, "kind": "attack", "target": "own",
                         "delta_log": -0.05, "has_lineup": 1, "kickoff_utc": "2026-12-01T15:00:00Z"})
            rows.append({"league": "ELC", "match_key": f"m{k}", "team": team, "kind": "defence", "target": "opp",
                         "delta_log": 0.01, "has_lineup": 1, "kickoff_utc": "2026-12-01T15:00:00Z"})
    rows.append({"league": "ELC", "match_key": "late", "team": "X", "kind": "attack", "target": "own",
                 "delta_log": -5.0, "has_lineup": 1, "kickoff_utc": "2026-12-30T15:00:00Z"})     # 之后的比赛：不用
    ctx.db.insert_rows("adjust_items", rows)
    own, opp, n = sc.lineup_baseline(ctx, "ELC", KO)
    assert n == 80 and own == pytest.approx(-0.05) and opp == pytest.approx(0.01)


def test_candidates_tick_skips_near_close_and_never_writes_shadow_records(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch)
    now = KO - pd.Timedelta(minutes=40)
    assert sc.candidates_tick(ctx, ["EPL"], now, next_close=now.timestamp() + 60)["skipped_close"] == 1
    tables = set(ctx.db.query("SELECT name FROM sqlite_master WHERE type='table'")["name"])
    assert "shadow_candidates" not in tables
    toks = [("t-h", "moneyline", "home_win", None, None), ("t-o", "totals", "total_over", None, 2.5)]
    ctx.db.insert_rows("shadow_records", [
        {"record_id": f"r-{t}", "created_utc": "2026-12-20T14:20:00Z", "kind": "post_lineup", "scheme": "base+adj",
         "league": "EPL", "match_key": "epl-h-a", "home": "H", "away": "A", "kickoff_utc": "2026-12-20T15:00:00Z",
         "token_id": t, "family": f, "sel_kind": k, "sel_side": s, "sel_line": l, "p_model": 0.5, "lam_h": 1.5,
         "lam_a": 1.1, "bid": 0.48, "ask": 0.50} for t, f, k, s, l in toks])
    before = ctx.db.query("SELECT * FROM shadow_records")
    dc = _dc()
    fc = forecast_match(_inputs(), dc, None, ctx.cfg)
    monkeypatch.setattr(runner, "load_models", lambda c, lg, max_age_days=7.0: (dc, None))
    monkeypatch.setattr(runner, "_league_players", lambda c, lg, lc: (pd.DataFrame(), {}, None))
    monkeypatch.setattr(runner, "game_forecast", lambda *a, **k: (fc, None, {}))
    monkeypatch.setattr(sc, "epl_static_fit", lambda c, now: (_static_fit(), "2026-12-18 16:00:00"))
    r = sc.candidates_tick(ctx, ["EPL"], now, next_close=now.timestamp() + 30 * 60)
    assert r["matches"] == 1 and r["rows"] == 2 * 3 and r["skipped_close"] == 0
    df = ctx.db.query("SELECT * FROM shadow_candidates")
    assert set(df["candidate"]) == set(sc.CANDIDATES) and (df["p_frozen"] == 0.5).all() and (df["ask"] == 0.50).all()
    assert df["p_model"].between(0, 1).all()
    pd.testing.assert_frame_equal(ctx.db.query("SELECT * FROM shadow_records"), before)     # 冻结记录不动
    assert sc.candidates_tick(ctx, ["EPL"], now, next_close=None)["rows"] == 0                # 每场只记一次


def _static_fit():
    from engpoly.research.model_lab import Fit
    return Fit(mu=0.2, eta=0.25, att={"H": 0.1, "A": 0.0}, dfn={"H": 0.0, "A": 0.1}, rho=-0.05, mean_total=2.7,
               shrink=1.0)


def test_switch_default_and_session_hook(tmp_path, monkeypatch):
    raw = yaml.safe_load((PROJECT_ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    assert raw["ops"]["shadow_candidates"] is True                 # 实测每轮 < 10 秒，默认打开（开发计划第 12 节）
    assert not sc.enabled(_ctx(tmp_path, monkeypatch, on=False))
    assert sc.enabled(_ctx(tmp_path, monkeypatch, on=True))

    class Bare:
        db = None
    assert not sc.enabled(Bare())
