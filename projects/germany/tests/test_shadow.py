"""O1：影子账本（data/paper/shadow.csv）——同一条规则只换概率来源；主记录 experimental.csv 一行不变。"""
import numpy as np
import pandas as pd

import e2e_helpers as E
from blpoly import paper
from blpoly.betting.edge import effective_cost
from blpoly.model.markets import MarketSpec

NOW = pd.Timestamp("2026-12-18T12:00:00Z")
KO = NOW + pd.Timedelta(hours=24)


def _c(token, q_model, q_base, q_ref, ask=0.40):
    c = effective_cost(ask)
    return {"league": "BL1", "home": "A", "away": "B", "home_label": "A", "away_label": "B", "kickoff_utc": KO,
            "market": f"A 进球 小 1.5 {token}", "pm_type": "soccer_team_totals", "outcome": "Under", "token_id": token,
            "spec": MarketSpec("team_over", 1.5, "home", True), "q_model": q_model, "q_base": q_base, "q_ref": q_ref,
            "gap_big": False, "ref_book": "pinnacle", "best_bid": ask - 0.01, "best_ask": ask, "cost": c, "ev": q_model / c - 1}


def test_variants_use_their_own_probability_and_dedupe_per_variant(tmp_path):
    main, sh = tmp_path / "experimental.csv", tmp_path / "shadow.csv"
    cands = pd.DataFrame([_c("t1", 0.50, 0.42, 0.46), _c("t2", 0.40, 0.50, np.nan)])
    assert paper.record(cands, NOW, main, q_band=(0.35, 0.65)) == 1                     # 主记录：只有 t1 的模型 EV ≥ 8%
    assert paper.record(cands, NOW, sh, q_band=(0.35, 0.65), q_col="q_base", variant="base") == 1   # base：只有 t2
    assert paper.record(cands, NOW, sh, q_band=(0.35, 0.65), q_col="q_ref", variant="ref") == 1     # ref：t1（t2 没有参考）
    assert paper.record(cands, NOW + pd.Timedelta(hours=1), sh, q_band=(0.35, 0.65), q_col="q_base", variant="base") == 0
    d = paper.load(sh)
    assert sorted(zip(d["variant"], d["token_id"])) == [("base", "t2"), ("ref", "t1")]
    b = d[d["variant"] == "base"].iloc[0]
    assert b["q_model"] == 0.50 and abs(b["ev"] - (0.50 / b["cost"] - 1)) < 1e-4 and str(b["in_band"]) == "True"
    m = paper.load(main)
    assert "variant" not in m.columns and len(m) == 1 and m.iloc[0]["token_id"] == "t1"
    assert abs(m.iloc[0]["q_base"] - 0.42) < 1e-9 and abs(m.iloc[0]["ev_base"] - (0.42 / m.iloc[0]["cost"] - 1)) < 1e-4


def test_shadow_quotes_settle_and_summary(tmp_path):
    sh = tmp_path / "shadow.csv"
    cands = pd.DataFrame([_c("t1", 0.50, 0.50, 0.50)])
    paper.record(cands, NOW, sh, q_band=(0.35, 0.65), q_col="q_base", variant="base")
    paper.record(cands, NOW, sh, q_band=(0.35, 0.65), q_col="q_ref", variant="ref")
    late = pd.DataFrame([_c("t1", 0.50, 0.50, 0.50, ask=0.46)]).assign(best_bid=0.44)
    paper.record(late, KO - pd.Timedelta(hours=1), sh, q_col="q_base", variant="base")    # 只更新 base 那一行的报价
    d = paper.load(sh).set_index("variant")
    assert d.loc["base", "close_ask"] == 0.46 and d.loc["ref", "close_ask"] == 0.40
    assert paper.refresh_quotes({"t1": (0.45, 0.47)}, KO - pd.Timedelta(minutes=30), sh) == 2
    res = pd.DataFrame({"league": ["BL1"], "kickoff": [KO], "home": ["A"], "away": ["B"], "finished": [True], "hg": [1], "ag": [0]})
    assert paper.settle(sh, res, KO + pd.Timedelta(hours=3)) == 2
    assert set(paper.load(sh)["variant"]) == {"base", "ref"}                               # 结算写回时 variant 列还在
    text = "\n".join(paper.shadow_summary_lines(sh, n_boot=200))
    assert "## 影子账本" in text and "- base：区间内已记录 1 注（1 场）" in text and "- ref：" in text and "毛 CLV" in text
    assert "还没有记录" in "\n".join(paper.shadow_summary_lines(tmp_path / "none.csv"))


def test_q_base_is_the_model_without_adjustments():
    from blpoly.config import load_config
    from blpoly.features.availability import Absence, Player
    from blpoly.model.dixon_coles import fit_dixon_coles
    from blpoly.model.simulate import simulate_league
    from blpoly.pipeline import MatchInput, evaluate_tokens, price_match
    from blpoly.polymarket.gamma import parse_market
    import json

    hist, _ = simulate_league(seasons=2, seed=3, league="BL1")
    model = fit_dixon_coles(hist, half_life_days=180, kappa=3.0, league="BL1")
    ko = pd.Timestamp(hist["date"].max() + pd.Timedelta(days=7), tz="UTC")
    inp = MatchInput("BL1", "Team00", "Team01", ko, absences={"Team00": [Absence("Star", "Team00", 1.0, "伤", "manual", position="FWD")]},
                     squads={"Team00": [Player("Star", "Team00", "FWD", start_rate=1.0)]})
    p = price_match(inp, model, load_config(None), hist)
    m = {"id": "x", "question": "Team00 vs. Team01: Team00 O/U 1.5", "sportsMarketType": "soccer_team_totals", "line": 1.5,
         "outcomes": json.dumps(["Over", "Under"]), "clobTokenIds": json.dumps(["o", "u"])}
    d = evaluate_tokens(p, parse_market(m, "Team00", "Team01"), {}, load_config(None)).set_index("token_id")
    assert d.loc["o", "q_model"] < d.loc["o", "q_base"]                                     # 主力前锋缺阵：修正后进球更少
    assert abs(d.loc["o", "q_base"] + d.loc["u", "q_base"] - 1) < 1e-9


def test_end_to_end_shadow_ledger(tmp_path, monkeypatch):
    r = E.run(tmp_path, monkeypatch, ask=0.20, extra_cfg="paper: {shadow_variants: [base, ref, 'alt:mv']}\n")
    sh = paper.load(r.dir / "data/paper/shadow.csv")
    assert set(sh["variant"]) == {"base"} and len(sh) > 0                                   # 端到端里没有参考赔率：ref 记不到
    main = pd.read_csv(r.dir / "data/paper/experimental.csv")
    assert "variant" not in main.columns and main["q_base"].notna().all() and main["ev_base"].notna().all()
    rep = E.latest(r.dir, "*_report.md").read_text(encoding="utf-8")
    assert "## 影子账本" in rep and "不认得的变体 ['alt:mv']" in rep.split("## 下注建议")[0]
    q = pd.read_csv(E.latest(r.dir, "*_all_quotes.csv"))
    assert q["q_base"].notna().all() and list(q.columns)[-1] == "q_base"
