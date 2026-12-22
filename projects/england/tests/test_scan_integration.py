"""端到端冒烟测试：把网络部分替换成假数据，跑完整的 scan（paper 下单）与报告生成。"""
import copy

import pandas as pd
import yaml

from engpoly import runner
from engpoly.config import PROJECT_ROOT, Settings
from engpoly.data import polymarket as pm_api
from engpoly.data.polymarket import assign_selections, group_games, parse_book
from engpoly.demo import TEAMS, _fake_event
from engpoly.model.discipline import fit_card_model
from engpoly.model.dixon_coles import fit_dixon_coles, simulate_league
from engpoly.model.markets import summary
from engpoly.model.score_matrix import dc_matrix
from engpoly.storage import DB
from engpoly.utils.teams import TeamResolver


def test_scan_paper_end_to_end(tmp_path, monkeypatch):
    raw = yaml.safe_load((PROJECT_ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    raw = copy.deepcopy(raw)
    raw["leagues"] = {"ELC": raw["leagues"]["ELC"]}           # 走“无 FPL”的英冠分支
    raw["team_aliases"] = {t: t for t in TEAMS}
    cfg = Settings(raw=raw, root=tmp_path)
    ctx = runner.Context(cfg=cfg, db=DB(tmp_path / "t.db"))
    for k in ("FOOTBALL_DATA_ORG_TOKEN", "API_FOOTBALL_KEY", "ODDS_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    df, _ = simulate_league(TEAMS, seasons=2, seed=9, start="2025-08-09")
    df["hy"], df["ay"], df["hr"], df["ar"], df["referee"] = 2, 2, 0, 0, "Ref A"
    df.loc[::17, "hr"] = 1
    ref = df["date"].max() + pd.Timedelta(days=1)
    dc = fit_dixon_coles(df, ref, "ELC")
    cards = fit_card_model(df, ref, "ELC")
    monkeypatch.setattr(runner, "load_models", lambda c, lg, max_age_days=7.0: (dc, cards))

    home, away = "Northbridge", "Eastvale"
    kickoff = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=30)).floor("h")
    lh, la = dc.lambdas(home, away)
    fair = summary(dc_matrix(lh * 0.9, la * 1.1, dc.rho, 15))
    events, raw_books = _fake_event(home, away, kickoff.strftime("%Y-%m-%d %H:%M:%S+00"), fair)
    for e in events:
        e["slug"] = e["slug"].replace("epl-", "elc-")
    resolver = TeamResolver(extra_aliases={t: t for t in TEAMS})

    def fake_discover(tag_id, sport, resolver_=None, hours_ahead=72.0):
        gs = group_games(events, sport, resolver)
        for g in gs:
            assign_selections(g, resolver)
        return gs

    monkeypatch.setattr(pm_api, "discover_games", fake_discover)
    monkeypatch.setattr(pm_api, "fetch_books", lambda ids: {k: parse_book(v) for k, v in raw_books.items()})

    paths = runner.scan(ctx, hours=72, mode="paper", bet=True)
    assert paths["html"].exists() and paths["csv"].exists()
    rep = pd.read_csv(paths["csv"])
    assert len(rep) == 32 and set(rep["盘口"]) == {"胜平负", "让球", "全场大小球", "单队大小球", "双进"}
    fc = ctx.db.query("SELECT * FROM forecasts")
    assert len(fc) == 1 and fc["lam_home"].iloc[0] > 0
    orders = ctx.db.query("SELECT * FROM orders")
    # 有边际的话会产生 paper 订单；每单都不超过单注上限
    assert (orders["stake_usd"] <= 0.02 * 1000 + 1e-6).all()
    assert set(orders["status"]) <= {"paper_open"}
    total = orders["stake_usd"].sum()
    assert total <= 0.03 * 1000 + 1e-6
