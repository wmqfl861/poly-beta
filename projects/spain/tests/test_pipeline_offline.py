"""主流程集成测试：所有外部接口都用假响应代替。"""
import copy
import json
from datetime import datetime, timedelta, timezone

import numpy as np

from lpoly.config import DEFAULTS
from lpoly.demo import simulate
from lpoly.pipeline import Pipeline
from tests.test_parsers import FakeHttp, Resp

UTC = timezone.utc


def make_cfg(tmp_path):
    cfg = copy.deepcopy(DEFAULTS)
    for k in ("data_dir", "cache_dir", "models_dir", "reports_dir"):
        (tmp_path / k).mkdir()
        cfg["paths"][k] = str(tmp_path / k)
    cfg["paths"]["db"] = str(tmp_path / "t.sqlite")
    cfg["leagues"] = {"SP1": cfg["leagues"]["SP1"]}
    cfg["rfef"]["enabled"] = False
    # 不联网：结构化伤停名单（Biwenger / FútbolFantasy）走的是 Pipeline.http，不在下面的假接口里。
    # 2026-12-14 修好 P1-3（扫描里刚抓的名单当次就用）以后，这里不关掉就会把真实网站的名单带进测试
    cfg["news"]["structured"]["enabled"] = False
    cfg["understat"]["enabled"] = True        # 2026-12-14 起默认关闭（P1-8）；这些测试用假的 Understat 球员数据
    # 这些测试针对其他功能：下注规则的区间、只买第一个代币、离开球时间窗另有单测
    cfg["betting"].update(model_prob_range=[0.0, 1.0], sides="both", kickoff_window_hours=None)
    cfg["llm"]["providers"] = []
    cfg["espn"]["extra_competitions"] = []
    for sect in ("odds_api", "football_data_org", "apifootball"):
        cfg[sect]["key_env"] = "LPOLY_TEST_NO_KEY"
    return cfg


def _setup(tmp_path, cfg_patch=None):
    cfg = make_cfg(tmp_path)
    if cfg_patch:
        cfg_patch(cfg)
    pl = Pipeline(cfg)
    res, _, _ = simulate(np.random.default_rng(3))
    pl._results = res
    ko = datetime.now(UTC) + timedelta(days=2)
    ko_s = ko.strftime("%Y-%m-%dT%H:%MZ")
    state = {"done": False, "date": ko_s}

    def scoreboard(params):
        comp = state["done"]
        return Resp({"events": [{"id": "9001", "date": state["date"], "status": {"type": {"completed": comp, "state": "post" if comp else "pre"}},
                                 "competitions": [{"competitors": [
                                     {"homeAway": "home", "team": {"displayName": "Real Betis"}, "score": "2" if comp else "0"},
                                     {"homeAway": "away", "team": {"displayName": "Sevilla FC"}, "score": "0"}]}]}]})

    players = {"dates": [], "teams": {}, "players": [
        {"player_name": "Isco", "games": "14", "time": "1100", "npxG": "3.0", "xA": "2.5", "position": "M S", "team_title": "Real Betis"},
        {"player_name": "Bakambu", "games": "14", "time": "900", "npxG": "4.0", "xA": "0.5", "position": "F S", "team_title": "Real Betis"},
        {"player_name": "Rui Silva", "games": "14", "time": "1260", "npxG": "0", "xA": "0", "position": "GK", "team_title": "Real Betis"}]}

    gko = ko.strftime("%Y-%m-%d %H:%M:%S+00")

    def market(q, mtype, outs, toks, line=None):
        return {"id": q, "question": q, "sportsMarketType": mtype, "line": line, "gameId": "77", "gameStartTime": gko,
                "outcomes": json.dumps(outs), "clobTokenIds": json.dumps(toks), "active": True, "acceptingOrders": True,
                "orderMinSize": 5, "orderPriceMinTickSize": 0.01, "feeSchedule": {"rate": 0.05, "exponent": 1}}

    ev = {"slug": f"lal-bet-sev-{ko:%Y-%m-%d}", "title": "Real Betis Balompié vs. Sevilla FC", "markets": [
        market("Will Real Betis Balompié win?", "moneyline", ["Yes", "No"], ["hY", "hN"]),
        market("Real Betis vs. Sevilla: O/U 2.5", "totals", ["Over", "Under"], ["oY", "oN"], 2.5),
        market("Both Teams to Score?", "both_teams_to_score", ["Yes", "No"], ["bY", "bN"])]}

    def books(params):
        out = []
        for item in params["payload"]:
            t = item["token_id"]
            ask = 0.20 if t == "hY" else 0.97   # 主胜严重低估，其余都太贵
            out.append({"asset_id": t, "asks": [{"price": str(ask), "size": "1000"}],
                        "bids": [{"price": str(round(ask - 0.02, 2)), "size": "1000"}], "tick_size": "0.01"})
        return Resp(out)

    def history(params):
        # 窗口内一个 0.31 的成交价；接口还会在窗口结束时刻附上结算价 1.0（不能当收盘价）
        start = int(params.get("start") or params.get("startTs"))
        end = int(params.get("end") or params.get("endTs"))
        return Resp({"history": [{"t": start + 600, "p": 0.31}, {"t": end - 2, "p": 1.0}, {"t": end, "p": 1.0}]})
    fake = FakeHttp([
        ("scoreboard", scoreboard),
        ("getLeagueData", Resp(players)),
        ("/sports", Resp([{"sport": "lal", "tags": "1,100350", "series": "10193"}])),
        ('"series_id": 10193', Resp({"events": [ev]})),
        ('"game_id": 77', Resp({"events": [ev]})),
        ("/books", books),
        ("prices-history", history),
    ])
    for comp in (pl.fd, pl.us, pl.espn, pl.gamma, pl.clob, pl.rfef, pl.odds):
        comp.http = fake

    return pl, state


def test_full_pipeline_with_fake_apis(tmp_path):
    # 缺阵系数按西班牙数据改小后（β_att 0.45 → 0.15），主胜模型概率比中间价高出 10 个点以上，
    # 会走“大分歧复核”；这里测普通下注流程，把复核门槛调高
    pl, state = _setup(tmp_path, lambda cfg: cfg["review"].update(threshold_pts=0.5))
    fx = pl.fixtures(days=5)
    assert list(fx["home"]) == ["Real Betis"] and list(fx["away"]) == ["Sevilla"]
    models = pl.fit(fixtures=fx)
    assert "Real Betis" in models["SP1"].attack
    # 一条已核实的伤停新闻
    pl.store.insert("facts", {"team": "Real Betis", "player": "Isco", "status": "out", "role": "key", "confidence": 0.9,
                              "verified": 1, "tier": 0.8, "published": (datetime.now(UTC) - timedelta(hours=3)).isoformat(),
                              "evidence": "Isco es baja"})
    preds = pl.predict(fx, models)
    p = preds[0]
    assert p["lh"] < p["lh_base"]                       # Isco 缺阵 → 主队 λ 下降
    assert any(m["player"] == "Isco" and m.get("matched") == "Isco" for m in p["home_missing"])
    # 打开与尖锐赔率融合、但这场没有 Pinnacle 赔率 → 不下注
    pl.cfg["model"]["model_weight"] = 0.5
    s0 = pl.scan([{**preds[0], "anchored": False}], mode="none")
    assert not s0["candidates"] and any("尖锐赔率" in x["reason"] for x in s0["skipped"])
    pl.cfg["model"]["model_weight"] = 1.0
    scan = pl.scan(preds, mode="paper")
    assert scan["n_games"] == 1 and len(scan["candidates"]) == 1
    c = scan["candidates"][0]
    assert c.label.startswith("Real Betis 胜") and not c.maker and c.stake > 0
    assert scan["placed"] and scan["placed"][0]["status"] == "open"
    # 再扫一次：同一个代币已有未结算注单，不重复记
    again = pl.scan(preds, mode="paper")
    assert not again["placed"] and len(pl.store.query("SELECT * FROM bets")) == 1

    # 赛后结算：把开球时间改到过去、比分 2:0
    past_dt = datetime.now(UTC) - timedelta(hours=5)
    past = past_dt.isoformat()
    pl.store.execute("UPDATE bets SET kickoff=?, created=?", (past, (datetime.now(UTC) - timedelta(days=1)).isoformat()))
    state["done"], state["date"] = True, past_dt.strftime("%Y-%m-%dT%H:%MZ")   # 真实接口里比赛日期随开球时间一起变
    out = pl.settle()
    assert out["settled"] == 1 and out["n"] == 1 and out["pnl"] > 0
    row = pl.store.query("SELECT * FROM bets")[0]
    assert row["status"] == "won" and abs(row["clv"] - (0.31 - row["price"])) < 1e-9


def _review_cfg(threshold):
    def patch(cfg):
        cfg["review"]["threshold_pts"] = threshold
        cfg["review"]["use_pinnacle"] = False
    return patch


def test_disagreement_review_news_explains(tmp_path):
    """大分歧 + 新闻里有主力缺阵 → 第 2 步不通过：不记模拟单，但写进 disagreements。"""
    pl, state = _setup(tmp_path, _review_cfg(0.02))
    fx = pl.fixtures(days=5)
    models = pl.fit(fixtures=fx)
    pl.store.insert("facts", {"team": "Real Betis", "player": "Isco", "status": "out", "role": "key", "confidence": 0.9,
                              "verified": 1, "tier": 0.8, "published": (datetime.now(UTC) - timedelta(hours=3)).isoformat(),
                              "evidence": "Isco es baja"})
    preds = pl.predict(fx, models)
    scan = pl.scan(preds, mode="paper")
    assert not scan["candidates"] and len(scan["reviews"]) == 1
    r = scan["reviews"][0]
    assert r["status"] == "news" and any("Isco" in m for ck in r["checks"] for m in ck.reasons)
    assert not pl.store.query("SELECT * FROM bets")
    d = pl.store.query("SELECT * FROM disagreements")
    assert len(d) == 1 and d[0]["status"] == "news" and d[0]["opp_token_id"] == "hN"
    pl.scan(preds, mode="paper")                                    # 再扫一次只更新，不重复插入
    d = pl.store.query("SELECT * FROM disagreements")
    assert len(d) == 1 and d[0]["n_seen"] == 2


def test_disagreement_review_passed_then_settled(tmp_path):
    """四步都没问题 → 固定小额、带 disagree 标记的模拟单；赛后同时结算顺模型与反着下注的单位收益。"""
    pl, state = _setup(tmp_path, _review_cfg(0.02))
    fx = pl.fixtures(days=5)
    preds = pl.predict(fx, pl.fit(fixtures=fx))
    scan = pl.scan(preds, mode="paper")
    r = scan["reviews"][0]
    assert r["status"] == "passed", [ck.reasons for ck in r["checks"]]
    bets = pl.store.query("SELECT * FROM bets")
    assert len(bets) == 1 and bets[0]["tag"] == "disagree" and abs(bets[0]["stake"] - 5.0) < 0.05
    past_dt = datetime.now(UTC) - timedelta(hours=5)
    pl.store.execute("UPDATE bets SET kickoff=?, created=?", (past_dt.isoformat(), (datetime.now(UTC) - timedelta(days=1)).isoformat()))
    pl.store.execute("UPDATE disagreements SET kickoff=?, first_seen=?", (past_dt.isoformat(), (datetime.now(UTC) - timedelta(days=1)).isoformat()))
    state["done"], state["date"] = True, past_dt.strftime("%Y-%m-%dT%H:%MZ")
    out = pl.settle()
    assert out["disagreements_settled"] == 1 and out["n"] == 0 and out["disagree_bets"]["n"] == 1
    d = pl.store.query("SELECT * FROM disagreements")[0]
    assert d["result"] == 1 and d["pnl_model"] > 3 and d["pnl_reverse"] == -1.0   # 主胜 2:0；0.20 左右买入
    st = pl.review_stats()
    assert st["settled"] == 1 and not st["tables"]["全部"].empty


def test_pinnacle_reference_only(tmp_path):
    """默认 Pinnacle 只作参照：它不看好也照样按模型推荐，只记下 Pinnacle 概率并标注“差距过大”。"""
    pl, state = _setup(tmp_path, lambda cfg: cfg["review"].update(threshold_pts=0.5))   # 不走大分歧复核
    fx = pl.fixtures(days=5)
    preds = pl.predict(fx, pl.fit(fixtures=fx))
    s0 = pl.scan(preds, mode="none")
    assert len(s0["candidates"]) == 1 and s0["candidates"][0].q_pin is None and not s0["candidates"][0].flags
    pl._pinnacle_lambdas = lambda divs, ttl=0: {("Real Betis", "Sevilla"): (0.7, 1.9)}     # Pinnacle：贝蒂斯很弱
    s = pl.scan(preds, mode="paper")
    c = s["candidates"][0]
    assert len(s["candidates"]) == 1 and c.q_pin < 0.2 and c.flags == "pin_gap" and c.model_base == "own"
    assert not any("Pinnacle" in r["reason"] for r in s["rejected"])
    row = pl.store.query("SELECT * FROM bets")[0]
    assert row["flags"] == "pin_gap" and row["model_base"] == "own" and abs(row["q_pin"] - c.q_pin) < 1e-9
    pl._pinnacle_lambdas = lambda divs, ttl=0: {("Real Betis", "Sevilla"): (1.9, 0.8)}     # Pinnacle：贝蒂斯占优
    c = pl.scan(preds, mode="none")["candidates"][0]
    assert c.q_pin > 0.5 and not c.flags


def test_pinnacle_filter(tmp_path):
    """可选：pinnacle_filter="not_against" 时，Pinnacle 认为价格不便宜就不推荐。"""
    pl, state = _setup(tmp_path, lambda cfg: (cfg["review"].update(threshold_pts=0.5),
                                              cfg["betting"].update(pinnacle_filter="not_against")))
    fx = pl.fixtures(days=5)
    preds = pl.predict(fx, pl.fit(fixtures=fx))
    pl._pinnacle_lambdas = lambda divs, ttl=0: {("Real Betis", "Sevilla"): (0.7, 1.9)}     # Pinnacle：贝蒂斯很弱
    s = pl.scan(preds, mode="none")
    assert not s["candidates"] and any("Pinnacle 不支持" in r["reason"] for r in s["rejected"])
    pl._pinnacle_lambdas = lambda divs, ttl=0: {("Real Betis", "Sevilla"): (1.9, 0.8)}     # Pinnacle：贝蒂斯占优
    s = pl.scan(preds, mode="none")
    assert len(s["candidates"]) == 1 and s["candidates"][0].q_pin > 0.5
