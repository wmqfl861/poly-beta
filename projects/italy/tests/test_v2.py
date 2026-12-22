"""第二代规则（RULE_GEN = "v2"）的测试：跨轮次上限 / 规则族预算 / 不重复下单（P0-4）、只推荐挂单 + 吃单对照（P2-1）、
仓位降档（P2-3）、挂单优势上限和最小下单量（P3）、AI 新闻只用主力模型 / 沿用 / 中位数 / 归队校验 / 截断 / 官方首发门槛
（P1-1、P1-2）。默认（v1）行为不变由 tests/test_v1_regression.py 证明。"""
import json
import math
from argparse import Namespace

import pandas as pd
import pytest

import _scan_scenario as sc
from calcio_edge import cli
from calcio_edge.backtest.real import FitParams
from calcio_edge.data.history import add_proxy_xg
from calcio_edge.live import paper
from calcio_edge.live.scanner import LeagueRules, ScanConfig, scan

RULES = {"serie_a": LeagueRules(edge_min=0.04, max_per_market=0.03, max_per_match=0.06, allow_taker=True),
         "serie_b": LeagueRules(edge_min=0.04, max_per_market=0.015, max_per_match=0.03, allow_taker=True)}
FIT = FitParams(60.0, 0.7, 1.2, 45.0, 0.8, True, {"serie_a": 0.3, "serie_b": 0.2})


def _scan(history, book=None, adjust=None, **kw):
    df, _ = add_proxy_xg(history)
    now = history.date.max() + pd.Timedelta(days=1)
    cfg = ScanConfig(rules=kw.pop("rules", RULES), **{**sc.cfg_kwargs("loose"), **kw})
    return scan(df, sc.events(now), book or sc.book_fn, None, cfg, FIT, now=now, adjust=adjust), now


# ---------------- 扫描器的 v2 参数 ----------------

def test_rule_family():
    assert paper.rule_family("挑剔规则v2+新闻·首发后") == "挑剔规则v2+新闻"
    assert paper.rule_family("挑剔规则v2+新闻·不限时段") == "挑剔规则v2+新闻"
    assert paper.rule_family("挑剔规则v2+新闻") == "挑剔规则v2+新闻"
    assert paper.rule_family("挑剔规则v2+新闻·吃单对照·首发后") == "挑剔规则v2+新闻·吃单对照"
    assert paper.rule_family("挑剔规则v2") != paper.rule_family("挑剔规则v2+新闻")
    assert paper.rule_family("自定义：v2，定价model，新闻，不限时段，无比分修正") == paper.rule_family("自定义：v2，定价model，新闻，开赛前1-3小时，无比分修正")


def test_rule_labels_v2():
    a = Namespace(act_window="1,3", kinds=cli.SELECTIVE["kinds"], prob_band=cli.SELECTIVE["prob_band"], edge_max=0.12,
                  maker_only_b=False)
    tilt = {"serie_a": {"c00": -0.1}}
    lab = lambda **k: cli._rule_label(Namespace(**{**vars(a), **k.pop("ns", {})}), "model", 0.04, 0.04, tilt, gen="v2", **k)  # noqa: E731
    assert lab(news=True) == "挑剔规则v2+新闻" and lab() == "挑剔规则v2"
    assert lab(news=True, ns={"act_window": cli.POST_LINEUP_WINDOW}) == "挑剔规则v2+新闻·首发后"
    assert lab(news=True, ns={"act_window": "all"}) == "挑剔规则v2+新闻·不限时段"
    assert lab(news=True, taker_control=True) == "挑剔规则v2+新闻·吃单对照"
    assert cli._rule_label(a, "model", 0.04, 0.04, tilt, news=True, gen="v1") == "挑剔规则+新闻"  # v1：旧名字


def test_held_committed_open_total(history):
    base, _ = _scan(history)
    acts = base[base["动作"] != "观望"]
    assert len(acts)
    tok = acts["token"].iloc[0]
    cid_rows = base[base["token"] == tok]
    # 已持有这个盘口（任一方向）：两边都只记录不下单，备注“已有仓位”
    held, _ = _scan(history, held={str(tok)})
    same_mkt = held[held["盘口"] == cid_rows["盘口"].iloc[0]]
    same_mkt = same_mkt[(same_mkt["主队"] == cid_rows["主队"].iloc[0])]
    assert set(same_mkt["动作"]) == {"观望"} and "已有仓位" in set(same_mkt["备注"])
    # 这场已经用满单场预算：这场不再下单
    h, a = acts["主队"].iloc[0], acts["客队"].iloc[0]
    lg = acts["联赛"].iloc[0]
    full = RULES[lg].max_per_match * 1000
    com, _ = _scan(history, committed={(h, a): full})
    assert (com[(com["主队"] == h) & (com["客队"] == a)]["建议金额"] == 0).all()
    # 未结算合计已经到上限：这次一笔都不下
    tot, _ = _scan(history, open_total=0.15 * 1000)
    assert tot["建议金额"].sum() == pytest.approx(0.0)
    half, _ = _scan(history, open_total=0.10 * 1000)
    assert half["建议金额"].sum() <= 50.0 + 1e-6


def test_maker_edge_cap_without_bids(history):
    """A4：没有买单、卖一很低（优势远超 12 点）时，以前会落到挂单分支按卖一 − 1 价位挂满仓位；v2 不挂。"""
    def book(tok):
        return {"bids": [], "asks": [(0.10, 500.0)]}

    old, _ = _scan(history, book=book, edge_max=0.12, rules={k: LeagueRules(0.04, 0.03, 0.06, False) for k in RULES})
    new, _ = _scan(history, book=book, edge_max=0.12, maker_edge_cap=True,
                   rules={k: LeagueRules(0.04, 0.03, 0.06, False) for k in RULES})
    far = lambda d: d[(d["动作"] == "挂单") & (d["公允价"] - d["挂单价"] > 0.12)]  # noqa: E731
    assert len(far(old)) > 0  # 以前：优势 12 点以上的照样挂单
    assert far(new).empty and (new["备注"] == "优势超过上限").any()


def test_min_shares(history):
    small = dict(bankroll=40.0)
    a, _ = _scan(history, **small)
    b, _ = _scan(history, min_shares=True, **small)
    assert (a["动作"] != "观望").any() and (a.loc[a["动作"] != "观望", "份数"] < 5).any()
    assert not ((b["动作"] != "观望") & (b["份数"] < 5)).any() and (b["备注"] == "不到最小下单量").any()


def test_taker_fixed_stake_and_no_makers(history):
    t, _ = _scan(history, makers=False, taker_fixed_stake=5.0)
    acts = t[t["动作"] != "观望"]
    assert len(acts) and set(acts["动作"]) == {"吃单"}
    assert (acts["建议金额"] <= 5.0 + 1e-9).all()


def test_require_official(history):
    adj = sc.adjust().assign(official_home=[True, False], official_away=[True, False])
    s, _ = _scan(history, adjust=adj, require_official=True)
    b = s[(s["主队"] == "B02")]
    assert set(b["动作"]) == {"观望"} and "没有确认官方首发，这一轮不下单" in set(b["备注"])
    other = s[(s["主队"] != "A00") & (s["主队"] != "B02")]
    assert set(other["动作"]) == {"观望"}  # 调整表里没有的比赛也没有官方首发


def test_open_exposure_counts_family_only():
    led = pd.DataFrame([
        {"规则": "挑剔规则v2+新闻", "状态": "待开赛", "主队": "Como", "客队": "Bologna", "金额": 10.0, "condition_id": "0xa", "token": "1"},
        {"规则": "挑剔规则v2+新闻·首发后", "状态": "待开赛", "主队": "Como", "客队": "Bologna", "金额": 5.0, "condition_id": None, "token": "3"},
        {"规则": "挑剔规则v2", "状态": "待开赛", "主队": "Como", "客队": "Bologna", "金额": 7.0, "condition_id": "0xb", "token": "5"},
        {"规则": "挑剔规则v2+新闻", "状态": "已结算", "主队": "Inter", "客队": "Roma", "金额": 9.0, "condition_id": "0xc", "token": "7"},
    ])
    com, held, tot = paper.open_exposure(led, "挑剔规则v2+新闻")
    assert com == {("Como", "Bologna"): 15.0} and tot == 15.0 and held == {"0xa", "1", "3"}


# ---------------- 命令行：跨轮次、吃单对照、内部对照 ----------------

def _cli_env(monkeypatch, tmp_path, now):
    from calcio_edge.data import polymarket

    evs = sc.events(now)
    monkeypatch.setattr(polymarket, "get_sports", lambda: [])
    monkeypatch.setattr(polymarket, "list_events", lambda series_id=None, **k: evs["serie_a" if series_id == "10203" else "serie_b"])

    def fake_prefetch(events, workers=6, fetch=None, only_events=None):
        toks = set(polymarket.event_tokens(only_events)) if only_events is not None else None
        return lambda tok: None if toks is not None and str(tok) not in toks else sc.book_fn(tok)

    monkeypatch.setattr(polymarket, "prefetched_book_fn", fake_prefetch)
    tilt = {"c00": -0.1, "cd": 0.1, "cdc": 0.2, "c1": 0.2}
    calib = {lg: {"beta": 0.3, "k": 0.6, "theta": 0.02, "n": 500, "week_start": "2026-12-07", "tilt": tilt}
             for lg in ("serie_a", "serie_b")}
    (tmp_path / "calib.json").write_text(json.dumps({"params": calib, "生成时间": "2026-12-12 00:51:02"}), "utf-8")
    monkeypatch.setattr(cli, "RULE_GEN", "v2")


def _v2_scan(data_dir, tmp_path, *extra):
    cli.main(["scan", "--data", str(data_dir), "--log", str(tmp_path / "s.csv"), "--ledger", str(tmp_path / "led.csv"),
              "--calib", str(tmp_path / "calib.json"), *extra])  # 默认参数 = 挑剔规则（规则名“挑剔规则v2…”）


def test_v2_cross_round_caps_and_no_repeats(data_dir, tmp_path, monkeypatch):
    now = pd.Timestamp.now(tz="UTC").tz_convert(None)
    _cli_env(monkeypatch, tmp_path, now)
    avail = tmp_path / "avail.csv"
    sc.adjust().assign(news_ok=True).to_csv(avail, index=False)
    for extra in (["--act-window", "all"], [], []):  # 不限时段一轮、赛前一轮、30 分钟后又一轮
        _v2_scan(data_dir, tmp_path, "--availability", str(avail), *extra)
    led = paper.load(tmp_path / "led.csv")
    assert len(led) and led["规则"].str.contains("v2").all()
    led["族"] = led["规则"].map(paper.rule_family)
    assert set(led["族"]) <= {"挑剔规则v2+新闻", "挑剔规则v2", "挑剔规则v2+新闻·吃单对照"}
    for fam, g in led.groupby("族"):
        # 同一规则族里同一盘口（任一方向）只记一次
        key = g["condition_id"].fillna(g["token"])
        assert not key.duplicated().any(), fam
        # 单场 ≤ 2%、未结算合计 ≤ 6%（本金 1000）
        assert g.groupby(["主队", "客队"])["金额"].sum().max() <= 20.0 + 1e-6, fam
        assert g["金额"].sum() <= 60.0 + 1e-6, fam
    main = led[led["族"] == "挑剔规则v2+新闻"]
    assert set(main["动作"]) <= {"挂单"}  # 给用户的推荐只有挂单
    assert (main["金额"] <= 10.0 + 1e-6).all()  # 单盘口 1%
    tc = led[led["族"] == "挑剔规则v2+新闻·吃单对照"]
    assert set(tc["动作"]) <= {"吃单"} and (tc["金额"] <= 5.0 + 1e-6).all()
    assert set(zip(main["主队"], main["客队"])) | set(zip(tc["主队"], tc["客队"])) <= {("A00", "A01"), ("B02", "B03")}
    plain = led[led["族"] == "挑剔规则v2"]
    assert len(plain) and set(plain["动作"]) <= {"挂单"}  # 不加新闻的内部对照有自己的预算


def test_v2_control_budget_independent(data_dir, tmp_path, monkeypatch):
    """主规则族用满了预算，不影响对照组（各算各的）。"""
    now = pd.Timestamp.now(tz="UTC").tz_convert(None)
    _cli_env(monkeypatch, tmp_path, now)
    avail = tmp_path / "avail.csv"
    sc.adjust().assign(news_ok=True).to_csv(avail, index=False)
    fake = pd.DataFrame([{"编号": "x", "记录时间": now, "规则": "挑剔规则v2+新闻", "联赛": "serie_a", "主队": "Z", "客队": "Y",
                          "开球": now + pd.Timedelta(hours=5), "token": "zz", "动作": "挂单", "单价": 0.5, "份数": 120.0,
                          "金额": 60.0, "状态": "待开赛"}]).reindex(columns=paper.COLS)
    paper.save(fake, tmp_path / "led.csv")
    _v2_scan(data_dir, tmp_path, "--availability", str(avail), "--act-window", "all")
    led = paper.load(tmp_path / "led.csv")
    fam = led["规则"].map(paper.rule_family)
    assert (fam == "挑剔规则v2+新闻").sum() == 1  # 主规则族的未结算合计已到 6%：不再下单
    assert (fam == "挑剔规则v2").sum() > 0       # 对照组照常


def test_paper_run_v2_post_round_requires_official(tmp_path, monkeypatch):
    calls = []

    def fake_main(argv):
        calls.append(argv)
        if argv[0] == "news":
            pd.DataFrame([{"home": "Como", "away": "Bologna", "dlog_home": 0.0, "dlog_away": 0.0}]).to_csv(
                argv[argv.index("--out") + 1], index=False)
            return cli.NEWS_OK

    monkeypatch.setattr(cli, "main", fake_main)
    monkeypatch.setattr(cli, "fetch_fixtures", lambda *a, **k: None)
    monkeypatch.setattr(cli, "RULE_GEN", "v2")
    now = pd.Timestamp.now(tz="UTC").tz_convert(None).floor("min")
    log = tmp_path / "signals.csv"
    pd.DataFrame([{"扫描时间": now - pd.Timedelta(hours=1), "联赛": "serie_a", "主队": "Como", "客队": "Bologna",
                   "开球": now + pd.Timedelta(hours=0.5)}]).to_csv(log, index=False)
    args = Namespace(ledger=str(tmp_path / "led.csv"), out=str(tmp_path / "rep"), data=str(tmp_path / "none"), log=str(log),
                     force_scan=False, availability=str(tmp_path / "a.csv"), no_news=False, strict_exit=False, no_refresh=True,
                     fixtures=str(tmp_path / "fx.json"), lock=str(tmp_path / "l"), run_log=str(tmp_path / "r.log"))
    cli.cmd_paper_run(args)
    post = [c for c in calls if c[0] == "scan" and cli.POST_LINEUP_WINDOW in c]
    assert post and "--require-official" in post[0]


# ---------------- AI 新闻（v2） ----------------

def test_call_json_primary_rejects_backup():
    from calcio_edge.news.llm_client import LLMRouter, Provider

    seen = []

    def transport(url, headers, payload, timeout):
        seen.append(payload["model"])
        if payload["model"] == "main":
            raise RuntimeError("retryable 429")
        return {"choices": [{"message": {"content": json.dumps({"team": "X", "confidence": 0.5})}}]}

    from calcio_edge.news.team_assessment import parse_assessment

    import tempfile

    with tempfile.TemporaryDirectory() as d:
        r = LLMRouter([Provider("zhipu", "http://x", "main", None, rpm=6000), Provider("zhipu-backup", "http://x", "backup", None, rpm=6000)],
                      cache_path=f"{d}/c.json", transport=transport)
        r.cache["k"] = {"provider": "zhipu-backup", "result": {"team": "X", "confidence": 0.0}}
        import calcio_edge.news.llm_client as lc

        orig = lc.time.sleep
        lc.time.sleep = lambda s: None
        try:
            res, prov = r.call_json_primary([{"role": "user", "content": "x"}], parse_assessment, "k")
        finally:
            lc.time.sleep = orig
        assert res is None and prov is None
        assert seen == ["main", "main"]  # 只试主力模型 2 次，不换备用模型
        assert r.cache["k"]["provider"] == "zhipu-backup"  # 备用模型的旧结果没被采用，也没有新写缓存
        # 普通 call_json（v1）照旧会换备用模型
        lc.time.sleep = lambda s: None
        try:
            res2, prov2 = r.call_json([{"role": "user", "content": "y"}], parse_assessment, "k2")
        finally:
            lc.time.sleep = orig
        assert prov2 == "zhipu-backup"


def test_validate_players_removes_opponent():
    from calcio_edge.news.team_assessment import PlayerImpact, TeamAssessment, roster_names, validate_players

    a = TeamAssessment(team="Udinese", confidence=0.8, players=[
        PlayerImpact(name="Kvernadze", status="out", p_start=0.0, attack_change_pct=-1.0, defence_change_pct=0.0, evidence="x"),
        PlayerImpact(name="Thauvin", status="out", p_start=0.0, attack_change_pct=-8.0, defence_change_pct=0.0, evidence="x"),
        PlayerImpact(name="Nobody Known", status="doubtful", p_start=0.5, attack_change_pct=-6.0, defence_change_pct=0.0, evidence="x")])
    own = roster_names(["Okoye GK 9/10", "Thauvin FWD 8/10, not in last 3"], "Okoye (GK), Bijol (DEF)")
    opp = roster_names(["Giorgi Kvernadze", "Cerofolini GK 10/10"])
    assert "thauvin" in own and "giorgi kvernadze" in opp
    v, removed, clipped = validate_players(a, own, opp)
    assert removed == ["Kvernadze"] and clipped == 1
    names = {p.name: p for p in v.players}
    assert "Kvernadze" not in names and names["Thauvin"].attack_change_pct == -8.0
    assert names["Nobody Known"].attack_change_pct == -2.0  # 两边名单都没有：截到 ±2%
    assert validate_players(a, set(), set())[0] is a  # 没有名单：不校验


class _Router:
    def __init__(self, att_by_team, provider="zhipu", fail=()):
        self.att, self.provider, self.fail, self.cache = att_by_team, provider, set(fail), {}

    def call_json_primary(self, msgs, parse, key):
        from calcio_edge.news.team_assessment import TeamAssessment

        team = msgs[1]["content"].split("\n")[0].split("TEAM: ")[1].split(" (")[0]
        if team in self.fail:
            return None, None
        return TeamAssessment(team=team, confidence=1.0, other_attack_change_pct=self.att.get(team, 0.0)), self.provider

    call_json = call_json_primary


def _news(tmp_path, monkeypatch, router, now, official=False):
    from calcio_edge.news import llm_client, team_assessment

    class P:
        name, model, api_key_env, extra = "zhipu", "glm-test", "X", {}

    router.providers = [P()]
    monkeypatch.setattr(llm_client, "LLMRouter", lambda *a, **k: router)
    monkeypatch.setattr(team_assessment, "collect_headlines", lambda *a, **k: [{"title": "news", "time": "2026-12-14T06:00:00"}])
    monkeypatch.setattr(cli, "_canonical_names", lambda d: None)
    monkeypatch.setattr(cli, "RULE_GEN", "v2")
    a = Namespace(cache=str(tmp_path / "cache"), data=str(tmp_path / "none"), no_roster=True, hours=72.0, workers=1, kappa=0.5,
                  kappa_b=0.5, news_mode="supremacy", out=str(tmp_path / "avail.csv"), log_dir=str(tmp_path / "logs"),
                  official_xi=official)
    fx = pd.DataFrame([{"fixture_id": "f", "league": "serie_a", "kickoff": now.tz_convert(None) + pd.Timedelta(hours=2),
                        "home": "Como", "away": "Bologna"}])
    cli._news_team_mode(a, fx, now, ["serie_a"])
    return pd.read_csv(tmp_path / "avail.csv"), pd.read_csv(tmp_path / "logs" / cli.AI_LOG_V2), fx


def _prior(tmp_path, fx, now, rows):
    """在 v2 日志里预先放几次“之前的主力模型结果”。"""
    (tmp_path / "logs").mkdir(exist_ok=True)
    recs = []
    for k, (team, att, official, hours_ago) in enumerate(rows):
        recs.append({c: None for c in cli.AI_LOG_V2_COLS} | {
            "抓取时间": (now - pd.Timedelta(hours=hours_ago)).strftime("%Y-%m-%dT%H:%M:%SZ"), "kickoff": str(fx["kickoff"].iloc[0]),
            "team": team, "provider": "zhipu", "official": official, "输入哈希": f"h{k}", "进攻效应": math.log1p(att / 100),
            "防守效应": 0.0, "用法": "本次"})
    pd.DataFrame(recs, columns=cli.AI_LOG_V2_COLS).to_csv(tmp_path / "logs" / cli.AI_LOG_V2, index=False)


def test_v2_median_of_recent_results(tmp_path, monkeypatch):
    now = pd.Timestamp.now(tz="UTC")
    fx_k = now.tz_convert(None) + pd.Timedelta(hours=2)
    fx = pd.DataFrame({"kickoff": [fx_k]})
    _prior(tmp_path, fx, now, [("Como", -8.0, False, 1.0), ("Como", -3.0, False, 2.0), ("Como", -20.0, True, 0.5),
                               ("Como", -15.0, False, 7.0)])  # 官方首发那次、7 小时前那次都不算
    adj, log, _ = _news(tmp_path, monkeypatch, _Router({"Como": -4.0}), now)
    row = log[log["team"] == "Como"].iloc[-1]
    assert row["用法"] == "中位数(3)" and row["采用进攻效应"] == pytest.approx(math.log1p(-0.04), abs=1e-6)
    s = 0.5 * math.log1p(-0.04) / 2  # 强弱模式：(主队进攻 − 0) / 2
    assert adj["dlog_home"].iloc[0] == pytest.approx(s, abs=1e-6) and bool(adj["news_ok"].iloc[0])


def test_v2_fallback_and_no_news(tmp_path, monkeypatch):
    now = pd.Timestamp.now(tz="UTC")
    fx = pd.DataFrame({"kickoff": [now.tz_convert(None) + pd.Timedelta(hours=2)]})
    _prior(tmp_path, fx, now, [("Como", -6.0, False, 1.0)])
    adj, log, _ = _news(tmp_path, monkeypatch, _Router({}, fail=("Como",)), now)
    row = log[(log["team"] == "Como")].iloc[-1]
    assert row["用法"] == "沿用" and bool(adj["news_ok"].iloc[0]) and "沿用" in adj["home_news"].iloc[0]
    # 另一个目录（没有之前的结果）：两队都失败，这场当作没有新闻
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    adj2, _, _ = _news(fresh, monkeypatch, _Router({}, fail=("Como",)), now)
    assert not bool(adj2["news_ok"].iloc[0])


def test_v2_clip_match_adjustment(tmp_path, monkeypatch):
    now = pd.Timestamp.now(tz="UTC")
    adj, _, _ = _news(tmp_path, monkeypatch, _Router({"Como": -15.0, "Bologna": 15.0}), now)
    assert abs(adj["dlog_home"].iloc[0]) <= 0.06 + 1e-12 or abs(adj["dlog_home"].iloc[0]) < 0.06
    big = _Router({"Como": -15.0, "Bologna": 15.0})
    # 用更大的 κ 让调整量超过 0.06：截到 ±0.06，摘要里标出来
    from calcio_edge.news import llm_client

    class P:
        name, model, api_key_env, extra = "zhipu", "glm-test", "X", {}

    big.providers = [P()]
    monkeypatch.setattr(llm_client, "LLMRouter", lambda *a, **k: big)
    a = Namespace(cache=str(tmp_path / "cache"), data=str(tmp_path / "none"), no_roster=True, hours=72.0, workers=1, kappa=1.0,
                  kappa_b=1.0, news_mode="full", out=str(tmp_path / "avail2.csv"), log_dir=str(tmp_path / "logs2"), official_xi=False)
    fx = pd.DataFrame([{"fixture_id": "f", "league": "serie_a", "kickoff": now.tz_convert(None) + pd.Timedelta(hours=2),
                        "home": "Como", "away": "Bologna"}])
    cli._news_team_mode(a, fx, now, ["serie_a"])
    d = pd.read_csv(tmp_path / "avail2.csv")
    assert max(abs(d["dlog_home"].iloc[0]), abs(d["dlog_away"].iloc[0])) == pytest.approx(0.06)
    assert "截到 ±0.06" in d["home_news"].iloc[0]


# ---------------- P2-6 撤单 ----------------

def test_maker_fill_stops_at_cancel():
    rec, ko = pd.Timestamp("2026-12-12 17:00"), pd.Timestamp("2026-12-12 19:45")
    t0 = int(rec.tz_localize("UTC").timestamp())
    r = {"记录时间": rec, "开球": ko, "单价": 0.50, "份数": 10.0, "token": "tok", "买一": 0.49, "动作": "挂单"}
    tr = [(t0 + 3600, "tok", 0.49, 50.0)]
    assert paper.maker_fill(r, tr)[0] == 1.0
    assert paper.maker_fill({**r, "撤单时间": str(rec + pd.Timedelta(minutes=30))}, tr)[0] == 0.0  # 成交在撤单之后：不算
    assert paper.maker_fill({**r, "撤单时间": str(rec + pd.Timedelta(hours=2))}, tr)[0] == 1.0


def test_stale_makers_and_mark_cancelled(tmp_path):
    now = pd.Timestamp("2026-12-12 17:30")
    rows = [{"编号": f"c{k}", "记录时间": "2026-12-12 17:00:00", "规则": rule, "联赛": "serie_a", "主队": "Como",
             "客队": "Bologna", "开球": "2026-12-12 19:45:00", "token": tok, "动作": act, "单价": px, "份数": 10.0,
             "金额": 10 * px, "状态": st}
            for k, (rule, tok, act, px, st) in enumerate((
                ("挑剔规则v2+新闻", "a", "挂单", 0.55, "待开赛"),          # 公允价降到 0.57：0.57 − 0.04 < 0.55 → 撤
                ("挑剔规则v2+新闻·首发后", "b", "挂单", 0.50, "待开赛"),   # 同一规则族，公允价 0.60：还够便宜 → 不撤
                ("挑剔规则v2", "a", "挂单", 0.55, "待开赛"),               # 别的规则族：不归这次管
                ("挑剔规则v2+新闻", "c", "吃单", 0.55, "待开赛"),          # 吃单不撤
                ("挑剔规则v2+新闻", "d", "挂单", 0.55, "已结算")))]        # 已结算不动
    led = pd.DataFrame(rows).reindex(columns=paper.COLS)
    path = tmp_path / "led.csv"
    paper.save(led, path)
    sig = pd.DataFrame({"token": ["a", "b", "c", "d"], "公允价": [0.57, 0.60, 0.50, 0.40]})
    keys = paper.stale_makers(paper.load(path), sig, "挑剔规则v2+新闻", {"serie_a": 0.04}, now)
    assert keys == [("c0", "挑剔规则v2+新闻")]
    assert paper.mark_cancelled(path, keys, now) == 1
    after = paper.load(path)
    assert after.loc[after["编号"] == "c0", "撤单时间"].iloc[0] == "2026-12-12 17:30:00"
    assert paper.mark_cancelled(path, keys, now + pd.Timedelta(hours=1)) == 0  # 撤过的不再改
    assert paper.stale_makers(after, sig, "挑剔规则v2+新闻", {"serie_a": 0.04}, now) == []


def test_v2_scan_cancels_stale_maker(data_dir, tmp_path, monkeypatch):
    now = pd.Timestamp.now(tz="UTC").tz_convert(None)
    _cli_env(monkeypatch, tmp_path, now)
    avail = tmp_path / "avail.csv"
    sc.adjust().assign(news_ok=True).to_csv(avail, index=False)
    _v2_scan(data_dir, tmp_path, "--availability", str(avail), "--act-window", "all")
    led = paper.load(tmp_path / "led.csv")
    mk = led[(led["规则"] == "挑剔规则v2+新闻·不限时段") & (led["动作"] == "挂单")]
    assert len(mk)
    # 假装第一张挂单挂得比现在的公允价 − 门槛更高（例如之后新闻把公允价拉低了）：下一轮应当撤
    i = mk.index[0]
    led.loc[i, "单价"] = 0.95
    paper.save(led, tmp_path / "led.csv")
    _v2_scan(data_dir, tmp_path, "--availability", str(avail), "--act-window", "all")
    after = paper.load(tmp_path / "led.csv")
    assert isinstance(after.loc[i, "撤单时间"], str) and after["撤单时间"].notna().sum() == 1
    # v1：从不撤单
    monkeypatch.setattr(cli, "RULE_GEN", "v1")
    v1dir = tmp_path / "v1"
    v1dir.mkdir()
    cli.main(["scan", "--data", str(data_dir), "--log", str(v1dir / "s.csv"), "--ledger", str(v1dir / "led.csv"),
              "--calib", str(tmp_path / "calib.json"), "--availability", str(avail), "--act-window", "all"])
    l1 = paper.load(v1dir / "led.csv")
    l1.loc[l1["动作"] == "挂单", "单价"] = 0.95
    paper.save(l1, v1dir / "led.csv")
    cli.main(["scan", "--data", str(data_dir), "--log", str(v1dir / "s.csv"), "--ledger", str(v1dir / "led.csv"),
              "--calib", str(tmp_path / "calib.json"), "--availability", str(avail), "--act-window", "all"])
    assert paper.load(v1dir / "led.csv")["撤单时间"].isna().all()
