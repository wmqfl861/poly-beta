"""模拟交易账本：记录、去重、结算（Polymarket 结算 / 比分后备 / 挂单是否真成交）、报告、补记。"""
import json
from argparse import Namespace

import numpy as np
import pandas as pd
import pytest

from calcio_edge.live import paper
from calcio_edge.model.markets import Market

KO = pd.Timestamp("2026-12-08 14:00:00")
SCAN = pd.Timestamp("2026-12-08 11:30:00")


def _signals(scan=SCAN):
    base = {"扫描时间": scan, "联赛": "serie_b", "主队": "Vicenza", "客队": "Mantova", "开球": KO, "PM中间价": 0.5}
    return pd.DataFrame([
        {**base, "盘口": "Mantova 胜", "方向": "NO", "token": "111", "condition_id": "0xaaa", "盘口类型": "away_win",
         "盘线": None, "球队": None, "公允价": 0.637, "模型价": 0.637, "买一": 0.53, "卖一": 0.55, "动作": "吃单",
         "挂单价": None, "含费成本": 0.5624, "优势": 0.075, "建议金额": 15.0, "份数": 15.0 / 0.5624},
        {**base, "盘口": "Vicenza进球 大1.5", "方向": "YES", "token": "222", "condition_id": "0xbbb", "盘口类型": "team_total",
         "盘线": 1.5, "球队": "home", "公允价": 0.37, "模型价": 0.37, "买一": 0.31, "卖一": 0.36, "动作": "挂单",
         "挂单价": 0.33, "含费成本": 0.33, "优势": 0.04, "建议金额": 5.0, "份数": 5.0 / 0.33},
        {**base, "盘口": "平局", "方向": "YES", "token": "333", "condition_id": "0xccc", "盘口类型": "draw", "盘线": None,
         "球队": None, "公允价": 0.30, "模型价": 0.30, "买一": 0.28, "卖一": 0.31, "动作": "观望", "挂单价": None,
         "含费成本": 0.32, "优势": -0.02, "建议金额": 0.0, "份数": 0.0},
    ])


def test_market_from_label_round_trip():
    for m in (Market("home_win"), Market("draw"), Market("away_win"), Market("btts"), Market("total", 2.5),
              Market("spread", -1.5, "home"), Market("spread", 1.5, "away"), Market("team_total", 0.5, "away"),
              Market("team_total", 1.5, "home")):
        assert paper.market_from_label(m.label("Vicenza", "Mantova"), "Vicenza", "Mantova") == m
    assert paper.market_from_label("角球 大9.5", "Vicenza", "Mantova") is None


def test_record_only_orders_and_dedupes(tmp_path):
    led_path = tmp_path / "led.csv"
    assert paper.record(_signals(), led_path, "挑剔规则") == (2, 0)
    led = paper.load(led_path)
    assert list(led["动作"]) == ["吃单", "挂单"] and set(led["状态"]) == {"待开赛"}
    taker = led[led["动作"] == "吃单"].iloc[0]
    assert taker["单价"] == pytest.approx(0.5624) and taker["金额"] == pytest.approx(15.0)
    assert taker["condition_id"] == "0xaaa" and taker["盘口类型"] == "away_win"
    # 同一规则、同一 token 还没结算：开赛前再扫到也不重复记
    assert paper.record(_signals(SCAN + pd.Timedelta(minutes=40)), led_path, "挑剔规则") == (0, 2)
    # 换一个规则单独记，评估时分开统计
    assert paper.record(_signals(), led_path, "自定义：门槛3%") == (2, 0)
    assert len(paper.load(led_path)) == 4


def _fake_get(markets):
    def get(url, params):
        return [m for m in markets if params["clob_token_ids"] in json.loads(m["clobTokenIds"])
                and (params.get("closed") == "true") == bool(m["closed"])]
    return get


def _market(yes, no, closed, prices, score=None, ended=True, cid="0xbbb"):
    return {"clobTokenIds": json.dumps([yes, no]), "closed": closed, "outcomePrices": json.dumps(prices),
            "umaResolutionStatus": "resolved" if closed else None, "conditionId": cid,
            "events": [{"score": score, "period": "VFT" if ended else "2H", "ended": ended}] if score else []}


def test_settle_taker_and_maker(tmp_path):
    led_path = tmp_path / "led.csv"
    paper.record(_signals(), led_path, "挑剔规则")
    t0 = int(SCAN.tz_localize("UTC").timestamp())
    ko = int(KO.tz_localize("UTC").timestamp())
    mkts = [_market("110", "111", True, ["0", "1"], "2-1", cid="0xaaa"),      # Mantova 没赢：NO 赢
            _market("222", "223", True, ["1", "0"], "2-1")]                   # Vicenza 进 2 个：大 1.5 赢
    trades = {"0xbbb": [(t0 - 600, "222", 0.30, 100.0),     # 记录之前：不算
                        (t0 + 600, "222", 0.33, 4.0),       # 等于挂单价：我们比买一高、排第一，算
                        (t0 + 900, "223", 0.69, 6.0),       # 另一边 0.69 = 我们这边 0.31，比挂单价低，算
                        (ko + 600, "222", 0.20, 100.0)]}    # 开球后：挂单已清空，不算
    closes = {"111": [(ko - 3600, 0.60)], "222": [(ko - 3500, 0.40)]}
    led = paper.settle(led_path, now=KO + pd.Timedelta(hours=3), get=_fake_get(mkts), trades_fn=trades.get,
                       prices_fn=lambda tok, s, e: closes.get(tok), log=None)
    t = led[led["动作"] == "吃单"].iloc[0]
    assert t["状态"] == "已结算" and t["结果"] == 1.0 and t["比分"] == "2-1"
    assert t["盈亏"] == pytest.approx(15.0 / 0.5624 * (1 - 0.5624))
    assert t["收盘线价值"] == pytest.approx(0.60 - 0.55)  # 开赛价 − 卖一（不含手续费）
    m = led[led["动作"] == "挂单"].iloc[0]
    shares = 5.0 / 0.33
    assert m["成交比例"] == pytest.approx(10.0 / shares)
    assert m["盈亏"] == pytest.approx(10.0 * (1 - 0.33)) and m["状态"] == "已结算"
    assert m["收盘线价值"] == pytest.approx(0.40 - 0.33)
    # 已结算的不再动
    again = paper.settle(led_path, now=KO + pd.Timedelta(hours=5), get=lambda *a: [], trades_fn=lambda c: None,
                         prices_fn=lambda *a: None, log=None)
    assert list(again["盈亏"]) == list(led["盈亏"])


def test_maker_queue_position_and_no_fill(tmp_path):
    r = {"记录时间": SCAN, "开球": KO, "单价": 0.33, "份数": 20.0, "token": "222", "买一": 0.33}
    t0 = int(SCAN.tz_localize("UTC").timestamp())
    tr = [(t0 + 60, "222", 0.33, 50.0), (t0 + 120, "222", 0.32, 5.0)]
    # 挂单价等于当时的买一：前面还有人排队，等于挂单价的成交不算，只算更低的
    assert paper.maker_fill(r, tr)[0] == pytest.approx(5.0 / 20.0)
    assert paper.maker_fill({**r, "买一": 0.30}, tr)[0] == 1.0
    assert paper.maker_fill(r, [])[0] == 0.0
    # 没有成交的挂单：未成交，盈亏 0
    led_path = tmp_path / "led.csv"
    paper.record(_signals().iloc[[1]], led_path, "挑剔规则")
    led = paper.settle(led_path, now=KO + pd.Timedelta(hours=3), get=_fake_get([_market("222", "223", True, ["1", "0"], "2-1")]),
                       trades_fn=lambda c: [], prices_fn=lambda *a: None, log=None)
    assert led["状态"].iloc[0] == "未成交" and led["盈亏"].iloc[0] == 0.0 and np.isnan(led["收盘线价值"].iloc[0])


def test_settle_score_fallback_and_pending(tmp_path):
    led_path = tmp_path / "led.csv"
    sig = _signals()
    later = sig.iloc[[0]].assign(开球=KO + pd.Timedelta(days=1), token="999")
    paper.record(pd.concat([sig, later]), led_path, "挑剔规则")
    # Polymarket 还没结算，但赛事信息里有终场比分 2-0：Vicenza 大 1.5 赢、Mantova 胜 NO 赢
    mkts = [_market("110", "111", False, ["0.01", "0.99"], "2-0", cid="0xaaa"),
            _market("222", "223", False, ["0.99", "0.01"], "2-0")]
    t0 = int(SCAN.tz_localize("UTC").timestamp())
    led = paper.settle(led_path, now=KO + pd.Timedelta(hours=3), get=_fake_get(mkts),
                       trades_fn=lambda c: [(t0 + 60, "222", 0.30, 100.0)], prices_fn=lambda *a: None, log=None)
    done = led[led["状态"] == "已结算"]
    assert len(done) == 2 and set(done["结果"]) == {1.0} and set(done["比分"]) == {"2-0"}
    assert all(done["备注"].str.startswith("按比分"))
    assert led.loc[led["token"] == "999", "状态"].iloc[0] == "待开赛"
    # 开球不到 2.5 小时：先不结算
    led_path2 = tmp_path / "led2.csv"
    paper.record(sig, led_path2, "挑剔规则")
    led2 = paper.settle(led_path2, now=KO + pd.Timedelta(hours=1), get=_fake_get(mkts), trades_fn=lambda c: [],
                        prices_fn=lambda *a: None, log=None)
    assert set(led2["状态"]) == {"待结算"}
    # 比赛还没结束、Polymarket 也没结算：留着下次
    led3 = paper.settle(led_path2, now=KO + pd.Timedelta(hours=3),
                        get=_fake_get([_market("110", "111", False, ["0.5", "0.5"], "1-1", ended=False, cid="0xaaa")]),
                        trades_fn=lambda c: [], prices_fn=lambda *a: None, log=None)
    assert set(led3["状态"]) == {"待结算"}
    # 用本地历史数据的比分兜底
    hist = pd.DataFrame({"date": [KO.normalize()], "home": ["Vicenza"], "away": ["Mantova"], "hg": [0], "ag": [1]})
    led4 = paper.settle(led_path2, now=KO + pd.Timedelta(hours=3), history=hist, get=lambda *a: [],
                        trades_fn=lambda c: None, prices_fn=lambda *a: None, log=None)
    t = led4[led4["动作"] == "吃单"].iloc[0]
    assert t["比分"] == "0-1" and t["结果"] == 0.0  # Mantova 赢了，NO 输
    assert led4[led4["动作"] == "挂单"]["状态"].iloc[0] == "待结算"  # 拿不到盘口成交记录：不猜，下次再结算


def test_report_and_import(tmp_path):
    led_path = tmp_path / "led.csv"
    log = tmp_path / "signals.csv"
    old = _signals().drop(columns=["condition_id", "盘口类型", "盘线", "球队"])  # 老日志没有这几列
    old.to_csv(log, index=False)
    _signals(SCAN + pd.Timedelta(hours=1)).to_csv(log, mode="a", header=False, index=False, columns=list(old.columns))
    n, skipped = paper.import_signals(log, led_path, "挑剔规则·不限时段", since=SCAN, until=SCAN + pd.Timedelta(minutes=1))
    assert (n, skipped) == (2, 0)
    led = paper.load(led_path)
    assert list(led["盘口类型"]) == ["away_win", "team_total"] and led["球队"].iloc[1] == "home"
    mkts = [_market("110", "111", True, ["0", "1"], "2-1", cid="0xaaa"), _market("222", "223", True, ["0", "1"], "1-1")]
    t0 = int(SCAN.tz_localize("UTC").timestamp())
    led = paper.settle(led_path, now=KO + pd.Timedelta(hours=3), get=_fake_get(mkts),
                       trades_fn=lambda c: [(t0 + 60, "222", 0.2, 100.0)], prices_fn=lambda *a: None, log=None)
    assert led["condition_id"].iloc[1] == "0xbbb"  # 结算时从 Polymarket 补上 condition_id
    assert led["盈亏"].iloc[1] == pytest.approx(-5.0)
    p = paper.report(led, tmp_path / "rep")
    text = p.read_text("utf-8")
    assert "## 主线：默认规则" in text and "## 逐笔" in text and "挑剔规则·不限时段" in text
    assert "## 各规则明细（同一盘口在几套规则里重复出现，不可加总）" in text and "## 去重口径" in text
    assert "## 总体" not in text  # 不再有跨规则的合计
    assert paper.report(paper.load(tmp_path / "none.csv"), tmp_path / "rep2").read_text("utf-8").count("账本还是空的") == 1


def test_upcoming_windows(tmp_path):
    log = tmp_path / "signals.csv"
    sig = pd.concat([_signals(), _signals().assign(主队="Ascoli", 客队="Juve Stabia", 开球=KO + pd.Timedelta(hours=2))])
    sig.to_csv(log, index=False)
    up = paper.upcoming_windows(log, now=KO - pd.Timedelta(hours=5))
    assert list(up["主队"]) == ["Vicenza", "Ascoli"]
    assert up["时段开始"].iloc[0] == KO - pd.Timedelta(hours=3) and up["时段结束"].iloc[0] == KO - pd.Timedelta(hours=1)
    assert paper.upcoming_windows(log, now=KO + pd.Timedelta(minutes=1))["主队"].tolist() == ["Ascoli"]


def test_trade_cache_file_avoids_collisions(tmp_path):
    from calcio_edge.backtest.pm_history import trade_cache_file

    old = "0x0d40b090d14c54d2ffba9551f3b43198c771c8ab36ef4678452c9526c2c1b98c"
    new = "0x01f2cd23c96c27cd6159fb84e3688f4f09000000000000000000000000000000"
    (tmp_path / f"{old[-24:]}.json").write_text("[]")
    (tmp_path / f"{new[-24:]}.json").write_text("[]")
    assert trade_cache_file(tmp_path, old).name == f"{old[-24:]}.json"  # 旧文件名像随机串：沿用
    assert trade_cache_file(tmp_path, new).name == f"{new[2:]}.json"    # 后半截全是 0：不用撞名的旧文件


def test_rule_label():
    from calcio_edge import cli

    a = Namespace(act_window="1,3", kinds=cli.SELECTIVE["kinds"], prob_band=cli.SELECTIVE["prob_band"], edge_max=0.12,
                  maker_only_b=False)
    tilt = {"serie_a": {"c00": -0.1}}
    assert cli._rule_label(a, "model", 0.04, 0.04, tilt) == "挑剔规则"
    assert cli._rule_label(Namespace(**{**vars(a), "act_window": "all"}), "model", 0.04, 0.04, tilt) == "挑剔规则·不限时段"
    label = cli._rule_label(Namespace(**{**vars(a), "kinds": "all", "prob_band": "all"}), "model", 0.03, 0.04, {})
    assert label.startswith("自定义：") and "门槛3%/4%" in label and "无比分修正" in label
    # 加了 AI 新闻调整：“挑剔规则+新闻”；首发公布后那一轮：“挑剔规则+新闻·首发后”
    assert cli._rule_label(a, "model", 0.04, 0.04, tilt, news=True) == "挑剔规则+新闻"
    post = Namespace(**{**vars(a), "act_window": cli.POST_LINEUP_WINDOW})
    assert cli._rule_label(post, "model", 0.04, 0.04, tilt, news=True) == "挑剔规则+新闻·首发后"


def _run_args(tmp_path, **kw):
    """paper-run 的参数：所有路径都在临时目录里（测试不碰项目的 data/、logs/），不自动更新数据。"""
    base = dict(ledger=str(tmp_path / "led.csv"), out=str(tmp_path / "rep"), data=str(tmp_path / "none"),
                log=str(tmp_path / "signals.csv"), force_scan=False, availability=str(tmp_path / "avail.csv"), no_news=False,
                strict_exit=False, no_refresh=True, fixtures=str(tmp_path / "fixtures.json"), lock=str(tmp_path / "run.lock"),
                run_log=str(tmp_path / "paper_run.log"))
    return Namespace(**{**base, **kw})


def test_paper_run_reads_news_before_scanning(tmp_path, monkeypatch, capsys):
    from calcio_edge import cli

    calls, fail_news = [], {"on": False}

    def fake_main(argv):
        calls.append(argv)
        if argv[0] == "news":
            if fail_news["on"]:
                raise SystemExit("没有配置 LLM key")
            pd.DataFrame([{"home": "Vicenza", "away": "Mantova", "dlog_home": 0.0, "dlog_away": 0.0}]).to_csv(
                argv[argv.index("--out") + 1], index=False)
            return cli.NEWS_OK

    monkeypatch.setattr(cli, "main", fake_main)
    monkeypatch.setattr(cli, "fetch_fixtures", lambda *a, **k: None)  # 不联网取 Gamma 赛程：退回信号日志
    now = pd.Timestamp.now(tz="UTC").tz_convert(None).floor("min")
    args = _run_args(tmp_path)
    log, avail = args.log, args.availability
    scan = ["scan", "--log", str(log), "--ledger", args.ledger, "--books", "window"]
    news_scan = ["--availability", avail, "--shadow-no-news", "--availability-max-age-min", "90"]

    def write(scan_ago_h, ko_in_h):
        _signals(now - pd.Timedelta(hours=scan_ago_h)).assign(开球=now + pd.Timedelta(hours=ko_in_h)).to_csv(log, index=False)

    write(1, 10)  # 最近扫过、比赛还早：不扫
    cli.cmd_paper_run(args)
    assert calls == [] and "这一轮不扫描" in capsys.readouterr().out
    write(1, 2)   # 开赛前 1–3 小时：先让 AI 读新闻，再扫描（同时记一份不加新闻的对照）
    cli.cmd_paper_run(args)
    assert calls == [["news", "--within-hours", "3.2", "--out", avail, "--after-hours", "0.95"], scan + news_scan]
    calls.clear()
    fail_news["on"] = True  # 新闻没跑成：照样扫描，但带 --no-news（scan 不再自己读一遍新闻，记成不带“+新闻”的规则）
    cli.cmd_paper_run(args)
    assert calls[-1] == scan + ["--no-news"] and sum(c[0] == "news" for c in calls) == 1
    assert "本轮只记了内部对照" in capsys.readouterr().out
    calls.clear()
    fail_news["on"] = False
    cli.cmd_paper_run(_run_args(tmp_path, no_news=True))  # --no-news：全程不调 news，scan 也带 --no-news
    assert calls == [scan + ["--no-news"]]
    calls.clear()
    write(1, 0.5)  # 开球前 30 分钟：官方首发已公布，按首发重新量化，再扫一轮（单独的规则）
    cli.cmd_paper_run(args)
    assert calls == [["news", "--within-hours", "1.05", "--out", avail, "--after-hours", "0.15", "--official-xi"],
                     scan + ["--availability", avail, "--act-window", cli.POST_LINEUP_WINDOW, "--availability-max-age-min", "90"]]
    calls.clear()
    write(7, 10)  # 上次扫描超过 6 小时：刷新一次赛程（没有比赛在时段内，不读新闻）
    cli.cmd_paper_run(args)
    assert calls == [scan + ["--no-news"]]
    calls.clear()
    # 同一轮里一场刚出首发、另一场在开赛前 1–3 小时：首发后那一轮先跑（它开球前 9 分钟就截止）
    early = _signals(now - pd.Timedelta(hours=1)).assign(开球=now + pd.Timedelta(hours=0.5))
    later = early.assign(主队="Padova", 客队="Juve Stabia", 开球=now + pd.Timedelta(hours=2.5))
    pd.concat([early, later]).to_csv(log, index=False)
    cli.cmd_paper_run(args)
    assert calls == [["news", "--within-hours", "1.05", "--out", avail, "--after-hours", "0.15", "--official-xi"],
                     scan + ["--availability", avail, "--act-window", cli.POST_LINEUP_WINDOW, "--availability-max-age-min", "90"],
                     ["news", "--within-hours", "3.2", "--out", avail, "--after-hours", "0.95"], scan + news_scan]
    # 每轮都往运行日志追加一行汇总
    assert len(open(args.run_log, encoding="utf-8").read().strip().splitlines()) == 7


def test_official_xi_prompt():
    from datetime import date

    from calcio_edge.news.team_assessment import assess_team, build_messages

    xi = "Chichizola (GK), Tonoli (DEF)"
    m = build_messages("Modena", "Padova", True, date(2026, 11, 29), [], probable_xi=xi, official=True)
    assert "OFFICIAL STARTING XI FOR THIS MATCH (confirmed): " + xi in m[1]["content"]
    assert "PROBABLE XI" in build_messages("Modena", "Padova", True, date(2026, 11, 29), [], probable_xi=xi)[1]["content"]
    keys = []

    class Router:
        def call_json(self, msgs, parse, key):
            keys.append(key)
            return None, None

    assess_team(Router(), "Modena", "Padova", True, date(2026, 11, 29), [], probable_xi=xi)
    assess_team(Router(), "Modena", "Padova", True, date(2026, 11, 29), [], probable_xi=xi, official=True)
    assert keys[0] != keys[1]  # 官方首发和预计首发分开缓存


def test_prefetched_book_fn():
    from calcio_edge.data import polymarket

    calls = []

    def fetch(tok):
        calls.append(tok)
        if tok == "bad":
            raise RuntimeError("timeout")
        return {"bids": [(0.4, 10.0)], "asks": [(0.45, 5.0)], "tok": tok}

    events = [{"markets": [{"clobTokenIds": json.dumps(["1", "2"])}, {"clobTokenIds": ["3", "bad"]}]},
              {"markets": [{"clobTokenIds": json.dumps(["1", "2"])}]}]
    fn = polymarket.prefetched_book_fn(events, workers=3, fetch=fetch)
    assert sorted(calls) == ["1", "2", "3", "bad"]  # 每个 token 只读一次
    assert fn("2")["tok"] == "2" and len(calls) == 4  # 用预读的，不再请求
    with pytest.raises(RuntimeError):
        fn("bad")  # 预读失败的再现读一次，还失败就交给 scan 跳过
    assert fn("9")["tok"] == "9"  # 预读里没有的现读



def test_quote_cross_is_flag_and_close_is_median(tmp_path):
    t0 = int(SCAN.tz_localize("UTC").timestamp())
    ko = int(KO.tz_localize("UTC").timestamp())
    r = {"记录时间": SCAN, "开球": KO, "单价": 0.54, "份数": 10.0, "token": "222", "买一": 0.52}
    pts = [(t0 - 600, 0.30), (t0 + 600, 0.535), (t0 + 3600, 0.38), (t0 + 4200, 0.38), (t0 + 4800, 0.535), (ko + 300, 0.1)]
    assert paper.quote_cross(r, pts, []) == str(pd.Timestamp(t0 + 3600, unit="s"))
    assert paper.quote_cross(r, [(t0 + 3600, 0.38), (t0 + 4200, 0.535)], []) is None  # 只有一个点：不算
    assert paper.quote_cross(r, [(t0 + 600, 0.50), (t0 + 1200, 0.50)], []) is None   # 只低 0.04
    assert paper.quote_cross(r, [(ko - 600, 0.30), (ko - 300, 0.30)], []) is None    # 开球前 15 分钟内不看
    two = [(t0 + 3600, 0.38), (t0 + 4200, 0.38)]
    assert paper.quote_cross(r, two, [(t0 - 9000, "222", 0.38, 5.0)]) is None  # 等于最近成交价：价差大时显示的是成交价
    assert paper.quote_cross(r, two, [(t0 - 9000, "223", 0.62, 5.0)]) is None  # 另一边按 1 − 价格
    # 开赛价：开球前 40 分钟内的中位数，开球前 5 分钟撤单造成的跳动不影响
    assert paper.close_price([(ko - 3000, 0.9), (ko - 2000, 0.60), (ko - 1400, 0.60), (ko - 800, 0.61), (ko - 300, 0.405)],
                             KO) == pytest.approx(0.60)
    assert paper.close_price([(ko - 7000, 0.5)], KO) == pytest.approx(0.5)  # 40 分钟内没有点：用 3 小时内最后一个

    led_path = tmp_path / "led.csv"
    paper.record(_signals().iloc[[1]], led_path, "挑剔规则")  # Vicenza 大1.5 YES，挂 0.33，5 美元
    mk = [_market("222", "223", True, ["0", "1"], "1-0")]
    crossing = [(t0 + 1200, 0.33), (t0 + 3600, 0.25), (t0 + 4200, 0.26), (ko - 600, 0.31)]
    led = paper.settle(led_path, now=KO + pd.Timedelta(hours=3), get=_fake_get(mk), trades_fn=lambda c: [],
                       prices_fn=lambda tok, s, e: crossing, log=None)
    row = led.iloc[0]
    assert row["状态"] == "未成交" and row["盈亏"] == 0.0 and isinstance(row["报价穿价"], str)  # 只标记，不算成交
    text = paper.report(led, tmp_path / "rep").read_text("utf-8")
    assert "## 报价穿价的挂单（1 笔" in text and "-5.0" in text
    # 改了口径之后 redo：已结算的也重算（这次价格历史里没有穿价，标记清掉）
    led = paper.settle(led_path, now=KO + pd.Timedelta(hours=4), get=_fake_get(mk), trades_fn=lambda c: [],
                       prices_fn=lambda tok, s, e: [(t0 + 1200, 0.33), (ko - 600, 0.31)], log=None, redo=True)
    assert pd.isna(led["报价穿价"].iloc[0]) and led["开赛价"].iloc[0] == pytest.approx(0.31)


def test_assess_team_retries_with_fewer_headlines_when_rejected():
    """智谱内容审核误判整批新闻时：换一部分新闻再问（先只留提到本队的标题）。"""
    from datetime import date

    from calcio_edge.news.team_assessment import TeamAssessment, assess_team

    hl = [{"title": "Empoli, Bandinelli out", "date": "2026-12-08"}, {"title": "Il Toro e la cura Abate", "date": "2026-12-08"}]
    seen = []

    class Router:
        strict = False

        def call_json(self, msgs, parse, key):
            text = msgs[1]["content"]
            seen.append(text)
            if "Toro" in text:  # 假装这条标题会触发内容审核
                return None, None
            return TeamAssessment(team="Empoli", confidence=0.5), "zhipu"

    res, prov = assess_team(Router(), "Empoli", "Südtirol", True, date(2026, 12, 9), hl, squad=["Seghetti GK 9/10"])
    assert res is not None and len(seen) == 2 and "Bandinelli" in seen[1] and "Toro" not in seen[1]


def test_news_scope_for_default_scan():
    """scan 默认先读新闻：只量化可能下单的比赛。"""
    from calcio_edge import cli

    now = pd.Timestamp("2026-12-09 15:00")
    kos = [now + pd.Timedelta(hours=h) for h in (0.5, 2.0, 2.5, 30.0)] + [None, now - pd.Timedelta(hours=1)]
    assert cli._news_scope(kos, now, (1.0, 3.0), 7) == (3.2, 2)          # 默认下单时段 1–3 小时：只量化 2 场
    assert cli._news_scope(kos, now, None, 1) == (24.0, 4)                # 不限时段：days_ahead 天内都量化
    assert cli._news_scope(kos, now, (0.15, 0.95), 7) == (pytest.approx(1.15), 1)
    assert cli._news_scope([], now, (1.0, 3.0), 7)[1] == 0               # 没有比赛：不读新闻


def test_scan_defaults_to_news(monkeypatch):
    """scan 默认先让 AI 读新闻（--no-news 才关掉），结果写到 data/availability.csv 再定价。"""
    from calcio_edge import cli

    got = {}
    monkeypatch.setattr(cli, "cmd_scan", lambda a: got.update(vars(a)))
    cli.main(["scan"])
    assert got["no_news"] is False and got["news_out"] == "data/availability.csv" and got["availability"] is None
    cli.main(["scan", "--no-news"])
    assert got["no_news"] is True


def test_price_points_new_endpoint_pages_and_drops_snapshots():
    """CLOB /prices-history 停用（410）后改用 data-api /v2/prices-history：翻页、去掉两端快照、按时间排序。"""
    from calcio_edge.data.polymarket import price_points

    calls = []

    def fake_get(url, params):
        calls.append((url, dict(params)))
        assert url.endswith("/v2/prices-history") and params["token_id"] == "tok"
        assert params["bucket_seconds"] == 600 and params["start"] == 1000 and params["end"] == 5000
        if "cursor" not in params:
            return {"data": [{"timestamp": 1800, "price": 0.43, "resolution_seconds": 600},
                             {"timestamp": 1200, "price": 0.42, "resolution_seconds": 600}],
                    "pagination": {"has_more": True, "next_cursor": "c2"}}
        assert params["cursor"] == "c2"
        return {"data": [{"timestamp": 2400, "price": 0.44, "resolution_seconds": 600},
                         {"timestamp": 4999, "price": 0.425, "resolution_seconds": 0},
                         {"timestamp": 5000, "price": 1.0, "resolution_seconds": 0}],
                "pagination": {"has_more": False, "next_cursor": None}}

    assert price_points("tok", 1000, 5000, 600, get=fake_get) == [(1200, 0.42), (1800, 0.43), (2400, 0.44)]
    assert len(calls) == 2
    only_snaps = lambda url, params: {"data": [{"timestamp": 4999, "price": 0.425, "resolution_seconds": 0},
                                               {"timestamp": 5000, "price": 1.0, "resolution_seconds": 0}]}
    assert price_points("tok", 1000, 5000, 600, get=only_snaps) == [(4999, 0.425)]


def test_fetch_histories_uses_new_endpoint(tmp_path, monkeypatch):
    from calcio_edge.backtest import pm_history

    seen = {}

    def fake_get(url, params, tries=4, timeout=30.0):
        seen.update(url=url, params=dict(params))
        return {"data": [{"timestamp": 100, "price": 0.5, "resolution_seconds": 3600}]}

    monkeypatch.setattr(pm_history, "_get", fake_get)
    out = pm_history.fetch_histories([("tok123", pd.Timestamp("2026-12-11 19:45"))], tmp_path, workers=1, log=None,
                                     hours_before=3, hours_after=0.5, fidelity=60)
    assert out == {"tok123": [(100, 0.5)]}
    ko = int(pd.Timestamp("2026-12-11 19:45", tz="UTC").timestamp())
    assert seen["url"].endswith("/v2/prices-history")
    assert seen["params"] == {"token_id": "tok123", "start": ko - 3 * 3600, "end": ko + 1800, "bucket_seconds": 3600}
