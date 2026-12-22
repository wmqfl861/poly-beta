"""审核报告（reports/review/review_plan.md）第一部分各条修复的测试：P0-1 运行稳健性、P0-2 挂单成交判定、
P0-3 报告口径、P1-1 日志 / 缓存键、P1-4 数据自动更新、P1-5 赛程 / 订单簿、P1-6 排队位置、P3 手续费指数等。
全部不联网、不读真实 key（conftest 设了 CALCIO_EDGE_NO_DOTENV），所有文件都写在临时目录。"""
import hashlib
import json
import os
import threading
from argparse import Namespace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

import _scan_scenario as sc
from calcio_edge import cli
from calcio_edge.live import paper

KO = pd.Timestamp("2026-12-12 19:45:00")
REC = pd.Timestamp("2026-12-12 17:00:00")


def _t(ts: pd.Timestamp) -> int:
    return int(ts.tz_localize("UTC").timestamp())


def _run_args(tmp_path, **kw):
    base = dict(ledger=str(tmp_path / "led.csv"), out=str(tmp_path / "rep"), data=str(tmp_path / "none"),
                log=str(tmp_path / "signals.csv"), force_scan=False, availability=str(tmp_path / "avail.csv"), no_news=False,
                strict_exit=False, no_refresh=True, fixtures=str(tmp_path / "fixtures.json"), lock=str(tmp_path / "run.lock"),
                run_log=str(tmp_path / "paper_run.log"))
    return Namespace(**{**base, **kw})


def _sig_rows(scan_time, ko, n=1, prefix="t"):
    base = {"扫描时间": scan_time, "联赛": "serie_a", "主队": "Como", "客队": "Bologna", "开球": ko, "PM中间价": 0.6}
    return pd.DataFrame([{**base, "盘口": "Como 胜", "方向": "YES", "token": f"{prefix}{k}", "condition_id": f"0xc{prefix}{k}",
                          "盘口类型": "home_win", "盘线": None, "球队": None, "公允价": 0.66, "模型价": 0.66, "买一": 0.60,
                          "卖一": 0.61, "动作": "挂单", "挂单价": 0.61, "含费成本": 0.61, "优势": 0.05, "建议金额": 6.1,
                          "份数": 10.0, "买一数量": 500.0} for k in range(n)])


# ---------------- P0-1 paper-run 稳健性 ----------------

def test_paper_run_step_failure_does_not_stop_later_steps(tmp_path, monkeypatch, capsys):
    calls = []

    def fake_main(argv):
        calls.append(argv)
        if argv[0] == "news":
            pd.DataFrame([{"home": "Como", "away": "Bologna", "dlog_home": 0.0, "dlog_away": 0.0}]).to_csv(
                argv[argv.index("--out") + 1], index=False)
            return cli.NEWS_OK
        if argv[0] == "scan" and cli.POST_LINEUP_WINDOW in argv:
            raise RuntimeError("首发后扫描读订单簿超时")

    monkeypatch.setattr(cli, "main", fake_main)
    monkeypatch.setattr(cli, "fetch_fixtures", lambda *a, **k: None)
    now = pd.Timestamp.now(tz="UTC").tz_convert(None).floor("min")
    args = _run_args(tmp_path)
    early = _sig_rows(now - pd.Timedelta(hours=1), now + pd.Timedelta(hours=0.5))
    later = early.assign(主队="Padova", 客队="Juve Stabia", 开球=now + pd.Timedelta(hours=2.5))
    pd.concat([early, later]).to_csv(args.log, index=False)
    res = cli.cmd_paper_run(args)
    scans = [c for c in calls if c[0] == "scan"]
    assert len(scans) == 2 and cli.POST_LINEUP_WINDOW not in scans[1]  # 首发后那一轮抛异常，赛前那一轮照常
    assert res["steps"]["首发后"] == "失败" and res["steps"]["赛前"] == "成功" and len(res["errors"]) == 1
    out = capsys.readouterr().out
    assert "本轮汇总" in out and "首发后 失败" in out
    assert "首发后 失败" in Path(args.run_log).read_text("utf-8")
    # --strict-exit：有失败时以非零状态退出
    with pytest.raises(SystemExit) as e:
        cli.cmd_paper_run(_run_args(tmp_path, strict_exit=True))
    assert e.value.code == 1


def test_paper_run_settle_failure_still_scans(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "main", lambda argv: calls.append(argv))
    monkeypatch.setattr(cli, "fetch_fixtures", lambda *a, **k: None)

    def boom(a):
        raise requests.ConnectionError("gamma down")

    monkeypatch.setattr(cli, "cmd_paper_settle", boom)
    now = pd.Timestamp.now(tz="UTC").tz_convert(None).floor("min")
    args = _run_args(tmp_path, no_news=True)
    _sig_rows(now - pd.Timedelta(hours=1), now + pd.Timedelta(hours=2)).to_csv(args.log, index=False)
    res = cli.cmd_paper_run(args)
    assert res["steps"]["结算"] == "失败" and [c[0] for c in calls] == ["scan"]


def test_paper_run_lock_held_exits_without_writing(tmp_path, monkeypatch):
    import fcntl

    calls = []
    monkeypatch.setattr(cli, "main", lambda argv: calls.append(argv))
    monkeypatch.setattr(cli, "cmd_paper_settle", lambda a: calls.append("settle"))
    args = _run_args(tmp_path)
    holder = open(args.lock, "a")
    fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)  # 另一轮还在跑
    before = sorted(os.listdir(tmp_path))
    try:
        assert cli.cmd_paper_run(args) == {"跳过": "上一轮还在跑"}
    finally:
        holder.close()
    assert calls == [] and sorted(os.listdir(tmp_path)) == before  # 立即退出，不写任何文件


def test_run_news_three_states_and_masks_keys(tmp_path, monkeypatch, capsys):
    out = tmp_path / "avail.csv"
    monkeypatch.setenv("ODDS_API_KEY", "abcdef1234567890")

    def fail(argv):
        raise requests.HTTPError("404 Client Error for url: https://api.the-odds-api.com/v4/sports/x/events?apiKey=abcdef1234567890&dateFormat=iso")

    monkeypatch.setattr(cli, "main", fail)
    assert cli._run_news(str(out), 3.2, official=False) == cli.NEWS_FAIL
    text = capsys.readouterr().out
    assert "abcdef1234567890" not in text and "apiKey=***" in text
    monkeypatch.setattr(cli, "main", lambda argv: cli.NEWS_ZERO)
    assert cli._run_news(str(out), 3.2, official=False) == cli.NEWS_ZERO
    monkeypatch.setattr(cli, "main", lambda argv: pd.DataFrame([{"home": "a"}]).to_csv(out, index=False))
    assert cli._run_news(str(out), 3.2, official=False) == cli.NEWS_OK
    # 每一场都有球队量化失败：当作新闻没跑成
    monkeypatch.setattr(cli, "main", lambda argv: pd.DataFrame([{"home": "a", "news_ok": False}]).to_csv(out, index=False))
    assert cli._run_news(str(out), 3.2, official=False) == cli.NEWS_FAIL
    assert cli.mask_secrets("Authorization: Bearer sk.abc-DEF_123") == "Authorization: Bearer ***"


def test_news_zero_matches_clears_out_file(tmp_path, monkeypatch):
    """时段内 0 场：--out 被清成只有表头（不让 scan 读到上一轮的旧文件）。"""
    from calcio_edge.data import odds_api

    out = tmp_path / "avail.csv"
    pd.DataFrame([{"home": "Old", "away": "Stale", "dlog_home": 0.05, "dlog_away": -0.05}]).to_csv(out, index=False)
    monkeypatch.setenv("ODDS_API_KEY", "k" * 16)
    monkeypatch.setattr(odds_api, "fetch_events", lambda lg, key: [])
    status = cli.main(["news", "--within-hours", "3.2", "--out", str(out), "--log-dir", str(tmp_path / "logs"),
                       "--cache", str(tmp_path / "cache"), "--data", str(tmp_path / "none")])
    assert status == cli.NEWS_ZERO
    d = pd.read_csv(out)
    assert d.empty and list(d.columns) == cli.AVAIL_COLS


def test_read_availability_max_age(tmp_path):
    f = tmp_path / "avail.csv"
    pd.DataFrame([{"home": "a", "away": "b", "dlog_home": 0.0, "dlog_away": 0.0}]).to_csv(f, index=False)
    assert cli._read_availability(str(f), None) is not None
    assert cli._read_availability(str(f), 90) is not None  # 刚写的（本机时区不是 UTC 时也不能算错）
    import time as _time

    old = _time.time() - 3 * 3600
    os.utime(f, (old, old))
    assert cli._read_availability(str(f), 90) is None  # 3 小时前写的：当作没有新闻
    assert cli._read_availability(str(f), 240) is not None


def test_get_retries_then_succeeds():
    from calcio_edge.data import polymarket

    attempts, waits = [], []

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"ok": 1}

    def http_get(url, params=None, timeout=None):
        attempts.append(url)
        if len(attempts) <= 2:
            raise requests.Timeout("read timed out")
        return Resp()

    assert polymarket._get("https://x", http_get=http_get, sleep=waits.append) == {"ok": 1}
    assert len(attempts) == 3 and waits == [1.0, 2.0]

    class Bad:  # 4xx 不重试
        status_code = 404

        def raise_for_status(self):
            raise requests.HTTPError("404", response=self)

    n = []
    with pytest.raises(requests.HTTPError):
        polymarket._get("https://x", http_get=lambda *a, **k: (n.append(1), Bad())[1], sleep=waits.append)
    assert len(n) == 1

    class Busy(Bad):
        status_code = 503

    m = []
    with pytest.raises(requests.HTTPError):
        polymarket._get("https://x", http_get=lambda *a, **k: (m.append(1), Busy())[1], sleep=lambda s: None)
    assert len(m) == 4  # 5xx：1 次 + 重试 3 次


def test_series_id_fallback():
    from calcio_edge.data import polymarket

    def down():
        raise requests.ConnectionError("no route")

    assert polymarket.series_ids(down, log=None) == {"serie_a": "10203", "serie_b": "10676"}
    assert polymarket.series_ids(lambda: [{"sport": "sea", "series": "999"}], log=None)["serie_a"] == "999"


def _scenario_patches(monkeypatch, now, books=None):
    """cmd_scan 端到端：Polymarket 赛事 / 订单簿换成 tests/_scan_scenario.py 的固定场景（不联网）。"""
    from calcio_edge.data import polymarket

    evs = sc.events(now)
    monkeypatch.setattr(polymarket, "get_sports", lambda: [])
    monkeypatch.setattr(polymarket, "list_events", lambda series_id=None, **k: evs["serie_a" if series_id == "10203" else "serie_b"])
    seen = {"only": "unset"}

    def fake_prefetch(events, workers=6, fetch=None, only_events=None):
        seen["only"] = only_events
        seen["t"] = pd.Timestamp.now(tz="UTC").tz_convert(None)
        window = only_events is not None
        toks = set(polymarket.event_tokens(only_events)) if window else None

        def fn(tok):
            if window and str(tok) not in toks:
                return None
            return (books or sc.book_fn)(tok)

        fn.n_clob = len(toks) if window else 0
        return fn

    monkeypatch.setattr(polymarket, "prefetched_book_fn", fake_prefetch)
    return seen


def _scan_cli(data_dir, tmp_path, *extra):
    return cli.main(["scan", "--data", str(data_dir), "--log", str(tmp_path / "s.csv"), "--ledger", str(tmp_path / "led.csv"),
                     "--calib", str(tmp_path / "none.json"), "--act-window", "all", *extra])


def test_scan_labels_per_match_and_no_news_flag(data_dir, tmp_path, monkeypatch):
    """有新闻调整的比赛记“+新闻”，没有的记不带“+新闻”的规则；--no-news 时不调 news。"""
    from calcio_edge.data.history import load_history

    now = pd.Timestamp.now(tz="UTC").tz_convert(None)
    _scenario_patches(monkeypatch, now)
    monkeypatch.setattr(cli, "_run_news", lambda *a, **k: (_ for _ in ()).throw(AssertionError("不该调 news")))
    hist = load_history(data_dir)
    assert {"A00", "A01"} <= set(hist["home"])
    avail = tmp_path / "avail.csv"
    sc.adjust().assign(news_ok=True).to_csv(avail, index=False)
    _scan_cli(data_dir, tmp_path, "--availability", str(avail), "--no-calib", "--prob-band", "all", "--kinds", "all",
              "--edge-max", "0.3")
    led = paper.load(tmp_path / "led.csv")
    assert len(led) > 0
    news = led[led["规则"].str.contains("新闻")]  # 改过参数的规则名是“自定义：…，新闻，…”
    plain = led[~led["规则"].str.contains("新闻")]
    assert set(zip(news["主队"], news["客队"])) <= {("A00", "A01"), ("B02", "B03")}
    assert not plain.empty and not set(zip(plain["主队"], plain["客队"])) & {("A00", "A01"), ("B02", "B03")}
    # news_ok=False 的比赛（一队量化失败）按没有新闻处理
    led_path2 = tmp_path / "led2.csv"
    sc.adjust().assign(news_ok=[False, True]).to_csv(avail, index=False)
    cli.main(["scan", "--data", str(data_dir), "--log", str(tmp_path / "s2.csv"), "--ledger", str(led_path2), "--no-calib",
              "--act-window", "all", "--availability", str(avail), "--prob-band", "all", "--kinds", "all", "--edge-max", "0.3"])
    l2 = paper.load(led_path2)
    n2 = l2[l2["规则"].str.contains("新闻")]
    assert ("A00", "A01") not in set(zip(n2["主队"], n2["客队"])) and ("B02", "B03") in set(zip(n2["主队"], n2["客队"]))
    # --no-news：一律不带“+新闻”，也不调 news（_run_news 被换成会报错的函数）
    led_path3 = tmp_path / "led3.csv"
    cli.main(["scan", "--data", str(data_dir), "--log", str(tmp_path / "s3.csv"), "--ledger", str(led_path3), "--no-calib",
              "--no-news", "--prob-band", "all", "--kinds", "all", "--edge-max", "0.3"])
    l3 = paper.load(led_path3)
    assert len(l3) and not l3["规则"].str.contains("新闻").any()


def test_empty_availability_records_without_news(data_dir, tmp_path, monkeypatch):
    now = pd.Timestamp.now(tz="UTC").tz_convert(None)
    _scenario_patches(monkeypatch, now)
    avail = tmp_path / "avail.csv"
    cli._empty_availability(avail)
    _scan_cli(data_dir, tmp_path, "--availability", str(avail), "--no-calib", "--prob-band", "all", "--kinds", "all",
              "--edge-max", "0.3")
    led = paper.load(tmp_path / "led.csv")
    assert len(led) and not led["规则"].str.contains("新闻").any()


def test_record_time_not_before_book_snapshot(data_dir, tmp_path, monkeypatch):
    """记录时间（扫描时间）取在读完订单簿之后（以前取在开始时，挂单成交窗口会开得过早）。"""
    import time as _time

    from calcio_edge.data import polymarket

    now = pd.Timestamp.now(tz="UTC").tz_convert(None)
    seen = _scenario_patches(monkeypatch, now)
    real = polymarket.prefetched_book_fn

    def slow(*a, **k):
        fn = real(*a, **k)
        _time.sleep(1.2)
        seen["after"] = pd.Timestamp.now(tz="UTC").tz_convert(None)
        return fn

    monkeypatch.setattr(polymarket, "prefetched_book_fn", slow)
    _scan_cli(data_dir, tmp_path, "--no-news", "--no-calib", "--prob-band", "all", "--kinds", "all", "--edge-max", "0.3")
    s = pd.read_csv(tmp_path / "s.csv")
    assert pd.to_datetime(s["扫描时间"]).min() >= seen["after"]
    led = paper.load(tmp_path / "led.csv")
    assert pd.to_datetime(led["记录时间"]).min() >= seen["after"]


def test_scan_books_window_reads_only_window(data_dir, tmp_path, monkeypatch):
    now = pd.Timestamp.now(tz="UTC").tz_convert(None)
    seen = _scenario_patches(monkeypatch, now)
    _scan_cli(data_dir, tmp_path, "--no-news", "--no-calib")  # 默认 all：全部读 CLOB
    assert seen["only"] is None
    cli.main(["scan", "--data", str(data_dir), "--log", str(tmp_path / "s2.csv"), "--ledger", str(tmp_path / "l2.csv"),
              "--no-news", "--no-calib", "--books", "window"])
    kos = {polymarket_kickoff(e) for e in seen["only"]}
    assert seen["only"] and all(0.75 <= (k - now).total_seconds() / 3600 <= 3.25 for k in kos)  # 时段外的不读订单簿
    s = pd.read_csv(tmp_path / "s2.csv")
    far = s[(pd.to_datetime(s["开球"]) - now).dt.total_seconds() > 10 * 3600]
    assert len(far) and set(far["报价来源"]) == {"gamma"} and (s["报价来源"] == "clob").any()


def polymarket_kickoff(e):
    from calcio_edge.data import polymarket

    return polymarket.event_kickoff(e)


def test_prefetched_book_fn_window_mode():
    from calcio_edge.data import polymarket

    calls = []
    evs = [{"markets": [{"clobTokenIds": json.dumps(["1", "2"])}]}, {"markets": [{"clobTokenIds": json.dumps(["3", "4"])}]}]
    fn = polymarket.prefetched_book_fn(evs, workers=2, fetch=lambda t: (calls.append(t), {"bids": [], "asks": []})[1],
                                       only_events=evs[:1])
    assert sorted(calls) == ["1", "2"] and fn("3") is None and len(calls) == 2  # 时段外：返回 None（用 Gamma 报价），不联网


def test_scan_prints_ev_per_dollar_sorted_cn(capsys):
    act = pd.DataFrame([
        {"联赛": "serie_a", "主队": "Como", "客队": "Bologna", "盘口": "Como 胜", "方向": "YES", "公允价": 0.6, "买一": 0.5,
         "卖一": 0.52, "优势": 0.05, "含费成本": 0.55, "动作": "挂单", "挂单价": 0.55, "建议金额": 10.0, "阵容调整": "+0.010/-0.010"},
        {"联赛": "serie_b", "主队": "Juve Stabia", "客队": "Padova", "盘口": "Juve Stabia进球 大1.5", "方向": "YES", "公允价": 0.4,
         "买一": 0.3, "卖一": 0.33, "优势": 0.06, "含费成本": 0.32, "动作": "挂单", "挂单价": 0.32, "建议金额": 8.0, "阵容调整": ""}])
    cli._print_recommendations(act, "model", True)
    out = capsys.readouterr().out
    assert "每1美元预期回报" in out and "模型口径" in out
    assert out.index("斯塔比亚") < out.index("科莫")  # 0.06/0.32 > 0.05/0.55：按每 1 美元预期回报从大到小
    assert "斯塔比亚进球 大1.5" in out and "无新闻" in out


def test_teams_cn_display_only():
    from calcio_edge.data.teams_cn import cn, cn_label

    assert cn("Juventus") == "尤文图斯" and cn("Juve Stabia") == "斯塔比亚" and cn("Unknown FC") == "Unknown FC"
    assert cn_label("让球 Juve Stabia -1.5", "Juve Stabia", "Juventus") == "让球 斯塔比亚 -1.5"
    assert cn_label("Juventus 胜", "Juve Stabia", "Juventus") == "尤文图斯 胜"


# ---------------- 账本锁 / 合并 ----------------

def test_settle_merges_rows_recorded_meanwhile(tmp_path):
    led_path = tmp_path / "led.csv"
    paper.record(_sig_rows(REC, KO), led_path, "挑剔规则+新闻")

    def trades_fn(cid):
        # 结算联网期间，另一个进程记了一笔新单
        paper.record(_sig_rows(REC + pd.Timedelta(hours=1), KO + pd.Timedelta(days=1), prefix="new"), led_path, "挑剔规则")
        return [(_t(REC) + 60, "t0", 0.60, 50.0, "SELL")]

    mk = {"clobTokenIds": json.dumps(["t0", "t0n"]), "closed": True, "outcomePrices": json.dumps(["1", "0"]),
          "umaResolutionStatus": "resolved", "conditionId": "0xct0", "events": []}
    led = paper.settle(led_path, now=KO + pd.Timedelta(hours=3), get=lambda url, params: [mk], trades_fn=trades_fn,
                       prices_fn=lambda *a: None, log=None)
    assert len(led) == 2 and set(led["token"]) == {"t0", "new0"}
    first = led[led["token"] == "t0"].iloc[0]
    assert first["状态"] == "已结算" and first["结算口径"] == "3"
    assert led[led["token"] == "new0"]["状态"].iloc[0] == "待开赛"
    assert len(paper.load(led_path)) == 2


def test_record_concurrent_threads_keep_all_rows(tmp_path):
    led_path = tmp_path / "led.csv"
    ths = [threading.Thread(target=paper.record, args=(_sig_rows(REC, KO, n=5, prefix=f"p{k}_"), led_path, f"规则{k}"))
           for k in range(6)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    assert len(paper.load(led_path)) == 30


def test_ledger_old_rows_bytes_unchanged_after_write(tmp_path):
    """用正式账本的副本：记一笔新单之后，旧行旧列逐字节不变（新列只加在最后）。"""
    src = Path(__file__).resolve().parents[1] / "data" / "paper_trades.csv"
    if not src.exists():
        pytest.skip("没有账本副本")
    led_path = tmp_path / "led.csv"
    led_path.write_bytes(src.read_bytes())
    old_lines = src.read_text("utf-8").splitlines()
    paper.record(_sig_rows(pd.Timestamp("2027-01-01 10:00"), pd.Timestamp("2027-01-01 13:00"), prefix="zz"), led_path, "测试规则")
    new_lines = led_path.read_text("utf-8").splitlines()
    missing = [c for c in paper.COLS if c not in old_lines[0].split(",")]  # 正式账本还没有新列时是 3 列
    assert new_lines[0] == old_lines[0] + "".join("," + c for c in missing)
    for a, b in zip(old_lines[1:], new_lines[1 : len(old_lines)]):
        assert b == a + "," * len(missing)
    assert len(new_lines) == len(old_lines) + 1


# ---------------- P0-2 挂单成交判定 ----------------

def _maker(limit=0.61, bid=0.61, shares=10.0, queue=None):
    r = {"记录时间": REC, "开球": KO, "单价": limit, "份数": shares, "token": "tok", "买一": bid, "动作": "挂单"}
    if queue is not None:
        r["买一数量"] = queue
    return r


def test_maker_fill_rounds_trade_prices():
    tr = [(_t(REC) + 600, "tok", 0.6099999984, 50.0)]
    assert paper.maker_fill(_maker(), tr, "1")[0] == 1.0      # 旧口径：浮点误差被当成“低于挂单价”
    assert paper.maker_fill(_maker(), tr, "2")[0] == 0.0      # 取整后等于挂单价、我们排在买一后面：不算
    assert paper.maker_fill(_maker(bid=0.60), tr, "2")[0] == 1.0  # 当时买一 0.60、我们 0.61 排第一：算
    assert paper.maker_fill(_maker(), [(_t(REC) + 600, "tok", 0.60, 50.0)], "2")[0] == 1.0  # 真的低于挂单价：算
    assert paper.maker_fill(_maker(), [(_t(REC) + 600, "oth", 0.3900000001, 50.0)], "2")[0] == 0.0  # 另一边按 1 − 价格
    assert paper.fill_method(_maker()) == "2" and paper.fill_method(_maker(queue=100.0)) == "3"


def test_maker_fill_queue_position():
    """P1-6：前面排 1,000 份，同价位先后成交 600、700 份（都消耗买单），我们挂 200 份 → 全部成交，时间是第二笔。"""
    t0 = _t(REC)
    tr = [[t0 + 60, "tok", 0.61, 600.0, "SELL"], [t0 + 120, "oth", 0.39, 700.0, "BUY"]]
    frac, ft = paper.maker_fill(_maker(shares=200.0, queue=1000.0), tr)
    assert frac == 1.0 and ft == str(pd.Timestamp(t0 + 120, unit="s"))
    # 不消耗买单的方向（买入本 token）不算
    assert paper.maker_fill(_maker(shares=200.0, queue=10.0), [[t0 + 60, "tok", 0.61, 600.0, "BUY"]])[0] == 0.0
    # 排在前面的还没吃完：不成交
    assert paper.maker_fill(_maker(shares=200.0, queue=1000.0), tr[:1])[0] == 0.0
    # 价格穿过挂单价的照旧全算
    assert paper.maker_fill(_maker(shares=200.0, queue=1000.0), [[t0 + 60, "tok", 0.60, 50.0, "SELL"]])[0] == pytest.approx(0.25)
    # 旧格式缓存（4 个元素，没有方向）能读：按消耗买单算
    assert paper.maker_fill(_maker(shares=200.0, queue=100.0), [[t0 + 60, "tok", 0.61, 300.0]])[0] == 1.0


def test_trade_cache_old_and_new_format(tmp_path):
    from calcio_edge.backtest.pm_history import fetch_trades

    cid = "0x" + "ab" * 32
    (tmp_path / f"{cid[2:]}.json").write_text(json.dumps([[1, "t", 0.5, 2.0]]))
    assert fetch_trades([cid], tmp_path, workers=1)[cid] == [[1, "t", 0.5, 2.0]]
    assert fetch_trades([cid], tmp_path, workers=1, with_side=True)[cid] == [[1, "t", 0.5, 2.0, None]]
    page = {"data": [{"timestamp": 5, "token_id": "t", "price": 0.61, "size": 3, "side": "SELL"}], "pagination": {"has_more": False}}
    got = fetch_trades([cid], tmp_path, workers=1, refresh=True, with_side=True, get=lambda url, params: page)[cid]
    assert got == [[5, "t", 0.61, 3.0, "SELL"]]
    assert json.loads((tmp_path / f"{cid[2:]}.json").read_text())[0][4] == "SELL"  # 新缓存多存买卖方向
    assert fetch_trades([cid], tmp_path, workers=1)[cid] == [[5, "t", 0.61, 3.0]]  # 回测等老代码仍拿到 4 个元素


def test_audit_fills_lists_changed_rows_only(tmp_path):
    led_path = tmp_path / "led.csv"
    paper.record(_sig_rows(REC, KO, n=2).assign(买一=0.61, 买一数量=None), led_path, "挑剔规则+新闻")
    led = paper.load(led_path)
    # 两行都按旧口径算成“全部成交、赢”（旧行，结算口径为空）
    for c, v in (("状态", "已结算"), ("成交比例", 1.0), ("结果", 1.0), ("成交时间", str(pd.Timestamp(_t(REC) + 600, unit="s")))):
        led[c] = v
    led["盈亏"] = led["份数"] * (1 - led["单价"])
    trades = {"0xct0": [(_t(REC) + 600, "t0", 0.6099999984, 50.0)],                   # 取整后等于挂单价 → 应为未成交
              "0xct1": [(_t(REC) + 600, "t1", 0.60, 50.0)]}                            # 真的低于挂单价 → 不变
    au = paper.audit_fills(led, trades_fn=trades.get)
    assert list(au["行号"]) == [0] and au["说明"].iloc[0] == "应为未成交"
    assert au["盈亏差"].iloc[0] == pytest.approx(-10.0 * (1 - 0.61))
    p = paper.write_audit(au, tmp_path / "rep")
    text = paper.report(led, tmp_path / "rep").read_text("utf-8")
    assert p.exists() and "旧记录里有 1 笔挂单应为未成交" in text
    # 已经按新口径结算（结算口径有值）的行不审计
    assert paper.audit_fills(led.assign(结算口径="2"), trades_fn=trades.get).empty


def test_verify_results_writes_separate_check(tmp_path):
    led_path = tmp_path / "led.csv"
    paper.record(_sig_rows(REC, KO), led_path, "挑剔规则")
    led = paper.load(led_path)
    led["状态"], led["结果"], led["备注"], led["比分"] = "已结算", 1.0, "按比分（Polymarket 还没结算）", "2-1"
    mk = {"clobTokenIds": json.dumps(["t0", "t0n"]), "closed": True, "outcomePrices": json.dumps(["0", "1"]),
          "umaResolutionStatus": "resolved"}
    chk = paper.verify_results(led, tmp_path / "rep", get=lambda url, params: [mk])
    assert len(chk) == 1 and not chk["一致"].iloc[0]
    assert (tmp_path / "rep" / "result_check.csv").exists()
    assert paper.verify_results(led, tmp_path / "rep", get=lambda *a: 1 / 0).empty  # 核对过的不再联网


# ---------------- P0-3 报告 ----------------

def test_dedupe_counts_token_once_across_rules():
    rows = []
    for k, rule in enumerate(("挑剔规则+新闻", "挑剔规则", "挑剔规则+新闻·首发后")):
        rows.append({"token": "x", "记录时间": f"2026-12-12 1{k}:00:00", "规则": rule, "动作": "挂单"})
    rows.append({"token": "y", "记录时间": "2026-12-12 12:00:00", "规则": "挑剔规则", "动作": "吃单"})
    d = paper.dedupe(pd.DataFrame(rows))
    assert sorted(d["token"]) == ["x", "y"] and d[d["token"] == "x"]["规则"].iloc[0] == "挑剔规则+新闻"


def test_cluster_se_hand_example():
    # 两场：第一场两注 1、3，第二场一注 5；均值 3；场内残差和 (−2 + 0) = −2、(+2) = 2
    # CR1：sqrt((4 + 4) × 2 / 1) / 3 = 4 / 3
    m, se, G = paper.cluster_mean_se([1.0, 3.0, 5.0], ["a", "a", "b"])
    assert (m, G) == (3.0, 2) and se == pytest.approx(4.0 / 3.0)
    z = paper.luck_z([1, 0, 1], [0.5, 0.5, 0.5], ["a", "a", "b"])
    assert z == pytest.approx(0.5 / np.sqrt(((0.5 - 0.5) ** 2 + 0.5 ** 2) * 2))


def test_report_main_line_and_no_cross_rule_sum(tmp_path):
    rows = []
    for k, rule in enumerate(("挑剔规则+新闻", "挑剔规则", "挑剔规则+新闻·首发后")):
        rows.append({"编号": f"c{k}", "记录时间": "2026-12-12 10:00:00", "规则": rule, "联赛": "serie_a", "主队": "Como",
                     "客队": "Bologna", "开球": "2026-12-12 19:45:00", "盘口": "Como 胜", "方向": "YES", "token": "x",
                     "盘口类型": "home_win", "公允价": 0.66, "单价": 0.61, "份数": 10.0, "成交比例": 1.0, "状态": "已结算",
                     "结果": 1.0, "开赛价": 0.63, "收盘线价值": 0.02, "盈亏": 3.9, "动作": "挂单"})
    led = pd.DataFrame(rows).reindex(columns=paper.COLS)
    text = paper.report(led, tmp_path).read_text("utf-8")
    assert "## 主线：默认规则" in text and "### 挑剔规则+新闻" in text and "## 去重口径" in text
    assert "## 各规则明细（同一盘口在几套规则里重复出现，不可加总）" in text and "## 总体" not in text
    assert "样本不足" in text  # 不足 30 场不写 t 值
    assert "11.7" not in text  # 三套规则的盈亏（3 × 3.9）不出现合计
    dedup = paper._dedupe_table(led)
    assert dedup["盘口数"].sum() == 1


# ---------------- P1-1 AI 日志 / 缓存键 ----------------

def test_cache_key_includes_squad_and_xi_content():
    from calcio_edge.news.team_assessment import cache_key

    d = date(2026, 12, 14)
    k1 = cache_key("Inter", d, [{"title": "a"}], ["Sommer GK 9/10", "XI:Sommer (GK), Bastoni (DEF)"], "team-v3")
    k2 = cache_key("Inter", d, [{"title": "a"}], ["Sommer GK 9/10", "XI:Sommer (GK), Acerbi (DEF)"], "team-v3")
    assert k1 != k2  # 同样的标题、同样长度的名单、不同的首发：缓存键不同


class _FakeRouter:
    """假的 LLM：不联网；按队名返回固定结果。"""

    def __init__(self, provider="zhipu", fail=()):
        self.cache, self.calls, self.provider, self.fail = {}, [], provider, set(fail)

    def call_json(self, msgs, parse, key):
        team = msgs[1]["content"].split("\n")[0].split("TEAM: ")[1].split(" (")[0]
        self.calls.append((team, key))
        if team in self.fail:
            return None, None
        from calcio_edge.news.team_assessment import TeamAssessment

        res = TeamAssessment(team=team, confidence=0.8, other_attack_change_pct=-4.0)
        self.cache[key] = {"provider": self.provider, "result": res.model_dump(mode="json")}
        return res, self.provider

    call_json_primary = call_json


def _news_args(tmp_path, **kw):
    base = dict(cache=str(tmp_path / "cache"), data=str(tmp_path / "none"), no_roster=True, hours=72.0, workers=1,
                kappa=0.5, kappa_b=0.5, news_mode="supremacy", out=str(tmp_path / "avail.csv"), log_dir=str(tmp_path / "logs"),
                official_xi=False)
    return Namespace(**{**base, **kw})


def _fx(now):
    return pd.DataFrame([{"fixture_id": "f1", "league": "serie_a", "kickoff": now + pd.Timedelta(hours=2), "home": "Como",
                          "away": "Bologna"},
                         {"fixture_id": "f2", "league": "serie_b", "kickoff": now + pd.Timedelta(hours=2), "home": "Padova",
                          "away": "Bari"}])


def _patch_news(monkeypatch, router):
    from calcio_edge.news import llm_client, team_assessment

    class P:
        name, model, api_key_env, extra = router.provider, "glm-test", "X", {}

    router.providers = [P()]
    monkeypatch.setattr(llm_client, "LLMRouter", lambda *a, **k: router)
    monkeypatch.setattr(team_assessment, "collect_headlines", lambda *a, **k: [{"title": "x out", "time": "2026-12-14T06:00:00"}])
    monkeypatch.setattr(cli, "_canonical_names", lambda d: None)


def test_news_team_mode_logs_v2_and_keeps_old_log(tmp_path, monkeypatch):
    router = _FakeRouter(fail=("Bari",))
    _patch_news(monkeypatch, router)
    logs = tmp_path / "logs"
    logs.mkdir()
    old = logs / "ai_assessments.csv"
    old.write_text("抓取时间,kickoff,team,assessment\n2026-12-07T06:11:57Z,2026-12-07 17:30:00,Venezia,{}\n", "utf-8")
    h0 = hashlib.sha256(old.read_bytes()).hexdigest()
    now = pd.Timestamp.now(tz="UTC")
    assert cli._news_team_mode(_news_args(tmp_path), _fx(now.tz_convert(None)), now, ["serie_a", "serie_b"]) == cli.NEWS_OK
    assert hashlib.sha256(old.read_bytes()).hexdigest() == h0  # 旧日志不动
    v2 = pd.read_csv(logs / cli.AI_LOG_V2)
    assert list(v2.columns) == cli.AI_LOG_V2_COLS and len(v2) == 4
    assert set(v2["provider"].dropna()) == {"zhipu"} and set(v2["model"].dropna()) == {"glm-test"}
    assert (v2["标题条数"] == 1).all() and v2["输入哈希"].str.len().min() == 24
    adj = pd.read_csv(tmp_path / "avail.csv")
    assert list(adj.columns) == cli.AVAIL_COLS
    ok = dict(zip(adj["home"], adj["news_ok"]))
    assert ok == {"Como": True, "Padova": False}  # Bari 量化失败：这场按没有新闻处理
    # _news_recompute 两个日志都读
    log = cli._ai_logs(logs)
    assert {"Venezia", "Como"} <= set(log["team"])


# ---------------- P1-4 数据自动更新 ----------------

def _fd_bytes(n):
    rows = "\n".join(f"I1,{10 + k // 28:02d}/0{1 + k % 9}/2026,15:00,T{k}A,T{k}B,1,0,H,0,0,D,10,8,4,3" for k in range(n))
    return ("Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HTHG,HTAG,HTR,HS,AS,HST,AST\n" + rows + "\n").encode()


def test_refresh_replaces_only_valid_files(tmp_path):
    from calcio_edge.live.refresh import maybe_refresh_data

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "I1_2627.csv").write_bytes(_fd_bytes(10))
    (raw / "I2_2627.csv").write_bytes(_fd_bytes(10))
    calib = tmp_path / "calibration.json"
    calib.write_text(json.dumps({"params": {}, "生成时间": "2026-12-01 00:00:00"}), "utf-8")
    now = pd.Timestamp("2026-12-14 08:00")
    t_old = (pd.Timestamp("2026-12-01 00:00") - pd.Timestamp("1970-01-01")).total_seconds()
    os.utime(calib, (t_old, t_old))  # 校准文件是 13 天前写的
    got = {"I1": _fd_bytes(12), "I2": _fd_bytes(5)}  # 意乙下载到的行数变少：不替换
    ran = []
    msg = maybe_refresh_data(raw, calib, now=now, kickoffs=[now + pd.Timedelta(hours=5)],
                             download=lambda url: got["I1" if "/I1" in url else "I2"], run_calibrate=lambda: ran.append(1), log=None)
    assert "I1 已更新" in msg and "行数变少" in msg
    assert len((raw / "I1_2627.csv").read_bytes().splitlines()) == 13 and (raw / "I1_2627.csv.bak").exists()
    assert len((raw / "I2_2627.csv").read_bytes().splitlines()) == 11 and not (raw / "I2_2627.csv.bak").exists()
    assert ran == [1] and list((tmp_path / "calibration_history").glob("calibration_*.json"))  # 校准超过 7 天：备份后重跑
    # 20 小时内不再更新
    assert "不用更新" in maybe_refresh_data(raw, calib, now=now + pd.Timedelta(hours=2), download=lambda u: 1 / 0, log=None)


def test_refresh_skips_near_kickoff_and_bad_download(tmp_path):
    from calcio_edge.live.refresh import maybe_refresh_data

    raw = tmp_path / "raw"
    now = pd.Timestamp("2026-12-14 08:00")
    msg = maybe_refresh_data(raw, tmp_path / "c.json", now=now, kickoffs=[now + pd.Timedelta(hours=2)],
                             download=lambda u: 1 / 0, log=None)
    assert "先不更新" in msg
    msg = maybe_refresh_data(raw, tmp_path / "c.json", now=now, download=lambda u: b"<html>not a csv</html>", log=None)
    assert "没有替换" in msg and not list(raw.glob("*.csv")) if raw.exists() else True


def test_paper_settle_survives_refresh_error(tmp_path, monkeypatch):
    from calcio_edge.live import refresh

    def boom(*a, **k):
        raise RuntimeError("football-data 挂了")

    monkeypatch.setattr(refresh, "maybe_refresh_data", boom)
    a = _run_args(tmp_path, no_refresh=False, calib=str(tmp_path / "calibration.json"))
    info = cli.cmd_paper_settle(a)
    assert "出错" in info["数据更新"] and info["结算笔数"] == 0


# ---------------- P1-5 赛程 ----------------

def test_fixtures_from_gamma_used_for_windows(tmp_path):
    now = pd.Timestamp.now(tz="UTC").tz_convert(None)
    evs = sc.events(now)
    path = tmp_path / "fixtures.json"
    fx = cli.fetch_fixtures(str(path), str(tmp_path / "none"),
                            list_events=lambda series_id=None, **k: evs["serie_a" if series_id == "10203" else "serie_b"])
    assert len(fx) == 7 and path.exists()  # 主赛事 7 场（More Markets 不重复算）
    loaded = cli._load_fixtures(str(path))
    up = paper.upcoming_windows(tmp_path / "missing.csv", now, fixtures=loaded)
    assert len(up) == 7  # 信号日志不存在 / 只扫了部分比赛也能看到全部比赛的时段
    assert cli.fetch_fixtures(str(tmp_path / "f2.json"), list_events=lambda **k: 1 / 0) is None


def test_settle_fetches_each_market_once(tmp_path):
    led_path = tmp_path / "led.csv"
    for rule in ("挑剔规则+新闻", "挑剔规则", "挑剔规则+新闻·首发后"):
        paper.record(_sig_rows(REC, KO), led_path, rule)
    n = {"get": 0, "tr": 0, "px": 0}
    mk = {"clobTokenIds": json.dumps(["t0", "t0n"]), "closed": True, "outcomePrices": json.dumps(["1", "0"]),
          "umaResolutionStatus": "resolved", "conditionId": "0xct0", "events": []}

    def get(url, params):
        n["get"] += 1
        return [mk]

    def tr(cid):
        n["tr"] += 1
        return []

    def px(*a):
        n["px"] += 1
        return None

    paper.settle(led_path, now=KO + pd.Timedelta(hours=3), get=get, trades_fn=tr, prices_fn=px, log=None)
    assert n == {"get": 1, "tr": 1, "px": 1}  # 同一盘口在三套规则下各一行，只抓一次


# ---------------- P3 ----------------

def test_fee_exponent():
    from calcio_edge.data.polymarket import parse_market
    from calcio_edge.strategy.fees import all_in_cost, taker_fee_per_share

    assert taker_fee_per_share(0.4, 0.05, 1) == 0.05 * 0.4 * (1 - 0.4)
    assert taker_fee_per_share(0.4, 0.05, None) == taker_fee_per_share(0.4, 0.05)
    assert taker_fee_per_share(0.4, 0.05, 2) == pytest.approx(0.05 * 0.24 ** 2)
    assert all_in_cost(0.4, True, 0.05, 2) == pytest.approx(0.4 + 0.05 * 0.24 ** 2)
    m = {"question": "Will Como win on 2026-12-12?", "sportsMarketType": "moneyline", "outcomes": '["Yes","No"]',
         "clobTokenIds": '["1","2"]', "orderMinSize": 5, "feeSchedule": {"exponent": 1, "rate": 0.05, "takerOnly": True}}
    pm = parse_market(m, "Como", "Bologna")
    assert pm["fee_exponent"] == 1.0 and pm["min_size"] == 5.0 and pm["fee_rate"] == 0.05


def test_uid_unique_for_shadow_and_main(tmp_path):
    led_path = tmp_path / "led.csv"
    paper.record(_sig_rows(REC, KO), led_path, "挑剔规则+新闻")
    paper.record(_sig_rows(REC, KO), led_path, "挑剔规则")  # 同一时刻、同一 token：编号相同
    led = paper.load(led_path)
    assert led["编号"].nunique() == 1 and led["uid"].nunique() == 2


# ---------------- P1-3 paper-eval（只读） ----------------

def test_paper_eval_synthetic(tmp_path):
    from calcio_edge.live import evaluate

    ko = pd.Timestamp("2026-12-12 19:45")
    rows = []
    for k, (h, a) in enumerate((("Como", "Bologna"), ("Inter", "Torino"), ("Padova", "Bari"))):
        for hours, mid_h in ((2.0, 0.50), (0.3, 0.55)):
            t = ko - pd.Timedelta(hours=hours)
            base = {"扫描时间": t, "联赛": "serie_a", "主队": h, "客队": a, "开球": ko, "定价来源": "模型", "盘线": None, "球队": None,
                    "阵容调整": "+0.020/-0.020" if hours == 2.0 else ""}
            rows += [{**base, "方向": "YES", "token": f"{k}h", "盘口类型": "home_win", "公允价": 0.55, "模型价": 0.55,
                      "PM中间价": mid_h, "买一": mid_h - 0.005, "卖一": mid_h + 0.005},
                     {**base, "方向": "YES", "token": f"{k}a", "盘口类型": "away_win", "公允价": 0.25, "模型价": 0.25,
                      "PM中间价": 0.25, "买一": 0.245, "卖一": 0.255}]
    sig_path = tmp_path / "signals.csv"
    pd.DataFrame(rows).to_csv(sig_path, index=False)

    def closed(series_id, lo, hi):
        if series_id != "10203":
            return []
        return [{"title": f"{h} vs. {a}", "score": sc_, "markets": [{"gameStartTime": str(ko)}]}
                for (h, a), sc_ in ((("Como", "Bologna"), "2-1"), (("Inter", "Torino"), "0-0"), (("Padova", "Bari"), "1-3"))]

    led_path = tmp_path / "led.csv"
    for k in range(3):
        paper.record(_sig_rows(REC, ko, prefix=f"e{k}").assign(主队=["Como", "Inter", "Padova"][k]), led_path, "挑剔规则+新闻")
    led = paper.load(led_path)
    led["状态"], led["成交比例"], led["结果"], led["开赛价"] = "已结算", 1.0, [1.0, 0.0, 0.0], [0.63, 0.60, 0.58]
    led["盈亏"] = led["份数"] * (led["结果"] - led["单价"])
    paper.save(led, led_path)
    before = led_path.read_bytes(), sig_path.read_bytes()
    out = evaluate.run(led_path, sig_path, tmp_path / "rep", results_cache=tmp_path / "results.csv", ai_dir=tmp_path,
                       closed=closed)
    text = out.read_text("utf-8")
    assert (led_path.read_bytes(), sig_path.read_bytes()) == before  # 只读
    assert "## 2. 市场层面" in text and "| 全部 | 6 | 3 |" in text
    assert "## 5. 判定表" in text and "未到" in text
    res = pd.read_csv(tmp_path / "results.csv")
    assert len(res) == 3 and set(res["主队进球"]) == {2, 0, 1}
    ok = evaluate.market_rows(evaluate.load_signals(sig_path), res)
    assert set(ok["h"].round(1)) == {2.0}  # 每场取离开赛前 2 小时最近的那次扫描
    # 赛果缓存续取：第二次不联网也能出报告
    assert evaluate.run(led_path, sig_path, tmp_path / "rep2", results_cache=tmp_path / "results.csv", ai_dir=tmp_path,
                        fetch=False).exists()


def test_signal_log_rewrite_keeps_old_rows(tmp_path):
    """信号日志：新版本扫描结果多了 3 列（买一数量、报价来源、备注，都在最后），第一次追加时整份重写，旧行旧列逐字节不变。"""
    from calcio_edge.live.scanner import append_log

    golden = Path(__file__).resolve().parent / "data" / "v1_scan_golden.csv"
    old = pd.read_csv(golden, dtype=str).drop(columns=["场景"]).head(60)
    log = tmp_path / "signals.csv"
    old.to_csv(log, index=False)
    old_lines = log.read_text("utf-8").splitlines()
    new = pd.read_csv(golden, dtype=str).drop(columns=["场景"]).tail(5).assign(买一数量="500.0", 报价来源="clob", 备注="")
    append_log(new, log)
    lines = log.read_text("utf-8").splitlines()
    assert lines[0] == old_lines[0] + ",买一数量,报价来源,备注"
    for a, b in zip(old_lines[1:], lines[1 : len(old_lines)]):
        assert b == a + ",,,"
    assert len(lines) == len(old_lines) + 5 and lines[-1].endswith(",500.0,clob,")
    append_log(new, log)  # 列已经一致：直接追加，不再整份重写
    assert len(log.read_text("utf-8").splitlines()) == len(old_lines) + 10
