"""A8：状态检查（engpoly status）、时段计划（sessions-plan）、退出码、调整明细、报告清理。只用临时库和临时目录。"""
from __future__ import annotations

import copy
import os
import time

import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from engpoly import cli, runner
from engpoly.config import PROJECT_ROOT, Settings
from engpoly.reports import status as st
from engpoly.storage import DB

NOW = pd.Timestamp("2026-12-14 21:30", tz="UTC")
iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _ctx(tmp_path, monkeypatch):
    raw = copy.deepcopy(yaml.safe_load((PROJECT_ROOT / "config" / "config.yaml").read_text(encoding="utf-8")))
    for k in ("FOOTBALL_DATA_ORG_TOKEN", "API_FOOTBALL_KEY", "ODDS_API_KEY", "POLYMARKET_PRIVATE_KEY"):
        monkeypatch.delenv(k, raising=False)
    return runner.Context(cfg=Settings(raw=raw, root=tmp_path), db=DB(tmp_path / "t.db"))


def _rec(kind, mk, ko, created, league="ELC", src="fixtures", tok="t1"):
    return {"record_id": f"{kind}-{mk}-{tok}-{created}", "kind": kind, "scheme": "market" if kind in ("close", "pre_close")
            else "base+adj", "league": league, "match_key": mk, "kickoff_utc": iso(ko), "kickoff_source": src,
            "created_utc": iso(created), "token_id": tok}


def _healthy_files(ctx):
    d = ctx.cfg.data_dir / "football_data_uk"
    d.mkdir(parents=True, exist_ok=True)
    for code in ("E0", "E1"):
        (d / f"{code}_2627.csv").write_text("Div,Date,HomeTeam,AwayTeam\n"
                                            f"{code},{(NOW - pd.Timedelta(days=2)).strftime('%d/%m/%Y')},A,B\n")
    m = ctx.cfg.data_dir / "models"
    m.mkdir(parents=True, exist_ok=True)
    for lg in ("EPL", "ELC"):
        (m / f"{lg}_dc.json").write_text(f'{{"ref_date": "{(NOW - pd.Timedelta(days=3)).date()}", '
                                         f'"train_cutoff": "2026-12-09 20:00:00"}}')


def test_status_strict_flags_missing_close_record(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch)
    _healthy_files(ctx)
    dec_t = st.last_decision_time(NOW)                      # 2026-12-11 16:00 UTC（周五）
    ko_done, ko_later = NOW - pd.Timedelta(hours=1), NOW + pd.Timedelta(days=2)
    ctx.db.insert_rows("shadow_records", [
        _rec("decision", "elc-a-b", ko_done, dec_t), _rec("post_lineup", "elc-a-b", ko_done, ko_done - pd.Timedelta(minutes=50)),
        _rec("close", "elc-a-b", ko_done, ko_done - pd.Timedelta(minutes=5)),
        _rec("decision", "elc-c-d", ko_done, dec_t), _rec("post_lineup", "elc-c-d", ko_done, ko_done - pd.Timedelta(minutes=50)),
        _rec("decision", "elc-e-f", ko_later, dec_t),     # 还没开球：不算缺
    ])
    s = st.collect_status(ctx, NOW)
    items = {it["项目"]: it for sec in s["sections"].values() for it in sec}
    assert items["D 段 ELC：有决策记录的比赛"]["值"] == 3
    assert items["D 段 ELC：已开球、缺收盘记录"]["值"] == 1 and not items["D 段 ELC：已开球、缺收盘记录"]["正常"]
    assert items["D 段 ELC：已开球、缺首发后记录"]["正常"] and items["上一个决策批次"]["正常"]
    assert not s["ok"] and any("缺收盘记录" in p for p in s["problems"])
    monkeypatch.setattr(cli, "_ctx", lambda cx: ctx)
    real_collect = st.collect_status
    monkeypatch.setattr(st, "collect_status", lambda c, now=None: s)
    r = CliRunner().invoke(cli.main, ["status", "--strict"])
    assert r.exit_code == 1 and "缺收盘记录" in r.output
    assert CliRunner().invoke(cli.main, ["status"]).exit_code == 0          # 不加 --strict 只显示
    # 补上收盘记录后全部正常，--strict 退出码 0
    ctx.db.insert_rows("shadow_records", [_rec("close", "elc-c-d", ko_done, ko_done - pd.Timedelta(minutes=5))])
    s2 = real_collect(ctx, NOW)
    assert s2["ok"], s2["problems"]
    monkeypatch.setattr(st, "collect_status", lambda c, now=None: s2)
    assert CliRunner().invoke(cli.main, ["status", "--strict", "--json"]).exit_code == 0


def test_status_warns_on_stale_football_data_and_old_model(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch)
    _healthy_files(ctx)
    (ctx.cfg.data_dir / "football_data_uk" / "E1_2627.csv").write_text(
        "Div,Date,HomeTeam,AwayTeam\nE1,29/11/2026,A,B\nE1,28/11/2026,C,D\n")
    (ctx.cfg.data_dir / "models" / "EPL_dc.json").write_text('{"ref_date": "2026-12-01"}')
    s = st.collect_status(ctx, NOW)
    items = {it["项目"]: it for sec in s["sections"].values() for it in sec}
    fd = items["football-data ELC 最后比赛日"]
    assert fd["值"] == "2026-11-29" and not fd["正常"] and "engpoly update" in fd["说明"]
    assert items["football-data EPL 最后比赛日"]["正常"]
    assert not items["模型 EPL 拟合时点"]["正常"] and items["模型 ELC 拟合时点"]["正常"]
    assert "!!" in st.format_status(s)


def test_status_flags_missing_decision_batch_only_when_fixtures_expected(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch)
    _healthy_files(ctx)
    dec_t = st.last_decision_time(NOW)
    s = st.collect_status(ctx, NOW)
    items = {it["项目"]: it for sec in s["sections"].values() for it in sec}
    assert items["上一个决策批次"]["正常"]                          # 没有属于这一批的比赛：不算异常
    ko = dec_t + pd.Timedelta(days=1, hours=4)                      # 周六 20:00 开球，属于周五 16:00 这一批
    ctx.db.insert_rows("forecasts", [{"created_utc": iso(dec_t), "league": "ELC", "match_key": "elc-x-y",
                                      "kickoff_utc": ko.isoformat()}])
    s = st.collect_status(ctx, NOW)
    items = {it["项目"]: it for sec in s["sections"].values() for it in sec}
    assert not items["上一个决策批次"]["正常"] and "1 场" in items["上一个决策批次"]["说明"]


def test_sessions_plan_merges_windows_and_handles_bst():
    """3 月 27 日（英国冬令时）和 29 日（夏令时）都是英国时间 15:00 开球：窗口的 UTC 时间差 1 小时；决策时点同理。"""
    uk = "Europe/London"
    ko = lambda s: pd.Timestamp(s, tz=uk).tz_convert("UTC")
    fx = {"EPL": pd.DataFrame([
        {"home": "A", "away": "B", "kickoff_utc": ko("2027-03-27 15:00")},
        {"home": "C", "away": "D", "kickoff_utc": ko("2027-03-27 15:00")},
        {"home": "E", "away": "F", "kickoff_utc": ko("2027-03-27 17:30")},     # 经 16:20 那场和 15:00 的窗口连上：合并
        {"home": "O", "away": "P", "kickoff_utc": ko("2027-03-27 20:00")},     # 隔开 68 分钟：单独一个时段
        {"home": "G", "away": "H", "kickoff_utc": ko("2027-03-29 15:00")},
        {"home": "I", "away": "J", "kickoff_utc": ko("2027-04-05 15:00")},     # 超出时间范围
    ]), "ELC": pd.DataFrame([{"home": "K", "away": "L", "kickoff_utc": ko("2027-03-27 15:00")},
                             {"home": "M", "away": "N", "kickoff_utc": ko("2027-03-27 16:20")}])}
    now = pd.Timestamp("2027-03-26 10:00", tz="UTC")
    plan = st.sessions_plan(fx, now, hours=96)
    s = plan["sessions"]
    assert [(x["start_utc"], x["end_utc"], x["minutes"]) for x in s] == [
        ("2027-03-27T13:35:00Z", "2027-03-27T17:27:00Z", 232),      # 冬令时：英国 15:00 = UTC 15:00，开球前 85 分钟
        ("2027-03-27T18:35:00Z", "2027-03-27T19:57:00Z", 82),
        ("2027-03-29T12:35:00Z", "2027-03-29T13:57:00Z", 82)]       # 夏令时：英国 15:00 = UTC 14:00，早 1 小时
    assert s[0]["leagues"] == ["ELC", "EPL"] and len(s[0]["matches"]) == 5
    assert s[0]["command"] == "engpoly paper-session --minutes 232 --leagues ELC,EPL"
    assert s[2]["matches"][0]["kickoff_uk"] == "2027-03-29 15:00"
    assert plan["decisions_utc"] == ["2027-03-26T16:00:00Z", "2027-03-30T15:00:00Z"]   # 周五 16:00 GMT、周二 16:00 BST
    assert "2027-03-30T15:00:00Z" in st.format_plan(plan)
    # 已经进入窗口的比赛：从现在开始
    late = st.sessions_plan({"EPL": fx["EPL"].iloc[:1]}, ko("2027-03-27 14:00"), hours=6)
    assert late["sessions"][0]["start_utc"] == "2027-03-27T14:00:00Z"


def test_paper_session_and_decision_exit_codes(monkeypatch, tmp_path):
    ctx = _ctx(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "_ctx", lambda cx: ctx)
    monkeypatch.setattr(runner, "paper_session", lambda *a, **k: {"scans": 3, "errors": 1})
    assert CliRunner().invoke(cli.main, ["paper-session", "--minutes", "1", "--no-odds"]).exit_code == 2
    monkeypatch.setattr(runner, "paper_session", lambda *a, **k: {"scans": 3, "errors": 0})
    assert CliRunner().invoke(cli.main, ["paper-session", "--minutes", "1", "--no-odds"]).exit_code == 0
    from engpoly.research import shadow as sh
    monkeypatch.setattr(sh, "decision_batch", lambda c, leagues=None, now=None, refit=True: {"ELC": 0, "EPL": 0})
    monkeypatch.setattr(runner, "decision_coverage", lambda c, lgs, now: {"ELC": {"eligible": 5, "recorded": 0},
                                                                         "EPL": {"eligible": 0, "recorded": 0}})
    r = CliRunner().invoke(cli.main, ["shadow", "decision"])
    assert r.exit_code == 2 and "eligible" in r.output
    monkeypatch.setattr(runner, "decision_coverage", lambda c, lgs, now: {"ELC": {"eligible": 5, "recorded": 5}})
    assert CliRunner().invoke(cli.main, ["shadow", "decision"]).exit_code == 0
    monkeypatch.setattr(runner, "decision_coverage", lambda c, lgs, now: {"EPL": {"eligible": 0, "recorded": 0}})
    assert CliRunner().invoke(cli.main, ["shadow", "decision"]).exit_code == 0       # 本来就没比赛


def test_adjust_items_keep_last_per_state(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from engpoly.model.availability import AdjustmentItem

    ctx = _ctx(tmp_path, monkeypatch)
    g = SimpleNamespace(match_key="elc-a-b", home="A", away="B", kickoff_utc=NOW)

    def fc(n, delta):
        return SimpleNamespace(lam_base=(1.5, 1.1), lam_model=(1.4, 1.2), notes=[f"note {n}"],
                               items=[AdjustmentItem("A", f"P{k}", "attack", delta, "own", "缺阵") for k in range(n)])

    runner._record_adjust_items(ctx, "ELC", g, fc(3, -0.02), {})
    runner._record_adjust_items(ctx, "ELC", g, fc(2, -0.01), {})                     # 首发前：只留最后一次
    runner._record_adjust_items(ctx, "ELC", g, fc(1, -0.05), {"A": {"starters": ["x"]}, "B": {"starters": ["y"]}})
    df = ctx.db.query("SELECT * FROM adjust_items")
    pre, post = df[df["has_lineup"] == 0], df[df["has_lineup"] == 1]
    assert len(pre) == 3 and len(post) == 2                                          # 2 项 + 1 条备注；1 项 + 1 条备注
    assert set(pre.loc[pre["kind"] != "note", "delta_log"]) == {-0.01}
    assert post.loc[post["kind"] == "note", "detail"].iloc[0] == "note 1"
    assert float(post["lam_base_h"].iloc[0]) == 1.5 and float(post["lam_adj_a"].iloc[0]) == 1.2
    idx = ctx.db.query("SELECT name FROM sqlite_master WHERE type='index'")["name"].tolist()
    assert {"idx_shadow_kind_match", "idx_shadow_token_kind", "idx_orders_mode_status", "idx_forecasts_match"} <= set(idx)


def test_prune_reports_keeps_csv_and_recent(tmp_path):
    from engpoly.reports.report import prune_scan_reports

    d = tmp_path / "reports"
    d.mkdir()
    now = time.time()
    for name, age_days in (("scan_old.html", 9), ("scan_old.md", 9), ("scan_old.csv", 9), ("scan_new.html", 1),
                           ("perf_paper_x.md", 30)):
        p = d / name
        p.write_text("x")
        os.utime(p, (now - age_days * 86400, now - age_days * 86400))
    dry = prune_scan_reports(d, 7, now=now, dry_run=True)
    assert dry["deleted"] == 2 and (d / "scan_old.html").exists()
    res = prune_scan_reports(d, 7, now=now)
    assert res["deleted"] == 2 and res["kept_csv"] == 1
    assert sorted(p.name for p in d.iterdir()) == ["perf_paper_x.md", "scan_new.html", "scan_old.csv"]
