"""审计 P3-2（日志文件、stage_seconds、last_scan.json 新键）与 P3-3（报告告警区、AI 研判的说明与提示词）。"""
import json
import logging
from datetime import datetime, timedelta, timezone

import pytest

from ligue_poly import runner
from ligue_poly.config import load_config
from ligue_poly.logs import log_path, set_run_id, setup_logging
from ligue_poly.news_ai.assess import ASSESS_PROMPT
from ligue_poly.report import warnings_area

from test_scan_flow import CheapClob, FakeEspn, FakeGamma, FakeLLM, NoEspn, _history


@pytest.fixture
def clean_logging():
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    yield
    for h in list(root.handlers):
        if h not in handlers:
            root.removeHandler(h)
            h.close()
    root.setLevel(level)


def test_log_file_written_with_run_id(tmp_path, clean_logging):
    path = setup_logging(False, tmp_path, "scan")
    assert path == log_path(tmp_path) and path.name.startswith("ligue_poly_")
    old = set_run_id("20261214T120000-abcdef")
    logging.getLogger("ligue_poly.test").info("扫描开始（测试）")
    set_run_id(old)
    logging.getLogger("ligue_poly.test").warning("扫描之外")
    setup_logging(False, tmp_path, "scan")  # 重复调用不重复加 handler
    for h in logging.getLogger().handlers:
        h.flush()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert any("[20261214T120000-abcdef]" in x and "扫描开始（测试）" in x and " INFO " in x for x in lines)
    assert sum("扫描之外" in x for x in lines) == 1 and any("[scan:" in x for x in lines)
    stderr = [h for h in logging.getLogger().handlers if getattr(h, "_ligue_poly", None) == "stderr"]
    assert len(stderr) == 1 and stderr[0].level == logging.WARNING  # 不加 -v：stderr 只显示 WARNING 以上
    setup_logging(True, tmp_path, "scan")
    assert stderr[0].level == logging.INFO


def test_last_scan_has_observability_keys(tmp_path, monkeypatch, clean_logging):
    setup_logging(False, tmp_path, "scan")
    cfg = load_config(None)
    cfg["model"]["residual"]["required"] = False  # 测试里没有训练好的修正层，只用统计核心
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F1"]
    monkeypatch.setattr(runner, "Espn", NoEspn)
    hist = _history()
    monkeypatch.setattr(runner.Engine, "load_history", lambda self, download=True, history=None: setattr(
        self, "history", hist) or hist)
    monkeypatch.setattr(runner, "GammaClient", FakeGamma)
    monkeypatch.setattr(runner, "ClobPublic", CheapClob)
    res = runner.run_scan(cfg, days=4, offline_history=True)
    last = json.loads((tmp_path / "last_scan.json").read_text(encoding="utf-8"))
    old = {"run_id", "matches", "signals", "orders", "report", "player_layer", "market_anchor", "market_mode",
           "reference", "flagged_matches", "flagged_outcomes", "residual", "ai_assess", "next_kickoff", "signal_list",
           "lineups", "freshness", "fast", "errors"}
    new = {"stage_seconds", "polymarket", "shadow_list", "risk_policy"}
    assert old | new <= set(last)
    st = last["stage_seconds"]
    assert {"history", "fit", "gamma", "espn", "odds", "residual", "assess", "books", "price", "db", "report",
            "total"} <= set(st) and st["total"] >= max(v for k, v in st.items() if k != "total")
    assert last["polymarket"]["matches"] == 1 and last["polymarket"]["outcomes"] == 14
    assert isinstance(last["polymarket"]["skipped"], dict)
    sl = last["signal_list"][0]
    assert {"match", "bet", "p_model", "price", "ev", "stake_usdc", "p_ref", "flag"} <= set(sl)  # 原有字段
    assert {"kickoff", "token_id", "tier", "ref_status", "edge", "day_scale", "lineup_status"} <= set(sl)
    assert sl["lineup_status"] == "none/none" and sl["edge"] > 0
    for h in logging.getLogger().handlers:
        h.flush()
    text = log_path(tmp_path).read_text(encoding="utf-8")
    assert f"[{res['run_id']}]" in text and "扫描结束" in text  # 扫描期间日志带本次的 run_id


def test_report_warning_area_lists_reference_and_missing_round():
    meta = {"reference": {"status": "missing", "error": "离线：没有缓存", "matches_missing": 2},
            "freshness": {"alerts": ["F2 历史数据缺 3 场 ESPN 上已完赛的比赛（评级少用了这些比分）"],
                          "history": {"F2": {"last_result": "2026-12-06"}}}}
    html = warnings_area(meta, [])
    assert html.count("<li>") == 2 and "告警（2）" in html
    assert "本次没有博彩参考" in html and "缺 3 场" in html
    ok = warnings_area({"reference": {"status": "cache", "snapshot_age_min": 20, "matches_missing": 0},
                        "freshness": {"alerts": [], "history": {"F1": {"last_result": "2026-12-13"}}}}, [])
    assert "<li>" not in ok and "20 分钟前的缓存" in ok and "数据新鲜度" in ok
    # 步骤失败、AI 沿用、临近开球无官方首发也进告警区
    class P:
        home, away, match_key = "Lyon", "Monaco", "F1:x:Lyon-Monaco"
        kickoff = datetime.now(timezone.utc) + timedelta(minutes=40)
        details = {"lineup_status": {"home": "official", "away": "expected"}}

    more = warnings_area({"errors": {"gamma": ["fr2-x：HTTP 500"]}, "ai_assess": {"fallback": 1}}, [P()])
    assert more.count("<li>") == 3 and "Monaco" in more and "沿用" in more and "Polymarket 赛事" in more


def test_ai_summary_caveat_and_prompt_rule(tmp_path, monkeypatch, clean_logging):
    assert "do NOT write percentages" in ASSESS_PROMPT and "summary_zh" in ASSESS_PROMPT
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F1"]
    cfg["llm"]["api_key"] = "fake"
    hist = _history()
    monkeypatch.setattr(runner.Engine, "load_history", lambda self, download=True, history=None: setattr(
        self, "history", hist) or hist)
    monkeypatch.setattr(runner, "GammaClient", FakeGamma)
    monkeypatch.setattr(runner, "ClobPublic", CheapClob)
    monkeypatch.setattr(runner, "Espn", FakeEspn)
    monkeypatch.setattr(runner, "make_llm", lambda cfg: FakeLLM())
    res = runner.run_scan(cfg, days=4, offline_history=True)
    html = open(res["report"], encoding="utf-8").read()
    assert "文字为定性描述；实际计入见本行数值，单队封顶 ±4%" in html
