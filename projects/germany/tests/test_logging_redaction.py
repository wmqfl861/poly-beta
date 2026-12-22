"""F4：The Odds API 的 key 不能进日志（接口返回 401/429、连接失败、未捕获异常、报告文本）。"""
import importlib.util
import io
import logging
import re
import sys
import threading
from pathlib import Path

import pytest
import requests
from requests.models import PreparedRequest

from blpoly import logutil
from blpoly.data.odds_api import OddsAPI, OddsAPIError, european_fixtures, odds_frame

ROOT = Path(__file__).resolve().parents[1]
FAKE = "FAKEKEY_0123456789abcdef"


class FakeSession:
    """按 requests 的真实行为拼 URL（key 在查询串里），再返回 401（额度用完）或抛连接错误。"""

    def __init__(self, mode):
        self.mode = mode

    def get(self, url, params=None, timeout=None, **k):
        p = PreparedRequest()
        p.prepare_url(url, params)
        if self.mode == "401":
            r = requests.Response()
            r.status_code, r.reason, r.url = 401, "Unauthorized", p.url
            r._content = b'{"message":"Usage quota has been reached","error_code":"OUT_OF_USAGE_CREDITS"}'
            r.headers["x-requests-remaining"] = "0"
            return r
        from urllib3.exceptions import MaxRetryError

        path = p.url.split("the-odds-api.com", 1)[1]
        raise requests.ConnectionError(MaxRetryError(None, path, "Connection reset by peer"))


@pytest.fixture
def redaction(monkeypatch):
    """安装脱敏（和入口脚本一样），测试结束后恢复 logging 的全局状态。"""
    old_factory = logging.getLogRecordFactory()
    monkeypatch.setattr(logutil, "_installed", {"factory": False})
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    root = logging.getLogger()
    root.addHandler(h)
    logutil.install_redaction()
    yield buf
    root.removeHandler(h)
    logging.setLogRecordFactory(old_factory)


def _load_script():
    spec = importlib.util.spec_from_file_location("run_matchday", ROOT / "scripts" / "run_matchday.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_matchday"] = mod
    spec.loader.exec_module(mod)
    return mod


def _no_key(text: str) -> None:
    assert FAKE not in text
    assert not re.search(r"(?i)apikey=(?!\*\*\*)", text), text


@pytest.mark.parametrize("mode", ["401", "conn"])
def test_odds_errors_have_no_key_or_url(mode):
    oa = OddsAPI(key=FAKE, session=FakeSession(mode))
    with pytest.raises(OddsAPIError) as e1:
        oa.odds("BL1")
    with pytest.raises(OddsAPIError) as e2:
        european_fixtures(FAKE, session=FakeSession(mode))
    for e in (e1.value, e2.value):
        assert "the-odds-api.com" not in str(e)
        _no_key(str(e))
        # from None：traceback 里不会再带出原始异常（连接失败那种）；401 本来就没有上一个异常
        assert e.__cause__ is None and (e.__context__ is None or e.__suppress_context__)
    if mode == "401":
        assert "401" in str(e1.value) and "Usage quota" in str(e1.value) and "剩余额度 0" in str(e1.value)


@pytest.mark.parametrize("mode", ["401", "conn"])
def test_safe_logs_no_key(redaction, mode):
    """和 scripts/run_matchday.py 里的调用方式完全相同（审核复现 F4 的 4 条日志）。"""
    mod = _load_script()
    oa = OddsAPI(key=FAKE, session=FakeSession(mode))
    mod.safe("BL1 赔率（The Odds API）", lambda: odds_frame(oa.odds("BL1")), default=None)
    mod.safe("欧战赛程（The Odds API /events，不耗额度）", european_fixtures, FAKE, session=FakeSession(mode), default=None)
    text = redaction.getvalue()
    assert len([x for x in text.splitlines() if "WARNING" in x]) == 2
    _no_key(text)


def test_second_line_redacts_env_values_and_query_strings(redaction, monkeypatch):
    """第二道保险：就算别的模块把带 key 的 URL 写进异常，日志里也是 ***。"""
    monkeypatch.setenv("ODDS_API_KEY", FAKE)
    log = logging.getLogger("matchday")
    log.warning("%s 失败：%s", "某数据源", f"401 Client Error for url: https://x.test/v4/odds?apiKey={FAKE}&markets=h2h")
    log.warning("别处：token=abcdef123456 和 key=zzzzzz999 以及 Bearer abc.def-ghi_jkl123")
    try:
        raise RuntimeError(f"嵌在异常里：{FAKE}")
    except RuntimeError:
        log.exception("出错了")
    text = redaction.getvalue()
    _no_key(text)
    assert "abcdef123456" not in text and "zzzzzz999" not in text and "abc.def-ghi_jkl123" not in text
    assert text.count("***") >= 4 and "嵌在异常里" in text
    monkeypatch.delenv("ODDS_API_KEY")
    assert logutil.redact(f"x?apiKey={FAKE}&y=1") == "x?apiKey=***&y=1"   # 环境变量里没有时靠查询串规则
    assert logutil.redact("token_id=123&match_key=a") == "token_id=123&match_key=a"   # 不误伤普通参数


def test_uncaught_exception_hook_redacts(redaction, monkeypatch, capsys):
    monkeypatch.setenv("ODDS_API_KEY", FAKE)
    try:
        raise ValueError(f"https://api.the-odds-api.com/v4/sports/x/odds?apiKey={FAKE}")
    except ValueError:
        sys.excepthook(*sys.exc_info())
    err = capsys.readouterr().err
    assert "ValueError" in err
    _no_key(err)


def test_report_markdown_is_redacted(tmp_path, monkeypatch):
    import pandas as pd

    from blpoly.pipeline import write_report

    monkeypatch.setenv("ODDS_API_KEY", FAKE)
    path = write_report([], pd.DataFrame(), pd.DataFrame(), tmp_path, "20261218_0130",
                        extra=[f"- 某段异常：url=https://x.test/odds?apiKey={FAKE}"])
    text = path.read_text(encoding="utf-8")
    assert "某段异常" in text
    _no_key(text)
