"""A1：网络出错、HTTP 报错时，查询串里的密钥不能进异常文本（日志会原样写出异常）。"""
from __future__ import annotations

import pytest
import requests

from engpoly.utils import http


class _RaisingSession:
    def __init__(self, exc):
        self.exc = exc

    def request(self, *a, **k):
        raise self.exc

    def get(self, *a, **k):
        raise self.exc


class _Resp:
    def __init__(self, status, text):
        self.status_code, self.text, self.headers = status, text, {}


class _RespSession:
    def __init__(self, resp):
        self.resp = resp

    def request(self, *a, **k):
        return self.resp

    def get(self, *a, **k):
        return self.resp


def test_network_error_does_not_leak_query_secrets(monkeypatch):
    msg = ("HTTPSConnectionPool(host='api.the-odds-api.com', port=443): Max retries exceeded with url: "
           "/v4/x?apiKey=SECRET&regions=eu&api-key=SECRET2&token=SECRET3&key=SECRET4&access_token=SECRET5 "
           "(Caused by NewConnectionError('refused'))")
    monkeypatch.setattr(http, "session", lambda: _RaisingSession(requests.ConnectionError(msg)))
    with pytest.raises(requests.ConnectionError) as ei:
        http.request("GET", "https://api.the-odds-api.com/v4/x", params={"apiKey": "SECRET", "regions": "eu"})
    text = str(ei.value)
    assert "SECRET" not in text and "apiKey=***" in text and "regions=eu" in text
    assert ei.value.__cause__ is None and ei.value.__suppress_context__      # 原异常（含密钥）不再挂在链上
    # download() 同样处理
    monkeypatch.setattr(http, "session", lambda: _RaisingSession(requests.Timeout(msg)))
    with pytest.raises(requests.Timeout) as ei2:
        http.download("https://example.org/x.csv?key=SECRET4", http.Path("/nonexistent/never-written.csv"))
    assert "SECRET" not in str(ei2.value)


def test_redact_keeps_ordinary_parameters():
    s = "GET /prices-history?token_id=123&market=456&monkey=ok&apikey=abc"
    assert http._redact(s) == "GET /prices-history?token_id=123&market=456&monkey=ok&apikey=***"


def test_http_error_message_has_no_query_string(monkeypatch):
    resp = _Resp(400, "bad request for apiKey=SECRET")
    monkeypatch.setattr(http, "session", lambda: _RespSession(resp))
    with pytest.raises(requests.HTTPError) as ei:
        http.request("GET", "https://api.the-odds-api.com/v4/sports/x/odds?apiKey=SECRET&regions=eu",
                     params={"apiKey": "SECRET"})
    text = str(ei.value)
    assert "SECRET" not in text and "?" not in text.split(" -> ")[0] and "HTTP 400" in text
    monkeypatch.setattr(http, "session", lambda: _RespSession(_Resp(403, "")))
    with pytest.raises(requests.HTTPError) as ei2:
        http.download("https://example.org/x.csv?key=SECRET4", http.Path("/nonexistent/never-written.csv"))
    assert "SECRET" not in str(ei2.value) and "?" not in str(ei2.value)
