"""F14：带重试的 HTTP 小工具；OpenLigaDB / Gamma 用它（假 session，不联网）。"""
import pytest
import requests

from blpoly import httputil as hu


class R:
    def __init__(self, status, data=None, headers=None):
        self.status_code, self._data, self.headers = status, data, headers or {}

    def json(self):
        if self._data is ValueError:
            raise ValueError("not json")
        return self._data


class S:
    def __init__(self, plan):
        self.plan, self.calls = list(plan), []

    def get(self, url, **kw):
        self.calls.append((url, kw))
        x = self.plan.pop(0)
        if isinstance(x, Exception):
            raise x
        return x


def test_retries_then_succeeds():
    waits = []
    s = S([R(503), R(429, headers={"retry-after": "2"}), R(200, {"ok": 1})])
    assert hu.get_json(s, "https://x.test/a?apiKey=SECRET123", sleep=waits.append) == {"ok": 1}
    assert waits == [1.5, 2.0] and len(s.calls) == 3


def test_connection_errors_and_message_has_no_query():
    s = S([requests.ConnectionError("boom https://x.test/a?apiKey=SECRET123")] * 3)
    with pytest.raises(hu.HTTPError) as e:
        hu.get_json(s, "https://x.test/a?apiKey=SECRET123", sleep=lambda x: None)
    assert "SECRET123" not in str(e.value) and "https://x.test/a" in str(e.value) and e.value.__cause__ is None
    assert len(s.calls) == 3


def test_4xx_no_retry_and_404():
    s = S([R(400, {})])
    with pytest.raises(hu.HTTPError) as e:
        hu.get_json(s, "https://x.test/b", sleep=lambda x: None)
    assert e.value.status == 400 and len(s.calls) == 1
    assert hu.get_json(S([R(404)]), "https://x.test/c", allow_404=True) is None
    with pytest.raises(hu.HTTPError, match="不是 JSON"):
        hu.get_json(S([R(200, ValueError)]), "https://x.test/d")


def test_only_given_kwargs_are_passed():
    s = S([R(200, [])])
    hu.get_json(s, "https://x.test/e", headers={"Accept": "application/json"}, timeout=7)
    assert s.calls[0][1] == {"timeout": 7, "headers": {"Accept": "application/json"}}


def test_openligadb_retries(monkeypatch):
    from blpoly.data import openligadb as o

    monkeypatch.setattr(hu.time, "sleep", lambda x: None)
    s = S([R(502), R(200, [])])
    assert o.get_matchdata("BL1", 2026, session=s) == [] and len(s.calls) == 2


def test_breaker_stops_retrying_timeouts_on_dead_host():
    hu.reset_breaker()
    url = "https://dead-host.test/x"
    for _ in range(2):                                         # 前两次：每次都重试到底
        s = S([requests.Timeout("t")] * 3)
        with pytest.raises(hu.HTTPError):
            hu.get_json(s, url, sleep=lambda x: None)
        assert len(s.calls) == 3
    s = S([requests.Timeout("t")] * 3)                        # 之后：超时不再重试
    with pytest.raises(hu.HTTPError):
        hu.get_json(s, url, sleep=lambda x: None)
    assert len(s.calls) == 1
    s = S([requests.ConnectionError("c"), R(200, {"ok": 1})])  # 断线（很快就失败的）照样重试；成功一次就清零
    assert hu.get_json(s, url, sleep=lambda x: None) == {"ok": 1}
    s = S([requests.Timeout("t"), R(200, [])])
    assert hu.get_json(s, url, sleep=lambda x: None) == [] and len(s.calls) == 2
    hu.reset_breaker()


def test_books_stop_after_two_dead_chunks(monkeypatch):
    from blpoly.polymarket.clob import ClobPublic

    monkeypatch.setattr(hu.time, "sleep", lambda x: None)

    class Dead:
        posts = 0

        def post(self, *a, **k):
            Dead.posts += 1
            raise requests.ConnectionError("断线")

    got = ClobPublic(session=Dead()).books([f"t{i}" for i in range(250)], chunk=50)
    assert len(got) == 0 and got.failed_chunks == 5 and len(got.failed_tokens) == 250 and Dead.posts == 4   # 2 个分片 × 2 次
