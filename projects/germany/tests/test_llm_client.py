"""F20：LLM 客户端的 429 退避、400 去掉额外参数后重试、错误信息里不带 key（超时预算见 test_news_budget.py）。假 session，不联网。"""
import json

import pytest
import requests

import blpoly.news.llm_client as lc
from blpoly.news.llm_client import LLMClient, LLMError

KEY = "FAKE_ZHIPU_KEY_0123456789"


def _resp(status, body, headers=None):
    r = requests.Response()
    r.status_code = status
    r._content = json.dumps(body).encode() if not isinstance(body, bytes) else body
    r.headers.update(headers or {})
    return r


class Seq:
    """按顺序返回准备好的响应，记下每次请求的 payload 和请求头。"""

    def __init__(self, *resps):
        self.resps, self.payloads, self.headers = list(resps), [], []

    def post(self, url, headers=None, data=None, timeout=None):
        self.payloads.append(json.loads(data))
        self.headers.append(headers)
        return self.resps.pop(0)


OK = {"choices": [{"message": {"content": '{"events": []}'}}], "usage": {"total_tokens": 9}}


@pytest.fixture
def no_sleep(monkeypatch):
    waits = []
    monkeypatch.setattr(lc.time, "sleep", lambda s: waits.append(s))
    return waits


def _cli(s, **k):
    return LLMClient(provider="zhipu", model="glm-x", api_key=KEY, min_interval=0, session=s, **k)


def test_429_backoff_honours_retry_after(no_sleep):
    s = Seq(_resp(429, {"error": "rate"}, {"retry-after": "3"}), _resp(503, {}), _resp(200, OK))
    assert _cli(s).chat_json("sys", "user") == {"events": []}
    assert no_sleep == [3.0, 8.0] and len(s.payloads) == 3          # 先按 retry-after，之后指数退避（4 → 8）


def test_400_strips_extras_and_retries(no_sleep):
    s = Seq(_resp(400, {"error": "unknown field"}), _resp(200, OK))
    cli = _cli(s, extra={"thinking": {"type": "enabled"}, "reasoning_effort": "max"})
    cli.chat_json("sys", "user")
    first, second = s.payloads
    assert first["response_format"] == {"type": "json_object"} and first["reasoning_effort"] == "max"
    assert "response_format" not in second and "thinking" not in second and "reasoning_effort" not in second


def test_error_message_has_no_key(no_sleep):
    s = Seq(_resp(401, {"error": {"message": "invalid api key"}}))
    with pytest.raises(LLMError) as e:
        _cli(s).chat("sys", "user")
    assert "401" in str(e.value) and KEY not in str(e.value)
    assert s.headers[0]["Authorization"] == f"Bearer {KEY}"         # key 只在请求头里


def test_connection_error_message_has_no_key(no_sleep):
    class Broken:
        def post(self, *a, **k):
            raise requests.ConnectionError(f"proxy said: Bearer {KEY}")   # 就算底层异常带了 key，也只报类名

    with pytest.raises(LLMError) as e:
        _cli(Broken()).chat("sys", "user")
    assert KEY not in str(e.value) and "ConnectionError" in str(e.value)
