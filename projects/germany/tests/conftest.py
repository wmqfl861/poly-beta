"""所有测试自动生效的离线保护（审核方案 F20 第 1 步）。

- 把各个 key 的环境变量设成空字符串：已存在的空值不会被 load_dotenv 覆盖，所以测试进程拿不到 .env 里的真实 key；
  另外把 dotenv.load_dotenv 换成空函数，测试根本不读 .env。
- 堵死 requests 的出口：任何真实请求都会抛 AssertionError，并且记下来；即使被代码里的 safe() 吞掉，
  测试结束时也会因为「试图联网」而失败。需要网络数据的测试请自己传假 session 对象（不受影响）。
"""
from __future__ import annotations

import pytest

SECRET_ENV = ("ODDS_API_KEY", "ZHIPU_API_KEY", "API_FOOTBALL_KEY", "FOOTBALL_DATA_ORG_KEY", "GROQ_API_KEY", "GEMINI_API_KEY",
              "OPENROUTER_API_KEY", "SILICONFLOW_API_KEY", "POLY_PRIVATE_KEY", "POLY_FUNDER")


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    for k in SECRET_ENV:
        monkeypatch.setenv(k, "")            # 已存在的空值不会被 load_dotenv 覆盖
    try:
        import dotenv

        monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    except ImportError:
        pass
    attempts: list[str] = []

    def deny(self, method, url, *a, **k):
        attempts.append(f"{method} {str(url).split('?')[0]}")
        raise AssertionError(f"测试不允许联网：{method} {str(url).split('?')[0]}")

    monkeypatch.setattr("requests.sessions.Session.request", deny)
    yield attempts
    assert not attempts, f"测试试图联网（被拦下）：{attempts}"
