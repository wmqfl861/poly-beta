"""HTTP 小工具（审核方案 F14）：带重试的 GET / POST，异常文本里不带查询串。

以前 OpenLigaDB、Gamma、CLOB 的请求都只试一次：OpenLigaDB 在 24 小时扫描时失败一次，这个联赛这一批就没有纸面记录。
- 连接错误、超时、HTTP 429 / 5xx：等 backoff × 第几次 秒后重试（有 retry-after 就按它，最多等 30 秒），最多 retries 次。
- 其他 4xx 不重试；allow_404=True 时 404 返回 None。
- 抛出的 HTTPError 只写「方法 + 不带查询串的地址 + 状态码 / 异常类型」，并切断异常链（查询串里可能有 key）。
- 熔断：同一个主机连续 BREAKER 次「重试后仍超时」之后，本进程里再遇到这个主机超时就不重试（服务整体挂掉时，
  不让每个请求都等满 3 次超时，把扫描拖过 timeout）。成功一次就清零。
"""
from __future__ import annotations

import time
from urllib.parse import urlsplit

import requests

RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
BREAKER = 2
_TIMEOUTS: dict[str, int] = {}   # 主机 → 连续「重试后仍超时」的次数（本进程内）


def reset_breaker() -> None:
    _TIMEOUTS.clear()


class HTTPError(RuntimeError):
    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


def _base(url) -> str:
    return str(url).split("?")[0]


def _wait(r, attempt: int, backoff: float) -> float:
    ra = (getattr(r, "headers", None) or {}).get("retry-after") if r is not None else None
    try:
        return min(30.0, float(ra)) if ra is not None else backoff * (attempt + 1)
    except (TypeError, ValueError):
        return backoff * (attempt + 1)


def request_json(session, method: str, url: str, *, params=None, json_body=None, headers=None, timeout: float = 20.0,
                 retries: int = 2, backoff: float = 1.5, allow_404: bool = False, sleep=None):
    """发请求并返回解析后的 JSON。只把给了值的参数传给 session（测试里的假 session 不必支持全部参数）。"""
    sleep = sleep or time.sleep
    s = session if session is not None else requests.Session()
    method = method.upper()
    for attempt in range(retries + 1):
        kw = {"timeout": timeout}
        if params is not None:
            kw["params"] = params
        if headers is not None:
            kw["headers"] = headers
        if json_body is not None:
            kw["json"] = json_body
        host = urlsplit(str(url)).netloc
        try:
            r = s.get(url, **kw) if method == "GET" else s.post(url, **kw)
        except (requests.ConnectionError, requests.Timeout) as e:
            slow = isinstance(e, requests.Timeout)
            if attempt < retries and not (slow and _TIMEOUTS.get(host, 0) >= BREAKER):
                sleep(_wait(None, attempt, backoff))
                continue
            if slow:
                _TIMEOUTS[host] = _TIMEOUTS.get(host, 0) + 1
            raise HTTPError(f"{method} {_base(url)} 失败：{type(e).__name__}") from None
        _TIMEOUTS.pop(host, None)
        code = getattr(r, "status_code", None)
        if code is None:                      # 简化的假响应：只有 raise_for_status / json
            r.raise_for_status()
            return r.json()
        if allow_404 and code == 404:
            return None
        if code in RETRY_STATUS and attempt < retries:
            sleep(_wait(r, attempt, backoff))
            continue
        if code >= 400:
            raise HTTPError(f"{method} {_base(url)} 返回 HTTP {code}", code) from None
        try:
            return r.json()
        except ValueError:
            raise HTTPError(f"{method} {_base(url)} 返回的不是 JSON", code) from None
    raise HTTPError(f"{method} {_base(url)} 重试次数用尽")


def get_json(session, url: str, *, params=None, headers=None, timeout: float = 20.0, retries: int = 2, backoff: float = 1.5,
             allow_404: bool = False, sleep=None):
    return request_json(session, "GET", url, params=params, headers=headers, timeout=timeout, retries=retries,
                        backoff=backoff, allow_404=allow_404, sleep=sleep)
