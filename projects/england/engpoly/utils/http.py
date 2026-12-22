"""带重试、限速和本地缓存的 HTTP 工具。

报错信息一律脱敏：The Odds API、卫报等把 key 放在查询串里，requests 的异常文本会带上完整 URL。
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger(__name__)

USER_AGENT = "engpoly/0.1 (personal research; football model)"

# 查询串里放密钥的参数名（大小写不敏感）。前面不能紧挨字母、数字、下划线或连字符，
# 所以 token_id=…、monkey=… 这类普通参数不受影响。
_SECRET_QS = re.compile(r"(?i)(?<![A-Za-z0-9_\-])(apikey|api-key|api_key|access_token|token|key)=([^&\s'\"<>#)]+)")


def _redact(text: str) -> str:
    """把查询串里的密钥值换成 ***（apiKey=SECRET → apiKey=***）。"""
    return _SECRET_QS.sub(lambda m: f"{m.group(1)}=***", str(text))


def _strip_query(url: str) -> str:
    return str(url).split("?", 1)[0]


def _reraise_redacted(exc: requests.RequestException) -> None:
    """用脱敏后的文本重新抛出同类型异常；构造不了同类型时退回 RequestException。"""
    msg = _redact(str(exc))
    try:
        new = type(exc)(msg)
    except Exception:  # pragma: no cover - 个别异常类型的构造参数不同
        new = requests.RequestException(msg)
    raise new from None

_session: requests.Session | None = None
_last_call: dict[str, float] = {}
_lock = threading.Lock()

# 各域名的最小调用间隔（秒），保护免费额度
MIN_INTERVAL = {
    "api.football-data.org": 6.5,         # 免费档 10 次/分钟
    "v3.football.api-sports.io": 6.5,     # 免费档 10 次/分钟
    "content.guardianapis.com": 1.1,
    "news.google.com": 1.0,
    "fantasy.premierleague.com": 0.5,
    "www.football-data.co.uk": 0.5,
    "gamma-api.polymarket.com": 0.1,
    "clob.polymarket.com": 0.1,
    "data-api.polymarket.com": 0.1,
    "site.api.espn.com": 0.3,
}


def session() -> requests.Session:
    global _session
    if _session is None:
        s = requests.Session()
        retry = Retry(
            total=4,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset(["GET", "POST", "DELETE"]),
            respect_retry_after_header=True,
        )
        s.mount("https://", HTTPAdapter(max_retries=retry))
        s.mount("http://", HTTPAdapter(max_retries=retry))
        s.headers.update({"User-Agent": USER_AGENT})
        _session = s
    return _session


def _throttle(url: str) -> None:
    host = urlparse(url).netloc
    gap = MIN_INTERVAL.get(host)
    if not gap:
        return
    with _lock:
        now = time.monotonic()
        wait = _last_call.get(host, 0.0) + gap - now
        if wait > 0:
            time.sleep(wait)
        _last_call[host] = time.monotonic()


def _cache_path(cache_dir: Path, key: str) -> Path:
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return cache_dir / h[:2] / f"{h}.json"


def request(
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    json_body: Any = None,
    timeout: float = 30.0,
    cache_dir: Path | None = None,
    cache_ttl: float = 0.0,
    as_json: bool = True,
) -> tuple[Any, dict[str, str]]:
    """发请求；返回 (内容, 响应头)。cache_ttl>0 时对 GET 做文件缓存。"""
    cache_key = None
    if cache_dir is not None and cache_ttl > 0 and method.upper() == "GET":
        cache_key = json.dumps([url, sorted((params or {}).items())], default=str)
        cp = _cache_path(cache_dir, cache_key)
        if cp.exists() and time.time() - cp.stat().st_mtime < cache_ttl:
            with open(cp, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            return payload["body"], payload.get("headers", {})

    _throttle(url)
    try:
        resp = session().request(method, url, params=params, headers=headers, json=json_body, timeout=timeout)
    except requests.RequestException as exc:
        _reraise_redacted(exc)
    if resp.status_code >= 400:
        snippet = _redact(resp.text[:300].replace("\n", " "))
        raise requests.HTTPError(f"{method} {_strip_query(url)} -> HTTP {resp.status_code}: {snippet}", response=resp)
    body: Any
    if as_json:
        try:
            body = resp.json()
        except ValueError as exc:
            raise ValueError(f"{url} 返回的不是 JSON：{resp.text[:200]}") from exc
    else:
        resp.encoding = resp.encoding or resp.apparent_encoding
        body = resp.text
    hdrs = {k.lower(): v for k, v in resp.headers.items()}

    if cache_key is not None:
        cp = _cache_path(cache_dir, cache_key)  # type: ignore[arg-type]
        cp.parent.mkdir(parents=True, exist_ok=True)
        with open(cp, "w", encoding="utf-8") as fh:
            json.dump({"body": body, "headers": hdrs}, fh)
    return body, hdrs


def get_json(url: str, **kw: Any) -> Any:
    body, _ = request("GET", url, **kw)
    return body


def get_text(url: str, **kw: Any) -> str:
    body, _ = request("GET", url, as_json=False, **kw)
    return body


def post_json(url: str, body: Any, **kw: Any) -> Any:
    out, _ = request("POST", url, json_body=body, **kw)
    return out


def download(url: str, dest: Path, timeout: float = 60.0, min_age_s: float = 0.0) -> Path:
    """下载文件到 dest；文件比 min_age_s 新就跳过。"""
    if dest.exists() and min_age_s > 0 and time.time() - dest.stat().st_mtime < min_age_s:
        return dest
    _throttle(url)
    try:
        resp = session().get(url, timeout=timeout)
    except requests.RequestException as exc:
        _reraise_redacted(exc)
    if resp.status_code >= 400:
        raise requests.HTTPError(f"GET {_strip_query(url)} -> HTTP {resp.status_code}", response=resp)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(resp.content)
    tmp.replace(dest)
    return dest
