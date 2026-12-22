"""带重试、限速和磁盘缓存的 HTTP 客户端。"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .io import atomic_write_bytes

log = logging.getLogger(__name__)

# P1-7：这些查询参数的值不能出现在日志和错误信息里（The Odds API 的 key 就放在 apiKey 参数里）
SECRET_PARAMS = {"apikey", "api_key", "key", "token", "authtoken", "access_token", "auth_token"}


def _redact(url: str | None) -> str:
    """把 URL 里名字像密钥的查询参数值换成 ***。"""
    if not url:
        return str(url)
    try:
        u = urlparse(str(url))
        if not u.query:
            return str(url)
        q = [(k, "***" if k.lower() in SECRET_PARAMS else v) for k, v in parse_qsl(u.query, keep_blank_values=True)]
        return urlunparse(u._replace(query=urlencode(q, safe="*:/,")))
    except ValueError:
        return "<url>"


def redact_text(text: str | None, secrets: list[str | None]) -> str:
    """把文字里出现的密钥原文换成 ***（例如接口把 key 回显在错误信息里）。"""
    out = str(text or "")
    for s in secrets:
        if s and len(s) >= 6:
            out = out.replace(s, "***")
    return out


class Http:
    def __init__(self, cache_dir: str | Path = "data/cache", timeout: float = 30,
                 user_agent: str = "Mozilla/5.0 (lpoly research tool)"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.s = requests.Session()
        retry = Retry(total=3, backoff_factor=1.5, status_forcelist=(500, 502, 503, 504),
                      allowed_methods=frozenset(["GET", "POST"]), raise_on_status=False)
        self.s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=16))
        self.s.mount("http://", HTTPAdapter(max_retries=retry, pool_maxsize=16))
        self.s.headers.update({"User-Agent": user_agent, "Accept-Language": "es-ES,es;q=0.9,en;q=0.8"})
        self._last: dict[str, float] = {}
        self._min_interval: dict[str, float] = {}
        self._lock = threading.Lock()

    # ---------- 限速 ----------
    def set_min_interval(self, host: str, seconds: float) -> None:
        self._min_interval[host] = seconds

    def _throttle(self, url: str) -> None:
        host = urlparse(url).netloc
        gap = self._min_interval.get(host, 0.0)
        if gap <= 0:
            return
        with self._lock:
            wait = self._last.get(host, 0.0) + gap - time.time()
            if wait > 0:
                time.sleep(wait)
            self._last[host] = time.time()

    # ---------- 缓存 ----------
    def _cache_path(self, key: str, ext: str, permanent: bool = False) -> Path:
        """ttl=-1（永久缓存：RFEF 公告、已完赛的 ESPN 摘要等）放在 permanent/ 子目录，cache-prune 不清理它。"""
        h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]
        return (self.cache_dir / "permanent" if permanent else self.cache_dir) / f"{h}.{ext}"

    def _read_cache(self, path: Path, ttl: float | None):
        if ttl is None or not path.exists():
            return None
        if ttl >= 0 and time.time() - path.stat().st_mtime > ttl:
            return None
        return path.read_bytes()

    def forget(self, url: str, params: dict | None = None) -> None:
        """删掉某个请求的缓存（例如返回 200 但内容不能用的响应，不能一直缓存下去）。"""
        key = url + "?" + json.dumps(params or {}, sort_keys=True)
        self._cache_path(key, "bin").unlink(missing_ok=True)
        self._cache_path(key, "bin", permanent=True).unlink(missing_ok=True)

    # ---------- 请求 ----------
    def get(self, url: str, params: dict | None = None, headers: dict | None = None,
            ttl: float | None = None, allow_status: tuple[int, ...] = ()) -> requests.Response | None:
        """GET；ttl 秒内命中缓存则不发请求（ttl=-1 表示永久缓存）。返回 Response 或 None（缓存命中时为伪 Response）。"""
        key = url + "?" + json.dumps(params or {}, sort_keys=True)
        permanent = ttl is not None and ttl < 0
        cpath = self._cache_path(key, "bin", permanent)
        cached = self._read_cache(cpath, ttl)
        if cached is None and permanent:          # 2026-12-14 以前的永久缓存还在根目录：读到就挪进 permanent/
            legacy = self._cache_path(key, "bin")
            cached = self._read_cache(legacy, ttl)
            if cached is not None:
                try:
                    cpath.parent.mkdir(parents=True, exist_ok=True)
                    legacy.replace(cpath)
                except OSError:
                    pass
        if cached is not None:
            r = requests.Response()
            r.status_code = 200
            r._content = cached
            r.url = url
            r.encoding = "utf-8"
            return r
        self._throttle(url)
        try:
            r = self.s.get(url, params=params, headers=headers, timeout=self.timeout)
        except requests.RequestException as e:
            raise HttpError(f"GET {_redact(url)}: {type(e).__name__}") from e
        if r.status_code == 200:
            if ttl is not None:
                atomic_write_bytes(cpath, r.content)
        elif r.status_code not in allow_status:
            log.warning("GET %s -> HTTP %s", _redact(r.url), r.status_code)
        return r

    def get_json(self, url: str, params: dict | None = None, headers: dict | None = None,
                 ttl: float | None = None) -> Any:
        r = self.get(url, params=params, headers=headers, ttl=ttl)
        if r is None or r.status_code != 200:
            raise HttpError(f"GET {_redact(url)} failed: {None if r is None else r.status_code}")
        try:
            return r.json()
        except ValueError as e:
            self.forget(url, params)          # 200 但不是 JSON（验证页、改版页）：不缓存
            raise HttpError(f"GET {_redact(url)}: response is not JSON") from e

    def post_json(self, url: str, payload: Any, headers: dict | None = None) -> Any:
        self._throttle(url)
        try:
            r = self.s.post(url, json=payload, headers=headers, timeout=self.timeout)
        except requests.RequestException as e:
            raise HttpError(f"POST {_redact(url)}: {type(e).__name__}") from e
        if r.status_code != 200:
            raise HttpError(f"POST {_redact(url)} -> HTTP {r.status_code}: {r.text[:300]}")
        return r.json()


class HttpError(RuntimeError):
    pass


def _is_permanent_content(path: Path) -> bool:
    """按内容判断旧的根目录缓存里哪些其实是永久缓存：RFEF 公告 PDF、已完赛比赛的 ESPN 摘要。"""
    try:
        with open(path, "rb") as f:
            head = f.read(4)
            if head.startswith(b"%PDF"):
                return True
            if not head.startswith(b"{"):
                return False
            f.seek(0)
            data = f.read()
        if b'"rosters"' not in data or b'"header"' not in data:
            return False
        js = json.loads(data)
        comp = ((js.get("header") or {}).get("competitions") or [{}])[0]
        return bool(((comp.get("status") or {}).get("type") or {}).get("completed"))
    except (OSError, ValueError, AttributeError, IndexError, TypeError):
        return False


def cache_prune(cache_dir: str | Path, days: float = 14, dry_run: bool = False) -> dict:
    """P3-4：清理根目录里超过 days 天没更新的缓存文件（代码里有期限的缓存最长 24 小时，超过 days 天的一定已过期）。
    permanent/ 不动；根目录里的 RFEF 公告和已完赛 ESPN 摘要挪进 permanent/，不删。"""
    root = Path(cache_dir)
    cutoff = time.time() - days * 86400
    out = {"deleted": 0, "deleted_mb": 0.0, "moved_permanent": 0, "kept": 0}
    for p in sorted(root.glob("*")):
        if not p.is_file():
            continue
        st = p.stat()
        if st.st_mtime >= cutoff:
            out["kept"] += 1
            continue
        if _is_permanent_content(p):
            out["moved_permanent"] += 1
            if not dry_run:
                (root / "permanent").mkdir(exist_ok=True)
                p.replace(root / "permanent" / p.name)
            continue
        out["deleted"] += 1
        out["deleted_mb"] += st.st_size / 1e6
        if not dry_run:
            p.unlink(missing_ok=True)
    out["deleted_mb"] = round(out["deleted_mb"], 1)
    return out
