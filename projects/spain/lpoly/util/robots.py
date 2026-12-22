"""robots.txt 检查（P1-8）。

policy（config.yaml 的 http.robots_policy）：
  "wildcard"（默认）：只看对所有访问者（User-agent: *）的规则——本工具的 User-Agent 不是那些被点名的 AI 爬虫；
                      robots.txt 里如果专门点了本工具的名字（lpoly），也照它的规则。
  "treat_as_ai"：     还要求对 GPTBot / ClaudeBot / anthropic-ai / CCBot / PerplexityBot 也都允许
                      （这个口径下 Mundo Deportivo、AS、Marca、Biwenger、football-data.co.uk 都不能用；用户还没定，先不切换）。

每个域名的 robots.txt 缓存 24 小时。按 RFC 9309：4xx（如 404、410、403，“robots.txt 不可用”）= 允许；
取不到（网络错误、429、5xx）时用上一次成功取到的那份，一份都没有就按“不允许”处理。带 key 的正式接口不经过这里。
（feeds.as.com 的 robots.txt 返回 403，按 RFC 9309 视为允许，和审核时的判断一致。）
"""
from __future__ import annotations

import logging
from collections import Counter
from urllib import robotparser
from urllib.parse import urlparse

log = logging.getLogger(__name__)

AI_AGENTS = ("GPTBot", "ClaudeBot", "anthropic-ai", "CCBot", "PerplexityBot")
_ALL_GATES: list["RobotsGate"] = []


class RobotsGate:
    def __init__(self, http, ua_token: str = "lpoly", policy: str = "wildcard", ttl: float = 24 * 3600):
        if policy not in ("wildcard", "treat_as_ai"):
            raise ValueError(f"http.robots_policy 只能是 wildcard 或 treat_as_ai，收到 {policy!r}")
        self.http = http
        self.ua = ua_token
        self.policy = policy
        self.ttl = ttl
        self._parsers: dict[str, robotparser.RobotFileParser | None] = {}
        self.skipped: Counter = Counter()
        _ALL_GATES.append(self)

    def _fetch(self, base: str) -> robotparser.RobotFileParser | None:
        """返回解析好的 robots.txt；None = 一律允许（没有 robots.txt）。取不到时返回“全部不允许”。"""
        url = base + "/robots.txt"
        rp = robotparser.RobotFileParser()
        r = None
        try:
            r = self.http.get(url, ttl=self.ttl, allow_status=tuple(range(400, 600)))
        except Exception as e:  # noqa: BLE001
            log.info("robots.txt 取不到（%s）：%s", base, e)
        status = getattr(r, "status_code", None)
        if status == 200:
            rp.parse((r.content or b"").decode("utf-8", "replace").splitlines())
            return rp
        if status is not None and 400 <= status < 500 and status != 429:
            return None                       # RFC 9309：robots.txt 不可用（4xx）= 可以访问
        # 网络错误 / 429 / 5xx：用上一次成功取到的那份；没有就当作全部不允许
        stale = None
        try:
            import json
            key = url + "?" + json.dumps({}, sort_keys=True)
            stale = self.http._read_cache(self.http._cache_path(key, "bin"), -1)
        except Exception:  # noqa: BLE001
            stale = None
        if stale is not None:
            log.info("robots.txt 这次取不到（%s，HTTP %s），用上一次的缓存", base, status)
            rp.parse(stale.decode("utf-8", "replace").splitlines())
            return rp
        log.warning("robots.txt 取不到（%s，HTTP %s），也没有缓存：这次不访问这个网站", base, status)
        rp.parse(["User-agent: *", "Disallow: /"])
        return rp

    def allowed(self, url: str) -> bool:
        u = urlparse(url)
        if u.scheme not in ("http", "https") or not u.netloc:
            return True
        base = f"{u.scheme}://{u.netloc}"
        if base not in self._parsers:
            self._parsers[base] = self._fetch(base)
        rp = self._parsers[base]
        if rp is None:
            return True
        ok = rp.can_fetch(self.ua, url)
        if ok and self.policy == "treat_as_ai":
            ok = all(rp.can_fetch(a, url) for a in AI_AGENTS)
        if not ok:
            self.skipped[u.netloc.replace("www.", "")] += 1
        return ok

    def summary(self) -> dict[str, int]:
        return dict(self.skipped.most_common())


def robots_allowed(http, url: str) -> bool:
    """http 上挂了 RobotsGate（Http.robots）就检查；没有（例如测试里的假 http）一律允许。"""
    gate = getattr(http, "robots", None)
    return True if gate is None else gate.allowed(url)


def all_skipped() -> dict[str, int]:
    """本次运行所有 RobotsGate 跳过的次数（运行结束时打印“因 robots.txt 跳过：域名 × 次数”）。"""
    c: Counter = Counter()
    for g in _ALL_GATES:
        c.update(g.skipped)
    return dict(c.most_common())
