"""API-Football（可选，仅历史数据）：免费计划只开放 2022–2024 赛季、每天 100 次。

用途：`estimate-betas` 命令用它的历史伤停名单 + 球员出场数据，估计“缺阵影响”系数 β。
拿不到当前赛季。所有响应永久缓存，并记录当天已用次数（默认最多用 90 次）；
额度用完时停下，第二天再运行会从缓存处继续。
"""
from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

from ..util.http import Http

log = logging.getLogger(__name__)


class BudgetExhausted(RuntimeError):
    pass


class APIFootball:
    def __init__(self, http: Http, api_key: str | None, base: str = "https://v3.football.api-sports.io",
                 daily_budget: int = 90, state_file: str | Path = "data/apifootball_usage.json"):
        self.http = http
        self.key = api_key
        self.base = base.rstrip("/")
        self.budget = daily_budget
        self.state_file = Path(state_file)
        http.set_min_interval("v3.football.api-sports.io", 6.5)   # 免费层每分钟 10 次

    def available(self) -> bool:
        return bool(self.key)

    def used_today(self) -> int:
        if not self.state_file.exists():
            return 0
        return json.loads(self.state_file.read_text()).get(str(date.today()), 0)

    def _bump(self) -> None:
        st = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        k = str(date.today())
        st[k] = st.get(k, 0) + 1
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(st))

    def get_raw(self, path: str, **params) -> dict:
        if not self.key:
            raise RuntimeError("未设置 APIFOOTBALL_KEY")
        url = f"{self.base}/{path.lstrip('/')}"
        cached = self.http._read_cache(self.http._cache_path(url + "?" + json.dumps(params, sort_keys=True), "bin"), -1)
        if cached is not None:
            return json.loads(cached)
        if self.used_today() >= self.budget:
            raise BudgetExhausted(f"API-Football 今日已用 {self.used_today()} 次，达到预算 {self.budget}")
        r = self.http.get(url, params=params, headers={"x-apisports-key": self.key}, ttl=None)
        self._bump()
        data = r.json() if r is not None and r.status_code == 200 else {}
        errs = data.get("errors")
        if errs:
            raise RuntimeError(f"API-Football 错误：{errs}")
        # 只缓存成功的响应
        self.http._cache_path(url + "?" + json.dumps(params, sort_keys=True), "bin").write_bytes(
            json.dumps(data).encode("utf-8"))
        return data

    def get(self, path: str, **params) -> list:
        return self.get_raw(path, **params).get("response", []) or []

    def fixtures(self, league_id: int, season: int) -> list:
        return self.get("fixtures", league=league_id, season=season)

    def injuries(self, league_id: int, season: int) -> list:
        return self.get("injuries", league=league_id, season=season)

    def players_all(self, league_id: int, season: int, max_pages: int = 80) -> list:
        out, page, total = [], 1, 1
        while page <= min(total, max_pages):
            data = self.get_raw("players", league=league_id, season=season, page=page)
            out += data.get("response", []) or []
            total = int((data.get("paging") or {}).get("total") or 1)
            page += 1
        return out

    def status(self) -> dict:
        """账户信息（订阅计划、今日用量）。"""
        r = self.http.get(f"{self.base}/status", headers={"x-apisports-key": self.key or ""}, ttl=None)
        return r.json() if r is not None and r.status_code == 200 else {}
