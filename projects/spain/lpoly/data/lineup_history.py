"""历史首发名单（ESPN 公开接口，无 key）：每场每名球员的首发/替补、上场分钟、进球、射门、射正。

只保存解析后的字段（每场约 40 行），原始 JSON 不缓存（每场 150–400 KB）。
已经抓过的比赛记在 data/lineups.pkl，重复运行只补新完赛的比赛；中途中断也不会丢已抓的部分。
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from ..teams import TeamRegistry
from ..util.http import HttpError
from ..util.io import atomic_to_pickle
from .espn import ESPN, _minute

log = logging.getLogger(__name__)

LEAGUES = {"SP1": "esp.1", "SP2": "esp.2"}
MATCH_MINUTES = 90.0


def _months(start: date, end: date) -> list[tuple[int, int]]:
    out, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def parse_summary(s: dict, event_id: str, div: str, reg: TeamRegistry) -> list[dict]:
    """ESPN summary → 每名进入大名单的球员一行。minutes 按 90 分钟计（不含补时），红牌下场按红牌时间截断。"""
    rows = []
    for block in s.get("rosters") or []:
        side = block.get("homeAway")
        team = reg.canon_or_raw((block.get("team") or {}).get("displayName", ""), quiet=True)
        for p in block.get("roster") or []:
            ath = p.get("athlete") or {}
            st = {x.get("name"): x.get("value") for x in (p.get("stats") or []) if isinstance(x, dict)}
            starter, s_in, s_out = bool(p.get("starter")), bool(p.get("subbedIn")), bool(p.get("subbedOut"))
            sub_mins, red = [], None
            for pl in p.get("plays") or []:
                m = _minute((pl.get("clock") or {}).get("displayValue"))
                if pl.get("substitution") and m is not None:
                    sub_mins.append(m)
                if pl.get("redCard") and m is not None and red is None:
                    red = m
            sub_mins.sort()
            on = 0.0 if starter else (sub_mins[0] if s_in and sub_mins else (70.0 if s_in else None))
            if on is None:
                minutes, off = 0.0, None
            else:
                off = MATCH_MINUTES
                if s_out:
                    later = [m for m in sub_mins if m >= on and not (not starter and m == on)]
                    off = later[0] if later else (on + 25.0 if not starter else 70.0)
                if red is not None:
                    off = min(off, red)
                minutes = max(0.0, min(MATCH_MINUTES, off) - min(on, MATCH_MINUTES))
            rows.append({
                "event_id": str(event_id), "div": div, "team": team, "side": side,
                "player_id": str(ath.get("id") or ""), "player": ath.get("displayName"),
                "position": (p.get("position") or {}).get("abbreviation"),
                "starter": starter, "subbed_in": s_in, "subbed_out": s_out,
                "on": on, "off": None if on is None else off, "minutes": round(minutes, 1),
                "red": red is not None,
                "goals": st.get("totalGoals"), "assists": st.get("goalAssists"),
                "shots": st.get("totalShots"), "sot": st.get("shotsOnTarget"),
                "formation_place": p.get("formationPlace"),
            })
    return rows


def list_events(espn: ESPN, divs: list[str], start: date, end: date) -> pd.DataFrame:
    """完赛比赛列表（按月查 ESPN scoreboard，不缓存原始 JSON）。"""
    frames = []
    for div in divs:
        lg = LEAGUES[div]
        for y, m in _months(start, end):
            first = date(y, m, 1)
            last = (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1))
            try:
                ev = espn.events_df(lg, max(first, start), min(last, end), ttl=None)
            except HttpError as e:
                log.warning("ESPN %s %d-%02d 赛程获取失败：%s", lg, y, m, e)
                continue
            if not ev.empty:
                frames.append(ev.assign(div=div))
    if not frames:
        return pd.DataFrame()
    ev = pd.concat(frames, ignore_index=True).drop_duplicates("event_id")
    return ev[ev["completed"]].reset_index(drop=True)


def crawl(espn: ESPN, reg: TeamRegistry, path: str | Path, divs=("SP1", "SP2"),
          start: date = date(2019, 7, 1), end: date | None = None, workers: int = 4,
          min_interval: float = 0.1, checkpoint: int = 300) -> pd.DataFrame:
    """抓 start..end 之间所有完赛比赛的阵容，和 path 里已有的合并后保存。返回全部阵容行。"""
    path = Path(path)
    end = end or date.today()
    old = pd.read_pickle(path) if path.exists() else pd.DataFrame()
    done = set(old["event_id"]) if not old.empty else set()
    ev_path = path.with_name(path.stem + "_events.pkl")
    events = list_events(espn, list(divs), start, end)
    if ev_path.exists():
        events = pd.concat([pd.read_pickle(ev_path), events], ignore_index=True).drop_duplicates("event_id", keep="last")
    atomic_to_pickle(events, ev_path)
    todo = events[~events["event_id"].isin(done)]
    log.info("ESPN 完赛 %d 场，已有阵容 %d 场，待抓 %d 场", len(events), len(done), len(todo))
    espn.http.set_min_interval("site.api.espn.com", min_interval)
    url = f"{espn.base}/%s/summary"
    rows, failed, t0, n_ok = [], [], time.time(), 0

    def one(r):
        s = espn.http.get_json(url % LEAGUES[r["div"]], params={"event": r["event_id"]}, ttl=None)
        return parse_summary(s, r["event_id"], r["div"], reg)

    def save(extra):
        nonlocal old
        if extra:
            old = pd.concat([old, pd.DataFrame(extra)], ignore_index=True)
            atomic_to_pickle(old, path)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, r): r for r in todo.to_dict("records")}
        for i, f in enumerate(as_completed(futs), 1):
            r = futs[f]
            try:
                got = f.result()
                if got:
                    rows += got
                    n_ok += 1
                else:
                    failed.append(r["event_id"])
            except Exception as e:  # noqa: BLE001 - 单场失败不影响其他
                failed.append(r["event_id"])
                log.debug("ESPN summary %s 失败：%s", r["event_id"], e)
            if i % checkpoint == 0:
                save(rows)
                rows = []
                log.info("阵容进度 %d/%d，%.0f 秒，失败 %d", i, len(todo), time.time() - t0, len(failed))
    save(rows)
    if failed:
        log.warning("%d 场阵容没取到（下次运行会重试）", len(failed))
    log.info("阵容：本次新增 %d 场，共 %d 场", n_ok, old["event_id"].nunique() if not old.empty else 0)
    return old
