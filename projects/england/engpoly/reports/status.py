"""运行状态检查（A8）：`engpoly status [--json] [--strict]` 和时段计划 `engpoly sessions-plan`。

只读数据库和文件，不调用任何收费接口。D 段健康只看条数（不看任何检验结果）。
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

UK = ZoneInfo("Europe/London")
FD_MAX_AGE_DAYS = 5          # football-data 当季文件最后一场比赛距今不超过 5 天（审核 P08）
MODEL_MAX_AGE_DAYS = 8       # 模型拟合时点：决策时点每周两次重拟合，超过 8 天说明没跑
LOCK_STUCK_MIN = 60          # 交易锁被一个活着的 engpoly 进程持有超过 60 分钟：扫描可能卡住了
DECISION_HOUR = 16           # 决策时点：英国时间周二 / 周五 16:00


def _item(name: str, value, ok: bool = True, detail: str = "") -> dict:
    return {"项目": name, "值": value, "正常": bool(ok), "说明": detail}


def _ts(v) -> pd.Timestamp | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    try:
        t = pd.Timestamp(v)
    except (TypeError, ValueError):
        return None
    if pd.isna(t):
        return None
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _uk_wall(day: pd.Timestamp, hour: int) -> pd.Timestamp:
    """英国当地某天 hour 点（按当天是否夏令时定位），返回带时区的时间。"""
    return (pd.Timestamp(day.date()) + pd.Timedelta(hours=hour)).tz_localize(UK)


def last_decision_time(now: pd.Timestamp) -> pd.Timestamp:
    """now 之前（含）最近的一个英国时间周二 / 周五 16:00（UTC）。"""
    local = now.tz_convert(UK)
    for back in range(0, 8):
        d = _uk_wall(local - pd.Timedelta(days=back), DECISION_HOUR)
        if d.weekday() in (1, 4) and d <= local:
            return d.tz_convert("UTC")
    raise AssertionError("找不到上一个决策时点")


def next_decision_times(now: pd.Timestamp, n: int = 2) -> list[pd.Timestamp]:
    """now 之后的 n 个决策时点（英国时间周二 / 周五 16:00，换算成 UTC；夏令时自动处理）。"""
    out: list[pd.Timestamp] = []
    local = now.tz_convert(UK)
    for k in range(0, 15):
        d = _uk_wall(local + pd.Timedelta(days=k), DECISION_HOUR)
        if d.weekday() in (1, 4) and d > now:
            out.append(d.tz_convert("UTC"))
        if len(out) >= n:
            break
    return out


# ---------------------------------------------------------------- 各项检查
def _quota(ctx) -> list[dict]:
    from engpoly import runner

    reserve = float(runner._ops(ctx, "odds_reserve", 10))
    q = runner._read_odds_quota(ctx)
    rem = runner._num_or_none(q.get("remaining"))
    snap = ctx.db.query("SELECT league, MAX(snapshot_utc) AS t FROM odds_snapshots GROUP BY league")
    latest = "；".join(f"{r.league} {r.t}" for r in snap.itertuples()) or "（没有快照）"
    return [_item("The Odds API 剩余额度", "未知" if rem is None else int(rem), rem is None or rem > reserve,
                  f"记录于 {q.get('time') or '—'}；保留线 {reserve:g}"),
            _item("最新赔率快照", latest, True, "Pinnacle 只作参考，没有快照不影响预测和影子记录")]


def _football_data(ctx, now: pd.Timestamp) -> list[dict]:
    out = []
    season = str(ctx.cfg.get("current_season"))
    for lg, lc in (ctx.cfg.leagues or {}).items():
        p = ctx.cfg.data_dir / "football_data_uk" / f"{lc['fd_code']}_{season}.csv"
        if not p.exists():
            out.append(_item(f"football-data {lg}", "文件不存在", False, str(p)))
            continue
        try:
            df = pd.read_csv(p, usecols=["Date"], encoding="latin-1")
            last = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce").max()
        except Exception as exc:
            out.append(_item(f"football-data {lg}", "读不出", False, str(exc)[:120]))
            continue
        age = (now.tz_localize(None) - last).days if pd.notna(last) else None
        mtime = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        out.append(_item(f"football-data {lg} 最后比赛日", None if pd.isna(last) else str(last.date()),
                         age is not None and age <= FD_MAX_AGE_DAYS,
                         f"距今 {age} 天（> {FD_MAX_AGE_DAYS} 天要跑 engpoly update）；文件时间 {mtime} UTC"))
    return out


def _models(ctx, now: pd.Timestamp) -> list[dict]:
    out = []
    for lg in (ctx.cfg.leagues or {}):
        p = ctx.cfg.data_dir / "models" / f"{lg}_dc.json"
        if not p.exists():
            out.append(_item(f"模型 {lg}", "没有保存的模型", False, str(p)))
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            out.append(_item(f"模型 {lg}", "读不出", False, str(exc)[:120]))
            continue
        ref = pd.Timestamp(d.get("ref_date")) if d.get("ref_date") else None
        age = (now.tz_localize(None) - ref).days if ref is not None else None
        out.append(_item(f"模型 {lg} 拟合时点", d.get("ref_date"), age is not None and age <= MODEL_MAX_AGE_DAYS,
                         f"训练截止 {d.get('train_cutoff')}；距今 {age} 天（影子记录里的 fit_ref 应等于最近一个决策时点的日期）"))
    return out


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _pid_cmd(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        return ""


def _locks(ctx, now: pd.Timestamp) -> list[dict]:
    """只看锁文件里的进程号是否活着、是不是 engpoly；不去抢锁（抢一下就可能让正在跑的扫描跳过一轮）。"""
    out = []
    for name in ("trade.lock", "news.lock"):
        p = ctx.cfg.data_dir / name
        if not p.exists():
            out.append(_item(f"锁 {name}", "没有锁文件", True))
            continue
        try:
            pid = int(p.read_text(encoding="utf-8").split()[0])
        except (OSError, ValueError, IndexError):
            out.append(_item(f"锁 {name}", "内容读不出", True))
            continue
        age = (now.timestamp() - p.stat().st_mtime) / 60
        alive = _pid_alive(pid)
        cmd = _pid_cmd(pid) if alive else ""
        ours = alive and "engpoly" in cmd
        stuck = ours and name == "trade.lock" and age > LOCK_STUCK_MIN
        out.append(_item(f"锁 {name}", f"进程 {pid}{'（engpoly 在跑）' if ours else '（已退出）' if not alive else ''}",
                         not stuck, f"锁文件写于约 {age:.0f} 分钟前" + ("；可能卡住了" if stuck else "")))
    return out


def _news(ctx, now: pd.Timestamp) -> list[dict]:
    t1 = ctx.db.query("SELECT MAX(created_utc) AS t FROM extractions")["t"].iloc[0]
    t2 = ctx.db.query("SELECT MAX(fetched_utc) AS t FROM news_items")["t"].iloc[0]
    out = [_item("最近一次新闻抽取", t1 or "（没有）", True, f"最近抓取文章 {t2 or '—'}")]
    logs = sorted((ctx.cfg.root / "logs").glob("news_*.log"), key=lambda p: p.stat().st_mtime) \
        if (ctx.cfg.root / "logs").exists() else []
    if logs:
        lp = logs[-1]
        try:
            lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            lines = []
        bad = [ln for ln in lines if " ERROR " in ln or (" WARNING " in ln and "失败" in ln)]
        out.append(_item("最近一次新闻任务日志", lp.name, not bad, f"失败 / 报错 {len(bad)} 条"))
    return out


def _d_health(ctx, now: pd.Timestamp, days: int = 7) -> list[dict]:
    """D 段健康：只数条数。最近 days 天有决策记录的比赛，其中有首发后、收盘记录的场数；
    已开球却缺首发后 / 收盘记录的场数；kickoff_source 不是 fixtures 的记录数；上一个决策批次是否存在。"""
    from engpoly.research.e1 import decision_time

    since = (now - pd.Timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    df = ctx.db.query("SELECT league, kind, match_key, kickoff_utc, kickoff_source, created_utc FROM shadow_records "
                      "WHERE created_utc >= ? OR kickoff_utc >= ?", (since, since))
    out = []
    if df.empty:
        out.append(_item("D 段记录（最近 7 天）", "没有记录", True))
    for lg, g in df.groupby("league"):
        dec = set(g.loc[g["kind"] == "decision", "match_key"])
        post = set(g.loc[g["kind"] == "post_lineup", "match_key"])
        close = set(g.loc[g["kind"] == "close", "match_key"])
        ko = g.groupby("match_key")["kickoff_utc"].first().map(_ts)
        started = {m for m in dec if ko.get(m) is not None and ko[m] < now - pd.Timedelta(minutes=2)}
        miss_post = sorted(started - post)
        miss_close = sorted(started - close)
        out.append(_item(f"D 段 {lg}：有决策记录的比赛", len(dec), True,
                         f"其中有首发后记录 {len(dec & post)} 场、收盘记录 {len(dec & close)} 场（只看条数）"))
        out.append(_item(f"D 段 {lg}：已开球、缺首发后记录", len(miss_post), not miss_post, "、".join(miss_post[:5])))
        out.append(_item(f"D 段 {lg}：已开球、缺收盘记录", len(miss_close), not miss_close, "、".join(miss_close[:5])))
        bad_src = int((g["kickoff_source"].fillna("") != "fixtures").sum())
        out.append(_item(f"D 段 {lg}：kickoff_source 不是 fixtures 的记录", bad_src, bad_src == 0,
                         "这些记录按登记要排除"))
    # 上一个周二 / 周五 16:00 的决策批次
    t = last_decision_time(now)
    lo, hi = (t - pd.Timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ"), (t + pd.Timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    got = ctx.db.query("SELECT COUNT(DISTINCT match_key) AS n FROM shadow_records WHERE kind='decision' "
                       "AND created_utc >= ? AND created_utc <= ?", (lo, hi))["n"].iloc[0]
    expected = 0
    if not got and now >= t + pd.Timedelta(minutes=30):
        fc = ctx.db.query("SELECT DISTINCT match_key, kickoff_utc FROM forecasts WHERE kickoff_utc >= ?",
                          ((t + pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),))
        for k in fc["kickoff_utc"].map(_ts):
            if k is not None and k > t + pd.Timedelta(hours=1) and abs((decision_time(k) - t).total_seconds()) <= 3 * 3600:
                expected += 1
    ok = bool(got) or expected == 0
    out.append(_item("上一个决策批次", f"{t.strftime('%Y-%m-%d %H:%M')} UTC：{int(got)} 场",
                     ok, "" if got else (f"预测表里有 {expected} 场比赛属于这一批，但没有决策记录" if expected
                                         else "没有记录（预测表里也没有属于这一批的比赛，可能本来就没比赛）")))
    return out


def collect_status(ctx, now: pd.Timestamp | None = None) -> dict:
    now = now or pd.Timestamp.now(tz="UTC")
    sections = {"额度": _quota(ctx), "数据": _football_data(ctx, now), "模型": _models(ctx, now),
                "锁": _locks(ctx, now), "新闻": _news(ctx, now), "D 段（只看条数）": _d_health(ctx, now)}
    bad = [f"{sec}：{it['项目']}" for sec, items in sections.items() for it in items if not it["正常"]]
    return {"time_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "ok": not bad, "problems": bad, "sections": sections}


def format_status(st: dict) -> str:
    lines = [f"engpoly 状态 {st['time_utc']}：{'全部正常' if st['ok'] else '有 %d 项异常' % len(st['problems'])}"]
    for sec, items in st["sections"].items():
        lines.append(f"\n[{sec}]")
        for it in items:
            mark = "  " if it["正常"] else "!!"
            lines.append(f"{mark} {it['项目']}：{it['值']}" + (f"（{it['说明']}）" if it["说明"] else ""))
    return "\n".join(lines)


# ---------------------------------------------------------------- 时段计划
def sessions_plan(fixtures: dict[str, pd.DataFrame], now: pd.Timestamp, hours: float = 48.0, lead_min: float = 85.0,
                  tail_min: float = 3.0, merge_gap_min: float = 10.0) -> dict:
    """每场比赛要覆盖的窗口 [开球 − lead_min, 开球 − tail_min]，相邻（间隔 ≤ merge_gap_min）的合并成一个时段。
    fixtures：{联赛: DataFrame(home, away, kickoff_utc)}。输出 UTC 起止、建议的 paper-session --minutes，
    以及接下来两个决策时点（英国时间周二 / 周五 16:00 换算成 UTC）。"""
    rows = []
    for lg, fx in fixtures.items():
        if fx is None or fx.empty:
            continue
        for r in fx.itertuples():
            ko = _ts(r.kickoff_utc)
            if ko is None or not (now - pd.Timedelta(minutes=tail_min) < ko <= now + pd.Timedelta(hours=hours)):
                continue
            rows.append({"league": lg, "home": r.home, "away": r.away, "kickoff": ko,
                         "start": max(ko - pd.Timedelta(minutes=lead_min), now), "end": ko - pd.Timedelta(minutes=tail_min)})
    rows.sort(key=lambda x: (x["start"], x["kickoff"]))
    windows: list[dict] = []
    for r in rows:
        if windows and r["start"] <= windows[-1]["end"] + pd.Timedelta(minutes=merge_gap_min):
            w = windows[-1]
            w["end"] = max(w["end"], r["end"])
            w["matches"].append(r)
        else:
            windows.append({"start": r["start"], "end": r["end"], "matches": [r]})
    out = []
    for w in windows:
        mins = int(math.ceil((w["end"] - w["start"]).total_seconds() / 60))
        lgs = sorted({m["league"] for m in w["matches"]})
        out.append({"start_utc": w["start"].strftime("%Y-%m-%dT%H:%M:%SZ"), "end_utc": w["end"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "minutes": mins, "leagues": lgs,
                    "command": f"engpoly paper-session --minutes {mins} --leagues {','.join(lgs)}",
                    "matches": [{"league": m["league"], "home": m["home"], "away": m["away"],
                                 "kickoff_utc": m["kickoff"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                                 "kickoff_uk": m["kickoff"].tz_convert(UK).strftime("%Y-%m-%d %H:%M")} for m in w["matches"]]})
    return {"now_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "hours": hours, "lead_min": lead_min, "tail_min": tail_min,
            "sessions": out,
            "decisions_utc": [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in next_decision_times(now, 2)]}


def format_plan(plan: dict) -> str:
    lines = [f"时段计划（{plan['now_utc']} 起 {plan['hours']:g} 小时；每场覆盖开球前 {plan['lead_min']:g} 到 "
             f"{plan['tail_min']:g} 分钟，UTC）"]
    for s in plan["sessions"]:
        lines.append(f"- {s['start_utc']} → {s['end_utc']}（{s['minutes']} 分钟）：{s['command']}")
        for m in s["matches"]:
            lines.append(f"    {m['league']} {m['home']} vs {m['away']}  开球 {m['kickoff_utc']}（英国 {m['kickoff_uk']}）")
    if not plan["sessions"]:
        lines.append("（这段时间没有比赛）")
    lines.append("下一个决策时点（engpoly shadow decision，UTC）：" + "、".join(plan["decisions_utc"]))
    return "\n".join(lines)
