"""把逐条新闻事实聚合为：每名球员的缺阵概率，以及球队级事件的 log λ 修正。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from ..storage import Store
from ..util.text import norm, ratio


def _same_player(a: str, b: str) -> bool:
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    ta, tb = set(na.split()), set(nb.split())
    if ta <= tb or tb <= ta:       # “Vinícius” 与 “Vinícius Júnior”
        return True
    return ratio(na, nb) >= 0.85


def _age_hours(iso: str, as_of: datetime) -> float:
    try:
        t = datetime.fromisoformat(iso)
    except (TypeError, ValueError):
        return 48.0
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return max(0.0, (as_of - t).total_seconds() / 3600)


def is_blocked(domain: str | None, blocked: list[str] | None) -> bool:
    """文章域名是不是在 news.blocked_domains 里（子域名也算）。"""
    d = (domain or "").lower().replace("www.", "")
    return bool(d) and any(d == b.lower() or d.endswith("." + b.lower()) for b in (blocked or []))


def player_availability(store: Store, team: str, as_of: datetime, status_p: dict[str, float],
                        hours: int = 96, half_life_h: float = 24.0, include_unverified: bool = False,
                        raw: bool = False, blocked_domains: list[str] | None = None) -> list[dict]:
    """raw=True：不合并，逐条返回 {player, p, status, source, weight, age_h, evidence, role}，
    由调用方和其他来源（结构化伤停名单、停赛公告）一起加权。weight = 来源等级 × 可信度。
    blocked_domains：来自这些域名的文章的事实不用（P1-8；已入库的不删，在这里排除）。"""
    since = (as_of - timedelta(hours=hours)).isoformat()
    rows = store.query(
        "SELECT f.*, a.domain AS art_domain FROM facts f LEFT JOIN articles a ON a.id = f.article_id "
        "WHERE f.team=? AND f.published>=? AND f.published<=? ORDER BY f.published",
        (team, since, as_of.isoformat()))
    if blocked_domains:
        rows = [r for r in rows if not is_blocked(r.get("art_domain"), blocked_domains)]
    if not include_unverified:
        rows = [r for r in rows if r["verified"]]
    if raw:
        return [{"player": r["player"], "p": float(status_p.get(r["status"], 0.3)), "status": r["status"],
                 "source": "news", "weight": (r["tier"] or 0.5) * (r["confidence"] or 0.5),
                 "age_h": _age_hours(r["published"], as_of), "evidence": r["evidence"] or "",
                 "role": r["role"] if r["role"] and r["role"] != "unknown" else None}
                for r in rows]
    groups: list[list[dict]] = []
    for r in rows:
        for g in groups:
            if _same_player(g[0]["player"], r["player"]):
                g.append(r)
                break
        else:
            groups.append([r])
    out = []
    for g in groups:
        num = den = 0.0
        for r in g:
            w = (r["tier"] or 0.5) * (r["confidence"] or 0.5) * 0.5 ** (_age_hours(r["published"], as_of) / half_life_h)
            num += w * status_p.get(r["status"], 0.3)
            den += w
        roles = [r["role"] for r in g if r["role"] and r["role"] != "unknown"]
        latest = g[-1]
        name = max((r["player"] for r in g), key=len)
        out.append({"player": name, "p_out": num / den if den else 0.0, "status": latest["status"],
                    "role": max(set(roles), key=roles.count) if roles else "unknown", "n_reports": len(g),
                    "evidence": latest["evidence"], "source": "news"})
    return out


def team_event_effect(store: Store, team: str, as_of: datetime, effects: dict[str, float],
                      hours: int = 96, cap: float = 0.03, blocked_domains: list[str] | None = None) -> tuple[float, list[dict]]:
    """同类事件只取影响最大的一条（避免多篇报道重复计数），再求和并截断到 ±cap。"""
    since = (as_of - timedelta(hours=hours)).isoformat()
    rows = store.query("SELECT t.*, a.domain AS art_domain FROM team_events t LEFT JOIN articles a ON a.id = t.article_id "
                       "WHERE t.team=? AND t.verified=1 AND t.published>=? AND t.published<=?",
                       (team, since, as_of.isoformat()))
    if blocked_domains:
        rows = [r for r in rows if not is_blocked(r.get("art_domain"), blocked_domains)]
    best: dict[str, dict] = {}
    for r in rows:
        sign = {"positive": 1, "negative": -1}.get(r["direction"], 0)
        val = sign * effects.get(r["magnitude"], 0.01) * (r["confidence"] or 0.5) * (r["tier"] or 0.5)
        if r["type"] not in best or abs(val) > abs(best[r["type"]]["effect"]):
            best[r["type"]] = {**r, "effect": val}
    total = sum(v["effect"] for v in best.values())
    total = max(-cap, min(cap, total))
    return total, list(best.values())
