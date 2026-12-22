"""伤停名单 + 新闻（LLM 抽取）+ 官方首发 → 每名球员的首发概率 → 阵容强度 → 每场比赛的 Δlog λ、Δlog μ。

- 只用来调整“自己的模型”：博彩赔率已经包含公开的伤停信息，融合时市场那部分不再重复加。
- 每名球员的先验首发概率 = 本赛季首发占比；伤停名单和新闻在 log-odds 上叠加（news/fusion.py），
  停赛和官方首发直接锁定。调整量只反映“相对平时阵容的偏离”，所以不会和基础评分重复计算。
- β、替补折算率等系数只是起点：要等积累了伤停日志（cli news 每次运行都会存）再用回测重估。
- 换帅、场外动荡、战意这类球队层面的新闻只记录、不进模型（系数默认 0，回测证明有用再打开）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pandas as pd

from ..data.teams import TeamMapper
from ..model.adjustments import PlayerAvail, availability_dlog, strength_index
from ..news.entity import club_key, normalize, resolve
from ..news.fusion import AvailabilityTracker
from ..news.rss import dedupe, fetch_feed, google_news_rss_url, is_candidate, team_query
from ..news.schema import Certainty, EventType, Status

# 来源分级只是初始值，之后可用 AvailabilityTracker.record_outcome 按实际首发更新
SOURCE_TIERS = {
    "api-football": "tier1",
    "gazzetta": "tier1", "corriere dello sport": "tier1", "sky sport": "tier1", "tuttosport": "tier1", "ansa": "tier1",
    "rai sport": "tier1", "dazn": "tier1", "football italia": "tier2", "calciomercato": "aggregator",
    "tuttomercatoweb": "aggregator", "fantacalcio": "tier2", "sosfanta": "tier2",
}

_DEFAULT_STATUS = {
    EventType.injury: Status.out, EventType.illness: Status.out, EventType.suspension: Status.out,
    EventType.not_in_squad: Status.out, EventType.doubtful: Status.doubtful, EventType.return_: Status.available,
    EventType.probable_lineup: Status.probable_starter, EventType.confirmed_lineup: Status.probable_starter,
    EventType.rotation_hint: Status.bench,
}
TEAM_LEVEL = {EventType.coach_change, EventType.off_field, EventType.motivation}
_NO_NAME = {"", "unknown", "nan", "none", "null", "n a", "sconosciuto"}
_OFFICIAL = re.compile(r"ufficial|official|comunicato", re.I)


def _squad_lookup(squads: dict[str, list[str]], mapper: TeamMapper):
    """返回函数 f(球员名, 新闻给的球队) → 名单里实际所属球队；名单覆盖了该队却找不到人 → False；无法判断 → None。"""
    if not squads:
        return None
    named = {}
    for raw_team, players in squads.items():
        team = mapper.map(raw_team) or raw_team
        named[team] = {p: p for p in players}

    def lookup(player: str, claimed: str | None):
        hits = [t for t, cand in named.items() if resolve(player, cand) is not None]
        if len(hits) == 1:
            return hits[0]
        if claimed in hits:
            return claimed
        if not hits and claimed in named:
            return False
        return None

    return lookup


def _mentions(match_text: str, opponent: str, mapper: TeamMapper) -> bool:
    """match 字段（如 'Juve Stabia-Benevento'）里是否出现了本场对手。"""
    parts = [p for p in re.split(r"\s*[-–—]\s*|\s+vs\.?\s+|\s*:\s*", match_text) if p.strip()]
    return opponent in {mapper.map(p) for p in parts} or club_key(opponent) in club_key(match_text)


def source_tier(source: str) -> str:
    low = (source or "").lower()
    return next((tier for key, tier in SOURCE_TIERS.items() if key in low), "unknown")


def team_aliases(name: str) -> list[str]:
    """检索新闻用的球队名：原名 + 去掉 AC/FC/Calcio 等前后缀后的简称。"""
    short = club_key(name).title()
    return list(dict.fromkeys([name, short]))


@dataclass
class AvailabilityInputs:
    rosters: dict[str, pd.DataFrame]                         # 球队名 → player_values() 的结果
    injuries: pd.DataFrame | None = None                     # parse_injuries() 的结果
    news: list[dict] = field(default_factory=list)          # collect_news() 的结果
    lineups: dict[str, set[str]] = field(default_factory=dict)  # 球队名 → 官方首发 player_id 集合
    teams: list[str] = field(default_factory=list)              # 本次赛程里的全部球队（没有球员数据时用来对齐新闻里的队名）
    opponents: dict[str, str] = field(default_factory=dict)     # 球队 → 本场对手，用来剔除针对别的比赛的旧消息
    squads: dict[str, list[str]] = field(default_factory=dict)  # 球队 → 一线队名单（football-data.org，意甲），核对球员归属


def build_tracker(inp: AvailabilityInputs, now: datetime | None = None) -> tuple[AvailabilityTracker, list[dict]]:
    """返回 (tracker, 证据日志)。证据日志每条一行，存下来以后回测新闻层。"""
    now = now or datetime.now(timezone.utc)
    tr, log = AvailabilityTracker(), []
    names: dict[str, dict[str, str]] = {}
    for team, roster in inp.rosters.items():
        names[team] = {}
        for r in roster.itertuples():
            pid = str(r.player_id)
            tr.set_prior(pid, team, min(max(float(r.start_share), 0.02), 0.97))
            names[team][str(r.player)] = pid
    mapper = TeamMapper(set(inp.rosters) | set(inp.teams))
    squad_of = _squad_lookup(inp.squads, mapper)

    if inp.injuries is not None and not inp.injuries.empty:
        tr.register_source("api-football", "tier1")
        for r in inp.injuries.itertuples():
            team, pid = mapper.map(str(r.team)), str(r.player_id)
            if team is None or pid not in tr.players:
                continue  # 本赛季没出场过的球员不影响阵容强度
            if r.suspended:
                tr.lock(pid, 0.0)
                status = Status.out
            else:
                # 'Missing Fixture' 基本等于俱乐部公布的缺阵；'Questionable' 只是存疑
                doubtful = "question" in str(r.type).lower()
                status = Status.doubtful if doubtful else Status.out
                tr.add_evidence(pid, status, Certainty.reported if doubtful else Certainty.official, "api-football", now)
            log.append({"team": team, "player": r.player, "status": status.value, "certainty": "official",
                        "source": "api-football", "detail": f"{r.type}: {r.reason}", "in_model": True})

    for item in inp.news:
        art, res = item["article"], item["result"]
        src = art.get("source") or item.get("provider") or "unknown"
        if src not in tr.source_tier:
            tr.register_source(src, source_tier(src))
        ts = art.get("published_at") or now
        official_text = bool(_OFFICIAL.search(f"{art.get('title', '')} {art.get('source', '')}"))
        for ev in res.events:
            team = mapper.map(ev.team) if (ev.team or "").strip() else item.get("team")
            if team is None:
                continue  # 新闻里提到的是本次赛程以外的球队
            if ev.match and team in inp.opponents and not _mentions(ev.match, inp.opponents[team], mapper):
                continue  # 说的是别的比赛（多半是上一轮的赛后或首发），不是这一场
            if ev.player is not None and normalize(ev.player) in _NO_NAME:
                ev = ev.model_copy(update={"player": None})
            if ev.player and squad_of and ev.event_type not in TEAM_LEVEL:
                owner = squad_of(ev.player, team)
                if owner is False:
                    continue  # 这支球队有名单，但名单里找不到这个“球员”（多半是抽取错误，如把位置当人名）
                if owner is not None and owner != team:
                    if owner not in inp.opponents and owner not in inp.rosters:
                        continue  # 球员属于本次赛程以外的球队
                    team = owner  # 小 LLM 常把对手的球员记到文章主角球队名下
            if ev.certainty == Certainty.official and not official_text:
                ev = ev.model_copy(update={"certainty": Certainty.reported})  # 小 LLM 常把普通报道标成官方
            if ev.event_type in TEAM_LEVEL or not ev.player:
                log.append({"team": team, "player": None, "status": ev.event_type.value, "certainty": ev.certainty.value,
                            "source": src, "detail": f"强度 {ev.intensity:+d}：{ev.evidence}", "in_model": False, "url": art.get("url")})
                continue
            pid = resolve(ev.player, names.get(team, {})) if team else None
            status = ev.status if ev.status != Status.unknown else _DEFAULT_STATUS.get(ev.event_type, Status.unknown)
            if status == Status.unknown:
                continue
            if pid is not None:  # 没有球员数据时只记录，不进阵容强度
                if ev.event_type == EventType.suspension and ev.certainty == Certainty.official:
                    tr.lock(pid, 0.0)
                else:
                    tr.add_evidence(pid, status, ev.certainty, src, min(ts, now))
            log.append({"team": team, "player": ev.player, "status": status.value, "certainty": ev.certainty.value,
                        "source": src, "detail": ev.evidence, "in_model": pid is not None, "url": art.get("url")})

    for team, starters in inp.lineups.items():
        if team in inp.rosters:
            tr.apply_official_lineup(team, {str(s) for s in starters})
            log.append({"team": team, "player": None, "status": "official_lineup", "source": "api-football", "detail": f"{len(starters)} 人"})
    return tr, log


def team_change(roster: pd.DataFrame | None, tr: AvailabilityTracker, now: datetime, replacement_ratio: float = 0.6,
                beta_att: float = 1.0, beta_def: float = 0.8) -> tuple[float, float, list[str]]:
    """(本队进球 Δlog, 对手进球 Δlog, 明显缺阵的球员说明)"""
    if roster is None or roster.empty:
        return 0.0, 0.0, ["无球员数据"]
    cur, ref, notes = [], [], []
    for r in roster.itertuples():
        st = tr.players[str(r.player_id)]
        p = tr.p_start(str(r.player_id), now)
        cur.append(PlayerAvail(str(r.player), r.position, float(r.att_value), float(r.def_value), p))
        ref.append(PlayerAvail(str(r.player), r.position, float(r.att_value), float(r.def_value), st.prior))
        if st.prior >= 0.25 and p <= st.prior - 0.15:
            notes.append(f"{r.player}({r.position}) {st.prior:.0%}→{p:.0%}")
    ref_att, ref_def = strength_index(ref, "att", replacement_ratio), strength_index(ref, "def", replacement_ratio)
    if ref_att <= 0 or ref_def <= 0:
        return 0.0, 0.0, notes
    d_own, d_opp = availability_dlog(cur, ref_att, ref_def, beta_att, beta_def, replacement_ratio)
    return d_own, d_opp, notes


def match_adjustments(fixtures: pd.DataFrame, rosters: dict[str, pd.DataFrame], tr: AvailabilityTracker,
                      now: datetime | None = None, **kw) -> pd.DataFrame:
    now = now or datetime.now(timezone.utc)
    rows = []
    for fx in fixtures.itertuples():
        h_own, h_opp, h_notes = team_change(rosters.get(fx.home), tr, now, **kw)
        a_own, a_opp, a_notes = team_change(rosters.get(fx.away), tr, now, **kw)
        rows.append({
            "fixture_id": fx.fixture_id, "league": getattr(fx, "league", None), "kickoff": fx.kickoff,
            "home": fx.home, "away": fx.away, "referee": getattr(fx, "referee", None),
            "dlog_home": h_own + a_opp, "dlog_away": a_own + h_opp,
            "home_absent": "; ".join(h_notes), "away_absent": "; ".join(a_notes),
        })
    return pd.DataFrame(rows)


def collect_news(teams: dict[str, list[str]], router, now: datetime | None = None, hours: float = 48.0,
                 per_team: int = 8, fetch=fetch_feed) -> list[dict]:
    """每队用 Google News RSS 检索最近 hours 小时的意大利语新闻，关键词预过滤、去重，最新的 per_team 条交给 LLM 抽取。"""
    now = now or datetime.now(timezone.utc)
    out = []
    for team, aliases in teams.items():
        try:
            items = fetch(google_news_rss_url(team_query(aliases)), "google-news")
        except Exception:  # noqa: BLE001 —— 一个队取不到不影响其他队
            continue
        items = [it for it in items if it.get("published_at") and now - it["published_at"] <= timedelta(hours=hours)]
        items = [it for it in items if is_candidate(it, {team: aliases})[0]]
        for it in dedupe(items)[-per_team:]:
            res, provider = router.extract(it)
            if res is not None and res.relevant and res.events:
                out.append({"team": team, "article": it, "result": res, "provider": provider})
    return out


def news_digest(fixtures: pd.DataFrame, evidence: list[dict]) -> str:
    """按比赛列出 LLM 从新闻里读到的伤停 / 首发 / 球队消息（每条带来源和原文引用）。"""
    ev = pd.DataFrame(evidence)
    lines = []
    for fx in fixtures.sort_values("kickoff").itertuples():
        lines.append(f"{fx.kickoff:%m-%d %H:%M} UTC  {fx.home} vs {fx.away}")
        for team in (fx.home, fx.away):
            rows = ev[ev["team"] == team] if not ev.empty else ev
            if rows.empty:
                lines.append(f"    {team}：没有读到相关消息")
                continue
            for r in rows.drop_duplicates(["player", "status", "detail"]).itertuples():
                who = r.player if isinstance(r.player, str) and r.player else "（球队）"
                lines.append(f"    {team}｜{who}｜{r.status}（{getattr(r, 'certainty', '')}，{r.source}）：{r.detail}")
    return "\n".join(lines)


__all__ = ["news_digest", "AvailabilityInputs", "build_tracker", "team_change", "match_adjustments", "collect_news", "team_aliases", "source_tier"]
