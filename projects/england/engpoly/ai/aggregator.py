"""把同一支球队的多条抽取结果合并成本场的出场概率与球队事件调整。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from engpoly.ai.schemas import Extraction
from engpoly.model.availability import combine_probabilities


@dataclass
class SourcedExtraction:
    extraction: Extraction
    published_utc: pd.Timestamp
    source: str = ""


@dataclass
class PlayerNews:
    name: str
    prob: float
    importance: str
    position: str
    out_duration: str
    returning: bool
    latest_utc: pd.Timestamp
    n_sources: int
    evidence: str


@dataclass
class TeamNews:
    team: str
    players: dict[str, PlayerNews] = field(default_factory=dict)
    att_log: float = 0.0          # 球队事件对本队进攻的 log 调整（全部信息）
    opp_att_log: float = 0.0      # 对对手进攻的 log 调整
    fresh_att_log: float = 0.0    # 其中晚于赔率快照的部分
    fresh_opp_att_log: float = 0.0
    uncertain: bool = False
    notes: list[str] = field(default_factory=list)


def aggregate_team_news(
    team: str,
    items: list[SourcedExtraction],
    cfg: dict,
    kickoff_utc: pd.Timestamp,
    snapshot_utc: pd.Timestamp | None = None,
) -> TeamNews:
    """cfg = config.yaml 的 news 段。"""
    sw = cfg.get("source_weights", {})
    rumor_f = float(cfg.get("rumor_factor", 0.5))
    effects = cfg.get("event_effects", {})
    mag_scale = cfg.get("magnitude_scale", {"small": 0.5, "medium": 1.0, "large": 1.5})
    out = TeamNews(team=team)
    if not items:
        return out
    latest = max(i.published_utc for i in items)

    # ---- 球员 ----
    by_player: dict[str, list[tuple]] = {}
    for it in items:
        ex = it.extraction
        w_src = float(sw.get(ex.source_reliability, 0.5)) * (rumor_f if ex.is_rumor else 1.0)
        for pu in ex.player_updates:
            age_h = (latest - it.published_utc).total_seconds() / 3600.0
            by_player.setdefault(pu.player_name, []).append((pu, w_src * pu.confidence, age_h, it.published_utc))
    for name, rows in by_player.items():
        prob = combine_probabilities([(pu.prob(), w, age) for pu, w, age, _ in rows])
        newest = max(rows, key=lambda r: r[3])
        pu0 = newest[0]
        # 角色等级取各条里“最重要”的一个（文章常常只有一处提到 key player）
        rank = {"key": 4, "regular": 3, "rotation": 2, "fringe": 1, "unknown": 0}
        imp = max((r[0].importance for r in rows), key=lambda v: rank.get(v, 0))
        pos = next((r[0].position for r in rows if r[0].position != "UNK"), "UNK")
        out.players[name] = PlayerNews(
            name=name, prob=prob, importance=imp, position=pos, out_duration=pu0.out_duration,
            returning=any(r[0].status == "returning" for r in rows), latest_utc=newest[3],
            n_sources=len(rows), evidence=pu0.evidence[:160])

    # ---- 球队事件：同类事件取影响最大的一条，不同类相加 ----
    best: dict[str, tuple[float, float, bool, bool, str]] = {}
    for it in items:
        ex = it.extraction
        w_src = float(sw.get(ex.source_reliability, 0.5)) * (rumor_f if ex.is_rumor else 1.0)
        fresh = snapshot_utc is not None and it.published_utc > snapshot_utc
        for ev in ex.team_events:
            eff = effects.get(ev.type, effects.get("other", {}))
            if ev.type == "motivation" and kickoff_utc.month not in (4, 5):
                continue  # 动力因素只在赛季末段使用
            scale = float(mag_scale.get(ev.magnitude, 1.0)) * ev.confidence * w_src
            sign = 1.0
            if ev.type in ("motivation", "other"):
                sign = {"positive": 1.0, "negative": -1.0}.get(ev.direction, 0.0)
            a = sign * float(eff.get("attack", 0.0)) * scale
            o = sign * float(eff.get("opp_attack", 0.0)) * scale
            unc = bool(eff.get("uncertain", False)) and scale >= 0.4
            key = ev.type
            if key not in best or abs(a) + abs(o) > abs(best[key][0]) + abs(best[key][1]):
                best[key] = (a, o, unc, fresh, ev.evidence[:160])
    for typ, (a, o, unc, fresh, evid) in best.items():
        la, lo = math.log1p(a), math.log1p(o)
        out.att_log += la
        out.opp_att_log += lo
        if fresh:
            out.fresh_att_log += la
            out.fresh_opp_att_log += lo
        out.uncertain = out.uncertain or unc
        if abs(a) + abs(o) > 1e-6 or unc:
            out.notes.append(f"{typ}: 本队 {a:+.1%} / 对手 {o:+.1%}{'（不确定）' if unc else ''} — {evid}")
    return out
