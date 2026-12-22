"""调整层①：伤停 → 阵容强度指数 → λ 修正。

Δ_att = Σ_缺阵 π_p · 首发率_p · s_att_p · (1 − r_p)
Δ_def = Σ_缺阵 π_p · 首发率_p · s_def_p · (1 − r_p)
本队 λ:  log λ += −k_att · (Δ_att − 基线Δ_att)
对手 λ:  log λ += +k_def · (Δ_def − 基线Δ_def)
基线 Δ（availability_adjustments 的 base_att / base_def）设计上是评分窗口内的平均缺阵损失，用来扣掉早已计入强度的长期伤员；
但线上（pipeline.price_match）从来没传过，一直是 0；长期伤员只在 LigaInsider 取不到首发率时按已缺阵天数打折（约 10 周降到 0.2）。
是否启用基线放到审核方案 O2 一起评估（F23 第 5 行：文档改成和代码一致）。
数据不全时（不知道质量分或首发率）使用保守默认值，而不是假装知道。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from ..model.ensemble import Adjustment
from ..textutil import best_match, person_key

# 位置先验：防守份额（一套首发合计约 1）与进攻份额（无 xG 数据时使用）
DEF_SHARE_PRIOR = {"GK": 0.25, "DEF": 0.12, "MID": 0.05, "FWD": 0.02}
ATT_SHARE_PRIOR = {"GK": 0.0, "DEF": 0.03, "MID": 0.09, "FWD": 0.22}

_POS_MAP = {
    "g": "GK", "gk": "GK", "goalkeeper": "GK", "torwart": "GK", "tw": "GK",
    "d": "DEF", "def": "DEF", "defender": "DEF", "abwehr": "DEF", "verteidiger": "DEF",
    "m": "MID", "mid": "MID", "midfielder": "MID", "mittelfeld": "MID",
    "f": "FWD", "fw": "FWD", "fwd": "FWD", "forward": "FWD", "attacker": "FWD", "sturm": "FWD", "angriff": "FWD",
}


def norm_position(pos: str | None) -> str:
    p = (pos or "").strip()
    if p.upper() in DEF_SHARE_PRIOR:
        return p.upper()
    return _POS_MAP.get(p.lower(), "MID")


@dataclass
class Player:
    name: str
    team: str
    position: str = "MID"
    quality: float | None = None       # >0；如 0.5+首发率、sqrt(身价)；None 表示未知
    att_share: float | None = None     # 在场时占全队 npxG+xA 的份额；None 用位置先验
    start_rate: float | None = None    # 近期首发比例；None 表示未知

    def __post_init__(self) -> None:
        self.position = norm_position(self.position)
        if self.quality is not None:
            self.quality = max(1e-3, float(self.quality))


@dataclass
class Absence:
    player: str
    team: str
    prob_out: float
    reason: str
    source: str
    asof: pd.Timestamp | None = None
    position: str | None = None
    importance: str | None = None      # key / regular / rotation（来自新闻描述）


# 不知道首发率/质量分时，用新闻描述的重要性代替（初值，待回测校准）
IMPORTANCE_START = {"key": 1.0, "regular": 0.85, "rotation": 0.3}
IMPORTANCE_REPLACEMENT = {"key": 0.5, "regular": 0.65, "rotation": 0.85}
KEY_ATT_BOOST = 1.4


def _informative(squad: list[Player], pos: str) -> bool:
    qs = {round(q.quality, 6) for q in squad if q.position == pos and q.quality is not None}
    return len(qs) > 1


def _shares(p: Player, squad: list[Player]) -> tuple[float, float]:
    s_att = p.att_share if p.att_share is not None else ATT_SHARE_PRIOR[p.position]
    rel = 1.0
    if p.quality is not None and _informative(squad, p.position):
        same = [q.quality for q in squad if q.position == p.position and q.quality is not None]
        rel = min(1.5, max(0.5, p.quality / (sum(same) / len(same))))
    return s_att, DEF_SHARE_PRIOR[p.position] * rel


def replacement_ratio(p: Player, squad: list[Player], absent: set[str], default: float = 0.6) -> float:
    """同位置最佳可用替补的质量 / 该球员质量（≤1）。缺少质量信息时返回 default。"""
    if p.quality is None or not _informative(squad, p.position):
        return default
    pool = [q for q in squad if q.position == p.position and q.name != p.name
            and person_key(q.name) not in absent and q.quality is not None]
    if not pool:
        return 0.5
    backups = [q for q in pool if (q.start_rate or 0) < 0.6] or pool
    best = max(backups, key=lambda q: q.quality)
    ratio = best.quality / p.quality
    if (best.start_rate or 0) >= 0.6:  # 顶上的是另一名主力，会产生连锁空缺
        ratio *= 0.9
    return float(min(1.0, ratio))


def lineup_loss(squad: list[Player], absences: list[Absence], default_start_rate: float = 0.6,
                default_replacement: float = 0.6) -> tuple[float, float, pd.DataFrame]:
    """返回 (Δ_att, Δ_def, 明细)。

    名单为空时，用缺阵名单本身构造「未知球员」（位置默认中场）——效果温和但不为零；
    名单非空而某缺阵球员对不上名单时忽略（多为青训/边缘球员），记录在 detail.attrs['unmatched']。
    """
    squad = list(squad)
    unmatched: list[str] = []
    if not squad:
        # 没有名单时用缺阵记录本身拼一份；同一人的不同写法（「Nilsson」与「Gustaf Nilsson」）合并成全名那一个
        seen: dict[str, Player] = {}
        for a in sorted(absences, key=lambda x: -len(x.player)):
            hit = best_match(a.player, list(seen), key=person_key) if seen else None
            if hit is None:
                seen[a.player] = Player(a.player, a.team, a.position or "MID")
            elif seen[hit].position == "MID" and a.position:
                seen[hit] = Player(hit, a.team, a.position)
        squad = list(seen.values())
    names = [p.name for p in squad]
    by_name = {p.name: p for p in squad}
    absent_prob: dict[str, tuple[float, Absence]] = {}
    extra: dict[str, dict] = {}
    for a in absences:
        hit = best_match(a.player, names, key=person_key)
        if hit is None:
            unmatched.append(a.player)
            continue
        prob = float(min(1.0, max(0.0, a.prob_out)))
        prev = absent_prob.get(hit)
        if prev is None or prob > prev[0]:
            absent_prob[hit] = (prob, a)
        info = extra.setdefault(hit, {"importance": None, "sources": set()})
        info["importance"] = info["importance"] or a.importance
        info["sources"].add(a.source)
    absent_keys = {person_key(n) for n, (pr, _) in absent_prob.items() if pr >= 0.5}
    d_att = d_def = 0.0
    rows = []
    for name, (pr, a) in absent_prob.items():
        p = by_name[name]
        imp = extra[name]["importance"]
        s_att, s_def = _shares(p, squad)
        if imp == "key" and p.att_share is None and p.position in ("FWD", "MID"):
            s_att *= KEY_ATT_BOOST
        r = replacement_ratio(p, squad, absent_keys, IMPORTANCE_REPLACEMENT.get(imp, default_replacement))
        start = p.start_rate if p.start_rate is not None else IMPORTANCE_START.get(imp, default_start_rate)
        w = pr * start
        d_att += w * s_att * (1 - r)
        d_def += w * s_def * (1 - r)
        rows.append({"player": name, "pos": p.position, "prob_out": pr, "start_rate": start, "importance": imp or "",
                     "s_att": round(s_att, 3), "s_def": round(s_def, 3), "replacement": round(r, 3),
                     "reason": a.reason, "source": "+".join(sorted(extra[name]["sources"]))})
    detail = pd.DataFrame(rows)
    detail.attrs["unmatched"] = unmatched
    return d_att, d_def, detail


def availability_adjustments(
    side: str,
    team: str,
    d_att: float,
    d_def: float,
    base_att: float = 0.0,
    base_def: float = 0.0,
    k_att: float = 0.7,
    k_def: float = 0.7,
    cap: float = 0.25,
) -> list[Adjustment]:
    """side 为该队是主('home')还是客('away')。进攻损失压低本队 λ，防守损失抬高对手 λ。"""
    other = "away" if side == "home" else "home"
    lo, hi = math.log(1 - cap), math.log(1 + cap)
    own = min(hi, max(lo, -k_att * (d_att - base_att)))
    opp = min(hi, max(lo, k_def * (d_def - base_def)))
    out = []
    if abs(own) > 1e-6:
        out.append(Adjustment(side, own, "availability", f"{team} 进攻端缺阵（Δatt={d_att:.3f}）"))
    if abs(opp) > 1e-6:
        out.append(Adjustment(other, opp, "availability", f"{team} 防守端缺阵（Δdef={d_def:.3f}）"))
    return out
