"""伤病 / 停赛 / 首发 → 两队 λ 的乘数。

核心思想：调整量取决于“本场预计出场份额”与“评分窗口里的基准出场份额”之差，
长期伤员已经体现在球队评分里，不会被重复扣分；主力伤愈回归会加回来。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

POSITIONS = ("GK", "DEF", "MID", "FWD")


@dataclass
class PlayerAvail:
    name: str
    team: str
    position: str = "UNK"              # GK / DEF / MID / FWD / UNK
    xgi90: float | None = None         # 每 90 分钟 xG + xA
    minutes_share: float = 0.0         # 本赛季上场分钟 / (球队场次 × 90)
    recent_share: float | None = None  # 最近 6 场上场分钟占比
    play_prob: float = 1.0             # 本场出场概率
    returning: bool = False            # 伤愈复出
    importance: str | None = None      # AI 给的角色：key / regular / rotation / fringe / unknown
    out_duration: str | None = None    # AI：new / recent / long_term / unknown
    source: str = ""
    note: str = ""
    info_utc: "object | None" = None   # 改变出场概率的最新消息时间（判断是否晚于赔率快照）

    def s_base(self, recent_weight: float = 0.3) -> float:
        if self.recent_share is None:
            return self.minutes_share
        return (1 - recent_weight) * self.minutes_share + recent_weight * self.recent_share

    def share_when_fit(self) -> float:
        floor = {"key": 0.9, "regular": 0.75, "rotation": 0.4, "fringe": 0.1}.get(self.importance or "", 0.0)
        return float(min(1.0, max(self.minutes_share, self.recent_share or 0.0, floor)))

    def s_now(self, returning_efficiency: float = 0.8) -> float:
        eff = returning_efficiency if self.returning else 1.0
        return float(np.clip(self.play_prob, 0, 1)) * self.share_when_fit() * eff


@dataclass
class AdjustmentItem:
    team: str
    player: str
    kind: str          # attack / defence / role
    delta_log: float   # 作用在哪个 λ 由 target 决定
    target: str        # own（本队进攻）/ opp（对手进攻）
    detail: str
    fresh: bool = False  # 消息晚于赔率快照


@dataclass
class LineupAdjustment:
    team: str
    own_attack_log: float = 0.0
    opp_attack_log: float = 0.0
    fresh_own_log: float = 0.0
    fresh_opp_log: float = 0.0
    items: list[AdjustmentItem] = field(default_factory=list)

    def add(self, item: AdjustmentItem) -> None:
        self.items.append(item)
        if item.target == "own":
            self.own_attack_log += item.delta_log
            if item.fresh:
                self.fresh_own_log += item.delta_log
        else:
            self.opp_attack_log += item.delta_log
            if item.fresh:
                self.fresh_opp_log += item.delta_log

    @property
    def own_mult(self) -> float:
        return math.exp(self.own_attack_log)

    @property
    def opp_mult(self) -> float:
        return math.exp(self.opp_attack_log)


def team_lineup_adjustment(
    team: str,
    players: Iterable[PlayerAvail],
    team_xgi_per_match: float | None,
    cfg: dict,
    snapshot_utc=None,
) -> LineupAdjustment:
    """cfg = config.yaml 的 availability 段；snapshot_utc 用来区分“晚于赔率快照”的新消息。"""
    repl = cfg.get("replacement_ratio", {})
    dimp = cfg.get("defence_impact", {})
    ret_eff = float(cfg.get("returning_efficiency", 0.8))
    rw = float(cfg.get("base_recent_weight", 0.3))
    own_cap = cfg.get("own_attack_cap", [-0.25, 0.15])
    opp_cap = cfg.get("opp_attack_cap", [-0.10, 0.25])
    roles = cfg.get("role_defaults", {})
    dur_w = cfg.get("duration_weight", {"new": 1.0, "recent": 1.0, "long_term": 0.6, "unknown": 1.0})
    # 出场概率不低于这个值（新闻说“可能 / 预计出场”、FPL 75%、确认首发）就当作正常可用：
    # 基准出场份额里已经包含了平时的轮换和小伤，再按 0.8 之类的概率扣分会系统性压低进攻。
    avail_floor = float(cfg.get("available_prob_floor", 0.7))

    out = LineupAdjustment(team=team)
    for p in players:
        if float(p.play_prob) >= avail_floor and not p.returning:
            continue
        fresh = bool(snapshot_utc is not None and p.info_utc is not None and p.info_utc > snapshot_utc)
        if p.xgi90 is not None and team_xgi_per_match and team_xgi_per_match > 0 and p.minutes_share > 0:
            # ---- 有个人数据：按“相对基准份额”的差计算 ----
            d_share = p.s_base(rw) - p.s_now(ret_eff)
            if d_share < 0 and not p.returning:
                # 只有伤愈回归才加分。“预计首发”类新闻只说明能出场，不说明比平时踢得多；
                # 顶替者的贡献已经在 replacement_ratio 里扣过，再加就重复了（否则预测首发文章会系统性抬高进攻）。
                continue
            if abs(d_share) < 1e-3:
                continue
            q = float(repl.get(p.position, 0.6))
            att = -(1 - q) * float(p.xgi90) * d_share / team_xgi_per_match
            if abs(att) > 1e-4:
                out.add(AdjustmentItem(team, p.name, "attack", att, "own",
                                       f"xGI90={p.xgi90:.2f}, 份额 {p.s_base(rw):.2f}→{p.s_now(ret_eff):.2f}", fresh))
            de = float(dimp.get(p.position, 0.0)) * d_share
            if abs(de) > 1e-4:
                out.add(AdjustmentItem(team, p.name, "defence", de, "opp",
                                       f"{p.position} 缺阵影响 {dimp.get(p.position, 0):.3f}×{d_share:.2f}", fresh))
        else:
            # ---- 没有个人数据（英冠常见）：用 AI 给的角色等级套默认值 ----
            imp = p.importance or "unknown"
            if (p.source or "").startswith(("fpl", "espn")) and p.minutes_share <= 0:
                # FPL / ESPN 球员本赛季 0 分钟：本来就不在评分里，缺阵不扣分；只有确定回归时按角色和出场概率加回
                pp = float(np.clip(p.play_prob, 0, 1))
                if not p.returning or pp <= 1e-3:
                    continue
                miss, w = -ret_eff * pp, float(dur_w.get("long_term", 0.6))
            else:
                miss = 1.0 - float(np.clip(p.play_prob, 0, 1))
                if miss <= 1e-3 and not p.returning:
                    continue
                w = float(dur_w.get(p.out_duration or "unknown", 1.0))
                if p.returning and miss <= 1e-3:
                    # 长期伤员回归：已在评分外，按角色加回（效率打折）
                    miss, w = -ret_eff, float(dur_w.get("long_term", 0.6))
            if p.position == "GK":
                if imp in ("key", "regular"):
                    de = float(roles.get("gk_first_choice", 0.06)) * miss * w
                    out.add(AdjustmentItem(team, p.name, "role", de, "opp", f"门将（{imp}）出场概率 {p.play_prob:.2f}", fresh))
                continue
            att_w = {"FWD": 1.0, "MID": 0.8, "DEF": 0.2, "UNK": 0.7}.get(p.position, 0.7)
            def_w = {"FWD": 0.0, "MID": 0.4, "DEF": 1.0, "UNK": 0.3}.get(p.position, 0.3)
            att = -float(roles.get("attack", {}).get(imp, 0.015)) * att_w * miss * w
            de = float(roles.get("defence", {}).get(imp, 0.008)) * def_w * miss * w
            if abs(att) > 1e-4:
                out.add(AdjustmentItem(team, p.name, "role", att, "own", f"{p.position}/{imp} 出场概率 {p.play_prob:.2f}", fresh))
            if abs(de) > 1e-4:
                out.add(AdjustmentItem(team, p.name, "role", de, "opp", f"{p.position}/{imp} 出场概率 {p.play_prob:.2f}", fresh))

    lo_own, hi_own = math.log(1 + own_cap[0]), math.log(1 + own_cap[1])
    lo_opp, hi_opp = math.log(1 + opp_cap[0]), math.log(1 + opp_cap[1])
    out.own_attack_log = float(np.clip(out.own_attack_log, lo_own, hi_own))
    out.opp_attack_log = float(np.clip(out.opp_attack_log, lo_opp, hi_opp))
    out.fresh_own_log = float(np.clip(out.fresh_own_log, lo_own, hi_own))
    out.fresh_opp_log = float(np.clip(out.fresh_opp_log, lo_opp, hi_opp))
    return out


def fpl_play_prob(status: str | None, chance_next: float | None, status_map: dict[str, float]) -> float:
    """FPL：chance_of_playing_next_round 优先（0/25/50/75/100），否则按 status。"""
    if chance_next is not None and not (isinstance(chance_next, float) and math.isnan(chance_next)):
        return float(chance_next) / 100.0
    return float(status_map.get((status or "a").lower(), 1.0))


def combine_probabilities(sources: list[tuple[float, float, float]]) -> float:
    """多来源的出场概率合并：sources = [(prob, weight, age_hours)]，越新越可信。"""
    if not sources:
        return 1.0
    num = den = 0.0
    for prob, weight, age_h in sources:
        recency = 0.5 ** (max(age_h, 0.0) / 48.0)  # 48 小时半衰
        w = max(weight, 1e-6) * recency
        num += w * prob
        den += w
    return float(np.clip(num / den, 0.0, 1.0))
