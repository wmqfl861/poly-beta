"""多来源信息融合：得到每名球员本场的首发概率 p_start。

做法：在先验（近期首发占比、官方伤停名单）的 log-odds 上，逐条叠加新闻证据：
    logit p = logit p0 + Σ_e  w_source · m_certainty · log LR(status) · decay(age)
官方首发 / 停赛直接锁定为 0 或 1。每轮官方首发公布后，用“预测对没对”更新各来源的可信度
（Beta 分布），系统会自己学会该信哪个记者、哪家媒体。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .schema import Certainty, Status

# 似然比：常规主力（先验 ~90%）被一家可信媒体报道“缺阵”后应降到 ~15–20%，报道“存疑”后约 70%；
# 这些只是起点，积累了首发日志后用 record_outcome 和回测重估
STATUS_LR = {
    Status.out: 0.01,
    Status.doubtful: 0.15,
    Status.bench: 0.15,
    Status.probable_starter: 4.0,
    Status.available: 1.6,
    Status.unknown: 1.0,
}
CERTAINTY_MULT = {Certainty.official: 1.6, Certainty.reported: 1.0, Certainty.rumor: 0.5}
DEFAULT_SOURCE_RELIABILITY = {"official": 0.97, "tier1": 0.85, "tier2": 0.75, "aggregator": 0.65, "unknown": 0.6}


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


@dataclass
class Evidence:
    status: Status
    certainty: Certainty
    source: str
    ts: datetime


@dataclass
class PlayerState:
    team: str
    prior: float
    evidence: list[Evidence] = field(default_factory=list)
    locked: float | None = None  # 官方首发 / 停赛后锁定的概率


class AvailabilityTracker:
    def __init__(self, half_life_hours: float = 72.0, prior_strength: float = 20.0) -> None:
        self.half_life_hours = half_life_hours
        self.prior_strength = prior_strength
        self.players: dict[str, PlayerState] = {}
        self.source_tier: dict[str, str] = {}
        self.source_beta: dict[str, list[float]] = {}

    # ---- 来源可信度 -----------------------------------------------------
    def register_source(self, source: str, tier: str = "unknown") -> None:
        self.source_tier[source] = tier
        r = DEFAULT_SOURCE_RELIABILITY.get(tier, 0.6)
        self.source_beta.setdefault(source, [r * self.prior_strength, (1 - r) * self.prior_strength])

    def reliability(self, source: str) -> float:
        if source not in self.source_beta:
            self.register_source(source)
        a, b = self.source_beta[source]
        return a / (a + b)

    def _source_weight(self, source: str) -> float:
        # 可信度 0.5 等于抛硬币（权重 0），1.0 时权重 1.25
        return max(0.05, (self.reliability(source) - 0.5) / 0.4)

    def record_outcome(self, source: str, predicted_start: bool, actually_started: bool) -> None:
        """官方首发公布后调用：该来源这条判断对了 α+1，错了 β+1。"""
        if source not in self.source_beta:
            self.register_source(source)
        self.source_beta[source][0 if predicted_start == actually_started else 1] += 1.0

    # ---- 球员状态 -------------------------------------------------------
    def set_prior(self, player_id: str, team: str, p_start: float) -> None:
        self.players[player_id] = PlayerState(team=team, prior=p_start)

    def add_evidence(self, player_id: str, status: Status, certainty: Certainty, source: str, ts: datetime) -> None:
        st = self.players.setdefault(player_id, PlayerState(team="?", prior=0.5))
        st.evidence.append(Evidence(status, certainty, source, ts))

    def lock(self, player_id: str, p: float) -> None:
        self.players[player_id].locked = p

    def apply_official_lineup(self, team: str, starters: set[str]) -> None:
        for pid, st in self.players.items():
            if st.team == team:
                st.locked = 1.0 if pid in starters else 0.0

    def p_start(self, player_id: str, now: datetime | None = None) -> float:
        st = self.players[player_id]
        if st.locked is not None:
            return st.locked
        now = now or datetime.now(timezone.utc)
        x = _logit(st.prior)
        for e in st.evidence:
            age_h = max((now - e.ts).total_seconds() / 3600.0, 0.0)
            decay = 0.5 ** (age_h / self.half_life_hours)
            x += self._source_weight(e.source) * CERTAINTY_MULT[e.certainty] * math.log(STATUS_LR[e.status]) * decay
        return _sigmoid(x)
