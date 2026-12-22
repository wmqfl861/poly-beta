"""新闻抽取的结构（pydantic 校验）。"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Status = Literal["out", "doubtful", "likely", "fit", "suspended", "returning"]
Reason = Literal["injury", "illness", "suspension", "international", "personal", "rest", "unknown"]
Importance = Literal["key", "regular", "rotation", "fringe", "unknown"]
Duration = Literal["new", "recent", "long_term", "unknown"]
EventType = Literal["manager_change", "rotation_expected", "unrest", "financial", "motivation", "weather", "other"]
Reliability = Literal["official", "reputable", "tabloid", "fan", "unknown"]

DEFAULT_PROB = {"out": 0.0, "suspended": 0.0, "doubtful": 0.5, "likely": 0.8, "fit": 0.95, "returning": 0.75}


def _coerce(v, allowed, default):
    v = str(v or "").strip().lower().replace(" ", "_").replace("-", "_")
    return v if v in allowed else default


class PlayerUpdate(BaseModel):
    player_name: str
    status: Status = "doubtful"
    play_probability: float | None = None
    reason: Reason = "unknown"
    importance: Importance = "unknown"
    out_duration: Duration = "unknown"
    position: Literal["GK", "DEF", "MID", "FWD", "UNK"] = "UNK"
    evidence: str = ""
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("status", mode="before")
    @classmethod
    def _st(cls, v):
        return _coerce(v, set(DEFAULT_PROB), "doubtful")

    @field_validator("reason", mode="before")
    @classmethod
    def _rs(cls, v):
        return _coerce(v, {"injury", "illness", "suspension", "international", "personal", "rest", "unknown"}, "unknown")

    @field_validator("importance", mode="before")
    @classmethod
    def _im(cls, v):
        return _coerce(v, {"key", "regular", "rotation", "fringe", "unknown"}, "unknown")

    @field_validator("out_duration", mode="before")
    @classmethod
    def _du(cls, v):
        return _coerce(v, {"new", "recent", "long_term", "unknown"}, "unknown")

    @field_validator("position", mode="before")
    @classmethod
    def _pos(cls, v):
        v = str(v or "").upper()
        return {"GOALKEEPER": "GK", "DEFENDER": "DEF", "MIDFIELDER": "MID", "FORWARD": "FWD", "STRIKER": "FWD",
                "ATTACKER": "FWD"}.get(v, v if v in {"GK", "DEF", "MID", "FWD"} else "UNK")

    @field_validator("play_probability", mode="before")
    @classmethod
    def _clip_prob(cls, v):
        if v is None or v == "":
            return None
        try:
            x = float(v)
        except (TypeError, ValueError):
            return None
        if x > 1.0:  # 有的模型会给 0–100
            x = x / 100.0
        return min(max(x, 0.0), 1.0)

    @field_validator("confidence", mode="before")
    @classmethod
    def _clip_conf(cls, v):
        try:
            x = float(v)
        except (TypeError, ValueError):
            return 0.5
        if x > 1.0:
            x = x / 100.0
        return min(max(x, 0.0), 1.0)

    def prob(self) -> float:
        return self.play_probability if self.play_probability is not None else DEFAULT_PROB[self.status]


class TeamEvent(BaseModel):
    type: EventType = "other"
    direction: Literal["positive", "negative", "neutral"] = "neutral"
    magnitude: Literal["small", "medium", "large"] = "small"
    evidence: str = ""
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("type", mode="before")
    @classmethod
    def _t(cls, v):
        return _coerce(v, {"manager_change", "rotation_expected", "unrest", "financial", "motivation", "weather", "other"}, "other")

    @field_validator("direction", mode="before")
    @classmethod
    def _d(cls, v):
        return _coerce(v, {"positive", "negative", "neutral"}, "neutral")

    @field_validator("magnitude", mode="before")
    @classmethod
    def _m(cls, v):
        return _coerce(v, {"small", "medium", "large"}, "small")

    @field_validator("confidence", mode="before")
    @classmethod
    def _c(cls, v):
        try:
            x = float(v)
        except (TypeError, ValueError):
            return 0.5
        return min(max(x / 100.0 if x > 1 else x, 0.0), 1.0)


class Extraction(BaseModel):
    team: str = ""
    relevant: bool = True
    player_updates: list[PlayerUpdate] = Field(default_factory=list)
    team_events: list[TeamEvent] = Field(default_factory=list)
    source_reliability: Reliability = "unknown"
    is_rumor: bool = False

    @field_validator("source_reliability", mode="before")
    @classmethod
    def _r(cls, v):
        return _coerce(v, {"official", "reputable", "tabloid", "fan", "unknown"}, "unknown")
