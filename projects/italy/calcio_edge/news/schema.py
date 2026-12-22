"""LLM 新闻抽取的结构化输出格式（pydantic 校验，杜绝格式漂移）。"""
from __future__ import annotations

import json
import re
from enum import Enum

from pydantic import BaseModel, Field, ValidationError


class EventType(str, Enum):
    injury = "injury"                    # 伤病（infortunio / lesione / affaticamento）
    illness = "illness"                  # 生病（febbre / influenza）
    suspension = "suspension"            # 停赛（squalificato）
    suspension_risk = "suspension_risk"  # 停赛警告（diffidato）
    return_ = "return"                   # 复出 / 归队（rientro / recuperato）
    doubtful = "doubtful"                # 出战成疑（in dubbio / da valutare / provino）
    not_in_squad = "not_in_squad"        # 未进大名单（non convocato）
    probable_lineup = "probable_lineup"  # 预计首发（probabili formazioni / ballottaggio）
    confirmed_lineup = "confirmed_lineup"  # 官方首发
    rotation_hint = "rotation_hint"      # 轮换暗示（turnover）
    coach_change = "coach_change"        # 换帅（esonero / nuovo allenatore）
    off_field = "off_field"              # 场外动荡（欠薪、罚分、更衣室矛盾）
    motivation = "motivation"            # 战意 / 赛程目标
    other = "other"


class Status(str, Enum):
    out = "out"
    doubtful = "doubtful"
    probable_starter = "probable_starter"
    bench = "bench"
    available = "available"
    unknown = "unknown"


class Certainty(str, Enum):
    official = "official"  # 俱乐部或联赛官方
    reported = "reported"  # 主流媒体报道
    rumor = "rumor"        # 传闻、不确定措辞


class NewsEvent(BaseModel):
    team: str
    player: str | None = None
    event_type: EventType
    status: Status = Status.unknown
    expected_return: str | None = None
    matches_affected: int | None = Field(default=None, ge=0, le=60)
    certainty: Certainty
    intensity: int = Field(default=0, ge=-2, le=2, description="定性信号方向与强度，-2 很不利 … +2 很有利")
    evidence: str = Field(max_length=300, description="原文短引用，便于人工核对")
    match: str | None = Field(default=None, max_length=80,
                              description="这条信息针对的比赛（文中写了才填），如 'Atalanta-Milan'；用来剔除上一轮的旧消息")


class ArticleExtraction(BaseModel):
    relevant: bool
    events: list[NewsEvent] = Field(default_factory=list)


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_extraction(text: str) -> ArticleExtraction | None:
    """解析 LLM 输出（容忍 ```json 代码块包裹）；不合格式返回 None。"""
    raw = _FENCE.sub("", text.strip())
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < 0:
        return None
    try:
        return ArticleExtraction.model_validate(json.loads(raw[start : end + 1]))
    except (json.JSONDecodeError, ValidationError):
        return None
