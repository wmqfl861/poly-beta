"""读取 config/config.yaml 与 .env。

用法：
    from engpoly.config import load_settings
    cfg = load_settings()
    cfg.get("model.half_life_days")
    cfg.env("ODDS_API_KEY")
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

try:  # python-dotenv 是可选依赖
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 预置的 OpenAI 兼容大模型服务（模型名会变，以各家控制台为准）
# 智谱 GLM-5.3 系列只能开着思考，用 reasoning_effort 调深度；官方推荐 temperature 1、top_p 0.95、effort max。
_GLM_MAX_THINKING = {"thinking": {"type": "enabled"}, "reasoning_effort": "max"}
LLM_PRESETS: dict[str, dict] = {
    # 智谱标准 API Key（按量计费）
    "zhipu": {"base_url": "https://open.bigmodel.cn/api/paas/v4", "model": "glm-5.3-flash",
              "extra_body": _GLM_MAX_THINKING, "temperature": 1.0, "top_p": 0.95},
    # 智谱编程套餐（Coding Plan）Key + 套餐专用地址
    "zhipu_coding": {"base_url": "https://open.bigmodel.cn/api/coding/paas/v4", "model": "glm-5.3-flash",
                     "extra_body": _GLM_MAX_THINKING, "temperature": 1.0, "top_p": 0.95},
    "siliconflow": {"base_url": "https://api.siliconflow.cn/v1", "model": "Qwen/Qwen2.5-7B-Instruct"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "model": "gemini-2.5-flash"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "model": "llama-3.3-70b-versatile"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "model": "meta-llama/llama-3.3-70b-instruct:free"},
    "ollama": {"base_url": "http://localhost:11434/v1", "model": "qwen2.5:7b"},
}


@dataclass
class Settings:
    raw: dict[str, Any]
    root: Path = PROJECT_ROOT
    _env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        resolve_seasons(self.raw)

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.raw
        for part in dotted.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                return default
        return node

    def env(self, key: str, default: str | None = None) -> str | None:
        val = os.environ.get(key)
        if val is None or val == "":
            return default
        return val

    def path(self, dotted: str, default: str) -> Path:
        p = Path(self.get(dotted, default))
        if not p.is_absolute():
            p = self.root / p
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def data_dir(self) -> Path:
        d = self.root / self.get("data_dir", "data")
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def report_dir(self) -> Path:
        d = self.root / self.get("report_dir", "reports")
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def leagues(self) -> dict[str, dict[str, Any]]:
        return self.get("leagues", {})

    def llm_settings(self) -> dict[str, Any]:
        provider = self.env("LLM_PROVIDER") or self.get("llm.provider", "zhipu")
        preset = LLM_PRESETS.get(provider, {})
        custom_url = self.env("LLM_BASE_URL")
        temp = self.get("llm.temperature", None)
        top_p = self.get("llm.top_p", None)
        extra = self.get("llm.extra_body", None)
        return {
            "provider": provider,
            "base_url": custom_url or preset.get("base_url"),
            "model": self.env("LLM_MODEL") or preset.get("model"),
            "api_key": self.env("LLM_API_KEY") or "",
            "temperature": float(temp) if temp is not None else float(preset.get("temperature", 0.0)),
            "top_p": float(top_p) if top_p is not None else preset.get("top_p"),
            "json_mode": bool(self.get("llm.json_mode", True)),
            "timeout": int(self.get("llm.timeout", 600)),
            "max_tokens": int(self.get("llm.max_tokens", 32768)),
            "max_retries": int(self.get("llm.max_retries", 2)),
            "concurrency": int(self.get("llm.concurrency", 2)),
            "extra_body": extra if extra is not None else (None if custom_url else preset.get("extra_body")),
        }


def season_start_year(today=None) -> int:
    """今天所在赛季的起始年份：7 月 1 日起算新赛季（2027-06-30 → 2026，2027-07-01 → 2027）。"""
    d = today or date.today()
    return d.year if d.month >= 7 else d.year - 1


def _season_code(year: int) -> str:
    return f"{year % 100:02d}{(year + 1) % 100:02d}"


def resolve_seasons(raw: dict, today=None) -> dict:
    """current_season / seasons / api_football_season 写 auto 时按日期算。以前写死 2627：到了 2027 年 7 月，
    新赛季的比赛会全部被当成不存在，而且不报错。写了具体赛季的照原样用。"""
    y = season_start_year(today)
    if raw.get("current_season") == "auto":
        raw["current_season"] = _season_code(y)
    if raw.get("api_football_season") == "auto":
        raw["api_football_season"] = y
    seasons = raw.get("seasons")
    if isinstance(seasons, dict) and seasons.get("from"):       # {from: "1920"}：从这个赛季到当前赛季
        first = 2000 + int(str(seasons["from"])[:2])
        raw["seasons"] = [_season_code(k) for k in range(first, y + 1)]
    return raw


def load_settings(config_path: str | Path | None = None) -> Settings:
    root = PROJECT_ROOT
    if load_dotenv is not None:
        load_dotenv(root / ".env", override=False)
    path = Path(config_path) if config_path else root / "config" / "config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Settings(raw=raw, root=root)
