"""指纹哨兵：D 段登记（docs/D段登记.md 第 5 节）冻结的代码指纹和配置哈希。

有人误改了冻结区（engpoly/model、engpoly/ai、engpoly/data、research/shadow.py、runner 的 13 个冻结函数、
config.yaml 的冻结段），这里当场失败。重新登记时，在同一次提交里改下面的期望值。
"""
from __future__ import annotations

from types import SimpleNamespace

import yaml

from engpoly.config import PROJECT_ROOT, Settings
from engpoly.research import shadow

CODE_VERSION = "1.1.0+faa3877739"
HASH_BASE = "00c087f3c811"
HASH_ADJ = "ca104bb9b2fb"
HASH_BASE_V1 = "a16723d5aac3"


def _cfg() -> Settings:
    raw = yaml.safe_load((PROJECT_ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    return Settings(raw=raw, root=PROJECT_ROOT)


def test_code_version_matches_registration():
    assert shadow.code_version() == CODE_VERSION


def test_config_hashes_match_registration(monkeypatch):
    ctx = SimpleNamespace(cfg=_cfg())
    assert shadow.config_hash(ctx, "base") == HASH_BASE
    assert shadow.config_hash(ctx, "base_v1") == HASH_BASE_V1
    # base+adj 含大模型名（llm.model 没填时取环境变量 LLM_MODEL）：只在能拿到它时核对。
    # 只读 .env 里的这一项，不把 .env 的其他内容（密钥）载入进程环境。
    model = None
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        from dotenv import dotenv_values
        model = dotenv_values(env_file).get("LLM_MODEL")
    if model:
        monkeypatch.setenv("LLM_MODEL", model)
    if ctx.cfg.get("llm.model") or ctx.cfg.env("LLM_MODEL"):
        assert shadow.config_hash(ctx, "base+adj") == HASH_ADJ
