"""代码指纹和配置哈希：每条影子记录都带着它们，评估时靠它们分清是哪份代码、哪套参数的预测。

以前这里写死期望值，改一个字就失败，用来守“冻结”。2026-12-23 起代码可以改，规则换成：会改变预测的改动升
engpoly.__version__（= 开一份新样本），指纹只记录、不拦截。"""
from __future__ import annotations

import copy

import pandas as pd
import yaml

from engpoly import __version__
from engpoly.config import PROJECT_ROOT, Settings
from engpoly.research import d_eval, shadow


class Ctx:
    def __init__(self, raw):
        self.cfg = Settings(raw=raw, root=PROJECT_ROOT)


def _raw() -> dict:
    return yaml.safe_load((PROJECT_ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))


def _clean_env(monkeypatch):
    for k in ("LLM_PROVIDER", "LLM_MODEL", "LLM_BASE_URL"):
        monkeypatch.delenv(k, raising=False)


def test_code_version_starts_with_the_sample_version():
    v = shadow.code_version()
    assert v == shadow.code_version() and v.split("+")[0] == __version__ and len(v.split("+")[1]) == 10


def test_config_hash_follows_what_changes_the_forecast(monkeypatch):
    _clean_env(monkeypatch)
    a, raw = Ctx(_raw()), _raw()
    raw["model"]["ridge"] = 99
    b = Ctx(raw)
    for scheme in ("base", "base+adj", "base_v1"):
        assert shadow.config_hash(a, scheme) == shadow.config_hash(Ctx(copy.deepcopy(_raw())), scheme)
        assert shadow.config_hash(a, scheme) != shadow.config_hash(b, scheme)


def test_adjusted_scheme_hash_uses_the_model_that_really_runs(monkeypatch):
    """没设 LLM_MODEL 时用的是服务商的默认模型，和写明这个模型应当是同一个哈希；换服务商或模型就不是。"""
    _clean_env(monkeypatch)
    ctx = Ctx(_raw())
    default = ctx.cfg.llm_settings()["model"]
    h = shadow.config_hash(ctx, "base+adj")
    monkeypatch.setenv("LLM_MODEL", default)
    assert shadow.config_hash(ctx, "base+adj") == h
    monkeypatch.setenv("LLM_MODEL", "another-model")
    assert shadow.config_hash(ctx, "base+adj") != h
    monkeypatch.delenv("LLM_MODEL")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert shadow.config_hash(ctx, "base+adj") != h


def test_old_versions_are_not_mixed_into_the_current_sample():
    class Db:
        def query(self, sql, params=()):
            if "shadow_results" in sql:
                return pd.DataFrame(columns=["match_key", "hg", "ag"])
            base = dict(created_utc="2026-12-26T10:00:00Z", kickoff_utc="2026-12-26T15:00:00Z", bid=0.4, ask=0.42,
                        sel_line=None, p_model=0.5)
            return pd.DataFrame([dict(base, record_id="old", kind="decision", code_version="1.1.0+faa3877739"),
                                 dict(base, record_id="new", kind="decision", code_version=f"{__version__}+0123456789"),
                                 dict(base, record_id="close", kind="close", code_version="1.1.0+faa3877739")])
    assert list(d_eval.load_records(Db())[0]["record_id"]) == ["new", "close"]
    assert len(d_eval.load_records(Db(), all_versions=True)[0]) == 3
