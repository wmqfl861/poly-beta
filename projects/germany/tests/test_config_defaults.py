"""没有 config.yaml 时用的模型和现行设置是同一套；赛季按日期切换。"""
from datetime import date
from pathlib import Path

import yaml

from blpoly import config as C

LIVE = yaml.safe_load((Path(__file__).resolve().parents[3] / "settings" / "germany.yaml").read_text(encoding="utf-8"))


def test_missing_config_gives_the_live_model(tmp_path, caplog):
    cfg, live = C.load_config(tmp_path / "config.yaml"), C._ns(C.resolve_seasons(C._merge(C.DEFAULTS, LIVE)))
    assert "找不到配置文件" in caplog.text
    for lg in ("BL1", "BL2"):
        assert C.model_params(cfg, lg) == C.model_params(live, lg)
    assert cfg.edge == live.edge and cfg.settle == live.settle and cfg.staking == live.staking


def test_season_rolls_over():
    cfg = C.resolve_seasons(C._merge(C.DEFAULTS, {}), date(2027, 8, 20))
    assert cfg["season"] == 2027 and cfg["history_seasons"] == [2023, 2024, 2025, 2026, 2027]
    cfg = C.resolve_seasons(C._merge(C.DEFAULTS, {"season": 2026, "history_seasons": [2025, 2026]}), date(2027, 8, 20))
    assert cfg["season"] == 2026 and cfg["history_seasons"] == [2025, 2026]
