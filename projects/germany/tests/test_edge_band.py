"""模型概率区间（用户 12-08 决定 35%–65%）。"""
from blpoly.betting.edge import EdgeConfig, evaluate_edge


def test_model_probability_band_blocks_outside():
    cfg = EdgeConfig(min_ev=0.04, z_min=0.0, w_model=1.0, q_min=0.35, q_max=0.65)
    inside = evaluate_edge(0.50, 0.01, 0.40, 0.39, cfg)
    assert inside.passed, inside.reasons
    low = evaluate_edge(0.30, 0.01, 0.20, 0.19, cfg)
    assert not low.passed and any("模型概率" in r for r in low.reasons)
    high = evaluate_edge(0.80, 0.01, 0.70, 0.69, cfg)
    assert not high.passed and any("模型概率" in r for r in high.reasons)
    # 默认不限制
    assert evaluate_edge(0.30, 0.01, 0.20, 0.19, EdgeConfig(min_ev=0.04, z_min=0.0, w_model=1.0)).passed


# ---------------- F23 第 2 行：哪些 flag 拦正式建议（D10 没答复：默认 all = 现状） ----------------
import pytest  # noqa: E402

from blpoly.pipeline import blocking_flags  # noqa: E402


def test_blocking_flags_modes():
    flags = ["没有取到外部赔率：只用模型，不融合市场先验", "新闻把对手球员 Smit 记到了 Hertha 名下，已去掉", "需复核：Hertha 换帅（…）"]
    assert blocking_flags(flags) == flags and blocking_flags(flags, "all") == flags
    assert blocking_flags(flags, "review_only") == ["需复核：Hertha 换帅（…）"]
    with pytest.raises(ValueError):
        blocking_flags(flags, "none")


def test_flags_block_default_and_z_note(tmp_path):
    from blpoly.config import load_config
    from blpoly.pipeline import Z_NOTE, write_report

    assert load_config(None).edge.flags_block == "all"
    import pandas as pd

    p = write_report([], pd.DataFrame(), pd.DataFrame(), tmp_path, "t", z_note=True)
    assert Z_NOTE in p.read_text(encoding="utf-8")
    p2 = write_report([], pd.DataFrame(), pd.DataFrame(), tmp_path, "t2")
    assert Z_NOTE not in p2.read_text(encoding="utf-8")
