"""F16：转正两道关的代码实现（按场聚类的区间、检查点、毛 / 净 CLV、⚠ 三组只列数字）。"""
import numpy as np
import pandas as pd

from blpoly import RULESET, paper


def _rows(n_matches, per_match, pnl_fn, clv_close=(0.44, 0.46), ask=0.40, in_band=True, model_kind="glm", start=0,
          q_ref=0.45, gap_big=False):
    rows = []
    for m in range(start, start + n_matches):
        for k in range(per_match):
            r = {c: np.nan for c in paper.COLS}
            r.update({"league": "BL1", "home": f"H{m}", "away": f"A{m}", "home_label": f"H{m}", "away_label": f"A{m}",
                      "kickoff_utc": str(pd.Timestamp("2026-12-01", tz="UTC") + pd.Timedelta(days=m)), "market": f"m{k}",
                      "token_id": f"t{m}_{k}", "in_band": in_band, "model_kind": model_kind, "status": "settled", "ruleset": RULESET,
                      "best_ask": ask, "cost": ask * 1.03, "entry_bid": ask - 0.01, "q_ref": q_ref, "gap_big": gap_big,
                      "close_bid": clv_close[0], "close_ask": clv_close[1], "close_hrs": 1.0, "pnl": pnl_fn(m, k), "win": 1.0})
            rows.append(r)
    return pd.DataFrame(rows, columns=paper.COLS)


def test_clustered_ci_is_wider_when_bets_in_a_match_are_identical():
    rng = np.random.default_rng(1)
    outcome = {m: (1.4 if rng.random() < 0.45 else -1.0) for m in range(60)}
    d = _rows(60, 3, lambda m, k: outcome[m])                   # 同一场 3 注完全相同
    g = paper.gate_status(d, n_boot=4000, seed=7)
    lo, hi = g["roi_ci"]
    lo0, hi0 = g["roi_ci_naive"]
    assert (hi - lo) > 1.4 * (hi0 - lo0) and g["n"] == 180 and g["matches"] == 60


def test_fixed_seed_is_reproducible():
    d = _rows(30, 2, lambda m, k: 0.5 if (m + k) % 3 else -1.0)
    assert str(paper.gate_status(d, n_boot=2000, seed=3)) == str(paper.gate_status(d, n_boot=2000, seed=3))


def test_no_settled_bets():
    assert paper.gate_status(pd.DataFrame(columns=paper.COLS))["n"] == 0
    lines = paper.gate_lines_from(pd.DataFrame(columns=paper.COLS))
    assert "还没有已结算的区间内注" in "\n".join(lines)


def test_gate1_passes_with_positive_net_clv():
    """50 注、收盘中间价 0.45 > 含费成本 0.412：净 CLV 为正 → 第一关通过（毛 CLV 只作对照）。"""
    d = _rows(25, 2, lambda m, k: 0.3 if m % 2 else -0.2)
    g = paper.gate_status(d, n_boot=1000)
    assert g["gate1"] == {"need": 0, "covered": True, "pass": True} and abs(g["clv_gross"] - 0.125) < 1e-9 and g["clv_net"] > 0
    text = "\n".join(paper.gate_lines_from(d, n_boot=1000))
    assert "第一关" in text and "通过（平均净 CLV" in text and "第二关" in text and "还差 150 注" in text and "仅在 200 / 300 / 400 / 600" in text
    bad = _rows(25, 2, lambda m, k: 0.1, clv_close=(0.36, 0.38))          # 收盘往下走：CLV 为负
    assert paper.gate_status(bad, n_boot=500)["gate1"]["pass"] is False


def test_gate1_needs_the_close_to_beat_the_fee():
    """收盘中间价 0.405：高过入场卖一 0.40，低过含费成本 0.412。毛 CLV 为正也不算通过。"""
    g = paper.gate_status(_rows(25, 2, lambda m, k: 0.1, clv_close=(0.40, 0.41)), n_boot=500)
    assert g["clv_gross"] > 0 > g["clv_net"] and g["gate1"]["pass"] is False


def test_gate1_needs_closing_prices_for_most_bets():
    d = _rows(25, 2, lambda m, k: 0.1)
    d.loc[d.index[:15], ["close_bid", "close_ask", "last_bid", "last_ask"]] = np.nan          # 50 注里 15 注没有收盘价
    g = paper.gate_status(d, n_boot=500)
    assert g["n_clv"] == 35 and g["clv_net"] > 0 and g["gate1"]["pass"] is False
    assert "只有 35 / 50 注有收盘价" in "\n".join(paper.gate_lines_from(d, n_boot=500))


def test_bets_under_older_rules_do_not_count():
    old, new = _rows(25, 2, lambda m, k: 1.0), _rows(5, 1, lambda m, k: -1.0, start=100)
    old["ruleset"] = RULESET - 1
    unlabelled = _rows(5, 1, lambda m, k: 1.0, start=200)
    unlabelled["ruleset"] = np.nan
    g = paper.gate_status(pd.concat([old, new, unlabelled], ignore_index=True), n_boot=500)
    assert g["n"] == 5 and g["roi"] == -1.0


def test_gate2_checkpoint_note_and_three_groups_without_verdict():
    d = pd.concat([_rows(100, 2, lambda m, k: 0.25 if (m + k) % 2 else -0.05),
                   _rows(5, 1, lambda m, k: 1.0, start=200, gap_big=True),
                   _rows(5, 1, lambda m, k: -1.0, start=300, q_ref=np.nan)], ignore_index=True)
    g = paper.gate_status(d, n_boot=2000)
    assert g["n"] == 210 and g["gate2"]["need"] == 0 and g["gate2"]["checkpoint"] == 200 and not g["gate2"]["at_checkpoint"]
    assert g["groups"]["和参考差距大（⚠）"]["n"] == 5 and g["groups"]["没有参考赔率"]["n"] == 5
    text = "\n".join(paper.gate_lines_from(d, n_boot=2000))
    assert "现在不在检查点上" in text and "只列三组数字、不下结论" in text and "没有参考赔率 5 注" in text


def test_sample_excludes_out_of_band_dc_and_open():
    d = pd.concat([_rows(3, 1, lambda m, k: 1.0), _rows(3, 1, lambda m, k: -1.0, start=10, in_band=False),
                   _rows(3, 1, lambda m, k: -1.0, start=20, model_kind="dc"), _rows(2, 1, lambda m, k: -1.0, start=30, model_kind=np.nan)],
                  ignore_index=True)
    d.loc[d.index[-1], "status"] = "open"
    g = paper.gate_status(d, n_boot=200)
    assert g["n"] == 4 and abs(g["roi"] - (3 * 1.0 - 1.0) / 4) < 1e-9       # 旧行 model_kind 为空：算特征模型


def test_summary_lines_include_gates(tmp_path):
    path = tmp_path / "experimental.csv"
    _rows(4, 1, lambda m, k: 0.5).to_csv(path, index=False)
    text = "\n".join(paper.summary_lines(path))
    assert "### 转正两道关" in text and "第一关" in text and "还差 46 注" in text
