"""F20：把审核的 verify_settlement_bruteforce.py 搬进测试——5 类盘口 × 半球 / 整数 / 四分之一盘 × Yes / No，
和独立实现逐比分一致；price() 的赢 + 走盘 + 输 = 1；半球盘 Yes + No = 1。"""
import itertools

import pytest

from blpoly.model.markets import MarketSpec, price, settlement
from blpoly.model.score_matrix import score_matrix

N = 9


def brute(spec: MarketSpec, i: int, j: int) -> tuple[float, float]:
    """独立实现：返回 (赢的比例, 退本比例)。"""
    def one(line):
        k = spec.kind
        if k == "home_win":
            v = 1 if i > j else -1
        elif k == "draw":
            v = 1 if i == j else -1
        elif k == "away_win":
            v = 1 if i < j else -1
        elif k == "btts_yes":
            v = 1 if (i > 0 and j > 0) else -1
        else:
            own, opp = (i, j) if spec.team == "home" else (j, i)
            v = {"spread": own - opp + line, "total_over": i + j - line, "total_under": line - (i + j),
                 "team_over": own - line, "team_under": line - own}[k]
        return (1.0, 0.0) if v > 0 else (0.0, 1.0) if v == 0 else (0.0, 0.0)

    if spec.line is None:
        w, p = one(None)
    else:
        q = round(spec.line * 4) % 2 == 1
        parts = [one(spec.line - 0.25), one(spec.line + 0.25)] if q else [one(spec.line)]
        w, p = sum(a for a, _ in parts) / len(parts), sum(b for _, b in parts) / len(parts)
    if spec.negate:
        w = 1.0 - w - p
    return w, p


def _specs():
    specs = [MarketSpec(k) for k in ("home_win", "draw", "away_win", "btts_yes")]
    lines = [x / 4 for x in range(-14, 15)]
    specs += [MarketSpec("spread", ln, t) for ln in lines for t in ("home", "away")]
    specs += [MarketSpec(k, ln) for k in ("total_over", "total_under") for ln in lines if ln >= 0]
    specs += [MarketSpec(k, ln, t) for k in ("team_over", "team_under") for ln in lines if ln >= 0 for t in ("home", "away")]
    return specs + [s.complement() for s in specs]


SPECS = _specs()


def test_spec_count():
    assert len(SPECS) == 304


def test_settlement_matches_independent_implementation():
    bad = []
    for s in SPECS:
        win, push = settlement(s, N)
        for i, j in itertools.product(range(N), range(N)):
            w, p = brute(s, i, j)
            if abs(win[i, j] - w) > 1e-12 or abs(push[i, j] - p) > 1e-12:
                bad.append((s, i, j))
    assert bad == []


@pytest.mark.parametrize("lam", [(1.7, 1.2, -0.06), (0.6, 2.4, 0.0), (2.9, 0.4, -0.12)])
def test_price_probabilities_add_up(lam):
    m = score_matrix(*lam, max_goals=N - 1)
    for s in SPECS:
        pr = price(m, s)
        assert abs(pr["p_win"] + pr["p_push"] + pr["p_lose"] - 1) < 1e-9
        half = s.line is None or (abs(s.line * 2 - round(s.line * 2)) < 1e-9 and abs(s.line - round(s.line)) > 1e-9)
        if half:  # 半球盘和胜平负、双进：不会走盘，Yes + No = 1
            assert pr["p_push"] == 0 and abs(pr["p_win"] + price(m, s.complement())["p_win"] - 1) < 1e-9
