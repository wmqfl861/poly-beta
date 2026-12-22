import os
import sys
from pathlib import Path

os.environ["CALCIO_EDGE_NO_DOTENV"] = "1"  # 测试不读项目里的真实 key

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from calcio_edge.data.history import load_history  # noqa: E402
from calcio_edge.model.simulate import simulate_league, to_football_data  # noqa: E402

SEASONS = ("2324", "2425", "2526")


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("fd")
    for div, seed, base, pre in (("I1", 3, 0.12, "A"), ("I2", 4, 0.0, "B")):
        sim = simulate_league(n_teams=12, n_seasons=3, seed=seed, base=base, team_prefix=pre, start="2023-08-19")
        fd = to_football_data(sim, div, seed=seed)
        for s, code in enumerate(SEASONS):
            txt = fd[sim.season.to_numpy() == s].to_csv(index=False)
            (d / f"{div}_{code}.csv").write_text("﻿" + txt + ",,,,\n", encoding="utf-8")
    return d


@pytest.fixture(scope="session")
def history(data_dir):
    return load_history(data_dir)


@pytest.fixture(autouse=True)
def _rule_gen_v1(monkeypatch):
    """测试默认按第一代规则（v1）跑，不受 cli.RULE_GEN 当前取值影响：正式目录启用 v2（把 RULE_GEN 改成 "v2"）之后
    测试照样全过；要测 v2 的测试自己 monkeypatch 成 "v2"（tests/test_v2.py）。"""
    from calcio_edge import cli

    monkeypatch.setattr(cli, "RULE_GEN", "v1")
