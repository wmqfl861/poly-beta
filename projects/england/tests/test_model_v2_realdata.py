"""用真实数据核对：线上英冠拟合（新参数）与冻结时实验室的逐场预测一致。没有数据文件时跳过。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data" / "research" / "model_lab" / "frozen" / "ELC_C_cand.csv"
FD = ROOT / "data" / "football_data_uk" / "E1_2627.csv"


@pytest.mark.skipif(not (FROZEN.exists() and FD.exists()), reason="没有真实数据文件")
def test_production_elc_fit_matches_frozen_lab_predictions(tmp_path):
    from engpoly import runner
    from engpoly.research import model_lab as ml
    from engpoly.storage import DB

    cfg = runner.load_settings(None)
    ctx = runner.Context(cfg=cfg, db=DB(tmp_path / "t.db"))              # 不碰生产数据库
    c = pd.read_csv(FROZEN, parse_dates=["date", "fit_at"])
    c = c[c["season"].astype(str) == str(ctx.cfg.get("current_season"))]
    if c.empty:
        pytest.skip("冻结预测里没有当前赛季的比赛")
    ref = pd.Timestamp(c["fit_at"].max())
    dc, _ = runner.fit_models(ctx, "ELC", ref_date=ref, matches=ml.lab_matches(ctx, "ELC"), save=False)
    w = c[c["fit_at"] == ref]
    for r in w.itertuples():
        lh, la = dc.lambdas(r.home, r.away)
        assert lh == pytest.approx(r.lam_h, rel=1e-6) and la == pytest.approx(r.lam_a, rel=1e-6)
    assert dc.rho == pytest.approx(float(w["rho"].iloc[0]), abs=1e-6)
