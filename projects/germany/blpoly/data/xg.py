"""给历史比赛补 xG：德甲优先用 Understat（可选），其余用射门代理 xG（射正×a + 未射正×b）。"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..model.dixon_coles import shots_xg_proxy

log = logging.getLogger(__name__)


def add_xg(hist: pd.DataFrame, use_understat: bool = False, shots_proxy: bool = True, coefs=(0.25, 0.05),
           seasons=(), cache_dir: str | Path = "data/cache/understat") -> pd.DataFrame:
    hist = hist.copy()
    for c in ("hxg", "axg"):
        if c not in hist:
            hist[c] = np.nan
    if use_understat:
        from .understat import UnderstatError, attach_xg, league_data, matches_xg

        for s in seasons:
            try:
                hist = attach_xg(hist, matches_xg(league_data(s, cache_dir=cache_dir)), "BL1")
            except (UnderstatError, Exception) as e:  # noqa: BLE001
                log.warning("Understat %s 不可用：%s", s, e)
                break
    if shots_proxy and {"hs", "hst", "as_", "ast"} <= set(hist.columns):
        a, b = coefs
        for xg, s, st in (("hxg", "hs", "hst"), ("axg", "as_", "ast")):
            need = hist[xg].isna() & hist[s].notna() & hist[st].notna()
            hist.loc[need, xg] = shots_xg_proxy(hist.loc[need, s], hist.loc[need, st], a, b)
    return hist
