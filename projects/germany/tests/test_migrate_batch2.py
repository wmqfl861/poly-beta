"""第二批迁移脚本 scripts/migrate_paper_batch2.py：只补空着的格子、已有列逐格不变、可以重复运行、--dry-run 不写。"""
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from blpoly import paper, sim
from blpoly.betting.edge import effective_cost
from blpoly.model.markets import MarketSpec

ROOT = Path(__file__).resolve().parents[1]
NOW = pd.Timestamp("2026-12-18T12:00:00Z")
KO = NOW + pd.Timedelta(hours=24)


def _load():
    spec = importlib.util.spec_from_file_location("migrate_paper_batch2", ROOT / "scripts" / "migrate_paper_batch2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cands():
    c = effective_cost(0.40)
    return pd.DataFrame([{"league": "BL1", "home": "A", "away": "B", "home_label": "A", "away_label": "B", "kickoff_utc": KO,
                          "market": "A 进球 小 1.5", "pm_type": "soccer_team_totals", "outcome": "Under", "token_id": "t1",
                          "spec": MarketSpec("team_over", 1.5, "home", True), "q_model": 0.5, "q_ref": 0.45, "gap_big": False,
                          "ref_book": "pinnacle", "best_bid": 0.39, "best_ask": 0.40, "cost": c, "ev": 0.5 / c - 1,
                          "fee_rate": 0.05, "fee_exp": 1.0, "_asks": [(0.40, 1000.0)], "inputs": "odds=pinnacle;li=ok;news=ok;book=gamma"}])


def _batch1_files(d: Path):
    """用第二批代码记一注、结算，再只留第一批的列（42 / 39 列），当作上线前的文件。"""
    pp, sp = d / "experimental.csv", d / "sim_trades.csv"
    paper.record(_cands(), NOW, pp, q_band=(0.35, 0.65))
    sim.trade(_cands().assign(kickoff_utc=NOW + pd.Timedelta(hours=6)), NOW, sp, sim.SimConfig())
    res = pd.DataFrame({"league": ["BL1"] * 2, "kickoff": [KO, NOW + pd.Timedelta(hours=6)], "home": ["A"] * 2, "away": ["B"] * 2,
                        "finished": [True] * 2, "hg": [1] * 2, "ag": [0] * 2})
    paper.settle(pp, res, KO + pd.Timedelta(hours=3))
    sim.settle(sp, res.iloc[[1]], sim.SimConfig(), KO)
    paper.load(pp)[paper.COLS[:42]].assign(ruleset=2).to_csv(pp, index=False, float_format="%.4f")
    sim.load(sp)[sim.COLS[:39]].assign(ruleset=2).to_csv(sp, index=False, float_format="%.4f")
    pd.DataFrame([{"scan_time": NOW.isoformat(), "token_id": "t1", "q_base": 0.47}]).reindex(columns=paper.MOVES_COLS).assign(
        scan_time=NOW.isoformat(), token_id="t1", q_base=0.47).to_csv(d / "news_moves.csv", index=False)
    pd.DataFrame([{"file": "experimental.csv", "market": "A 进球 小 1.5", "kickoff_utc": str(KO)[:16], "pm_payout": "1.0"}]).to_csv(
        d / "pm.csv", index=False)
    return pp, sp


def _run(mod, monkeypatch, d, *extra):
    monkeypatch.setattr(sys, "argv", ["migrate_paper_batch2.py", "--paper-dir", str(d), "--pm-csv", str(d / "pm.csv"), *extra])
    mod.main()


def test_migration_fills_and_is_idempotent(tmp_path, monkeypatch, capsys):
    mod = _load()
    pp, sp = _batch1_files(tmp_path)
    before_p, before_s = pp.read_text(encoding="utf-8"), sp.read_text(encoding="utf-8")
    _run(mod, monkeypatch, tmp_path, "--dry-run")
    assert pp.read_text(encoding="utf-8") == before_p and sp.read_text(encoding="utf-8") == before_s   # --dry-run 不写
    assert not list((tmp_path / "backup").glob("*.migrate2_*"))                                          # 也不备份
    assert "自检全部通过（--dry-run" in capsys.readouterr().out
    _run(mod, monkeypatch, tmp_path)
    out = capsys.readouterr().out
    assert "自检全部通过，已写入" in out and len(list((tmp_path / "backup").glob("*.migrate2_*"))) == 2
    a = pd.read_csv(pp, dtype=str, keep_default_na=False)
    b = pd.read_csv(pd.io.common.StringIO(before_p), dtype=str, keep_default_na=False)
    assert list(a.columns) == paper.COLS and a[list(b.columns)].equals(b)              # 已有列逐格不变
    r = a.iloc[0]
    assert (r["settle_src"], r["pm_payout"], r["quote_src"], r["q_base"]) == ("oldb", "1.0000", "gamma", "0.4700")
    assert abs(float(r["ev_base"]) - (0.47 / float(r["cost"]) - 1)) < 1e-4 and r["ask_size"] == "" and r["depth_usd"] == ""
    s = pd.read_csv(sp, dtype=str, keep_default_na=False)
    assert list(s.columns) == sim.COLS and (s.iloc[0]["settle_src"], s.iloc[0]["quote_src"]) == ("oldb", "gamma")
    _run(mod, monkeypatch, tmp_path)
    assert "没有要补的格子：已经迁移过" in capsys.readouterr().out


def test_migration_refuses_when_old_cells_would_change(tmp_path, monkeypatch, capsys):
    mod = _load()
    _batch1_files(tmp_path)
    real_fill = mod.fill

    def bad_fill(d, *a, **k):
        out = real_fill(d, *a, **k)
        out.loc[0, "pnl"] = 99.0                                     # 模拟迁移把已有列改坏了
        return out

    monkeypatch.setattr(mod, "fill", bad_fill)
    before = (tmp_path / "experimental.csv").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        _run(mod, monkeypatch, tmp_path)
    assert "自检没通过，不写文件" in capsys.readouterr().out
    assert (tmp_path / "experimental.csv").read_text(encoding="utf-8") == before
