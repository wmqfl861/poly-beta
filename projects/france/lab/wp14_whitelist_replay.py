"""WP-14 的真实数据检查：重放一次过去的扫描（signals 表里存的候选 + 当时的预测），比较默认配置与
risk.markets_allow = ["total:2.5", "btts"]，再把白名单那次写进 /tmp 的库副本、用真实赛果跑账本（推荐组 vs 影子组）。

只读 dev 库；比分矩阵按存下的最终 λ/μ/ρ 重建（不含红牌混合，概率与当时差 0.1–0.3pp）；订单簿只有当时的买一/卖一，
深度未知，按卖一 2,000 份算（两种配置用同一份输入）。用法：
  （仓库根目录）PYTHONPATH=. python lab/wp14_whitelist_replay.py [--run 20261211T152335-9b3f91]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from ligue_poly.betting.staking import apply_daily_cap
from ligue_poly.config import load_config
from ligue_poly.model.markets import score_matrix
from ligue_poly.pipeline import Engine, Prediction, _utc, price_outcomes, risk_from_cfg
from ligue_poly.polymarket.gamma import PMMatch, PMOutcome
from ligue_poly.research import ledger
from ligue_poly.runner import kickoff_day
from ligue_poly.store import Store

OUT = Path("/tmp/replay")


def load_run(db: str, run: str):
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    sig = pd.read_sql("select * from signals where run_id=?", c, params=(run,))
    pred = pd.read_sql("select * from predictions where run_id=? and variant='full'", c, params=(run,))
    c.close()
    return sig, pred


def rebuild(sig: pd.DataFrame, pred: pd.DataFrame):
    out = []
    for p in pred.itertuples():
        d = json.loads(p.payload)
        lam, mu = d["lambda"]["final"]
        P = score_matrix(lam, mu, d["rho"], 10)
        ko = _utc(p.kickoff)
        pr = Prediction(p.league, p.home, p.away, ko, lam, mu, lam, mu, lam, mu, d["rho"], P)
        rows = sig[sig["match_key"] == p.match_key]
        outs, books = [], {}
        for r in rows.itertuples():
            oc = json.loads(r.outcome) if isinstance(r.outcome, str) and r.outcome else {}
            if not oc.get("kind") or r.best_ask is None or pd.isna(r.best_ask):
                continue
            outs.append(PMOutcome(p.match_key, str(r.id), "", oc["kind"], oc.get("selection") or {}, "", r.market,
                                  r.token_id))
            bid = None if r.best_bid is None or pd.isna(r.best_bid) else float(r.best_bid)
            books[r.token_id] = {"best_bid": bid, "best_ask": float(r.best_ask), "asks": [(float(r.best_ask), 2000.0)],
                                 "tick_size": 0.01, "min_order_size": 5.0}
        pm = PMMatch(p.league, "", "", p.home, p.away, p.home, p.away, ko, outs)
        out.append((pr, pm, books, rows["created_at"].iloc[0]))
    return out


def run_config(matches, risk):
    by = {}
    for pr, pm, books, _ in matches:
        by[pr.match_key] = price_outcomes(pr, pm, books, risk)
    allc = [c for cs in by.values() for c in cs]
    apply_daily_cap(allc, risk, {pr.match_key: kickoff_day(pr.kickoff) for pr, *_ in matches})
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="20261211T152335-9b3f91")
    ap.add_argument("--db", default="data/ligue_poly.sqlite")
    a = ap.parse_args()
    cfg = load_config("config.yaml")
    sig, pred = load_run(a.db, a.run)
    matches = rebuild(sig, pred)
    base = run_config(matches, risk_from_cfg(cfg))
    cfg_w = json.loads(json.dumps(cfg))
    cfg_w["risk"]["markets_allow"] = ["total:2.5", "btts"]
    white = run_config(matches, risk_from_cfg(cfg_w))
    rows = []
    for mk, cs in base.items():
        for c, w in zip(cs, white[mk]):
            if not (c.accepted or w.accepted or w.shadow):
                continue
            rows.append({"match": mk.split(":", 2)[2][:26], "bet": c.label, "tier": c.tier,
                         "p": round(c.p_model, 4), "price": round(c.a_eff, 3), "ev": round(c.ev, 3),
                         "default": f"{c.stake:.2f}" if c.accepted else "-",
                         "whitelist": f"{w.stake:.2f}" if w.accepted else ("影子 " + f"{w.shadow_stake:.2f}" if w.shadow
                                                                            else "-"),
                         "same_p_price_ev": (round(w.p_model, 6), round(w.a_eff, 6), round(w.ev, 6)) ==
                                            (round(c.p_model, 6), round(c.a_eff, 6), round(c.ev, 6)) if w.accepted
                         else "", "reason_w": w.reason if not w.accepted else ""})
    df = pd.DataFrame(rows).sort_values(["tier", "match"])
    pd.set_option("display.width", 250)
    print(f"重放扫描 {a.run}：{len(matches)} 场、{len(sig)} 个份额")
    print(df.to_string(index=False))
    n_def = sum(c.accepted for cs in base.values() for c in cs)
    n_rec = sum(c.accepted for cs in white.values() for c in cs)
    n_sh = sum(c.shadow for cs in white.values() for c in cs)
    print(f"默认配置推荐 {n_def} 注；白名单：推荐 {n_rec} 注、影子 {n_sh} 注")

    # 账本：白名单那次扫描单独写进 /tmp 的库副本（删掉其它扫描与旧账本），按真实赛果结算
    OUT.mkdir(parents=True, exist_ok=True)
    db = OUT / "ligue_poly.sqlite"
    if db.exists():
        db.unlink()
    src = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    dst = sqlite3.connect(db)
    src.backup(dst)
    src.close()
    dst.execute("DELETE FROM signals")
    dst.execute("DELETE FROM ledger")
    dst.commit()
    dst.close()
    st = Store(db)
    for (pr, pm, books, created), mk in zip(matches, white):
        for c in white[mk]:
            st.save_signal("replay-white", c, commit=False)
    st.conn.execute("UPDATE signals SET created_at=?", (sig["created_at"].iloc[0],))
    st.commit()
    hist = Engine(cfg).load_history(download=False)
    up = ledger.update(st.conn, cfg, hist, offline=True)
    print("账本更新：", json.dumps(up, ensure_ascii=False))
    rep = ledger.report(st.conn, policy="last", n_boot=1000)
    lines = []
    ledger.print_report(rep, out=lines.append)
    keep = False
    for x in lines:
        keep = keep or x.startswith("--- 推荐 vs 影子")
        if keep:
            print(x)
    sp = rep["policies"]["last"]["split"]
    print("shadow_by_reason:", {k: v.get("bets") for k, v in (sp.get("shadow_by_reason") or {}).items()})


if __name__ == "__main__":
    main()
