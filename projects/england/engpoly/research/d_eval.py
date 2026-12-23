"""D 段前向检验的评估（A12）。2026-12-14 写定，在看任何检验结果之前；按 docs/D段登记.md 第 3、5、6 节逐条实现。

纪律（登记第 4 节）：中途只看条数。默认只输出条数（各项检验的有效比赛数、各种排除的条数）；
只有某一项达到登记的样本量（或到了 2028-06-30 的期限）时才允许算它的统计量，每算一次在库里 d_eval_runs 记一行。
这个文件写定后把 sha256 追加进登记；以后要改，先在登记里追加说明。

四个 Holm 项（第 6 节“追加”）：
| id | 联赛 | 时点 | 方案 | 选项 | 样本量 |
| ELC_decision_base | 英冠 | decision | base | 胜平负“是”+ 大 2.5 | 300 场 |
| EPL_post_adj | 英超 | post_lineup | base+adj | 同上 | 200 场 |
| ELC_post_adj | 英冠 | post_lineup | base+adj | 同上 | 300 场 |
| ELC_spread_decision_base | 英冠 | decision | base | 让球 |线| = 1.5、2.5 | 300 场 |

登记没写死、这里按最自然的读法定下来的地方（都写在 docs/D段登记.md 第 7 节的追加说明里）：
- 第 3、5 节“logit 变动截在 ±0.5”只截因变量（价格的 logit 变动），自变量不截；概率先截在 0.005–0.995 再取 logit
  （第 6 节写明的口径，四项统一）；回归都带截距；单侧 p 值都按正态分布算。
- 第 3、5 节的吃单 CLV 区间也用第 6 节的自助法（按比赛聚类，2,000 次，种子 7，2.5%、97.5% 分位数）。
- “有效比赛”：排除之后至少一个选项进入收敛回归、同时有收盘价和赛果的比赛（第 6 节的口径，四项统一）；
  按开球时间排序，用前 N 场（N = 登记的样本量），数据截止到第 N 场的开球时刻。
- 收盘记录缺失（时段没跑）→ 这场比赛从检验里排除（登记第 2 节“没跑成就排除”）；收盘记录有、价差 > 4 分或只有一边报价 →
  用开球前 30 分钟内最后一条价差合格的 pre_close；都没有才排除。
- 第 3 节“按赛果的偏离项回归”按 docs/衍生盘检验计划.md 的定义：赛果对 logit(当时中间价) 和 logit(模型) − logit(当时中间价)
  做逻辑回归，按比赛聚类；“按中间价、不付费的 CLV”：同样的选项和门槛，成本 = 当时中间价、不加手续费。
  “衍生盘的结果”没有现成定义，这里不算（只报告的项，不影响判定）。
"""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from engpoly import __version__

# ---------------------------------------------------------------- 登记里写死的数值（不读配置）
SPREAD_MAX = 0.04                 # 第 3 节：价差 > 4 分排除
PRE_CLOSE_WINDOW_MIN = 30.0       # 收盘价回退：开球前 30 分钟内最后一条价差合格的 pre_close
LOGIT_CLIP = (0.005, 0.995)       # 第 6 节：概率先截在 0.005–0.995 再取 logit
DY_TRUNC = 0.5                    # 因变量（logit 变动）截在 ±0.5
FEE_RATE = 0.05                   # 成本 = 卖一 + 0.05 × 卖一 × (1 − 卖一)
BOOT_N, BOOT_SEED = 2000, 7       # 自助法：按比赛聚类，2,000 次，种子 7
ALPHA = 0.05
HOLM_ITEMS = 4                    # 第 6 节追加：Holm 范围 4 项
TEMP_ALPHA = ALPHA / HOLM_ITEMS   # 先到样本量的项用 α/4 = 0.0125 作临时参考
DEADLINE = pd.Timestamp("2028-06-30", tz="UTC")   # 到期仍不够样本：按当时样本算，标“样本不足”，仍进 Holm


@dataclass(frozen=True)
class TestSpec:
    test_id: str
    league: str
    kind: str                     # decision / post_lineup
    scheme: str                   # base / base+adj
    family: str                   # main（胜平负“是”+ 大 2.5）/ spread（让球）
    n_required: int
    edge_min: float               # 吃单：模型概率 − 成本 ≥ edge_min
    ev_min: float = 0.04          # (模型概率 − 成本) ÷ 成本 ≥ 0.04
    bet_spread_max: float = SPREAD_MAX   # 吃单时点价差上限（第 5 节 4 分；第 6 节 10 分）
    min_bets: int = 0             # 第 6 节 (b)：注数 ≥ 100 才判定
    description: str = ""


TESTS: dict[str, TestSpec] = {t.test_id: t for t in (
    TestSpec("ELC_decision_base", "ELC", "decision", "base", "main", 300, 0.025,
             description="英冠决策时点 base（第 5 节）：胜平负“是”+ 大 2.5"),
    TestSpec("EPL_post_adj", "EPL", "post_lineup", "base+adj", "main", 200, 0.025,
             description="英超首发后 base+adj（第 3、5 节）"),
    TestSpec("ELC_post_adj", "ELC", "post_lineup", "base+adj", "main", 300, 0.025,
             description="英冠首发后 base+adj（第 3、5 节）"),
    TestSpec("ELC_spread_decision_base", "ELC", "decision", "base", "spread", 300, 0.030, bet_spread_max=0.10,
             min_bets=100, description="英冠让球决策时点 base（第 6 节）：|线| = 1.5、2.5"),
)}

RUNS_TABLE = """CREATE TABLE IF NOT EXISTS d_eval_runs (
    created_utc TEXT, test_id TEXT, scheme TEXT, league TEXT, kind TEXT, n_matches INTEGER, n_required INTEGER,
    status TEXT, code_sha256 TEXT, result TEXT)"""


# ---------------------------------------------------------------- 统计工具
def _logit(p) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=float), *LOGIT_CLIP)
    return np.log(q / (1 - q))


def ols_cr1(y, x, groups) -> dict:
    """带截距的最小二乘，按组聚类的稳健标准误（CR1：G/(G−1) × (N−1)/(N−K) 的小样本修正）。"""
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones(len(y)), np.asarray(x, dtype=float)])
    g = pd.factorize(pd.Series(list(groups)))[0]
    n, k = X.shape
    G = int(g.max()) + 1 if n else 0
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    u = y - X @ beta
    S = np.zeros((G, k))
    np.add.at(S, g, X * u[:, None])
    meat = S.T @ S
    c = (G / (G - 1)) * ((n - 1) / (n - k)) if G > 1 and n > k else float("nan")
    V = c * xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.diag(V))
    return {"intercept": float(beta[0]), "slope": float(beta[1]), "se_intercept": float(se[0]), "se": float(se[1]),
            "n_obs": int(n), "n_clusters": G}


def one_sided_p(slope: float, se: float) -> float:
    """H1：斜率 > 0，正态近似。"""
    if not (se > 0) or math.isnan(se):
        return float("nan")
    return 0.5 * math.erfc((slope / se) / math.sqrt(2))


def cluster_boot_mean(values, groups, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """均值 = 总和 ÷ 个数；按组（比赛）有放回抽样 n_boot 次，取 2.5%、97.5% 分位数。"""
    s = pd.DataFrame({"v": np.asarray(values, dtype=float), "g": list(groups)})
    if s.empty:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "n_clusters": 0}
    agg = s.groupby("g", sort=False)["v"].agg(["sum", "count"])
    sums, cnts = agg["sum"].to_numpy(), agg["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(agg), size=(n_boot, len(agg)))
    means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return {"mean": float(sums.sum() / cnts.sum()), "lo": float(np.quantile(means, 0.025)),
            "hi": float(np.quantile(means, 0.975)), "se_boot": float(np.std(means, ddof=1)),
            "n": int(cnts.sum()), "n_clusters": int(len(agg))}


def logit_cluster(y, X, groups) -> dict:
    """逻辑回归（牛顿法）+ 按组聚类的稳健标准误。只用于只报告的偏离项回归。"""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-(X @ beta)))
        H = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = 1 / (1 + np.exp(-(X @ beta)))
    Hinv = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    g = pd.factorize(pd.Series(list(groups)))[0]
    S = np.zeros((int(g.max()) + 1, X.shape[1]))
    np.add.at(S, g, X * (y - p)[:, None])
    se = np.sqrt(np.diag(Hinv @ (S.T @ S) @ Hinv))
    return {"coef": [float(b) for b in beta], "se": [float(s) for s in se]}


def holm(pvals: dict[str, float], alpha: float = ALPHA) -> dict[str, dict]:
    """Holm 逐步校正：按 p 从小到大，第 i 个（从 0 数）和 alpha / (m − i) 比，一旦不显著后面都不显著。"""
    items = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out, still = {}, True
    adj_max = 0.0
    for i, (k, p) in enumerate(items):
        thr = alpha / (m - i)
        adj_max = max(adj_max, min(1.0, (m - i) * p))
        sig = still and p <= thr
        still = sig
        out[k] = {"p": p, "threshold": thr, "p_holm": adj_max, "significant": bool(sig)}
    return out


def taker_cost(ask) -> np.ndarray:
    a = np.asarray(ask, dtype=float)
    return a + FEE_RATE * a * (1 - a)


def spread_market_key(match_key: str, side: str, line: float) -> tuple:
    """让球配对（第 6 节）：（主队，−L）和（客队，+L）是同一个市场的两面，（客队，−L）和（主队，+L）是另一个。
    市场用“负让球那一面的球队 + |L|”标识。"""
    other = {"home": "away", "away": "home"}
    neg_side = side if float(line) < 0 else other[str(side)]
    return (str(match_key), neg_side, abs(float(line)))


def settle(sel_kind: str, side, line, hg: int, ag: int) -> float:
    if sel_kind == "home_win":
        return float(hg > ag)
    if sel_kind == "draw":
        return float(hg == ag)
    if sel_kind == "away_win":
        return float(hg < ag)
    if sel_kind == "total_over":
        return float(hg + ag > float(line))
    if sel_kind == "spread":
        own, opp = (hg, ag) if side == "home" else (ag, hg)
        return float(own + float(line) > opp)
    raise ValueError(sel_kind)


# ---------------------------------------------------------------- 数据
class _ReadOnly:
    def __init__(self, path):
        self.path = Path(path)

    def query(self, sql: str, params=()) -> pd.DataFrame:
        con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        try:
            return pd.read_sql_query(sql, con, params=tuple(params))
        finally:
            con.close()


def open_readonly(path) -> _ReadOnly:
    return _ReadOnly(path)


def _utc(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce")


def _mid_spread(df: pd.DataFrame) -> pd.DataFrame:
    bid, ask = pd.to_numeric(df["bid"], errors="coerce"), pd.to_numeric(df["ask"], errors="coerce")
    return df.assign(bid=bid, ask=ask, mid=(bid + ask) / 2, spread=ask - bid)


def in_current_sample(code_version, version: str = __version__) -> bool:
    """这条预测属不属于当前样本。主版本号（“+”前面）一变就是新样本，旧版本记下的预测不混进来；
    “+”后面的代码指纹只用来查是哪份代码。没有版本的记录（测试里的合成数据）算当前样本。"""
    return code_version is None or code_version != code_version or str(code_version).split("+", 1)[0] == version


def load_records(db, *, all_versions: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = ("record_id, created_utc, kind, scheme, league, match_key, home, away, kickoff_utc, kickoff_source, "
            "token_id, family, sel_kind, sel_side, sel_line, p_model, bid, ask, code_version")
    recs = db.query(f"SELECT {cols} FROM shadow_records")
    if not all_versions and len(recs):         # 收盘价是市场的，哪个版本记的都能用；预测只用当前样本的
        recs = recs[(recs["kind"].isin(["close", "pre_close"])) | recs["code_version"].map(in_current_sample).astype(bool)]
    res = db.query("SELECT match_key, hg, ag FROM shadow_results")
    recs = _mid_spread(recs).assign(t=lambda d: _utc(d["created_utc"]), ko=lambda d: _utc(d["kickoff_utc"]),
                                    sel_line=lambda d: pd.to_numeric(d["sel_line"], errors="coerce"),
                                    p_model=lambda d: pd.to_numeric(d["p_model"], errors="coerce"))
    return recs, res


def _option_mask(df: pd.DataFrame, family: str) -> pd.Series:
    if family == "main":
        return (((df["family"] == "moneyline") & df["sel_kind"].isin(["home_win", "draw", "away_win"]))
                | ((df["family"] == "totals") & (df["sel_kind"] == "total_over") & ((df["sel_line"] - 2.5).abs() < 1e-9)))
    if family == "spread":
        return (df["family"] == "spreads") & (df["sel_kind"] == "spread") & df["sel_line"].abs().isin([1.5, 2.5])
    raise ValueError(family)


def closing_prices(recs: pd.DataFrame) -> pd.DataFrame:
    """每个代币的收盘价（第 3 节）：close 记录价差 ≤ 4 分 → 它的中间价；否则开球前 30 分钟内最后一条价差合格的
    pre_close；都没有为空。没有 close 记录的代币不在结果里（时段没跑，排除）。"""
    close = recs[recs["kind"] == "close"].sort_values("t").groupby("token_id").tail(1)
    pre = recs[recs["kind"] == "pre_close"]
    pre_ok = pre[pre["spread"].notna() & (pre["spread"] <= SPREAD_MAX + 1e-9) & (pre["t"] < pre["ko"])
                 & (pre["t"] >= pre["ko"] - pd.Timedelta(minutes=PRE_CLOSE_WINDOW_MIN))]
    last_pre = pre_ok.sort_values("t").groupby("token_id").tail(1).set_index("token_id")
    rows = []
    for r in close.itertuples():
        late = bool(pd.notna(r.t) and pd.notna(r.ko) and r.t >= r.ko)
        if pd.notna(r.spread) and r.spread <= SPREAD_MAX + 1e-9:
            rows.append((r.token_id, r.match_key, float(r.mid), "close", late))
        elif r.token_id in last_pre.index:
            rows.append((r.token_id, r.match_key, float(last_pre.loc[r.token_id, "mid"]), "pre_close", late))
        else:
            rows.append((r.token_id, r.match_key, None, "too_wide", late))
    return pd.DataFrame(rows, columns=["token_id", "match_key", "p_close", "close_src", "close_late"])


@dataclass
class Panel:
    spec: TestSpec
    rows: pd.DataFrame                    # 进入收敛回归的代币
    bet_rows: pd.DataFrame                # 吃单 CLV 的候选代币（价差规则不同，第 6 节）
    counts: dict = field(default_factory=dict)
    valid_matches: list = field(default_factory=list)


def build_panel(recs: pd.DataFrame, res: pd.DataFrame, spec: TestSpec, scheme: str | None = None) -> Panel:
    """按登记口径筛选、排除并计数。不涉及任何检验统计量（只用到“有没有赛果”，不用赛果的值）。"""
    scheme = scheme or spec.scheme
    base = recs[(recs["kind"] == spec.kind) & (recs["scheme"] == scheme) & (recs["league"] == spec.league)]
    base = base[_option_mask(base, spec.family)].copy()
    c: dict = {"matches_recorded": int(base["match_key"].nunique()), "tokens_recorded": int(len(base))}
    if spec.kind == "decision" and spec.family == "spread":
        all_dec = recs[(recs["kind"] == "decision") & (recs["scheme"] == scheme) & (recs["league"] == spec.league)]
        c["decision_matches_all"] = int(all_dec["match_key"].nunique())
        c["open_ratio"] = (c["matches_recorded"] / c["decision_matches_all"]) if c["decision_matches_all"] else None
    bad_src = base["kickoff_source"].fillna("") != "fixtures"
    c["excl_kickoff_source_tokens"] = int(bad_src.sum())
    c["excl_kickoff_source_matches"] = int(base.loc[bad_src, "match_key"].nunique())
    base = base[~bad_src]
    cp = closing_prices(recs[recs["league"] == spec.league])
    base = base.merge(cp[["token_id", "p_close", "close_src", "close_late"]], on="token_id", how="left")
    no_close = base["close_src"].isna()
    c["excl_no_close_record_tokens"] = int(no_close.sum())
    late = base["close_late"].fillna(False).astype(bool)
    c["excl_close_not_before_kickoff_tokens"] = int((~no_close & late).sum())
    wide = base["close_src"] == "too_wide"
    c["excl_close_too_wide_tokens"] = int((~late & wide).sum())
    c["close_from_pre_close_tokens"] = int(((base["close_src"] == "pre_close") & ~late).sum())
    base = base[~no_close & ~late & ~wide]
    have = set(res["match_key"])
    no_res = ~base["match_key"].isin(have)
    c["excl_no_result_tokens"] = int(no_res.sum())
    c["excl_no_result_matches"] = int(base.loc[no_res, "match_key"].nunique())
    base = base[~no_res].merge(res, on="match_key", how="left")
    mid_ok = base["mid"].between(0.05, 0.95)
    if spec.family == "spread":                         # 第 6 节：另外排除决策时点中间价不在 0.05–0.95 的代币
        c["excl_mid_outside_tokens"] = int((~mid_ok & base["mid"].notna()).sum())
        base = base[mid_ok | base["mid"].isna()]
    reg = base[base["spread"].notna() & (base["spread"] <= SPREAD_MAX + 1e-9)]
    c["excl_spread_gt_4c_tokens"] = int(len(base) - len(reg))
    if spec.family == "spread":                         # (a) 每个市场只用负让球那一面
        reg = reg[reg["sel_line"] < 0]
    reg = reg[reg["p_model"].notna()]
    order = reg.groupby("match_key")["ko"].min().sort_values()
    valid = list(order.index)
    c["valid_matches"] = len(valid)
    c["n_required"] = spec.n_required
    c["reached"] = len(valid) >= spec.n_required
    use = valid[:spec.n_required]                        # 只用前 N 场有效比赛（数据截止到第 N 场的开球时刻）
    bets = base[base["spread"].notna() & (base["spread"] <= spec.bet_spread_max + 1e-9) & base["p_model"].notna()]
    if spec.family == "main":
        bets = bets[bets["mid"].between(0.05, 0.95)]
    bets = bets[bets["match_key"].isin(use)]
    reg = reg[reg["match_key"].isin(use)]
    return Panel(spec, reg.reset_index(drop=True), bets.reset_index(drop=True), c, use)


def taker_bets(p: Panel) -> pd.DataFrame:
    """吃单规则（第 5 节 / 第 6 节 (b)）：模型概率 − 成本 ≥ 门槛、(模型 − 成本) ÷ 成本 ≥ 0.04；每个选项最多一注 1 股。
    让球：同一市场两面都满足时只取“模型概率 − 成本”大的一面。"""
    b = p.bet_rows.copy()
    if b.empty:
        return b.assign(cost=pd.Series(dtype=float), edge=pd.Series(dtype=float), clv=pd.Series(dtype=float))
    b["cost"] = taker_cost(b["ask"])
    b["edge"] = b["p_model"] - b["cost"]
    b = b[(b["edge"] >= p.spec.edge_min - 1e-12) & (b["edge"] / b["cost"] >= p.spec.ev_min - 1e-12)]
    if p.spec.family == "spread" and len(b):
        b = b.assign(mkt=[spread_market_key(m, s, l) for m, s, l in zip(b["match_key"], b["sel_side"], b["sel_line"])])
        b = b.sort_values("edge", ascending=False).drop_duplicates("mkt").drop(columns="mkt")
    b = b.drop_duplicates(["match_key", "token_id"])
    b["clv"] = b["p_close"] - b["cost"]
    return b


def convergence(rows: pd.DataFrame, model_col: str = "p_model") -> dict:
    d = rows.dropna(subset=[model_col, "mid", "p_close"])
    if len(d) < 3 or d["match_key"].nunique() < 2:
        return {"slope": None, "se": None, "p_one_sided": None, "n_obs": int(len(d))}
    lp = _logit(d["mid"])
    y = np.clip(_logit(d["p_close"]) - lp, -DY_TRUNC, DY_TRUNC)      # 只截因变量
    x = _logit(d[model_col]) - lp                                    # 自变量不截
    r = ols_cr1(y, x, d["match_key"])
    r["p_one_sided"] = one_sided_p(r["slope"], r["se"])
    return r


# ---------------------------------------------------------------- 对外：条数模式 / 评估模式
def counts(db, tests: list[str] | None = None) -> dict:
    """条数模式（默认）：每一项的有效比赛数、登记样本量、各种排除的条数。不算任何统计量，不写库。"""
    recs, res = load_records(db)
    return {tid: build_panel(recs, res, TESTS[tid]).counts for tid in (tests or list(TESTS))}


def format_counts(c: dict) -> str:
    lines = []
    for tid, v in c.items():
        lines.append(f"[{tid}] {TESTS[tid].description}")
        lines.append(f"  有效比赛 {v['valid_matches']} / {v['n_required']}（{'已到样本量' if v['reached'] else '未到'}）；"
                     f"有记录的比赛 {v['matches_recorded']} 场、代币 {v['tokens_recorded']} 个")
        ex = {k: val for k, val in v.items() if k.startswith(("excl_", "close_from", "open_ratio", "decision_matches"))}
        lines.append("  " + "；".join(f"{k}={('%.3f' % val) if isinstance(val, float) else val}" for k, val in ex.items()))
    return "\n".join(lines)


class SampleNotReached(RuntimeError):
    pass


def code_sha256() -> str:
    import hashlib
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def evaluate(db, test_id: str, *, writer=None, now: pd.Timestamp | None = None, placebo: pd.DataFrame | None = None) -> dict:
    """一项检验的统计量。没到登记样本量（也没到 2028-06-30）时拒绝计算（SampleNotReached）。
    writer：可写的 engpoly.storage.DB；每算一次在 d_eval_runs 记一行（时间、方案、样本量）。"""
    spec = TESTS[test_id]
    now = now or pd.Timestamp.now(tz="UTC")
    recs, res = load_records(db)
    p = build_panel(recs, res, spec)
    status = "sample_reached" if p.counts["reached"] else ("deadline_insufficient" if now >= DEADLINE else None)
    if status is None:
        raise SampleNotReached(f"{test_id}：有效比赛 {p.counts['valid_matches']} < {spec.n_required}，中途不看结果（登记第 4 节）")
    out: dict = {"test_id": test_id, "status": status, "counts": p.counts, "n_matches": len(p.valid_matches)}
    rows = p.rows.assign(y=[settle(k, s, l, int(h), int(a)) for k, s, l, h, a in
                            zip(p.rows["sel_kind"], p.rows["sel_side"], p.rows["sel_line"], p.rows["hg"], p.rows["ag"])]) \
        if len(p.rows) else p.rows.assign(y=pd.Series(dtype=float))
    out["convergence"] = convergence(rows)
    bets = taker_bets(p)
    boot = cluster_boot_mean(bets["clv"], bets["match_key"])
    out["taker_clv"] = boot
    clv_ok = boot["lo"] is not None and boot["lo"] > 0 and boot["n"] >= spec.min_bets
    out["clv_condition"] = bool(clv_ok)
    if spec.min_bets and boot["n"] < spec.min_bets:
        out["clv_note"] = f"注数 {boot['n']} < {spec.min_bets}：(b) 不作判定，本项结论为“未认定”"
    pv = out["convergence"]["p_one_sided"]
    out["temp_reference"] = {"alpha_over_4": TEMP_ALPHA, "p": pv,
                             "below": bool(pv is not None and pv <= TEMP_ALPHA)}
    # ---- 只报告
    rep: dict = {}
    if spec.kind == "post_lineup":                    # 安慰剂：同一场比赛 decision 记录的中间价当“模型”
        dec = recs[(recs["kind"] == "decision") & (recs["scheme"] == spec.scheme)][["token_id", "mid"]] \
            .drop_duplicates("token_id").rename(columns={"mid": "p_placebo"})
        rep["placebo"] = convergence(rows.merge(dec, on="token_id", how="left"), "p_placebo")
    elif placebo is not None and len(placebo):        # 决策时点：决策时点 6 小时前的 PM 价格当“模型”
        pl = placebo[["token_id", "price"]].rename(columns={"price": "p_placebo"})
        rep["placebo"] = convergence(rows.merge(pl, on="token_id", how="left"), "p_placebo")
    else:
        rep["placebo"] = "没有决策时点 6 小时前的价格（scripts/d_placebo_prices.py 取）"
    if len(rows) and rows["match_key"].nunique() >= 2:
        lp = _logit(rows["mid"])
        X = np.column_stack([np.ones(len(rows)), lp, _logit(rows["p_model"]) - lp])
        try:
            rep["outcome_deviation_logit"] = logit_cluster(rows["y"], X, rows["match_key"])
        except np.linalg.LinAlgError:
            rep["outcome_deviation_logit"] = None
    mb = p.bet_rows.copy()
    if len(mb):                                        # 按中间价、不付费
        mb = mb.assign(cost=mb["mid"], edge=mb["p_model"] - mb["mid"])
        mb = mb[(mb["edge"] >= spec.edge_min - 1e-12) & (mb["edge"] / mb["cost"] >= spec.ev_min - 1e-12)]
        rep["mid_no_fee_clv"] = cluster_boot_mean(mb["p_close"] - mb["mid"], mb["match_key"])
    if len(bets):
        yb = [settle(k, s, l, int(h), int(a)) for k, s, l, h, a in
              zip(bets["sel_kind"], bets["sel_side"], bets["sel_line"], bets["hg"], bets["ag"])]
        rep["return_by_result"] = cluster_boot_mean(np.asarray(yb) - bets["cost"].to_numpy(), bets["match_key"])
    if spec.family == "spread":
        rep["by_line"] = {str(L): convergence(rows[rows["sel_line"].abs() == L]) for L in (1.5, 2.5)}
    if spec.kind == "post_lineup":                    # base 方案的结果（同样口径）
        pb = build_panel(recs, res, spec, scheme="base")
        rep["base_scheme"] = {"convergence": convergence(pb.rows), "n_matches": len(pb.valid_matches)}
    out["report_only"] = rep
    if writer is not None:
        writer.execute(RUNS_TABLE)
        writer.insert_rows("d_eval_runs", [{"created_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "test_id": test_id,
                                            "scheme": spec.scheme, "league": spec.league, "kind": spec.kind,
                                            "n_matches": len(p.valid_matches), "n_required": spec.n_required,
                                            "status": status, "code_sha256": code_sha256(),
                                            "result": json.dumps(_jsonable(out), ensure_ascii=False)}])
    return out


def final_holm(results: dict[str, dict]) -> dict:
    """四项都有 p 值（到样本量或到期）后一次性做 Holm；少于四项时不做（先到的只看 α/4 的临时参考）。"""
    if set(results) != set(TESTS):
        raise SampleNotReached(f"Holm 要四项都到样本量后一次性做：现在只有 {sorted(results)}")
    pv = {k: v["convergence"]["p_one_sided"] for k, v in results.items()}
    h = holm({k: (1.0 if p is None or math.isnan(p) else p) for k, p in pv.items()})
    return {k: {**h[k], "slope_significant": h[k]["significant"], "clv_condition": results[k]["clv_condition"],
                "conclusion": "认定" if (h[k]["significant"] and results[k]["clv_condition"]) else "未认定"}
            for k in results}


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and math.isnan(o):
        return None
    return o


def main(argv: list[str] | None = None) -> int:
    """命令行：python3 -m engpoly.research.d_eval [--db 路径] [--json]（只有条数模式）。"""
    import argparse

    from engpoly.config import load_settings

    ap = argparse.ArgumentParser(description="D 段评估：条数模式（只读）")
    ap.add_argument("--db", default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_settings(None)
    path = a.db or str(cfg.root / cfg.get("db_path", "data/engpoly.db"))
    c = counts(open_readonly(path))
    print(json.dumps(_jsonable(c), ensure_ascii=False, indent=1) if a.json else format_counts(c))
    print(f"\nd_eval.py sha256 {code_sha256()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def load_placebo(dir_path) -> pd.DataFrame:
    """scripts/d_placebo_prices.py 存的“决策时点 6 小时前”的价格（每场一个 CSV），只要 status = ok 的。"""
    files = sorted(Path(dir_path).glob("*.csv")) if Path(dir_path).exists() else []
    if not files:
        return pd.DataFrame(columns=["token_id", "price"])
    df = pd.concat([pd.read_csv(p, dtype={"token_id": str}) for p in files], ignore_index=True)
    return df[df["status"] == "ok"][["token_id", "price"]].reset_index(drop=True)
