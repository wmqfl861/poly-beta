"""完整链路回测（evaluate --full）：和正式扫描同一条链路产出逐场概率表，作为一切模型改动的统一验收工具（审计 P0-7、E0）。

链路（与 Engine.predict 相同，只是每个日期都只用当时之前的数据）：
  统计核心逐周前推（model/residual.oos_core_predictions）→ 修正层按赛季前推（第 s 季的梯度提升树只用 s 季之前的
  比赛训练，特征同 model/features.all_features）→ 联赛风格校准（model.style）→ 红牌混合 → 比分矩阵 → 各盘口概率。

- 博彩赔率只出现在评估里（log loss 对照、下注模拟的入场价与 CLV），不进任何概率（硬约束 1）；
- 结果存 data/eval/<tag>.pkl（逐场表 + 汇总）与 <tag>.json（汇总），--compare <tag> 做逐场配对比较；
- 核心前推（两个联赛约 3 分钟）按"核心配置 + 核心代码 + 历史数据 + 身价表"的指纹缓存在 data/eval/cache/：
  只改修正层或特征（例如 WP-8）时不必重跑；
- 区间：按比赛聚类的 bootstrap 95% 区间（默认 4,000 次）；
- 分期（E0）：开发期 2016-17 ~ 2021-22；验证期 2022-23 ~ 2024-25；近期 2025-26 起；"检验期"= 2022-23 起
  （审计基线数字的口径）。验证期已被看过多次，只作一致性检查；真正干净的样本外只有前向账本。
"""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import model_lab as ml

log = logging.getLogger(__name__)

CORE_CACHE_VERSION = 3  # 缓存格式变了就加一（v3：按联赛分别缓存，改一个联赛的设定不必重算另一个）
FIRST_SEASON = 2016  # 修正层按赛季前推的第一个检验赛季（之前 3 个赛季只作训练）
N_BOOT = 4000
PERIODS = {"dev": (2016, 2021), "val": (2022, 2024), "recent": (2025, 9999), "test": (2022, 9999)}
EDGE_BUCKETS = ((0.03, 0.05, "3-5pp"), (0.05, 0.08, "5-8pp"), (0.08, 0.12, "8-12pp"), (0.12, 9.9, ">=12pp"))
KEYS = ["league", "date", "home", "away"]
TIER_OF_GROUP = {"ou25": "A", "1x2": "B", "ah": "C"}
# 逐场表里保留的列（评估用的赔率公平价与来源 + 模型输出）
KEEP = (["league", "season", "date", "home", "away", "hg", "ag", "ah_line_open", "ah_line_close"]
        + [f"{p}_{c}" for p in ("open", "close") for c in ("ph", "pd", "pa", "po25", "pahh")]
        + [f"{p}_{c}_src" for p in ("open", "close") for c in ("h", "o25", "ahh")])
MODEL_COLS = ["lam_core", "mu_core", "rho", "mult_home", "mult_away", "lam", "mu", "p_red_h", "p_red_a", "red_league",
              "p_h", "p_d", "p_a", "p_o25", "p_btts", "p_ahh_open", "p_ahh_close"]


def eval_dir(cfg: dict) -> Path:
    return Path(cfg["data_dir"]) / "eval"


# ---------------------------------------------------------------- 指纹与缓存
def _sha(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode())
    return h.hexdigest()[:16]


def frame_fingerprint(df: pd.DataFrame | None, cols=None) -> str:
    if df is None or len(df) == 0:
        return "none"
    d = df[[c for c in (cols or df.columns) if c in df]]
    return _sha(pd.util.hash_pandas_object(d, index=False).to_numpy().tobytes(), ",".join(d.columns))


HIST_COLS = ["league", "season", "date", "home", "away", "hg", "ag", "hs", "as_", "hst", "ast", "hc", "ac", "hxg", "axg",
             "hy", "ay", "hr", "ar"]


def league_split_key(split: dict | None, league: str | None) -> dict | None:
    """缓存键里该联赛用到的核心设定：本联赛的 split；任一子模型开了 carry_beta（E1）时另含另一个联赛的设定
    （跨联赛评级按那个联赛自己的子模型拟合）。league=None：两个联赛全部（旧口径）。"""
    split = split or {}
    if league is None:
        return split
    sc = split.get(league)
    out = {league: sc}
    if any(float((sc or {}).get(sub, {}).get("carry_beta") or 0) > 0 for sub in ("sup", "tot")):
        other = "F2" if league == "F1" else "F1"
        out[other] = split.get(other)
    return out


def core_cache_key(cfg: dict, hist: pd.DataFrame, values: pd.DataFrame | None, start, league: str | None = None) -> str:
    """核心前推的缓存键：核心配置（league 给定时只含该联赛用到的部分）+ 训练起点 + 红牌参数 + 相关源代码 + 历史数据 + 身价表。"""
    from ..model import cards, core, dixon_coles, residual

    mc = cfg["model"]
    blob = json.dumps({"split": league_split_key(mc.get("split"), league), "league": league,
                       "xg_history": mc.get("xg_history"), "start": str(start),
                       "red": mc.get("red_card"), "max_goals": mc.get("max_goals")}, sort_keys=True, default=str)
    code = "".join(inspect.getsource(m) for m in (core, dixon_coles, cards)) + inspect.getsource(
        residual.oos_core_predictions) + inspect.getsource(residual.relative_values)
    # 身价表只通过身价先验（value_beta ≠ 0）进入统计核心：该联赛（及开了 carry_beta 时另一个联赛）都不用身价时不进键
    uses_values = league is None or any(
        any(float(x) for x in ((sc or {}).get(sub) or {}).get("value_beta") or (0, 0))
        for sc in league_split_key(mc.get("split"), league).values() for sub in ("sup", "tot"))
    return _sha(blob, code, frame_fingerprint(hist, HIST_COLS), frame_fingerprint(values) if uses_values else "unused")


def _red_params(cfg: dict):
    from ..model.cards import RedCardParams

    rc = cfg["model"].get("red_card") or {}
    if not rc.get("enabled", True):
        return None
    return RedCardParams(k_own=rc.get("k_own", 0.85), k_opp=rc.get("k_opp", 1.45))


def _core_one(args) -> pd.DataFrame:
    """（子进程里跑一个联赛）统计核心逐周前推。"""
    hist, split_cfg, values, start, league, red, refit_days = args
    from ..model.residual import oos_core_predictions

    def progress(lg, d, _seen={}):  # noqa: B006 — 每年打印一次进度
        if _seen.get(lg) != d.year:
            _seen[lg] = d.year
            print(f"  核心前推 {lg} {d.date()}", flush=True)

    return oos_core_predictions(hist, split_cfg, values, start, leagues=(league,), progress=progress, red=red,
                                refit_days=refit_days)


def core_walk_forward(cfg: dict, hist: pd.DataFrame, values: pd.DataFrame | None, start, jobs: int = 1,
                      use_cache: bool = True, refit_days: int = 7) -> tuple[pd.DataFrame, dict]:
    """统计核心逐周前推（两个联赛，jobs=2 时并行），返回 (按 hist 索引的 lam/mu/rho/红牌概率表, 说明)。
    refit_days：每隔几天重拟合一次（正式口径 7；测试可放大以加快）。
    每个联赛单独缓存（键只含该联赛用到的设定）：只改一个联赛的实验不必重算另一个。"""
    leagues = [lg for lg in cfg["leagues"] if (cfg["model"].get("split") or {}).get(lg)]
    red = _red_params(cfg)
    cols = ["lam", "mu", "rho", "p_red_h", "p_red_a", "red_league"]
    keys, paths, parts, todo = {}, {}, {}, []
    for lg in leagues:
        keys[lg] = core_cache_key(cfg, hist, values, start, league=lg) + f"_{lg}_{int(refit_days)}_v{CORE_CACHE_VERSION}"
        paths[lg] = eval_dir(cfg) / "cache" / f"core_{keys[lg]}.pkl"
        if use_cache and paths[lg].exists():
            try:
                parts[lg] = pd.read_pickle(paths[lg])
                continue
            except Exception as e:  # noqa: BLE001
                log.warning("核心前推缓存读取失败，重算：%s", e)
        todo.append(lg)
    tasks = [(hist, cfg["model"]["split"], values, start, lg, red, refit_days) for lg in todo]
    if jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(jobs, len(tasks))) as ex:
            done = list(ex.map(_core_one, tasks))
    else:
        done = [_core_one(t) for t in tasks]
    for lg, part in zip(todo, done):
        part = part.reindex(columns=cols)
        paths[lg].parent.mkdir(parents=True, exist_ok=True)
        part.to_pickle(paths[lg])
        parts[lg] = part
    # 联赛按 cfg 顺序成块、块内按前推顺序（与 train_from_history 相同；WP-22 起修正层训练先规范排序，行序已不影响结果）
    core = pd.concat([parts[lg].reindex(columns=cols) for lg in leagues])
    cache = "hit" if not todo else ("miss" if len(todo) == len(leagues) else "partial")
    return core, {"cache": cache, "key": "+".join(keys[lg] for lg in leagues), "computed": todo}


# ---------------------------------------------------------------- 修正层按赛季前推
def residual_forward(rows: pd.DataFrame, first_season: int = FIRST_SEASON, params: dict | None = None,
                     min_train: int = 1000) -> tuple[pd.DataFrame, dict]:
    """第 s 季的乘数来自只用 s 季之前的比赛训练的梯度提升树（与 residual.train 同一套特征、参数与截断）。

    rows：每场一行（league/season/date/hg/ag、核心 lam/mu、特征列）。返回 (mult_home/mult_away 表, 每季的训练说明)。"""
    from ..model.residual import train

    out = pd.DataFrame(np.nan, index=rows.index, columns=["mult_home", "mult_away"])
    info = {}
    played = rows.dropna(subset=["hg", "ag", "lam", "mu"])
    for ss in sorted(int(s) for s in rows["season"].unique() if s >= first_season):
        tr = played[played["season"] < ss]
        te = rows[(rows["season"] == ss)].dropna(subset=["lam", "mu"])
        if len(tr) < min_train or te.empty:
            continue
        m = train(tr, params)
        mult = m.multipliers(te)
        out.loc[mult.index, "mult_home"] = mult["mult_home"].to_numpy()
        out.loc[mult.index, "mult_away"] = mult["mult_away"].to_numpy()
        info[ss] = {"train_matches": int(len(tr)), "train_until": m.trained_until, "test_matches": int(len(te)),
                    "mean_mult": round(float(np.r_[mult["mult_home"], mult["mult_away"]].mean()), 4)}
    return out, info


# ---------------------------------------------------------------- 定价（与 Engine.predict 同一顺序）
def price_rows(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """核心 λ/μ × 修正层乘数 → 风格校准 → 红牌混合 → 各盘口概率。df 需要 lam_core、mu_core、rho、mult_*、红牌概率列。"""
    from ..model.cards import red_card_mixture_matrix
    from ..model.core import apply_style
    from ..model.markets import MarketPricer, score_matrix

    mc = cfg["model"]
    styles = (mc.get("style") or {}) if str(mc.get("core", "split")) == "split" else {}
    red = _red_params(cfg)
    n = int(mc.get("max_goals", 10))
    rows = []
    for r in df.itertuples():
        lam = r.lam_core * (r.mult_home if np.isfinite(r.mult_home) else 1.0)
        mu = r.mu_core * (r.mult_away if np.isfinite(r.mult_away) else 1.0)
        lam, mu = apply_style(lam, mu, styles.get(r.league))
        if red is not None and np.isfinite(r.p_red_h) and np.isfinite(r.red_league):
            P = red_card_mixture_matrix(lam, mu, r.rho, r.p_red_h, r.p_red_a, r.red_league, red, n)
        else:
            P = score_matrix(lam, mu, r.rho, n)
        pr = MarketPricer(P)
        d = {"lam": lam, "mu": mu, "p_h": pr.home_win, "p_d": pr.draw, "p_a": pr.away_win, "p_o25": pr.total_over(2.5),
             "p_btts": pr.btts_yes, "p_ahh_open": np.nan, "p_ahh_close": np.nan}
        for pre in ("open", "close"):
            line = getattr(r, f"ah_line_{pre}", np.nan)
            if line is not None and np.isfinite(line):
                d[f"p_ahh_{pre}"] = ml.ah_fair_home(P, float(line))
        rows.append(d)
    return pd.DataFrame(rows, index=df.index)


# ---------------------------------------------------------------- 主流程
def ml_odds_columns() -> list[str]:
    return ([f"{p}_{c}" for p in ("open", "close") for c in ("h", "d", "a", "o25", "u25", "ahh", "aha")]
            + ["ah_line_open", "ah_line_close"])


def git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parent,
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def full_table(cfg: dict, hist: pd.DataFrame, other: pd.DataFrame | None, values: pd.DataFrame | None,
               jobs: int = 1, use_cache: bool = True, first_season: int = FIRST_SEASON,
               progress=print, refit_days: int = 7, min_train: int = 1000,
               core_values: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """完整链路的逐场表（first_season 起、有核心预测的比赛）与运行说明。
    core_values：只给统计核心（身价先验）用的身价表，修正层特征仍用 values（研究用，如审计 E8 模拟"升班马没有身价"）；
    None = 两处都用 values（正式口径）。"""
    from ..model.features import all_features

    rc = cfg["model"].get("residual") or {}
    start = pd.Timestamp(rc.get("train_start", "2013-08-01"))
    meta: dict = {"stage_seconds": {}}
    t = time.time()
    core, cinfo = core_walk_forward(cfg, hist, values if core_values is None else core_values, start, jobs=jobs,
                                    use_cache=use_cache, refit_days=refit_days)
    meta["core"] = cinfo
    meta["stage_seconds"]["core"] = round(time.time() - t, 1)
    progress(f"统计核心前推：{len(core)} 场（缓存 {cinfo['cache']}，{meta['stage_seconds']['core']} 秒）")
    t = time.time()
    feats = all_features(hist, other, values)
    meta["stage_seconds"]["features"] = round(time.time() - t, 1)
    rows = hist.loc[core.index].join(core).join(feats, rsuffix="_f")
    t = time.time()
    mult, rinfo = residual_forward(rows, first_season=first_season, min_train=min_train)
    meta["residual"] = rinfo
    meta["stage_seconds"]["residual"] = round(time.time() - t, 1)
    progress(f"修正层按赛季前推：{len(rinfo)} 个检验赛季（{meta['stage_seconds']['residual']} 秒）")
    keep = rows[rows["season"] >= first_season].index.intersection(mult.dropna().index)
    if not len(keep):
        raise ValueError("完整链路回测没有可用的比赛（修正层没有可训练的赛季？）")
    src = hist.loc[keep].copy()
    for c in ml_odds_columns():  # 没有某类赔率（合成数据、老赛季）时补空列，评估里自然跳过
        if c not in src:
            src[c] = np.nan
    fair = ml.add_market_fair(src)
    tab = fair[[c for c in KEEP if c in fair]].copy()
    tab["lam_core"], tab["mu_core"], tab["rho"] = core.loc[keep, "lam"], core.loc[keep, "mu"], core.loc[keep, "rho"]
    for c in ("p_red_h", "p_red_a", "red_league"):
        tab[c] = core.loc[keep, c]
    tab["mult_home"], tab["mult_away"] = mult.loc[keep, "mult_home"], mult.loc[keep, "mult_away"]
    t = time.time()
    tab = tab.join(price_rows(tab, cfg))
    meta["stage_seconds"]["pricing"] = round(time.time() - t, 1)
    return tab, meta


def run_full(cfg: dict, offline: bool = True, tag: str | None = None, jobs: int = 1, use_cache: bool = True,
             history: pd.DataFrame | None = None, other: pd.DataFrame | None = None, progress=print,
             first_season: int = FIRST_SEASON, refit_days: int = 7, values: pd.DataFrame | None = None,
             n_boot: int = N_BOOT, min_train: int = 1000) -> dict:
    """evaluate --full：跑完整链路、出报表并存 data/eval/<tag>.pkl / .json。返回 {"tag", "path", "summary", "table"}。"""
    from ..model.residual import core_fingerprint, monthly_values, other_events

    t0 = time.time()
    if history is None:
        from ..pipeline import Engine

        history = Engine(cfg).load_history(download=not offline)
    hist = history
    if values is None:
        values = monthly_values(cfg, hist["date"].min())
    if other is None:
        years = range(int(hist["date"].min().year), int(hist["date"].max().year) + 2)
        other = other_events(cfg, years, cache_only=offline)
    tab, meta = full_table(cfg, hist, other, values, jobs=jobs, use_cache=use_cache, progress=progress,
                           first_season=first_season, refit_days=refit_days, min_train=min_train)
    tag = tag or ("full_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S"))
    meta.update({"tag": tag, "created_at": datetime.now(timezone.utc).isoformat(), "git": git_commit(),
                 "core_fingerprint": core_fingerprint(cfg), "style": cfg["model"].get("style"),
                 "red_card": bool(_red_params(cfg)), "offline": bool(offline),
                 "history": {"matches": int(len(hist)), "last_date": str(pd.Timestamp(hist["date"].max()).date()),
                             "fingerprint": frame_fingerprint(hist, HIST_COLS)},
                 "other_events": int(len(other)) if other is not None else 0,
                 "values": 0 if values is None else int(len(values)), "matches": int(len(tab))})
    summary = summarize_table(tab, cfg, n_boot=n_boot)
    meta["stage_seconds"]["total"] = round(time.time() - t0, 1)
    summary["meta"] = meta
    out = eval_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{tag}.pkl"
    pd.to_pickle({"meta": meta, "table": tab, "summary": summary}, path)
    write_json(out / f"{tag}.json", summary)
    return {"tag": tag, "path": str(path), "summary": summary, "table": tab}


def load_eval(cfg: dict, tag: str) -> dict:
    path = eval_dir(cfg) / f"{tag}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"没有回测结果 {path}：先运行 evaluate --full --tag {tag}")
    return pd.read_pickle(path)


def clean_json(o):
    """NaN / inf → None，numpy 标量 → Python 标量（写出合法 JSON）。"""
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    return o


def write_json(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(clean_json(obj), ensure_ascii=False, indent=1, default=str), encoding="utf-8")


# ---------------------------------------------------------------- 统计工具
def cluster_ci(x, cluster=None, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """均值与 95% bootstrap 区间；cluster = 每个值所属的比赛（按比赛重抽样，同场多注一起抽）。"""
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    x = x[ok]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    if cluster is None:
        s, c = x, np.ones(len(x))
    else:
        g = pd.Series(x).groupby(np.asarray(cluster)[ok]).agg(["sum", "count"])
        s, c = g["sum"].to_numpy(), g["count"].to_numpy(dtype=float)
    k = len(s)
    rng = np.random.default_rng(seed)
    means = []
    for lo in range(0, n_boot, 500):  # 分块，避免一次分配 n_boot × k 的大数组
        m = min(500, n_boot - lo)
        idx = rng.integers(0, k, (m, k))
        means.append(s[idx].sum(axis=1) / c[idx].sum(axis=1))
    means = np.concatenate(means)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _ci(v: tuple, scale: float = 1.0, nd: int = 4) -> list:
    return [round(v[1] * scale, nd), round(v[2] * scale, nd)]


def period_mask(df: pd.DataFrame, period: str) -> np.ndarray:
    lo, hi = PERIODS[period]
    return ((df["season"] >= lo) & (df["season"] <= hi)).to_numpy()


def match_losses(tab: pd.DataFrame) -> pd.DataFrame:
    """每场的 log loss：模型 / 赛前 / 收盘（胜平负、大小 2.5）。没有赔率的为 NaN。"""
    y = ml.outcome_index(tab)
    r = np.arange(len(tab))
    out = pd.DataFrame(index=tab.index)
    for name, cols in (("model", ["p_h", "p_d", "p_a"]), ("open", ["open_ph", "open_pd", "open_pa"]),
                       ("close", ["close_ph", "close_pd", "close_pa"])):
        P = tab[cols].to_numpy(dtype=float)
        out[f"{name}_1x2"] = ml._ll(P[r, y])
        out.loc[~np.isfinite(P[r, y]), f"{name}_1x2"] = np.nan
    over = (tab["hg"] + tab["ag"] > 2.5).to_numpy()
    for name, col in (("model", "p_o25"), ("open", "open_po25"), ("close", "close_po25")):
        p = tab[col].to_numpy(dtype=float)
        v = ml._ll(np.where(over, p, 1 - p))
        out[f"{name}_ou25"] = np.where(np.isfinite(p), v, np.nan)
    played = tab[["hg", "ag"]].notna().all(axis=1).to_numpy()
    out.loc[~played, :] = np.nan
    return out


# ---------------------------------------------------------------- 报表
def logloss_rows(tab: pd.DataFrame, n_boot: int = N_BOOT) -> list[dict]:
    """各联赛 × 分期：模型 vs 赛前 vs 收盘的 log loss（与 model_lab.accuracy 同口径：只用开收盘赔率都有的比赛），
    以及模型 − 赔率的逐场差与区间。"""
    L = match_losses(tab)
    rows = []
    for lg in sorted(tab["league"].unique()):
        for per in PERIODS:
            sel = (tab["league"] == lg).to_numpy() & period_mask(tab, per)
            row = {"league": lg, "period": per}
            for mk in ("1x2", "ou25"):
                ok = sel & L[[f"model_{mk}", f"open_{mk}", f"close_{mk}"]].notna().all(axis=1).to_numpy()
                d = L[ok]
                row[f"n_{mk}"] = int(ok.sum())
                if not ok.any():
                    continue
                for nm in ("model", "open", "close"):
                    row[f"{nm}_{mk}"] = round(float(d[f"{nm}_{mk}"].mean()), 4)
                for ref in ("open", "close"):
                    v = cluster_ci(d[f"model_{mk}"] - d[f"{ref}_{mk}"], n_boot=n_boot)
                    row[f"gap_{ref}_{mk}"] = round(v[0], 4)
                    row[f"gap_{ref}_{mk}_ci"] = _ci(v)
            rows.append(row)
    return rows


def gap_segments(tab: pd.DataFrame, period: str = "test", n_boot: int = N_BOOT) -> list[dict]:
    """胜平负 log loss 差距（模型 − 收盘）按"模型与收盘主胜概率差"分段：差距集中在哪类比赛（审计 P2-1）。"""
    L = match_losses(tab)
    rows = []
    div = (tab["p_h"] - tab["close_ph"]).abs()
    for lg in sorted(tab["league"].unique()):
        sel = (tab["league"] == lg).to_numpy() & period_mask(tab, period) & L[["model_1x2", "close_1x2"]].notna().all(
            axis=1).to_numpy()
        gap = (L["model_1x2"] - L["close_1x2"])[sel]
        total = float(gap.sum())
        for lo, hi, lab in ((0.0, 0.05, "<5pp"), (0.05, 0.10, "5-10pp"), (0.10, 9.9, ">=10pp")):
            m = (div[sel] >= lo) & (div[sel] < hi)
            if not m.any():
                continue
            v = cluster_ci(gap[m], n_boot=n_boot)
            rows.append({"league": lg, "period": period, "segment": f"|p_h−close| {lab}", "matches": int(m.sum()),
                         "share": round(float(m.mean()), 3), "gap": round(v[0], 4), "gap_ci": _ci(v),
                         "share_of_gap": round(float(gap[m].sum()) / total, 3) if total else None})
        for ss, g in gap.groupby(tab.loc[sel, "season"]):
            v = cluster_ci(g, n_boot=n_boot)
            rows.append({"league": lg, "period": period, "segment": f"season {int(ss)}", "matches": int(len(g)),
                         "share": round(len(g) / max(len(gap), 1), 3), "gap": round(v[0], 4), "gap_ci": _ci(v),
                         "share_of_gap": round(float(g.sum()) / total, 3) if total else None})
    return rows


def half_spreads(cfg: dict) -> dict:
    """config backtest.half_spread（按盘口的半个价差，实盘测得；ledger 每月重估）→ bet_table 的盘口组。"""
    hs = (cfg.get("backtest") or {}).get("half_spread") or {}
    return {g: float(hs.get(k, 0.005)) for g, k in ml.HALF_SPREAD_KEYS.items()}


def selected_bets(tab: pd.DataFrame, cfg: dict, half_spread=0.005, at: str = "open") -> pd.DataFrame:
    """按正式规则选注（只用我方模型概率）：p ∈ [min_prob, max_prob]、优势 ≥ min_edge、EV ≥ min_ev，每场每类盘口一注。
    附 flag（|模型 − 入场公平价| ≥ flag_pts，只作分组）、价格移动 move（收盘公平价 − 入场公平价）、入场价来源。"""
    rk = cfg["risk"]
    flag_pts = float(((cfg["model"].get("market_blend") or {}).get("divergence") or {}).get("flag_pts", 0.10))
    t = ml.bet_table(tab, at, half_spread=half_spread)
    s = ml.select_bets(t, min_edge=float(rk["min_edge"]), min_ev=float(rk["min_ev"]),
                       min_prob=float(rk.get("min_prob", 0.0)), max_prob=float(rk.get("max_prob", 1.0))).copy()
    s = s.join(tab[["league", "season"]], on="idx")
    s["flag"] = (s["p"] - s["fair"]).abs() >= flag_pts
    s["move"] = s["fair_close"] - s["fair"]
    s["src_class"] = s["entry_src"].map(ml.entry_source_class)
    s["pin"] = s["src_class"] == "pinnacle"
    s["edge_bucket"] = pd.cut(s["edge"], [b[0] for b in EDGE_BUCKETS] + [EDGE_BUCKETS[-1][1]],
                              labels=[b[2] for b in EDGE_BUCKETS], right=False).astype(str)
    return s


def bet_stats(d: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    """平注口径（每注 1 单位）：命中、模型自估、市场隐含、命中 − 市场隐含、ROI、CLV（已扣成本）、价格移动（不含成本）。"""
    if len(d) == 0:
        return {"bets": 0}
    cl = d["idx"].to_numpy()
    roi = cluster_ci(d["pnl"], cl, n_boot)
    hm = cluster_ci(d["won"].astype(float) - d["fair"], cl, n_boot)
    c = d.dropna(subset=["fair_close"])
    clv = cluster_ci(c["clv"], c["idx"].to_numpy(), n_boot) if len(c) else (np.nan,) * 3
    mv = cluster_ci(c["move"], c["idx"].to_numpy(), n_boot) if len(c) else (np.nan,) * 3
    return {"bets": int(len(d)), "matches": int(d["idx"].nunique()), "hit": round(float(d["won"].mean()), 3),
            "p_model": round(float(d["p"].mean()), 3), "p_mkt": round(float(d["fair"].mean()), 3),
            "avg_cost": round(float(d["cost"].mean()), 3),
            "hit_minus_mkt_pp": round(100 * hm[0], 2), "hit_minus_mkt_ci": _ci(hm, 100, 2),
            "roi": round(roi[0], 4), "roi_ci": _ci(roi),
            "clv": None if not np.isfinite(clv[0]) else round(clv[0], 4), "clv_ci": _ci(clv),
            "move_pp": None if not np.isfinite(mv[0]) else round(100 * mv[0], 2), "move_ci": _ci(mv, 100, 2),
            "clv_n": int(len(c))}


def bet_segments(s: pd.DataFrame, n_boot: int = N_BOOT, core_only: bool = False) -> list[dict]:
    """下注模拟的各分组（P0-6 表的全部行 + 按盘口、联赛、边际分桶、赛季）。core_only：只要前面几组（总体、联赛、
    联赛 × flag、盘口），给"只用 Pinnacle 入场价"那张表用。"""
    segs = [("ALL", s)]
    segs += [(f"{lg}", s[s["league"] == lg]) for lg in sorted(s["league"].unique())]
    segs += [(f"{lg} flag={int(fl)}", s[(s["league"] == lg) & (s["flag"] == fl)])
             for lg in sorted(s["league"].unique()) for fl in (False, True)]
    segs += [(f"group {g}", s[s["group"] == g]) for g in ("1x2", "ou25", "ah")]
    # 盘口分层（审计 P2-2；回测只有这三类有价格）：A = 大小 2.5，B = 胜平负，C = 亚盘（实盘的让球/单队大小同属 C）
    segs += [(f"tier {t}", s[s["group"].map(TIER_OF_GROUP) == t]) for t in ("A", "B", "C")]
    if core_only:
        return [{"segment": n, **bet_stats(d, n_boot)} for n, d in segs]
    segs += [(f"entry_src {k}", g) for k, g in s.groupby("src_class")]
    segs += [("entry_src pinnacle", s[s["pin"]]), ("entry_src non-pinnacle", s[~s["pin"]])]
    for lg in sorted(s["league"].unique()):
        f = s[(s["league"] == lg) & s["flag"]]
        segs += [(f"{lg} flag, Pinnacle entry", f[f["pin"]]), (f"{lg} flag, non-Pinnacle entry", f[~f["pin"]])]
        nf = s[(s["league"] == lg) & ~s["flag"]]
        segs += [(f"{lg} non-flag, Pinnacle entry", nf[nf["pin"]])]
    segs += [(f"edge {lab}", s[s["edge_bucket"] == lab]) for _, _, lab in EDGE_BUCKETS]
    segs += [(f"season {int(ss)}", g) for ss, g in s.groupby("season")]
    seen, rows = set(), []
    for name, d in segs:
        if name in seen:
            continue
        seen.add(name)
        rows.append({"segment": name, **bet_stats(d, n_boot)})
    return rows


def summarize_table(tab: pd.DataFrame, cfg: dict, n_boot: int = N_BOOT) -> dict:
    """逐场表 → 汇总：log loss、差距分段、两套成本下的下注模拟（检验期 2022-23 起；全部来源 + 只用 Pinnacle 入场价）。"""
    test = tab[period_mask(tab, "test")]
    out = {"logloss": logloss_rows(tab, n_boot), "gap_segments": gap_segments(tab, "test", n_boot), "bets": {}}
    costs = {"half_spread_0.005": 0.005, "measured": half_spreads(cfg)}
    for name, hs in costs.items():
        s = selected_bets(test, cfg, half_spread=hs)
        out["bets"][name] = {"half_spread": hs, "segments": bet_segments(s, n_boot),
                             "pinnacle_only": bet_segments(s[s["pin"]], n_boot, core_only=True)}
    return out


# ---------------------------------------------------------------- 配对比较
def _keyed(tab: pd.DataFrame) -> pd.DataFrame:
    t = tab.copy()
    t["date"] = pd.to_datetime(t["date"]).dt.normalize()
    return t.drop_duplicates(KEYS, keep="last").set_index(KEYS)


def compare_tables(new: pd.DataFrame, base: pd.DataFrame, cfg: dict, n_boot: int = N_BOOT) -> dict:
    """逐场配对：两个版本在同一批比赛上的 log loss 差（新 − 基线，负 = 新版更好）与区间；下注层面按比赛配对重抽样
    比较平注 ROI 与 CLV（只用 Pinnacle 入场价的行，E0 规程）。"""
    a, b = _keyed(new), _keyed(base)
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    La, Lb = match_losses(a.reset_index()), match_losses(b.reset_index())
    La.index = Lb.index = common
    ll = []
    for lg in sorted(set(a.index.get_level_values("league"))):
        for per in PERIODS:
            sel = (a.index.get_level_values("league") == lg) & period_mask(a, per)
            row = {"league": lg, "period": per}
            for mk in ("1x2", "ou25"):
                d = (La[f"model_{mk}"] - Lb[f"model_{mk}"])[sel].dropna()
                v = cluster_ci(d, n_boot=n_boot)
                row[f"n_{mk}"] = int(len(d))
                row[f"new_{mk}"] = round(float(La.loc[sel, f"model_{mk}"].mean()), 5)
                row[f"base_{mk}"] = round(float(Lb.loc[sel, f"model_{mk}"].mean()), 5)
                row[f"diff_{mk}"] = round(v[0], 5)
                row[f"diff_{mk}_ci"] = _ci(v, 1.0, 5)
            ll.append(row)
    # 乘数与概率的逐场变化（看改动到底挪动了多少场）
    moved = {}
    for c in ("p_h", "p_o25"):
        d = (a[c] - b[c]).abs()
        moved[c] = {"max_abs": round(float(d.max()), 5), "mean_abs": round(float(d.mean()), 5),
                    "n_changed_1e-6": int((d > 1e-6).sum())}
    bets = {}
    test_a, test_b = a[period_mask(a, "test")].reset_index(), b[period_mask(b, "test")].reset_index()
    for name, hs in {"half_spread_0.005": 0.005, "measured": half_spreads(cfg)}.items():
        sa = selected_bets(test_a, cfg, half_spread=hs)
        sb = selected_bets(test_b, cfg, half_spread=hs)
        rows = {}
        for scope, fa, fb in (("pinnacle", sa[sa["pin"]], sb[sb["pin"]]), ("all_sources", sa, sb)):
            ka = test_a.loc[fa["idx"], KEYS].astype(str).agg("|".join, axis=1).to_numpy()
            kb = test_b.loc[fb["idx"], KEYS].astype(str).agg("|".join, axis=1).to_numpy()
            r = {"new": bet_stats(fa, n_boot), "base": bet_stats(fb, n_boot)}
            for col, nm in (("pnl", "roi"), ("clv", "clv")):
                xa, xb = fa[col].to_numpy(float), fb[col].to_numpy(float)
                v = paired_cluster_diff(xa, ka, xb, kb, n_boot=n_boot)
                r[f"diff_{nm}"] = round(v[0], 4)
                r[f"diff_{nm}_ci"] = _ci(v)
            rows[scope] = r
        bets[name] = rows
    return {"matches_common": int(len(common)), "logloss": ll, "moved": moved, "bets": bets}


def paired_cluster_diff(xa, ca, xb, cb, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """两组注（各自按比赛聚类）的均值差 A − B 与区间：按比赛（两组的并集）一起重抽样。"""
    xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    ka, kb = np.isfinite(xa), np.isfinite(xb)
    xa, ca, xb, cb = xa[ka], np.asarray(ca)[ka], xb[kb], np.asarray(cb)[kb]
    if len(xa) == 0 or len(xb) == 0:
        return float("nan"), float("nan"), float("nan")
    keys = pd.Index(np.unique(np.r_[ca.astype(str), cb.astype(str)]))
    def per(x, c):
        g = pd.Series(x).groupby(pd.Index(c.astype(str))).agg(["sum", "count"]).reindex(keys, fill_value=0)
        return g["sum"].to_numpy(float), g["count"].to_numpy(float)
    sa, na = per(xa, ca)
    sb, nb = per(xb, cb)
    rng = np.random.default_rng(seed)
    k = len(keys)
    diffs = []
    for lo in range(0, n_boot, 500):
        m = min(500, n_boot - lo)
        idx = rng.integers(0, k, (m, k))
        da = sa[idx].sum(1) / np.maximum(na[idx].sum(1), 1e-12)
        db = sb[idx].sum(1) / np.maximum(nb[idx].sum(1), 1e-12)
        diffs.append(da - db)
    diffs = np.concatenate(diffs)
    return float(xa.mean() - xb.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# ---------------------------------------------------------------- 打印
def _fmt_ci(ci, pct: bool = False) -> str:
    if not isinstance(ci, (list, tuple)) or len(ci) != 2 or any(
            x is None or (isinstance(x, float) and not math.isfinite(x)) for x in ci):
        return ""
    return f"[{ci[0]:+.1%},{ci[1]:+.1%}]" if pct else f"[{ci[0]:+.4f},{ci[1]:+.4f}]"


def print_summary(summary: dict, leagues=None, out=print) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    meta = summary.get("meta") or {}
    out(f"===== 完整链路回测 {meta.get('tag')}（{meta.get('matches')} 场，git {meta.get('git')}，"
        f"核心缓存 {(meta.get('core') or {}).get('cache')}，用时 {(meta.get('stage_seconds') or {}).get('total')} 秒）")
    ll = pd.DataFrame(summary["logloss"])
    if leagues:
        ll = ll[ll["league"].isin(leagues)]
    if len(ll):
        ll["gap_close_1x2_ci"] = ll["gap_close_1x2_ci"].map(_fmt_ci)
        ll["gap_close_ou25_ci"] = ll["gap_close_ou25_ci"].map(_fmt_ci)
        out("--- log loss（只用开、收盘赔率都有的比赛；gap = 模型 − 收盘，逐场差的 95% 区间）")
        out(ll[["league", "period", "n_1x2", "model_1x2", "open_1x2", "close_1x2", "gap_close_1x2", "gap_close_1x2_ci",
                "n_ou25", "model_ou25", "open_ou25", "close_ou25", "gap_close_ou25", "gap_close_ou25_ci"]]
            .to_string(index=False))
    gs = pd.DataFrame(summary.get("gap_segments") or [])
    if leagues and len(gs):
        gs = gs[gs["league"].isin(leagues)]
    if len(gs):
        gs["gap_ci"] = gs["gap_ci"].map(_fmt_ci)
        out("--- 胜平负差距分段（检验期，模型 − 收盘）")
        out(gs[["league", "segment", "matches", "share", "gap", "gap_ci", "share_of_gap"]].to_string(index=False))
    for name, b in summary["bets"].items():
        df = pd.DataFrame(b["segments"])
        if leagues and len(df):
            df = df[~df["segment"].str.match(r"^F[12]") | df["segment"].str[:2].isin(leagues)]
        if not len(df):
            continue
        for c in ("roi_ci", "clv_ci"):
            df[c] = df[c].map(lambda x: _fmt_ci(x, pct=True))
        df["move_ci"] = df["move_ci"].map(lambda x: f"[{x[0]:+.2f},{x[1]:+.2f}]" if isinstance(x, list) and None not in x
                                          and all(math.isfinite(v) for v in x) else "")
        out(f"--- 下注模拟（检验期，35–65% 区间、优势 ≥ 3pp、EV ≥ 5%；成本 = 公平价 + 半个价差 {b['half_spread']} + 吃单手续费；"
            "平注；CLV 已扣成本，move = 收盘公平价 − 入场公平价）")
        out(df[["segment", "bets", "hit", "p_model", "p_mkt", "hit_minus_mkt_pp", "roi", "roi_ci", "clv", "clv_ci",
                "move_pp", "move_ci"]].to_string(index=False))
        pin = pd.DataFrame(b.get("pinnacle_only") or [])
        if len(pin) and "roi" in pin:
            for c in ("roi_ci", "clv_ci"):
                pin[c] = pin[c].map(lambda x: _fmt_ci(x, pct=True))
            out("    只用 Pinnacle 入场价的注（E0 主口径：CLV 只在这些行上看）：")
            out(pin[["segment", "bets", "hit", "p_mkt", "hit_minus_mkt_pp", "roi", "roi_ci", "clv", "clv_ci",
                     "move_pp"]].to_string(index=False))


def print_compare(cmp: dict, new_tag: str, base_tag: str, out=print) -> None:
    pd.set_option("display.width", 250)
    out(f"===== 配对比较：{new_tag} − {base_tag}（共同比赛 {cmp['matches_common']} 场；负 = 新版更好）")
    ll = pd.DataFrame(cmp["logloss"])
    for c in ("diff_1x2_ci", "diff_ou25_ci"):
        ll[c] = ll[c].map(lambda x: f"[{x[0]:+.5f},{x[1]:+.5f}]" if isinstance(x, list) and None not in x
                          and all(math.isfinite(v) for v in x) else "")
    out(ll[["league", "period", "n_1x2", "base_1x2", "new_1x2", "diff_1x2", "diff_1x2_ci", "base_ou25", "new_ou25",
            "diff_ou25", "diff_ou25_ci"]].to_string(index=False))
    out(f"逐场概率变化：{cmp['moved']}")
    for name, rows in cmp["bets"].items():
        for scope, r in rows.items():
            out(f"--- 下注（{name}，{scope}）：基线 {r['base'].get('bets')} 注 ROI {r['base'].get('roi')} CLV "
                f"{r['base'].get('clv')} | 新版 {r['new'].get('bets')} 注 ROI {r['new'].get('roi')} CLV "
                f"{r['new'].get('clv')} | 差 ROI {r['diff_roi']} {_fmt_ci(r['diff_roi_ci'], True)}，"
                f"CLV {r['diff_clv']} {_fmt_ci(r['diff_clv_ci'], True)}")
