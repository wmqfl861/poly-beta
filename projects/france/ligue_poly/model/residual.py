"""修正层：在统计核心（model/core.py）的 λ/μ 之上，用梯度提升树学乘法修正。

- 训练数据：统计核心逐周前推（只用当时之前的数据）得到的历史 λ/μ + 赛前特征（model/features.py）+ 实际进球；
- 每队一行（主/客各一行），目标 = 进球 / 核心 λ，样本权重 = 核心 λ，Poisson 损失 ⇔ 以 log λ 为偏移的 Poisson 回归；
- 特征：近期状态（5/10 场、赛季至今的进球/射门/射正/角球得失、积分）、积分榜与战意、赛程密度（欧战/杯赛）、身价。

2026-12 回测（训练 9–13 个赛季后的检验期 2022-23 起）：法甲胜平负 log loss −0.0022、大小 2.5 −0.0041；
法乙胜平负 −0.0026。训练赛季少（≤8 个）时略有反效果，所以至少要 10 个赛季的数据。需要 scikit-learn。
"""
from __future__ import annotations

import logging
import math
import pickle
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

GBM_PARAMS = dict(learning_rate=0.04, max_leaf_nodes=8, min_samples_leaf=300, l2_regularization=2.0)
# 训练确定性（审计第 3 批 WP-22）：以前训练行 > 10,000 时自动早停、验证集按行位置随机抽 10%，只换行序就让单场概率
# 平均挪 0.8pp（最多约 8pp），每周重训都带着这份噪声。现在：训练行按（日期、联赛、主、客）规范排序，不早停，
# 迭代数 = ITERS_PER_1K × 训练行数 / 1000（截断到 ITER_BOUNDS）。系数在开发期（2016-17 ~ 2021-22）逐季前推选：
# 2.5–4 是一个平台（每行 Poisson 偏差改进 3.39–3.48e-3，差别在噪声内），取 4（最接近正式模型早停时的 70–95 轮，
# 线上约 19,000 行 → 77 轮）；k = 3 在检验期被 +0.0005 的门槛否决（见 CHANGELOG）。同一份数据 → 同一个模型。
ITERS_PER_1K = 4.0
ITER_BOUNDS = (20, 250)
TRAINER_VERSION = 2  # 训练方法的版本：与模型文件里的不同就该重训（maybe_train 会自动重训）


def n_iterations(n_rows: int, per_1k: float = ITERS_PER_1K) -> int:
    """梯度提升树的迭代数：随训练行数线性增长（数据越多，越晚开始过拟合），截断到 ITER_BOUNDS。"""
    return int(min(max(round(per_1k * n_rows / 1000), ITER_BOUNDS[0]), ITER_BOUNDS[1]))
FORM = ["gf", "ga", "sf", "sa", "stf", "sta", "cf", "ca", "pts"]
TEAM_COLS = ([f"{c}_{w}" for c in FORM for w in ("l5", "l10", "ssn")] + ["n_ssn", "rest", "rest_any", "next_any",
             "next_euro", "prev_euro", "prev_cup", "n21", "val"])
TABLE_COLS = ["rank", "rem", "gap_up", "gap_down", "alive_up", "danger", "nothing"]
MULT_CLIP = (0.75, 1.33)


def stack(df: pd.DataFrame) -> pd.DataFrame:
    """每场 → 两行（主队进攻一行、客队进攻一行）。df 需要 lam、mu、league 与特征列（h_*/a_*/home_*/away_*）。"""
    parts = []
    for side, opp, off, opp_off, y in (("h", "a", "lam", "mu", "hg"), ("a", "h", "mu", "lam", "ag")):
        tside, topp = ("home", "away") if side == "h" else ("away", "home")
        cols = {"is_home": np.full(len(df), int(side == "h")), "league_f2": (df["league"] == "F2").astype(int).to_numpy(),
                "log_off": np.log(df[off].to_numpy(float)), "log_opp_off": np.log(df[opp_off].to_numpy(float))}
        for c in TEAM_COLS:
            cols[f"own_{c}"] = df[f"{side}_{c}"].to_numpy(float) if f"{side}_{c}" in df else np.full(len(df), np.nan)
            cols[f"opp_{c}"] = df[f"{opp}_{c}"].to_numpy(float) if f"{opp}_{c}" in df else np.full(len(df), np.nan)
        for c in TABLE_COLS:
            cols[f"own_{c}"] = df[f"{tside}_{c}"].to_numpy(float) if f"{tside}_{c}" in df else np.full(len(df), np.nan)
            cols[f"opp_{c}"] = df[f"{topp}_{c}"].to_numpy(float) if f"{topp}_{c}" in df else np.full(len(df), np.nan)
        d = pd.DataFrame(cols, index=df.index)
        d["_y"] = df[y].to_numpy(float) if y in df else np.nan
        d["_off"] = df[off].to_numpy(float)
        d["_side"] = side
        parts.append(d)
    return pd.concat(parts)


def feature_columns(stacked: pd.DataFrame) -> list[str]:
    return [c for c in stacked.columns if not c.startswith("_")]


@dataclass
class ResidualModel:
    model: object
    columns: list[str]
    trained_at: str
    trained_until: str
    n_rows: int
    sklearn_version: str
    meta: dict = field(default_factory=dict)

    def multipliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """df：每场一行（lam、mu、league 与特征）。返回 mult_home、mult_away（已截断到 MULT_CLIP）。"""
        st = stack(df)
        X = st.reindex(columns=self.columns)
        r = np.clip(self.model.predict(X), *MULT_CLIP)
        out = pd.DataFrame(index=df.index)
        out["mult_home"] = r[(st["_side"] == "h").to_numpy()]
        out["mult_away"] = r[(st["_side"] == "a").to_numpy()]
        return out

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "ResidualModel | None":
        try:
            with open(path, "rb") as f:
                m = pickle.load(f)
        except (OSError, pickle.UnpicklingError, AttributeError, ImportError, EOFError) as e:
            log.warning("修正层模型读取失败（不使用修正层）：%s", e)
            return None
        try:
            import sklearn

            if m.sklearn_version != sklearn.__version__:
                log.warning("修正层是用 scikit-learn %s 训练的，当前 %s：建议重新运行 train",
                            m.sklearn_version, sklearn.__version__)
        except ImportError:
            return None
        return m

    def age_days(self) -> float:
        t = pd.Timestamp(self.trained_at)
        t = t.tz_localize("UTC") if t.tzinfo is None else t
        return (pd.Timestamp.now(tz="UTC") - t).total_seconds() / 86400


def train(rows: pd.DataFrame, params: dict | None = None) -> ResidualModel:
    """rows：历史比赛（已赛），含核心前推的 lam/mu 与特征列。

    确定性（WP-22）：先按（日期、联赛、主、客）规范排序（输入行序不影响结果），不早停（没有随机验证集），
    迭代数由训练行数决定（n_iterations）。params 可覆盖 GBM_PARAMS；显式给 max_iter / early_stopping 时照用。"""
    import sklearn
    from sklearn.ensemble import HistGradientBoostingRegressor

    keys = [c for c in ("date", "league", "home", "away") if c in rows]
    rows = rows.sort_values(keys, kind="mergesort") if keys else rows
    st = stack(rows.dropna(subset=["hg", "ag", "lam", "mu"]))
    # 常数列（例如只有一个联赛时的联赛标记）对树没有用，且 scikit-learn 分箱会报错
    cols = [c for c in feature_columns(st) if st[c].nunique(dropna=True) > 1]
    p = {**GBM_PARAMS, **(params or {})}
    p.setdefault("max_iter", n_iterations(len(st)))
    p.setdefault("early_stopping", False)
    m = HistGradientBoostingRegressor(loss="poisson", random_state=0, **p)
    m.fit(st[cols], st["_y"] / st["_off"], sample_weight=st["_off"])
    return ResidualModel(m, cols, datetime.now(timezone.utc).isoformat(), str(pd.Timestamp(rows["date"].max()).date()),
                         int(len(st)), sklearn.__version__,
                         {"seasons": sorted(int(s) for s in rows["season"].unique()), "params": p,
                          "trainer": TRAINER_VERSION, "n_iter": int(m.n_iter_)})


# ---------------------------------------------------------------- 训练数据：核心逐周前推
def core_fingerprint(cfg: dict) -> str:
    """统计核心配置（model.split + 历史 xG 设置）的指纹：修正层按某个核心训练，核心改了就该重训。"""
    import hashlib
    import json

    m = cfg["model"]
    blob = json.dumps({"split": m.get("split"), "xg_history": m.get("xg_history")}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def oos_core_predictions(hist: pd.DataFrame, split_cfg: dict, values: pd.DataFrame | None, start, end=None,
                         refit_days: int = 7, leagues=("F1", "F2"), progress=None, red=None,
                         train_hook=None) -> pd.DataFrame:
    """统计核心逐周前推：每个日期只用之前的比赛拟合，预测之后 refit_days 天内的比赛（λ、μ、ρ）。

    red：RedCardParams 时另给每场的红牌概率 p_red_h / p_red_a / red_league（与正式扫描同一张纪律表，
    同样只用当时之前的比赛），供完整链路回测做红牌混合（research/harness.py）；None = 不算（训练用）。
    train_hook(train, d) -> train：只供研究用（审计 E9：模拟"最近几天只有比分"）——在每个重拟合日改写训练数据
    （只能改统计列，不能增删行）；None = 不改（正式口径）。
    子模型设定里 carry_beta > 0 时，升降级球队的先验用跨联赛评级区分强弱（core.carry_priors，审计 E1）。"""
    from .cards import discipline_table, match_red_probs
    from .core import CoreSpec, SplitModel, carry_priors, fit_core
    from .dixon_coles import newcomer_priors, team_origins

    played = hist.dropna(subset=["hg", "ag"]).sort_values("date")
    start = pd.Timestamp(start)
    end = pd.Timestamp(end) if end is not None else played["date"].max() + pd.Timedelta(days=1)
    rows = []
    for lg in leagues:
        sc = split_cfg.get(lg)
        if not sc:
            continue
        sup_spec, tot_spec = CoreSpec.from_cfg(sc.get("sup")), CoreSpec.from_cfg(sc.get("tot"))
        other = "F2" if lg == "F1" else "F1"
        osc = split_cfg.get(other) or {}
        carry_cache: dict = {}
        lgm = played[played["league"] == lg]
        d = start
        while d < end:
            nxt = min(d + pd.Timedelta(days=refit_days), end)
            test = lgm[(lgm["date"] >= d) & (lgm["date"] < nxt)]
            if test.empty:
                d = nxt
                continue
            train_ = played[played["date"] < d]
            season = d.year if d.month >= 7 else d.year - 1
            generic = newcomer_priors(train_)
            fixtures = pd.concat([train_, hist[(hist["season"] == season)]])
            origins = team_origins(fixtures, lg, season)
            pm = {t: generic.get((lg, o), (0.0, 0.0)) for t, o in origins.items()}
            cur_teams = set(hist.loc[(hist["league"] == lg) & (hist["season"] == season), "home"])
            vr = relative_values(values, pd.Timestamp(d.year, d.month, 1), cur_teams)
            pms = {}
            for sub, spec in (("sup", sup_spec), ("tot", tot_spec)):
                pms[sub] = pm
                if spec.carry_beta > 0 and osc.get(sub) is not None:
                    ospec = CoreSpec.from_cfg(osc.get(sub))
                    ovr = {}
                    if any(ospec.value_beta):
                        prev_o = set(hist.loc[(hist["league"] == other) & (hist["season"] == season - 1), "home"])
                        ref_o = pd.Timestamp(season, 7, 1)
                        ovr = relative_values(values, ref_o, prev_o)
                    pms[sub] = carry_priors(train_, lg, season, pm, origins, other, ospec, spec.carry_beta, ovr,
                                            cache=carry_cache, cache_key=(sub, season))
            if train_hook is not None:
                train_ = train_hook(train_, d)
            try:
                tl = train_[train_["league"] == lg]
                model = SplitModel(fit_core(sup_spec, tl, d, lg, pms["sup"], vr),
                                   fit_core(tot_spec, tl, d, lg, pms["tot"], vr), sup_spec, tot_spec)
            except ValueError:
                d = nxt
                continue
            disc = discipline_table(tl, d, params=red) if red is not None else None
            for idx, m in test.iterrows():
                for t in (m["home"], m["away"]):
                    if not model.has_team(t) and t not in model.prior_means:
                        model.set_prior(t, generic.get((lg, "from_below"), (0.0, 0.0)), vr.get(t))
                lam, mu = model.expected_goals(m["home"], m["away"])
                row = {"idx": idx, "lam": lam, "mu": mu, "rho": model.rho}
                if disc is not None and disc[0]:
                    ph, pa = match_red_probs(m["home"], m["away"], disc[0], disc[1])
                    row.update(p_red_h=float(ph), p_red_a=float(pa), red_league=1 - math.exp(-disc[1]))
                rows.append(row)
            if progress:
                progress(lg, d)
            d = nxt
    out = pd.DataFrame(rows).set_index("idx")
    return hist.loc[out.index].join(out)


def relative_values(values: pd.DataFrame | None, month: pd.Timestamp, teams: set, min_players: int = 12) -> dict:
    if values is None or values.empty or not teams:
        return {}
    v = values[(values["date"] == month) & values["team"].isin(teams) & (values["n_players"] >= min_players)]
    if len(v) < 6:
        return {}
    lv = np.log(v["value"].clip(lower=1e5).to_numpy(float))
    return dict(zip(v["team"], lv - lv.mean()))


def safe_log(x: float) -> float:
    return math.log(max(float(x), 1e-6))


# ---------------------------------------------------------------- 训练 / 应用（命令行与扫描调用）
def model_path(cfg: dict) -> Path:
    rc = cfg["model"].get("residual") or {}
    return Path(rc.get("path") or (Path(cfg["data_dir"]) / "models" / "residual.pkl"))


def monthly_values(cfg: dict, start, end=None) -> pd.DataFrame | None:
    """月度身价表（训练与预测共用）。没有 Transfermarkt 缓存时返回 None。"""
    from ..data import squad_value

    sv = cfg["model"].get("squad_value") or {}
    cache = Path(cfg["data_dir"]) / "cache" / "transfermarkt"
    if not sv.get("enabled") or not (cache / "player_valuations.csv.gz").exists():
        return None
    pv = squad_value.load_valuations(cache)
    if end is None:
        from ..timeutil import utc_today

        end = utc_today()
    end = pd.Timestamp(end)
    months = pd.date_range(pd.Timestamp(start).replace(day=1), end, freq="MS")
    # 数据停更后沿用最后一批估值（与 Engine._squad_value_rel 同一规则；断档前与 squad_values 完全相同）
    return squad_value.squad_values_carry(pv, months, max_age_days=int(sv.get("max_age_days", 365)),
                                          min_players=int(sv.get("min_players", 12)))[0]


def other_events(cfg: dict, years, cache_only: bool = False) -> pd.DataFrame:
    """法国球队的欧战/杯赛赛程（ESPN 年度文件）。cache_only=True：只读缓存、不联网（离线回测用）。"""
    from ..data.espn import Espn, other_competitions

    pdc = cfg.get("player_data") or {}
    es = Espn(pdc.get("espn_base_url") or "https://site.api.espn.com/apis/site/v2/sports/soccer",
              cache_dir=Path(cfg["data_dir"]) / "cache" / "espn", cache_only=cache_only)
    return other_competitions(es, years)


def train_from_history(cfg: dict, hist: pd.DataFrame, progress=None) -> tuple[ResidualModel, dict]:
    """完整训练：核心逐周前推（train_start 起）→ 特征 → 梯度提升树。返回模型与简要统计。"""
    from .features import all_features

    rc = cfg["model"].get("residual") or {}
    start = pd.Timestamp(rc.get("train_start", "2013-08-01"))
    hist = hist.copy()
    values = monthly_values(cfg, hist["date"].min())
    from ..timeutil import utc_today

    years = range(int(hist["date"].min().year), utc_today().year + 2)
    other = other_events(cfg, years)
    oos = oos_core_predictions(hist, cfg["model"]["split"], values, start, progress=progress)
    feats = all_features(hist, other, values)
    rows = oos.join(feats)
    n_seasons = rows["season"].nunique()
    if n_seasons < 10:
        log.warning("只有 %d 个赛季的训练数据：回测显示少于 10 个赛季时修正层可能反而变差", n_seasons)
    model = train(rows)
    model.meta["core"] = core_fingerprint(cfg)
    stats = {"rows": int(len(rows)), "seasons": int(n_seasons), "until": model.trained_until,
             "other_events": int(len(other)), "values": 0 if values is None else int(len(values))}
    return model, stats


def residual_for_fixtures(cfg: dict, engine, fixtures: list[dict], model: ResidualModel,
                          schedule: pd.DataFrame | None = None) -> dict:
    """fixtures：[{key, league, home, away, kickoff}]。返回 {key: {mult_home, mult_away}}。

    schedule：ESPN 的未赛联赛赛程（league、kickoff、home、away）。训练时整个赛季都在表里，"距下一场天数"总是已知；
    扫描时补上它，特征才与训练一致（审计 P1-2）。没有时（ESPN 失败）照旧，next_any 多为缺失。"""
    from ..data.football_data import current_season
    from .features import all_features

    if not fixtures:
        return {}
    hist = engine.history.copy()
    base = int(hist.index.max()) + 1 if len(hist) else 0
    rows = []
    for k, fx in enumerate(fixtures):
        ko = pd.Timestamp(fx["kickoff"])
        ko = ko.tz_localize("UTC") if ko.tzinfo is None else ko
        day = pd.Timestamp(ko.tz_convert("Europe/Paris").date())
        season = day.year if day.month >= 7 else day.year - 1
        rows.append({"league": fx["league"], "season": season, "date": day, "home": fx["home"], "away": fx["away"],
                     "hg": np.nan, "ag": np.nan, "_key": fx["key"], "_i": base + k})
    fx = pd.DataFrame(rows).set_index("_i")
    keys = fx.pop("_key")
    hist_plus = pd.concat([hist, fx])
    season = current_season()
    values = monthly_values(cfg, pd.Timestamp(f"{season}-07-01"))
    # 往前多取两年的欧战/杯赛：升班马（上赛季在业余联赛）开季时"距上一场"只能从更早的杯赛算，训练表里它总有值（截断为 30）
    other = other_events(cfg, range(season - 2, season + 2))
    feats = all_features(hist_plus, other, values, schedule=schedule).loc[fx.index]
    lam, mu = [], []
    for _, r in fx.iterrows():
        engine._ensure_team_prior(r["league"], r["home"])
        engine._ensure_team_prior(r["league"], r["away"])
        a, b = engine.models[r["league"]].expected_goals(r["home"], r["away"])
        lam.append(a)
        mu.append(b)
    df = fx.join(feats)
    df["lam"], df["mu"] = lam, mu
    mult = model.multipliers(df)
    return {keys[i]: {"mult_home": round(float(mult.at[i, "mult_home"]), 4),
                      "mult_away": round(float(mult.at[i, "mult_away"]), 4)} for i in mult.index}
