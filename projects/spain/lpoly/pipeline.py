"""主流程：数据 → 基础模型 → 调整层（停赛/伤病/红牌/休息/新闻）→ 比分矩阵 → 盘口概率 → Polymarket 比价 → 下注。"""
from __future__ import annotations

import copy

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from polybeta.core import market_payouts

from .betting import review as rv
from .betting.decide import Candidate, apply_day_cap, evaluate, fee_per_share, size_match
from .config import resolve_seasons, secret
from .data.espn import ESPN
from .data.football_data import FootballData, memberships
from .data.football_data_org import FootballDataOrg
from .data.odds_api import OddsAPI
from .data.rfef import RFEF
from .data.understat import Understat, attach_xg
from .model import player_impact as PI
from .model.adjustments import TeamContext, adjust_lambdas, red_card_rates
from .model.dixon_coles import DCModel, fit_dc, newcomer_type
from .model.market_implied import blend_lambdas, implied_lambdas, implied_matrix
from .model.market_ratings import add_implied_lambdas, build_final_model, fit_market_ratings
from .model.markets import Outcome, market_table, prob_1x2
from .model.shot_models import fit_own_model
from .model.score_matrix import score_matrix
from .news.aggregate import _same_player, player_availability, team_event_effect
from .poly.clob import Clob
from .poly.gamma import Gamma
from .poly.fees import walk_book_buy
from .poly.mapping import map_market, market_family
from .poly.trader import LiveBroker, PaperBroker, _eid
from .storage import Store, now_iso
from .teams import TeamRegistry
from .util.http import Http, HttpError
from .util.io import atomic_to_pickle

log = logging.getLogger(__name__)
UTC = timezone.utc


def _close_price(hist: list[tuple[int, float]], minutes: int = 30) -> float | None:
    """开球前最后 minutes 分钟成交价的中位数。冷门盘口单笔成交会在买卖价之间来回跳，只取最后一笔太吵。"""
    if not hist:
        return None
    end = hist[-1][0]
    last = [p for t, p in hist if t >= end - minutes * 60]
    return float(np.median(last)) if last else float(hist[-1][1])


def _base_zh(b) -> str:
    """注单/分歧记录里的模型版本。没有记录的是 2026-12-08 之前的旧记录（当时基础评分来自历史收盘赔率）。"""
    if b is None or (isinstance(b, float) and np.isnan(b)) or b == "":
        return "市场评分（旧）"
    return {"own": "自建模型", "own_es": "自建模型（西班牙版）", "market": "市场评分",
            "blend": "市场评分+进球模型"}.get(b, str(b))


def pin_flags(q: float, q_pin: float | None, flag_pts: float | None) -> str:
    """模型比 Pinnacle 高出 flag_pts 以上 → "pin_gap"（只标注，不影响下注）。"""
    if q_pin is None or flag_pts is None:
        return ""
    return "pin_gap" if q - q_pin >= flag_pts - 1e-9 else ""


def _goal_teams(lean: dict, home: str, away: str) -> set[str]:
    """“进球偏少 / 偏多”的看法涉及哪些球队：单队进球 = 那一队；总进球、双方都进球 = 两队。"""
    if lean.get("team"):
        return {lean["team"]}
    return {home, away}


def _same_direction(a: dict, b: dict, home: str, away: str) -> bool:
    """P2-4：两条“市场比模型更悲观”的看法方向是否相同：同为进球偏少（总进球、同一支球队的进球；
    “双方都进球 是”对两队都算），或同为看低同一支球队。"""
    if a.get("type") == "goals" and b.get("type") == "goals":
        return a.get("fewer") == b.get("fewer") and bool(_goal_teams(a, home, away) & _goal_teams(b, home, away))
    if a.get("type") == "team" and b.get("type") == "team":
        return a.get("weaker") == b.get("weaker")
    return False


class Pipeline:
    def __init__(self, cfg: dict):
        self.cfg = resolve_seasons(cfg)
        p = cfg["paths"]
        self.http = Http(p["cache_dir"], cfg["http"]["timeout_sec"], cfg["http"]["user_agent"])
        self.http.set_min_interval("site.api.espn.com", 0.4)
        self.http.set_min_interval("data-api.polymarket.com", 0.1)
        if cfg["http"].get("respect_robots", True):       # P1-8：抓网页 / RSS 前检查 robots.txt
            from .util.robots import RobotsGate
            self.http.robots = RobotsGate(self.http, "lpoly", cfg["http"].get("robots_policy", "wildcard"))
        self.reg = TeamRegistry(p["team_aliases"])
        self.store = Store(p["db"])
        self.fd = FootballData(self.http, self.reg, cfg["football_data"]["base"])
        self.us = Understat(self.http, self.reg, cfg["understat"]["base"], "La_liga", cfg["understat"]["min_interval_sec"])
        self.espn = ESPN(self.http, self.reg, cfg["espn"]["base"])
        self.odds = OddsAPI(self.http, self.reg, secret(cfg["odds_api"]["key_env"]))
        fdo = cfg.get("football_data_org", {})
        self.fdo = FootballDataOrg(self.http, self.reg, secret(fdo.get("key_env")), fdo.get("base", "https://api.football-data.org/v4"))
        self.rfef = RFEF(self.http, self.reg, cfg["rfef"]["url_templates"])
        self.gamma = Gamma(self.http, self.reg, cfg["polymarket"]["gamma_url"])
        self.clob = Clob(self.http, cfg["polymarket"]["clob_url"], cfg["polymarket"]["data_url"])
        self.divs = list(cfg["leagues"].keys())
        self._results: pd.DataFrame | None = None
        self._tables: dict[tuple[str, str], pd.DataFrame] = {}
        self.health: list[str] = []          # 本次运行的数据情况（P3-6：报告开头列出缺了什么）
        betas = Path(cfg["paths"]["models_dir"]) / "adjust_betas.json"
        if betas.exists():   # estimate-betas 命令用历史数据估出的缺阵系数
            b = json.loads(betas.read_text())
            cfg["adjustments"]["beta_att"], cfg["adjustments"]["beta_def"] = b["beta_att"], b["beta_def"]
            log.info("使用数据估计的缺阵系数 β_att=%.3f β_def=%.3f（n=%s）", b["beta_att"], b["beta_def"], b.get("n"))

    # ------------------------------------------------------------------ 数据
    @property
    def results_path(self) -> Path:
        return Path(self.cfg["paths"]["data_dir"]) / "results.pkl"

    def update_results(self) -> pd.DataFrame:
        h = self.cfg["history"]
        df = self.fd.load_history(self.divs, h["seasons"], h["current_season"])
        if df.empty:
            raise RuntimeError("没有下载到 football-data 数据，请检查网络")
        frames = []
        for s in (h["seasons"] if self.cfg["understat"].get("enabled", False) else []):   # P1-8：默认不请求 Understat
            try:
                frames.append(self.us.matches(s, current=(s >= h["current_season"])))
            except Exception as e:  # noqa: BLE001 - Understat 不可用时只用进球
                if not self.us.down:
                    log.warning("Understat %s 赛季获取失败：%s", s, e)
        us = pd.concat([f for f in frames if f is not None and not f.empty], ignore_index=True) if frames else None
        df = attach_xg(df, us)
        df = self._with_implied(df)
        atomic_to_pickle(df, self.results_path)
        n_xg = int(df["hxg"].notna().sum()) if "hxg" in df else 0
        log.info("赛果 %d 场（其中 %d 场带 xG），已保存", len(df), n_xg)
        if self.reg.unmatched:
            log.warning("以下队名未能匹配，请在 team_aliases.yaml 补充：%s", sorted(self.reg.unmatched))
        self._results = self._espn_backfill(df)
        return df

    def _with_implied(self, df: pd.DataFrame) -> pd.DataFrame:
        """每场收盘赔率反解出的 (λ主, λ客)，供市场评分使用。沿用上次算好的，只算新比赛。"""
        if not self.cfg["model"].get("market_ratings", {}).get("enabled", True):
            return df
        key = ["div", "date", "home", "away"]
        if "imp_lh" not in df and self.results_path.exists():
            try:
                old = pd.read_pickle(self.results_path)
                if "imp_lh" in old:
                    df = df.merge(old[key + ["imp_lh", "imp_la"]].drop_duplicates(key), on=key, how="left")
            except Exception as e:  # noqa: BLE001
                log.info("读取旧的赔率反解结果失败：%s", e)
        return add_implied_lambdas(df)

    def results(self) -> pd.DataFrame:
        if self._results is None:
            if not self.results_path.exists():
                return self.update_results()
            df = pd.read_pickle(self.results_path)
            if self.cfg["model"].get("market_ratings", {}).get("enabled", True) and "imp_lh" not in df:
                df = add_implied_lambdas(df)          # 旧版本的数据：补算一次并存回
                atomic_to_pickle(df, self.results_path)
            self._results = self._espn_backfill(df)
        return self._results

    def _espn_backfill(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            return self._espn_backfill_impl(df)
        except Exception as e:  # noqa: BLE001 - 补充失败不影响主流程，只用 football-data
            log.warning("ESPN 赛果补充失败（只用 football-data）：%s", e)
            self.health.append(f"ESPN 赛果补充失败：{e}")
            return df

    def _espn_backfill_impl(self, df: pd.DataFrame) -> pd.DataFrame:
        """P1-2：football-data.co.uk 的赛果常落后 4–6 天。用 ESPN 已完赛的本赛季比赛（lineups_events.pkl）补上
        df 里按 (联赛, 主, 客, 日期 ±1 天) 找不到、且本赛季还没有同一 (主, 客) 对阵的：补比分；lineups.pkl 里有这场的再补射门、射正（各队球员相加）。
        赔率等列留空，src="espn"。football-data 之后有了同一场，就以它为准（这里只补找不到的，不写回 results.pkl）。"""
        self.backfill_info = {"n": 0, "last": {}}
        dd = Path(self.cfg["paths"]["data_dir"])
        ev_path, lu_path = dd / "lineups_events.pkl", dd / "lineups.pkl"
        if df is None or df.empty or not ev_path.exists():
            return df
        try:
            E = pd.read_pickle(ev_path)
        except Exception as e:  # noqa: BLE001
            log.warning("ESPN 赛果补充：读取 %s 失败：%s", ev_path.name, e)
            return df
        season = int(self.cfg["history"]["current_season"])
        need = {"event_id", "div", "kickoff", "home", "away", "hg", "ag"}
        if not need.issubset(E.columns):
            return df
        done = E["completed"].astype(bool) if "completed" in E else pd.Series(True, index=E.index)
        E = E[done & E["div"].isin(self.divs) & E["hg"].notna() & E["ag"].notna()].copy()
        for c in ("home_raw", "away_raw"):
            if c not in E:
                E[c] = E["home" if c == "home_raw" else "away"]
        E["kickoff"] = pd.to_datetime(E["kickoff"], utc=True)
        E = E[E["kickoff"] >= pd.Timestamp(f"{season}-07-01", tz="UTC")]
        if E.empty:
            return df
        local = E["kickoff"].dt.tz_convert("Europe/Madrid")
        E["date"] = local.dt.tz_localize(None).dt.normalize().astype(df["date"].dtype)
        E["time"] = local.dt.strftime("%H:%M")
        have = set()
        for r in df[["div", "home", "away", "date"]].itertuples(index=False):
            d0 = pd.Timestamp(r.date).normalize()
            for s in (-1, 0, 1):
                have.add((r.div, r.home, r.away, d0 + pd.Timedelta(days=s)))
        # 双循环联赛里同一赛季同一 (主, 客) 只有一场：football-data 本赛季已有这一对阵（哪怕日期对不上，比如改期后
        # 两边记的日期不一样），就不从 ESPN 补，免得同一场算两次。12-14 实际遇到：Rayo Vallecano–Athletic Club，
        # football-data 记 10-10，ESPN 记 12-09，比分、射门都一样。
        pairs = set()
        if "season" in df:
            cur = df[pd.to_numeric(df["season"], errors="coerce") == season]
            pairs = set(cur[["div", "home", "away"]].itertuples(index=False, name=None))
        keep = []
        for r in E.itertuples(index=False):
            if (r.div, r.home, r.away, pd.Timestamp(r.date)) in have:
                keep.append(False)
            elif (r.div, r.home, r.away) in pairs:
                log.info("ESPN 赛果补充：%s %s vs %s 本赛季 football-data 已有（ESPN 记的日期 %s 对不上），以 football-data 为准",
                         r.div, r.home, r.away, pd.Timestamp(r.date).date())
                keep.append(False)
            else:
                keep.append(True)
        miss = E[keep].sort_values("kickoff").drop_duplicates(["div", "home", "away"], keep="first")
        if miss.empty:
            self.backfill_info["last"] = {d: str(pd.Timestamp(g["date"].max()).date()) for d, g in df.groupby("div")}
            return df
        shots = None
        if lu_path.exists():
            try:
                L = pd.read_pickle(lu_path)
                L = L[L["event_id"].isin(set(miss["event_id"]))].copy()
                for c in ("shots", "sot"):
                    L[c] = pd.to_numeric(L[c], errors="coerce")
                if not L.empty:
                    agg = L.groupby(["event_id", "side"]).agg(shots=("shots", lambda x: x.sum(min_count=1)),
                                                              sot=("sot", lambda x: x.sum(min_count=1))).reset_index()
                    shots = agg.pivot(index="event_id", columns="side", values=["shots", "sot"])
            except Exception as e:  # noqa: BLE001
                log.warning("ESPN 赛果补充：读取射门数据失败（只补比分）：%s", e)
                shots = None

        def stat(eid, col, side):
            try:
                v = shots.loc[eid, (col, side)] if shots is not None else np.nan
            except KeyError:
                v = np.nan
            return float(v) if pd.notna(v) else np.nan
        rows = []
        for r in miss.itertuples(index=False):
            rows.append({"div": r.div, "season": season, "date": r.date, "time": r.time,
                         "home_raw": r.home_raw, "away_raw": r.away_raw, "home": r.home, "away": r.away,
                         "hg": float(r.hg), "ag": float(r.ag),
                         "h_shots": stat(r.event_id, "shots", "home"), "a_shots": stat(r.event_id, "shots", "away"),
                         "h_sot": stat(r.event_id, "sot", "home"), "a_sot": stat(r.event_id, "sot", "away"),
                         "src": "espn"})
        add = pd.DataFrame(rows)
        out = pd.concat([df.assign(src=df["src"] if "src" in df else "football-data"), add], ignore_index=True)
        out = out.sort_values(["date", "div"], kind="stable").reset_index(drop=True)
        self.backfill_info = {"n": len(add), "by_div": add.groupby("div").size().to_dict(),
                              "last": {d: str(pd.Timestamp(g["date"].max()).date()) for d, g in out.groupby("div")}}
        log.info("ESPN 补了 football-data 还没有的 %d 场比赛（%s）", len(add), self.backfill_info["by_div"])
        return out

    def fixtures(self, days: int = 7, hours: float | None = None) -> pd.DataFrame:
        """未来的比赛。2026-12-14 起 days=N 表示“从现在起 N×24 小时内开球”（以前是到 UTC 第 N 天结束，
        夜间 02:00 跑 days=1 实际约 30 小时）；hours 给定时按小时数截止。抓取范围不变。"""
        today = datetime.now(UTC).date()
        frames, espn_ok = [], True
        for div, lc in self.cfg["leagues"].items():
            ev = self.espn.events_df(lc["espn"], today - timedelta(days=1), today + timedelta(days=days), ttl=600)
            espn_ok = espn_ok and self.espn.last_error is None
            if not ev.empty:
                ev = ev[~ev["completed"]].copy()
                ev["div"] = div
                frames.append(ev)
        # football-data.org：西甲官方轮次；ESPN 拿不到西甲时作为备用赛程
        comps = self.cfg.get("football_data_org", {}).get("competitions", {})
        if self.fdo.available():
            for div, comp in comps.items():
                if div not in self.cfg["leagues"]:
                    continue
                fo = self.fdo.matches(comp, today - timedelta(days=1), today + timedelta(days=days))
                if fo.empty:
                    continue
                fo = fo[~fo["completed"]].copy()
                fo["div"] = div
                have = [f for f in frames if (f["div"] == div).any()]
                if have:
                    md = {(r["home"], r["away"]): r["matchday"] for _, r in fo.iterrows()}
                    for f in have:
                        f["matchday"] = [md.get((h, a)) for h, a in zip(f["home"], f["away"])]
                else:
                    fo["event_id"] = None
                    frames.append(fo)
        if frames:
            fx = pd.concat(frames, ignore_index=True)
        else:
            log.warning("ESPN 赛程不可用，改用 football-data fixtures.csv")
            fx = self.fd.load_fixtures(self.divs)
            if fx.empty and not espn_ok and self.fd.last_error:
                raise HttpError(f"无法获取赛程：ESPN 与 football-data 都不可访问（{self.fd.last_error}）")
            if not fx.empty:
                fx["kickoff"] = pd.to_datetime(fx["date"]).dt.tz_localize("Europe/London").dt.tz_convert(UTC)
                fx["event_id"] = None
        if fx.empty:
            return fx
        now = pd.Timestamp.now(tz=UTC)
        horizon = float(hours) if hours is not None else float(days) * 24.0
        fx = fx[(fx["kickoff"] >= now - pd.Timedelta(hours=2)) & (fx["kickoff"] <= now + pd.Timedelta(hours=horizon))].copy()
        if fx.empty:
            return fx
        fx["match_key"] = fx.apply(lambda r: f"{r['kickoff']:%Y-%m-%d}|{r['home']}|{r['away']}", axis=1)
        return fx.sort_values("kickoff").reset_index(drop=True)

    # ------------------------------------------------------------------ 模型
    def _priors(self, div: str, teams: set[str], members: dict) -> dict[str, tuple[float, float]]:
        season = self.cfg["history"]["current_season"]
        conf = dict(self.cfg["model"]["newcomer_priors"])
        est = Path(self.cfg["paths"]["models_dir"]) / "newcomer_priors.json"
        if est.exists():
            conf.update(json.loads(est.read_text()))
        out = {}
        for t in teams:
            typ = newcomer_type(t, season, div, members)
            if typ:
                p = conf.get(typ, conf["unknown"])
                out[t] = (p["att"], p["def"])
        return out

    def fit(self, ref_date=None, fixtures: pd.DataFrame | None = None) -> dict[str, DCModel]:
        res = self.results()
        ref = pd.Timestamp(ref_date) if ref_date else pd.Timestamp(datetime.now(UTC).date())
        mc = self.cfg["model"]
        members = memberships(res)
        season = self.cfg["history"]["current_season"]
        models = {}
        for div in self.divs:
            d = res[res["div"] == div]
            cur = set(members.get((season, div), set()))
            if fixtures is not None and not fixtures.empty:
                f = fixtures[fixtures["div"] == div]
                cur |= set(f["home"]) | set(f["away"])
            members[(season, div)] = cur
            priors = self._priors(div, cur, members)
            m = fit_dc(d, ref, div, half_life_days=mc["half_life_days"], ridge=mc["ridge"],
                       xg_blend=mc["xg_blend"] if div == "SP1" else 0.0, priors=priors,
                       default_prior=tuple(mc["newcomer_priors"]["unknown"].values())[:2],
                       fit_rho=mc["fit_rho"], fit_draw=bool(mc["draw_inflation"].get(div, False)),
                       window_days=mc["window_days"], team_ha_ridge=mc.get("team_home_ridge"))
            mdir = Path(self.cfg["paths"]["models_dir"])
            m.save(mdir / f"{div}_dc.json")
            dp = tuple(mc["newcomer_priors"]["unknown"].values())[:2]
            own = fit_own_model(d, ref, div, m, mc.get("shot_models"), priors=priors, default_prior=dp,
                                window_days=mc["window_days"])
            if own is not m:
                own.save(mdir / f"{div}_own.json")
            mrc = mc.get("market_ratings", {})
            mk = None
            if mrc.get("enabled", True) and "imp_lh" in d:
                mk = fit_market_ratings(d, ref, div, half_life_days=mrc.get("half_life_days", 20),
                                        ridge=mrc.get("ridge", 0.03), window_days=mrc.get("window_days", 500),
                                        priors=priors, default_prior=tuple(mc["newcomer_priors"]["unknown"].values())[:2])
                if mk is None:
                    log.warning("%s 收盘赔率太少，市场评分没拟合出来，只用进球模型", div)
                else:
                    mk.save(mdir / f"{div}_market.json")
            final = build_final_model(own, mk, mrc)
            sh = (mc.get("spain") or {}).get("btts_shape") or {}
            if sh.get("enabled") and (final.meta or {}).get("base") == "own":
                th, n_oos = self._btts_tilt(res, div, ref, sh)
                if th is not None:
                    final.btts_tilt = th
                    final.meta = {**(final.meta or {}), "base": "own_es",
                                  "btts_shape": {"theta": round(th, 4), "oos_matches": n_oos,
                                                 "half_life_days": sh.get("half_life_days", 365)}}
            final.save(mdir / f"{div}.json")
            parts = "、".join(f"{x['stat']} {x['w']:.0%}" for x in (final.meta.get("parts") or []))
            log.info("%s 模型：%s；μ=%.3f 主场=%.3f ρ=%.3f 放大=%.2f 双方进球形状 θ=%.3f，进球模型 %d 场", div,
                     "市场评分为主" if final.meta.get("base") == "market" else
                     "自建模型·西班牙版" if final.meta.get("base") == "own_es" else
                     "市场评分 + 自建模型" if final.meta.get("base") == "blend" else
                     f"自建模型（进球 {final.meta.get('w_goals', 1):.0%}、{parts}）" if parts else "自建模型（只有进球）",
                     final.mu, final.home_adv, final.rho, final.stretch, final.btts_tilt, m.meta["n_matches"])
            models[div] = final
        return models

    def _btts_tilt(self, res: pd.DataFrame, div: str, ref: pd.Timestamp, sh: dict) -> tuple[float | None, int]:
        """比分形状参数 θ：先用同一套模型对过去 window_days 天做滚动回测（每周重拟合，只用当时之前的数据），
        再在这些样本外预测上估计 θ。约需几秒。"""
        from . import backtest as bt
        from .model.spain import tilt_from_preds
        mc = copy.deepcopy(self.cfg["model"])
        mc.setdefault("spain", {})["btts_shape"] = {**sh, "enabled": False}
        start = ref - pd.Timedelta(days=float(sh.get("window_days", 1100)))
        try:
            oos = bt.walk_forward(res, div, start, ref, mc, memberships(res), dict(mc["newcomer_priors"]), 7)
        except Exception as e:  # noqa: BLE001
            log.warning("%s 比分形状参数估计失败（%s），本次不校正", div, e)
            return None, 0
        if oos.empty:
            return None, 0
        th = tilt_from_preds(oos, ref, sh.get("half_life_days", 365), sh.get("window_days", 1100),
                             sh.get("ridge", 0.5), sh.get("min_matches", 300))
        return th, int(len(oos))

    def load_models(self) -> dict[str, DCModel]:
        out = {}
        for div in self.divs:
            p = Path(self.cfg["paths"]["models_dir"]) / f"{div}.json"
            if p.exists():
                out[div] = DCModel.load(p)
        age = self.model_age_days(out)
        if age is not None and age > 3:     # P1-2：夜间 fit 失败时会一直沿用旧模型，这里要看得见
            log.warning("模型已 %d 天没更新（拟合日期 %s），先运行 fit", age,
                        min((m.fit_date for m in out.values() if m.fit_date), default="?"))
            self.health.append(f"模型已 {age} 天没更新")
        self.health += self.stale_results()
        return out

    def stale_results(self, now=None) -> list[str]:
        """赛季进行中（8 月下旬到次年 5 月底）某个级别的最新赛果太旧：模型每晚照常重拟合，看上去是新的，
        其实少了最近几轮。返回要提示的话，空列表 = 正常。"""
        today = pd.Timestamp(now or datetime.now(UTC).date())
        days = int(self.cfg["history"].get("stale_days") or 0)
        if days <= 0 or today.month in (6, 7) or (today.month == 8 and today.day < 29):
            return []
        if self._results is None and not self.results_path.exists():
            return []                       # 还没下载过赛果：fit 自己会报错，这里不为了提示去联网
        res = self.results()
        out = []
        for div in self.divs:
            last = pd.to_datetime(res.loc[res["div"] == div, "date"]).max() if len(res) else pd.NaT
            if pd.isna(last) or (today - last).days > days:
                out.append(f"{div} 的最新赛果停在 {'（没有）' if pd.isna(last) else last.date()}，超过 {days} 天没更新")
        return out

    def report_meta(self) -> dict:
        """报告开头的“数据情况”：模型数据截至哪天、ESPN 补了几场、本次运行哪些来源出了问题、结算核对不一致的记录。"""
        info = getattr(self, "backfill_info", None) or {}
        mism = []
        try:
            for t in ("bets", "disagreements"):
                extra = ", invalid_reason" if t == "disagreements" else ", NULL AS invalid_reason"
                for r in self.store.query(f"SELECT id, match_key, home, away, label, outcome{extra} FROM {t} "
                                          "WHERE settle_mismatch=1"):
                    mism.append({"table": t, **r})
        except Exception:  # noqa: BLE001
            pass
        robots = getattr(self.http, "robots", None)
        skipped = robots.summary() if robots is not None and hasattr(robots, "summary") else {}
        health = list(dict.fromkeys(self.health))
        llm = getattr(self, "last_llm", None)
        dead = llm.dead_reason() if llm is not None and hasattr(llm, "dead_reason") else None
        if dead:
            health.append(f"大模型全部停用：{dead}")
        if skipped:
            health.append("因 robots.txt 跳过：" + "，".join(f"{d} × {n}" for d, n in skipped.items()))
        health += self.last_news_health()     # 2026-12-15：夜间 news 那一步的 RSS / 伤停名单 / 大名单保险情况
        return {"health": health, "data_last": info.get("last", {}),
                "espn_backfill": info.get("n", 0), "espn_backfill_by_div": info.get("by_div", {}),
                "settle_mismatch": mism, "strategy": self.cfg["betting"].get("strategy")}

    @staticmethod
    def model_age_days(models: dict) -> int | None:
        dates = [pd.Timestamp(m.fit_date) for m in models.values() if getattr(m, "fit_date", None)]
        if not dates:
            return None
        return int((pd.Timestamp(datetime.now(UTC).date()) - min(dates)).days)

    # ------------------------------------------------------------------ 调整层输入
    def importance_table(self, div: str, team: str) -> pd.DataFrame | None:
        key = (div, team)
        if key in self._tables:
            return self._tables[key]
        adj = self.cfg["adjustments"]
        att_w, def_w = adj["position_att_weight"], adj["position_def_weight"]
        table = None
        if div == "SP1" and self.cfg["understat"].get("enabled", False):
            season = self.cfg["history"]["current_season"]
            try:
                pl = self.us.players(season, current=True)
                if pl.empty or pl["games"].max() < 4:
                    pl = pd.concat([pl, self.us.players(season - 1)], ignore_index=True)
                table = PI.from_understat(pl, team, att_w, def_w)
            except Exception as e:  # noqa: BLE001
                log.info("Understat 球员数据不可用（%s）：%s", team, e)
        if (table is None or table.empty) and adj["espn_lineup_history"].get(div):
            table = self._table_from_espn(div, team, att_w, def_w)
        self._tables[key] = table
        return table

    def _recent_presence(self, div: str, team: str, n: int = 6) -> list[tuple[float, set]] | None:
        """本队最近 n 场联赛：[(距今天数, 出场球员集合)]。没有首发数据时返回 None。"""
        key = ("presence", div, team, n)
        if key in self._tables:
            return self._tables[key]
        league = self.cfg["leagues"][div]["espn"]
        today = datetime.now(UTC).date()
        out = None
        try:
            ev = self.espn.events_df(league, today - timedelta(days=70), today, ttl=3600)
        except Exception:  # noqa: BLE001
            ev = pd.DataFrame()
        if not ev.empty:
            ev = ev[ev["completed"] & ((ev["home"] == team) | (ev["away"] == team))].sort_values("kickoff").tail(n)
            rows = []
            now = pd.Timestamp.now(tz=UTC)
            for _, r in ev.iterrows():
                lu = self.espn.lineups(league, r["event_id"], ttl=-1)
                if lu.empty:
                    continue
                t = lu[lu["team"] == team]
                if t.empty:
                    continue
                played = set(t[t["starter"] | t["subbed_in"]]["player"])
                rows.append(((now - r["kickoff"]).total_seconds() / 86400, played))
            out = rows or None
        self._tables[key] = out
        return out

    @staticmethod
    def priced_fraction(player: str, presence: list[tuple[float, set]] | None, half_life: float) -> float | None:
        """球员在最近几场里缺席的权重占比（权重和市场评分一样按半衰期衰减）。没有数据返回 None。"""
        if not presence:
            return None
        num = den = 0.0
        for age, played in presence:
            w = 0.5 ** (max(age, 0.0) / half_life)
            den += w
            if not any(_same_player(player, p) for p in played):
                num += w
        return num / den if den else None

    def _table_from_espn(self, div: str, team: str, att_w: dict, def_w: dict, n_matches: int = 8) -> pd.DataFrame | None:
        league = self.cfg["leagues"][div]["espn"]
        today = datetime.now(UTC).date()
        ev = self.espn.events_df(league, today - timedelta(days=70), today, ttl=3600)
        if ev.empty:
            return None
        ev = ev[ev["completed"] & ((ev["home"] == team) | (ev["away"] == team))].sort_values("kickoff").tail(n_matches)
        frames = []
        for eid in ev["event_id"]:
            lu = self.espn.lineups(league, eid, ttl=-1)
            if not lu.empty:
                lu["event_id"] = eid
                frames.append(lu)
        if not frames:
            return None
        return PI.from_lineups(pd.concat(frames, ignore_index=True), team, att_w, def_w)

    def _rest_days(self, fixtures: pd.DataFrame) -> dict[tuple[str, str], float]:
        leagues = [lc["espn"] for lc in self.cfg["leagues"].values()] + self.cfg["espn"]["extra_competitions"]
        rec = self.espn.recent_matches(leagues, days_back=21, days_fwd=10)
        out = {}
        if rec.empty:
            return out
        for _, f in fixtures.iterrows():
            for team in (f["home"], f["away"]):
                prev = rec[((rec["home"] == team) | (rec["away"] == team)) & (rec["kickoff"] < f["kickoff"] - pd.Timedelta(hours=6))]
                if not prev.empty:
                    out[(f["match_key"], team)] = (f["kickoff"] - prev["kickoff"].max()).total_seconds() / 86400
        return out

    def _team_matches(self, div: str) -> dict[str, list]:
        """各队本赛季已完赛联赛的开球时间（UTC，升序）。ESPN 赛程（每个联赛每月一次请求，缓存 1 小时）；
        取不到时退回 lineups_events.pkl。RFEF 停赛按日期顺序判断用（P0-3）。"""
        season = int(self.cfg["history"]["current_season"])
        start = datetime(season, 7, 1, tzinfo=UTC).date()
        today = datetime.now(UTC).date()
        ev = pd.DataFrame()
        try:
            ev = self.espn.events_df(self.cfg["leagues"][div]["espn"], start, today, ttl=3600)
        except Exception as e:  # noqa: BLE001
            log.warning("ESPN 赛程取不到（%s），改用 lineups_events.pkl", e)
        if ev.empty or self.espn.last_error is not None:
            p = Path(self.cfg["paths"]["data_dir"]) / "lineups_events.pkl"
            if p.exists():
                ev = pd.read_pickle(p)
                ev = ev[ev["div"] == div] if "div" in ev else ev
        if ev.empty:
            return {}
        ev = ev[ev["completed"].astype(bool)].copy()
        ev["kickoff"] = pd.to_datetime(ev["kickoff"], utc=True)
        ev = ev[ev["kickoff"] >= pd.Timestamp(start, tz="UTC")].sort_values("kickoff")
        out: dict[str, list] = {}
        for r in ev.itertuples(index=False):
            for t in (r.home, r.away):
                out.setdefault(t, []).append(r.kickoff)
        return out

    def _next_rounds(self, div: str, teams: set[str], fixtures: pd.DataFrame | None = None) -> dict[str, int]:
        """各队下一场联赛的轮次：优先用 football-data.org 的官方 matchday，否则按本季已赛场数 + 1。"""
        res = self.results()
        season = self.cfg["history"]["current_season"]
        d = res[(res["div"] == div) & (res["season"] == season)]
        official = {}
        if fixtures is not None and "matchday" in fixtures:
            for _, r in fixtures[(fixtures["div"] == div) & fixtures["matchday"].notna()].sort_values("kickoff").iterrows():
                for t in (r["home"], r["away"]):
                    official.setdefault(t, int(r["matchday"]))
        out = {}
        for t in teams:
            out[t] = official.get(t, int(((d["home"] == t) | (d["away"] == t)).sum()) + 1)
        return out

    # ------------------------------------------------------------------ 伤停：结构化来源 + 常规首发重要度
    def lineup_history(self) -> pd.DataFrame | None:
        """ESPN 历史比赛大名单（lineups 命令维护），带开球时间。"""
        if "_lineups" not in self._tables:
            path = Path(self.cfg["paths"]["data_dir"]) / "lineups.pkl"
            ev_path = path.with_name("lineups_events.pkl")
            df = None
            if path.exists() and ev_path.exists():
                try:
                    L = pd.read_pickle(path)
                    E = pd.read_pickle(ev_path)[["event_id", "kickoff"]]
                    df = L.merge(E, on="event_id", how="inner")
                except Exception as e:  # noqa: BLE001
                    # P3-4：文件坏了不能悄悄换成另一套缺阵算法（以前只打 warning 返回 None）
                    raise RuntimeError(f"历史名单文件读取失败（{path.name} / {ev_path.name}）：{e}。"
                                       f"先从备份恢复，或删掉这两个文件后重新运行 lineups") from e
            self._tables["_lineups"] = df
        return self._tables["_lineups"]

    def refresh_status(self, max_age_h: float | None = None, force: bool = False) -> int:
        """抓 Biwenger、FútbolFantasy 的伤停名单存进 player_status（距上次抓取不到 max_age_h 小时就跳过）。"""
        from .news.structured import fetch_all
        sc = self.cfg["news"].get("structured", {})
        if not sc.get("enabled", True):
            return 0
        max_age_h = sc.get("refresh_hours", 4) if max_age_h is None else max_age_h
        last = self.store.query("SELECT MAX(fetched) AS t FROM player_status")
        if not force and last and last[0]["t"]:
            age = (datetime.now(UTC) - datetime.fromisoformat(last[0]["t"])).total_seconds() / 3600
            if age < max_age_h:
                return 0
        sources = tuple(sc.get("sources", ["biwenger", "futbolfantasy"]))
        rows = fetch_all(self.http, self.reg, tuple(self.divs), sources, ttl=sc.get("cache_sec", 1800))
        fetched = now_iso()
        with self.store.transaction():          # P3-3：一次提交
            for r in rows:
                self.store.insert("player_status", r.as_row(fetched))
        log.info("伤停名单：%d 条（%s）", len(rows), ", ".join(sorted({r.source for r in rows})) or "无")
        self.health += self.structured_zero_lines(rows, sources)
        return len(rows)

    def structured_zero_lines(self, rows: list, sources) -> list[str]:
        """配置里的结构化伤停来源这次在某个联赛抓到 0 条（来源取不到、被 robots.txt 挡住或改版）→ 写进“数据情况”。
        2026-12-15 起结构化名单只剩 FútbolFantasy 一家（decisions_20261215.md 第 1 项风险 1）。"""
        from collections import Counter
        got = Counter((r.source, r.div) for r in rows)
        div_zh = {"SP1": "西甲", "SP2": "西乙"}
        out = []
        for src in sources:
            for div in self.divs:
                if not got.get((src, div)):
                    out.append(f"伤停名单 {src} {div_zh.get(div, div)}这次抓到 0 条（取不到、被 robots.txt 跳过或改版）")
        return out

    def _status_reports(self, team: str, as_of: datetime) -> list[dict]:
        """每个结构化来源只取 as_of 之前最近一次抓取的结果。"""
        sc = self.cfg["news"].get("structured", {})
        pmap = sc.get("p_out", {})
        out = []
        for src in sc.get("sources", ["biwenger", "futbolfantasy"]):
            t = self.store.query("SELECT MAX(fetched) AS t FROM player_status WHERE source=? AND fetched<=?",
                                 (src, as_of.isoformat()))
            if not t or not t[0]["t"]:
                continue
            age_h = (as_of - datetime.fromisoformat(t[0]["t"])).total_seconds() / 3600
            if age_h > sc.get("max_age_hours", 36):
                continue
            for r in self.store.query("SELECT * FROM player_status WHERE source=? AND fetched=? AND team=?",
                                      (src, t[0]["t"], team)):
                st = r["status"]
                p = pmap.get(src, {}).get(st)
                if st == "doubtful" and r["start_pct"] is not None and src == "futbolfantasy":
                    pct = float(r["start_pct"])
                    p = next(v for lim, v in sc.get("ff_doubt_by_start_pct", [[0, 0.8], [30, 0.6], [60, 0.35], [101, 0.2]])
                             if pct <= lim) if pct is not None else p
                if p is None:
                    continue
                out.append({"player": r["player"], "p": float(p), "status": st, "source": src,
                            "weight": float(sc.get("weight", {}).get(src, 0.8)), "age_h": age_h,
                            "evidence": r["detail"] or ""})
        return out

    def build_contexts(self, fixtures: pd.DataFrame, as_of: datetime,
                       market_divs: set[str] | None = None) -> dict[tuple[str, str], TeamContext]:
        """每队缺阵名单：RFEF 停赛公告、Biwenger / FútbolFantasy 伤停名单、AI 读新闻抽出的事实、
        开赛前公布的大名单。同一球员的多条报告按 来源权重 × 可信度 × 时效（半衰期 24 小时）加权平均成
        “进不了大名单的概率” p_out；官方停赛直接记 1。重要度只算常规首发（absence.usual_xi）。"""
        from .model.absence import match_official, match_player, usual_xi
        adj = self.cfg["adjustments"]
        status_p = adj["status_p_out"]
        role_share = adj["role_share"]
        res = self.results()
        rest = self._rest_days(fixtures) if adj.get("rest", {}).get("coef_per_day") else {}
        n_new = 0
        try:
            n_new = self.refresh_status()
        except Exception as e:  # noqa: BLE001
            log.warning("伤停名单更新失败：%s", e)
            self.health.append(f"伤停名单更新失败：{e}")
        # P1-3：这次扫描里刚抓的名单写库时间一定晚于 as_of，按 as_of 取会把它排除掉、用上一次的
        status_as_of = datetime.now(UTC) if n_new > 0 else as_of
        hl_h = float(self.cfg["news"].get("half_life_hours", 24))
        L = self.lineup_history()
        ctxs: dict[tuple[str, str], TeamContext] = {}
        for div in fixtures["div"].unique():
            f = fixtures[fixtures["div"] == div]
            teams = set(f["home"]) | set(f["away"])
            reds, qbar = red_card_rates(res[res["div"] == div], as_of, adj["red_card"]["shrink_matches"])
            susp = {}
            if self.cfg["rfef"]["enabled"]:
                try:
                    # P0-3：按日期顺序判断停赛是否服完（不再用“已踢场数 + 1”推轮次）
                    susp = self.rfef.active_suspensions(div, self._team_matches(div), self.cfg["rfef"]["lookback_rounds"])
                except Exception as e:  # noqa: BLE001
                    log.warning("RFEF 停赛公告获取失败：%s", e)
                    self.health.append(f"RFEF 停赛公告获取失败：{e}")
            for _, row in f.iterrows():
                lineup = pd.DataFrame()
                mins_to_ko = (row["kickoff"] - pd.Timestamp(as_of)).total_seconds() / 60
                if row.get("event_id") and mins_to_ko <= 90:
                    lineup = self.espn.lineups(self.cfg["leagues"][div]["espn"], row["event_id"], ttl=300)
                for team in (row["home"], row["away"]):
                    table = usual_xi(L, team, as_of) if L is not None else None
                    if table is None:
                        table = self.importance_table(div, team)
                    xi_table = table is not None and "in_xi" in table
                    reports: list[dict] = []
                    for sres in susp.get(team, []):
                        # P0-3：RFEF 用全名对人；“最终”（p=1、压过其他来源）只在全名对上常规首发时保留
                        hit = match_official(table, sres.get("player_full", ""), sres["player"]) if xi_table else None
                        ev = (f"{sres.get('reason', '')}（第 {sres.get('jornada', '?')} 轮公告，还差 "
                              f"{sres.get('remaining', sres.get('matches', 1))} 场）")
                        reports.append({"player": hit["player"] if hit else sres["player"],
                                        "player_full": sres.get("player_full"), "p": 1.0, "status": "suspended",
                                        "source": "rfef", "weight": 1.0, "age_h": 0.0, "evidence": ev,
                                        "final": bool(hit and hit.get("in_xi")) if xi_table else True, "_hit": hit})
                    others = self._status_reports(team, status_as_of) + player_availability(
                        self.store, team, as_of, status_p, hours=self.cfg["news"]["lookback_hours"], half_life_h=hl_h, raw=True,
                        blocked_domains=self.cfg["news"].get("blocked_domains") or [])
                    for rp in others:
                        rp["_hit"] = match_player(table, rp["player"]) if xi_table else None
                        reports.append(rp)
                    # 合并同一球员的多条报告：先各自对到表里的球员，对上的按表里的名字分组；对不上的才按名字相似合并
                    # （这样 RFEF 的昵称 “ARNAU” 不会再和别人的条目并在一起）
                    entries: list[dict] = []
                    for rp in reports:
                        h = rp.get("_hit")
                        if h:
                            e = next((e for e in entries if e.get("_hit") and e["_hit"]["player"] == h["player"]), None)
                        else:
                            e = next((e for e in entries if not e.get("_hit") and _same_player(e["player"], rp["player"])), None)
                        if e is not None:
                            e["reports"].append(rp)
                        else:
                            entries.append({"player": h["player"] if h else rp["player"], "reports": [rp], "_hit": h})
                    for e in entries:
                        fin = [r for r in e["reports"] if r.get("final")]
                        if fin:
                            e["p_out"] = 1.0
                        else:
                            num = den = 0.0
                            for r in e["reports"]:
                                wgt = r["weight"] * 0.5 ** (r["age_h"] / hl_h)
                                num += wgt * r["p"]
                                den += wgt
                            e["p_out"] = num / den if den else 0.0
                        latest = min(e["reports"], key=lambda r: r["age_h"])
                        e["status"] = latest["status"]
                        e["source"] = "+".join(sorted({r["source"] for r in e["reports"]}))
                        e["evidence"] = latest.get("evidence", "")
                        e["role"] = next((r.get("role") for r in e["reports"] if r.get("role")), "unknown")
                    confirmed = False
                    if not lineup.empty:
                        lt = lineup[lineup["team"] == team]
                        if int(lt["starter"].sum()) >= 11:
                            # 首发已公布。名单里有替补时（ESPN 通常给全 18–23 人）就知道谁没进大名单：在 = 0、不在 = 1；
                            # 进名单没首发的不计（回测里影响小且不显著）。只有 11 名首发时，没首发的常规主力按 benched 处理。
                            confirmed = True
                            squad = list(lt["player"])
                            full_squad = len(lt) > 11
                            for e in entries:
                                if any(_same_player(e["player"], q) for q in squad):
                                    e.update(p_out=0.0, status="in_squad")
                                elif full_squad:
                                    e.update(p_out=1.0, status="not_in_squad")
                                e["source"] = e["source"] + "+lineup"
                            if table is not None and "in_xi" in table:
                                regs = table[table["in_xi"]]
                            elif table is not None and "minutes_share" in table:
                                regs = table[table["minutes_share"] >= 0.5]
                            else:
                                regs = None
                            if regs is not None:
                                for _, pr in regs.iterrows():
                                    if any(_same_player(pr["player"], q) for q in squad) or \
                                            any(_same_player(pr["player"], e["player"]) for e in entries):
                                        continue
                                    entries.append({"player": pr["player"],
                                                    "p_out": 1.0 if full_squad else status_p["benched"],
                                                    "status": "not_in_squad" if full_squad else "benched",
                                                    "source": "lineup", "evidence": "", "role": "unknown", "reports": []})
                    for e in entries:
                        if xi_table:
                            hit = e.get("_hit") or (match_player(table, e["player"]) if "_hit" not in e else None)
                        else:
                            hit = PI.lookup(table, e["player"])
                        if hit:
                            e.update(att_imp=hit["att_imp"], def_imp=hit["def_imp"], matched=hit["player"],
                                     in_xi=hit.get("in_xi"))
                        elif xi_table:
                            e.update(att_imp=0.0, def_imp=0.0, matched=None, in_xi=False)   # 不在近期名单里 = 不是常规首发
                        else:                                                              # 没有名单数据：按角色给份额
                            share = role_share.get(e.get("role", "unknown"), role_share["unknown"])
                            e.update(att_imp=share, def_imp=share * 0.7, matched=None, in_xi=None)
                        e.pop("reports", None)
                        e.pop("_hit", None)
                    ev_eff, evs = team_event_effect(self.store, team, as_of, adj["team_event_effects"],
                                                    hours=self.cfg["news"]["lookback_hours"],
                                                    blocked_domains=self.cfg["news"].get("blocked_domains") or [])
                    ctx = TeamContext(
                        team=team, missing=[e for e in entries if e["p_out"] > 0.01],
                        red_q=reds.get(team, qbar) if adj["red_card"].get("enabled", True) else None,
                        rest_days=rest.get((row["match_key"], team)), event_effect=ev_eff, events=evs,
                        lineup_confirmed=confirmed, priced_in=[])
                    ctxs[(row["match_key"], team)] = ctx
                    self._snapshot(row, team, table, entries, ctx, as_of)
        return ctxs

    def _snapshot(self, row, team: str, table: pd.DataFrame | None, entries: list[dict], ctx: TeamContext,
                  as_of: datetime) -> None:
        """记下这一刻对常规首发的判断（news-check 赛后拿 ESPN 大名单核对命中率）。"""
        try:
            with self.store.transaction():          # P3-3：一队一次提交
                self._snapshot_rows(row, team, table, entries, ctx, as_of)
        except Exception as ex:  # noqa: BLE001
            log.warning("缺阵快照写入失败：%s", ex)

    def _snapshot_rows(self, row, team: str, table: pd.DataFrame | None, entries: list[dict], ctx: TeamContext,
                       as_of: datetime) -> None:
        m_att, m_def = ctx.missing_shares()
        base = {"created": as_of.isoformat(), "match_key": row["match_key"], "div": row["div"],
                "kickoff": pd.Timestamp(row["kickoff"]).isoformat(), "team": team, "m_att": m_att, "m_def": m_def}
        seen = set()
        if table is not None and "in_xi" in table:
            for _, pr in table[table["in_xi"]].iterrows():
                e = next((e for e in entries if e.get("matched") == pr["player"]), None)
                seen.add(pr["player"])
                self.store.insert("availability_snapshots", {
                    **base, "player": pr["player"], "in_xi": 1, "att_imp": float(pr["att_imp"]),
                    "def_imp": float(pr["def_imp"]), "p_out": float(e["p_out"]) if e else 0.0,
                    "status": e["status"] if e else "", "sources": e["source"] if e else ""})
        for e in entries:
            if e.get("matched") in seen:
                continue
            self.store.insert("availability_snapshots", {
                **base, "player": e["player"], "in_xi": int(bool(e.get("in_xi"))), "att_imp": e.get("att_imp", 0.0),
                "def_imp": e.get("def_imp", 0.0), "p_out": float(e["p_out"]), "status": e.get("status", ""),
                "sources": e.get("source", "")})

    # ------------------------------------------------------------------ 预测
    def _pinnacle_lambdas(self, divs, ttl: float = 1800) -> dict[tuple[str, str], tuple[float, float]]:
        """Pinnacle 去水 1X2（+ 2.5 球大小）反解出的 λ。The Odds API 每个联赛一次请求，缓存 ttl 秒。"""
        if not self.odds.available():
            return {}
        out = {}
        oc = self.cfg["odds_api"]
        for div in divs:
            ev = self.odds.odds(self.cfg["leagues"][div]["odds_api"], markets=tuple(oc["markets"]),
                                bookmakers=oc["bookmakers"], regions=oc["regions"], ttl=ttl)
            cons = self.odds.consensus(ev, oc["devig"])
            if cons.empty or "p_home" not in cons:
                continue
            for _, r in cons.dropna(subset=["p_home"]).iterrows():
                p_over = r.get("p_over") if r.get("total_line") == 2.5 else None
                p_over = None if p_over is None or pd.isna(p_over) else float(p_over)
                out[(r["home"], r["away"])] = implied_lambdas(r["p_home"], r["p_draw"], r["p_away"], p_over)
        return out

    def _market_anchor(self, fixtures: pd.DataFrame) -> dict[tuple[str, str], tuple[float, float]]:
        if self.cfg["model"]["model_weight"] >= 1.0:
            return {}
        return self._pinnacle_lambdas(fixtures["div"].unique(), ttl=1800)

    def predict(self, fixtures: pd.DataFrame, models: dict[str, DCModel] | None = None,
                as_of: datetime | None = None, use_adjustments: bool = True) -> list[dict]:
        as_of = as_of or datetime.now(UTC)
        models = models or self.load_models() or self.fit(fixtures=fixtures)
        market_divs = {d for d, m in models.items() if (m.meta or {}).get("base") in ("market", "blend")}
        ctxs = self.build_contexts(fixtures, as_of, market_divs) \
            if use_adjustments and self.cfg["adjustments"]["enabled"] else {}
        anchor = self._market_anchor(fixtures)
        mg = self.cfg["model"]["max_goals"]
        preds = []
        for _, r in fixtures.iterrows():
            m = models.get(r["div"])
            if m is None:
                continue
            lh0, la0 = m.lambdas(r["home"], r["away"])
            anchored = (r["home"], r["away"]) in anchor
            if anchored:
                lh0, la0 = blend_lambdas((lh0, la0), anchor[(r["home"], r["away"])], self.cfg["model"]["model_weight"])
            hc = ctxs.get((r["match_key"], r["home"]), TeamContext(r["home"]))
            ac = ctxs.get((r["match_key"], r["away"]), TeamContext(r["away"]))
            lh, la, parts = adjust_lambdas(lh0, la0, hc, ac, self.cfg["adjustments"]) if ctxs else (lh0, la0, {})
            M = score_matrix(lh, la, m.rho, m.draw_infl, mg, getattr(m, "btts_tilt", 0.0))
            pred = {"match_key": r["match_key"], "div": r["div"], "kickoff": r["kickoff"].isoformat(),
                    "home": r["home"], "away": r["away"], "event_id": r.get("event_id"),
                    "lh_base": lh0, "la_base": la0, "lh": lh, "la": la, "rho": m.rho, "draw_infl": m.draw_infl,
                    "btts_tilt": getattr(m, "btts_tilt", 0.0),
                    "parts": parts, "table": market_table(M), "M": M,
                    "home_missing": hc.missing, "away_missing": ac.missing,
                    "home_priced_in": hc.priced_in, "away_priced_in": ac.priced_in,
                    "events": {r["home"]: hc.events, r["away"]: ac.events},
                    "lineup_confirmed": hc.lineup_confirmed and ac.lineup_confirmed,
                    "anchored": anchored, "model_base": (m.meta or {}).get("base") or "own",
                    "unknown_team": [t for t in (r["home"], r["away"]) if t not in m.attack]}
            preds.append(pred)
            self.store.insert("predictions", {
                "created": now_iso(), "match_key": pred["match_key"], "div": pred["div"], "kickoff": pred["kickoff"],
                "home": pred["home"], "away": pred["away"], "lh_base": lh0, "la_base": la0, "lh": lh, "la": la,
                "probs": json.dumps(pred["table"]), "adjustments": json.dumps(parts)})
        return preds

    # ------------------------------------------------------------------ 新闻
    def _prefilter_news(self, by_team: dict, teams: list[str], L: pd.DataFrame, now: datetime, ex,
                        dry_run: bool = False) -> dict:
        """P3-1 预筛：文章里提到本队本赛季出过场的球员、或有名单 / 伤病报告 / 换帅类关键词，才交给大模型。
        dry_run=True（news --collect-only）：只统计，不在 extracted 里记 prefilter-skip。"""
        from .model.absence import season_start
        from .news.extract import prefilter_keep, squad_tokens
        s0 = pd.Timestamp(season_start(now)).tz_localize("UTC")
        ko = pd.to_datetime(L["kickoff"], utc=True)
        cur = L[ko >= s0]
        skipped = []
        out = dict(by_team)
        for t in teams:
            toks = squad_tokens(cur.loc[cur["team"] == t, "player"].dropna().unique().tolist())
            keep = []
            for a in by_team.get(t, []):
                if not toks or prefilter_keep(a, toks):     # 没有名单数据的球队不筛
                    keep.append(a)
                elif not ex._already(a.id, t):
                    skipped.append((a.id, t))
            out[t] = keep
            self.news_prefilter["kept"] += len(keep)
        self.news_prefilter["skipped"] = len(skipped) if dry_run else ex.mark_skipped(skipped)
        log.info("新闻预筛：保留 %d 篇（文章×球队），跳过 %d 篇（没提到本队球员、也没有名单类关键词）",
                 self.news_prefilter["kept"], self.news_prefilter["skipped"])
        return out

    def run_news(self, fixtures: pd.DataFrame, collect_only: bool = False) -> dict:
        """采集新闻 → 预筛 → 大模型抽取 → 写库。collect_only=True（news --collect-only）：只采集和预筛，
        不调大模型、不写库（伤停名单也只统计条数不入库），返回按球队 / 域名的统计（_collect_summary）。"""
        from .news.extract import Extractor
        from .news.llm import LLMClient
        from .news.sources import NewsCollector

        nc_cfg = self.cfg["news"]
        llm = None
        structured = None
        if collect_only:
            structured = self._structured_counts()
        else:
            llm = LLMClient(self.cfg["llm"], self.store)
            if not llm.available():
                raise RuntimeError("没有配置可用的大模型 API key（见 README 第 2 步）")
            try:
                self.refresh_status(force=True)         # 结构化伤停名单（不用大模型）
            except Exception as e:  # noqa: BLE001
                log.warning("伤停名单更新失败：%s", e)
                self.health.append(f"伤停名单更新失败：{e}")
        from .model.absence import usual_xi
        nc = NewsCollector(self.http, self.reg, nc_cfg)
        self.news_collector = nc
        fixtures = fixtures.sort_values("kickoff")           # P3-1：先处理先开球的比赛
        teams = sorted(set(fixtures["home"]) | set(fixtures["away"]))
        log.info("采集 %d 支球队的新闻……", len(teams))
        by_team = nc.collect(teams)
        self.health += nc.health
        collected = {t: list(v) for t, v in by_team.items()}
        ex = Extractor(llm, self.store, self.reg, nc.tier, batch_size=int(nc_cfg.get("batch_size", 5)),
                       batch_titles=nc_cfg.get("batch_titles"), batch_fulltext=nc_cfg.get("batch_fulltext"),
                       batch_chars=int(nc_cfg.get("batch_chars", 6000)),
                       squad_guard=int(nc_cfg.get("squad_guard_min", 6) or 0))
        self.last_llm = llm
        L = self.lineup_history()
        now = datetime.now(UTC)
        regulars = {}
        for t in teams:
            tab = usual_xi(L, t, now) if L is not None else None
            if tab is not None:
                regulars[t] = list(tab[tab["in_xi"]]["player"])
        self.news_prefilter = {"kept": 0, "skipped": 0}
        if nc_cfg.get("prefilter", True) and L is not None:
            try:
                by_team = self._prefilter_news(by_team, teams, L, now, ex, dry_run=collect_only)
            except Exception as e:  # noqa: BLE001 - 预筛出错就不筛，全部交给大模型
                log.warning("新闻预筛出错（这次不筛）：%s", e)
        if collect_only:
            return self._collect_summary(fixtures, teams, collected, by_team, nc, ex, structured)
        jobs = []
        for _, r in fixtures.iterrows():
            desc = f"{r['home']} vs {r['away']}, {r['kickoff']:%Y-%m-%d %H:%M} UTC ({self.cfg['leagues'][r['div']]['name']})"
            arts = {t: by_team.get(t, []) for t in (r["home"], r["away"])}
            if any(arts.values()):
                jobs.append(([r["home"], r["away"]], desc, arts,
                             {t: regulars.get(t, []) for t in (r["home"], r["away"])}))
        stats = ex.run_matches(jobs)
        from .teams import zh
        self.news_guard_hits = list(ex.guard_hits)
        for g in ex.guard_hits:
            self.health.append(f"大名单保险：丢弃了{zh(g['team'])}的 {g['n']} 条“不在大名单”（{g['domain']}：{g['title'][:60]}）")
        self._save_news_health()
        return stats

    def _structured_counts(self) -> dict:
        """news --collect-only：结构化伤停名单只抓、只数条数，不写库。"""
        from collections import Counter
        from .news.structured import fetch_all
        sc = self.cfg["news"].get("structured", {})
        if not sc.get("enabled", True):
            return {}
        sources = tuple(sc.get("sources", ["biwenger", "futbolfantasy"]))
        try:
            rows = fetch_all(self.http, self.reg, tuple(self.divs), sources, ttl=sc.get("cache_sec", 1800))
        except Exception as e:  # noqa: BLE001
            self.health.append(f"伤停名单获取失败：{e}")
            return {}
        self.health += self.structured_zero_lines(rows, sources)
        return dict(Counter(f"{r.source} {r.div}" for r in rows))

    def _collect_summary(self, fixtures, teams, collected: dict, kept: dict, nc, ex, structured) -> dict:
        """news --collect-only 的输出：每队采到几篇（其中官网几篇）、预筛后几篇、其中还没抽取过的几篇；按来源域名的篇数。"""
        from collections import Counter
        per_team, dom = {}, Counter()
        for t in teams:
            arts = collected.get(t, [])
            keep_ids = {a.id for a in kept.get(t, [])}
            rows = []
            for a in arts:
                dom[a.domain or a.source] += 1
                rows.append({"title": a.title, "domain": a.domain or a.source, "published": a.published,
                             "official": bool(a.official and a.owner == t), "kept": a.id in keep_ids,
                             "done": ex._already(a.id, t), "has_text": bool(a.text)})
            per_team[t] = {"n": len(arts), "official": sum(r["official"] for r in rows),
                           "kept": sum(r["kept"] for r in rows),
                           "new": sum(r["kept"] and not r["done"] for r in rows), "articles": rows}
        return {"collect_only": True, "matches": len(fixtures), "teams": teams, "per_team": per_team,
                "per_domain": dict(dom.most_common()), "feed_counts": dict(nc.feed_counts),
                "team_feeds": dict(nc.team_feed_stats), "excluded": list(nc.excluded),
                "n_blocked": nc.n_blocked, "structured": structured or {},
                "prefilter": dict(self.news_prefilter), "health": list(dict.fromkeys(self.health))}

    NEWS_HEALTH_FILE = "news_health.json"

    def _save_news_health(self) -> None:
        """news 这次的数据情况（RSS 取不到、伤停名单 0 条、大名单保险、因 robots.txt 跳过）存一份，
        接下来 12 小时内的 scan 报告开头一起列出（夜间 news 之后紧接着 scan）。"""
        from .util.io import atomic_write_text
        lines = list(dict.fromkeys(self.health))
        robots = getattr(self.http, "robots", None)
        skipped = robots.summary() if robots is not None and hasattr(robots, "summary") else {}
        if skipped:
            lines.append("因 robots.txt 跳过：" + "，".join(f"{d} × {n}" for d, n in skipped.items()))
        try:
            atomic_write_text(Path(self.cfg["paths"]["data_dir"]) / self.NEWS_HEALTH_FILE,
                              json.dumps({"time": now_iso(), "lines": lines}, ensure_ascii=False, indent=1))
        except Exception as e:  # noqa: BLE001 - 只影响报告里的提示
            log.warning("news 数据情况没存下来：%s", e)

    def last_news_health(self, max_age_h: float = 12.0) -> list[str]:
        """最近一次 news（max_age_h 小时以内）的数据情况，给 scan 报告用；带上北京时间。"""
        p = Path(self.cfg["paths"]["data_dir"]) / self.NEWS_HEALTH_FILE
        try:
            js = json.loads(p.read_text(encoding="utf-8"))
            t = datetime.fromisoformat(js["time"])
        except (OSError, ValueError, KeyError, TypeError):
            return []
        if (datetime.now(UTC) - t).total_seconds() > max_age_h * 3600 or not js.get("lines"):
            return []
        from zoneinfo import ZoneInfo
        tz = self.cfg.get("display_tz", "Asia/Shanghai")
        tz_zh = "北京时间 " if tz in ("Asia/Shanghai", "Asia/Chongqing", "PRC") else ""
        when = t.astimezone(ZoneInfo(tz)).strftime("%m-%d %H:%M")
        return [f"上次 news（{tz_zh}{when}）：{x}" for x in js["lines"]]

    # ------------------------------------------------------------------ 伤停判断的赛后核对
    def news_check(self, days: int = 30, min_lead_h: float = 12.0, target_lead_h: float = 24.0) -> dict:
        """拿赛前记下的缺阵判断（availability_snapshots）和 ESPN 赛后公布的比赛大名单核对。
        每场每队取开球前至少 min_lead_h 小时、最接近 target_lead_h 小时的那次判断。只看常规首发。
        需要先跑 `lineups --start <最近日期>` 更新历史名单。"""
        L = self.lineup_history()
        if L is None or L.empty:
            return {"n": 0, "note": "没有历史名单（先运行 lineups）"}
        since = (datetime.now(UTC) - timedelta(days=days)).isoformat()
        rows = self.store.query("SELECT * FROM availability_snapshots WHERE kickoff>=? AND kickoff<=?",
                                (since, datetime.now(UTC).isoformat()))
        if not rows:
            return {"n": 0, "note": "没有可核对的赛前判断"}
        S = pd.DataFrame(rows)
        S["lead_h"] = (pd.to_datetime(S["kickoff"], utc=True) - pd.to_datetime(S["created"], utc=True)).dt.total_seconds() / 3600
        S = S[S["lead_h"] >= min_lead_h]
        if S.empty:
            return {"n": 0, "note": f"没有开球前 {min_lead_h:.0f} 小时以上的判断"}
        S["gap"] = (S["lead_h"] - target_lead_h).abs()
        pick = S.groupby(["match_key", "team"])["created"].agg(
            lambda c: c.iloc[np.argmin(S.loc[c.index, "gap"].to_numpy())])
        S = S.merge(pick.rename("pick").reset_index(), on=["match_key", "team"])
        S = S[S["created"] == S["pick"]]
        ev = pd.read_pickle(Path(self.cfg["paths"]["data_dir"]) / "lineups_events.pkl")
        ev["d"] = pd.to_datetime(ev["kickoff"], utc=True)
        out = []
        for (mk, team), g in S.groupby(["match_key", "team"]):
            ko = pd.Timestamp(g["kickoff"].iloc[0])
            _, home, away = mk.split("|")
            cand = ev[(ev["home"] == home) & (ev["away"] == away) & ((ev["d"] - ko).abs() < pd.Timedelta(days=2))]
            if cand.empty:
                continue
            squad = L[(L["event_id"] == cand["event_id"].iloc[0]) & (L["team"] == team)]["player"].tolist()
            if len(squad) < 11:
                continue
            for _, r in g[g["in_xi"] == 1].iterrows():
                absent = not any(_same_player(r["player"], q) for q in squad)
                out.append({"match_key": mk, "kickoff": r["kickoff"], "team": team, "player": r["player"], "p_out": r["p_out"],
                            "absent": int(absent), "status": r["status"] or "", "sources": r["sources"] or "",
                            "att_imp": r["att_imp"], "def_imp": r["def_imp"], "m_att": r["m_att"], "lead_h": r["lead_h"]})
        if not out:
            return {"n": 0, "note": "这些比赛的 ESPN 大名单还没有（先运行 lineups）"}
        R = pd.DataFrame(out)
        base = R["absent"].mean()
        pred = R["p_out"] >= 0.5
        summary = {
            "n": int(len(R)), "matches": int(R["match_key"].nunique()), "absent_rate": round(float(base), 3),
            "brier": round(float(((R["p_out"] - R["absent"]) ** 2).mean()), 4),
            "brier_no_info": round(float(((0 - R["absent"]) ** 2).mean()), 4),
            "recall": round(float(R.loc[R["absent"] == 1, "p_out"].ge(0.5).mean()), 3) if (R["absent"] == 1).any() else None,
            "precision": round(float(R.loc[pred, "absent"].mean()), 3) if pred.any() else None,
            "weighted_att_absent": round(float((R["absent"] * R["att_imp"]).sum()), 3),
            "weighted_att_predicted": round(float((R["p_out"] * R["att_imp"]).sum()), 3),
        }
        R["来源"] = R["sources"].replace("", "（没有报告）")
        calib = R.groupby("来源").agg(人次=("absent", "size"), 预测缺阵概率=("p_out", "mean"),
                                    实际缺阵率=("absent", "mean")).round(3).reset_index().sort_values("人次", ascending=False)
        misses = R[(R["absent"] == 1) & (R["p_out"] < 0.5)].sort_values("att_imp", ascending=False)
        return {**summary, "calibration": calib,
                "misses": misses[["match_key", "kickoff", "team", "player", "p_out", "sources"]].head(20)}

    # ------------------------------------------------------------------ Polymarket
    def bankroll(self, mode: str = "paper", strategy: str | None = None) -> float:
        """P1-1：betting.bankroll_scope = "all"（所有策略、所有标记的模拟单盈亏加在一起，s1208 的口径）
        或 "strategy"（只算这一版规则自己的盈亏，从 betting.bankroll 起算；s1214 起用）。"""
        b = float(self.cfg["betting"]["bankroll"])
        scope = self.cfg["betting"].get("bankroll_scope", "all")
        if scope == "strategy" and strategy:
            r = self.store.query("SELECT COALESCE(SUM(pnl),0) AS p FROM bets WHERE mode=? AND pnl IS NOT NULL AND strategy=?",
                                 (mode, strategy))
        else:
            r = self.store.query("SELECT COALESCE(SUM(pnl),0) AS p FROM bets WHERE mode=? AND pnl IS NOT NULL", (mode,))
        return b + float(r[0]["p"])

    def _open_exposure(self, mode: str) -> tuple[dict[str, float], dict[str, float], set[str], set[tuple[str, str]]]:
        """未结算注单（open / pending）：按比赛的金额、按开球日（马德里时间）的金额、代币集合、(比赛, 兑付键) 集合。"""
        from .betting.decide import kickoff_day
        from .poly.mapping import payoff_key
        by_match: dict[str, float] = {}
        by_day: dict[str, float] = {}
        toks: set[str] = set()
        pays: set[tuple[str, str]] = set()
        for r in self.store.query("SELECT match_key, kickoff, kickoff_actual, stake, token_id, payoff_key, outcome "
                                  "FROM bets WHERE mode=? AND status IN ('open','pending')", (mode,)):
            by_match[r["match_key"]] = by_match.get(r["match_key"], 0.0) + float(r["stake"] or 0.0)
            try:
                day = kickoff_day(r["kickoff_actual"] or r["kickoff"])
                by_day[day] = by_day.get(day, 0.0) + float(r["stake"] or 0.0)
            except (TypeError, ValueError, AttributeError):
                log.warning("未结算注单的开球时间不对（%s），每日上限里没算它", r["kickoff_actual"] or r["kickoff"])
            toks.add(str(r["token_id"]))
            pk = r["payoff_key"]
            if not pk:
                try:
                    pk = payoff_key(json.loads(r["outcome"]))
                except (TypeError, ValueError, KeyError):
                    pk = None
            if pk:
                pays.add((r["match_key"], pk))
        return by_match, by_day, toks, pays

    def scan(self, preds: list[dict], mode: str = "none", confirm: bool = False) -> dict:
        from .poly.mapping import check_unique_payoffs, payoff_key
        pmc = self.cfg["polymarket"]
        bet_cfg = self.cfg["betting"]
        strategy = bet_cfg.get("strategy", "") or ""
        by_teams = {(p["home"], p["away"]): p for p in preds}
        last_ko = max((pd.Timestamp(p["kickoff"]) for p in preds), default=None)
        unmatched = []
        # P0-2：同一场比赛可能有 2–3 个 PMGame（主事件、附属事件），按 match_key 合并后一场只映射一次
        by_match: dict[str, dict] = {}
        for div in self.divs:
            try:
                gs = self.gamma.games(div, pmc["sport_codes"][div], pmc["tag_ids"].get(div), pmc["lookahead_days"])
            except Exception as e:  # noqa: BLE001
                log.warning("Polymarket %s 盘口获取失败：%s", div, e)
                self.health.append(f"Polymarket {div} 盘口获取失败：{e}")
                gs = []
            for g in gs:
                p = by_teams.get((g.home, g.away))
                if p is None or (g.kickoff and abs((pd.Timestamp(p["kickoff"]) - pd.Timestamp(g.kickoff)).total_seconds()) > 36 * 3600):
                    in_window = last_ko is None or g.kickoff is None or pd.Timestamp(g.kickoff) <= last_ko + pd.Timedelta(hours=36)
                    if in_window:      # 比扫描窗口更晚的比赛不算“未匹配”
                        unmatched.append({"title": g.title, "home": g.home, "away": g.away, "kickoff": str(g.kickoff)})
                    continue
                e = by_match.setdefault(p["match_key"], {"p": p, "g": g, "markets": {}})
                if not getattr(e["g"], "home_abbr", None) and getattr(g, "home_abbr", None):
                    e["g"] = g
                for m in g.markets:
                    e["markets"][str(m.get("id") or m.get("conditionId") or m.get("question"))] = m
        mapped, skipped = [], []
        need_anchor = self.cfg["model"]["model_weight"] < 1.0 and bet_cfg.get("require_anchor", True)
        for mk, e in by_match.items():
            p, g = e["p"], e["g"]
            outs = []
            if need_anchor and not p.get("anchored"):
                # 打开了与尖锐赔率融合，但这场没有 Pinnacle 赔率（常见于改期补赛）：只有纯模型意见，不下注
                skipped.append({"match": p["match_key"], "question": g.title, "reason": "没有尖锐赔率参照（require_anchor）"})
                mapped.append((p, outs))
                continue
            for m in e["markets"].values():
                o, why = map_market(m, p["home"], p["away"], self.reg, bet_cfg["fee_rate_default"],
                                    getattr(g, "home_raw", None), getattr(g, "away_raw", None),
                                    getattr(g, "home_abbr", None), getattr(g, "away_abbr", None))
                if why:
                    skipped.append({"match": p["match_key"], "question": m.get("question"), "reason": why})
                outs += o
            outs, dup = check_unique_payoffs(outs)          # P0-1：同一结果映射到多个盘口 → 疑似映射错误，都不要
            for o in dup:
                skipped.append({"match": p["match_key"], "question": o.question,
                                "reason": "同一结果映射到多个盘口，疑似映射错误"})
            mapped.append((p, outs))
        books = self.clob.books([o.token_id for _, outs in mapped for o in outs])
        bmode = "live" if mode == "live" else "paper"
        bankroll = self.bankroll(bmode, strategy)
        rc = self.cfg.get("review", {})
        cands_all: list[Candidate] = []
        flagged: list[Candidate] = []
        rejected = []
        quotes: list[dict] = []
        now = pd.Timestamp.now(tz=UTC)
        # Pinnacle 默认只作参照：获取、显示、记录、标注差距，不参与过滤（pinnacle_filter="none"）
        pin_filter = bet_cfg.get("pinnacle_filter", "none") or "none"
        flag_pts = bet_cfg.get("pinnacle_flag_pts", 0.10)
        evals = []
        for p, outs in mapped:
            mins = (pd.Timestamp(p["kickoff"]) - now).total_seconds() / 60
            q_rows: list[dict] = []
            c, rej = evaluate(p, p["M"], outs, books, bet_cfg, mins, review_cfg=rc, quotes=q_rows)
            for qr in q_rows:
                qr.update(match_key=p["match_key"], div=p["div"], kickoff=p["kickoff"], strategy=strategy,
                          event_id=_eid(p.get("event_id")))
            quotes += q_rows
            rejected += [{**x, "match": p["match_key"]} for x in rej]
            evals.append((p, c))
        # P3-5：Pinnacle 只为有候选或有大分歧的联赛取（只作参照；The Odds API 额度有限）
        pin = {}
        need_divs = sorted({p["div"] for p, c in evals if c})
        if need_divs:
            try:
                pin = self._pinnacle_lambdas(need_divs, ttl=float(rc.get("pinnacle_ttl_hours", 12)) * 3600)
            except Exception as e:  # noqa: BLE001
                log.warning("Pinnacle 赔率获取失败，没有参照：%s", e)
                self.health.append(f"Pinnacle 获取失败：{e}")
        # P1-1：先把已有未结算注单（同一代币或同一兑付）的候选拿掉，再按“这场 / 这个开球日已有的未结算金额”扣额度
        recording = mode in ("paper", "live")
        used_match, used_day, open_toks, open_pays = self._open_exposure(bmode) if recording else ({}, {}, set(), set())
        dropped: list[dict] = []
        for p, c in evals:
            lam = pin.get((p["home"], p["away"]))
            Mp = implied_matrix(lam[0], lam[1], self.cfg["model"]["max_goals"], p.get("btts_tilt", 0.0)) if lam else None
            for x in c:
                x.model_base = p.get("model_base", "own")
                x.strategy = strategy
                if Mp is not None:
                    x.q_pin = float(Outcome.from_dict(x.outcome).prob(Mp))
                x.flags = pin_flags(x.q, x.q_pin, flag_pts)
            flagged += [x for x in c if x.flag == "review"]
            normal = []
            for x in c:
                if x.flag == "review":
                    continue
                if x.q_pin is not None and pin_filter in ("not_against", "support"):
                    e = x.q_pin - (x.mid if x.mid is not None else x.price)
                    if e <= 0 or (pin_filter == "support" and e < 0.02):
                        rejected.append({"label": x.label, "q": round(x.q, 4), "ask": x.best_ask, "bid": x.best_bid,
                                         "match": p["match_key"],
                                         "reason": f"Pinnacle 不支持（Pinnacle {x.q_pin:.0%}，市场 {x.mid:.0%}）"})
                        continue
                if recording and (x.token_id in open_toks or (x.match_key, payoff_key(x.outcome)) in open_pays):
                    _drop_open = {"cand": x, "label": x.label, "q": round(x.q, 4), "ask": x.best_ask, "bid": x.best_bid,
                                  "match": p["match_key"], "reason": "已有未结算注单（同一代币或同一结果）"}
                    dropped.append(_drop_open)
                    continue
                normal.append(x)
            cands_all += size_match(p["M"], normal, bankroll, bet_cfg,
                                    used_match=used_match.get(p["match_key"], 0.0), dropped=dropped)
        cands_all = apply_day_cap(cands_all, bankroll, bet_cfg, used_by_day=used_day, dropped=dropped)
        rejected += [{k: v for k, v in d.items() if k != "cand"} for d in dropped]
        reviews = []
        if flagged:
            log.info("模型比市场高出 %.0f 个百分点以上的有 %d 条，开始复核……", rc.get("threshold_pts", 0.1) * 100, len(flagged))
            reviews = self._review(flagged, {p["match_key"]: (p, outs) for p, outs in mapped}, books)
        try:
            sib = self._sibling_review_flags(cands_all, reviews)  # P2-4 第一阶段：只标记，不拦截
        except Exception as e:  # noqa: BLE001 - 只是标记，出错不影响下注
            log.warning("同场复核标记出错：%s", e)
            sib = 0
        placed, failed = [], []
        if recording:
            broker = PaperBroker(self.store) if mode == "paper" else LiveBroker(self.cfg, self.store, self.http)
            for c in cands_all:
                if self._has_open_bet(c.token_id, mode, c.match_key, payoff_key(c.outcome)):
                    c.notes = (c.notes + " 已有同一代币（或同一结果）的未结算注单，不重复记").strip()
                    continue
                d = c.to_dict()
                try:
                    placed.append({**broker.place(d, confirm=confirm), "label": c.label, "match": c.match_key,
                                   "token_id": c.token_id, "kickoff": c.kickoff, "home": c.home, "away": c.away,
                                   "outcome": c.outcome})
                except Exception as e:  # noqa: BLE001
                    log.error("下单失败 %s：%s", c.label, e)
                    failed.append({"label": c.label, "match": c.match_key, "home": c.home, "away": c.away,
                                   "outcome": c.outcome, "error": str(e)[:200]})
                    if mode == "live":
                        break
            # 大分歧：复核通过的一律只记模拟单（实盘扫描也一样）、固定小额、带标记；每一条都写进 disagreements
            paper = PaperBroker(self.store)
            for r in reviews:
                c, bet_id = r["cand"], None
                if r["status"] == "passed" and not self._has_open_bet(c.token_id, "paper", c.match_key, payoff_key(c.outcome)):
                    if self._size_fixed(c, rc.get("paper_stake_usdc", 5.0)):
                        c.tag, c.notes = "disagree", "大分歧（复核通过）"
                        try:
                            res = paper.place(c.to_dict())
                            bet_id = res["id"]
                            placed.append({**res, "label": c.label + "（大分歧）", "match": c.match_key,
                                           "token_id": c.token_id, "kickoff": c.kickoff, "home": c.home,
                                           "away": c.away, "outcome": c.outcome})
                        except Exception as e:  # noqa: BLE001
                            log.error("大分歧模拟单记录失败 %s：%s", c.label, e)
                            failed.append({"label": c.label + "（大分歧）", "match": c.match_key, "home": c.home,
                                           "away": c.away, "outcome": c.outcome, "error": str(e)[:200]})
                try:
                    self._record_disagreement(r, bet_id)
                except Exception as e:  # noqa: BLE001
                    log.error("大分歧记录写入失败 %s：%s", c.label, e)
                    failed.append({"label": c.label + "（大分歧记录）", "match": c.match_key, "home": c.home,
                                   "away": c.away, "outcome": c.outcome, "error": str(e)[:200]})
            self._write_quotes(quotes, placed, dropped, reviews)
        if failed:
            self.health.append(f"有 {len(failed)} 笔没记上（见报告“没记上的单”）")
        return {"candidates": cands_all, "rejected": rejected, "skipped": skipped, "unmatched": unmatched,
                "placed": placed, "failed": failed, "bankroll": bankroll, "n_games": len(by_match), "reviews": reviews,
                "sibling_flags": sib, "dropped": [{k: v for k, v in d.items() if k != "cand"} for d in dropped]}

    def _sibling_review_flags(self, cands: list[Candidate], reviews: list[dict]) -> int:
        """P2-4 第一阶段（不改变选单）：同场有复核在“抓取/映射、新闻、模型”任一步没通过时，
        和它方向相同的普通候选加标记 sibling_review_failed（只标记，perf 按它分组）。"""
        bad: dict[str, list[dict]] = {}
        for r in reviews:
            if r.get("status") in ("data", "news", "model"):
                bad.setdefault(r["cand"].match_key, []).append(r.get("lean") or {})
        n = 0
        for c in cands:
            leans = bad.get(c.match_key)
            if not leans:
                continue
            mine = rv.market_lean(Outcome.from_dict(c.outcome), c.home, c.away)
            if any(_same_direction(mine, x, c.home, c.away) for x in leans):
                c.flags = ",".join(x for x in ((c.flags or "").split(",") + ["sibling_review_failed"]) if x)
                n += 1
        return n

    def _write_quotes(self, quotes: list[dict], placed: list[dict], dropped: list[dict], reviews: list[dict]) -> None:
        """P1-10：决策时刻的盘口快照（通过盘口类型、时间窗、方向过滤的全部代币，不只是最后下注的）。"""
        if not quotes:
            return
        placed_tok = {(x.get("match"), x.get("token_id")) for x in placed}
        drop_why = {(d["cand"].match_key, d["cand"].token_id): d["reason"] for d in dropped}
        rev = {(r["cand"].match_key, r["cand"].token_id): r.get("status") for r in reviews}
        stamp = now_iso()
        try:
            with self.store.transaction():
                for qr in quotes:
                    k = (qr["match_key"], qr["token_id"])
                    # decision：bet = 记了单；review = 大分歧复核（reason 里是结论）；dropped = 过了价值门槛、
                    # 在仓位 / 限额 / 已有注单这一步没记；rejected = 没过筛选（reason 是原因）
                    if k in placed_tok:
                        qr["decision"], qr["reason"] = "bet", ""
                    elif k in rev:
                        qr["decision"], qr["reason"] = "review", f"大分歧复核：{rv.STEP_ZH.get(rev[k], rev[k])}"
                    elif k in drop_why:
                        qr["decision"], qr["reason"] = "dropped", drop_why[k]
                    elif qr.get("decision") == "candidate":
                        qr["decision"], qr["reason"] = "dropped", "没有记单"
                    self.store.insert("quotes", {**qr, "created": stamp})
        except Exception as e:  # noqa: BLE001
            log.warning("盘口快照写入失败：%s", e)
            self.health.append(f"盘口快照（quotes）写入失败：{e}")

    def _has_open_bet(self, token_id: str, mode: str, match_key: str | None = None, pay_key: str | None = None) -> bool:
        """同一代币，或同一场比赛的同一个结果（兑付掩码相同，P0-1）已有未结算单。"""
        if self.store.query("SELECT 1 FROM bets WHERE token_id=? AND mode=? AND status IN ('open','pending') LIMIT 1",
                            (token_id, mode)):
            return True
        if match_key and pay_key:
            return bool(self.store.query("SELECT 1 FROM bets WHERE match_key=? AND payoff_key=? AND mode=? "
                                         "AND status IN ('open','pending') LIMIT 1", (match_key, pay_key, mode)))
        return False

    @staticmethod
    def _size_fixed(c: Candidate, stake: float) -> bool:
        """大分歧模拟单按固定金额记（不参与 Kelly）：吃单按订单簿逐档成交，挂单按挂单价。"""
        if c.maker:
            c.stake, c.shares, c.fee = stake, stake / c.price, 0.0
        else:
            fill = walk_book_buy(c.asks, stake, rate=c.fee_rate, max_price=0.99)
            if fill.shares <= 0:
                return False
            c.stake, c.shares, c.fee = fill.cost, fill.shares, fill.fee
            c.price, c.eff_price = fill.avg_price, fill.eff_price
            c.ev, c.edge_pts = c.q / c.eff_price - 1, c.q - c.eff_price
        c.stake, c.shares = round(c.stake, 2), round(c.shares, 2)
        return c.shares >= c.min_size

    # ------------------------------------------------------------------ 大分歧复核
    def _missing_recent(self, div: str, teams: list[str]) -> dict[str, int]:
        """ESPN 上已完赛、但还没进模型（results）的本联赛比赛数。"""
        today = datetime.now(UTC).date()
        ev = self.espn.events_df(self.cfg["leagues"][div]["espn"], today - timedelta(days=21), today, ttl=3600)
        if ev.empty:
            return {}
        res = self.results()
        r = res[res["div"] == div]
        done = ev[ev["completed"]]
        out = {}
        for t in teams:
            last = r[(r["home"] == t) | (r["away"] == t)]["date"].max()
            if pd.isna(last):
                continue
            mine = done[(done["home"] == t) | (done["away"] == t)]
            days = mine["kickoff"].dt.tz_convert(None).dt.normalize()
            out[t] = int((days > pd.Timestamp(last).normalize()).sum())
        return out

    def _recent_articles(self, teams: list[str], hours: int, limit: int) -> list[dict]:
        from .news.aggregate import is_blocked
        since = (datetime.now(UTC) - timedelta(hours=hours)).isoformat()
        q = ("SELECT DISTINCT a.id, a.title, a.summary, a.text, a.domain, a.source, a.published, a.tier "
             "FROM articles a JOIN extracted e ON e.article_id = a.id "
             f"WHERE e.team IN ({','.join('?' * len(teams))}) AND (a.published IS NULL OR a.published >= ?) "
             "ORDER BY a.published DESC LIMIT ?")
        blocked = self.cfg["news"].get("blocked_domains") or []
        rows = self.store.query(q, (*teams, since, limit + 20))
        return [r for r in rows if not is_blocked(r.get("domain"), blocked)][:limit]

    def _recent_facts(self, teams: list[str], hours: int) -> list[dict]:
        from .news.aggregate import is_blocked
        since = (datetime.now(UTC) - timedelta(hours=hours)).isoformat()
        rows = self.store.query(
            f"SELECT f.team, f.player, f.status, f.role, a.domain FROM facts f LEFT JOIN articles a ON a.id = f.article_id "
            f"WHERE f.team IN ({','.join('?' * len(teams))}) "
            "AND f.verified=1 AND f.published >= ? ORDER BY f.published DESC", (*teams, since))
        blocked = self.cfg["news"].get("blocked_domains") or []
        rows = [r for r in rows if not is_blocked(r.get("domain"), blocked)]
        seen, out = set(), []
        for r in rows:
            k = (r["team"], r["player"].lower(), r["status"])
            if k not in seen:
                seen.add(k)
                out.append(r)
        return out

    @staticmethod
    def _postponed_note(p: dict, outs: list) -> list[str]:
        """盘口标题里的日期和实际开球日期差两天以上：改期补赛（只提示）。"""
        import re
        ko = pd.Timestamp(p["kickoff"]).tz_convert(None).normalize()
        for o in outs:
            m = re.search(r"(\d{4}-\d{2}-\d{2})", o.question or "")
            if m and abs((pd.Timestamp(m.group(1)) - ko).days) > 2:
                return [f"改期补赛（盘口标题写的是 {m.group(1)}，实际开球 {ko:%Y-%m-%d}）"]
        return []

    def _review(self, flagged: list[Candidate], games: dict, books: dict) -> list[dict]:
        rc = self.cfg.get("review", {})
        models = self.load_models() or {}
        season = self.cfg["history"]["current_season"]
        res = self.results()
        divs = sorted({c.div for c in flagged})
        forms = {d: rv.season_form(res, d, season) for d in divs}
        pin = {}
        if rc.get("use_pinnacle", True):
            try:
                pin = self._pinnacle_lambdas(divs, ttl=float(rc.get("pinnacle_ttl_hours", 12)) * 3600)
            except Exception as e:  # noqa: BLE001
                log.warning("Pinnacle 参照获取失败：%s", e)
        missing_recent: dict[str, dict] = {}
        by_match: dict[str, list[Candidate]] = {}
        for c in flagged:
            by_match.setdefault(c.match_key, []).append(c)

        def quote(o):
            bk = books.get(o.token_id, {})
            a = bk["asks"][0][0] if bk.get("asks") else o.best_ask
            b = bk["bids"][0][0] if bk.get("bids") else o.best_bid
            return a, b, ((a + b) / 2 if a is not None and b is not None else None)

        # 第 1 步：抓取 / 映射（失败的不再做后面的检查，也不花大模型的钱）
        rows = []
        for mk, cands in by_match.items():
            p, outs = games[mk]
            home, away, div = p["home"], p["away"], p["div"]
            if div not in missing_recent:
                try:
                    missing_recent[div] = self._missing_recent(div, sorted({t for g in games.values() for t in (g[0]["home"], g[0]["away"]) if g[0]["div"] == div}))
                except Exception as e:  # noqa: BLE001
                    log.warning("最近赛果核对失败：%s", e)           # P3-7
                    self.health.append(f"大分歧复核：最近赛果核对失败：{e}")
                    missing_recent[div] = {}
            qm = [(o, o.outcome.prob(p["M"]), *quote(o)) for o in outs]
            ml = {o.outcome.kind: mid for o, _q, _a, _b, mid in qm
                  if o.outcome.kind in ("home", "draw", "away") and not o.outcome.negate and mid is not None}
            ml_mids = [ml[k] for k in ("home", "draw", "away")] if len(ml) == 3 else None
            notes = self._postponed_note(p, outs)
            mr = {t: missing_recent[div].get(t, 0) for t in (home, away)}
            for c in cands:
                sib = [q_ - mid for o, q_, _a, _b, mid in qm
                       if mid is not None and 0.10 <= mid <= 0.90 and o.market_id != c.market_id
                       and market_family(o.outcome) != "exact_score"]
                opp = next((x for x in qm if x[0].market_id == c.market_id and x[0].token_id != c.token_id), None)
                opp_ask = opp[2] if opp else None
                data = rv.check_data(c.gap, sib, ml_mids, c.best_ask, c.best_bid, opp_ask, mr, list(notes), rc)
                if not any(o.token_id == c.token_id for o in outs):     # P0-2：拿不到盘口列表不能当作通过
                    data.fail("复核拿不到这场比赛的盘口列表")
                rows.append({"cand": c, "p": p, "opp": opp[0] if opp else None, "opp_ask": opp_ask,
                             "checks": [data], "lean": rv.market_lean(Outcome.from_dict(c.outcome), home, away)})

        # 第 2 步：新闻。规则检查已抽取的伤停/事件；再让大模型读近几天原文（每场一次，同场多条分歧合并问）
        llm = None
        if rc.get("llm", True):
            from .news.llm import LLMClient
            llm = LLMClient(self.cfg["llm"], self.store)
            if not llm.available():
                llm = None
        ctx, jobs = {}, []
        for r in rows:
            if not r["checks"][0].ok:
                continue
            mk = r["cand"].match_key
            if mk not in ctx:
                p = r["p"]
                teams = [p["home"], p["away"]]
                ctx[mk] = {"articles": self._recent_articles(teams, rc.get("news_hours", 96), rc.get("max_articles", 12)),
                           "facts": self._recent_facts(teams, rc.get("news_hours", 96)), "leans": []}
            t = rv.lean_text(r["lean"], "en")
            if t not in ctx[mk]["leans"]:
                ctx[mk]["leans"].append(t)
        for mk, x in ctx.items():
            if llm is not None and x["articles"]:
                p = games[mk][0]
                desc = f"{p['home']} vs {p['away']}, {pd.Timestamp(p['kickoff']):%Y-%m-%d %H:%M} UTC ({self.cfg['leagues'][p['div']]['name']})"
                jobs.append((mk, rv.build_review_prompt(desc, x["leans"], x["facts"], x["articles"])))
        llm_out = {}
        if jobs:
            log.info("大模型复核 %d 场比赛的新闻……", len(jobs))
            for (mk, _), (obj, _model, err) in zip(jobs, llm.chat_json_many([(rv.REVIEW_SYSTEM, u) for _, u in jobs])):
                llm_out[mk] = (obj, err)
            self.last_llm = llm

        out = []
        for r in rows:
            c, p = r["cand"], r["p"]
            home, away, div = p["home"], p["away"], p["div"]
            o = Outcome.from_dict(c.outcome)
            verdict = None
            if r["checks"][0].ok:
                news = rv.Check("news")
                missing = {home: p.get("home_missing", []), away: p.get("away_missing", [])}
                for msg in rv.news_rule_check(r["lean"], home, away, missing, p.get("events", {})):
                    news.fail(msg)
                x = ctx.get(c.match_key, {})
                if not x.get("articles"):
                    news.notes.append("这两队最近没有已处理的新闻（先运行 news）")
                elif c.match_key not in llm_out:
                    news.notes.append("没有用大模型复核新闻")
                else:
                    obj, err = llm_out[c.match_key]
                    if err is not None:
                        news.notes.append(f"大模型复核失败：{err}")
                    else:
                        lean_id = f"L{x['leans'].index(rv.lean_text(r['lean'], 'en')) + 1}"
                        verdict, ok_reasons, nts = rv.parse_review(obj or {}, x["articles"], lean_id)
                        news.notes += nts
                        if verdict in ("explains", "partly"):
                            for msg in ok_reasons:
                                news.fail(("新闻可以解释：" if verdict == "explains" else "新闻可部分解释：") + msg)
                        else:
                            news.notes.append(f"大模型读了 {len(x['articles'])} 篇新闻，没找到能解释分歧的内容")
                r["checks"].append(news)
                r["checks"].append(rv.check_liquidity(c.best_bid, c.best_ask, c.asks, c.volume, rc))
                m = models.get(div)
                pin_lam = pin.get((home, away))
                q_pin = c.q_pin
                if pin_lam:
                    q_pin = float(o.prob(implied_matrix(pin_lam[0], pin_lam[1], self.cfg["model"]["max_goals"],
                                                        p.get("btts_tilt", 0.0))))
                ph, _pd, pa = prob_1x2(p["M"])
                r["checks"].append(rv.check_model(
                    r["lean"], c.q, c.mid, q_pin, home, away, {home: p["lh"], away: p["la"]}, {home: ph, away: pa},
                    forms.get(div, {}), {t: (m.eff_matches.get(t) if m else None) for t in (home, away)},
                    p.get("unknown_team", []), rc))
                r["q_pin"] = q_pin
                c.q_pin = q_pin
                c.flags = pin_flags(c.q, q_pin, self.cfg["betting"].get("pinnacle_flag_pts", 0.10))
            r["status"] = rv.conclude(r["checks"])
            r["news_verdict"] = verdict
            out.append(r)
        return out

    def _record_disagreement(self, r: dict, bet_id: int | None) -> None:
        c = r["cand"]
        reasons = [m for ck in r["checks"] for m in ck.reasons]
        now = now_iso()
        old = self.store.query("SELECT id FROM disagreements WHERE match_key=? AND token_id=?", (c.match_key, c.token_id))
        if old:
            self.store.execute(
                "UPDATE disagreements SET last_seen=?, n_seen=n_seen+1, last_mid=?, last_q=?, status=?, reasons=?, checks=?, "
                "news_verdict=?, bet_id=COALESCE(bet_id, ?), q_pin=COALESCE(?, q_pin), flags=?, "
                "opp_token_id=COALESCE(opp_token_id, ?), event_id=COALESCE(event_id, ?) WHERE id=?",
                (now, c.mid, c.q, r["status"], json.dumps(reasons, ensure_ascii=False), rv.checks_to_json(r["checks"]),
                 r.get("news_verdict"), bet_id, r.get("q_pin"), c.flags or None,
                 r["opp"].token_id if r.get("opp") else None, _eid(c.event_id), old[0]["id"]))
            return
        eff = c.best_ask + fee_per_share(c.best_ask, c.fee_rate, c.fee_exp) if c.best_ask else None
        opp_ask = r.get("opp_ask")
        opp_eff = opp_ask + fee_per_share(opp_ask, c.fee_rate, c.fee_exp) if opp_ask else None
        self.store.insert("disagreements", {
            "first_seen": now, "last_seen": now, "n_seen": 1, "match_key": c.match_key, "div": c.div,
            "kickoff": c.kickoff, "home": c.home, "away": c.away, "market": c.market_type, "token_id": c.token_id,
            "opp_token_id": r["opp"].token_id if r.get("opp") else None, "outcome": c.outcome, "label": c.label,
            "q": c.q, "q_pin": r.get("q_pin"), "mid": c.mid, "bid": c.best_bid, "ask": c.best_ask, "eff_price": eff,
            "opp_ask": opp_ask, "opp_eff": opp_eff, "gap": c.gap, "volume": c.volume, "status": r["status"],
            "reasons": reasons, "checks": rv.checks_to_json(r["checks"]), "news_verdict": r.get("news_verdict"),
            "bet_id": bet_id, "last_mid": c.mid, "last_q": c.q, "model_base": c.model_base or None,
            "flags": c.flags or None, "event_id": _eid(c.event_id)})

    def review_stats(self) -> dict:
        rows = self.store.query("SELECT * FROM disagreements")
        if not rows:
            return {"n": 0}
        df = pd.DataFrame(rows)
        # P0-1 / P1-6：确认是映射错误的（invalid_reason）和结算价对不上的（settle_mismatch）不计入统计
        bad = pd.Series(False, index=df.index)
        if "invalid_reason" in df:
            bad |= df["invalid_reason"].notna() & (df["invalid_reason"] != "")
        if "settle_mismatch" in df:
            bad |= df["settle_mismatch"].fillna(0).astype(int) == 1
        excluded = df[bad]
        df = df[~bad]
        if df.empty:
            return {"n": 0, "excluded": excluded.to_dict("records")}
        st = df[df["result"].notna()].copy()
        out = {"n": len(df), "settled": len(st), "excluded": excluded.to_dict("records"),
               "status": {rv.STEP_ZH.get(k, k): int(v) for k, v in df["status"].value_counts().items()}, "tables": {}}
        if not st.empty:
            flag_pts = self.cfg["betting"].get("pinnacle_flag_pts", 0.10)
            st["差距"] = st["gap"].map(rv.gap_bucket)
            st["复核结论"] = st["status"].map(lambda x: rv.STEP_ZH.get(x, x))
            st["模型比Pinnacle"] = [rv.pin_bucket(q - qp if qp is not None and pd.notna(qp) else None, flag_pts)
                                   for q, qp in zip(st["q"], st["q_pin"])]
            st["模型版本"] = st["model_base"].map(_base_zh) if "model_base" in st else "市场评分"
            out["tables"] = {"全部": rv.stats_table(st), "按差距": rv.stats_table(st, "差距"),
                             "按复核结论": rv.stats_table(st, "复核结论"), "按盘口": rv.stats_table(st, "market"),
                             "按模型比 Pinnacle（Pinnacle 只作参照）": rv.stats_table(st, "模型比Pinnacle"),
                             "按模型版本": rv.stats_table(st, "模型版本")}
        return out

    # ------------------------------------------------------------------ 结算
    def _final_score(self, div: str, home: str, away: str, ko: datetime) -> tuple[float, float] | None:
        league = self.cfg["leagues"][div]["espn"]
        ev = self.espn.events_df(league, (ko - timedelta(days=1)).date(), (ko + timedelta(days=1)).date(), ttl=1800)
        comp = self.cfg.get("football_data_org", {}).get("competitions", {}).get(div)
        if ev.empty and comp and self.fdo.available():   # ESPN 不可用时用 football-data.org 的赛果
            ev = self.fdo.matches(comp, (ko - timedelta(days=1)).date(), (ko + timedelta(days=1)).date(), ttl=1800)
        hit = ev[(ev["home"] == home) & (ev["away"] == away) & ev["completed"]] if not ev.empty else ev
        if hit.empty:
            return None
        return float(hit.iloc[0]["hg"]), float(hit.iloc[0]["ag"])

    @staticmethod
    def _won(outcome_json: str, hg: float, ag: float) -> bool:
        o = Outcome.from_dict(json.loads(outcome_json))
        M = np.zeros((11, 11))
        M[min(int(hg), 10), min(int(ag), 10)] = 1.0
        return o.prob(M) > 0.5

    @staticmethod
    def _iso_dt(x: str | None) -> datetime | None:
        if not x:
            return None
        d = datetime.fromisoformat(x)
        return d if d.tzinfo is not None else d.replace(tzinfo=UTC)

    def _event_now(self, div: str, event_id: str | None) -> dict | None:
        """ESPN 上这场比赛现在的状态（按事件号；没有事件号返回 None）。"""
        if not event_id:
            return None
        try:
            return self.espn.event_info(self.cfg["leagues"][div]["espn"], str(event_id), ttl=1800)
        except Exception as e:  # noqa: BLE001
            log.info("ESPN 事件 %s 查询失败：%s", event_id, e)
            return None

    def _follow_reschedule(self, table: str, r: dict, ko: datetime, info: dict | None) -> datetime:
        """P1-6：比赛改期 → 记 kickoff_actual 和备注（不改原来的 kickoff 列），返回现在的开球时间。"""
        if not info or info.get("kickoff") is None:
            return ko
        new_ko = info["kickoff"].to_pydatetime()
        if abs((new_ko - ko).total_seconds()) <= 30 * 60:
            return ko
        orig = self._iso_dt(r["kickoff"])
        tz = self.cfg.get("display_tz", "Asia/Shanghai")
        note = (f"比赛改期：原 {pd.Timestamp(orig).tz_convert(tz):%m-%d %H:%M}，"
                f"现 {pd.Timestamp(new_ko).tz_convert(tz):%m-%d %H:%M}（北京时间）")
        col = "kickoff_actual"
        if table == "bets":
            self.store.execute(f"UPDATE bets SET {col}=?, settle_note=? WHERE id=?", (new_ko.isoformat(), note, r["id"]))
        log.info("#%s %s", r["id"], note)
        self._settle_msgs.append(f"{table} #{r['id']} {note}")
        return new_ko

    def _maker_fill(self, b: dict, created: int, ko_ts: int, hist: list, now: datetime) -> tuple[float, str, str] | None:
        """挂单成交多少股（P0-4）。有 condition_id：按成交记录——下单后到开球前，有人以不高于挂单价卖出同一代币，
        或以不低于 1 − 挂单价买入对面代币，扣掉下单时排在前面的股数；取不到成交记录就保持 pending，
        开球后连续 3 天取不到才退回旧规则。没有 condition_id 的旧单用旧规则（中间价曾触及挂单价算全部成交）。
        返回 (成交股数, 规则, 备注)；None = 这次先不判断。"""
        L, shares = float(b["price"]), float(b["shares"])
        tr = self.clob.trades(b["condition_id"], created, ko_ts) if b.get("condition_id") else None
        if tr is not None:
            hit = sum(size for (_ts, tok, side, price, size) in tr
                      if (tok == b["token_id"] and side == "SELL" and price <= L + 1e-9)
                      or (b.get("opp_token_id") and tok == b["opp_token_id"] and side == "BUY" and price >= 1 - L - 1e-9))
            filled = max(0.0, min(shares, hit - float(b.get("queue_ahead") or 0.0)))
            return filled, "trades_v2", f"成交记录：可成交 {hit:.1f} 股，排在前面 {float(b.get('queue_ahead') or 0):.1f} 股"
        if b.get("condition_id") and now < datetime.fromtimestamp(ko_ts, UTC) + timedelta(days=3):
            return None
        touched = bool(hist) and min(p for _, p in hist) <= L + 1e-9
        why = "成交记录 3 天都取不到，按旧规则" if b.get("condition_id") else ""
        return (shares if touched else 0.0), "mid_touch_v1", why

    def settle(self) -> dict:
        self._settle_msgs: list[str] = []
        rows = self.store.query("SELECT * FROM bets WHERE status IN ('open','pending')")
        now = datetime.now(UTC)
        done = 0
        for b in rows:
            try:
                r = self._settle_bet(b, now)
            except Exception as e:  # noqa: BLE001 - 一笔出错不影响其他注单的结算
                log.warning("注单 #%s 结算出错（下次再试）：%s", b["id"], e)
                self._settle_msgs.append(f"bets #{b['id']} 结算出错（下次再试）：{e}")
                continue
            if r == "done":
                done += 1
        # 大分歧记录：同时算“按模型下注”和“反着下注”的单位收益，以及相对首次发现时中间价的 CLV
        d_done = 0
        for d in self.store.query("SELECT * FROM disagreements WHERE result IS NULL"):
            try:
                d_done += int(self._settle_disagreement(d, now))
            except Exception as e:  # noqa: BLE001
                log.warning("大分歧记录 #%s 结算出错（下次再试）：%s", d["id"], e)
                self._settle_msgs.append(f"disagreements #{d['id']} 结算出错（下次再试）：{e}")
        extra = {}
        for name, fn in (("settle_mismatch", self._check_resolutions), ("fill_v2_backfilled", self.backfill_fill_v2),
                         ("quotes_settled", self.settle_quotes)):
            try:                          # 这几步是 2026-12-14 新加的：出错只提示，不影响结算本身
                extra[name] = fn()
            except Exception as e:  # noqa: BLE001
                log.warning("settle 的附加步骤 %s 出错：%s", name, e)
                self._settle_msgs.append(f"{name} 出错：{e}")
        out = {"settled": done, "disagreements_settled": d_done, **self.performance(),
               "disagree_bets": self.performance(tag="disagree")}
        for k, v in extra.items():
            if v:
                out[k] = v
        if self._settle_msgs:
            out["notes"] = self._settle_msgs
        return out

    def _settle_bet(self, b: dict, now: datetime) -> str | None:
        """结算一笔 open / pending 注单。返回 "done" / None（这次不处理）。"""
        ko = self._iso_dt(b.get("kickoff_actual") or b["kickoff"])
        info = self._event_now(b["div"], b.get("event_id"))
        ko = self._follow_reschedule("bets", b, ko, info)
        if now < ko + timedelta(hours=2, minutes=30):
            return None
        if info and info.get("completed") and info.get("hg") is not None and \
                (info.get("home"), info.get("away")) == (b["home"], b["away"]):
            score = (info["hg"], info["ag"])
        else:
            score = self._final_score(b["div"], b["home"], b["away"], ko)
        if score is None:
            orig = self._iso_dt(b["kickoff"])
            espn_ok = self.espn.last_error is None       # ESPN 接口本身失败时不能当成“没有赛果”去作废
            if espn_ok and now > max(ko, orig) + timedelta(hours=72) and \
                    not (info and info.get("state") == "pre" and info["kickoff"] is not None and info["kickoff"] > now):
                # 没踢成的比赛按 Polymarket 自己的结算：取消是 50-50（每股 0.5），改期就一直开着，等踢完。
                # 以前在这里记作废、盈亏 0，既不是 Polymarket 付的钱，改期重赛的也再不会结算
                pays = self._pm_payout(b["token_id"])
                if pays is None:
                    self._settle_msgs.append(f"bets #{b['id']} 开球时间过去 72 小时没有赛果，Polymarket 也还没结算：继续等")
                    return None
            else:
                return None
        hg, ag = score if score is not None else (None, None)
        created = int(datetime.fromisoformat(b["created"]).timestamp())
        ko_ts = int(ko.timestamp())
        hist = self.clob.price_history(b["token_id"], created, ko_ts)
        close = _close_price(hist)
        status = b["status"]
        shares, stake = float(b["shares"]), float(b["stake"])
        rule = b.get("fill_rule") or ("taker" if not b["maker"] else None)
        notes = b.get("notes") or ""
        if status == "pending":   # 挂单：判断成交了多少
            res = self._maker_fill(b, created, ko_ts, hist, now)
            if res is None:
                return None       # 成交记录暂时取不到：保持 pending，下次再试
            filled, rule, why = res
            min_size = float(b.get("min_size") or 5.0)
            if filled + 1e-9 < min(shares, min_size):
                self.store.execute("UPDATE bets SET status='unfilled', settled_at=?, pnl=0, hg=?, ag=?, close_price=?, "
                                   "fill_rule=?, settle_note=COALESCE(settle_note, ?) WHERE id=?",
                                   (now.isoformat(), hg, ag, close, rule, why or None, b["id"]))
                return "done"
            if filled + 1e-9 < shares:
                notes = (notes + f" 部分成交 {filled:.2f}/{shares:.2f} 股").strip()
                stake = round(filled * float(b["price"]), 2)
                shares = round(filled, 2)
            status = "open"
        if score is not None:
            pays = float(self._won(b["outcome"], hg, ag))
        else:
            note = f"没有赛果，按 Polymarket 的结算每股 {pays:g}"
            self.store.execute("UPDATE bets SET settle_note=?, settle_mismatch=0 WHERE id=?", (note, b["id"]))
            self._settle_msgs.append(f"bets #{b['id']} {note}")
        pnl = shares * pays - stake
        won = pnl > 0
        clv = (close - b["price"]) if close is not None else None
        if notes == (b.get("notes") or ""):
            notes = b.get("notes")                         # 没变就原样写回（不把 '' 改成 NULL）
        self.store.execute("UPDATE bets SET status=?, settled_at=?, hg=?, ag=?, pnl=?, close_price=?, clv=?, "
                           "shares=?, stake=?, notes=?, fill_rule=? WHERE id=?",
                           ("won" if won else "lost", now.isoformat(), hg, ag, pnl, close, clv, shares, stake,
                            notes, rule, b["id"]))
        return "done"

    def _pm_payout(self, token_id: str) -> float | None:
        """Polymarket 自己的结算：这个代币每股付多少（1 / 0，取消的比赛 0.5）；还没结算返回 None。"""
        try:
            for m in self.http.get_json(f"{self.gamma.base}/markets",
                                        params={"clob_token_ids": token_id, "closed": "true"}, ttl=600) or []:
                paid = market_payouts(m).get(str(token_id))
                if paid is not None:
                    return paid
        except Exception as e:  # noqa: BLE001
            log.info("Polymarket 结算查询失败（%s）：%s", token_id[:12], e)
        return None

    def _settle_disagreement(self, d: dict, now: datetime) -> bool:
        """结算一条大分歧记录（按模型下注和反着下注的单位收益、CLV）。"""
        ko = self._iso_dt(d["kickoff"])
        info = self._event_now(d["div"], d.get("event_id"))
        if info and info.get("kickoff") is not None:    # 改期：按 ESPN 现在的开球时间
            ko = info["kickoff"].to_pydatetime()
        if now < ko + timedelta(hours=2, minutes=30):
            return False
        if info and info.get("completed") and info.get("hg") is not None and \
                (info.get("home"), info.get("away")) == (d["home"], d["away"]):
            score = (info["hg"], info["ag"])
        else:
            score = self._final_score(d["div"], d["home"], d["away"], ko)
        if score is None:
            return False
        hg, ag = score
        won = self._won(d["outcome"], hg, ag)
        first = int(datetime.fromisoformat(d["first_seen"]).timestamp())
        hist = self.clob.price_history(d["token_id"], first, int(ko.timestamp()))
        close = _close_price(hist)
        clv = (close - d["mid"]) if close is not None and d["mid"] is not None else None
        self.store.execute(
            "UPDATE disagreements SET result=?, hg=?, ag=?, close_price=?, clv=?, pnl_model=?, pnl_reverse=?, settled_at=? WHERE id=?",
            (int(won), hg, ag, close, clv, rv.unit_pnl(won, d["eff_price"]), rv.unit_pnl(not won, d["opp_eff"]),
             now.isoformat(), d["id"]))
        return True

    def backfill_fill_v2(self, max_rows: int = 300) -> int:
        """P0-4：已结算的注单按“成交记录”口径补算 status_v2 / pnl_v2 / fill_shares_v2（只写新列，原来的 status / pnl 不动）。
        吃单成交是确定的，新旧口径相同。旧挂单没有下单时的排队数据（queue_ahead），按排在队首算——偏乐观，备注里写明。"""
        rows = self.store.query("SELECT * FROM bets WHERE status IN ('won','lost','unfilled') AND status_v2 IS NULL "
                                "ORDER BY id LIMIT ?", (max_rows,))
        n = 0
        for b in rows:
            if not b["maker"]:
                self.store.execute("UPDATE bets SET status_v2=?, pnl_v2=?, fill_shares_v2=?, fill_v2_note=? WHERE id=?",
                                   (b["status"], b["pnl"], b["shares"], "吃单（成交确定，两种口径相同）", b["id"]))
                n += 1
                continue
            if b.get("fill_rule") == "trades_v2":     # 结算时已经按成交记录判断过
                self.store.execute("UPDATE bets SET status_v2=?, pnl_v2=?, fill_shares_v2=?, fill_v2_note=? WHERE id=?",
                                   (b["status"], b["pnl"], b["shares"] if b["status"] != "unfilled" else 0.0,
                                    "结算时已按成交记录判断", b["id"]))
                n += 1
                continue
            if b["hg"] is None or b["ag"] is None:
                continue
            cid, opp = b.get("condition_id"), b.get("opp_token_id")
            if not cid:
                m = self.gamma.market_by_token(b["token_id"])
                if not m or not m.get("conditionId"):
                    continue                          # 查不到盘口：下次再试
                toks = [str(t) for t in json.loads(m.get("clobTokenIds") or "[]")]
                cid = str(m["conditionId"])
                opp = next((t for t in toks if t != str(b["token_id"])), None)
            created = int(datetime.fromisoformat(b["created"]).timestamp())
            ko = int(self._iso_dt(b.get("kickoff_actual") or b["kickoff"]).timestamp())
            tr = self.clob.trades(cid, created, ko)
            if tr is None:
                continue
            L = float(b["price"])
            ordered = float(b.get("shares_ordered") or b["shares"])
            hit = sum(size for (_ts, tok, side, price, size) in tr
                      if (tok == b["token_id"] and side == "SELL" and price <= L + 1e-9)
                      or (opp and tok == opp and side == "BUY" and price >= 1 - L - 1e-9))
            q0 = b.get("queue_ahead")
            filled = max(0.0, min(ordered, hit - float(q0 or 0.0)))
            note = (f"按成交记录：开球前可成交 {hit:.1f} 股" +
                    ("；旧单没有下单时的排队数据，按排在队首算（偏乐观）" if q0 is None else f"，排在前面 {q0:.1f} 股"))
            if filled + 1e-9 < min(ordered, float(b.get("min_size") or 5.0)):
                st2, pnl2, sh2 = "unfilled", 0.0, 0.0
            else:
                won = self._won(b["outcome"], b["hg"], b["ag"])
                st2, sh2 = ("won" if won else "lost"), round(filled, 2)
                pnl2 = round(sh2 * (1 - L) if won else -sh2 * L, 4)
                if filled + 1e-9 < ordered:
                    note += f"；部分成交 {filled:.2f}/{ordered:.2f} 股"
            self.store.execute("UPDATE bets SET status_v2=?, pnl_v2=?, fill_shares_v2=?, fill_v2_note=?, "
                               "condition_id=COALESCE(condition_id, ?), opp_token_id=COALESCE(opp_token_id, ?) WHERE id=?",
                               (st2, pnl2, sh2, note, cid, opp, b["id"]))
            n += 1
        return n

    def settle_quotes(self, max_tokens: int = 800, workers: int = 6) -> int:
        """P1-10：给已开球的盘口快照补收盘中间价（开球前 30 分钟中位数）、决策时点 CLV 和结果。"""
        rows = self.store.query("SELECT id, match_key, div, kickoff, token_id, outcome, mid, event_id, created "
                                "FROM quotes WHERE y IS NULL ORDER BY id LIMIT 20000")
        if not rows:
            return 0
        now = datetime.now(UTC)
        Q = pd.DataFrame(rows)
        Q["ko"] = Q["kickoff"].map(self._iso_dt)
        Q = Q[Q["ko"] + timedelta(hours=2, minutes=30) <= now]
        if Q.empty:
            return 0
        scores = {}
        for mk, g in Q.groupby("match_key"):
            r0 = g.iloc[0]
            _, home, away = mk.split("|")
            info = self._event_now(r0["div"], r0["event_id"]) if r0["event_id"] else None
            if info and info.get("completed") and info.get("hg") is not None:
                scores[mk] = (info["hg"], info["ag"])
            else:
                sc = self._final_score(r0["div"], home, away, r0["ko"])
                if sc is not None:
                    scores[mk] = sc
        Q = Q[Q["match_key"].isin(scores)]
        if Q.empty:
            return 0
        toks = Q.drop_duplicates(["token_id", "kickoff"])[["token_id", "ko"]].head(max_tokens)
        from concurrent.futures import ThreadPoolExecutor

        def close_of(t):
            tok, ko = t
            end = int(ko.timestamp())
            return (tok, ko), _close_price(self.clob.price_history(tok, end - 2 * 3600, end, ttl=None))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            closes = dict(ex.map(close_of, list(toks.itertuples(index=False, name=None))))
        n = 0
        stamp = now.isoformat()
        with self.store.transaction():
            for r in Q.itertuples(index=False):
                if (r.token_id, r.ko) not in closes:
                    continue
                hg, ag = scores[r.match_key]
                y = int(self._won(r.outcome, hg, ag))
                c = closes[(r.token_id, r.ko)]
                clv = (c - r.mid) if c is not None and r.mid is not None and pd.notna(r.mid) else None
                self.store.execute("UPDATE quotes SET close_mid=?, clv_mid=?, y=?, settled_at=? WHERE id=?",
                                   (c, clv, y, stamp, int(r.id)))
                n += 1
        return n

    def _check_resolutions(self, max_rows: int = 200) -> list[str]:
        """P1-6：已结算的注单 / 大分歧记录和 Polymarket 自己的结算价核对。还没出结算价的下次再核；
        不一致的 settle_mismatch=1，在 settle 输出和下一份报告里提示，perf 单独列出、不混进统计。"""
        out = []
        for table, start_col in (("bets", "created"), ("disagreements", "first_seen")):
            ok_status = "status IN ('won','lost')" if table == "bets" else "result IS NOT NULL"
            rows = self.store.query(f"SELECT * FROM {table} WHERE {ok_status} AND settle_mismatch IS NULL "
                                    f"ORDER BY id DESC LIMIT ?", (max_rows,))
            for r in rows:
                ko = self._iso_dt(r.get("kickoff_actual") or r["kickoff"])
                start = int(self._iso_dt(r[start_col]).timestamp())
                # 结算价是“现在”的价格：窗口末尾到开球为止即可，接口会附上当前价
                fp = self.clob.resolution_price(r["token_id"], start, int(ko.timestamp()))
                if fp is None:
                    continue
                won = (r["status"] == "won") if table == "bets" else bool(r["result"])
                bad = int((fp >= 0.5) != won)
                self.store.execute(f"UPDATE {table} SET settle_mismatch=? WHERE id=?", (bad, r["id"]))
                if bad:
                    msg = (f"【结算不一致】{table} #{r['id']} {r['match_key']} {r['label']}：库里记"
                           f"{'赢' if won else '输'}，Polymarket 结算价 {fp:g}")
                    log.warning(msg)
                    out.append(msg)
        return out

    # ------------------------------------------------------------------ 作废（P1-9）
    def cancel_candidates(self, strategy: str, match_key: str | None = None, mode: str = "paper") -> list[dict]:
        """还没开球的 open / pending 注单（用 Python 比较时间，不用 SQL 字符串比较）。"""
        q = "SELECT * FROM bets WHERE status IN ('open','pending') AND mode=?"
        params: list = [mode]
        if strategy != "all":
            q += " AND strategy=?"
            params.append(strategy)
        if match_key:
            q += " AND match_key=?"
            params.append(match_key)
        now = datetime.now(UTC)
        out = []
        for b in self.store.query(q, params):
            ko = datetime.fromisoformat(b.get("kickoff_actual") or b["kickoff"])
            if ko.tzinfo is None:
                ko = ko.replace(tzinfo=UTC)
            if ko > now:
                out.append(b)
        return out

    def cancel(self, ids: list[int], reason: str) -> int:
        """置 status='cancelled'、pnl=0，备注原因和操作时间（北京时间）。cancelled 是正式状态：不结算、不计入收益。"""
        from zoneinfo import ZoneInfo
        stamp = datetime.now(ZoneInfo(self.cfg.get("display_tz", "Asia/Shanghai"))).strftime("%Y-%m-%d %H:%M")
        n = 0
        with self.store.transaction():
            for b in self.store.query(f"SELECT id, status, notes FROM bets WHERE id IN ({','.join('?' * len(ids))})", ids):
                if b["status"] not in ("open", "pending"):
                    continue
                note = ((b["notes"] or "") + f" | {stamp} 作废：{reason}（原状态 {b['status']}）").strip(" |")
                self.store.execute("UPDATE bets SET status='cancelled', pnl=0, settled_at=?, notes=? WHERE id=?",
                                   (now_iso(), note, b["id"]))
                n += 1
        return n

    @staticmethod
    def _strategy_sql(strategy: str | None) -> tuple[str, tuple]:
        """perf --strategy 支持逗号分隔多个版本（P3-7）。"""
        if not strategy:
            return "", ()
        xs = [x.strip() for x in str(strategy).split(",") if x.strip()]
        return f" AND strategy IN ({','.join('?' * len(xs))})", tuple(xs)

    def _settled_bets(self, mode: str | None = None, tag: str | None = None, strategy: str | None = None,
                      include_mismatch: bool = False) -> pd.DataFrame:
        """已结算（won / lost）的注单。和 Polymarket 结算价对不上的（settle_mismatch=1）默认不计入（P1-6）。"""
        q = "SELECT * FROM bets WHERE status IN ('won','lost')" + (" AND mode=?" if mode else "")
        q += " AND tag=?" if tag else " AND (tag IS NULL OR tag='')"
        sq, sp = self._strategy_sql(strategy)
        q += sq
        if not include_mismatch:
            q += " AND (settle_mismatch IS NULL OR settle_mismatch=0)"
        params = ((mode,) if mode else ()) + ((tag,) if tag else ()) + sp
        return pd.DataFrame(self.store.query(q, params))

    def mismatch_bets(self, strategy: str | None = None) -> pd.DataFrame:
        sq, sp = self._strategy_sql(strategy)
        return pd.DataFrame(self.store.query("SELECT id, match_key, home, away, label, status, pnl FROM bets "
                                             "WHERE settle_mismatch=1" + sq, sp))

    def open_bets(self, strategy: str | None = None) -> int:
        sq, sp = self._strategy_sql(strategy)
        q = "SELECT COUNT(*) AS n FROM bets WHERE status IN ('open','pending')" + sq
        return int(self.store.query(q, sp)[0]["n"])

    def backfill_columns(self) -> int:
        """只补新列（P0-1 payoff_key、P1-4 bt_universe）：旧注单这两列为空时按 outcome 补算，原有列不动。"""
        from .poly.mapping import bt_universe, payoff_key
        n = 0
        rows = self.store.query("SELECT id, outcome FROM bets WHERE payoff_key IS NULL OR bt_universe IS NULL")
        if not rows:
            return 0
        with self.store.transaction():
            for r in rows:
                try:
                    o = json.loads(r["outcome"])
                    self.store.execute("UPDATE bets SET payoff_key=COALESCE(payoff_key, ?), bt_universe=COALESCE(bt_universe, ?) "
                                       "WHERE id=?", (payoff_key(o), bt_universe(o), r["id"]))
                    n += 1
                except (TypeError, ValueError, KeyError):
                    continue
        return n

    def performance_tables(self, mode: str | None = None, tag: str | None = None,
                           strategy: str | None = None) -> dict[str, pd.DataFrame]:
        """按盘口、模型版本、模型比 Pinnacle 的差距、是否在回测范围内、同场复核标记、挂单位置分组看
        命中率 vs 盈亏平衡线、收益率、CLV（结算核对不一致的不计入）。"""
        self.backfill_columns()
        df = self._settled_bets(mode, tag, strategy)
        if df.empty:
            return {}
        flag_pts = self.cfg["betting"].get("pinnacle_flag_pts", 0.10)
        df["模型版本"] = df["model_base"].map(_base_zh)
        df["模型比Pinnacle"] = [rv.pin_bucket(q - qp if qp is not None and pd.notna(qp) else None, flag_pts)
                               for q, qp in zip(df["model_q"], df["q_pin"])]
        df["盘口"] = df["market"]
        out = {"全部": rv.bet_stats(df), "按模型版本": rv.bet_stats(df, "模型版本"), "按盘口": rv.bet_stats(df, "盘口"),
               "按模型比 Pinnacle（Pinnacle 只作参照）": rv.bet_stats(df, "模型比Pinnacle")}
        if "bt_universe" in df:      # P1-4
            df["回测范围"] = df["bt_universe"].map(lambda v: "在回测覆盖的盘口线内" if v == 1 else
                                                 "不在回测范围内（如单队进球 0.5）" if v == 0 else "未知")
            out["按是否在回测范围内"] = rv.bet_stats(df, "回测范围")
        if "flags" in df:            # P2-4 第一阶段
            df["同场复核"] = df["flags"].fillna("").map(lambda f: "同场复核没通过、方向相同（只标记）"
                                                    if "sibling_review_failed" in f else "没有这个标记")
            if (df["同场复核"] != "没有这个标记").any():
                out["按同场复核标记（P2-4，只标记不拦截）"] = rv.bet_stats(df, "同场复核")
        mk = df[df["maker"] == 1]
        if not mk.empty:              # P0-4：挂单位置分组
            def pos(r):
                bb = r.get("best_bid")
                if bb is None or pd.isna(bb):
                    n = str(r.get("notes") or "")
                    return "低于或排在最优买价（旧单备注）" if "最优买价" in n else "挂在价差里（旧单）"
                return ("挂在价差里" if r["price"] > bb + 1e-9 else
                        "排在最优买价（排队）" if abs(r["price"] - bb) <= 1e-9 else "低于最优买价")
            mk = mk.assign(挂单位置=[pos(r) for r in mk.to_dict("records")])
            out["挂单按挂单位置（只看已成交的挂单）"] = rv.bet_stats(mk, "挂单位置")
        return out

    def fill_basis_table(self, mode: str | None = None, strategy: str | None = None) -> pd.DataFrame:
        """P0-4：三种成交口径并排——现在的记录 / 按成交记录（status_v2、pnl_v2）/ 假设全部挂单都按挂单价成交。"""
        q = "SELECT * FROM bets WHERE status IN ('won','lost','unfilled') AND (tag IS NULL OR tag='')"
        q += " AND mode=?" if mode else ""
        sq, sp = self._strategy_sql(strategy)
        q += sq + " AND (settle_mismatch IS NULL OR settle_mismatch=0)"
        df = pd.DataFrame(self.store.query(q, ((mode,) if mode else ()) + sp))
        if df.empty:
            return pd.DataFrame()
        rows = []

        def row(name, filled, stake, pnl, won, note=""):
            n, st, pl = int(filled.sum()), float(stake[filled].sum()), float(pnl[filled].sum())
            rows.append({"口径": name, "成交笔数": n, "投入USDC": round(st, 2), "盈亏USDC": round(pl, 2),
                         "收益率": f"{pl / st:+.1%}" if st else "—",
                         "命中率": f"{won[filled].mean():.0%}" if n else "—", "说明": note})
        cur_f = df["status"].isin(["won", "lost"])
        row("现在的记录", cur_f, df["stake"], df["pnl"].fillna(0), df["status"] == "won",
            "挂单：中间价曾触及挂单价算全部成交（旧规则）；s1214 起有成交记录时按成交记录")
        if "status_v2" in df and df["status_v2"].notna().any():
            v2 = df[df["status_v2"].notna()]
            f2 = v2["status_v2"].isin(["won", "lost"])
            st2 = v2["fill_shares_v2"].fillna(0) * v2["price"]
            st2 = st2.where(v2["maker"] == 1, v2["stake"])
            row("按成交记录", f2, st2, v2["pnl_v2"].fillna(0), v2["status_v2"] == "won",
                f"开球前有人以不高于挂单价卖出才算成交，允许部分成交；旧挂单按排在队首算（偏乐观）。已补算 {len(v2)}/{len(df)} 笔")
        ok = df["hg"].notna() & df["ag"].notna()
        d3 = df[ok].copy()
        if not d3.empty:
            won3 = pd.Series([self._won(o, h, a) for o, h, a in zip(d3["outcome"], d3["hg"], d3["ag"])], index=d3.index)
            sh = d3["shares_ordered"].fillna(d3["shares"]) if "shares_ordered" in d3 else d3["shares"]
            stake3 = (sh * d3["price"]).where(d3["maker"] == 1, d3["stake"])
            pnl3 = pd.Series(np.where(won3, sh * (1 - d3["price"]), -sh * d3["price"]), index=d3.index)
            pnl3 = pnl3.where(d3["maker"] == 1, d3["pnl"].fillna(0))
            row("假设挂单全部按挂单价成交", pd.Series(True, index=d3.index), stake3, pnl3, won3, "上限口径（偏乐观）")
        return pd.DataFrame(rows)

    def decision_clv_table(self, strategy: str | None = None) -> pd.DataFrame:
        """P1-10：决策时点 CLV（收盘中间价 − 决策时中间价），全部候选 / 成交的 / 没成交的 / 被复核拦下的。"""
        sq, sp = self._strategy_sql(strategy)
        Q = pd.DataFrame(self.store.query("SELECT * FROM quotes WHERE y IS NOT NULL" + sq, sp))
        if Q.empty:
            return pd.DataFrame()
        Q = Q.sort_values("id").drop_duplicates(["match_key", "token_id", "decision"])
        B = pd.DataFrame(self.store.query("SELECT match_key, token_id, status, status_v2 FROM bets"))
        filled, unfilled = set(), set()
        if not B.empty:
            st = B["status_v2"].fillna(B["status"])
            filled = set(zip(B.loc[st.isin(["won", "lost"]), "match_key"], B.loc[st.isin(["won", "lost"]), "token_id"]))
            unfilled = set(zip(B.loc[st == "unfilled", "match_key"], B.loc[st == "unfilled", "token_id"]))
        key = list(zip(Q["match_key"], Q["token_id"]))
        groups = {
            "全部候选（过了价值门槛）": Q["decision"].isin(["bet", "review", "dropped"]),
            "记了单且成交的": (Q["decision"] == "bet") & pd.Series([k in filled for k in key], index=Q.index),
            "记了单但没成交的": (Q["decision"] == "bet") & pd.Series([k in unfilled for k in key], index=Q.index),
            "被复核拦下的": (Q["decision"] == "review") & ~Q["reason"].fillna("").str.contains("复核通过"),
            "被仓位 / 限额放弃的": Q["decision"] == "dropped",
        }
        rows = []
        for name, m in groups.items():
            g = Q[m & Q["clv_mid"].notna()]
            if g.empty:
                rows.append({"分组": name, "笔数": 0})
                continue
            ci = 196 * g["clv_mid"].std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else 0.0
            rows.append({"分组": name, "笔数": len(g), "决策时中间价": f"{g['mid'].mean():.3f}",
                         "收盘中间价": f"{g['close_mid'].mean():.3f}",
                         "平均CLV": f"{g['clv_mid'].mean() * 100:+.1f}±{ci:.1f}点",
                         "命中率": f"{g['y'].mean():.0%}", "模型平均": f"{g['q'].mean():.0%}"})
        return pd.DataFrame(rows)

    def shadow_eval(self, strategy: str | None = None, price_range: tuple[float, float] = (0.415, 0.595),
                    since: str | None = None) -> pd.DataFrame:
        """P2-2 对照组（只记账、不下注，全部从 quotes 表事后算）：
        A. 同一批比赛里，中间价在 price_range（s1208 历史选单的价格区间）内的“第一个代币”全部按决策时卖价 + 手续费买 1 单位（不看模型）；
        B. 规则选中的单（过了价值门槛的普通候选）全部按决策时卖价 + 手续费吃单 1 单位（成交确定，不依赖成交口径）；
        C. 实际记录的注单（按成交记录口径 status_v2 / pnl_v2）。
        A 组只是衡量模型贡献的标尺：不下注、不进资金、不影响任何选单。"""
        from .betting.decide import fee_per_share
        sq, sp = self._strategy_sql(strategy)
        q = "SELECT * FROM quotes WHERE y IS NOT NULL" + sq + (" AND created>=?" if since else "")
        Q = pd.DataFrame(self.store.query(q, sp + ((since,) if since else ())))
        rows = []

        def summarize(name, price, y, note=""):
            n = len(price)
            if n == 0:
                rows.append({"组": name, "笔数": 0, "说明": note})
                return
            price, y = np.asarray(price, float), np.asarray(y, float)
            pnl = np.where(y == 1, 1 / price - 1, -1.0)
            se = np.sqrt(max((price * (1 - price)).mean(), 1e-9) / n)
            rows.append({"组": name, "笔数": n, "含费买入价": f"{price.mean():.3f}", "命中率": f"{y.mean():.1%}",
                         "命中-价格": f"{(y - price).mean() * 100:+.1f}±{196 * se:.1f}点",
                         "每注收益": f"{pnl.mean():+.1%}", "说明": note})
        if not Q.empty:
            Q = Q.sort_values("id").drop_duplicates(["match_key", "token_id"], keep="first")   # 每个代币取第一次决策
            Q = Q[Q["ask"].notna() & (Q["ask"] > 0) & (Q["ask"] < 1)]
            eff = Q["ask"] + [fee_per_share(a, r if pd.notna(r) else 0.05, e if pd.notna(e) else 1.0)
                              for a, r, e in zip(Q["ask"], Q["fee_rate"], Q["fee_exp"])]
            lo, hi = price_range
            A = (Q["is_first"] == 1) & Q["mid"].between(lo, hi)
            summarize(f"A. 不看模型：第一个代币、中间价 {lo:.3f}–{hi:.3f} 全买", eff[A], Q.loc[A, "y"],
                      "对照组，只记账")
            B = Q["decision"].isin(["bet", "dropped"])
            summarize("B. 规则选中的单，全部按决策时卖价吃单", eff[B], Q.loc[B, "y"], "成交确定，不依赖成交口径")
        else:
            rows.append({"组": "A / B", "笔数": 0, "说明": "quotes 表还没有已结算的记录（2026-12-14 起 scan --paper 才记）"})
        bq = "SELECT * FROM bets WHERE (tag IS NULL OR tag='') AND status_v2 IN ('won','lost')" + sq + \
             (" AND created>=?" if since else "")
        Bt = pd.DataFrame(self.store.query(bq, sp + ((since,) if since else ())))
        if not Bt.empty:
            price = Bt["eff_price"].astype(float)
            summarize("C. 实际记录的注单（按成交记录口径）", price, (Bt["status_v2"] == "won").astype(int),
                      "每笔按 1 单位算，和资金无关")
        else:
            rows.append({"组": "C. 实际记录的注单", "笔数": 0})
        return pd.DataFrame(rows)

    def evidence_summary(self, strategy: str | None = None, mode: str | None = None) -> list[str]:
        """P2-1：主指标（按成交记录口径的“命中 − 含费买入价”）的 95% 区间，以及所需样本量和停止条件。"""
        q = ("SELECT * FROM bets WHERE COALESCE(status_v2, status) IN ('won','lost') AND (tag IS NULL OR tag='')"
             " AND (settle_mismatch IS NULL OR settle_mismatch=0)" + (" AND mode=?" if mode else ""))
        sq, sp = self._strategy_sql(strategy)
        df = pd.DataFrame(self.store.query(q + sq, ((mode,) if mode else ()) + sp))
        if df.empty:
            return []
        st = df["status_v2"].fillna(df["status"])
        d = df[st.isin(["won", "lost"])]
        if d.empty:
            return []
        y = (st[d.index] == "won").astype(float)
        p = d["eff_price"].astype(float)
        n = len(d)
        diff = float((y - p).mean())
        se = float(np.sqrt(max((p * (1 - p)).mean(), 1e-9) / n))
        return [f"主指标（按成交记录口径）：{n} 笔，命中 − 含费买入价 = {diff * 100:+.1f} ± {196 * se:.1f} 个点（95% 区间）。",
                "要以 80% 的把握确认 4 个点的优势约需 950 笔（单侧 5%）；600 笔时 95% 区间约 ±4 个点。"
                "在此之前只做模拟，不因为 20–30 笔的结果改任何参数。",
                "预先定好的停止条件：累计 400 笔以上且“命中 − 价格”的点估计低于 +1，或者“不看模型”的对照（shadow-eval 的 A 组）"
                "连续三个月不高于 0 → 停止这一版规则，不再调参数挽救。"]

    def performance(self, mode: str | None = None, tag: str | None = None, strategy: str | None = None) -> dict:
        """tag=None：普通注单（不含大分歧模拟单）；tag="disagree"：只看大分歧模拟单。strategy：只看这一版（P3-7）。"""
        q = "SELECT * FROM bets WHERE status IN ('won','lost')" + (" AND mode=?" if mode else "")
        q += " AND tag=?" if tag else " AND (tag IS NULL OR tag='')"
        sq, sp = self._strategy_sql(strategy)
        q += sq + " AND (settle_mismatch IS NULL OR settle_mismatch=0)"
        params = ((mode,) if mode else ()) + ((tag,) if tag else ()) + sp
        rows = self.store.query(q, params)
        if not rows:
            return {"n": 0}
        df = pd.DataFrame(rows)
        out = {"n": len(df), "staked": round(df["stake"].sum(), 2), "pnl": round(df["pnl"].sum(), 2),
               "roi": round(df["pnl"].sum() / df["stake"].sum(), 4) if df["stake"].sum() else None,
               "avg_clv": round(df["clv"].dropna().mean(), 4) if df["clv"].notna().any() else None,
               "by_market": {}}
        for mk, g in df.groupby("market"):
            out["by_market"][mk] = {"n": len(g), "roi": round(g["pnl"].sum() / g["stake"].sum(), 4),
                                    "avg_clv": round(g["clv"].dropna().mean(), 4) if g["clv"].notna().any() else None}
        return out
