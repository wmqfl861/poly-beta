"""主流程：拟合 → 汇总伤停/首发/新闻/赔率 → 预测比分矩阵 → 给 Polymarket 每个份额定价 → 下注建议。"""
from __future__ import annotations

import json
import logging
import math
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .betting.staking import (Candidate, RiskConfig, evaluate_candidate, flag_policy_for, market_allowed,
                              size_match_bets, win_mask)
from .config import blend_weight, league_model_params, market_mode
from .data import football_data
from .model.cards import RedCardParams, discipline_table, match_red_probs, red_card_mixture_matrix
from .model.core import CoreSpec, SplitModel, apply_style, fit_core
from .model.dixon_coles import DCParams, effective_goals, fit_dixon_coles, newcomer_priors, team_origins
from .model.lineup import LineupConfig, match_player, team_strength_adjustment
from .model.market_blend import blend_lambdas, implied_params
from .model.markets import MarketPricer, score_matrix
from .news_ai.assess import assessment_adjust
from .news_ai.extract import Fact, TeamNewsState, aggregate, soft_adjust
from .model.lineup_value import xi_adjustment
from .store import Store
from .timeutil import utc_today

log = logging.getLogger(__name__)

SEARCH_LABELS = {
    "Paris SG": "PSG", "Marseille": "Olympique de Marseille", "Lyon": "Olympique Lyonnais", "Monaco": "AS Monaco",
    "Lille": "LOSC", "Lens": "RC Lens", "Rennes": "Stade Rennais", "Nice": "OGC Nice", "Strasbourg": "RC Strasbourg",
    "Toulouse": "Toulouse FC", "Brest": "Stade Brestois", "Auxerre": "AJ Auxerre", "Angers": "Angers SCO",
    "Le Havre": "Le Havre AC", "Lorient": "FC Lorient", "Le Mans": "Le Mans FC", "Troyes": "ESTAC Troyes",
    "Paris FC": "Paris FC", "St Etienne": "ASSE", "Nantes": "FC Nantes", "Metz": "FC Metz", "Reims": "Stade de Reims",
    "Montpellier": "Montpellier HSC", "Clermont": "Clermont Foot", "Guingamp": "EA Guingamp", "Pau FC": "Pau FC",
    "Laval": "Stade Lavallois", "Annecy": "FC Annecy", "Dijon": "Dijon FCO", "Dunkerque": "USL Dunkerque",
    "Grenoble": "Grenoble Foot 38", "Boulogne": "US Boulogne", "Nancy": "AS Nancy Lorraine", "Red Star": "Red Star FC",
    "Rodez": "Rodez AF", "Sochaux": "FC Sochaux",
}


def _utc(dt) -> datetime | None:
    if dt is None or (isinstance(dt, float) and math.isnan(dt)):
        return None
    if isinstance(dt, str):
        try:
            dt = datetime.fromisoformat(dt.replace("Z", "+00:00"))
        except ValueError:
            return None
    if isinstance(dt, pd.Timestamp):
        dt = dt.to_pydatetime()
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


@dataclass
class MatchInfo:
    league: str
    home: str
    away: str
    kickoff: datetime | None = None
    home_squad: pd.DataFrame | None = None
    away_squad: pd.DataFrame | None = None
    api_availability: dict = field(default_factory=dict)  # team -> {player_id: {'pi','status','reason'}}
    lineups: dict = field(default_factory=dict)  # team -> {'starting','bench','fetched_at'}
    facts: list = field(default_factory=list)  # list[Fact]
    market: dict | None = None  # {'home','draw','away','over25'?, 'snapshot', 'source'}
    referee_mult: float = 1.0
    rest_days: dict = field(default_factory=dict)  # team -> 距上一场（任何赛事）的天数
    assessment: dict | None = None  # 比赛级 AI 研判（validate_assessment 的输出）
    extra: dict = field(default_factory=dict)  # 其它上下文，如 next_match


@dataclass
class Prediction:
    league: str
    home: str
    away: str
    kickoff: datetime | None
    lam_base: float
    mu_base: float
    lam_model: float
    mu_model: float
    lam: float
    mu: float
    rho: float
    matrix: np.ndarray = field(repr=False)
    lam_market: float | None = None
    mu_market: float | None = None
    p_red_home: float | None = None
    p_red_away: float | None = None
    details: dict = field(default_factory=dict)
    ref_matrix: np.ndarray | None = field(default=None, repr=False)  # 博彩参考（Pinnacle 反推）的比分矩阵，不参与计算

    @property
    def match_key(self) -> str:
        d = self.kickoff.strftime("%Y-%m-%d") if self.kickoff else "na"
        return f"{self.league}:{d}:{self.home}-{self.away}"

    @property
    def pricer(self) -> MarketPricer:
        return MarketPricer(self.matrix)

    def summary(self) -> dict:
        s = self.pricer.summary()
        return {
            "match": self.match_key,
            "lambda": {"base": [round(self.lam_base, 3), round(self.mu_base, 3)],
                       "model_info": [round(self.lam_model, 3), round(self.mu_model, 3)],
                       "market": [round(self.lam_market, 3), round(self.mu_market, 3)] if self.lam_market else None,
                       "final": [round(self.lam, 3), round(self.mu, 3)]},
            "rho": round(self.rho, 3),
            "red_card_prob": [self.p_red_home, self.p_red_away],
            "markets": s,
            "details": self.details,
        }


class Engine:
    def __init__(self, cfg: dict, store: Store | None = None):
        self.cfg = cfg
        self.data_dir = Path(cfg["data_dir"])
        self.store = store or Store(self.data_dir / "ligue_poly.sqlite")
        self.history: pd.DataFrame | None = None
        self.models: dict[str, DCParams | SplitModel] = {}
        self.discipline: dict = {}
        self.priors: dict = {}
        self.value_rel: dict[str, dict[str, float]] = {}  # 联赛 -> {球队: 相对 log 身价}
        self.value_info: dict = {}  # 身价数据的新鲜度（freshness 用）：截至日期、天数、是否沿用、缺身价的球队
        self.espn_merged: dict = {}  # load_history 从 ESPN 补进来的比分场数（按联赛）
        self.espn_stats_filled: dict = {}  # 其中用 ESPN 赛后统计补了射门/射正/角球的场数（fill_stats_from_espn）
        self.csv_refresh: dict = {}  # load_history 这一次有没有重新下载当季 CSV、结果如何（freshness / errors 用）
        mc = cfg["model"]
        self.red_params = RedCardParams(k_own=mc["red_card"]["k_own"], k_opp=mc["red_card"]["k_opp"])
        self.lineup_cfg = LineupConfig(kappa_att=mc["lineup"]["kappa_att"], kappa_def=mc["lineup"]["kappa_def"],
                                       max_abs_log_adj=mc["lineup"]["max_abs_log_adj"])
        self.lineup_cfgs = {}
        for lg, over in (mc["lineup"].get("per_league") or {}).items():
            self.lineup_cfgs[lg] = LineupConfig(kappa_att=over.get("kappa_att", mc["lineup"]["kappa_att"]),
                                                kappa_def=over.get("kappa_def", mc["lineup"]["kappa_def"]),
                                                max_abs_log_adj=mc["lineup"]["max_abs_log_adj"])

    # ---------- 数据与拟合 ----------
    CSV_STATE = ".last_csv_refresh"  # data/ 下：football-data.co.uk 最近一次刷新（成功/失败）的记录

    def csv_refresh_due(self, now: datetime | None = None) -> tuple[bool, str]:
        """当季 CSV 要不要重新下载（审计 P3-5）：上次成功不到 csv_refresh.min_hours 小时、2 小时内有开球
        （开球前的扫描要准时）、或上次失败不到 retry_hours 小时（网站不可达时不必每轮都等超时）都不下载。"""
        rc = self.cfg.get("csv_refresh") or {}
        now = now or datetime.now(timezone.utc)
        st = self.csv_state()
        ok_at, try_at = _utc(st.get("last_ok")), _utc(st.get("last_attempt"))
        if ok_at and now - ok_at < timedelta(hours=float(rc.get("min_hours", 12))):
            return False, f"上次刷新于 {(now - ok_at).total_seconds() / 3600:.1f} 小时前"
        soon = float(rc.get("skip_within_kickoff_hours", 2))
        kos = [_utc(u.get("kickoff")) for u in load_upcoming(self.data_dir / "upcoming.json")]
        if soon > 0 and any(k and timedelta(0) <= k - now <= timedelta(hours=soon) for k in kos):
            return False, f"{soon:g} 小时内有比赛开球，本轮不刷新"
        if st.get("last_error") and try_at and (not ok_at or try_at > ok_at) and \
                now - try_at < timedelta(hours=float(rc.get("retry_hours", 3))):
            return False, f"上次下载失败（{(now - try_at).total_seconds() / 3600:.1f} 小时前），暂不重试"
        return True, "到期"

    def csv_state(self) -> dict:
        try:
            return json.loads((self.data_dir / self.CSV_STATE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _record_csv_refresh(self, status: dict) -> None:
        st = self.csv_state()
        now = datetime.now(timezone.utc).isoformat()
        st["last_attempt"] = now
        if status.get("attempted") and not status.get("failed"):
            st.update(last_ok=now, last_error=None, consecutive_failures=0)
        elif status.get("failed"):
            st.update(last_error=status.get("error"), consecutive_failures=int(st.get("consecutive_failures", 0)) + 1)
        try:
            (self.data_dir / self.CSV_STATE).write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
        except OSError as e:
            log.warning("写 %s 失败：%s", self.CSV_STATE, e)

    def load_history(self, download: bool = True, history: pd.DataFrame | None = None,
                     refresh_csv: bool | None = None) -> pd.DataFrame:
        """download=False：只用本地数据（CSV + 已缓存的 ESPN 比分）。download=True：联网补 ESPN 比分、历史 xG、身价；
        当季 CSV 是否重新下载由 refresh_csv 决定：None = 按 csv_refresh_due 节流（watch / scan 用），True = 强制
        （update、train），False = 不下载。结果记在 self.csv_refresh（freshness 与 errors 用）。"""
        if history is not None:
            self.history = history
            return history
        raw_dir = self.data_dir / "raw"
        cur = football_data.current_season()
        seasons = list(range(cur - self.cfg["history_seasons"] + 1, cur + 1))
        self.csv_refresh = {"attempted": False}
        if download:
            due, why = (True, "强制刷新") if refresh_csv else (False, "不刷新") if refresh_csv is False \
                else self.csv_refresh_due()
            if due:
                rc = self.cfg.get("csv_refresh") or {}
                status: dict = {}
                paths = football_data.download(self.cfg["leagues"], seasons, raw_dir, status=status,
                                               timeout=(float(rc.get("connect_timeout", 10)),
                                                        float(rc.get("read_timeout", 30))))
                self._record_csv_refresh(status)
                self.csv_refresh = {"attempted": True, "reason": why, **status}
            else:
                paths = football_data.cached_paths(self.cfg["leagues"], seasons, raw_dir)
                self.csv_refresh = {"attempted": False, "reason": why}
        else:
            paths = sorted(raw_dir.glob("*.csv"))
            self.csv_refresh = {"attempted": False, "reason": "离线"}
        self.history = football_data.load_matches(paths)
        fdo = self.cfg.get("football_data_org") or {}
        if fdo.get("token"):
            self.history = self._merge_football_data_org(self.history, fdo, cur)
        if (self.cfg.get("player_data") or {}).get("source", "espn") == "espn":
            # 离线（scan --offline、ledger、evaluate --offline）也补：只读已缓存的 ESPN 赛程，不联网（审计 P1-3）
            self.history = self._merge_espn_results(self.history, cur, cache_only=not download)
        xh = self.cfg["model"].get("xg_history") or {}
        if xh.get("enabled") and xh.get("leagues") and not self.history.empty:
            from .data import xg_history

            try:
                self.history = xg_history.attach_history_xg(
                    self.history, self.data_dir / "cache" / "xg_history", download_files=download,
                    leagues=tuple(xh["leagues"]), refresh_days=float(xh.get("refresh_days", 30)))
            except Exception as e:  # noqa: BLE001
                log.warning("历史 xG 没补上（只用本赛季 xG）：%s", e)
        sv = self.cfg["model"].get("squad_value") or {}
        if download and sv.get("enabled") and str(self.cfg["model"].get("core", "split")) == "split":
            from .data import squad_value

            squad_value.download(self.data_dir / "cache" / "transfermarkt",
                                 max_age_days=float(sv.get("refresh_days", 7)))
        return self.history

    def _merge_espn_results(self, history: pd.DataFrame, season: int, cache_only: bool = False) -> pd.DataFrame:
        """用 ESPN 补上 CSV 里还没有的最新比分（法甲、法乙都有；football-data.org 免费档没有法乙）。

        cache_only=True（离线）：只读已缓存的单日赛程（Espn(cache_only=True)，没缓存的日期跳过）。
        补进来的只有比分（射门、射正、角球、xG 为空）；场数记在 self.espn_merged（freshness 用）。
        player_data.fill_stats_from_espn=True 时，再用这些比赛的 ESPN 赛后 summary 补射门、射正、角球（xG 仍缺；
        审计 P1-3 第 2 步、E9），场数记在 self.espn_stats_filled；离线时只读已缓存的 summary。"""
        from .data.espn import LEAGUE_SLUGS, TEAM_STAT_COLS, CacheMiss, Espn, events_to_df, summary_team_stats
        from .data.football_data_org import merge_recent

        pdc = self.cfg.get("player_data") or {}
        fill = bool(pdc.get("fill_stats_from_espn", False))
        self.espn_merged = {}
        self.espn_stats_filled = {}
        try:
            es = Espn(pdc.get("espn_base_url") or "https://site.api.espn.com/apis/site/v2/sports/soccer",
                      cache_dir=self.data_dir / "cache" / "espn", cache_only=cache_only)
            today = datetime.now(timezone.utc).date()
            for lg in self.cfg["leagues"]:
                if lg not in LEAGUE_SLUGS:
                    continue
                cur = history[(history["league"] == lg) & (history["season"] == season) & history["hg"].notna()]
                last = cur["date"].max().date() if not cur.empty else today - timedelta(days=150)
                try:
                    cal = es.calendar(LEAGUE_SLUGS[lg])
                except CacheMiss:
                    cal = es.cached_scoreboard_days(LEAGUE_SLUGS[lg])
                days = [d for d in cal if last - timedelta(days=2) <= d <= today]
                frames = []
                for d in days:
                    try:
                        frames.append(events_to_df(es.scoreboard(LEAGUE_SLUGS[lg], d), lg))
                    except CacheMiss:
                        continue
                ev = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
                if ev.empty:
                    continue
                ev = ev[ev["completed"] & ev["home"].notna() & ev["away"].notna()]
                if ev.empty:
                    continue
                local = ev["kickoff"].dt.tz_convert("Europe/Paris")
                recent = pd.DataFrame({"league": lg, "season": season,
                                       "date": pd.to_datetime(local.dt.date), "home": ev["home"], "away": ev["away"],
                                       "hg": ev["hg"].astype(float), "ag": ev["ag"].astype(float), "source": "espn"})
                if fill:
                    recent = self._fill_espn_stats(es, LEAGUE_SLUGS[lg], lg, history, recent, ev["event_id"].to_numpy(),
                                                   summary_team_stats, TEAM_STAT_COLS, CacheMiss)
                history, n = merge_recent(history, recent)
                self.espn_merged[lg] = int(n)
                if n:
                    log.info("ESPN%s: 补充 %s 场 %s 最新比分", "（缓存）" if cache_only else "", n, lg)
        except Exception as e:  # noqa: BLE001
            log.warning("ESPN 补充比分失败（继续使用已有数据）：%s", e)
        return history

    def _fill_espn_stats(self, es, slug: str, lg: str, history: pd.DataFrame, recent: pd.DataFrame, event_ids,
                         summary_team_stats, stat_cols: dict, cache_miss) -> pd.DataFrame:
        """只对 history 里还没有的已完赛比赛取 ESPN 赛后 summary，补射门 / 射正 / 角球（取不到就保持空）。"""
        played = history.dropna(subset=["hg", "ag"]) if history is not None and not history.empty else history
        have = set(zip(played["league"], played["season"], played["home"], played["away"])) if played is not None \
            and not played.empty else set()
        cols = [c for pair in stat_cols.values() for c in pair]
        recent = recent.copy()
        for c in cols:
            recent[c] = np.nan
        n = 0
        for k, (i, r) in enumerate(recent.iterrows()):
            if (r["league"], r["season"], r["home"], r["away"]) in have:
                continue
            try:
                st = summary_team_stats(es.summary(slug, event_ids[k], final=True))
            except cache_miss:
                continue
            except Exception as e:  # noqa: BLE001
                log.info("ESPN 赛后统计没取到（%s %s-%s）：%s", lg, r["home"], r["away"], e)
                continue
            if not st or st["home"] != r["home"] or st["away"] != r["away"]:
                continue
            for c in cols:
                recent.at[i, c] = st.get(c, np.nan)
            n += int(any(np.isfinite(st.get(c, np.nan)) for c in cols))
        self.espn_stats_filled[lg] = n
        if n:
            log.info("ESPN：%s 有 %s 场用赛后统计补了射门/射正/角球", lg, n)
        return recent

    def _merge_football_data_org(self, history: pd.DataFrame, fdo: dict, season: int) -> pd.DataFrame:
        """用 football-data.org 补上 CSV 里还没有的最新比分（免费档只有法甲）。"""
        from .data.football_data_org import FootballDataOrg, matches_to_df, merge_recent

        try:
            client = FootballDataOrg(fdo["token"], fdo.get("base_url", "https://api.football-data.org/v4"),
                                     cache_dir=self.data_dir / "cache" / "football_data_org")
            for lg, code in (fdo.get("competitions") or {}).items():
                if lg not in self.cfg["leagues"]:
                    continue
                recent = matches_to_df(client.matches(code, season, "FINISHED"), lg)
                history, n = merge_recent(history, recent)
                if n:
                    log.info("football-data.org: 补充 %s 场 %s 最新比分", n, lg)
        except Exception as e:  # noqa: BLE001
            log.warning("football-data.org 补充比分失败（继续使用 CSV）：%s", e)
        return history

    def season_of(self, when: datetime) -> int:
        return when.year if when.month >= 7 else when.year - 1

    def fit(self, ref_date=None) -> dict[str, DCParams]:
        if self.history is None or self.history.empty:
            raise RuntimeError("没有历史数据：先运行 update（或 demo）")
        # 默认截止 = UTC 的明天（以前用本地日期：Asia/Shanghai 下每天 16:00–24:00 UTC 会早一天跨日）
        ref = pd.Timestamp(ref_date) if ref_date is not None else pd.Timestamp(utc_today()) + pd.Timedelta(days=1)
        hist = football_data.played(self.history)
        mc = self.cfg["model"]
        self.priors = newcomer_priors(hist)
        season = self.season_of(ref.to_pydatetime())
        core = str(mc.get("core", "split")).lower()
        self.value_rel = self._squad_value_rel(ref, season, hist) if core == "split" else {}
        for lg in self.cfg["leagues"]:
            df = hist[hist["league"] == lg].copy()
            if df.empty:
                continue
            split_cfg = (mc.get("split") or {}).get(lg)
            if core == "split" and split_cfg:
                origins = team_origins(hist, lg, season)
                prior_means = {t: self.priors.get((lg, o), (0.0, 0.0)) for t, o in origins.items()}
                sup_spec, tot_spec = CoreSpec.from_cfg(split_cfg.get("sup")), CoreSpec.from_cfg(split_cfg.get("tot"))
                if sup_spec.carry_beta > 0 or tot_spec.carry_beta > 0:
                    # 审计 E1 的实验开关只在回测/训练的逐周前推里实现（且未达标）；正式扫描不用它，开着会造成训练/线上不一致
                    log.warning("%s：model.split 里的 carry_beta 只供研究用（正式扫描不实现），请从实盘配置里去掉", lg)
                vr = self.value_rel.get(lg) or {}
                sup = fit_core(sup_spec, df, ref, lg, prior_means, vr)
                tot = fit_core(tot_spec, df, ref, lg, prior_means, vr)
                self.models[lg] = SplitModel(sup, tot, sup_spec, tot_spec)
                self.discipline[lg] = discipline_table(df, ref, params=self.red_params)
                log.info("%s split model fitted on %d matches (home %.3f, rho %.3f, squad values for %d teams)",
                         lg, sup.n_matches, sup.home_adv, sup.rho, len(vr))
                continue
            lp = league_model_params(self.cfg, lg)
            xg_h = df["hxg"] if "hxg" in df and df["hxg"].notna().any() else None
            xg_a = df["axg"] if "axg" in df and df["axg"].notna().any() else None
            df["heff"] = effective_goals(df["hg"], xg_h, df.get("hst"), lp["omega"], lp["sot_proxy_weight"])
            df["aeff"] = effective_goals(df["ag"], xg_a, df.get("ast"), lp["omega"], lp["sot_proxy_weight"])
            origins = team_origins(hist, lg, season)
            prior_means = {t: self.priors.get((lg, o), (0.0, 0.0)) for t, o in origins.items()}
            self.models[lg] = fit_dixon_coles(df, ref, lg, xi=lp["xi"], ridge=lp["ridge"],
                                              window_days=lp["window_days"], prior_means=prior_means,
                                              heff_col="heff", aeff_col="aeff")
            self.discipline[lg] = discipline_table(df, ref, params=self.red_params)
            log.info("%s fitted on %d matches (home %.3f, rho %.3f)", lg, self.models[lg].n_matches,
                     self.models[lg].home_adv, self.models[lg].rho)
        return self.models

    def _squad_value_rel(self, ref: pd.Timestamp, season: int, hist: pd.DataFrame) -> dict:
        """各联赛本赛季球队的相对 log 身价（Transfermarkt 公开数据集；失败时返回空 = 不用身价先验）。"""
        sv = self.cfg["model"].get("squad_value") or {}
        if not sv.get("enabled"):
            return {}
        try:
            from .data import squad_value

            cache = self.data_dir / "cache" / "transfermarkt"
            if not (cache / "player_valuations.csv.gz").exists():
                return {}  # 还没下载（update / scan 会下载）；拟合本身不联网
            pv = squad_value.load_valuations(cache)
            # 数据集停更后继续沿用最后一批估值（只在标准窗口已经取不到身价时才放宽，断档前输出不变）
            vals, vinfo = squad_value.squad_values_carry(pv, [ref], max_age_days=int(sv.get("max_age_days", 365)),
                                                         min_players=int(sv.get("min_players", 12)))
        except Exception as e:  # noqa: BLE001
            log.warning("球队身价不可用（不用身价先验，继续）：%s", e)
            return {}
        du = pd.Timestamp(pv["date"].max())
        self.value_info = {"data_until": du.date().isoformat(), "age_days": int((ref - du).days),
                           "carried_forward": bool(vinfo["carried"]), "teams_with_value": {}, "teams_missing": {}}
        out = {}
        for lg in sv.get("leagues") or ["F1"]:
            cur = hist[(hist["league"] == lg) & (hist["season"] == season)]
            if cur["home"].nunique() < 6:  # 赛季刚开始：用上赛季的球队名单
                cur = hist[(hist["league"] == lg) & (hist["season"] == season - 1)]
            teams = set(cur["home"]) | set(cur["away"])
            v = vals[vals["team"].isin(teams) & (vals["n_players"] >= int(sv.get("min_players", 12)))]
            self.value_info["teams_with_value"][lg] = int(len(v))
            self.value_info["teams_missing"][lg] = sorted(teams - set(v["team"]))
            if len(v) < 6:
                continue
            lv = np.log(v["value"].clip(lower=1e5).to_numpy(float))
            out[lg] = dict(zip(v["team"], (lv - lv.mean()).round(4)))
            log.info("%s 身价：%d 队有数据（估值截至 %s%s）", lg, len(v), du.date(),
                     "，数据已停更、沿用最后一批估值" if vinfo["carried"] else "")
        return out

    def _ensure_team_prior(self, league: str, team: str) -> None:
        m = self.models[league]
        if m.has_team(team) or team in m.prior_means:
            return
        origin = "from_below"
        if league == "F2" and self.history is not None:
            prev_season = self.season_of(m.ref_date.to_pydatetime()) - 1
            prev = self.history[(self.history["league"] == "F1") & (self.history["season"] == prev_season)]
            if team in set(prev["home"]) | set(prev["away"]):
                origin = "from_above"
        generic = self.priors.get((league, origin), (0.0, 0.0))
        if isinstance(m, SplitModel):
            m.set_prior(team, generic, (self.value_rel.get(league) or {}).get(team))
        else:
            m.prior_means[team] = generic
        log.info("%s: no data for %s, using %s prior %s", league, team, origin, m.prior_means[team])

    # ---------- 信息修正 ----------
    def _ai_adjust(self, info: MatchInfo, side: str, cutoff: datetime | None, use_ai: bool) -> dict | None:
        """比赛级 AI 研判 → 该队软修正。market_side=False（默认）时它在截止点前后都计入、互相抵消，
        即只影响模型一侧；True 时视为"市场还没消化的信息"，叠加到市场锚点上。"""
        ac = self.cfg["model"].get("ai_assess") or {}
        if not use_ai or not ac.get("enabled", True) or not info.assessment:
            return None
        if cutoff is not None and ac.get("market_side", False):
            return None
        return assessment_adjust(info.assessment, side, weight=float(ac.get("weight", 0.5)),
                                 cap=float(ac.get("cap", 0.04)))

    def _team_adjust(self, info: MatchInfo, side: str, cutoff: datetime | None, use_ai: bool = True,
                     use_news: bool = True) -> tuple:
        """用截至 cutoff 已知的信息计算一队的攻防修正；cutoff=None 表示使用全部信息。

        发布时间未知的新闻视为"早已公开"；API 伤停视为市场已知；首发只在抓取时间早于 cutoff 时计入。
        """
        team = info.home if side == "home" else info.away
        squad = info.home_squad if side == "home" else info.away_squad
        mc = self.cfg["model"]
        facts = [f for f in info.facts if use_news and f.team == team and
                 (cutoff is None or f.published is None or f.published <= cutoff)]
        states = aggregate(facts, match_date=info.kickoff, half_life_hours=mc["news"]["half_life_hours"],
                           per_fact_cap=mc["soft_factors"]["per_fact_cap"], total_cap=mc["soft_factors"]["total_cap"],
                           ai_pi_weight=mc["news"].get("ai_pi_weight", 0.5))
        state = states.get(team, TeamNewsState(team))
        ai = self._ai_adjust(info, side, cutoff, use_ai and use_news)  # AI 研判读的也是新闻
        if ai is not None:
            # AI 研判取代规则版的软因素与天气（避免同一条新闻算两次），轮换取两者中更强的
            state.soft_log_att, state.soft_log_def, state.weather_log = ai["soft_att"], ai["soft_def"], 0.0
            state.rotation_mult = min(state.rotation_mult, ai["rotation_mult"])
        api = info.api_availability.get(team, {})
        lineup = info.lineups.get(team)
        if lineup and cutoff is not None:
            fetched = _utc(lineup.get("fetched_at"))
            if fetched is None or fetched > cutoff:
                lineup = None

        if squad is not None and not squad.empty:
            names = dict(zip(squad["player_id"], squad["name"]))
            avail = {pid: v["pi"] for pid, v in api.items()}
            source = {pid: v.get("source", "api") for pid, v in api.items()}
            reasons = {names.get(pid, str(pid)): v.get("reason") or v.get("status") for pid, v in api.items()}
            for key, item in state.availability.items():
                # 按名字对当前名单重新匹配（名单每次扫描都会更新；抽取时存下的 id 可能过时）
                pid = match_player(item["player"], names) if item.get("player") else item.get("player_id")
                if pid is None:
                    continue
                official = item["fact"].get("is_official")
                # 新闻比"上一场不在大名单"的推断更具体，直接覆盖；规则推断的停赛只让官方消息覆盖
                if official or pid not in avail or source.get(pid) == "absence":
                    avail[pid] = item["pi"]
                else:
                    avail[pid] = min(avail[pid], item["pi"])
                reasons[names.get(pid, str(pid))] = "新闻：" + (item["fact"].get("summary_zh") or item["status"])
            sl = state.squad_list
            if sl and self._before_previous_match(info, team, _utc(sl.get("published"))):
                sl["applied"] = "dropped"  # 发布于本队上一场（任何赛事）之前：那是上一场的名单（例如周四欧战）
                sl = None
            if sl:
                self._apply_squad_list(info, team, sl, names, avail, reasons)
            lcfg = self.lineup_cfgs.get(info.league, self.lineup_cfg)
            xi = self._xi_inputs(info, team)

            def adjust(lu):
                if xi is not None:  # 法甲：首发身价（Transfermarkt）相对常规首发
                    r = xi_adjustment(xi[0], xi[1], avail, (lu or {}).get("starting"), state.rotation_mult, **xi[2])
                    n_unk = int(r.get("unknown_starters") or 0)
                    label = {"official": "官方首发", "official_partial": f"官方首发，{n_unk} 人本赛季未出场过、修正已缩小",
                             "expected": "预计首发"}.get(r["source"], r["source"])
                    note = {"player": f"首发身价（{label}，相对常规首发）：中前场 {r['dev_att']:+.2f}、后场 {r['dev_def']:+.2f}"
                                      + (f"；{n_unk} 名首发本赛季未出场过，按中性处理"
                                         if n_unk and r["source"] == "official" else ""), "pi": None}
                    miss = [{"player": c["out"], "pi": c["pi"], **({"replacement": c["in"]} if c.get("in") else {})}
                            for c in r["changes"]]
                    return r["d_att"], r["d_def"], [note] + miss, {"source": r["source"], "unknown_starters": n_unk}
                res = team_strength_adjustment(squad, avail, lu, state.rotation_mult, lcfg)
                src = "official" if (lu or {}).get("starting") else "expected"
                return res.delta_att, res.delta_def, res.missing, {"source": src, "unknown_starters": 0}

            d_att, d_def, missing, meta = adjust(lineup)
            prob = state.probable_lineup
            pub = _utc((prob or {}).get("fact", {}).get("published")) if prob else None
            if prob and self._before_previous_match(info, team, pub):
                prob = None  # 发布于本队上一场之前：那是上一轮的首发预测
            if not lineup and prob and prob.get("starting"):
                # 媒体的首发预测：与"按出场概率"的结果加权（官方名单 0.9，其余最多 0.6）
                c = 0.9 if prob.get("official") else min(0.6, float(prob.get("weight", 0.5)))
                p_att, p_def, _, _ = adjust({"starting": prob["starting"], "bench": []})
                d_att = c * p_att + (1 - c) * d_att
                d_def = c * p_def + (1 - c) * d_def
                meta = {**meta, "source": "media"}
                missing = missing + [{"player": f"媒体首发预测（权重 {c:.2f}）：" + "、".join(
                    (prob.get("fact") or {}).get("lineup_names") or [])[:120], "pi": None}]
            for m in missing:
                if reasons.get(m.get("player")):
                    m["reason"] = reasons[m["player"]]
        else:
            # 没有球员数据时的粗略处理：每名缺阵/存疑球员按固定小幅度扣减
            per = mc["news"]["fallback_log_per_missing"]
            cap = mc["news"]["fallback_cap"]
            loss = sum((1 - item["pi"]) * item["fact"].get("weight", 0.5) for item in state.availability.values())
            loss += sum((1 - v["pi"]) for v in api.values()) * 0.5
            d_att = -min(cap, per * loss)
            d_def = -min(cap, per * 0.7 * loss)
            missing = [{"player": i.get("player"), "pi": i["pi"]} for i in state.availability.values()]
            meta = {"source": "none", "unknown_starters": 0}  # 没有球员数据：没有用到任何首发信息
        fat = mc.get("fatigue") or {}
        rest = info.rest_days.get(team)
        if rest is not None and rest < fat.get("threshold_days", 4):
            d_att += fat.get("log_att", -0.02)
            d_def += fat.get("log_def", -0.01)
            missing = missing + [{"player": f"休息仅 {rest:.1f} 天", "pi": None}]
        return d_att, d_def, state, missing, meta

    @staticmethod
    def _before_previous_match(info: MatchInfo, team: str, published: datetime | None) -> bool:
        """新闻（首发预测、大名单）发布于本队上一场比赛（任何赛事，info.rest_days）之前：那是上一场的。"""
        rest = info.rest_days.get(team)
        return bool(rest is not None and info.kickoff and published and
                    published < info.kickoff - timedelta(days=rest))

    SQUAD_LIST_MIN_RATE = 0.95  # 名单里的名字至少这么多对上了球员表，才把"不在名单"推断为缺阵
    SQUAD_LIST_MIN_LISTED = 18  # 且至少认出这么多人（一份完整的比赛日名单 18–20 人）

    def _apply_squad_list(self, info: MatchInfo, team: str, sl: dict, names: dict, avail: dict,
                          reasons: dict) -> None:
        """本场大名单（审计 P1-4）：名单里的人可以出场（正向，总是做）；"不在名单 = 缺阵"（负向）只在
        ① 名字匹配率 ≥ 0.95 且认出 ≥ 18 人，② 能确认它不是上一场（如周四欧战）的名单时才做——
        info.rest_days 来自全部赛事（ESPN）时已在调用方按"发布于上一场之前"丢弃；休息天数缺失或只来自联赛历史时，
        要求大模型标注 competition = league。匹配率 < 1 时，上一场首发过、却不在名单里的人出场概率取 max(缺阵值, 0.5)
        （没对上的名字可能就是他）。结果写回 sl["applied"]（negative / positive_only）与 sl["why"]。"""
        names_list = [n for n in sl.get("names") or [] if n]
        now_ids = [match_player(n, names) for n in names_list]
        listed = set(sl["ids"]) | {pid for pid in now_ids if pid is not None}
        rate = (sum(p is not None for p in now_ids) / len(names_list)) if names_list else float(
            sl.get("match_rate") or 1.0)
        sl["match_rate"] = round(min(rate, 1.0), 3)
        tag = "官方大名单" if sl["official"] else "媒体公布的大名单"
        for pid, nm in names.items():
            if pid in listed and avail.get(pid, 1.0) < 1.0:
                avail[pid] = 1.0
                reasons[nm] = f"在{tag}里"
        rest_all = info.rest_days.get(team) is not None and \
            ((info.extra or {}).get("rest_days_src") or {}).get(team, "all") == "all"
        why = []
        if rate < self.SQUAD_LIST_MIN_RATE:
            why.append(f"名字匹配率 {rate:.0%} < {self.SQUAD_LIST_MIN_RATE:.0%}")
        if len(listed) < self.SQUAD_LIST_MIN_LISTED:
            why.append(f"只认出 {len(listed)} 人 < {self.SQUAD_LIST_MIN_LISTED}")
        # 旧记录没有 competition 字段（None）：沿用旧行为；新抽取的事实明确标为 unknown 时才拦
        if not rest_all and sl.get("competition") not in (None, "league"):
            why.append("无法确认不是上一场（欧战/杯赛）的名单：没有全部赛事的休息天数、且未标注联赛")
        if why:
            sl["applied"], sl["why"] = "positive_only", "；".join(why)
            return
        sl["applied"] = "negative"
        out_pi = 0.0 if sl["official"] else 0.1
        prev = set(((info.extra or {}).get("prev_xi") or {}).get(team) or
                   (((info.extra or {}).get("xi") or {}).get(team) or {}).get("prev") or [])
        for pid, nm in names.items():
            if pid in listed:
                continue
            pi = max(out_pi, 0.5) if rate < 1.0 and pid in prev else out_pi
            if avail.get(pid, 1.0) > pi:
                avail[pid] = pi
                reasons[nm] = f"不在{tag}里" + ("（上一场首发、名单有名字没对上，按 0.5）" if pi > out_pi else "")

    def _xi_inputs(self, info: MatchInfo, team: str):
        """首发身价的输入（runner 从 ESPN 名单 + Transfermarkt 估值算好放在 info.extra['xi']）；不适用时返回 None。"""
        xcfg = self.cfg["model"].get("xi_value") or {}
        if not xcfg.get("enabled") or info.league not in (xcfg.get("leagues") or []):
            return None
        xi = ((info.extra or {}).get("xi") or {}).get(team)
        if not xi or not xi.get("players") or not xi.get("typ") or not xi.get("prev"):
            return None
        players = {int(p["id"]): {"ab": float(p["ab"]), "group": str(p["group"]), "name": str(p["name"])}
                   for p in xi["players"]}
        kw = {"k_att": float(xcfg.get("k_att", 0.096)), "k_def": float(xcfg.get("k_def", 0.05)),
              "cap": float(xcfg.get("cap", 0.08))}
        return xi, players, kw

    def info_adjust(self, info: MatchInfo, cutoff: datetime | None = None,
                    use_ai: bool = True, use_news: bool = True) -> tuple[float, float, dict]:
        ha, hd, hs, hmiss, hmeta = self._team_adjust(info, "home", cutoff, use_ai, use_news)
        aa, ad, as_, amiss, ameta = self._team_adjust(info, "away", cutoff, use_ai, use_news)
        _, _, soft = soft_adjust(1.0, 1.0, hs, as_, self.cfg["model"]["soft_factors"]["total_cap"])
        log_h = ha - ad + soft["home_log"]
        log_a = aa - hd + soft["away_log"]
        # source：这次阵容修正用的是哪种首发（official / official_partial / media / expected；none = 没有球员数据）
        # 首发状态（报告、last_scan.json 的 lineups、账本按它分组）：official / official_partial / media / expected / none
        fetched = [str(v.get("fetched_at")) for t, v in info.lineups.items()
                   if t in (info.home, info.away) and v.get("fetched_at") and (v.get("starting") or [])]
        lineup_status = {"home": hmeta.get("source"), "away": ameta.get("source"),
                         "fetched_at": max(fetched) if fetched else None}
        details = {"lineup": {"home": {"d_att": round(ha, 4), "d_def": round(hd, 4), "missing": hmiss, **hmeta},
                              "away": {"d_att": round(aa, 4), "d_def": round(ad, 4), "missing": amiss, **ameta}},
                   "lineup_status": lineup_status,
                   "soft": soft, "rotation": {"home": hs.rotation_mult, "away": as_.rotation_mult},
                   "rest_days": dict(info.rest_days),
                   "news_notes": {"home": hs.notes[:8], "away": as_.notes[:8]}}
        # applied：negative = 不在名单 → 缺阵；positive_only = 只把名单里的人恢复为可出场（why 写原因）；
        # dropped = 发布于本队上一场之前、整份不用
        details["squad_list"] = {k: ({"official": st.squad_list["official"], "published": st.squad_list["published"],
                                      "players": len(st.squad_list["ids"]),
                                      "match_rate": st.squad_list.get("match_rate"),
                                      "applied": st.squad_list.get("applied"),
                                      **({"why": st.squad_list["why"]} if st.squad_list.get("why") else {})}
                                     if st.squad_list else None)
                                 for k, st in (("home", hs), ("away", as_))}
        if use_ai and use_news and info.assessment:
            # stale = 本轮调用失败/超时，沿用的是最近一次研判（输入可能已变）
            details["ai"] = {"summary_zh": info.assessment.get("summary_zh"),
                             **({"stale": True, "assessed_at": info.assessment.get("assessed_at")}
                                if info.assessment.get("stale") else {}),
                             "home": {**info.assessment.get("home", {}), "soft_att": round(hs.soft_log_att, 4),
                                      "soft_def": round(hs.soft_log_def, 4)},
                             "away": {**info.assessment.get("away", {}), "soft_att": round(as_.soft_log_att, 4),
                                      "soft_def": round(as_.soft_log_def, 4)}}
        return log_h, log_a, details

    # ---------- 预测 ----------
    def predict(self, info: MatchInfo, use_info: bool = True, use_ai: bool = True, use_news: bool = True) -> Prediction:
        lg = info.league
        if lg not in self.models:
            raise KeyError(f"联赛 {lg} 尚未拟合")
        model = self.models[lg]
        for t in (info.home, info.away):
            self._ensure_team_prior(lg, t)
        mc = self.cfg["model"]
        lam_b, mu_b = model.expected_goals(info.home, info.away)
        details: dict = {}
        res = (info.extra or {}).get("residual")
        if res:
            # 修正层（近期状态、积分榜/战意、赛程密度、身价）：作为基线的一部分，在新闻/阵容修正之前
            details["residual"] = {"core": [round(lam_b, 3), round(mu_b, 3)], **res}
            lam_b, mu_b = lam_b * float(res["mult_home"]), mu_b * float(res["mult_away"])
        style = ((mc.get("style") or {}).get(lg)) if str(mc.get("core", "split")) == "split" else None
        if style:
            # 联赛风格校准（主场优势、强弱拉伸、总进球偏差），开发期拟合、检验期验证过的数值
            l2, m2 = apply_style(lam_b, mu_b, style)
            if (l2, m2) != (lam_b, mu_b):
                details["style"] = {"before": [round(lam_b, 3), round(mu_b, 3)], **style}
            lam_b, mu_b = l2, m2
        if use_info:
            lh, la, info_details = self.info_adjust(info, use_ai=use_ai, use_news=use_news)
            details.update(info_details)
        else:
            lh = la = 0.0
        lam_m, mu_m = lam_b * math.exp(lh), mu_b * math.exp(la)
        lam, mu = lam_m, mu_m
        rho = model.rho
        lam_k = mu_k = None
        ref_P = None
        mb = mc["market_blend"]
        mode = market_mode(self.cfg)
        if info.market and mb["enabled"]:
            mk = info.market
            try:
                t_line, p_over = mk.get("total_line"), mk.get("over_fair")
                if p_over is None and mk.get("over25") is not None:
                    t_line, p_over = 2.5, mk["over25"]
                lam_k, mu_k, rho_k = implied_params(mk["home"], mk["draw"], mk["away"], rho=model.rho,
                                                    max_goals=mc["max_goals"], total_line=t_line, p_over=p_over,
                                                    total_prior=lam_b + mu_b,  # 不含新闻修正，避免信息重复计入市场一侧
                                                    fit_rho=bool(mb.get("fit_rho", True)))
                if mode == "reference":
                    # 博彩赔率冻结为参考：概率完全由模型给出，这里只记下参考值，供分歧标注与赛后复盘
                    ref_P = score_matrix(lam_k, mu_k, rho_k, mc["max_goals"])
                    details["market"] = {"mode": "reference", "source": mk.get("source"),
                                         "snapshot": mk.get("snapshot"), "total_line": t_line,
                                         "total_source": mk.get("total_source"), "rho_market": round(rho_k, 4),
                                         "weight_model": 1.0, "fresh_log": [0.0, 0.0]}
                else:
                    snap = _utc(mk.get("snapshot"))
                    if use_info and snap is not None:
                        # 只把"赔率快照之后才出现的信息"叠加到市场一侧，避免重复计算
                        plh, pla, _ = self.info_adjust(info, cutoff=snap, use_ai=use_ai, use_news=use_news)
                        flh, fla = lh - plh, la - pla
                    else:
                        flh = fla = 0.0
                    hours = ((info.kickoff - datetime.now(timezone.utc)).total_seconds() / 3600
                             if info.kickoff is not None else None)
                    w = blend_weight(self.cfg, lg, hours)
                    lam, mu = blend_lambdas((lam_m, mu_m), (lam_k * math.exp(flh), mu_k * math.exp(fla)), w)
                    rho = w * model.rho + (1 - w) * rho_k
                    details["market"] = {"mode": "blend", "source": mk.get("source"), "snapshot": mk.get("snapshot"),
                                         "total_line": mk.get("total_line", 2.5 if mk.get("over25") is not None else None),
                                         "total_source": mk.get("total_source"),
                                         "rho_market": round(rho_k, 4),
                                         "weight_model": round(w, 3), "fresh_log": [round(flh, 4), round(fla, 4)]}
            except (ValueError, KeyError) as e:
                log.warning("market reference/blend skipped for %s-%s: %s", info.home, info.away, e)
        ph = pa = None
        if mc["red_card"]["enabled"] and lg in self.discipline and self.discipline[lg][0]:
            table, league_red, _ = self.discipline[lg]
            ph, pa = match_red_probs(info.home, info.away, table, league_red, info.referee_mult)
            league_p = 1 - math.exp(-league_red)
            P = red_card_mixture_matrix(lam, mu, rho, ph, pa, league_p, self.red_params, mc["max_goals"])
        else:
            P = score_matrix(lam, mu, rho, mc["max_goals"])
        if ref_P is not None:
            details["reference"] = reference_summary(P, ref_P, lam + mu, lam_k + mu_k, info.market,
                                                     mb.get("divergence") or {})
        return Prediction(lg, info.home, info.away, info.kickoff, lam_b, mu_b, lam_m, mu_m, lam, mu, rho, P,
                          lam_k, mu_k, ph, pa, details, ref_P)


def reference_summary(P: np.ndarray, ref_P: np.ndarray, goals_model: float, goals_ref: float, market: dict,
                      div_cfg: dict) -> dict:
    """模型 vs 博彩参考（不参与计算）：主要盘口的两边概率、差值与是否"差距过大"。

    胜平负和博彩自己报的大小球线直接用去水概率；其余（2.5 球、双方进球）由参考比分矩阵推出。
    """
    flag_pts = float(div_cfg.get("flag_pts", 0.08))
    flag_goals = float(div_cfg.get("goals", 0.4))
    pm, pr = MarketPricer(P), MarketPricer(ref_P)
    rows = [("主胜", pm.home_win, market.get("home", pr.home_win)),
            ("平局", pm.draw, market.get("draw", pr.draw)),
            ("客胜", pm.away_win, market.get("away", pr.away_win))]
    line, p_over = market.get("total_line"), market.get("over_fair")
    if p_over is None and market.get("over25") is not None:
        line, p_over = 2.5, market["over25"]
    if line is not None and p_over is not None:
        rows.append((f"大 {line:g}", pm.total_over_fair(line), p_over))
    if line != 2.5:
        rows.append(("大 2.5", pm.total_over(2.5), pr.total_over(2.5)))
    rows.append(("双方进球·是", pm.btts_yes, pr.btts_yes))
    items = []
    for name, a, b in rows:
        d = float(a) - float(b)
        items.append({"market": name, "model": round(float(a), 4), "ref": round(float(b), 4), "diff": round(d, 4),
                      "flag": abs(d) >= flag_pts})
    dg = goals_model - goals_ref
    out = {"source": market.get("source"), "snapshot": market.get("snapshot"), "items": items,
           "goals": {"model": round(goals_model, 3), "ref": round(goals_ref, 3), "diff": round(dg, 3),
                     "flag": abs(dg) >= flag_goals},
           "flag_pts": flag_pts, "flag_goals": flag_goals}
    out["max_abs_diff"] = round(max((abs(i["diff"]) for i in items), default=0.0), 4)
    out["flag"] = any(i["flag"] for i in items) or out["goals"]["flag"]
    return out


# ---------------- 对 Polymarket 份额定价 ----------------
def price_outcomes(pred: Prediction, pm_match, books: dict, risk: RiskConfig,
                   require_anchor: bool = False, flag_pts: float = 0.08) -> list[Candidate]:
    """给每个 Polymarket 份额定价（概率只来自模型）。

    有博彩参考时，同时算出参考概率 p_ref；|模型 − 参考| ≥ flag_pts 的份额标注"差距过大"（只标注，不拦截）。
    require_anchor=True：没有博彩参考的比赛只给概率、不出信号（旧的保守做法，默认关闭）。"""
    n = pred.matrix.shape[0]
    P = pred.matrix
    ref = pred.ref_matrix
    no_anchor = require_anchor and pred.lam_market is None
    cands = []
    for o in pm_match.outcomes:
        if not o.accepting_orders:
            continue
        mask = win_mask(n, o.kind, **o.selection)
        p_model = float(P[mask].sum())
        book = books.get(o.token_id) or {}
        c = Candidate(
            match_key=pred.match_key, label=o.label_zh, token_id=o.token_id, mask=mask, p_model=p_model,
            best_bid=book.get("best_bid", o.gamma_best_bid), best_ask=book.get("best_ask", o.gamma_best_ask),
            tick=book.get("tick_size") or o.tick, min_size=book.get("min_order_size") or o.min_size,
            fee_rate=o.fee_rate, fee_exponent=o.fee_exponent, asks=book.get("asks") or [],
            kind=o.kind, selection=dict(o.selection),
        )
        if ref is not None and ref.shape == P.shape:
            c.p_ref = float(ref[mask].sum())
            c.flag = abs(p_model - c.p_ref) >= flag_pts
            c.ref_status = "ok"
        c = evaluate_candidate(c, risk)
        if no_anchor and c.accepted:
            c.accepted = False
            c.reason = "无博彩公司赔率锚点（只给概率，不下注）"
        cands.append(c)
    held = apply_risk_policy(cands, risk, pred.league)
    # 影子的假想金额按"没有策略开关时"的同场组合定（在推荐组定额改动这些对象之前拍快照）
    held_ids = {id(c) for c in held}
    passing = [c for c in cands if c.accepted or id(c) in held_ids] if held else []
    counterfactual = [replace(c, accepted=True) for c in passing]
    cands = size_match_bets(P, cands, risk)
    if flag_policy_for(risk.flag_policy, pred.league) == "half":
        for c in cands:  # flag_policy=half：差距过大的份额半注（博彩参考影响了注码）
            if c.accepted and c.stake > 0 and c.flag:
                c.stake, c.shares = c.stake / 2, c.shares / 2
                c.reason = "通过（与博彩参考差距过大，flag_policy=half 半注）"
                if c.shares < c.min_size:
                    c.accepted = False
                    c.reason = f"flag_policy=half 半注后低于最小下单量（{c.shares:.1f} 份 < {c.min_size:g}）"
                    c.stake = c.shares = 0.0
    if held:
        size_shadows(P, passing, counterfactual, held, risk)
    return cands


HOLD_WHITELIST = "盘口不在白名单"


def apply_risk_policy(cands: list[Candidate], risk: RiskConfig, league: str | None) -> list[Candidate]:
    """策略开关（默认都不生效）：已通过模型筛选的份额若不在白名单、优势超过 max_edge、或按 flag_policy=skip 要跳过，
    改为不推荐（accepted=False，reason 写明原因）。返回被拦下的份额（之后单独定额，作为影子记账）。"""
    held = []
    skip_flag = flag_policy_for(risk.flag_policy, league) == "skip"
    for c in cands:
        if not c.accepted:
            continue
        why = None
        if not market_allowed(c.kind, c.selection, risk.markets_allow):
            why = HOLD_WHITELIST
        elif risk.max_edge is not None and math.isfinite(c.edge) and c.edge > risk.max_edge:
            why = f"优势 {c.edge:+.3f} 超过上限 {risk.max_edge:.2f}（好得不像真的，不下）"
        elif skip_flag and c.flag:
            why = "与博彩参考差距过大，按 flag_policy=skip 不下（受博彩参考影响）"
        if why:
            c.accepted, c.reason = False, why
            held.append(c)
    return held


def size_shadows(P: np.ndarray, passing: list[Candidate], counterfactual: list[Candidate], held: list[Candidate],
                 risk: RiskConfig) -> None:
    """影子的假想金额 = 没有策略开关时（默认配置）这场比赛的组合凯利与各项上限给它的金额（不计单日上限）：
    影子组因此正好是"默认配置在这些盘口会下的注"。分不到金额或低于最小下单量的不算影子。
    推荐组则按白名单后的组合定额（不让不下的注挤占凯利份额）。影子自身的 accepted / stake 保持 False / 0。
    passing：通过模型筛选的全部份额（推荐 + 被拦下）；counterfactual：它们在定额前的副本。"""
    size_match_bets(P, counterfactual, risk)
    held_ids = {id(c) for c in held}
    for c, t in zip(passing, counterfactual):
        if id(c) in held_ids:
            c.shadow = bool(t.accepted and t.stake > 0)
            c.shadow_stake = float(t.stake) if c.shadow else 0.0


SQUAD_VALUE_STALE_DAYS = 240


def freshness(engine: "Engine", espn_events: dict | None = None, reference: dict | None = None,
              now: datetime | None = None) -> dict:
    """数据新鲜度（审计 P1-3 第 3 步）：各数据源截至何时、有没有缺口。越界的项写进 alerts（报告顶部列出）。

    history：本赛季最后一场有比分的日期、ESPN 上已完赛但历史里没有的场数（近 30 天）、只有比分没有射门等统计的场数；
    residual：修正层训练截至、已用天数、核心指纹是否一致；squad_value：身价数据截至、天数、是否沿用、缺身价的球队；
    reference：博彩参考快照；news：近 7 天读过的文章从发布到读取的中位延迟（未读积压由 WP-11 补）。"""
    cfg = engine.cfg
    now = now or datetime.now(timezone.utc)
    out: dict = {"history": {}, "residual": None, "squad_value": None, "reference": None, "news": None, "alerts": []}
    alerts = out["alerts"]
    h = engine.history if engine.history is not None else pd.DataFrame()
    season = football_data.current_season()
    for lg in cfg["leagues"]:
        cur = h[(h["league"] == lg) & (h["season"] == season)] if len(h) else pd.DataFrame(columns=["date", "hg"])
        played = cur[cur["hg"].notna()] if len(cur) else cur
        stats = [c for c in ("hs", "hst", "hc") if c in played]
        score_only = int(played[stats].isna().all(axis=1).sum()) if stats and len(played) else 0
        missing = None
        ev = (espn_events or {}).get(lg)
        if ev is not None and len(ev):
            done = ev[ev["completed"].astype(bool) & ev["home"].notna() & ev["away"].notna()
                      & (ev["kickoff"] >= pd.Timestamp(now) - pd.Timedelta(days=30)) & (ev["kickoff"] <= pd.Timestamp(now))]
            have = {(r.home, r.away, pd.Timestamp(r.date).date()) for r in played.itertuples()} if len(played) else set()
            day = done["kickoff"].dt.tz_convert("Europe/Paris").dt.date
            missing = int(sum(not any((hm, aw, d + timedelta(days=k)) in have for k in (-1, 0, 1))
                              for hm, aw, d in zip(done["home"], done["away"], day)))
        out["history"][lg] = {"last_result": str(pd.Timestamp(played["date"].max()).date()) if len(played) else None,
                              "missing_completed": missing, "score_only_matches": score_only,
                              "espn_merged": engine.espn_merged.get(lg),
                              "espn_stats_filled": (getattr(engine, "espn_stats_filled", None) or {}).get(lg)}
        if missing:
            alerts.append(f"{lg} 历史数据缺 {missing} 场 ESPN 上已完赛的比赛（评级少用了这些比分）")
    rc = cfg["model"].get("residual") or {}
    if rc.get("enabled") and str(cfg["model"].get("core", "split")) == "split":
        try:
            from .model.residual import TRAINER_VERSION, ResidualModel, core_fingerprint, model_path

            path = model_path(cfg)
            m = ResidualModel.load(path) if path.exists() else None
            if m is None:
                out["residual"] = {"missing": True}
                alerts.append("修正层模型不存在（运行 train）")
            else:
                age, lim = round(m.age_days(), 1), float(rc.get("max_age_days", 14))
                ok = m.meta.get("core") == core_fingerprint(cfg)
                trainer_ok = m.meta.get("trainer") == TRAINER_VERSION
                out["residual"] = {"trained_until": m.trained_until, "trained_at": m.trained_at, "age_days": age,
                                   "max_age_days": lim, "fingerprint_ok": ok, "trainer_ok": trainer_ok,
                                   "n_iter": m.meta.get("n_iter")}
                if age > lim:
                    alerts.append(f"修正层已 {age:.0f} 天未重训（上限 {lim:g} 天，本次不使用）")
                if not ok:
                    alerts.append("修正层训练时的统计核心配置与现在不同（建议运行 train）")
                if not trainer_ok:
                    alerts.append("修正层是旧的训练方法（早停、随机验证集）训练的：运行 train 重训（确定性训练）")
        except Exception as e:  # noqa: BLE001
            out["residual"] = {"error": str(e)[:200]}
    vi = engine.value_info or {}
    if vi:
        out["squad_value"] = dict(vi)
        if vi.get("age_days", 0) > SQUAD_VALUE_STALE_DAYS:
            alerts.append(f"球队身价数据已 {vi['age_days']} 天没有更新（截至 {vi.get('data_until')}）"
                          + ("，正在沿用最后一批估值" if vi.get("carried_forward") else ""))
        for lg, teams in (vi.get("teams_missing") or {}).items():
            if teams:
                alerts.append(f"{lg} 无身价先验的球队：{'、'.join(teams)}（退回通用升班马先验）")
    # football-data.co.uk 当季 CSV：这一轮有没有下载、最近一次成功/失败（审计 P3-5：网站不可达时节流并在这里报告）
    st = engine.csv_state()
    out["csv"] = {**(engine.csv_refresh or {}), "last_ok": st.get("last_ok"), "last_attempt": st.get("last_attempt"),
                  "last_error": st.get("last_error"), "consecutive_failures": st.get("consecutive_failures")}
    ok_at, try_at = _utc(st.get("last_ok")), _utc(st.get("last_attempt"))
    if st.get("last_error") and try_at and (not ok_at or try_at > ok_at):
        alerts.append(f"football-data.co.uk 当季 CSV 下载失败（{str(st['last_error'])[:120]}）：用本地 CSV"
                      + (f"（上次成功 {ok_at.date().isoformat()}）" if ok_at else ""))
    if reference:
        out["reference"] = {k: reference.get(k) for k in ("status", "snapshot_age_min", "remaining_credits")}
    try:
        since = (now - timedelta(days=7)).isoformat()
        rows = engine.store.conn.execute("SELECT published, fetched_at FROM articles WHERE processed=1 AND "
                                         "fetched_at >= ? AND published IS NOT NULL", (since,)).fetchall()
        lags = [(_utc(f) - _utc(p)).total_seconds() / 3600 for p, f in rows if _utc(p) and _utc(f)]
        out["news"] = {"articles_7d": len(lags), "read_lag_h_median": round(float(np.median(lags)), 1) if lags else None,
                       "unread_backlog": None, "unread_next24h": None}
        try:  # 未读积压：最近一轮 run_news（watch）写的 data/last_news.json
            ln = json.loads((engine.data_dir / "last_news.json").read_text(encoding="utf-8"))
            out["news"].update(unread_backlog=ln.get("unread_backlog"), unread_next24h=ln.get("unread_next24h"),
                               feeds_failed=ln.get("feeds_failed"), feeds_timeout=ln.get("feeds_timeout"),
                               backlog_at=ln.get("at"))
        except (OSError, ValueError):
            pass
    except Exception as e:  # noqa: BLE001
        out["news"] = {"error": str(e)[:200]}
    return out


def risk_from_cfg(cfg: dict) -> RiskConfig:
    """config risk → RiskConfig。数值项转 float；三个策略开关（markets_allow、max_edge、flag_policy）单独解析，
    默认（null / null / "none"）都不生效。"""
    from .betting.staking import parse_flag_policy, parse_markets_allow

    rk = dict(cfg["risk"])
    allow, max_edge, policy = rk.pop("markets_allow", None), rk.pop("max_edge", None), rk.pop("flag_policy", "none")
    known = set(RiskConfig.__dataclass_fields__)
    out = RiskConfig(**{k: float(v) for k, v in rk.items() if k in known})
    out.markets_allow = parse_markets_allow(allow)
    out.max_edge = None if max_edge is None else float(max_edge)
    out.flag_policy = parse_flag_policy(policy)
    return out


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]


def facts_from_payloads(payloads: list[dict]) -> list[Fact]:
    out = []
    for d in payloads:
        try:
            out.append(Fact(
                team=d["team"], player=d.get("player"), player_id=d.get("player_id"), fact_type=d["fact_type"],
                status=d["status"], rotation_level=d.get("rotation_level", "none"),
                direction=d.get("direction", "neutral"), expected_return=d.get("expected_return"),
                affects_next_match=d.get("affects_next_match", True), is_official=d.get("is_official", False),
                is_rumor=d.get("is_rumor", False), confidence=float(d.get("confidence", 0.5)),
                evidence=d.get("evidence", ""), summary_zh=d.get("summary_zh", ""), url=d.get("url", ""),
                source=d.get("source", ""), published=_utc(d.get("published")), reliability=d.get("reliability", 0.5),
                effective_from=d.get("effective_from"), suspension_matches=d.get("suspension_matches"),
                play_probability=d.get("play_probability"), player_role=d.get("player_role") or "unknown",
                absence_matches=d.get("absence_matches"), impact=d.get("impact") or "medium",
                lineup_ids=d.get("lineup_ids"), lineup_names=d.get("lineup_names"), formation=d.get("formation"),
                competition=d.get("competition"),
            ))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def save_upcoming(path: Path, matches: list, incomplete: set | frozenset = frozenset()) -> None:
    """incomplete：这次没读全的联赛（赛事列表取不到，或有比赛读失败）。它们沿用上次存下的比赛，再并上这次读到的：
    以前 Gamma 断一次就把整个文件写成空的，开球前那一轮和盯首发都不会触发。"""
    rows = [{"league": m.league, "home": m.home, "away": m.away,
             "kickoff": m.kickoff.isoformat() if m.kickoff else None} for m in matches]
    if incomplete:
        new = {(r["league"], r["home"], r["away"]) for r in rows}
        rows += [r for r in load_upcoming(path) if r.get("league") in incomplete
                 and (r.get("league"), r.get("home"), r.get("away")) not in new]
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def load_upcoming(path: Path) -> list[dict]:
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    now = datetime.now(timezone.utc)
    return [r for r in rows if (_utc(r.get("kickoff")) or now) >= now - timedelta(hours=3)]
