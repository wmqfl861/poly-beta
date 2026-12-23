"""配置：config.yaml 覆盖默认值；API key 一律走环境变量（.env）。"""
from __future__ import annotations

import copy
import logging
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import yaml

log = logging.getLogger(__name__)

DEFAULTS: dict = {
    "bankroll_usd": 1000.0,
    "leagues": ["BL1", "BL2"],
    "season": "auto",                     # 当前赛季起始年（2026 = 2026/27）；auto = 按日期算，7 月 1 日起是新赛季
    "history_seasons": "auto",            # auto = 当前赛季和之前四个赛季
    "data_dir": "data",
    "report_dir": "reports",
    # F17：历史数据（football-data.co.uk，一周更新两次左右）比 OpenLigaDB 少了已踢完的比赛时，运行状态里总会提示；
    # patch_missing_results=true 时再用 OpenLigaDB 的比分把缺的比赛补进模型（射门等为空）。会改变模型输入，D9 没答复，默认关
    "data": {"patch_missing_results": False},
    "model": {
        "half_life_days": 180.0,
        "kappa": 3.0,
        "xg_weight": 0.6,                 # 有 xG 时拟合目标 = 0.6·xG + 0.4·进球
        "use_understat": True,            # 德甲 xG 与球员数据
        "shots_proxy": True,              # 无 xG 时用射门代理（若 CSV 有射门列）
        "shots_proxy_coefs": [0.25, 0.05],
        # 2022/23–2023/24 两季滚动回测选出（scripts/tune.py）。以前只写在 config.yaml 里：忘了放配置时会悄悄换成另一套模型
        "per_league": {"BL1": {"half_life_days": 120, "kappa": 0.3, "xg_weight": 0.6},
                       "BL2": {"half_life_days": 180, "kappa": 1.0, "xg_weight": 0.6}},
        "kind": "glm",                    # glm：特征进球回归（DC 作为特征）；dc：只用 DC
        "glm_alpha": 0.1,
        "glm_first_season": 2005,         # 特征模型用的历史从哪个赛季开始
    },
    "market_prior": {"enabled": True, "w_model": 1.0, "priced_in_hours": 2.0, "gap_flag": 0.08,  # 用户 12-08：赔率只作参考
                     # 取不到 The Odds API 赔率的比赛，用 football-data.co.uk fixtures.csv 的市场平均赔率作参考（ref_book=fdcouk_avg）
                     "fallback_fixtures_csv": False},
    "adjustments": {
        "cap_total": 0.30,
        # k 由德甲 2012/13–2025/26 首发名单回测校准（常规首发缺阵，相对现用模型）：每单位「位置份额×首发率」
        # 进攻 −0.24±0.10、防守 +0.33±0.11；管线里默认替补系数 0.6（剩 0.4），所以 k_att≈0.6、k_def≈0.85
        "availability": {"k_att": 0.6, "k_def": 0.85, "cap": 0.25, "default_start_rate": 0.6},
        "red_card": {"enabled": True, "remaining_frac": 0.35, "down": 0.65, "up": 1.30},
        # 欧战赛程从 OpenLigaDB 取（F12；以前用 The Odds API /events，欧战一踢完就没了）：赛事代码（{season} = 赛季起始年）、
        # 缓存几小时（data/cache/euro_<赛季>.json）。OpenLigaDB 取不到时才退回 The Odds API /events（不耗额度）
        "rest": {"threshold_days": 3.5, "pct": 0.015, "euro_shortcuts": ["ucl", "uel{season}", "uecl{season}"],
                 "euro_cache_hours": 6.0},
        "form": {"shrink": 0.0, "n": 6, "cap": 0.05},
        "news": {"enabled": True, "rotation_max": 0.05, "review_certainty": 0.6, "lookback_hours": 72,
                 "google_news": True, "max_articles_per_team": 12,
                 "team_feeds": True,     # kicker 36 队专属 feed + 地方报纸球队栏目
                 "ligainsider": True,    # 德甲：LigaInsider 缺阵名单、带伤首发、本季首发占比
                 # F7（方案定的默认值）：新闻要明确写 available / probable_starter、把握度 ≥ 0.7，才清掉 LigaInsider、手工等
                 # 其他来源的缺阵；0 = 以前的做法（任何「可出场」都清，包括从 return 推出来的、把握度 0.3 的）
                 "clear_min_certainty": 0.7},
    },
    "edge": {"min_ev": 0.04, "z_min": 2.0, "w_model": 1.0, "min_price": 0.05, "max_price": 0.95, "max_mid_spread": 0.06,
             "q_min": 0.35, "q_max": 0.65,   # 只买模型概率在 35%–65% 的结果（用户 12-08 决定）
             # F23 第 2 行（D10 没答复，保持现状）：all = 任何 flag 都拦正式建议；review_only = 只有「需复核：…」开头的才拦
             "flags_block": "all"},
    "staking": {"kelly_fraction": 0.25, "max_single": 0.02, "max_match": 0.05, "max_day": 0.15, "min_stake_usd": 5.0},
    # O1 影子账本（data/paper/shadow.csv，不产生建议）：同一条规则只换概率来源。可选 base（不带调整层的特征模型）、
    # ref（参考赔率推算的概率）；默认 [] = 关闭（方案建议打开 base 和 ref）
    "paper": {"shadow_variants": []},
    # 模拟账户（blpoly/sim.py，只记账不下单）：用户 12-13 决定用 5000 元起步
    "sim": {"enabled": False, "bankroll": 5000.0, "fx": 6.75, "currency": "元", "kelly_fraction": 0.25,
            "max_single": 0.02, "max_match": 0.05, "max_day": 0.15, "min_ev": 0.08, "q_min": 0.35, "q_max": 0.65,
            "window_min_h": 0.25, "window_max_h": 34.0, "min_stake": 20.0,
            # F21（D5 没答复，全部保持现状）：单日上限的「日」beijing_date / kickoff_date（开球的柏林日期）/ rolling_24h；
            # 同一盘口反面已有未结算注时不下；最小成交份数（建议 5）；按成交均价重算凯利
            "day_cap_basis": "beijing_date", "skip_opposite_side": False, "min_shares": 0.0, "kelly_on_fill": False},
    # 报告里另列「试验性：单场总进球」（只展示，不进纸面记录和模拟账户）：用户 12-18 要求，config.yaml 打开
    # best_per_category：报告里另列「推荐：每场每类只取一个」（胜平负 / 让球 / 进球类各取 EV 最高的一个）：用户 12-19 要求
    "experimental": {"show_totals": False, "best_per_category": False},
    "llm": {"provider": "zhipu", "model": None, "base_url": None, "min_interval": 1.5, "workers": 2, "articles_per_call": 6,
            "budget_sec": 1000,     # 读新闻的总时限（秒），从抓各队 feed 开始算；也可用 --news-budget 覆盖（F9）
            "batch_min_sec": 30},   # 剩余时间少于这么多秒就不再开始新的一批
    "polymarket": {"horizon_days": 8, "extra_tag_ids": {"BL1": [], "BL2": []}, "dry_run": True,
                   "requote_after_sec": 60},   # 第一次取的订单簿旧于这么多秒（通常是读新闻用了这么久），定价前重取一次（F3）
    "api_football": {"enabled": True, "daily_budget": 95},
    # F2：OpenLigaDB 找不到赛果（延期 / 取消 / 腰斩）、开球已过 36 小时、Polymarket 已结算时，是否按 Polymarket 的结果结算
    # （含 50-50：每份兑 0.5）。用户 12-14 同意（D4）；false = 保持未结算。
    # 不管开不开，每次结算都会查 Polymarket 的结算结果写进 pm_payout，和 OpenLigaDB 的结果核对
    "settle": {"pm_fallback": True},
    "odds_api": {"enabled": True,
                 "cache_minutes": 0,      # >0：每个联赛的返回缓存这么多分钟（data/cache/odds_<联赛>.json），没过期就不请求
                 "min_remaining": 0},     # >0：上次的剩余额度低于这个数就不再请求，把额度留给别的项目
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _ns(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in d.items()})
    return d


def model_params(cfg, league: str) -> dict:
    """某联赛的模型参数：全局 model 段，被 model.per_league.<联赛> 覆盖。"""
    p = {"half_life_days": cfg.model.half_life_days, "kappa": cfg.model.kappa, "xg_weight": cfg.model.xg_weight}
    per = getattr(cfg.model, "per_league", None)
    over = getattr(per, league, None) if per is not None else None
    if over is not None:
        p.update({k: v for k, v in vars(over).items() if k in p})
    return p


def season_start_year(today=None) -> int:
    d = today or date.today()
    return d.year if d.month >= 7 else d.year - 1


def resolve_seasons(cfg: dict, today=None) -> dict:
    if cfg.get("season") in (None, "auto"):
        cfg["season"] = season_start_year(today)
    if cfg.get("history_seasons") in (None, "auto"):
        cfg["history_seasons"] = list(range(cfg["season"] - 4, cfg["season"] + 1))
    return cfg


def load_config(path: str | Path | None = None, as_dict: bool = False):
    over = {}
    if path and Path(path).exists():
        over = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    elif path:
        log.warning("找不到配置文件 %s，这次全部用程序内置的默认值", path)
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    cfg = resolve_seasons(_merge(DEFAULTS, over))
    return cfg if as_dict else _ns(cfg)
