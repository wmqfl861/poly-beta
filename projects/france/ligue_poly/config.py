"""配置：默认值 + config.yaml（深度合并）。"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "data_dir": "./data",
    "leagues": ["F1", "F2"],
    "history_seasons": 15,  # 修正层训练需要 ≥10 个赛季（2012-13 起）
    "timezone_display": "Asia/Shanghai",
    # 报告顶部的提醒（空 = 不显示）。数字来自 evaluate --full --offline（2026-12-14 数据快照，见 README「现状」），
    # 检验期 2022-23 起、只用 Pinnacle 入场价；数据更新后会小幅变化
    "report_note": "规则：只下模型概率 35%–65% 的注，决策只用我方模型概率（博彩赔率只作参考、⚠ 只是提醒）。完整链路回测"
                   "（检验期 2022-23 起，Pinnacle 入场价）：1,705 注，命中 44.9%、市场隐含 43.2%、模型自估 51.1%；"
                   "ROI +0.4%（95% 区间 −5.3% ~ +6.3%），按实测成本 −2.1%；扣成本后 CLV −2.9%。大小 2.5 最好（命中比市场隐含"
                   "高 4.4 个百分点），区间仍含亏损。检验期参与过参数取舍、数字偏乐观：没有证实的优势，以前向账本（ledger）的"
                   " clv_eff 为准，主口径 ≥ 150 注且区间下限 > 0 之前不要实盘。",
    "model": {
        "xi": 0.003,
        "ridge": 1.5,
        "omega": 0.5,
        "sot_proxy_weight": 0.7,
        # 2026-12 用真实数据（2024-08 起逐周前推回测）调出的分联赛参数
        "per_league": {"F1": {"xi": 0.003, "ridge": 1.0, "sot_proxy_weight": 0.7},
                       "F2": {"xi": 0.005, "ridge": 2.5, "sot_proxy_weight": 0.8}},
        "window_days": 1100,
        "max_goals": 10,
        # 统计核心：split（v2，默认）= 强弱/总进球分开估计 + 身价先验；single = 旧版单一 Dixon-Coles（用上面的 xi/ridge）
        # 2026-12 逐周前推（2013-26，检验期 2022-23 起）选出；value_beta 只对有身价数据的联赛生效（目前法甲）
        "core": "split",
        "split": {
            # 权重里的 xg 只有 2026-27 起才有数据；没有 xG 的比赛按其余项重新归一化（≈ 回测选出的无 xG 权重）
            # 2026-12-08 分联赛调参（开发期 2016–22 坐标搜索，只保留检验期 2022 起也变好的改动）：
            # 法甲强弱变化更快（ξ 0.006，半衰期约 115 天）、总进球更受身价影响（β 0.6）、进球权重更高；
            # 法乙记忆更长（ξ 0.003 / 0.002），各队进球倾向更趋同（总进球岭惩罚 8）
            "F1": {"sup": {"weights": {"goals": 0.5, "xg": 0.35, "sot": 0.15}, "xi": 0.006, "ridge": 10.0,
                           "value_beta": [0.3, 0.18]},
                   "tot": {"weights": {"goals": 0.15, "xg": 0.4, "sot": 0.21, "shots": 0.12, "corners": 0.12},
                           "xi": 0.004, "ridge": 10.0, "level_half_life": 180, "value_beta": [0.6, 0.36]}},
            "F2": {"sup": {"weights": {"goals": 0.31, "xg": 0.5, "sot": 0.19}, "xi": 0.003, "ridge": 2.5},
                   "tot": {"weights": {"goals": 0.05, "xg": 0.4, "sot": 0.2, "shots": 0.2, "corners": 0.15},
                           "xi": 0.002, "ridge": 8.0, "level_half_life": 180}},
        },
        # 联赛风格校准（统计核心 + 修正层之后）：s' = home_shift + sup_scale·s，T' = T·e^goal_bias。
        # 2026-12-08 开发期拟合、检验期验证：两个联赛的主场优势都被低估约 0.033；法乙进球水平被低估约 3%
        "style": {"F1": {"home_shift": 0.033}, "F2": {"home_shift": 0.034, "goal_bias": 0.031}},
        # 球队身价（Transfermarkt 公开数据集 dcaribou/transfermarkt-datasets，CC0，免 key）。只覆盖各国顶级联赛（法甲）
        "squad_value": {"enabled": True, "leagues": ["F1"], "max_age_days": 365, "min_players": 12,
                        "refresh_days": 7},
        # 历史 xG（worldfootballR_data 在 GitHub 上公开的 FBref/Opta 与 Understat 数据，.rds，免 key）：只给法乙补
        # （Opta 2017-18 ~ 2023-24）。法甲试过（Opta + Understat 2014-15 ~ 2024-25），在现有的进球/射门/射正/角球
        # 和修正层之上没有可测的增益（见 README），所以不补。本赛季的 xG 仍来自 football-data.co.uk。
        "xg_history": {"enabled": True, "leagues": ["F2"], "refresh_days": 30},
        # 首发身价（法甲）：本场首发（官方名单；公布前 = 上一场首发 + 伤停/停赛/新闻出场概率 + 同位置最强替补）
        # 相对"常规首发"（近 5 场首发最多的 11 人）的 Transfermarkt 身价差 → 攻防修正，取代 ESPN 球员价值的阵容修正。
        # 实力值 = ln(估值) − 0.15·(24 − 年龄)+ + 0.10·(年龄 − 29)+（法甲年轻球员身价含转会溢价）。
        # 系数：2016–2025 十个赛季拟合。审计 P0-5：拟合用的"预计首发"口径用了本场大名单（开球前约 1 小时才公布），
        # 留一赛季的增益（1X2 −0.0005、大小 −0.0007）区间都含 0；提前可知的"上一场首发"口径系数为 k_att 0.064 / k_def 0.002。
        # 用哪组等前向实验 E7（lab/e7_lineup_timing.py）决定；复现：python lab/xi_lookahead.py。
        # 法乙不用：数据集没有法乙首发，法乙球员只有约一半能对上估值。
        "xi_value": {"enabled": True, "leagues": ["F1"], "young": 0.15, "old": 0.10, "n_typ": 5,
                     "k_att": 0.096, "k_def": 0.050, "cap": 0.08},
        # 修正层：在统计核心之上用梯度提升树学乘法修正（近期状态、积分榜/战意、欧战杯赛赛程密度、身价）。
        # 需要 scikit-learn；训练：python -m ligue_poly train（约 3–4 分钟，update 会在模型过期时自动训练）
        "residual": {"enabled": True, "path": None, "max_age_days": 14, "train_start": "2013-08-01",
                     "required": True},     # 修正层没用上（没训练过、太旧、算失败）的轮次只有统计核心：照常定价，不出推荐
        "red_card": {"enabled": True, "k_own": 0.85, "k_opp": 1.45},
        # 阵容强度变化传导到 λ 的比例 κ。2026-12 用 ESPN 真实首发逐场回测（2025-09 起约 380 场/联赛）：
        # 首发"意外"公布后，法甲市场按 κ_攻 0.18±0.03、κ_防 0.34±0.06 移动；法乙 κ_攻 0.16±0.04、κ_防≈0。
        # 用比分似然估计方向一致但噪声大（法甲 0.16 / 0.64）。重新校准：python -m ligue_poly research-players
        "lineup": {"kappa_att": 0.2, "kappa_def": 0.4, "max_abs_log_adj": 0.25,
                   "per_league": {"F1": {"kappa_att": 0.2, "kappa_def": 0.4},
                                  "F2": {"kappa_att": 0.15, "kappa_def": 0.1}}},
        # ai_pi_weight：AI 量化的出场概率与固定映射表的加权（0 = 只用映射表）
        "news": {"fallback_log_per_missing": 0.015, "fallback_cap": 0.06, "half_life_hours": 36, "ai_pi_weight": 0.5},
        "soft_factors": {"per_fact_cap": 0.03, "total_cap": 0.08},
        "fatigue": {"threshold_days": 4, "log_att": -0.02, "log_def": -0.01},
        # 比赛级 AI 研判：只量化数据看不到的（轮换、战意、士气、教练、天气）。按置信度 × weight 收缩，单队封顶 cap。
        # market_side=False：只进模型一侧（默认，未经前向测试验证前不叠加到博彩锚点上）。
        # fallback_latest：本轮调用失败或超时的比赛沿用 cache_hours 内最近一次研判（标 stale），不在"有/无 AI"之间来回
        "ai_assess": {"enabled": True, "weight": 0.5, "cap": 0.04, "max_days": 4, "market_side": False,
                      "cache_hours": 12, "max_minutes": 6, "fallback_latest": True},
        # 博彩赔率（Pinnacle 等）怎么用：
        #   mode: reference（默认）—— 只获取、只作参考：概率完全由本模型计算，与博彩去水价差距过大时特别标注；
        #   mode: blend —— 旧做法：在 λ 对数尺度上与博彩去水价融合（weight_model 为模型权重，离开球越近越低）。
        # divergence.flag_pts：任一份额的模型概率与博彩参考相差 ≥ 该值（概率点）就标注；goals：两边预期总进球相差 ≥ 该值也标注。
        "market_blend": {"enabled": True, "mode": "reference",
                         "divergence": {"flag_pts": 0.10, "goals": 0.4},
                         "weight_model": 0.2, "weight_model_by_league": {"F1": 0.05, "F2": 0.3},
                         "full_weight_hours": 48, "devig": "power", "require_anchor_for_bets": False},
    },
    # 球员层数据（伤停推断、首发、球员价值、状态、休息天数）
    "player_data": {
        "source": "espn",  # espn：免费、免 key（默认）；api_football：免费版不开放当前赛季，需付费版
        "espn_base_url": "https://site.api.espn.com/apis/site/v2/sports/soccer",
        "recent_form_matches": 5,
        "absent_pi": None,  # 主力上一场不在大名单 → 本场出场概率；None = 用本赛季数据自动估计
        "absent2_pi": None,  # 连续两场不在大名单
        "yellow_threshold": 5,  # LFP 自 2025-26 起每累计 5 张黄牌停赛 1 场
        "max_summaries_per_run": 500,
        # CSV（football-data.co.uk）还没更新时，用 ESPN 赛后 summary 给"只有比分"的比赛补射门、射正、角球（xG 没有）。
        # 审计 E9 决定默认值（见 CHANGELOG_AUDIT.md 第 4 批）
        "fill_stats_from_espn": False,
    },
    "api_football": {
        "enabled": False,
        "key": "",
        "base_url": "https://v3.football.api-sports.io",
        "daily_limit": 100,
        "reserve": 5,
        "league_ids": {"F1": 61, "F2": 62},
        "season": None,
        "squad_refresh_days": 6,
        "max_squad_calls_per_run": 20,
    },
    "odds_api": {
        "key": "",
        "base_url": "https://api.the-odds-api.com/v4",
        "regions": "eu",
        "markets": "h2h,totals",
        "sport_keys": {"F1": "soccer_france_ligue_one", "F2": "soccer_france_ligue_two"},
        "bookmakers_priority": ["pinnacle", "betfair_ex_eu", "betfair_ex_uk", "matchbook", "smarkets"],
        # 赔率只作参考，按离最近开球的时间缓存（分钟）：>30 小时 far、2–30 小时 day、<2 小时 near。
        # 全设 0 = 每次扫描都请求（旧行为）；scan --offline 一律只用缓存
        "cache_minutes": {"far": 360, "day": 120, "near": 30},
        "min_remaining": 40,  # 已知剩余额度低于它时只用缓存（免费 500 credits/月，每次扫描约 4 credits）
    },
    "llm": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "api_key": "",
        "model": "glm-5.3-flash",
        "json_mode": True,
        "temperature": None,  # 思考模型用平台默认温度
        "max_tokens": None,
        "timeout_seconds": 300,
        "concurrency": 4,
        "min_interval_seconds": 0.0,
        "extra_body": {"thinking": {"type": "enabled"}, "reasoning_effort": "max"},
        "max_articles_per_run": 120,
    },
    "news": {
        "rss_feeds": [
            "https://dwh.lequipe.fr/api/edito/rss?path=/Football/",
            "https://rmcsport.bfmtv.com/rss/football/",
            "https://www.footmercato.net/flux-rss",
            "https://www.lfp.fr/rss",
            "http://rss.maxifoot.com/football-general.xml",
            "http://rss.maxifoot.com/football-psg.xml",
            "http://rss.maxifoot.com/football-om.xml",
            "http://rss.maxifoot.com/football-ol.xml",
            # 2026-12-08 补充（逐个验证过 48 小时内有新文章）：分联赛的全国媒体、各俱乐部所在地的地方报纸、英文赛前前瞻
            "https://dwh.lequipe.fr/api/edito/rss?path=/Football/Ligue-1/",
            "https://dwh.lequipe.fr/api/edito/rss?path=/Football/Ligue-2/",
            "https://rmcsport.bfmtv.com/rss/football/ligue-1/",
            "https://www.ouest-france.fr/rss/sport",                   # 雷恩、南特、布雷斯特、洛里昂、昂热、卡昂、勒芒、拉瓦勒、甘冈
            "https://www.laprovence.com/rss/om.xml",                   # 马赛
            "https://www.leprogres.fr/sport/football/rss",             # 里昂、圣埃蒂安
            "https://www.dna.fr/sport/football/rss",                   # 斯特拉斯堡
            "https://www.ladepeche.fr/sports/football/rss.xml",        # 图卢兹、罗德兹
            "https://www.sudouest.fr/sport/football/rss.xml",          # 波尔多、波城
            "https://www.estrepublicain.fr/sport/football/rss",        # 南锡
            "https://www.republicain-lorrain.fr/sport/football/rss",   # 梅斯
            "https://www.bienpublic.com/sport/football/rss",           # 第戎
            "https://www.ledauphine.com/sport/football/rss",           # 格勒诺布尔、安纳西
            "https://www.sportsmole.co.uk/football/ligue-1/rss.xml",   # 英文：每场赛前的伤停与预测首发
        ],
        "search_engine": "bing",  # bing（国内可访问）| google | none
        "google_news": True,  # 兼容旧配置：search_engine 为空时生效
        "lookback_hours": 48,
        # 自带有效期的事实（缺阵场次、预计复出日、停赛场次/生效日）在这么多天内都加载，是否仍适用按各自的有效期判断
        "long_fact_days": 60,
        "fetch_full_text": True,  # 抓文章正文给大模型读（被拒绝的网站只用 RSS 摘要，不做绕过）
        "team_labels": {},
    },
    # football-data.co.uk 当季 CSV 的刷新节流（watch / scan；update 与不带 --offline 的 train 总是刷新）：
    # 上次成功不到 min_hours 小时、skip_within_kickoff_hours 小时内有开球、或上次失败不到 retry_hours 小时都不下载；
    # 连接失败时本轮不再请求其余文件（网站不可达时只花一次超时），状态记在 data/.last_csv_refresh
    "csv_refresh": {"min_hours": 12, "skip_within_kickoff_hours": 2, "retry_hours": 3, "connect_timeout": 10,
                    "read_timeout": 30},
    "football_data_org": {
        "token": "",
        "base_url": "https://api.football-data.org/v4",
        "competitions": {"F1": "FL1"},  # 免费档包含法甲，不含法乙
    },
    "polymarket": {
        "gamma_url": "https://gamma-api.polymarket.com",
        "clob_url": "https://clob.polymarket.com",
        "tags": {"F1": 102070, "F2": 102871},
        "series": {"F1": "10195", "F2": "10675"},
        "live_trading": False,
        "private_key_env": "POLYMARKET_PRIVATE_KEY",
        "post_only": True,
    },
    # 回测（evaluate --full）的 Polymarket 成本：公平价 + 半个价差 + 吃单手续费。半个价差按盘口设置，
    # 取自实盘信号的"含费价 − 中间价"（2026-12 审计：平均 2.37pp，约等于半个价差 1.0pp + 手续费）；
    # 报表同时给 0.5pp（旧假设）与这一套两种成本。今后由 ledger 每月用实盘数据重估。只影响回测报表，不影响扫描。
    "backtest": {"half_spread": {"1x2": 0.010, "total": 0.010, "btts": 0.007, "ah": 0.010}},
    # 前向账本（ledger 命令；calibrate 也会调用）。Polymarket 分钟价只读接口（data-api，免 key），限速每秒 ≤ 3 个请求；
    # 新市场有 1 分钟数据、几个月前的市场只剩日点，所以要在赛后 archive_max_age_days 天内归档（建议每天跑一次）。
    # window_hours：每个份额归档开球前几小时（已入场的份额从入场时刻起，供挂单成交代理）；max_requests：每次最多请求数，
    # 剩下的下次继续；min_lead_minutes：开球前不足几分钟的扫描不算入场；confirm_within_minutes：confirm2 口径里
    # 开球前多少分钟内一次通过即可入场
    "ledger": {"data_api_url": "https://data-api.polymarket.com", "max_rps": 3.0, "window_hours": 6.0,
               "archive_max_age_days": 3.0, "max_requests": 600, "min_lead_minutes": 5.0,
               "confirm_within_minutes": 90.0},
    "risk": {
        "bankroll": 1000.0,
        "kelly_mult": 0.25,
        "max_bet_frac": 0.02,
        "max_match_frac": 0.04,
        "max_day_frac": 0.10,
        "min_edge": 0.03,
        "min_ev": 0.05,
        # 1.0 = 下注决策只用我方模型概率（不向 Polymarket 中间价折扣）；<1 时向中间价拉回
        "shrink": 1.0,
        "max_spread": 0.04,
        "max_slippage": 0.02,
        # 只保留模型概率 35%–65% 的注（我方赔率 1.54–2.86），低赔率高概率、高赔率低概率的一律不下
        "min_prob": 0.35,
        "max_prob": 0.65,
        # 策略开关（默认都不生效，信号与以前相同）。被拦下的份额照常定价、入库，记为"影子"进账本，与推荐组前向比较：
        # markets_allow：只推荐这些盘口，如 ["total:2.5", "btts"]（写法 kind 或 kind:线；kind = 1x2 / total /
        #   btts / team_total / spread，让球按线的绝对值）；null = 不限制
        "markets_allow": None,
        # max_edge：优势（概率 − 含费价）超过它就不下，如 0.08；null = 不启用（审计 E4 的前向结果决定要不要开）
        "max_edge": None,
        # flag_policy：与博彩参考差距过大的份额：none（默认，只标注）/ skip / half，或按联赛 {F1: skip, F2: half}。
        # 非 none 会让博彩赔率影响下注（硬约束 1），报告顶部会写明"本次信号受博彩参考影响"
        "flag_policy": "none",
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = "config.yaml") -> dict:
    user = {}
    if path and Path(path).exists():
        user = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = deep_merge(DEFAULTS, user)
    Path(cfg["data_dir"]).mkdir(parents=True, exist_ok=True)
    return cfg


def league_model_params(cfg: dict, league: str) -> dict:
    """某联赛的拟合参数：model 下的全局值，再用 model.per_league.<联赛> 覆盖。"""
    mc = cfg["model"]
    out = {k: mc[k] for k in ("xi", "ridge", "omega", "sot_proxy_weight", "window_days")}
    out.update((mc.get("per_league") or {}).get(league) or {})
    return out


def market_mode(cfg: dict) -> str:
    """博彩赔率的用法：'reference'（只作参考与分歧标注，不进计算）或 'blend'（与模型融合）。"""
    mode = str((cfg["model"].get("market_blend") or {}).get("mode") or "reference").lower()
    return mode if mode in ("reference", "blend") else "reference"


def blend_weight(cfg: dict, league: str, hours_to_kickoff: float | None = None) -> float:
    """模型在市场融合里的权重：分联赛基准 × 离开球时间的线性递减（越接近开球，市场越有效）。
    reference 模式下博彩赔率不进计算，模型权重恒为 1。"""
    if market_mode(cfg) == "reference":
        return 1.0
    mb = cfg["model"]["market_blend"]
    w = float((mb.get("weight_model_by_league") or {}).get(league, mb.get("weight_model", 0.2)))
    full = float(mb.get("full_weight_hours") or 0)
    if full > 0 and hours_to_kickoff is not None:
        w *= min(1.0, max(0.0, hours_to_kickoff) / full)
    return w
