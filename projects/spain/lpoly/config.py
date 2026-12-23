"""配置加载：内置默认值 <- config.yaml <- 环境变量（只用于密钥）。

密钥一律从环境变量读取（或 .env 文件），不要写进 config.yaml。
"""
from __future__ import annotations

import copy
import os
from datetime import date
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "paths": {
        "data_dir": "data",
        "db": "data/lpoly.sqlite",
        "cache_dir": "data/cache",
        "models_dir": "data/models",
        "reports_dir": "reports",
        "team_aliases": "team_aliases.yaml",
    },
    # 两个联赛在各数据源中的代码
    "leagues": {
        "SP1": {
            "name": "LaLiga",
            "espn": "esp.1",
            "odds_api": "soccer_spain_la_liga",
            "understat": "La_liga",
            "apifootball_id": 140,
        },
        "SP2": {
            "name": "LaLiga Hypermotion (Segunda)",
            "espn": "esp.2",
            "odds_api": "soccer_spain_segunda_division",
            "understat": None,
            "apifootball_id": 141,
        },
    },
    "history": {
        # 赛季起始年份；2026 = 2026/27
        # auto = 按日期算（7 月 1 日起是新赛季）；以前写死 2026，换季后新赛季的比赛会被当成不存在
        "seasons": "auto",           # 从 first_season 到当前赛季；也可以写成列表
        "first_season": 2018,
        "current_season": "auto",
        "stale_days": 14,            # 赛季进行中，某个级别的最新赛果比这更旧就在报告里提示，并停止记模拟单
    },
    "model": {
        "half_life_days": 240,       # 进球模型（Dixon-Coles）的时间衰减半衰期（天）；2026-12 回测重选
        "ridge": 2.0,                # 进球模型攻防向先验收缩的强度 κ
        "xg_blend": 0.4,             # 西甲拟合目标里 xG 的权重（0 = 只用进球）
        "max_goals": 10,
        "fit_rho": True,
        "draw_inflation": {"SP1": False, "SP2": True},
        "window_days": 1100,         # 训练窗口
        # 新面孔先验（log 尺度，0 = 联赛平均）；可用 `estimate-priors` 命令从历史数据重估
        "newcomer_priors": {
            "promoted_to_SP1": {"att": -0.18, "def": -0.14},
            "relegated_to_SP2": {"att": 0.10, "def": 0.10},
            "promoted_to_SP2": {"att": -0.08, "def": -0.06},
            "unknown": {"att": -0.10, "def": -0.08},
        },
        # 市场评分：用历史收盘赔率给球队打分（见 lpoly/model/market_ratings.py）。
        # 2026-12-08 起关闭：用户要求完全按自建模型计算，基础评分只用比赛数据（比分、射门等），不用任何博彩赔率。
        # 打开后基础评分改为照着历史收盘赔率打分（回测 RPS 西甲 0.1928、西乙 0.2117，更接近市场，但等于跟着庄家走）。
        "market_ratings": {
            "enabled": False,
            "half_life_days": 20,
            "ridge": 0.03,
            "window_days": 500,
            "stretch": 1.1,          # 强弱差距放大 10%（市场评分对大热门偏保守）
            "dc_weight": 0.0,
            "rho": -0.05,            # 与反解赔率时一致
            "draw_infl": 0.0,
        },
        # 射正、射门评分（见 lpoly/model/shot_models.py）：比进球稳定，记忆更短，按对手强弱校正；最后把强弱差距放大 stretch 倍。
        # 2026-12 滚动回测（2022-08 至今）：RPS 西甲 0.1977→0.1965、西乙 0.2137→0.2123（收盘赔率 0.1911 / 0.2069）
        "shot_models": {
            "enabled": True,
            "ridge": 2.0,
            # 主客队分开的射门 → 进球转化率（西乙主队约高 6%、西甲约 3%）。2026-12-08 西班牙专项检验：
            # 2021-07 起西乙胜平负对数损失 −0.95±0.48（×10⁻³），西甲基本不变
            "split_conversion": True,
            # stretch：2026-12-08 优化时 1.0 在 240 组参数里更稳（1.1 的胜平负 RPS 略好约 0.0004，但下注结果更差）
            "SP1": {"w_sot": 0.2, "hl_sot": 180, "w_shots": 0.1, "hl_shots": 90, "stretch": 1.0},
            "SP2": {"w_sot": 0.3, "hl_sot": 60, "w_shots": 0.2, "hl_shots": 60, "stretch": 1.0},
        },
        # 西班牙专项（lpoly/model/spain.py）：
        # btts_shape = 比分形状校正，在主胜 / 平 / 客胜三类里各自提高“双方都进球”比分的概率（胜平负不变）。
        # θ 按联赛、只用本模型过去 window_days 天的样本外预测估计（时间衰减 half_life_days，空场时期不用），每次拟合重估。
        # 2026-12-08 检验（2021-07 起 4545 场）：双方进球对数损失 −2.3±1.2、精确比分 −3.1±1.3（×10⁻³）
        "spain": {
            "btts_shape": {"enabled": True, "half_life_days": 365, "window_days": 1100, "ridge": 0.5, "min_matches": 300},
        },
        # 各队自己的主场优势（收缩强度；null = 不用）。检验过：样本外没有稳定改善，默认关闭
        "team_home_ridge": None,
        # 与当场 Pinnacle 赔率融合：log λ = w·log λ_model + (1-w)·log λ_market；1.0 = 只用模型
        "model_weight": 1.0,
    },
    "adjustments": {
        "enabled": True,
        "cap_log": 0.25,              # 单队 log λ 总调整上限（≈ ±25%）
        # 常规首发缺阵（lpoly/model/absence.py）：份额 = 缺阵球员占常规 11 人位置加权出场份额的比例。
        # 2026-12-08 用 ESPN 2019–2026 比赛大名单在西班牙版模型上估计（5703 场）：本队进攻缺 100% → log λ −0.15±0.07，
        # 对手防守缺 100% → log λ +0.36±0.06；样本外胜平负 RPS −0.63±0.22、对数损失 −1.96±0.66（×10⁻³）
        "beta_att": 0.15,
        "beta_def": 0.36,
        "recent_matches": 10,         # 计算球员重要度用的最近场次
        "status_p_out": {
            "suspended": 1.0,
            "out": 0.95,
            "doubtful": 0.5,
            # 可能被轮换：2026-12-09 用 ESPN 2019–2026 名单重估（absence-study，5703 场）：常规首发进了大名单但坐替补，
            # 影响只有没进大名单的 9%±36%（进攻）/ 19%±19%（防守），不显著，加进模型样本外反而略差；
            # 就算真被轮换的可能有四成，折合也只有约 0.05，和“可以出场”同一档。原为 0.4（把轮换当缺阵，算重了）
            "rotation_risk": 0.05,
            "returning": 0.3,
            "available": 0.05,
            "confirmed_starter": 0.0,
            "benched": 0.7,
        },
        # 没有球员统计时，按 AI 判断的角色给“占全队贡献的份额”
        "role_share": {"key": 0.14, "starter": 0.09, "rotation": 0.04, "fringe": 0.01, "unknown": 0.06},
        # 用 ESPN 历史首发估计出场占比（西甲优先 Understat，取不到时也用 ESPN）
        "espn_lineup_history": {"SP1": True, "SP2": True},
        # 已经缺席好几场的球员，他的缺阵早已反映在近期收盘赔率（市场评分）里，不能再扣一次：
        # 按市场评分同样的时间权重，算出他最近 matches 场里缺席的权重占比 f，只调整剩下的 (1 − f)。
        # 没有首发记录可查时按 unknown 的比例视为已计入。红黄牌停赛、首发未进名单属于新信息，不打折。
        "priced_in": {"enabled": True, "matches": 6, "unknown": 0.5},
        "position_def_weight": {"GK": 1.6, "D": 1.3, "M": 0.8, "F": 0.3, "S": 0.5},
        "position_att_weight": {"GK": 0.0, "D": 0.4, "M": 0.9, "F": 1.4, "S": 0.6},
        "red_card": {
            "enabled": False,         # 没有用西班牙数据验证过，回测里也没有这一项；关掉保持和回测一致
            "remaining_frac": 0.35,   # 红牌后剩余比赛时间的平均占比 f̄
            "up": 0.25,               # 对手少一人时本队进球率提升 u
            "down": 0.35,             # 本队少一人时进球率下降 v
            "league_rate": 0.10,      # 每队每场平均被罚下概率 q̄（可由数据重估）
            "shrink_matches": 20,
        },
        # 休息天数：2026-12-08 西班牙专项检验（含欧战 / 国王杯赛程）样本外没有改善，系数设 0
        "rest": {"coef_per_day": 0.0, "max_days": 4},
        # 新闻里的球队级事件（换帅、更衣室矛盾等）：AI 照样抽取并写进报告，但没有历史数据能估计影响，不调整 λ
        "team_event_effects": {"small": 0.0, "medium": 0.0, "large": 0.0},
        "form_coef": 0.0,             # 默认关闭，回测证明有效再打开
    },
    "betting": {
        "bankroll": 1000.0,
        "kelly_fraction": 0.25,
        "min_ev": 0.04,               # 期望收益率门槛
        "min_edge_pts": 0.025,        # q - p 的最小概率差
        # 2026-12-08 优化后的下注规则（在 Polymarket 2025-08 起的真实成交价上选出，见 README 第 7 节）：
        # 开球前约 24 小时、只买“是 / 大球 / 第一个队方向”那一边、模型概率 50%–65%、比价格高 2.5 个点以上、EV ≥ 4%。
        # 回测（样本内）挂单 +7.2%、吃单 +2.6%；只用上赛季挑规则再看本赛季（样本外）约 +3.7% / −0.9%。
        "model_prob_range": [0.50, 0.65],   # 只下模型概率在这个区间里的一边。[0, 1] = 不限制
        "sides": "first",                   # "first" = 只买盘口第一个代币（是 / 大球 / 第一个队方向）；"both" = 两边都可以
        "kickoff_window_hours": [14, 38],   # 只下离开球 14–38 小时的比赛（对应“开球前约 24 小时”）；null = 不限制
        "min_minutes_to_kickoff": 5,        # 不可关闭的保护（P1-5）：离开球不到这么多分钟（或已开球）一律不下
        # 记在每笔注单上的策略编号 = 一份样本，perf --strategy 只看这一版。会改变选单或结算的改动就换一个新编号。
        # s1223（2026-12-23）：在 s1214 的规则上改结算、换季和数据过期的处理；s1208、s1214 的注单不改写、不混算。
        # 默认值和现行设置一致：以前这里是 s1208 + all，忘了放 config.yaml 时，新单会记到旧样本里、资金也串在一起
        "strategy": "s1223",
        # P1-1：资金口径。"all" = 所有策略、所有标记的模拟单盈亏加在一起（s1208 的口径）；"strategy" = 只算本版规则自己的盈亏，从 bankroll 起算
        "bankroll_scope": "strategy",
        "require_anchor": True,       # model_weight < 1 时，没有 Pinnacle 赔率参照的比赛不下注
        "max_spread": 0.10,           # 买卖价差超过它（或单边盘口）不下注：中间价没有参考意义
        # Pinnacle 去水赔率只作参照（The Odds API，每个联赛约 3 credits，和大分歧复核共用 12 小时缓存）。
        # "none"（默认）= 只获取、显示、记录，不参与任何过滤；
        # "not_against" = Pinnacle 概率 ≤ 中间价时不下注；"support" = 只下 Pinnacle 概率比中间价高 2 个点以上的
        "pinnacle_filter": "none",
        "pinnacle_flag_pts": 0.10,    # 模型概率比 Pinnacle 高出这么多以上：特别标注“与 Pinnacle 差距过大”，赛后单独统计
        "max_stake_frac_bet": 0.02,
        "max_stake_frac_match": 0.04,
        "max_stake_frac_day": 0.10,
        "min_liquidity_usdc": 50.0,   # 到目标价位为止的可成交金额下限
        "fee_rate_default": 0.05,     # Polymarket 体育类吃单费率
        "prefer_maker": True,
        "taker_window_minutes": 120,  # 离开球不到这么多分钟且价值够时才吃单
        "maker_offset": 0.01,         # 挂单价 = 公平价 - 门槛 - offset
        "mapping_sanity_max_diff": 0.25,
        "markets": ["moneyline", "spreads", "totals", "team_totals", "btts"],
        "max_price": 0.95,
        "min_price": 0.05,
    },
    "polymarket": {
        "gamma_url": "https://gamma-api.polymarket.com",
        "clob_url": "https://clob.polymarket.com",
        "data_url": "https://data-api.polymarket.com",
        "geoblock_url": "https://polymarket.com/api/geoblock",
        # /sports 返回的联赛代码（事件 slug 前缀：lal-…、es2-…）
        "sport_codes": {"SP1": "lal", "SP2": "es2"},
        # 如果自动发现失败，可手动填 tag_id（用 `dump-sports` 查）
        "tag_ids": {"SP1": None, "SP2": None},
        "lookahead_days": 8,
        "live": {"enabled": False, "max_order_usdc": 50.0, "daily_loss_limit_usdc": 100.0},
    },
    # 大分歧复核：模型概率比 Polymarket 中间价高出 threshold_pts 以上时，不拦截，依次检查
    # 抓取/映射 → 新闻 → 流动性 → 模型；都通过就记为带 "disagree" 标记的模拟单（固定小额），每条都写进 disagreements 表
    "review": {
        "enabled": True,
        "threshold_pts": 0.10,
        "junk_spread": 0.10,          # 买卖价差超过它（或单边盘口）不算“和市场有分歧”：没有可参考的市场价，直接排除
        "paper_stake_usdc": 5.0,      # 复核通过后记模拟单的固定金额
        "llm": True,                  # 用大模型读近几天的新闻原文，判断能否解释分歧
        "news_hours": 96,
        "max_articles": 12,
        "use_pinnacle": True,         # 复核时取 Pinnacle 赔率写进备注（The Odds API，每个联赛约 3 credits，缓存 12 小时）
        "pinnacle_check": False,      # True = 第 4 步“Pinnacle 和 Polymarket 一致、只有模型偏离”算模型问题；默认只备注不判
        "pinnacle_ttl_hours": 12,
        "isolated_median": 0.04,      # 同场其他盘口差距中位数低于它、只有这一个盘口差很多 → 疑似映射错误
        "max_spread": 0.05,           # 买卖价差上限
        "min_depth_usdc": 50,         # 卖价附近（+2 分）的最小深度
        "min_volume_usdc": 1000,      # 盘口最小成交额
        "min_eff_matches": 10,        # 球队有效样本下限
        "form_min_matches": 5,        # 本赛季至少这么多场才做状态对比
        "form_ppg_diff": 0.25,        # 场均积分差超过它且模型看法相反 → 模型问题
        "form_goals_diff": 0.4,       # 场均进球与模型预期差超过它 → 模型问题
    },
    "odds_api": {
        "key_env": "ODDS_API_KEY",
        "bookmakers": "pinnacle",
        "regions": "eu",
        "markets": ["h2h", "totals"],
        "devig": "power",
    },
    "news": {
        "lookback_hours": 96,
        "half_life_hours": 24,        # 同一球员多条报告按时效加权的半衰期
        # 结构化伤停名单（lpoly/news/structured.py）：不用大模型，每次扫描前超过 refresh_hours 就重新抓
        "structured": {
            "enabled": True,
            # 2026-12-15 起只用 FútbolFantasy（decisions_20261215.md 第 1 项：Biwenger 的 robots.txt 点名禁止 ClaudeBot，不再抓、也不再用；
            # 库里已有的 Biwenger 名单不删，_status_reports 只看这里列出的来源）。某个联赛这次抓到 0 条会写进“数据情况”
            "sources": ["futbolfantasy"],
            "refresh_hours": 4,
            "max_age_hours": 36,
            "cache_sec": 1800,
            "weight": {"biwenger": 0.75, "futbolfantasy": 0.8},   # 和新闻事实（来源等级 × 可信度）一起加权
            # 状态 → 进不了大名单的概率（初始值；news-check 积累赛后核对后再校准）
            "p_out": {
                "biwenger": {"out": 0.9, "doubtful": 0.45, "suspended": 1.0, "warned": 0.0},
                "futbolfantasy": {"out": 0.95, "doubtful": 0.5, "suspended": 1.0, "available": 0.05},
            },
            # FútbolFantasy 的“Duda”按它给的首发概率细分：[首发概率上限 %, p_out]
            "ff_doubt_by_start_pct": [[0, 0.8], [30, 0.6], [60, 0.35], [101, 0.2]],
        },
        "max_articles_per_team": 12,     # 每队最多交给大模型的媒体文章数（2026-12-15 起本队官网的相关条目另算、不占名额）
        "fetch_full_text": True,
        # P3-1：预筛（没提到本队本赛季球员名字、也没有名单 / 伤病报告 / 换帅关键词的文章不交给大模型，记 prefilter-skip）
        "prefilter": True,
        # P3-1：按长度分批。batch_titles / batch_fulltext 都设了才分批（只有标题的每批最多 N 篇；有正文的每批最多 M 篇、约 batch_chars 字符）；
        # 都是 null 时沿用每批固定 batch_size 篇。上线前要做“5 篇一批 vs 20 篇一批”的对比（README 第 6 节），一致率 ≥ 95% 才打开
        "batch_size": 5,
        "batch_titles": None,
        "batch_fulltext": None,
        "batch_chars": 6000,
        # P1-8：news.google.com/robots.txt 对所有访问者都不允许 /rss/search（以前它提供了八成的新闻）。2026-12-14 起默认关闭
        "google_news": False,
        # 2026-12-15（decisions_20261215.md 第 1、2 项）：新闻和伤停内容不用 robots.txt 点名禁止 AI 爬虫（GPTBot、ClaudeBot、
        # Claude-User 等）的网站，也不用 robots.txt 对本工具返回 401 / 403 / 406 的网站；只接决定文件里逐个核实过的来源。
        # 不用的来源（不管从哪个渠道进来都丢掉；已入库的文章和事实不删，聚合时按文章域名排除）：
        # jornadaperfecta.com 早先就不用；marca.com、as.com、mundodeportivo.com 2026-12-15 起停用
        "blocked_domains": ["jornadaperfecta.com", "marca.com", "as.com", "mundodeportivo.com"],
        # GDELT 是检索接口，会把任何网站的标题带进来；“按文章域名检查 robots”做好之前不用（2026-12-15 起默认关）
        "gdelt": False,
        # 媒体 RSS（通用通道：按标题 + 开头 300 字符里的队名归队）。前 9 个 2026-12-15 07:44 起用（第 2 项表 A），
        # 后 4 个等“标题 + 开头归队”和队名泛词的修复一起上线（表 C）。写成 {url, team} 的是专写一队的源：只归这一队
        "rss_feeds": [
            "https://okdiario.com/deportes/futbol/feed",
            "https://www.lavozdeasturias.es/sporting1905/index.xml",
            "https://www.lavozdeasturias.es/azulcarbayon/index.xml",
            "https://plazadeportiva.valenciaplaza.com/noticias/rss/plazadeportiva",
            "https://cordobadeporte.com/feed/",
            "https://diariofranjiverde.com/feed/",
            "https://mundobetis.com/feed/",
            "https://www.udlaspalmas.net/feed/",
            "https://www.5maseldescuento.es/feed/",
            "https://www.estadiodeportivo.com/sitemaps/rss.xml",
            "https://www.elsevillista.es/feeds/posts/default?alt=rss",
            "https://www.elespanol.com/rss/deportes/futbol/",
            # 皇马专题站：只归皇马（它的赛后稿按标题归队会把上一个对手每队 12 篇的名额占满），条目先过一线队过滤
            {"url": "https://okdiario.com/diariomadridista/feed", "team": "Real Madrid"},
        ],
        # 俱乐部官网 RSS（第 2 项表 B，{规范名: 地址}）：只取本次有比赛的球队的；条目先过“是不是一线队”的过滤，
        # 一律归到这家俱乐部，来源等级按官网（1.0）。config.yaml 里停用某一家写成 `球队: null`，全部停用写 `team_feeds: null`
        # （只删掉 config.yaml 里的行不够：这里的默认值还在）。塞维利亚、休达（点名禁止 AI 爬虫）、毕尔巴鄂竞技、马德里竞技
        # （robots.txt 返回 403）不接；其余 13 家官网没有 RSS
        "team_feeds": {
            "Elche": "https://www.elchecf.es/rss",
            "Getafe": "https://www.getafecf.com/rss",
            "Levante": "https://www.levanteud.com/rss",
            "Malaga": "https://www.malagacf.com/rss",
            "Rayo Vallecano": "https://www.rayovallecano.es/rss",
            "Valencia": "https://www.valenciacf.com/rss",
            "Albacete": "https://www.albacetebalompie.es/rss",
            "Andorra": "https://www.fcandorra.com/es/rss",
            "Burgos": "https://www.burgoscf.es/rss",
            "Cadiz": "https://www.cadizcf.com/rss",
            "Castellon": "https://www.cdcastellon.com/feed/",
            "Cordoba": "https://www.cordobacf.com/rss",
            "Eibar": "https://www.sdeibar.com/rss",
            "Girona": "https://www.gironafc.cat/es/rss",
            "Granada": "https://www.granadacf.es/rss",
            "Las Palmas": "https://www.udlaspalmas.es/rss",
            "Mallorca": "https://www.rcdmallorca.es/rss",
            "Oviedo": "https://www.realoviedo.es/rss",
            "Sabadell": "https://www.cesabadellfc.com/es/feed/",
            "Sporting Gijon": "https://www.realsporting.com/rss",
            "Tenerife": "https://www.clubdeportivotenerife.es/rss",
            "Valladolid": "https://www.realvalladolid.es/rss",
        },
        # 官网条目“不是一线队”的判断：对分类（<category>）和标题做不分大小写的正则。null = 用 lpoly/news/sources.py 的
        # TEAM_FEED_EXCLUDE（女足、梯队、各队 B 队、基金会、球迷会、票务、会员、商务……）
        "team_feed_exclude": None,
        # 大名单保险：同一篇文章给同一支球队判了这么多个“不在大名单”（reason=not_in_squad）就全部丢弃（女足 / B 队的名单）；0 = 不检查
        "squad_guard_min": 6,
        "google_news_terms": "(lesión OR baja OR convocatoria OR convocados OR \"parte médico\" OR sancionado OR descartado OR duda OR \"rueda de prensa\")",
        "source_tiers": {
            "official": 1.0,      # 俱乐部官网、LaLiga、RFEF
            "major": 0.8,         # Marca / AS / MD / Sport / Relevo / 地方大报
            "other": 0.5,
        },
        # 官网（来源等级 1.0）：LaLiga、RFEF + news.team_feeds 的 22 家俱乐部官网（team_feeds 里的域名也自动按官网算）
        "official_domains": ["laliga.com", "rfef.es",
                             "elchecf.es", "getafecf.com", "levanteud.com", "malagacf.com", "rayovallecano.es",
                             "valenciacf.com", "albacetebalompie.es", "fcandorra.com", "burgoscf.es", "cadizcf.com",
                             "cdcastellon.com", "cordobacf.com", "sdeibar.com", "gironafc.cat", "granadacf.es",
                             "udlaspalmas.es", "rcdmallorca.es", "realoviedo.es", "cesabadellfc.com", "realsporting.com",
                             "clubdeportivotenerife.es", "realvalladolid.es"],
        "major_domains": [
            "marca.com", "as.com", "mundodeportivo.com", "sport.es", "relevo.com",
            "estadiodeportivo.com", "eldesmarque.com", "superdeporte.es", "elcorreo.com",
            "lavozdegalicia.es", "diariodesevilla.es", "abc.es", "elmundo.es", "elpais.com",
        ],
    },
    "llm": {
        "temperature": 0.0,          # 各家可单独覆盖（见下面 zhipu）
        "max_tokens": 2500,
        "json_mode": True,
        "timeout_sec": 90,
        "concurrency": 3,            # 同时进行的请求数；遇到 1302 限流会自动降低
        "retries": 4,                # 限流 / 过载 / 网络错误的重试次数
        "backoff_sec": [5, 15, 30, 60],
        # 按顺序尝试；前一家停用或暂时不可用时换下一家。没有设置 key 的会被跳过。
        # 在 config.yaml 里写同名项时只需写要改的字段，其余沿用这里的默认值。
        "providers": [
            # 智谱国内站（open.bigmodel.cn，不是海外站 api.z.ai）。glm-5.3-flash 的思考不能关闭，
            # reasoning_effort 只接受 low / high / max。按量计费：输入 0.8 元、输出 2.8 元 / 百万 tokens，思考 token 计入输出。
            {"name": "zhipu", "base_url": "https://open.bigmodel.cn/api/paas/v4",
             "model": "glm-5.3-flash", "api_key_env": "ZHIPU_API_KEY",
             "extra_body": {"thinking": {"type": "enabled"}, "reasoning_effort": "max"},
             "temperature": 1.0,         # 官方推荐值；思考模型不宜用 0
             "max_tokens": 32768,        # 思考内容也算在 max_tokens 里，给足余量
             "max_tokens_cap": 131072,   # 被截断时最多加到这里（官方上限 128K）
             "stream": True,             # 流式读取，长时间思考不会读超时
             "read_timeout_sec": 180,    # 两次推送之间最长等待
             "timeout_sec": 900,         # 单次请求总时长上限
             "min_interval_sec": 0.5,
             "price_cny_per_m": {"input": 0.8, "cached_input": 0.23, "output": 2.8}},
            # 免费备用：同一个智谱 key，GLM-4.7-Flash 免费。想零成本或账户没余额时把 enabled 改成 true
            {"name": "zhipu_free", "base_url": "https://open.bigmodel.cn/api/paas/v4",
             "model": "glm-4.7-flash", "api_key_env": "ZHIPU_API_KEY", "enabled": False,
             "extra_body": {"thinking": {"type": "enabled"}}, "json_mode": False,
             "temperature": 1.0, "max_tokens": 16384, "max_tokens_cap": 65536, "stream": True,
             "read_timeout_sec": 180, "timeout_sec": 900, "min_interval_sec": 1.0, "concurrency": 1},
            {"name": "groq", "base_url": "https://api.groq.com/openai/v1",
             "model": "openai/gpt-oss-120b", "api_key_env": "GROQ_API_KEY", "min_interval_sec": 2.5,
             "concurrency": 1},
            {"name": "gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
             "model": "gemini-3.8-flash", "api_key_env": "GEMINI_API_KEY", "min_interval_sec": 4.0,
             "concurrency": 1},
            {"name": "ollama", "base_url": "http://localhost:11434/v1",
             "model": "qwen3:8b", "api_key_env": None, "min_interval_sec": 0.0, "enabled": False,
             "concurrency": 1},
        ],
    },
    "espn": {
        "base": "https://site.api.espn.com/apis/site/v2/sports/soccer",
        "extra_competitions": ["uefa.champions", "uefa.europa", "uefa.europa.conf", "esp.copa_del_rey"],
    },
    # Understat 实测不给自动访问返回数据（2026-12 起）；P1-8：默认关闭，update 和球员重要度都不再请求它
    "understat": {"enabled": False, "base": "https://understat.com", "min_interval_sec": 3.0},
    "rfef": {
        "enabled": True,
        "url_templates": {
            "SP1": "https://rfef.es/sites/default/files/sanciones/Primera_Division_J{j}.pdf",
            "SP2": "https://rfef.es/sites/default/files/sanciones/Segunda_Division_J{j}.pdf",
        },
        "lookback_rounds": 6,
    },
    "football_data": {
        "base": "https://www.football-data.co.uk",
        "divisions": ["SP1", "SP2"],
    },
    "football_data_org": {"key_env": "FOOTBALL_DATA_ORG_KEY", "base": "https://api.football-data.org/v4",
                          "competitions": {"SP1": "PD"}},
    "apifootball": {"key_env": "APIFOOTBALL_KEY", "base": "https://v3.football.api-sports.io",
                    "daily_budget": 90, "seasons": [2022, 2023, 2024]},
    # P1-8：抓网页 / RSS 前检查 robots.txt。robots_policy："wildcard" = 只看对所有访问者（User-agent: *）的规则（默认）；
    # "treat_as_ai" = 还要求对 GPTBot / ClaudeBot 等 AI 爬虫也允许（口径待用户定，先不切换）。带 key 的正式接口不检查
    "http": {"timeout_sec": 30, "user_agent": "Mozilla/5.0 (lpoly research tool)", "respect_robots": True,
             "robots_policy": "wildcard"},
    "display_tz": "Asia/Shanghai",
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_dotenv(path: Path) -> None:
    """极简 .env 读取：KEY=VALUE，每行一个；已存在的环境变量不覆盖。"""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if v.startswith("#"):
            v = ""
        elif " #" in v:                       # 去掉行尾注释
            v = v.split(" #", 1)[0].strip()
        k, v = k.strip(), v.strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def find_dotenv(cwd: Path | None = None) -> Path | None:
    """先找当前目录的 .env，没有再找项目目录（main.py 所在目录）的 .env。"""
    for d in (Path(cwd) if cwd else Path.cwd(), PROJECT_ROOT):
        if (d / ".env").exists():
            return d / ".env"
    return None


def merge_providers(defaults: list[dict], user: list[dict]) -> list[dict]:
    """config.yaml 里的 llm.providers 按 name 与内置默认合并：同名项只需写要改的字段。顺序以 config.yaml 为准。"""
    by_name = {p.get("name"): p for p in defaults}
    return [deep_merge(by_name.get(u.get("name"), {}), u) for u in user if isinstance(u, dict)]


def season_start_year(today=None) -> int:
    """今天所在赛季的起始年份：7 月 1 日起算新赛季。"""
    d = today or date.today()
    return d.year if d.month >= 7 else d.year - 1


def resolve_seasons(cfg: dict, today=None) -> dict:
    h = cfg["history"]
    if h.get("current_season") in (None, "auto"):
        h["current_season"] = season_start_year(today)
    if h.get("seasons") in (None, "auto"):
        h["seasons"] = list(range(int(h.get("first_season", 2018)), int(h["current_season"]) + 1))
    return cfg


def load_config(path: str | os.PathLike | None = None) -> dict:
    root = Path.cwd()
    env = find_dotenv(root)
    if env:
        _load_dotenv(env)
    cfg = copy.deepcopy(DEFAULTS)
    p = Path(path) if path else Path(os.environ.get("LPOLY_CONFIG", root / "config.yaml"))
    if p.exists():
        with open(p, encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
        cfg = deep_merge(cfg, user)
        user_providers = (user.get("llm") or {}).get("providers")
        if user_providers:
            cfg["llm"]["providers"] = merge_providers(DEFAULTS["llm"]["providers"], user_providers)
    resolve_seasons(cfg)
    for key in ("data_dir", "cache_dir", "models_dir", "reports_dir"):
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
    return cfg


def secret(name: str | None) -> str | None:
    """按环境变量名取密钥；没有就返回 None。"""
    if not name:
        return None
    v = os.environ.get(name)
    return v.strip() if v else None
