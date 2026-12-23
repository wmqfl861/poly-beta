# 德甲 / 德乙 Polymarket 预测工具（blpoly）

用一个比分概率矩阵给五类盘口定价，然后与 Polymarket 订单簿比价，给出含费后仍有正期望的下注建议。五类盘口是胜平负、让球、全场总进球大小、单队进球大小和双方是否都进球。模型在 Dixon-Coles 基础上叠加伤停、红黄牌、状态、赛程和 AI 读新闻的修正。建模思路见设计文档（Claude 里的「德甲/德乙 Polymarket 预测投注工具 · 建模设计」）。

> 默认只出建议，不下单。真实下单需要你逐笔确认，并且会先过 Polymarket 官方的地区检查。

## 1. 先跑离线演示（无需网络和任何 key）

```bash
pip install -r requirements.txt
python scripts/demo_offline.py        # 合成联赛 + 模拟盘口，生成 reports/demo_report.md
python scripts/backtest.py --synthetic
python -m pytest -q -p no:cacheprovider   # 单元 / 集成测试（自动禁网、不读 .env，见 tests/conftest.py）
```

## 2. 申请免费 key（都免费）

| 用途 | 服务 | 环境变量 | 免费额度 |
| --- | --- | --- | --- |
| 锐利赔率（只作参考，Pinnacle 优先） | [The Odds API](https://the-odds-api.com) | `ODDS_API_KEY` | 每月 500 credits；每跑一次每个有比赛的联赛用 2 个；可按联赛缓存（`odds_api.cache_minutes`），取不到时可用 football-data.co.uk 市场平均作参考。欧战赛程（算休息天数）12-21 起改从 OpenLigaDB 取，OpenLigaDB 取不到时才退回它的 /events（不耗额度） |
| 德甲球队名单与位置、德甲赛程备援 | [football-data.org](https://www.football-data.org) | `FOOTBALL_DATA_ORG_KEY` | 每分钟 10 次，免费档不含德乙 |
| 新闻抽取大模型（任选其一） | 智谱 GLM-5.3-Flash（思考模式）/ GLM-4.7-Flash / Groq / Gemini / 本地 Ollama | `ZHIPU_API_KEY` 等 | 见设计文档 |
| 伤停、首发、牌面事件、德乙名单（可选） | [API-Football](https://dashboard.api-football.com) | `API_FOOTBALL_KEY` | 每天 100 次；免费档不含当季，账号不可用时工具自动跳过 |
| 无需 key | football-data.co.uk、OpenLigaDB（德甲 / 德乙 / 德国杯 / 欧冠 / 欧联 / 欧协联）、DFB 停赛页、LigaInsider（德甲缺阵名单）、kicker（联赛 + 36 队专属 feed）/ sportschau / bundesliga.com / transfermarkt / t-online / n-tv / 90min / Sport Bild / tz、ruhr24、deichstube RSS、Google News RSS、Polymarket 行情和结算结果 | — | — |

```bash
cp .env.example .env        # 填入 key（已有 .env 就直接放到项目根目录）
cp config.example.yaml config.yaml
python scripts/check_keys.py   # 逐个检查 key（含 API-Football 账号状态与当季权限）
```

国内网络建议大模型用智谱（`llm.provider: zhipu`），或本机装 Ollama 后用 `ollama`。

## 3. 比赛日运行

```bash
python scripts/fetch_history.py                 # 首次：下载 2019 年起的德甲/德乙历史 CSV
python scripts/run_matchday.py                  # 抓数据 → 拟合 → 调整 → 比价 → reports/时间戳_report.md
python scripts/run_matchday.py --no-news        # 轻量版（不调用大模型）
python scripts/run_matchday.py --no-odds        # 不请求 The Odds API（参考赔率只用备援）
python scripts/run_matchday.py --news-budget 600   # 读新闻最多用 600 秒（不给就用 llm.budget_sec，默认 1000）
python scripts/paper_settle.py --no-polymarket     # 手动结算时不查 Polymarket 的结算结果（默认会查，只访问 gamma-api）
```

输出在 `reports/` 目录：

- `*_report.md`：建议注单，以及每场的 λ、各项修正、缺阵和关键概率。
- `*_recommendations.csv`：可直接用于下单的建议。
- `*_all_quotes.csv`：每个 Polymarket 结果的模型概率、买卖价、EV 和未通过原因。在开球前 5 分钟跑一次，这份表就是收盘价记录，可以用来算 CLV。
  12-14 起在原有 22 列之后追加 `kind`、`line`、`team`、`negate`（盘口本身，不用再从中文盘口名反解析）、`model_kind`（glm / dc）、`ref_book`（参考赔率来源）；已有列的名字和顺序不变。

**本次运行状态**（12-14 起）：报告标题下面第一节是「本次运行状态」，按「错误 / 警告 / 提示」列出这次运行里出过的问题：数据源失败（被 `safe()` 接住的都会记）、没有参考赔率或用了市场平均作参考的场次、特征模型退回 DC、新闻没读成或时间用完、读完新闻后重取订单簿失败、开球已过 36 小时还没结算等；没有问题时写「全部数据源正常」。某一场定价出错只跳过那一场；报告某一段生成失败只写一行「（这一段生成失败，见日志）」；整次运行在写出完整报告之前出错时，会留一份同名的最小报告（只有运行状态和异常类型），进程照常以非 0 退出。

**读新闻按文章缓存**（12-21 起，审核方案 F6）：每篇文章、给每支球队读一次就存一个缓存文件（`data/cache/news_v3/`，键里有模型、`extractor.EXTRACT_VERSION`、球队、对手、开球时间、文章 id 和标题 / 摘要 / 正文的哈希），读过、没读出事件的文章也存，之后的扫描只读新出的稿子；以前按「一批 6 篇」缓存，来一篇新稿整队重读，同一篇文章两次读出的结论还不一定一样。缓存里存的是校验之前的原始事件和文章本身，校验每次重做，所以改校验规则、名单当时没取到都不用作废缓存。旧目录 `data/cache/news/` 不再读写。日志和每场明细里每队一行「相关 N 篇（缓存 a、新读 b、没读成 c）」。上线后第一次扫描要把相关新闻全部重读一遍（`EXTRACT_VERSION` 同时从 2 升到 3）。

**AI 读新闻的校验**（12-21 起补充，F8）：除了下面第 3 节的几条，事件里的球员名（原写法或名单写法）必须出现在这篇文章里（以前文章写 Laimer、事件记成 Kane 也能过）；提示词里每篇文章用 `<article>` 包起来，正文里冒充分隔的 `[article_id=…` 等字样先换成全角；`certainty` 填 90 / 「90%」按百分数换算、填「hoch」用 0.5，`expected_matches_out` 填「2-3」置空，不再让整条事件被拒；Google News 条目记下原始站点（`Article.publisher`，写进缓存，来源分级见审核方案 O2）；去重用不去数字的标题；给了回看窗口时，联赛级 feed 里没有发布时间的文章丢弃（球队 feed、Google News 的保留）。

**新闻里的「可出场」**（12-21 起，F7）：要明确写出 available / probable_starter、而且把握度 ≥ `adjustments.news.clear_min_certainty`（默认 0.7）才清掉 LigaInsider、手工等别的来源的缺阵；不够格的「可出场」只让新闻这边不再记缺阵。设成 0 就是以前的做法。

**读新闻的时间预算**：`llm.budget_sec`（默认 1000 秒，`--news-budget` 可以覆盖）从抓各队 feed 之前开始算；剩余时间不到 `llm.batch_min_sec`（默认 30 秒）就不再开始新的一批，每批的超时取 min(`llm.timeout`, 剩余时间)，剩余时间不够时连接错误也不重试；抓 feed 用掉三分之一预算之后，剩下的球队不再查 Google News；先读离开球最近的比赛。日志里每队一行「相关 N 篇（缓存 a 篇、新读 b 篇、没读成 c 篇）」，最后一行是读新闻的总用时。没读成的会在每场明细里标「⚠ X 的新闻有 c 篇没读成」（不算 flag，不拦建议），纸面记录的 `inputs` 记 `news=partial`。读取缓存文件为空或损坏时当作没有缓存重新读，不会让整次扫描崩掉。

**报价时点**：`prepare_league` 只取能对上赛程的比赛的订单簿，并在读新闻之前先把已有纸面记录的最新报价写盘（`paper.refresh_quotes`），后面即使被 timeout 杀掉，收盘报价也已更新。读完新闻后，第一次的订单簿旧于 `polymarket.requote_after_sec`（默认 60 秒）就为要定价的比赛重取一次，纸面记录和模拟账户按这次的报价和时间记账（`recorded_at` / `placed_at` 是报价时间，`scan_time` 是扫描开始时间）；重取失败时运行状态里写「报价是读新闻前的」，这次不新记纸面、不下模拟单，只更新报价和结算。

**参考赔率**：The Odds API 的返回按联赛缓存 `odds_api.cache_minutes` 分钟（`data/cache/odds_<联赛>.json`，带取回时间和当时的剩余额度；默认 0 = 每次都请求，本机配置 180），命中缓存时日志写「用 N 分钟前取的缓存（当时剩余额度 X）」；`odds_api.min_remaining`（默认 0 = 不限制）可以在上次剩余额度低于某数时不再请求。The Odds API 没给出的比赛，`market_prior.fallback_fixtures_csv: true`（默认 false，本机配置 true，用户 12-14 同意）时用 football-data.co.uk `fixtures.csv` 的市场平均赔率（AvgH / AvgD / AvgA、Avg>2.5 / Avg<2.5）作参考，`ref_book` 记为 `fdcouk_avg`，报告里写「参考（市场平均）」。这个文件一周更新两次左右，不保证每次都赶得上。两边都取不到的比赛，⚠ 标记为空（不是「差距不大」），汇总里单列「没有参考赔率」。

**欧战赛程和休息天数**（12-21 起，F12）：欧冠 / 欧联 / 欧协联的赛程从 OpenLigaDB 取（`adjustments.rest.euro_shortcuts`，默认 `ucl`、`uel{season}`、`uecl{season}`；缓存 `data/cache/euro_<赛季>.json`，`euro_cache_hours` 默认 6 小时），踢完的比赛也在，所以「休息不足 3.5 天，λ 降 1.5%」在开球前 24 小时和 1 小时的扫描里也生效（以前欧战一踢完就从 The Odds API 的 /events 里消失）。

**报价来源和交叉核对**（12-21 起，F14）：OpenLigaDB、Gamma、CLOB 的请求遇到断线、超时、429 / 5xx 会重试（`blpoly/httputil.py`；同一主机连续超时之后不再重试）；订单簿按分片取，一个分片失败不连累整批，取不到的结果退回 Gamma 摘要报价，运行状态里会写。报价表、纸面记录多了 `quote_src`（book / gamma）、`ask_size`（卖一档份数）、`depth_usd`（含费 EV 仍 ≥ 8% 的档位合计美元）。Polymarket 的开球时间和赛程差 15 分钟以上会警告，Polymarket 显示已经开球的比赛不比价；主客方向用两边的原始队名判断，判断不了就跳过这场；让球、总进球、单队进球的题目和 `line` 字段对不上的盘口跳过。

**历史数据滞后**（12-21 起，F17）：football-data.co.uk 一般一周更新两次，运行状态里会写「BL1 历史数据比 OpenLigaDB 少 N 场已踢完的比赛」。`data.patch_missing_results: true` 时用 OpenLigaDB 的比分把缺的比赛补进模型（默认关，等看过提示的频率再定）。

**特征模型失败要报出来**：配置是 `model.kind: glm` 而某场只能用 DC 时（缓存损坏、长历史下载失败、缺 scikit-learn 等），运行状态里记错误「特征模型失败，N 场退回 DC」；这些比赛照常出报价（报价表的 `model_kind` 是 dc），但不新记纸面、不下模拟单。

**文件安全**：纸面记录、模拟账户、新闻领先记录的「读 → 改 → 写」都加文件锁（`<文件>.lock`，`blpoly/iosafe.py`），两次扫描重叠时后来的等前一个写完，不会丢记录；锁只在读写的几十毫秒里持有。CSV、报告、各种缓存都是原子写（先写同目录的临时文件再替换），写到一半被杀，原文件保持原样。`data/paper/*.csv` 每次改写前，如果距上一份备份超过 6 小时，就复制一份到 `data/paper/backup/<文件名>.<北京时间>`（保留最近 40 份）。

**日志脱敏**：`run_matchday.py`、`paper_settle.py`、`place_orders.py`、`check_keys.py` 启动时安装脱敏（`blpoly/logutil.py`）：日志、未捕获异常（主线程和子线程）、报告里出现的 key——当前环境变量里各个 key 的值，以及 `apiKey=`、`token=`、`key=`、`secret=` 后面的值、`Bearer …`——一律换成 `***`。The Odds API 请求失败时异常里本来就不带 URL。

调度示例（crontab，北京时间）：

```cron
CRON_TZ=Asia/Shanghai
0 10 * * *        cd /path/to/bundesliga-polymarket && python scripts/run_matchday.py >> logs/run.log 2>&1
0 * * * 5,6,0,1   cd /path/to/bundesliga-polymarket && python scripts/run_matchday.py --no-news >> logs/run.log 2>&1
```

停赛名单来自 DFB 官网（每轮更新）。如果 API-Football 有当季权限，工具还会自己累计黄牌：每次运行最多补抓 `--backfill-cards` 场（默认 8 场）已赛比赛的牌面事件。

**定价完全按自己的模型**（2026-12-08 起）：Pinnacle 赔率照常抓取，但只放在报告里对照，不参与计算；模型和 Pinnacle 相差 8 个百分点以上的会标 ⚠。如果把 `market_prior.w_model` 设成小于 1，就恢复与 Pinnacle 融合（这时赔率出来之前公开的伤停只修正模型那一份，避免算两次）。

**模型**：默认是特征进球回归（`model.kind: glm`，见 `blpoly/model/goal_glm.py`）。DC 模型仍然每周拟合，作为特征之一，同时给出参数不确定性。特征包括两队近 5 场 / 15 场的进球、射门、射正、角球、积分走势，Elo，休息天数，升班马，上赛季成绩。

**德国联赛专门的两项改进（2026-12-08 试过，没有提升，默认不用）**：①德甲德乙一起建模（`goal_glm.JointFeatureBuilder`）：Elo 用同一把尺子，升降级球队的近期状态按历史比例折算后带进新联赛（升上德甲的队进球 ×0.66、失球 ×1.64），区分从德甲降下来和从德丙升上来的队；②德国杯赛程进模型（`blpoly/data/pokal.py` 从 OpenLigaDB 取 2007 年以来的德国杯，特征是联赛前后 5 天内有没有杯赛、算上杯赛的休息天数）。同一套滚动回测（2024/25 至 2026-12-06）里，两项单独或一起加，胜平负、大小球、双进的对数损失变化都在 ±0.002 左右、区间基本都含 0；德国杯那项还让德乙双进略差（+0.002，区间不含 0）。`python scripts/german_bt.py && python scripts/german_eval.py` 可以复现。

**欧战赛程（2026-12-08 试过，没有提升，默认不用）**：德国球队 2012/13 以来的欧冠、欧联、欧协联赛程（`scripts/europe_build.py`：Transfermarkt 公开数据集到 2025/26，本赛季用 OpenLigaDB），特征是联赛前 5 天内踢过欧战、后 4 天内要踢欧战（是否淘汰赛）、算上欧战的休息天数（`goal_glm.europe_features`，`FeatureBuilder(europe=...)`）。描述统计（德甲 2012/13 至今）：刚踢完欧战的联赛，球队比博彩公司赛前预期平均少拿 0.075 分（区间 −0.16 到 +0.01），前后都夹着欧战的少拿约 0.11 分；马上要踢欧战（包括淘汰赛）的联赛看不出留力。加进模型后，德甲胜平负、大小球、双进的对数损失变化都在 0.001 以内，欧战前后那 249 场也没有改善；Polymarket 上双进 + 单队进球反而略差。`python scripts/europe_build.py && python scripts/europe_bt.py` 可以复现。

**伤停怎么量化（2026-12-08 校准）**：用 Transfermarkt 公开数据集里德甲 2012/13–2025/26 的首发名单，找出每场「近 10 场首发 ≥ 6 场、这场完全不在名单」的常规首发，按位置份额 × 首发率算进攻、防守损失，再用泊松回归（偏置 = 预期进球）估计影响。相对现用模型：每单位进攻损失 −0.24（±0.10）、对手每单位防守损失 +0.33（±0.11），连续缺阵 2–4 场的和刚缺阵的差不多；相对开赛前几天的博彩赔率还剩 −0.16 / +0.25，相对收盘赔率只剩 −0.08 / +0.13（不显著）。也就是说：市场到开球时基本已经把伤停算进去了，额外胜率只可能来自比市场更早知道。管线里替补系数默认 0.6，所以把 k_att 定为 0.6、k_def 定为 0.85（`adjustments.availability`）。复现：`/home/claude/work/absence_calib.py`（需要先下载 Transfermarkt 的 games、game_lineups）。

**新闻有没有领先市场**：每次扫描把主要盘口「伤停和新闻修正前 / 后」的模型概率和当时的 Polymarket 买卖价记进 `data/paper/news_moves.csv`，报告里统计修正 ≥ 2 个百分点的结果，之后市场有多少往我们修正的方向走（`paper.news_moves_summary`）。

**AI 读新闻的校验**：证据句必须能在原文里找到；德甲球员名必须对得上名单（football-data.org + LigaInsider）。德乙没有免费名单，所以大模型还要标出每个球员属于哪队（`player_team`：本队 / 对手 / 别队 / 看不出），对手和别队的一律拒收。这一条是 12-09 补的：之前达姆施塔特 Smit 的停赛、圣保利 Eric Smith 的伤都被算成了赫塔的缺阵。另外短姓氏（≤ 5 个字母）只认完全相同，免得 Smit 和 Smith 并成一个人。改了提示词或校验规则时把 `extractor.EXTRACT_VERSION` 加 1，旧的读取缓存就会作废。队医、教练等工作人员的停赛不算球员缺阵（`extractor.is_staff`：名字带 Dr. 头衔，或说明里写明队医 / 非球员；12-11 卡尔斯鲁厄队医曾被记成中场）。这一条在读取结果之后判断，不用作废缓存。大模型的 player_team 也会标错（12-12 又把达姆施塔特的 Smit 标成赫塔「本队」），所以每场读完新闻后还有一道不靠大模型的核对（`extractor.drop_opponent_players`）：新闻给本队记的缺阵，如果这名球员在对手的名单或对手的非新闻缺阵（DFB 停赛、LigaInsider）里、又不在本队名单里，就去掉，并在报告里标出来。

手工补充的优先级最高，适合录入已确认的首发或伤停：

- `data/manual/absences.csv`，列为 `team,player,prob_out,reason,position`。`prob_out=0` 表示确认可出场。
- `data/manual/players.csv`，列为 `team,player,position,quality,start_rate,att_share`。

## 4. 调参与回测

```bash
python scripts/tune.py --leagues BL1 --start 2022-08-01 --end 2024-06-30      # 半衰期 × κ × xG 权重网格（训练期）
python scripts/backtest.py --start 2024-08-01 --end 2026-12-06 --w-grid 0.1 0.2 0.35 0.5   # 测试期只看一次
```

回测比较四种概率：纯模型、赛前赔率去水（下注时可见）、收盘赔率去水（只作基准）、模型与赛前赔率按不同权重融合。融合只用赛前赔率，避免用到未来信息。模拟下注按赛前 Pinnacle 赔率成交，用收盘赔率算 CLV。

2026-12-07 在服务器上的结果（训练期 2022/23–2023/24，测试期 2024/25 至 2026-12-06）：

| 联赛 · 区间 | 场次 | 模型 RPS | 赛前赔率 RPS | 收盘赔率 RPS | 融合 10% RPS |
| --- | --- | --- | --- | --- | --- |
| 德甲 · 训练 | 612 | 0.1989 | 0.1943 | 0.1944 | 0.1944 |
| 德乙 · 训练 | 594 | 0.2175 | 0.2157 | 0.2151 | 0.2158 |
| 德甲 · 测试 | 711 | 0.2040 | 0.1973 | 0.1971 | 0.1978 |
| 德乙 · 测试 | 729 | 0.2209 | 0.2165 | 0.2171 | 0.2168 |

结论：只用公开数据的 DC 模型赢不了 Pinnacle（测试期纯模型按赛前赔率下注，CLV 约 −5% 到 −7%）。2026-12-08 换成特征进球回归后，德甲测试期胜平负对数损失 0.998 → 0.986、大小球 0.652 → 0.643（Pinnacle 0.974 / 0.639），差距缩小约一半。

对照 Polymarket 自己的历史价格（`scripts/pm_history.py` 下载、`scripts/pm_eval.py` 评估，2025/26 至今约 720 场）：胜平负、让球上 Polymarket 更准；双方都进球、单队进球数上模型更准，开球前约 24 小时按「模型 EV ≥ 8%」只买这两类，399 注（199 场）收益率 +27.6%（95% 区间 +7% 到 +48%），离开球越近越弱。尚未证实，报告里单列为「试验性」清单。

模型和赛前赔率相差 ≥ 8 个百分点（报告里标 ⚠）时谁更准（2024/25 至今，约 1200 个盘口）：胜平负和单队进球数上赔率更准（对数损失差 +0.035、+0.024，区间不含 0），差距几乎全来自有 Pinnacle 赔率的场次（+0.060、+0.047），对市场平均赔率基本打平；双方都进球上模型略好但不显著。所以 ⚠ 多半提示模型可能漏了信息，胜平负上尤其如此。

模型概率区间（edge.q_min / q_max，默认 35%–65%，用户 12-08 决定）：正式建议、试验性清单、挂单参考都只保留模型概率在区间内的结果。回测里这条规则对双进、单队进球不利（只留区间内 186 注 +20%，不过滤 399 注 +28%，主要是剔掉了模型概率 20%–35% 那一档的 99 注 +55%），对胜平负能少亏但仍亏；纸面记录照样记下区间外的单，用来对照。

纸面记录：每次扫描把开球前 16–34 小时第一次进入试验性清单的结果按当时卖一加手续费记 1 个单位（`data/paper/experimental.csv`，只记账不下单），之后的扫描更新报价算 CLV，比赛结束后自动用 OpenLigaDB 比分结算；`python scripts/paper_settle.py` 可手动结算并看汇总（最后附「新闻有没有领先市场」的统计）。

- **结算**：开球已过 105 分钟才结算（数据源早早把比赛标成已结束也不结算），按实际开球时间算；赛果在「原定开球前 6 小时」到「Polymarket 的截止时间（原定日期美东 +2 天 23:59）」之间找，次日补赛也能结算。每次结算都向 Polymarket 查一次结算结果写进 `pm_payout`，和我们按 OpenLigaDB 比分算的结果不一致时运行状态里告警（12-21 起，F2）。开球已过 36 小时还没有赛果的（可能延期 / 取消 / 腰斩）：`settle.pm_fallback: true`（默认，用户 12-14 同意 D4）时按 Polymarket 的结算结果结算——50-50 时每份兑 0.5、按 win=0.5 记（`settle_src=pm_5050`），0 / 1 照记（`pm`）；没有结果或开关关着就保持未结算，报告里列为「超时未结算」。命中率不算 50-50 的注。
- **CLV**（12-14 起）：只认有效的收盘报价——开球前 3 小时内最后一次买卖双边都有、价差 ≤ 0.10 的报价（`close_bid` / `close_ask` / `close_hrs`）；取不到的注 CLV 为空，不进平均。某次扫描没取到报价不会覆盖之前的报价。汇总同时给三种口径：**净 CLV**（收盘中间价 / 含费成本 − 1，第一关看的口径；市场不动时就是 −4% 到 −7%，因为手续费和价差是真要付的）、毛 CLV（收盘中间价 / 入场卖一 − 1，不含手续费，只作对照）、收盘中间价比入场中间价的变动。
- **新列**（12-14 起，旧行由 `scripts/migrate_paper_20261214.py` 补齐）：`scan_time`（扫描开始时间）、`entry_bid`（入场时的买一）、`close_bid`、`close_ask`、`close_hrs`、`ref_book`（参考赔率来源：pinnacle / fdcouk_avg …，旧行为空）、`model_kind`（glm / dc）、`inputs`（当时的输入状态，格式 `odds=<参考来源|none>;li=<ok|fail|na|off>;news=<ok|partial|fail|off>;book=<book|gamma>`）、`ruleset`（规则版本，见 `blpoly/__init__.py` 的 `RULESET`：1 = 12-14 及以前，2 = 第一批修复上线之后）。汇总按「和参考差距大（⚠，再按 Pinnacle / 市场平均分开）/ 差距不大 / 没有参考赔率」和规则版本分别给注数和收益率。12-21 起再追加 `settle_src`、`pm_payout`（F2）、`quote_src`、`ask_size`、`depth_usd`（F14）、`q_base`、`ev_base`（O1：不带任何调整层的特征模型概率和按它算的 EV），旧行由 `scripts/migrate_paper_batch2.py` 补齐；`RULESET` 3 = 第二批上线之后。

**模拟账户**（`blpoly/sim.py`，`config.yaml` 的 `sim` 段，记录在 `data/paper/sim_trades.csv`；用户 12-13 决定 5000 元起步）：按试验性清单的规则（双进 / 单队进球、模型概率 35%–65%、含费 EV ≥ 8%），开球前 34 小时内第一次出现就下模拟单；金额 = 1/4 凯利 × 本金（起始本金 + 已结算盈亏），单注 ≤ 2%、单场 ≤ 5%、单日 ≤ 15%，不超过可用现金，不足 20 元不下；沿卖单只吃含费 EV 仍 ≥ 8% 的档位，挂单不够就部分成交；1 USDC 按 `fx`（默认 6.75）元换算；赛后用 OpenLigaDB 比分自动结算。报告里有「模拟账户」一节。只记账，不下单。纸面记录仍是转正检验用的干净样本。12-14 起 CSV 追加 `scan_time`、`ref_book`、`model_kind`、`inputs`、`ruleset` 五列，汇总里多两行：已结算按参考赔率分组、按规则版本分组；结算规则（105 分钟、Polymarket 核对和兜底、超时未结算）和纸面记录相同。12-21 起追加 `settle_src`、`pm_payout`、`quote_src`、`q_base`。另有四个开关（F21，用户还没定，默认全部保持现状）：`sim.day_cap_basis`（单日上限的「日」：beijing_date 现状 / kickoff_date 开球的柏林日期 / rolling_24h）、`skip_opposite_side`（同一盘口反面已有未结算注时不下）、`min_shares`（最小成交份数，建议 5）、`kelly_on_fill`（按成交均价重算凯利）。

**转正标准**（用户 12-13 同意，第一关 2026-12-23 收紧）：第一关，35%–65% 区间内的纸面记录累计 ≥ 50 注、其中八成以上有有效收盘价、平均净 CLV ≥ 0（12-14 定的是毛 CLV；毛的为正时照样会亏，所以改看净的）；第二关，累计 ≥ 200 注、收益率 95% 区间下限 > 0，且利润不能全靠 ⚠ 项。两关都过才把试验性清单转成正式推荐（小注起步）。12-21 起报告的纸面记录一节和 `paper_settle.py` 末尾有「转正两道关」一小节（F16）：只算现行规则（`RULESET`）、区间内、特征模型、已结算的注，旧规则下的注不算；收益率的 95% 区间按场聚类（同一场的几注高度相关）；第二关的区间判定只在 200 / 300 / 400 / 600 注这几个检查点有效（用户还没定，先每次都显示并注明）；「利润不能全靠 ⚠ 项」还没有可执行的定义，只列三组数字、不下结论。

**影子账本**（12-21 起，O1，`data/paper/shadow.csv`，不产生任何建议）：`paper.shadow_variants`（默认 `[]` 关闭；审核方案建议打开 `[base, ref]`，部署清单里写进了本机配置）里的每个变体，用和纸面记录完全相同的规则选单、记报价、结算、算 CLV，只换概率来源：`base` = 不带任何调整层的特征模型（回测里验证过的那个），`ref` = 参考赔率推算的概率。用来回答「调整层是帮了忙还是添了乱」「在这两类盘口上模型和博彩公司谁更准」。报告最后有「影子账本」一节。

**新闻有没有领先市场**（12-21 起，F22）：记录改写进 `data/paper/news_moves_v2.csv`（多了 `kind` / `line` / `team` / `negate`；旧的 `news_moves.csv` 只读），统计时每个盘口只算一侧、先按场平均，报「N 场里 M 场往我们这边走」。

扫描时点（12-08 起）：每批比赛扫三次——开球前约 24 小时（纸面记录在这次记账）、约 6 小时（比赛日当天，抓赛前发布会、训练和预计首发报道；开球时间相近的几批合并跑，`--kickoff-within 9`）、1 小时（`--kickoff-within 2`）。The Odds API 每次运行每个联赛用 2 个额度，只涉及一个联赛时加 `--leagues BL1` 或 `--leagues BL2`。

早先以锐利赔率为锚时，优势主要来自两处：Polymarket 价格偏离锐利盘口推出的公平价（尤其是让球、单队大小、双进这类衍生盘），以及赔率还没反映的新消息。融合后的双进概率校准良好（德甲预测均值 59.0%，实际 59.8%）。

## 5. 下单（可选）

```bash
python scripts/place_orders.py reports/20261212_1930_recommendations.csv          # dry-run，只记录
pip install py-clob-client-v2
python scripts/place_orders.py reports/20261212_1930_recommendations.csv --live   # 逐笔输入 yes 确认
```

真实下单需要 `POLY_PRIVATE_KEY`、`POLY_FUNDER`、`POLY_SIGNATURE_TYPE`。Polymarket 的交易 SDK 与签名方式会更新，请对照 docs.polymarket.com 的最新 Quickstart。私钥只放在本机 `.env`，不要提交到任何仓库。

12-14 起的闸门（审核方案 F19）：只有命令行带 `--live`、并且配置（`--config`，默认 `config.yaml`）里 `polymarket.dry_run` 明确写成 `false` 时才真实下单，否则仍是 dry-run 并打印原因；真实下单前逐笔检查建议文件是 30 分钟以内生成的、比赛还没开球、重新取的订单簿卖一不高于限价，任何一条不满足就跳过；地区检查只有明确返回「没被限制」才继续（接口出错、没有这个字段都当作被限制）。建议 CSV 末尾多了 `tick`、`min_size`、`neg_risk` 三列，下单时照用。**这条路径没有在真实账户上验证过。**

## 6. 目录

```
blpoly/
  model/       score_matrix 比分矩阵 · markets 五类盘口 · dixon_coles 拟合 · market_implied 赔率反推 · ensemble 融合与修正
  features/    availability 伤停阵容强度 · discipline 红黄牌 · schedule_form 休息天数与状态
  news/        sources RSS 采集过滤 · llm_client OpenAI 兼容客户端 · extractor 抽取与证据校验 · cache 按文章缓存
  polymarket/  gamma 盘口发现与解析 · clob 订单簿 · trader 下单（默认 dry-run）
  betting/     edge 手续费/EV/门槛 · kelly 分数凯利与同场联合凯利
  backtest/    walkforward 滚动回测
  data/        football_data_uk · openligadb · pokal 德国杯 · ligainsider 德甲缺阵名单 · football_data_org · odds_api · dfb · xg · api_football · understat
  pipeline.py  比赛日计算主流程（纯计算，可离线测试）
  paper.py · sim.py   纸面记录 · 模拟账户
  settle.py    纸面记录和模拟账户共用的结算规则（105 分钟、Polymarket 截止时间和 50-50 兜底、超时未结算）
  httputil.py  带重试的 HTTP 请求（OpenLigaDB / Gamma / CLOB）
  iosafe.py    文件锁 · 原子写 · 滚动备份
  logutil.py   日志 / 报告脱敏
  runstatus.py 报告顶部的「本次运行状态」
scripts/       demo_offline · fetch_history · run_matchday · tune · backtest · eval_rules · experiments · ml_model · pm_history · pm_eval · paper_settle · german_bt · german_eval · europe_build · europe_bt · check_keys · place_orders · find_polymarket_tags · migrate_paper_20261214 / migrate_paper_batch2（一次性迁移）
tests/         303 个测试（含比赛日脚本的离线端到端测试；conftest.py 自动禁网、清空 key、不读 .env）
```

## 7. 真实接口联调记录（2026-12-07，服务器）

1. **Polymarket**：德甲标签 `1494`（代码 `bun`）、德乙标签 `102864`（代码 `bl2`）。每场 70 个结果代币，五类盘口齐全。服务器所在地被 Polymarket 地区限制，只能出建议，下单要在你自己所在地进行。
2. **API-Football**：免费档不含 2026/27 赛季；本次运行时账号显示被停用。工具会自动跳过，停赛用 DFB 官网，伤病靠新闻抽取，德甲名单改用 football-data.org。
3. **Understat**：从服务器访问被拦，已默认关闭，xG 用射门代理（德甲、德乙 CSV 都有射门列）。
4. **RSS**：kicker 德甲/德乙、Sport Bild、bundesliga.com 都可用；Google News RSS 按队名检索可用。2026-12-08 又加了 kicker 36 支球队的专属 feed（newsfeed.kicker.de/team/…，一般几小时内就有新稿）、sportschau 德甲/德乙、transfermarkt、t-online、n-tv、90min、bundesliga.com 德语版，以及只写一支队的地方报纸栏目（tz 拜仁、ruhr24 多特、deichstube 不来梅）。sport1、zeit.de、www.kicker.de 网页从服务器访问被拦（403），不用。
5. **LigaInsider**（德甲，网页）：编辑维护的每队「下一场缺阵名单」（原因、已缺阵多久）和「预计首发」（带伤标记），再取缺阵球员页的本赛季首发占比。缺阵按首发率加权进模型；取不到首发率时按已缺阵天数打折（约 10 周降到 0.2）。德乙没有覆盖。
5. **football-data.co.uk**：2025/26 赛季中段起不再提供 Pinnacle 赔率列，回测自动改用市场平均赔率。

## 8. 风险提示

工具只计算概率和期望值，不保证盈利。体育盘吃单手续费在 50% 价位约为成交额的 2.5%，会吃掉大部分小优势。建议先纸面交易至少 200 注，确认 CLV 为正后再投入小额资金。请自行确认所在地对预测市场和加密资产的法律要求。
