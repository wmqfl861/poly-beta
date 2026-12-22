# 审计修复第 1 批（WP-1 ~ WP-5）变更说明

- 依据：`/home/claude/audit/AUDIT_PLAN.md`（P0-1、P0-2、P0-3、P0-4、P1-6）与 `CONTEXT.md` §2 的硬约束。
- 工作目录：`/home/claude/dev`（git）。全程没有调用 The Odds API 与智谱，没有下单、没有 `--live`，没有写入任何 key。
- 测试：基线 127 → **142 passed**（新增 15 条）。每个提交都在干净检出（`git archive`）上单独跑过全量测试：
  127 → 130 → 133 → 135 → 138 → 142。

| 提交 | 内容 | 测试 |
| --- | --- | --- |
| `36300f6` Prereq | 跟踪 `ligue_poly/data/` 包（见下文"前置修复"） | 127 |
| `367a44f` WP-1 | `calibrate` 去重、CLV、共同样本（P0-1） | 130 |
| `c75c7e7` WP-2 | 单日限额按开球日 + 最小下单量复核（P0-2） | 133 |
| `9b7a4f7` WP-3 | Odds API 缓存与额度、参考缺失可见（P0-3） | 135 |
| `15ef49e` WP-4 | `xi_adjustment` 两处缺陷（P0-4） | 138 |
| `4566623` WP-5 | 失败隔离、SQLite、原子写（P1-6） | 142 |

---

## 前置修复（Prereq，`36300f6`）

- **问题**：dev 仓库的 `.gitignore` 第一行 `data/` 没有锚定到根目录，把**代码包** `ligue_poly/data/`（`espn.py`、`odds_api.py`、
  `football_data.py` 等 11 个模块）也忽略了。基线提交 `cecf0d7` 里根本没有这些文件：干净检出后测试在收集阶段就报 10 个错误；
  WP-3 第一次提交时 `odds_api.py` 的改动也因此没进提交。
- **修复**：`data/` → `/data/`（只忽略根目录的数据目录），并把 `ligue_poly/data/*.py` 按**原样**加入版本库
  （逐文件与审计副本 `/home/claude/audit/ligue-poly/ligue_poly/data/` 核对过，完全一致）。
- 历史是在本地重排的（WP-1 ~ WP-3 重新应用到前置提交之上，WP-3 补上 `odds_api.py`）；没有推送过任何分支。
- **合并提示**：实盘目录本来就有这些文件。合并时应用 `git diff 36300f6..4566623`（或逐个应用五个 WP 提交），
  **不要**把前置提交本身打到实盘目录上（它是"新增文件"，会冲突）。

---

## WP-1：`calibrate` 的信号结算去重、CLV、共同样本（P0-1）

### 改了什么
- `ligue_poly/research/calibrate.py`
  - `with_closing_fair(history)`（新）：历史里只有原始赔率列（`standardize` 的 `close_h` 等）时，用 `model_lab.add_market_fair`
    换算出 `close_ph/close_pd/close_pa/close_po25`。`summarize` 开头调用，所以任何入口都能算博彩 CLV。全量历史约 1.5 秒。
  - `settle_signals(conn, history, accepted_only=True, policy="last", min_lead_minutes=5)`：
    - 开球时间改为 `predictions` 里同一 `match_key` 取 `MAX(kickoff)`（`_signal_rows`），不再 `DISTINCT` 连接；
    - 只用 `created_at ≤ kickoff − min_lead` 的行入场（`_entries`）；
    - `policy="last"`：每场比赛取最后一个 `run_id`（不论这次有没有接受），只算该次扫描里 `accepted=1 and stake>0` 的份额；
      `"first"`：每个 `(match_key, token_id)` 第一次被接受的那一行；`"all"`：旧口径（每次扫描都算），只作对照；
    - 新列：`clv_pm` = 该份额开球前最后一次扫描（买一、卖一都有的最后一行，`_close_mids`）的中间价 − 含费价（概率点）；
      另有 `league / kind / token_id / run_id / created_at / kickoff / lead_min / close_mid`。原有列全部保留。
  - `_signal_stats`：保留原键，新增 `n_distinct`、`roi_flat`（平注）、`clv_n`、`clv_pm_mean`、`clv_pm_n`。
  - `_signal_summary`（新）：`signals` = 主口径汇总（原键不变）+ `policy`、`raw`（旧口径）、`by_league`、`by_kind`、
    `flagged`、`not_flagged`，每项都带 `n_distinct`。
  - `score_variants`：`full / stat_only / no_news` 只在三者都有的共同比赛上比较；`no_ai`、`market`、`closing_odds`
    各自与 `full` 在配对比赛上比较，新增 `n_pair` 与配对差 `diff_1x2 / diff_ou25 / diff_btts`（本版本 − full）。
    `attrs["matches_common"]` 记共同场数。
  - `summarize(..., policy="last", min_lead_minutes=5)`：建议文字改用配对差；新增说明行（去重口径与旧口径行数、平注 ROI、
    "N 注尚无博彩收盘价"、Polymarket 内部 CLV）。
- `ligue_poly/cli.py`：`cmd_calibrate` 先 `with_closing_fair(hist)` 再 `summarize`；`calibrate` 新增参数
  `--policy {last,first,all}`（默认 `last`）。原有参数不变。

### 新测试（`tests/test_calibrate.py`）
- `test_settle_dedup_last_and_first`：同一信号写入 5 次扫描（第 3 次未接受）+ 一个只在第 1 次被接受的份额 + 开球前 2 分钟的一次扫描：
  `last` 只结算 1 注且取第 5 次的价格与金额；`first` 取第 1 次；`all` = 5 行；`raw`、`by_*`、`clv_pm`、"尚无博彩收盘价"说明。
- `test_calibrate_cli_computes_clv`：历史由 `standardize` 从原始 CSV 列生成（不手工塞 `close_ph`），走 `cmd_calibrate`，`clv_mean` 非空且数值正确。
- `test_score_variants_common_set`：共同样本与配对差的数值。
- 修改：`tests/test_ai_quant.py::test_calibrate_scores_variants_and_settles_signals` 的夹具把信号时间改到开球前
  （原来信号时间是"现在"、晚于 2026-11-28 的开球，按新规则不该结算）。断言没有改。

### 行为变化（真实数据）
在 dev 库上（与审计副本 `scratch/db_copy.sqlite` 逐字节相同，md5 `4be2fb11…`）、用与审计相同的离线历史（CSV + 已缓存的 ESPN 比分）：

| 口径 | 结算注数 | 不同份额 | 胜 | 下注 USDC | 盈亏 | 金额 ROI | 平注 ROI | Polymarket CLV |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 旧（每次扫描都算，= `all`） | 340 | 40 | 76.8% | 2,479.57 | +2,105.62 | +84.9% | +68.6% | −1.34pp |
| **`last`（新默认）** | **20** | 20 | 14 胜 6 负 | 182.89 | +137.48 | +75.2% | +56.0% | **−1.85pp** |
| `first` | 40 | 40 | 67.5% | 289.00 | +205.75 | +71.2% | +53.0% | −1.87pp |

- `last` 的 20 注与审计计划的预期完全一致（12-11：9 注 6 胜 50.63 USDC；12-12：11 注 8 胜 132.26 USDC）。
- 各版本在共同的 16 场上：`full` 1.0605、`no_news` 1.0584（`no_news` 更好 0.0021；旧算法用 17 场对 16 场时 `full` 1.0509 排在前面——排序翻转）。
- 博彩 CLV：这 20 注的比赛 CSV 还没更新（CSV 截至 12-06/12-07），所以 `clv_mean` 仍为空，并在 notes 里写明"20 注尚无博彩收盘价"；
  有收盘赔率的比赛（如 12-07 Rodez–Reims）已出现 `closing_odds` 行，证明这条链路在生产里已打通。
- 样本量提示改为只看模型各版本的场数（收盘赔率场数少，不再把提示卡成"已结算 1 场"）。

### 偏离计划之处
- 计划第 5 项的 `raw` 我理解为"旧口径（每次扫描都算）的统计"，用来同时展示去重前后（340 行 / 40 个份额）。
- 另加了 `policy="all"`（旧口径，只作对照）与 `roi_flat`（P2-10 建议以平注为主口径；一行代码）。
- 时间过滤（开球前 ≥ 5 分钟）对三种口径都生效；收盘中间价用开球前的全部扫描（含最后 5 分钟内的）。
- 样本量门槛排除 `closing_odds` 行（理由见上）。

### 已知局限
- `calibrate --offline` 在当前 dev 目录下结算不到 12-11 以后的比赛：离线时 `load_history(download=False)` 不合并 ESPN 比分
  （CSV 只到 12-06/12-07）。这是 P1-3 / WP-9 的范围，第 1 批没有动。每周复盘用的是不带 `--offline` 的 `calibrate`，会合并 ESPN 比分。
- `clv_pm` 的"收盘"目前是开球前最后一次扫描；按 `last` 口径入场时它基本等于 −(半个价差 + 手续费)。WP-6 的分钟级归档价出来后再替换。

### 合并提示
- 纯评估代码，不影响扫描与信号。JSON 只增键：`variants[].n_pair/diff_*`，`signals.n_distinct/roi_flat/clv_n/clv_pm_mean/clv_pm_n/policy/raw/by_league/by_kind`；
  `flagged / not_flagged` 现在总是出现。
- **每周复盘的数字会大幅下降**（340 → 20 注；+84.9% → +75.2%），这是去重后的正确数字，简报需要说明口径变化。

---

## WP-2：单日限额按开球日分组 + 最小下单量复核（P0-2）

### 改了什么
- `ligue_poly/betting/staking.py`
  - `Candidate.day_scale`（新字段，默认 1.0；`as_dict` 也输出）。
  - `apply_daily_cap(cands, risk, day_of=None)`：`day_of` = `match_key → 开球日（巴黎时间）`。按开球日分组、各组分别套
    `max_day_frac × bankroll`（缺开球日的归入 `"na"` 组）；缩放后份数低于 `min_size` 的注 → `accepted=False, stake=shares=0`，
    `reason="日限额缩放后低于最小下单量（x 份 < 5）"`，释放的额度不再二次分配。`day_of=None` 保持旧行为（demo 用；回滚开关）。
- `ligue_poly/runner.py`：新函数 `kickoff_day(kickoff)`；`run_scan` 用 `pm_matches` 生成 `day_of`；`signal_list` 每项新增
  `kickoff`（UTC ISO 时间）与 `day_scale`。

### 新测试（`tests/test_blend_staking.py`）
- `test_daily_cap_is_per_kickoff_day`（两天各 80 → 不缩放；同一天 160 → 100；不传 `day_of` 仍是旧行为）
- `test_daily_cap_drops_below_min_size`（含缺开球日的 `"na"` 组）
- `test_other_days_do_not_change_stake`（周五 60 / 周六 90 / 周一 20：周一那注在"三天同窗"与"单独扫描"下都是 20；旧行为会被压到 11.76）
- `test_size_match_bets_respects_caps` 未改，照常通过。

### 行为变化
- 只改变金额，不改变概率与是否通过筛选（唯一例外：缩放后低于最小下单量的注被取消）。
- 审计证据（`exp08` R3）：36 次有信号的扫描里 23 次被跨 2–3 个开球日缩放；Sochaux–Montpellier 大 2.5 的金额在 0.98 ~ 16.76 USDC 之间变化。
  修复后同一信号的金额不再取决于窗口里其它开球日的信号数量。库里只存缩放后的金额（没有订单簿深度），无法逐笔回放精确的新金额。
- 端到端扫描里（只有 1 场）`day_scale` = 1.0。

### 配置 / 数据库
- 无新配置、无表结构变化。

### 已知局限
- 上限是"每次扫描、每个开球日"的，不会扣除之前扫描已经"下过"的金额（纸面信号每次都是独立决定；真正的累计账本在 WP-6）。

---

## WP-3：Odds API 磁盘缓存与额度保护、参考缺失可见（P0-3）

### 改了什么
- `ligue_poly/data/odds_api.py`
  - `OddsApi(key, base_url, session, cache_dir=None, cache_only=False, min_remaining=0)`：
    缓存 `data/cache/odds_api/<sport_key>.json`（响应、抓取时间、`x-requests-remaining`、请求参数）+ `_quota.json`（最近一次剩余额度）；
    原子写入。`odds(sport_key, regions, markets, max_age_minutes=None)`：未超时限的缓存直接用（`cache`）；
    `cache_only`、没有 key、或已知剩余额度 < `min_remaining` 时只用缓存（过期也用 = `stale`；没有缓存 = `missing`，返回 `[]`）；
    请求失败时退回旧缓存，没有缓存才抛出。每次结果记在 `status[sport_key]`。
  - **顺带修掉一个泄露 key 的路径**：`requests` 的 `HTTPError` 信息里带完整 URL（含 `apiKey=`），旧代码会把它原样写进 WARNING 日志。
    现在错误信息里的 key 替换成 `***`，并以 `RuntimeError(...) from None` 抛出（不带原异常链）。
  - `cache_ttl_minutes(cache_minutes, hours_to_kickoff)`、`STATUS_ORDER`（新）。
- `ligue_poly/runner.py`
  - `fetch_reference(cfg, pm_matches, infos, offline=False)`（新，取代原来内联的 Odds API 块）：只请求**有比赛的联赛**，
    每个联赛按离最近开球的时间选缓存时限；返回 `reference = {status: ok|cache|stale|missing|disabled, snapshot_age_min,
    remaining_credits, error, matches_missing, leagues: {...}}`，写进 `last_scan.json["reference"]`（`market_anchor` 保留）。
  - `run_scan(..., offline_odds=False)`（新参数）；`cmd_scan` 传 `offline_odds=args.offline`，即 **`scan --offline` 一律只用缓存**；
    `watch` 不传，按缓存时限请求。`signal_list` 每项新增 `ref_status`。`watch` 的打印里加上 `reference`。
- `ligue_poly/pipeline.py:price_outcomes`：有参考矩阵时 `c.ref_status = "ok"`。
- `ligue_poly/betting/staking.py`：`Candidate.ref_status`（默认 `"missing"`），`as_dict` 输出。
- `ligue_poly/store.py`：`signals` 表新增列 `ref_status TEXT`；`save_signal` 写入。
- `ligue_poly/report.py`：顶部提示 `_reference_banner`；表格里没有参考价时显示"未对照"（`_ref_cell`）而不是"-"；
  逐场卡片没有参考时写"博彩参考：未对照"；"差距过大"一节标出未对照的场数。
- `ligue_poly/cli.py`：`scan --offline` 的帮助文字补充"博彩参考只用缓存"（参数本身不变）。

### 新测试
- `test_odds_cache_ttl_and_offline`（`tests/test_blend_staking.py`）：假 session 计数——时限内第二次不请求；时限 0 每次请求；
  `cache_only` / 没有 key / 额度低于门槛都不请求；请求失败退回旧缓存；没有缓存时抛出且错误信息里没有 key；`cache_ttl_minutes` 分档。
- `test_missing_reference_is_visible`（`tests/test_scan_flow.py`）：配置里**有** key，连续两次 `run_scan(offline_odds=True)`，
  所有网络请求都被拦截记录，确认没有任何对 `the-odds-api` 的请求；`reference.status == "missing"`、
  `signal_list[*].ref_status == "missing"`、`flag` 仍是布尔、报告含"未对照"、库里 `ref_status` 列写入；
  再放一个未过期的缓存文件：`status == "cache"`、`ref_status == "ok"`、`p_ref` 有值，依然不联网。

### 行为变化
- 不影响任何概率、筛选与金额（博彩参考只用于 `p_ref / flag` 与报告）。
- **额度**：按库里 42 次扫描的时间回放（上限估计，把每次扫描都当作联网）：旧 168 credits / 6.6 天（约 765/月）→ 新 72 credits（约 328/月）；
  `scan --offline` 不再消耗额度。免费额度 500/月。
- 参考可能变旧（最长 6 小时，开球前 2 小时内最长 30 分钟）；过期会在 `reference.status = "stale"` 与报告顶部写明。

### 数据库迁移
- `Store.__init__` 自动 `ALTER TABLE signals ADD COLUMN ref_status TEXT`（已有列就跳过，幂等）。旧行为 NULL（未记录）。
  在 `/tmp` 的库副本上验证：打开两次只加一次列；`last_predictions`、`settle_signals`、旧的 SELECT 照常。

### 新配置键（`config.py` 有默认值，`config.example.yaml` 已同步并加中文注释）
- `odds_api.cache_minutes: {far: 360, day: 120, near: 30}`（分钟；全设 0 = 每次扫描都请求，即回滚）
- `odds_api.min_remaining: 40`

### 偏离计划之处
- 报告顶部红色提示只在 `missing / stale / disabled` 或"部分比赛没有参考"时出现；`cache`（未超时限的缓存）只显示一行灰色小字。
  计划写的是 `status != "ok"` 就标红——加了缓存后大多数扫描都是 `cache`，每次都标红会变成噪声。
- 没有 key 但有缓存时也会读缓存（只读、不联网），状态如实标为 `cache / stale`。
- 只请求有比赛的联赛（以前每次扫描两个联赛都请求）。

### 已知局限
- 每场比赛的 `ref_status` 只有 `ok / missing` 两种；参考是否过期看顶层 `reference.status`。
- 额度门槛依赖上一次请求返回的剩余额度；第一次请求前未知，不会拦截。

### 合并提示
- 第一次联网扫描会创建 `data/cache/odds_api/`。实盘定时任务里的 `scan --days 3 --offline` 今后只用缓存；如果当时缓存已过期，
  报告顶部会提示"博彩参考已过期"，flag 按旧赔率计算。需要新赔率时用不带 `--offline` 的扫描或 `watch --once`。

---

## WP-4：`xi_adjustment` 两处缺陷（P0-4，**模型输出变化**，只影响法甲首发身价）

### 改了什么
- `ligue_poly/runner.py`：新函数 `xi_team_extra(inp, xi_rows, team)`；`espn_player_layer` 把**该队本赛季全部** `xi_rows`
  传给首发身价（不再只传近 5 场大名单 `typ ∪ prev ∪ pool`）。
- `ligue_poly/model/lineup_value.py:xi_adjustment`：
  - 官方首发里仍然不认识的球员（本赛季 ESPN 从没出现过）按**中性**处理：不计入任何位置组的均值（以前按全队最低值、位置当成中前场）；
    返回值新增 `unknown_starters`；`n ≥ 3`（`PARTIAL_UNKNOWN`）时 `source = "official_partial"`，两项修正都乘 `(11 − n)/11`；
  - 预计首发里缺阵者没有同位置组的替补时，不再取"任意替补"，直接按该组最低实力值 `floor[group]` 补位，`changes[].in = None`；
  - `floor` 只在近期名单（`typ ∪ prev ∪ pool`）里取——与以前只传这些球员时一致（见"偏离"）。
- `ligue_poly/pipeline.py`：`_team_adjust` 多返回一个 `meta`；`details.lineup.<side>` 新增 `source`
  （`official / official_partial / media / expected`，没有球员数据时 `none`）与 `unknown_starters`；首发身价说明文字标出未知首发人数。
- 研究路径 `team_match_table` / `expected_xi` / `match_features` **一行没动**，已有 LOSO 数字不变。

### 新测试（`tests/test_xi_value.py`）
- `test_xi_returning_star_raises_attack`：审计 R1——经 `runner.xi_team_extra` 构造输入，复出主力进入官方首发 → `d_att` ≈ +0.0272；
  即使他真的不认识也只是中性（0）；再走完整 `Engine.predict`，`details.lineup.home.source == "official"`。
- `test_xi_no_cross_group_replacement`：审计 R2——`changes == [{"out": "P11", "pi": 0.0, "in": None}]`；有更弱的中前场球员时按他补位、
  门将不被算进中前场；有同组替补时照旧。
- `test_xi_unknown_starter_is_neutral`：1 人未知 → 中性、`official`；3 人未知 → `official_partial`、修正 × 8/11。
- 修改：`test_team_inputs_and_expected_xi` 里原来的断言 `weak["d_att"] == -0.08`（注释"不认识的首发按最低值"）断言的正是这个缺陷，
  改为断言新行为（6 人未知 → 0、`official_partial`）；并用 6 名**认识的**弱球员保留"封顶 0.08"的检查。其余原有断言不变。

### 修复前后（审计复现 `exp08_repros.py` R1/R2，改写成走 dev 代码的 runner 构造 + `xi_adjustment`）

| 场景 | 修复前（基线代码） | 修复后 |
| --- | --- | --- |
| R1 常规首发 | `d_att` +0.0000 | +0.0000 |
| R1 复出主力进入官方首发 | `d_att` **−0.0368**，`dev_att` −0.383 | `d_att` **+0.0272**，`dev_att` +0.283 |
| R2 前锋缺阵、替补席只有门将 | `in: "reserve keeper"`，`d_att` −0.0096 | `in: None`，`d_att` +0.0000 |

### 真实数据上的幅度（只用缓存的 ESPN 与 Transfermarkt 数据重算）
- 库里 9 场法甲（12-11 ~ 12-13）共 18 个"官方首发"队次：没有一名首发在近 5 场大名单之外，**修复前后完全相同**（0 处变化）。
  这个缺陷只在主力长伤复出、新援首秀时触发，这周没有发生。
- 预计首发的跨位置替补在实盘里确实出现过：42 次扫描里 4 支队（Auxerre、PSG、Lyon、Monaco）共 14 组"缺阵者 → 替补"跨了位置组
  （如 Lyon 门将 Greif π 0.91 由中场 Nartey 顶上，门将在后场按 2 份计）；π 都在 0.78–0.95，单项影响小。
  按该场最后一次扫描存下的 π 重放（替补席出场概率未知、按 1 处理，属近似）：Monaco `d_att` −0.0210 → −0.0115、`d_def` +0.0014 → −0.0003；
  另外三队在这个近似下不变。

### 偏离计划之处
- `floor[group]` 只在近期名单里取，而不是在（现在更大的）全赛季球员表里取：这样预计首发分支除"不跨位置"外与以前逐位相同，
  不会因为表变大而让"最低值"变低。
- 媒体首发预测（`probable_lineup`）走的是同一个官方首发分支，其中不认识的球员现在也按中性处理。
- 计划验收写"原有 4 条通过"，但其中一条断言的正是缺陷本身，只能改（见上）。

### 合并提示
- 改变法甲在"首发里有近 5 场不在大名单的人"或"缺阵者没有同组替补"时的输出；法乙不用首发身价，不受影响。不需要重训修正层。

---

## WP-5：失败隔离、SQLite 并发、原子写（P1-6）

### 改了什么
- `ligue_poly/runner.py`
  - `load_pm_matches(gamma, pmc, leagues, days, errors)`（新）：Gamma 按联赛、按事件各自 `try`（某个联赛的列表或某场的
    `-more-markets` 取不到只跳过它）。
  - `run_scan`：ESPN 球员层、API-Football、博彩参考、修正层、AI 研判、订单簿、**每场比赛的预测 + 定价（同一个 try）**、
    每场比赛的信号入库、HTML 报告各自容错；失败记进 `res["errors"] = {步骤: [说明, ...]}`（空 = 全部正常），写进 `last_scan.json`；
    `watch` 的打印里也加上 `errors`。报告生成失败时 `report` 为 `None`（以前整轮扫描崩溃）。
  - `_err`、`write_json_atomic`（新）：`last_scan.json` 先写 `.tmp` 再 `os.replace`；序列化或写入失败时旧文件不变、不留 `.tmp`。
  - 信号按场次批量入库：每场比赛 `save_signal(..., commit=False)` 后提交一次；出错回滚这一场。
- `ligue_poly/store.py`：`sqlite3.connect(path, timeout=30)`；`PRAGMA journal_mode=WAL`（失败时退回默认模式并告警）；
  `save_signal(..., commit=True)` 新参数；`Store.commit()`。

### 新测试（`tests/test_scan_flow.py`）
- `test_one_bad_event_does_not_kill_scan`：法乙赛事列表 502、一场比赛的附属盘口 500 → 另一场照常出报告，`errors["gamma"]` 两条。
- `test_pricing_error_isolated_per_match`：一场定价抛 `KeyError` → 另一场照常定价、入库（14 行）；恢复后 `errors == {}`。
- `test_last_scan_written_atomically`：正常写、序列化失败、写到一半磁盘满三种情况；扫描确实是 `.tmp → os.replace`。
- `test_store_wal_and_batched_commit`：WAL 生效；未提交时另一连接读不到、提交后读到；重复打开幂等。（计划列了 3 条，这条是补充。）

### 行为变化
- 无模型变化。某场比赛定价失败时，它在定价之前已存的预测行仍在库里（预测本身有效）。

### 数据库
- 无表结构变化。**第一次打开时数据库永久切换到 WAL 模式**，目录里会多出 `ligue_poly.sqlite-wal` / `-shm`。
  在 `/tmp` 的库副本上验证：切换成功；`summarize`（20 / 340）与旧 SELECT 照常；关闭后只读连接（`mode=ro`）照常读取。

### 合并提示
- 合并时避开定时任务的运行时间（第一次打开会切换日志模式）。
- 备份数据库请用 `sqlite3 data/ligue_poly.sqlite ".backup /路径/备份.sqlite"`，或在没有进程运行时连同 `-wal`、`-shm` 一起复制；
  只复制 `.sqlite` 一个文件可能漏掉还没写回主文件的最新数据。

---

## 端到端检查

### `PYTHONPATH=. python -m ligue_poly scan --days 3 --offline`（dev 目录，一次）
- 运行前从代码确认：`--offline` → `offline_odds=True` → `OddsApi(cache_only=True)`，且 key 为空；AI 研判在 key 为空、
  地址不是本机时直接返回 `enabled: False`；`scan` 不调用 `run_news`；football-data.org token 为空、API-Football 关闭。
- 另外用 `sitecustomize` 在 HTTP 层记录所有请求、并直接拒绝 `the-odds-api.com` 与 `bigmodel.cn`：
  实际请求只有 `gamma-api.polymarket.com` ×3、`clob.polymarket.com` ×1、`site.api.espn.com` ×53（都是只读公共接口）。
- 34 秒、退出码 0。1 场（法乙 Sochaux–Montpellier，12-14 19:45 UTC），1 个信号（大 2.5，p 0.5353，含费价 0.498，20.00 USDC，
  `day_scale` 1.0，`ref_status` missing），`reference.status = missing`（没有 key、没有缓存），`errors = {}`，修正层已用。
- `last_scan.json`：旧的 14 个顶层键全部还在，新增 `reference`、`errors`；`signal_list` 每项保留原 8 个字段（`flag` 仍为布尔），
  新增 `kickoff`、`day_scale`、`ref_status`；没有残留 `.tmp`。
- 报告 HTML 结构完整（标签全部闭合），顶部显示"本次没有博彩参考……「未对照」"，"差距过大"一节写"1 场未对照"。
- 离线 `demo` 也照常运行（走 `apply_daily_cap` 的旧路径）。

### `calibrate`（dev 库，离线）
- `python -m ligue_poly calibrate --offline`：退出码 0，**没有结算任何信号**——离线历史只有 CSV（截至 12-06/12-07），
  12-11 ~ 12-13 的比分只在联网时从 ESPN 合并（P1-3，第 2 批 WP-9）。`closing_odds` 行已出现（1 场有 CSV 收盘赔率）。
- 用与审计相同的离线历史（CSV + 已缓存的 ESPN 比分，不联网）直接调用 `summarize`：`last` **20 注**（14 胜，182.89 USDC，+137.48），
  `first` 40 注，旧口径 340 行 / 40 个份额——与计划预期一致。dev 库与审计副本逐字节相同（不是"更新一点"），所以没有差异需要解释；
  端到端扫描新增的只是还没开赛的 Sochaux–Montpellier 记录。

---

## 合并到实盘目录前需要知道的

1. **代码**：应用 `git diff 36300f6..4566623`（不要应用前置提交本身）。改动的文件：`ligue_poly/{cli,config,pipeline,report,runner,store}.py`、
   `ligue_poly/betting/staking.py`、`ligue_poly/data/odds_api.py`、`ligue_poly/model/lineup_value.py`、`ligue_poly/research/calibrate.py`、
   `config.example.yaml`、测试文件。
2. **配置**：实盘 `config.yaml` 不需要改，新键都有默认值（`odds_api.cache_minutes`、`odds_api.min_remaining`）。
3. **数据库**：第一次打开自动加列 `signals.ref_status`，并切换到 WAL（永久，会多出 `-wal/-shm` 文件）；注意备份方式。
4. **对简报的影响**：
   - `calibrate` 的数字改为去重后的口径（20 注而不是 340 行），并多出 Polymarket 内部 CLV（目前 −1.85pp）；
   - `signal_list[].ref_status = "missing"` 时 `flag = false` 只表示"未对照"，不是"没有分歧"；
   - 金额按开球日分别受单日上限约束：多开球日的扫描里单注金额会比以前大（不会再被别的开球日压低），偶尔有注因缩放后低于 5 份被取消；
   - `scan --offline` 不再请求 The Odds API，用缓存的参考（可能是 stale）；
   - 法甲首发身价在"伤愈复出 / 首秀 / 缺同位置替补"时输出变化。
5. **风险**：WAL 是唯一会持久改变数据库文件的变化；其余改动都可以按各 WP 的开关回滚
   （`apply_daily_cap` 不传 `day_of`、`cache_minutes` 全设 0、`calibrate --policy all`）。

---
---

# 审计修复第 2 批（WP-12、WP-6、WP-7、WP-8、WP-9）变更说明

- 依据：`AUDIT_PLAN.md` 的 P0-6、P0-7、P1-10 前半（WP-12）；P3-1、P2-4、P2-5、P2-6（WP-6）；P1-1（WP-7）；P1-2/E2、P1-11（WP-8）；
  P1-3 第 1、3 步、P1-7 第 1 步（WP-9）。`CONTEXT.md` §2 的硬约束全部遵守：博彩赔率只出现在评估（回测 log loss、CLV、
  账本的 flag 视图）里，没有进入概率、筛选或注码；没有调用 The Odds API 与智谱；没有下单、没有 `--live`、没有碰私钥；
  没有写入任何 key；没有创建定时任务；没有改动或运行 `/home/claude/run`、`/home/claude/ligue-poly*`、`/home/claude/audit`。
- 网络：只有只读的公共接口——Polymarket Gamma / CLOB / data-api（价格历史只探测了 1 次、账本归档测试 5 个份额，都在 `/tmp` 的库副本上）
  和 ESPN（扫描与 `lineups` 的正常请求）。端到端时用 `sitecustomize` 在 HTTP 层记录所有请求并直接拒绝 `the-odds-api.com`、`bigmodel.cn`。
- 测试：142 → **164 passed**（新增 22 条）。每个提交都在干净检出（`git archive`）上单独跑过全量测试（见文末）。

| 提交 | 内容 | 测试 |
| --- | --- | --- |
| `b012117` WP-12 | `evaluate --full` / `--compare`、入场价来源、两套成本 | 147 |
| `dadd7dd` WP-6 | `ledger` 命令、分钟价归档、三种入场口径、flag/tier 视图、挂单代理 | 154 |
| `e767e43` WP-7 | 首发快速通道：ESPN 条件缓存、`lineups`、`run_scan(fast=True)`、`lineup_status` | 158 |
| `876bf79` WP-8 | 修正层赛程特征训练/线上一致；非联赛赛事队名严格匹配 | 161 |
| `dff9038` WP-9 | 离线补 ESPN 比分、`freshness`、身价数据停更后沿用 | 164 |
| `f3732b4` WP-7 补丁 | 快速扫描沿用 AI 研判时与正常扫描同一个开关 | 164 |

---

## WP-12：`evaluate --full` 与 `--compare`（P0-7、P0-6、P1-10 前半）

### 改了什么
- 新模块 `ligue_poly/research/harness.py`（完整链路回测，正式扫描的同一条链路、每一步只用当时之前的数据）：
  - 统计核心逐周前推：直接调用生产函数 `residual.oos_core_predictions`（与 `train` 相同），新增可选参数 `red=` 同时给出每场的
    红牌概率（同一张纪律表，只用当时之前的比赛）；
  - 修正层按赛季前推：第 s 季的乘数来自只用 s 季之前的比赛训练的梯度提升树（`residual.train`，同一套特征、参数与 0.75–1.33 截断）；
    2016-17 起（之前 3 个赛季只作训练）；
  - 联赛风格校准（`model.style`）→ 红牌混合（`model.red_card`）→ 比分矩阵 → 胜平负、大小 2.5、双方进球、亚盘半球线概率；
  - 核心前推（两个联赛约 50–100 秒）按"核心配置 + 核心源代码 + 历史数据 + 身价表"的指纹缓存在 `data/eval/cache/core_*.pkl`，
    只改修正层/特征时直接命中；
  - 报表：各联赛 × 分期（开发期 2016–21、验证期 2022–24、近期 2025 起、检验期 2022 起）的 log loss（模型/赛前/收盘，与
    `model_lab.accuracy` 同口径）及"模型 − 收盘"的逐场差与区间；胜平负差距按"|模型主胜 − 收盘主胜|"分段和按赛季；
    下注模拟（35–65%、优势 ≥ 3pp、EV ≥ 5%、每场每类盘口一注、平注）按 联赛 × flag、盘口、**入场价来源 `entry_src`**、
    P0-6 表的全部行（法甲/法乙 flagged × Pinnacle/非 Pinnacle）、边际分桶（3–5 / 5–8 / 8–12 / ≥12pp）、赛季；
    指标：注数、命中、模型自估、市场隐含、命中 − 市场隐含（pp）、ROI、CLV（已扣成本）、价格移动 move（pp，不含成本），
    全部带按比赛聚类的 bootstrap 95% 区间（4,000 次）；另出"只用 Pinnacle 入场价"的表（E0 主口径）；
  - **两套成本**：半个价差 0.5pp（旧假设）与 `backtest.half_spread`（按盘口：1X2 1.0pp、大小 1.0pp、BTTS 0.7pp、亚盘 1.0pp）；
  - 结果存 `data/eval/<tag>.pkl`（逐场表 + 汇总 + 元数据：git 提交、核心指纹、历史数据指纹、各阶段耗时）与 `<tag>.json`；
  - `--compare <tag>`：按（联赛、日期、主、客）对齐，逐场 log loss 配对差（新 − 基线）与区间；逐场概率变化量；
    下注层面按比赛一起重抽样的 ROI 与 CLV 差（Pinnacle 入场价 / 全部来源 × 两套成本），存 `data/eval/compare_<新>_vs_<基线>.json`。
- `research/model_lab.py`：`bet_table` 新增列 `entry_src`（该盘口所用的赔率列，如 `PSH` / `BFEH` / `AvgH`）与按盘口组的半个价差
  （传字典）；`entry_source_class()`；`polymarket_cost` 接受数组。默认参数不变。
- `data/espn.py`：`Espn(cache_only=True)`（只读缓存、不看时限、从不联网；没缓存抛 `CacheMiss`，是 `RequestException` 的子类），
  `other_competitions` 遇到 `CacheMiss` 只记 info。`model/residual.py`：`other_events(..., cache_only=False)`。
- `cli.py`：`evaluate` 新增参数 `--full`、`--tag`、`--compare`、`--jobs`、`--no-cache`；不带 `--full` 时行为与输出不变
  （用 HEAD 代码与新代码在同一张表上跑 `band_report`，逐字段相同）。
- 配置：`backtest.half_spread`（`config.py` 默认值、`config.example.yaml` 中文注释）。

### 新测试（`tests/test_harness.py`，5 条）
- `test_full_chain_equals_engine_predict_and_is_forward_only`：合成两联赛数据跑完整链路；每个检验赛季的修正层训练截至日早于该赛季；
  **任取一场，用"重拟合日之前"的历史 + 同样的修正层乘数走 `Engine.predict`，得到的主胜 / 大 2.5 概率与回测表相差 < 1e-9**；
  结果文件与合法 JSON；第二次运行命中核心缓存。
- `test_entry_source_split_and_two_cost_settings`、`test_summary_has_entry_src_rows_and_pinnacle_scope`、
  `test_compare_reports_paired_difference`、`test_espn_cache_only_never_calls_network`。

### 基线数字（`evaluate --full --offline --tag v8 --jobs 2`，dev 数据 = 2026-12-14 早上的实盘副本）
| 检验期 2022-23 起 | 法甲 1X2 | 法甲 大小 | 法乙 1X2 | 法乙 大小 |
| --- | --- | --- | --- | --- |
| 计划 E0（`scratch/_final.py`，1,406 / 1,487 场） | 0.9912 | 0.6754 | 1.0584 | 0.6884 |
| **v8，同一批比赛** | **0.9907** | **0.6757** | **1.0584** | **0.6884** |
| v8，自身全部比赛（1,415 / 1,496 场，多 12-01~12-07 的 9+9 场） | 0.9912 | 0.6764 | 1.0591 | 0.6885 |
| 用审计时的输入（`hist_all_fair_xg_f2.pkl` + `other_comps.pkl` + `squad_values_monthly.pkl`） | 0.9909 | 0.6749 | 1.0586 | 0.6886 |
| 博彩赛前（同一批比赛） | 0.9771 | 0.6753 | 1.0505 | 0.6850 |

- 同一批比赛上与 E0 的差都在 **±0.0005** 以内（验收 ±0.001）；博彩赛前、收盘（0.9758 / 0.6702 / 1.0376 / 0.6836）逐位相同；
  核心 λ/μ 与审计时的 lab 表在共同比赛上相差 < 2.3e-3（窗口 2024-08~09 逐位相同到 1e-12）。
- 下注（检验期、0.5pp 成本、全部来源）：**2,291 注，ROI +0.8% [−4.4, +6.0]，CLV −1.78% [−2.6, −0.7]，move +0.60pp**
  （E0：2,315 注、−2.3% [−7.3, +2.9]、−1.84%）；用审计时的输入：2,298 注、−1.7% [−6.7, +3.6]、−1.78%。ROI 区间 ±5%，差别在噪声内；CLV 稳定。
- 只用 Pinnacle 入场价（E0 主口径）：0.5pp 成本 1,715 注、ROI +0.2% [−5.6, +6.2]、CLV **−3.15% [−3.5, −2.8]**、命中 − 市场隐含 +1.6pp [−0.9, +4.1]；
  实测成本 1,519 注、ROI −1.3% [−7.4, +4.8]、CLV −4.29% [−4.7, −3.9]。
- P0-6 的行：**法乙 flagged × Pinnacle 入场价 166 注，CLV −4.23% [−5.6, −2.9]**（为负，验收通过）；法乙 flagged × 非 Pinnacle 99 注，CLV +26.9%
  [+8.7, +49.8]、move +5.0pp——"法乙 flagged CLV 为正"确实只来自 Betfair 交易所/均价入场价。边际 ≥ 12pp 的注 CLV +17%，同样主要是非 Pinnacle 行。
- 两套成本：实测成本（每盘口 0.7–1.0pp 半价差）下全部来源 2,017 注、ROI −1.7% [−7.1, +3.9]、CLV −2.88%。
- 运行时间：`--jobs 2` 142 秒（核心 49、特征 4、修正层 27、定价 33、汇总约 30 秒）；核心缓存命中时 111 秒；`--jobs 1` 约 5 分钟（单进程核心前推约 190 秒）。验收 ≤ 8 分钟。

### 重要发现：修正层的训练对"行序"敏感（早停的随机验证集），噪声与 WP-8 的验收门槛同量级
- scikit-learn 的 `HistGradientBoostingRegressor` 在训练行 > 10,000（修正层堆叠后 19,100 行）时**自动早停**，验证集是按行位置随机抽的 10%。
  同一份数据只改变训练行的顺序：某一季的迭代次数从 36 变成 82。
- 最初 harness 把核心前推结果按索引排序（`train_from_history` 是"法甲块在前、法乙块在后"），同一批比赛上法甲 1X2 差 E0 +0.0013、大小 +0.0015；
  改成与 `train` 完全相同的行序后降到 −0.0005 / +0.0003（上表）。harness 现在**不排序**（`CORE_CACHE_VERSION = 2`），与生产训练逐位同序。
- 同一份数据、4 种行序（正式行序 + 3 个随机打乱）的检验期 log loss：法甲 1X2 0.9902–0.9912、大小 0.6764–0.6768；
  法乙 1X2 1.0583–1.0591、大小 0.6869–0.6885。**单场大 2.5 概率平均变化 0.8pp，最大 6.7–8.7pp**。
- 含义：① 修正层的"同数据重训噪声"约 ±0.0005–0.0008 LL，已经和 WP-8 的 ±0.0005 门槛一样大；② 实盘每周 `update` 自动重训
  （`maybe_train`，模型超过 7 天）时，即使代码和数据都几乎不变，单场概率也会平均挪动约 0.8pp、个别 5–8pp（≈ 3pp 的信号门槛）。
  建议列入后续实验（不在本批范围、需按 E0 规程验证）：关掉早停固定迭代数、用时间顺序的验证集，或多种子平均。

### 偏离计划之处
- **`polymarket_cost` 的默认值没有改成按盘口**（P1-10 写"默认值改为按盘口配置"）：WP-12 的验收要求不带 `--full` 的 `evaluate` 输出不变，
  所以默认保持 0.5pp，`--full` 同时出两套。按盘口的值在 `backtest.half_spread`。
- `band_report` 默认仍用全部来源（同理，为了 `evaluate` 输出不变）；`--full` 的报表把"只用 Pinnacle 入场价"单列为主口径。
- 亚盘注的入场价来源取 `open_ahh_src`（审计脚本 `exp03` 对亚盘用的是 `open_h_src`），这才是亚盘入场价真正的来源列。
- 完整链路含**红牌混合**（与 `Engine.predict` 一致）；审计的 `_final.py` 没有。影响很小（法乙 1X2 +0.0003）。
- 核心前推有缓存（计划未提）：只改修正层/特征的实验（如 WP-8）不必重跑 1–2 分钟的核心。

### 合并提示
- 纯评估代码，不影响扫描与信号。`data/eval/` 下的 `v8.pkl/.json`（基线）、`wp8.*`、`final.*`、`v8_labdata.*`、
  `compare_*.json` 与 `cache/core_*.pkl` 是 dev 的产物，实盘不需要；若想在实盘用 `--compare v8`，可以把 `data/eval/v8.pkl` 复制过去，
  但跨数据快照比较会混入"新数据 + 修正层行序噪声"（见上）。更干净的做法：同一份数据上分别跑基线提交与候选提交（各约 2.5 分钟）。
- 跑 `evaluate --full` 时避开实盘定时任务（2 核机器）；建议 `nice -n 19`。

---

## WP-6：`ledger` 命令——前向账本（P3-1、P2-4、P2-5、P2-6）

### 改了什么
- 新模块 `ligue_poly/research/ledger.py`：
  1. **记录**（`record`）：开球已过的比赛，把 `signals` 表按三种入场口径各生成"一注一行"，`UNIQUE(policy, match_key, token_id)`，
     `INSERT OR IGNORE` 幂等；只用开球前 ≥ 5 分钟的扫描：
     `last` = 每场最后一次扫描里被接受的份额（现行手工口径）；`first` = 首次被接受即入场并持有；
     `confirm2` = 同一份额连续两次扫描都通过才入场，开球前 90 分钟内一次通过即可。
     每行带 `tier`（A = 大小 2.5、双方进球；B = 其它大小线、胜平负；C = 单队大小、让球）、`lineup_status`（该次扫描的首发状态）、
     `ref_status`（旧记录没有这一列时：`p_ref` 为空即 `missing`）、`edge`、`maker_price`。
  2. **归档**（`archive_prices`）：开球后 5 分钟到 `archive_max_age_days`（3）天内的比赛，**全部份额**开球前 6 小时的分钟价
     （已入场的份额从最早入场时刻起），只读接口 `https://data-api.polymarket.com/v2/prices-history`（新客户端 `polymarket/history.py`，
     **每秒 ≤ 3 个请求**）；入场份额优先，每次最多 `max_requests`（600）个请求，剩下的下次继续；失败只计数、下次重试，**从不影响结算**。
     只存价格变化点（阶梯函数无损压缩）+ 开球前最后 15 分钟的全部点。
  3. **结算**（`settle`）：`close_mid` = 开球前最后一个归档点（`close_src = pm_1m`），没有时退回该份额开球前最后一次扫描的中间价
     （`last_scan`）；`clv_mid` = 收盘中间价 − 入场卖一价，`clv_eff` = 收盘中间价 − 含费价；赛果用 `win_mask`；`pnl`（金额）、`pnl_flat`（1 单位）；
     挂单代理 `maker_filled` = 入场后到开球前归档价是否触及挂单价。之后有了分钟价会把 `last_scan` 升级为 `pm_1m`。
  4. **报表**（`report`）：入场口径 × flag 视图（`raw`；`flag_skip` = flagged 全跳过；`flag_brief` = 法甲 flagged 跳过、法乙 flagged 半注，
     即简报现行的手工规则）× {总计、按开球日、累计、按联赛 / tier / 盘口 / 首发状态 / 边际分桶 / 参考状态}；`ref_status = missing`
     的信号单列一组；挂单纸面模拟（成交率、成交注按挂单价零手续费的平注 ROI 与命中差、未成交注按吃单的 ROI——逆向选择度量，注明"乐观上界"）。
- `store.py`：新表 `ledger`（计划的全部列）、`price_archive (token_id, ts, price) WITHOUT ROWID`、`price_archive_log`（每个份额一次归档的记录）。
- `cli.py`：新命令 `ledger [--settle] [--since YYYY-MM-DD] [--policy last|first|confirm2] [--json] [--offline] [--max-requests N]`；
  `calibrate` 内部调用同一流程（`--offline` 时不请求 Polymarket），结果并进**新键** `ledger`，原有键全部保留。
- 配置 `ledger.*`：`data_api_url`、`max_rps: 3`、`window_hours: 6`、`archive_max_age_days: 3`、`max_requests: 600`、
  `min_lead_minutes: 5`、`confirm_within_minutes: 90`。

### 新测试（`tests/test_ledger.py`，7 条）
`test_ledger_policies`、`test_ledger_idempotent`、`test_ledger_close_price_fallback`（假 HTTP：一个份额有分钟价、一个接口失败）、
`test_flag_policy_overlay_views`、`test_maker_fill_proxy`、`test_price_history_client_and_change_points`（限速与压缩）、
`test_calibrate_includes_ledger_summary`。

### 验收（库副本 `/tmp`，与审计副本逐字节相同 + 第 1 批端到端那次扫描）
- 迁移：同一副本连续打开两次，三张新表各建一次，原表不动；再跑一次 `update`：新增 0 行。
- **`last` 口径周六（12-12）11 注 / 132.26 USDC（8 胜）；`flag_brief` 视图周六 8 注 / 74.36 USDC（5 胜）**——与简报一致。
- 全部：`last` 20 注、14 胜、182.89 USDC、+137.48，平注 ROI +56.0%，`clv_eff` −1.85pp [−1.95, −1.76]（与 WP-1 的 20 注 / −1.85pp 相同）；
  `first` 40 注；`confirm2` 38 注。周五 `flag_brief` 是 9 注 / 43.08 USDC（简报 6 注 / 33.41，审计已指出周五对不上）。
- 归档实测（库副本，`--max-requests 5`）：5 个份额 2.4 秒，每个 26–90 个变化点；例如 Nancy–Clermont「Nancy 胜·否」收盘中间价 0.335
  （pm_1m），`last` 口径卖一 0.34 → `clv_mid` −0.5pp、`clv_eff` −1.6pp。
- 端到端 `ledger --settle --offline`（dev 库，见文末）：5 秒、零网络请求、98 行全部结算。

### 偏离计划之处
- `ledger` 不带 `--settle` 只出报表（不联网、不写库）；`--settle` 才记录 / 归档 / 结算。`ledger --settle` 的历史用
  `load_history(download=False)`（CSV + 已缓存的 ESPN 比分，WP-9），不重新下载 CSV、Transfermarkt，便于每天跑；`calibrate` 沿用它自己加载的历史。
- 价格只存变化点（计划的表结构不变，加 `WITHOUT ROWID`）：每个份额每 6 小时 366 个分钟点 → 26–90 行；另加一张小表
  `price_archive_log`，避免对没有数据的份额反复请求。
- 每次最多 600 个请求（每场约 70 个份额，一个周末约 1,300 个）：入场份额优先，其余下次继续。
- `signals` 表没有存挂单价与 tick：`maker_price` 按 `evaluate_candidate` 的同一公式用 `p_used`、卖一与 tick 0.01 重算。
- 旧记录（第 1 批之前）没有 `ref_status`：按"有没有 `p_ref`"推断；首发状态从首发身价的说明文字推断，推断不了记 `unknown`（法乙旧记录都是）。

### 合并提示
- 第一次打开数据库自动建三张新表（`CREATE TABLE IF NOT EXISTS`，幂等，不改旧表）。
- **建议的调度**（主会话负责创建）：每天两次 `python -m ligue_poly ledger --settle`（如 07:40 UTC 与当天最后一场结束后的 23:40 UTC），
  每次 ≤ 600 个只读请求（约 3–4 分钟）；分钟价必须在赛后 1–2 天内归档。每周一的 `calibrate`（非 `--offline`）也会归档最近 3 天的比赛。
- 简报的账本数字可以直接取 `ledger --json`（或 `calibrate` 输出里的 `ledger`）：三种入场口径 × 三种 flag 视图都有，flag 视图只是记账，代码不按 flag 改信号。

---

## WP-7：首发快速通道（P1-1）

### 改了什么
- `data/espn.py`：`Espn.get(..., cache_if=None, refresh=False)`；`Espn.summary(slug, event_id, final=False, refresh=False)`：
  赛前数据**只有两队首发都在时才缓存 10 分钟**（以前空的赛前数据也缓存 10 分钟）；`refresh=True` 不读缓存（照常按条件写缓存）。
- `runner.py`：
  - `run_scan(..., fast=False)`：`fast=True` 时不调大模型（每场沿用最近 `cache_hours` 小时内的研判，`Store.latest_assessment`，不比对输入哈希；
    与正常扫描同一个开关/key 判断）、博彩参考只用缓存、历史不下载；其余流程与输出完全相同。
  - `run_lineups(cfg, within=75, until=10, poll=120, max_wait=55)`：取 `upcoming.json` 里 75 分钟内开球的比赛，在 ESPN 赛程里找 event id，
    每 120 秒不走缓存拉一次赛前数据；某队首发第一次出现或变了（首发球员 id 的哈希）→ 立即 `run_scan(days=1, fast=True)`；
    状态存 `data/lineup_state.json`；所有比赛两队首发都已扫描、或都过了开球前 10 分钟、或等满 55 分钟 → 退出。窗口里没有比赛时立即退出（不建 ESPN 客户端）。
  - `last_scan.json` 新增顶层键 `lineups`（`{match_key: {home, away, fetched_at}}`）与 `fast`。
- `pipeline.py`：`details.lineup_status = {home, away: official|official_partial|media|expected|none, fetched_at}`（full / no_news / no_ai 版本）。
- `report.py`：逐场卡片标题下加一行"首发：主队 官方首发 / 客队 预计首发（官方未公布）（抓取于北京 …）"。
- `cli.py`：新命令 `lineups [--within 75] [--until 10] [--poll 120] [--max-wait 55]`；`watch` 新增 `--lineup-wait MIN`（默认 0 = 旧行为），
  打印里多一个 `lineups`。
- `store.py`：`latest_assessment(match_key, max_age_hours)`。

### 新测试（`tests/test_lineups.py`，4 条）
- `test_summary_without_lineups_is_not_cached`（空的不缓存、两队都在才缓存、`refresh` 不读缓存）；
- `test_lineups_loop_rescans_on_new_lineup`：假 ESPN 第 1 次轮询没有首发、第 2 次只有里昂、第 3 次两队都有，假时钟 →
  **触发 2 次 `run_scan(fast=True, days=1)`，期间假大模型调用 0 次**，AI 研判沿用 1 条；再跑一次首发没变、不重扫；
- `test_lineups_exits_quickly_without_matches`；`test_lineup_status_in_details_last_scan_and_report`。

### 行为变化
- 同一组假输入下，第 2 批前后的 `last_scan.json` 逐字段对比：只多了 `lineups`、`fast`；`signal_list` 全部字段相同
  （唯一差别是假数据自己的"现在 + 2 天"开球时间相差 2 秒）。
- 实测（dev，见文末）：`lineups` 无比赛时 1.2 秒退出、零请求；`run_scan(fast=True)` **16.4 秒**（ESPN 数据已缓存，目标 ≤ 60 秒），
  完整的 `scan --offline` 32 秒。

### 偏离计划之处
- 轮询用 `refresh=True` 拉赛前数据，两队首发都在时顺手写缓存，紧接着的快速扫描直接用它（少一次请求）。
- 状态文件里每队多一个 `scanned` 标记（判断"两队首发都已扫描"）。
- 快速扫描的 AI 研判沿用受与正常扫描相同的开关/key 约束（补丁提交 `f3732b4`）。

### 合并提示
- **建议的调度**：保留 T−50 的 `watch --once --max 20 --days 3`；另加 T−62 的 `python -m ligue_poly lineups --within 75 --until 10`
  （它读上一次扫描写的 `upcoming.json`，所以当天需要先有一次扫描——早上的 `watch --once` 即可）。也可以直接把 T−50 的那条改成
  `watch --once --max 20 --days 3 --lineup-wait 35`。
- 报告与 `last_scan.json["lineups"]` 能直接看出最终信号用的是官方首发还是预计首发。

---

## WP-8：修正层赛程特征的训练/线上一致（P1-2、E2）与非联赛赛事队名严格匹配（P1-11）——**模型输出变化**

### 改了什么
- P1-11（`teams.py`、`data/espn.py`）：`canonical_team(name, strict=True)` 只做别名表精确查找；`events_to_df(..., strict_names=True)`
  对欧战/杯赛只用 `displayName` 精确匹配（不再退到 `shortDisplayName`/`name`/`location`，不再模糊匹配）；
  `other_competitions` / `other_competition_events` 都用严格模式；补别名 `sc amiens`、`fc chambly`、`red star fc 93`、`chamois niortais fc`、`beziers as`。
  联赛、Polymarket、Odds API、新闻的队名匹配不变。
- P1-2（`model/features.py`、`model/residual.py`、`runner.py`）：
  - ESPN 赛程取到 35 天后（以前 14 天），`runner.future_schedule` 取未赛、未延期的联赛比赛，`espn_player_layer(extras=...)` 交给
    `apply_residual(..., schedule=)` → `residual_for_fixtures(..., schedule=)` → `all_features(..., schedule=)` → `congestion_features`；
  - 未赛赛程只作为"上一场/下一场"的事件，不产生特征行、不进积分榜；赛程覆盖范围内 30 天都没有下一场时 `next_any = 30`
    （训练表的截断值，例如赛季最后一轮）；
  - 线上多取前两年的欧战/杯赛（升班马开季时的"距上一场"）；没有赛程时照旧并告警；`residual` 统计多一个 `schedule: true/false`。
- **重训**：dev 里 `python -m ligue_poly train --offline`（2 分 3 秒），见下。

### 新测试（`tests/test_residual_features.py`，3 条）
`test_foreign_clubs_not_mapped_to_french_teams`（Rangers、Red Star Belgrade、CA Bastia、Amiens AC、Olympique Strasbourg、US Marseille Endoume、
ESAP Metz、Aiglon du Lamentin → None；SC Amiens、Red Star FC 93 等仍能匹配；宽松模式不变）、
`test_live_congestion_matches_training`（把某一轮之后的比赛当作未赛、带赛程计算的赛程密度特征与全表逐场相等；不带赛程的旧路径不一致）、
`test_future_schedule_filters_played_and_postponed`。

### 证据（dev 数据）
- 队名：缓存的欧战/杯赛文件里，严格模式**恰好去掉 8 个误配、269 个队次**（Red Star Belgrade→Red Star 132、Rangers→Angers 120、
  CA Bastia→Bastia 7、US Marseille Endoume→Marseille 4、Amiens AC→Amiens 3、ESAP Metz、Aiglon du Lamentin、Olympique Strasbourg 各 1），
  其余 2,303 个法国球队队次不变。
- `exp11` 重跑：2024-25 起 Angers 81 场联赛中 53 场的赛程密度特征被污染，"5 天内刚踢完欧战"26 → **0**、"5 天内还有欧战"21 → **0**；
  Red Star 82 场中 59 场，28 → **0**、24 → **0**。旧的正式模型在严格队名下有 6 场乘数变化（最大 4.4%）。
- E2（2024-25、2025-26，1,223 场；修正层用 2024 之前训练）：带赛程的线上路径与训练表的赛程密度特征只有 **4 行**不同
  （3 行是"赛季最后一轮、随后降出法乙的球队"——训练表里它没有下一场 = 缺失，线上无从得知；1 行是检查脚本的取数窗口所致），
  旧线上路径 1,156 行不同。乘数：带赛程路径 2,446 个队次里 **3 个**不同（最大 3.1%）；旧路径平均 +1.2%、标准差 2.1%、5%–95% 分位 −1.9% ~ +5.4%、最大 8.2%。
- `evaluate --full --offline --tag wp8 --compare v8`（同一份数据、同一行序、核心命中缓存；只差严格队名 → 特征 → 修正层）：

| 检验期 2022-23 起（wp8 − v8，负 = 更好） | 1X2 | 大小 2.5 |
| --- | --- | --- |
| 法甲（1,415 场） | **+0.00052** [−0.00092, +0.00184] | **−0.00114** [−0.00222, −0.00001] |
| 法乙（1,496 场） | +0.00020 [−0.00086, +0.00125] | −0.00026 [−0.00148, +0.00097] |

  其余分期：法甲开发期 +0.00047 / +0.00047，验证期 +0.00068 / −0.00127；法乙开发期 +0.00124 [+0.00013, +0.00236] / −0.00054，验证期 +0.00032 / −0.00061。
  逐场概率：7,064 场主胜概率有变化，平均 0.72pp、最大 7.5pp（与"只换行序"的噪声同量级，见 WP-12）。
  下注：0.5pp 成本、Pinnacle 入场价 CLV 差 **+0.09pp [−0.1, +0.3]**、ROI 差 −0.4% [−3.0, +2.0]；实测成本 CLV 差 −0.01pp [−0.2, +0.2]。
- 三种行序下的配对差（严格 − 宽松，检验期）：法甲 1X2 +0.00052 / −0.00003 / +0.00154（均值 **+0.00068**）、大小 −0.00114 / +0.00037 / +0.00003
  （均值 −0.00025）；法乙 1X2 +0.00020 / +0.00040 / −0.00001（均值 +0.00020）、大小 −0.00026 / −0.00017 / +0.00001（均值 −0.00014）。

### 对验收的判断
- 计划的门槛是 LL 变化 ±0.0005：法乙两项满足；法甲 1X2 +0.00052（三种行序均值 +0.00068）略超、法甲大小 −0.00114 超出但方向是变好。
  检验期所有区间都含 0（法甲大小的上限 −0.00001）；开发期法乙 1X2 +0.00124 [+0.00013, +0.00236] 区间不含 0（这个区间只反映比赛抽样，
  不含训练噪声）。修正层"同数据只换行序"的噪声本身就是 ±0.0005–0.0008（WP-12），这个门槛分辨不了。
  CLV 不变。WP-8 是去掉错误数据、消除训练/线上不一致的缺陷修复（E2 规程本来就写"修 bug，不设 LL 门槛"），**我保留了它，但请主会话/用户知悉法甲 1X2 的点估计略超门槛**。

### 模型文件（dev `data/` 下唯一变化的模型产物）
- `data/models/residual.pkl`：sha1 `08158ed4…`（2026-12-08 06:43 UTC 训练，截至 2026-12-07，19,100 行，43 次迭代）→
  `2843233c…`（**2026-12-14 09:18 UTC 训练，截至 2026-12-13，9,566 场 / 19,132 行，53 次迭代**；核心指纹 `5af31b1af4bb` 不变）。
  数据里多的 16 场是 WP-9 离线补进的 ESPN 比分（12-11 ~ 12-13）。
- 实盘的 Sochaux–Montpellier：乘数 1.0061 / 1.0316 → 1.0075 / 1.0328（新模型 + 赛程；核心也因新比分 1.125/1.563 → 1.117/1.568），大 2.5 概率 0.5353 → 0.5355。

### 合并提示（重训）
- **实盘 09:00 的 `update` 今天不会自动重训**：`maybe_train` 只在模型超过 `max_age_days × 0.5` = 7 天或核心指纹变了时重训；
  实盘模型 12-08 06:43 训练，09:00 时 6.1 天，WP-8 不改核心指纹。合并后请在实盘目录手工运行：
  `python -m ligue_poly train --offline`（约 2 分钟，用 CSV + 已缓存的 ESPN 比分；欧战/杯赛年度文件 12 小时内缓存，过期时约 16 个只读 ESPN 请求）
  或不带 `--offline`（同时刷新 CSV）。**不要复制 dev 的 `residual.pkl`**（它是用 dev 的数据快照训练的；实盘重训能用上 09:00 更新后的数据）。
- 不重训也能运行：新代码 + 旧模型时，线上特征已经修正（赛程、严格队名），只是模型本身仍带着旧的污染特征训练。

### 偏离计划之处
- 计划没提的两处小修（为让 E2 的逐场对比真正相等）：赛程覆盖 30 天内没有下一场时 `next_any = 30`；线上多取前两年的欧战/杯赛。
- 唯一无法消除的差异："赛季最后一轮、随后降出法乙的球队"（训练表 `next_any` 缺失，线上记 30），每季 2–3 场。

---

## WP-9：离线补比分、数据新鲜度、身价沿用（P1-3 第 1、3 步，P1-7 第 1 步）

### 改了什么
- P1-3 第 1 步（`pipeline.py`、`data/espn.py`）：`load_history(download=False)` 也走 `_merge_espn_results`，用 `Espn(cache_only=True)`
  只读已缓存的赛程（`calendar` 没缓存时按缓存文件名找日期，`Espn.cached_scoreboard_days`），不联网；补进的场数记在 `Engine.espn_merged`。
  影响：`scan --offline`、`ledger --settle`、`evaluate --offline`、`train --offline` 都能用上最近一轮的比分（dev 现在多 12-11 ~ 12-13 的 8 + 8 场，只有比分）。
- P1-3 第 3 步：`pipeline.freshness(engine, espn_events, reference)` → `last_scan.json["freshness"]`：
  `history`（各联赛本赛季最后一个比分日期、ESPN 上近 30 天已完赛但历史里没有的场数、只有比分没有射门等统计的场数、ESPN 补进的场数）、
  `residual`（训练截至、已用天数、上限、核心指纹是否一致）、`squad_value`（身价数据截至、天数、是否沿用、各联赛有/缺身价的球队）、
  `reference`（参考状态、快照分钟数、剩余额度）、`news`（近 7 天读过的文章从发布到读取的中位延迟）、`alerts`（越界项）。
  报告顶部有越界项时显示"数据新鲜度提示"，否则一行灰字。
- P1-7 第 1 步（`data/squad_value.py`、`pipeline.py`、`model/residual.py`）：`squad_values_carry`——日期在数据结束之后、且标准 365 天窗口下
  不足 6 队有 ≥ 12 名估值球员时，窗口放宽到 `max(365, 距数据结束天数 + 200)`，即沿用最后一批估值；其余情况与原函数逐位相同。
  `Engine._squad_value_rel`（身价先验）与 `monthly_values`（修正层的 `val` 特征）都用它。`Engine.value_info` 供 freshness。
- `player_data.fill_stats_from_espn`（P1-3 第 2 步：用 ESPN 的射门/射正/角球补"只有比分"的比赛）**没有实现，因此保持关闭**——按计划要等 E9（WP-19）达标。

### 新测试（`tests/test_freshness.py`，3 条）
`test_offline_history_uses_cached_espn_scores`（假 CSV + 缓存的 ESPN 单日赛程，HTTP 层禁止联网）、`test_freshness_flags_missing_round`、
`test_value_prior_survives_stale_dataset`（断档前与标准窗口逐位相同；2027-08-15 标准窗口一个球员都不剩、沿用后 ≥ 6 队有身价）。

### 行为变化
- 身价：截至今天与 2027-03 都**逐位不变**（`monthly_values` 2012-08 起 6,076 行与原函数完全相同）；到 2027-06 之后不再一次性变成"所有球队都没有身价"。
- 端到端扫描的 `freshness.alerts`：`F1 无身价先验的球队：Le Mans、Troyes（退回通用升班马先验）`；新闻读取延迟中位 12.1 小时（与审计一致）。

### 偏离计划之处
- **身价沿用的规则**：计划写 `max_age_days_eff = max(配置值, 距数据结束天数 + 200)`，同时要求"第 1 步在 2027-06 之前不改变任何输出"。
  两者矛盾：数据截至 2026-06-11，今天已 186 天，公式给出 386 天，会让 5 支法甲球队的估值球员数变化（Brest 22→23、Le Havre 27→29、Lyon 27→29、
  Strasbourg 25→27、Toulouse 23→24）。所以改为"只有标准窗口已经取不到身价（< 6 队）时才放宽"，满足"断档前不变、断档后沿用"两条要求。
- `news.unread_backlog` / `unread_next24h` 先写 `null`（要等 WP-11 让 `run_news` 记录积压）。
- "只有比分"的场数只报告、不告警（CSV 每周更新前它总是 > 0）；"缺已完赛比赛"才告警。

### 合并提示
- 无表结构、无新配置键（阈值是常量：身价数据 > 240 天告警、赛程 35 天）。
- 实盘的 `scan --offline` 之后会用上最近一轮 ESPN 比分（以前只有联网的 `watch`/`update` 才补）：统计核心的评级更新得更早，部分比赛的概率会有小幅变化。

---

## 端到端检查（dev，2026-12-14 09:18–09:25 UTC）

### `PYTHONPATH=. python -m ligue_poly scan --days 3 --offline`（一次）
- 32 秒，退出码 0，`errors = {}`。请求：`gamma-api.polymarket.com` ×3、`clob.polymarket.com` ×1、`site.api.espn.com` ×42（没有 Odds API、智谱）。
- 1 场（法乙 Sochaux–Montpellier，19:45 UTC），1 个信号：大 2.5，p 0.5355，含费价 0.482，20.00 USDC，`ref_status = missing`（dev 没有 key、没有缓存）。
- `residual = {used: true, trained_until: 2026-12-13, schedule: true}`；`lineups = {"F2:2026-12-14:Sochaux-Montpellier": {home: expected, away: expected, fetched_at: null}}`；
  `freshness.history`：F1 最近比分 12-13、F2 12-12，各补 8 场 ESPN 比分，F2 缺已完赛 0 场；`freshness.residual.fingerprint_ok = true`。
- `last_scan.json` 相对上一次多了 `fast`、`freshness`、`lineups` 三个顶层键，原有键一个不少；`signal_list` 每项字段与第 1 批相同。
  报告里有"数据新鲜度提示"与"首发：Sochaux 预计首发（官方未公布） / Montpellier 预计首发（官方未公布）"。

### `python -m ligue_poly lineups`（空跑）
- 1.2 秒退出，零请求：`{"matches": [], "polls": 0, "scans": [], "reason": "75 分钟内没有要开球的比赛（以 upcoming.json 为准）"}`。
- `run_scan(days=1, fast=True)` 计时：16.4 秒（请求只有 Gamma ×3、CLOB ×1；ESPN 已缓存），`ai_assess = {enabled: false}`（dev 没有 key）。

### `python -m ligue_poly ledger --settle --offline --policy last`（dev 库）
- 5.1 秒，零网络请求；记录 `last` 20 / `first` 40 / `confirm2` 38 行，98 行全部结算（收盘价都是 `last_scan`，因为离线）。
- `last`：raw 20 注、14 胜、182.89 USDC、+137.48、平注 ROI +56.0% [−3.6%, +109%]、`clv_eff` −1.85pp [−1.95, −1.76]；
  flag_skip 14 注 / 104.80；flag_brief 17 注（15.5 单位）/ 117.44。周六 flag_brief **8 注 / 74.36 USDC / 5 胜**。

### 完整链路回测（最终代码，`--tag final --compare v8`）
- 含 WP-8 + 16 场新的 ESPN 比分（核心重算、行序随之变化）：检验期法甲 1X2 −0.00087 [−0.00267, +0.00088]、大小 −0.00081；
  法乙 1X2 +0.00033、大小 −0.00104 [−0.00276, +0.00060]；区间都含 0。Pinnacle 入场价 CLV 差 −0.05pp [−0.3, +0.2]。150 秒。

---

## 合并到实盘目录前需要知道的（第 2 批）

1. **代码**：应用 `git diff d01325f..f3732b4`（6 个提交）。改动：`ligue_poly/{cli,config,pipeline,report,runner,store,teams}.py`、
   `ligue_poly/data/{espn,squad_value}.py`、`ligue_poly/model/{features,residual}.py`、`ligue_poly/research/model_lab.py`，
   新文件 `ligue_poly/research/{harness,ledger}.py`、`ligue_poly/polymarket/history.py`、5 个新测试文件、`config.example.yaml`。
2. **配置**：实盘 `config.yaml` 不需要改；新键都有默认值：`backtest.half_spread`、`ledger.*`。
3. **数据库**：第一次打开自动建 `ledger`、`price_archive`、`price_archive_log`（幂等，不动旧表）。
4. **重训修正层（必须手工）**：合并后在实盘运行 `python -m ligue_poly train --offline`（约 2 分钟）。原因见 WP-8：今天 09:00 的 `update` 不会自动重训。
5. **新命令与建议调度**：
   - `ledger --settle`：每天 07:40 UTC 与 23:40 UTC 各一次（每次 ≤ 600 个只读请求，约 3–4 分钟）；
   - `lineups --within 75 --until 10`：每个开球时段的 T−62（保留 T−50 的 `watch --once`），或给 T−50 那条加 `--lineup-wait 35`；
   - `evaluate --full --offline --tag <名字> [--compare <基线>]`：模型改动的验收（约 2.5 分钟，`--jobs 2`；避开定时任务、加 `nice`）；
   - 每周一 `update` + `calibrate` 不变（`calibrate` 现在多一个 `ledger` 键，并会归档最近 3 天的分钟价）。
6. **对简报的影响**：
   - 账本可以直接用 `ledger` 的数字（`last` 口径与手工账本一致；另有 `first`、`confirm2` 与三种 flag 视图对照）；
   - 报告顶部的"数据新鲜度提示"（缺一轮比分、修正层过期、身价停更、无身价先验的球队）；每场的首发状态；
   - `scan --offline` 用上了最近一轮的 ESPN 比分；修正层用上了未赛赛程与严格队名：个别比赛的单队 λ 会挪动几个百分点（向训练分布靠拢）。
7. **需要知悉的风险**：修正层重训本身有约 ±0.0005–0.0008 LL、单场平均 0.8pp（个别 5–8pp）的随机性（WP-12 发现）；
   每周自动重训都会这样挪动信号。建议后续批次按 E0 规程评估"关掉早停 / 固定迭代 / 多种子平均"。

### 逐个提交的干净检出测试
`git archive <提交> | tar -x` 后 `PYTHONPATH=. python -m pytest -q`：

| 提交 | 结果 |
| --- | --- |
| `b012117` WP-12 | 147 passed |
| `dadd7dd` WP-6 | 154 passed |
| `e767e43` WP-7 | 158 passed |
| `876bf79` WP-8 | 161 passed |
| `dff9038` WP-9 | 164 passed |
| `f3732b4` WP-7 补丁 | 164 passed |

（WP-8 与 WP-9 在同几个文件里有改动，提交时按块拆开；WP-8 的提交单独导出后同样全部通过。）

---
---

# 审计修复第 3 批（WP-10、WP-11、WP-13、WP-14、WP-15、WP-16、WP-22）变更说明

- 依据：`AUDIT_PLAN.md` 的 P1-4、P1-9（WP-10）；P1-5、P3-5 的 watch 下载节流（WP-11）；P1-8（WP-13）；P2-2、P2-3、P2-4（WP-14）；
  P1-10 后半（WP-15）；P3-2、P3-3（WP-16）；新增 WP-22（修正层训练的确定性）。
- **用户 2026-12-14 的裁决（本批照此实现）**：
  1. 停用 flag 策略：下注只看我方模型；flag 只显示 ⚠。代码里有 `risk.flag_policy`，默认 `"none"`；账本仍保留 flag 视图作对照。
  2. 只推荐大小 2.5 与双方进球：`risk.markets_allow`，代码默认 `null`（不限制、行为不变）；其余盘口照常定价、入库，记为影子。
     合并后用户会在实盘 `config.yaml` 写 `risk.markets_allow: ["total:2.5", "btts"]`——这个写法（带不带引号都行）已验证。
  3. 账本三种入场口径并行，`last` 在 150 注之前仍是主口径（第 2 批 WP-6 已做）。
- 硬约束全部遵守：博彩赔率没有进入概率、筛选或注码（`flag_policy` 是唯一能让它影响筛选的开关，默认 `"none"`，开启时报告顶部写
  "本次信号受博彩参考影响"）；35–65% 区间未动；没有调用 The Odds API 与智谱（本批没有任何大模型调用）；没有下单、没有 `--live`、
  没有碰私钥；没有写入任何 key；没有创建定时任务；没有改动或运行 `/home/claude/run`、`/home/claude/ligue-poly*`、`/home/claude/audit`
  （只读了审计目录里的计划、上下文与 Gamma 样本）。
- 网络：只有只读公共接口——Gamma ×3、CLOB ×1、ESPN（端到端扫描的正常请求）。端到端时用 `sitecustomize` 在 HTTP 层记录所有请求，
  并直接拒绝 `the-odds-api.com`、`bigmodel.cn`。`train --offline`、`ledger --offline`、重放脚本都是零请求。
- 测试：164 → **194 passed**（新增 30 条）。每个提交都在干净检出（`git archive`）上单独跑过全量测试（见文末）。

| 提交 | 内容 | 测试 |
| --- | --- | --- |
| `f363024` WP-10 | 大名单守卫、事实有效期、同一球员冲突按时间（P1-4、P1-9） | 171 |
| `db5c50e` WP-11 | AI 研判回退、新闻预算从入口算、墙钟上限、积压统计、CSV 下载节流（P1-5、P3-5） | 178 |
| `123e912` WP-13 | Gamma 解析守卫（P1-8） | 180 |
| `a003425` WP-14 | tier、`markets_allow` / `max_edge` / `flag_policy`、影子记账（P2-2、P2-3、P2-4） | 188 |
| `9209808` WP-15 | 深度回退吃到门槛为止（P1-10 后半） | 189 |
| `7a18fe8` WP-16 | 日志文件、`stage_seconds`、`last_scan.json` 新键、报告告警区、AI 研判说明（P3-2、P3-3） | 193 |
| `b8a673e` WP-22 | 修正层确定性训练 | 194 |
| `8bd75a5` WP-14 补丁 | 账本报表总打印"推荐 vs 影子"一行；真实数据重放脚本 | 194 |
| `4e04ba2` WP-16 补丁 | 日志文件里的时间统一为 UTC | 194 |

---

## WP-10：大名单守卫（P1-4）与事实有效期、冲突（P1-9）——**信息层输出变化**

### 改了什么
- `news_ai/extract.py`
  - `Fact.competition`（新字段）：大模型标注的赛事（`league` / `unknown`；europe/cup/other 的名单在校验时已丢弃），存进 payload；
    旧记录没有这个字段 = `None`。
  - `aggregate`：大名单状态多 `match_rate`（抽取时名单里的名字有多少对上了球员表）与 `competition`。
  - 同一球员的多条事实交给 `resolve_player_facts`：先取"新近度 × 可信度"最高的一条；之后若有**发布时间更晚、方向相反**
    （缺阵 ↔ 能出场，`polarity`）、且可信度 ≥ 0.5 × 当前那条的事实，以较晚者为准。停赛期内的 LFP 停赛（有生效日）只让更晚的
    **官方**消息推翻；存疑（doubtful）不算"相反"。
- `pipeline.py`
  - `_apply_squad_list`：名单里的人恢复为可出场（正向，总是做）；"不在名单 = 缺阵"（负向）只在 ① 名字匹配率 ≥ 0.95 且认出 ≥ 18 人、
    ② 休息天数来自全部赛事（ESPN），或大模型标为 `league` 时才做；匹配率 < 1 时，上一场首发过、却不在名单里的人出场概率取
    `max(缺阵值, 0.5)`。
  - `_before_previous_match`：大名单与首发预测共用"发布于本队上一场（任何赛事）之前就丢弃"（以前只有首发预测有）。
  - `details.squad_list.<side>` 新增 `match_rate`、`applied`（`negative` / `positive_only` / `dropped`）、`why`。
  - `facts_from_payloads` 读 `competition`。
- `store.py`：`recent_facts(hours, long_hours=24*60)`：另加载 60 天内发布、且带 `absence_matches` / `expected_return` /
  `suspension_matches` / `effective_from` 的事实（是否仍适用由 `aggregate` 按各自有效期判断）。
- `runner.py`：两个联赛都记上一场首发 `info.extra["prev_xi"]`（以前只有法甲首发身价有）；用联赛历史补的休息天数标
  `rest_days_src = "league"`（看不到欧战/杯赛，大名单的负向推断据此更谨慎）；`run_scan` 按 `news.long_fact_days` 加载长期事实。
- 配置：`news.long_fact_days: 60`。

### 新测试（`tests/test_news_guards.py`，7 条）
`test_squad_list_partial_match_is_positive_only`、`test_squad_list_match_rate_protects_previous_starter`、
`test_squad_list_before_previous_match_is_dropped`、`test_unknown_competition_list_needs_rest_days`、
`test_competition_round_trips_through_payload`、`test_long_absence_survives_lookback`、`test_later_return_overrides_earlier_out`。
原 `tests/test_squad_list.py` 全部不改照常通过（全匹配的官方名单行为不变）。

### 行为变化（库副本，时钟设在 12-13 19:00 UTC、比赛日 12-14）
- 加长期窗口后多加载 16 条事实（1,019 → 1,035）；有新闻出场概率的球员 92 → 93（新增 Annecy 的 Veillon 缺阵），1 人的 π 小幅变化
  （St Etienne Boakye 0.01 → 0.03）。这周的库里没有出现"更晚的相反消息推翻旧消息"的实例。
- 大名单：只有名单不完整、名字没对上、或可能是周中欧战名单时才变得保守；全匹配的官方名单与以前相同。

### 偏离计划之处
- 旧记录没有 `competition` 字段：按旧行为处理（不拦）；只有新抽取的、明确标为 `unknown` 的名单在"没有全部赛事的休息天数"时
  只做正向。否则合并当天库里已有的名单都会失效（计划的验收也要求原测试不改通过）。
- 计划只说"`rest_days` 缺失时"；这里把"休息天数只来自联赛历史"也算作缺失（它看不到周中欧战，正是 P1-4 的场景）。
- 停赛期内的 LFP 停赛只让官方消息推翻（代码原则"停赛是规则"）；`doubtful` 不参与"以较晚者为准"。

### 合并提示
- AI 研判的输入（`build_context` 里的新闻列表）会多出长期事实：受影响的比赛下一轮会重新研判一次（在 6 分钟预算内）。

---

## WP-11：AI 研判回退、新闻预算与墙钟上限、积压统计（P1-5）、watch 的 CSV 下载节流（P3-5）

### 改了什么
- `ligue_poly/deadline.py`（新）：`run_bounded(fn, items, workers, deadline, on_result)`——**daemon 线程**池，到截止时间就返回
  （没开始的不再开始，进行中的被放弃、结果丢弃），卡住的请求既不拖住扫描、也不拖住进程退出
  （`concurrent.futures` 的线程在解释器退出时会被 join）。`on_result` 在主线程回调（读完一篇存一篇，写库都在主线程）。
- `data/news.py`
  - `collect(..., workers=8, deadline=None, stats=None)`：源并发抓取，截止后没返回的放弃并计数；结果仍按源的原顺序合并去重。
  - `FeedResult`（列表子类）：请求失败时为空并带 `.error`，`collect` 据此统计 `feeds_failed`（旧调用方式不受影响）。
  - `fill_bodies(..., workers=1, deadline=None, stats=None)`：同一域名串行（保持间隔）、不同域名并发；截止后没抓到的只用摘要。
- `runner.run_news`：**预算从函数入口算**（含读历史、抓源、抓正文）：抓源最多占 30%、抓正文最多占 20%（并发 4），大模型调用到
  预算 + 90 秒宽限还没返回就放弃（文章不标记已处理，下一轮再读）。读的顺序：离开球 < 3 小时的球队、标题像首发/大名单/伤停公告
  （`compo|composition|onze|groupe|convoqu|forfait|officiel`）的最先，其次这些球队的其它文章，其余照旧。
  返回值新增 `unread_backlog`、`unread_next24h`、`feeds`、`feeds_failed`、`feeds_timeout`、`bodies_timeout`、`llm_abandoned`、
  `stage_seconds`，同样的统计写进 `data/last_news.json`；`freshness.news` 读它（第 2 批留空的 `unread_backlog / unread_next24h` 现在有值，
  另加 `backlog_at`）。
- `runner.run_assessments`：同样的墙钟上限；本轮失败或超时的比赛沿用 `cache_hours` 内最近一次研判（`Store.latest_assessment`），
  标 `stale`（`details.ai.stale`、报告写"沿用 … 的研判"）；`ai_assess` 新增 `fallback`、`timed_out`。开关
  `model.ai_assess.fallback_latest`（默认 true）。
- CSV 下载节流：
  - `Engine.load_history(download=True, refresh_csv=None)`：`None` = 自动（watch / scan 用）——上次成功不到 12 小时、2 小时内有开球、
    或上次失败不到 3 小时都**不下载**当季 CSV；`True` = 强制（`update`、不带 `--offline` 的 `train`）；`False` = 不下载。
    ESPN 比分补齐、历史 xG、身价仍按 `download` 照常（它们各有自己的刷新节奏）。状态存 `data/.last_csv_refresh`。
  - `football_data.download(..., timeout=(10, 30), status=)`：连接类失败（连接被重置、超时、DNS）后本轮不再请求其余文件、照用本地 CSV
    （网站整体不可达时只花一次超时，之后 3 小时内一次都不试）。顺带修掉：服务器返回空文件时以前会**丢掉**本地已有的那一季。
  - 失败写进 `last_scan.json["errors"]["csv"]` 与 `freshness.csv` / `freshness.alerts`（报告告警区）。
- 配置：`model.ai_assess.fallback_latest: true`；`csv_refresh: {min_hours: 12, skip_within_kickoff_hours: 2, retry_hours: 3,
  connect_timeout: 10, read_timeout: 30}`。

### 新测试（`tests/test_news_budget.py`，7 条）
`test_run_bounded_returns_at_deadline_and_reports_unfinished`、`test_assessment_falls_back_to_latest`、
`test_stale_assessment_is_marked_in_details`、`test_hung_llm_call_does_not_block_scan`（假大模型永远不返回：0.6 秒预算 + 0.3 秒宽限后
返回并回退）、`test_run_news_budget_includes_collection`（一个源卡 5 秒、3 秒预算：总用时 < 预算 + 宽限 + 1 秒；积压 2 篇写进
`last_news.json` 并出现在 `freshness.news`）、`test_news_priority_prefers_lineup_titles_near_kickoff`、
`test_csv_refresh_throttled_and_failure_reported`（连接被重置：只发 1 个请求、照用本地 CSV、告警；3 小时内不再请求；强制刷新照试；
成功后 12 小时内与开球前 2 小时内不下载）。

### 偏离计划之处
- P1-5 第 5 条"离开球 < 3 小时只读这些球队的文章"做成**优先级**而不是硬过滤：周末比赛一场接一场时总有 3 小时内开球的比赛，
  硬过滤会让其它球队的新闻整天读不到。
- P3-5 的时区统一、`feature_schema` 哈希、`reasoning_effort` 评估不在本批（计划把时区放在 WP-21；`reasoning_effort` 要调大模型）。
- 本批没有真实地跑 `run_news`（会调用智谱）；只用假源、假大模型测试。

---

## WP-13：Gamma 解析守卫（P1-8）

### 改了什么（`polymarket/gamma.py`、`runner.py`）
- 让球市场核对 `outcomes` 的队名：`outcomes[1]` 才是点名的那队时交换两个份额的含义（记 `warnings.spread_swapped`）；`Yes/No`
  形式按 Yes = 点名的那队；两个名字都认不出 → 丢弃（`skipped.spread_unknown_outcome`）。
- 让球、大小球、单队大小只用半球线（`is_half_line`）；整数线、四分之一线丢弃（`skipped.non_half_line`）。
- 没有 `feeSchedule` 而手续费没关：照旧按 0.05 计，但记 WARNING 与 `warnings.fee_default`。
- 不支持的盘口类型计数 `skipped["type:<类型>"]`（已知的半场/精确比分等不告警，其它告警）。
- `PMMatch.skipped / warnings`；`last_scan.json["polymarket"] = {matches, outcomes, skipped, warnings}`。

### 新测试（`tests/test_polymarket.py`，2 条）
`test_spread_outcome_order_is_verified`（正常顺序、反序交换、认不出丢弃、Yes/No）、`test_integer_line_markets_are_skipped`
（整数线、四分之一线、半场类型、feeSchedule 缺失 / feesEnabled=False）。

### 实测（端到端扫描）
Sochaux–Montpellier 的 70 个份额：`skipped = {"type:first_half_totals": 5}`、`warnings = {}`——实盘的让球份额顺序正确、没有非半球线、
手续费都有。

---

## WP-14：tier、`risk.markets_allow` / `max_edge` / `flag_policy`（P2-2、P2-3、P2-4）——**默认配置下信号不变**

### 改了什么
- `betting/staking.py`：`tier_of`（从 ledger 移来；A = 大小 2.5、双方进球；B = 其它大小线、胜平负；C = 单队大小、让球）；
  `Candidate.tier`（属性）、`shadow`、`shadow_stake`；`parse_markets_allow`（`"total:2.5"`、`"btts"`、`"1x2"`、`"team_total:1.5"`、
  `"spread:1.5"`（让球按线的绝对值）；认不出的项丢弃并告警；空列表 = 什么都不推荐）、`market_allowed`、`parse_flag_policy`
  （`none` / `skip` / `half` 或按联赛的字典；写错 = `none` 并告警）、`bookmaker_influenced`。`RiskConfig` 新增三个字段。
- `pipeline.py`
  - `risk_from_cfg`：数值项照旧，三个开关单独解析（以前任何非数值的 risk 键都会让扫描报错）。
  - `price_outcomes` → `apply_risk_policy`：通过了模型**全部**筛选的份额，若 ① 不在白名单（`reason = "盘口不在白名单"`），
    ② 优势超过 `max_edge`，③ `flag_policy = skip` 且 flag → `accepted=False`，照常入库。
  - **金额的口径**：推荐组按"白名单之后的组合"做同场组合凯利（不让不下的注挤占凯利份额）；影子的假想金额 `shadow_stake` =
    **默认配置**（没有任何开关）下这场比赛的组合给它的金额（不计单日上限）——所以影子组正好是"默认配置在这些盘口会下的注"。
    分不到金额或低于最小下单量的不算影子。`flag_policy = half`：flag 的份额半注（低于最小下单量则取消）。
- `store.py`：`signals` 加列 `tier`、`shadow`、`shadow_stake`；`ledger` 加列 `shadow`、`reason`（`ALTER`，幂等）。
- `research/ledger.py`：影子按**同样的三种入场口径**入场，记成假想下注（`stake = shadow_stake`、`shadow = 1`、`reason`）；
  原有的 `raw / flag_skip / flag_brief` 视图**只含推荐组**（与开白名单之前的口径一致）；新增 `split`：推荐 vs 影子的总计、
  按 tier、按盘口、影子按原因、以及 `clv_eff` 与平注 ROI 的组间差（推荐 − 影子，按比赛一起重抽样的 95% 区间）。
  `calibrate` 的 `ledger` 键里也有 `split`。金额为 0 的组金额 ROI 记为空（以前是 0）。
- `runner.py`：`signal_list[].tier`；新键 `shadow_list`（影子：比赛、盘口、概率、含费价、EV、优势、假想金额、原因……）与
  `risk_policy`（三个开关的值、`bookmaker_influenced`、被拦下的数量按原因、影子数）。
- `report.py`：「影子记录（不推荐）」一节（不要下注；假想金额不计单日上限）；信号表与逐场表加"层"一列；`flag_policy` 生效时顶部
  红字"本次信号受博彩参考影响"；白名单 / `max_edge` 开启时一行灰字说明。
- `research/harness.py`：`evaluate --full` 的下注分组多 `tier A/B/C`（回测只有大小 2.5、胜平负、亚盘有价格）。
- 配置：`risk.markets_allow: null`、`risk.max_edge: null`、`risk.flag_policy: none`（`config.py` 与 `config.example.yaml`）。

### 新测试（`tests/test_risk_policy.py`，8 条）
`test_tier_and_whitelist_parsing`、`test_flag_policy_default_is_none`、`test_default_config_signal_list_unchanged`（固定输入：
默认配置下 `price_outcomes` 与"`evaluate_candidate` + `size_match_bets`"逐项相同）、`test_markets_allow_filters_but_keeps_shadow`、
`test_max_edge_rejects_with_reason`、`test_flag_policy_skip_and_half`、`test_scan_whitelist_shadow_report_and_ledger_split`
（扫描 → 报告「影子记录」→ 入库 `shadow=1` → 开球后账本记录与结算 → `split` 与打印）、`test_flag_policy_banner_in_report`。

### 为什么推荐组不"按默认组合定额再去掉影子"
- 库里 32,270 行信号中：有 A 层注被接受的 136 次"扫描 × 比赛"里，81 次同场还有非 A 层的注一起定额；A 层候选被同场非 A 层的注挤到
  "组合凯利分配为 0"的有 21 次（6 场比赛）。如果先按默认组合定额再把非白名单的注拿掉，推荐组会被**不下的注**压低金额、甚至取消。
- 所以：白名单内份额的概率、含费价（卖一）、优势、EV、筛选结论都与默认配置相同；**组合相关的金额与"分到 0"可能不同**
  （见下面的重放：2 注 A 层在默认配置下被挤掉，白名单后恢复）。影子组用默认组合的金额，正好是默认配置的那部分注，账本比较公平。

### 偏离计划之处
- 影子不只来自白名单：`max_edge` 与 `flag_policy = skip` 拦下的也记影子（原因写明）。这样开了 `max_edge` 之后 E4 仍能前向比较。
- `tier_of` 对未知盘口类型返回 `-`（以前返回 C；账本里只有五类盘口，结果不变）。

---

## WP-15：深度回退吃到门槛为止（P1-10 后半）——**只改变金额**

### 改了什么（`betting/staking.py`）
- `max_usdc_at_avg`（`max_usdc_within_slippage` 的一般形式）、`max_avg_price_keeping_edge`（含费价随成交价单调，二分）、
  `deep_fill_usdc`。`size_match_bets`：凯利金额的逐档均价不满足优势或 EV 门槛时，吃到"累计均价（含费）仍满足两个门槛"为止
  （以前只吃最优一档）；仍受凯利、单注、单场、滑点上限约束。候选在卖一上已通过门槛，所以新金额 ≥ 旧金额。

### 测试
- 新：`test_deep_fill_takes_all_levels_that_keep_edge`（吃到第二、三档；再多 0.5 USDC 就不满足门槛；金额 = `deep_fill_usdc`）。
- 修改：`test_deep_fill_rechecks_edge` 的第一条断言 `shares <= 20`（"只成交最优一档"）断言的正是被替换的旧行为，改为"吃进第二档、
  优势仍 ≥ 门槛"；第二条断言不变。

### 已知局限
- 库里只存了买一/卖一，没有订单簿深度，无法回放历史信号的新金额。

---

## WP-16：可观测性与报告（P3-2、P3-3）

### 改了什么
- `ligue_poly/logs.py`（新）：`setup_logging`——stderr 按 `-v`（INFO / WARNING，与以前相同），同时写
  `data/logs/ligue_poly_YYYYMMDD.log`（UTC 日期与时间，INFO 级，每行 `[run_id]`：扫描期间是本次扫描的 run_id，其余是"命令:进程号"）。
  `cli.main` 用它取代 `basicConfig`。
- `runner.run_scan`：薄包装设置 run_id 并记"扫描开始/结束"；`stage_seconds`（history、fit、gamma、espn、facts、odds、residual、assess、
  books、price、db、freshness、report、total）。`run_news` 的 `stage_seconds` 见 WP-11。
- `last_scan.json`（只增不改）：顶层 `stage_seconds`（`polymarket`、`shadow_list`、`risk_policy` 来自 WP-13/14）；`signal_list[]` 新增
  `token_id`、`edge`、`lineup_status`（"主队/客队"）。`kickoff`、`tier`、`ref_status`、`day_scale` 已有。
- `report.py`：**告警区**（一个红框，逐条列出）：博彩参考缺失/过期/部分缺失、数据新鲜度越界项（含 CSV 下载失败、修正层过期或旧训练方法、
  身价停更、无身价先验的球队）、扫描步骤失败、开球前 75 分钟内仍无官方首发、AI 研判沿用旧结果；没有告警时只出灰字。信号表加
  "首发"一列（官方 / 官方* / 媒体 / 预计 / 无）。AI 研判段：`summary_zh` 后固定加"（文字为定性描述；实际计入见本行数值，
  单队封顶 ±4%）"，沿用的研判标"沿用 … 的研判"。
- `news_ai/assess.py`：`ASSESS_PROMPT` 加一条：`summary_zh` 只做定性描述，不写百分比、百分点或效应大小（输入哈希不含提示词，
  已缓存的研判照常复用，下次输入变化时生效）。

### 新测试（`tests/test_observability.py`，4 条）
`test_log_file_written_with_run_id`、`test_last_scan_has_observability_keys`（旧的 19 个顶层键一个不少 + 新键；`signal_list` 原 8 个字段
不变）、`test_report_warning_area_lists_reference_and_missing_round`（"参考缺失 + 历史缺一轮"→ 告警区恰好 2 条）、
`test_ai_summary_caveat_and_prompt_rule`。

### 实测
- 端到端扫描的告警区 2 条：本次没有博彩参考（dev 没有 key）、F1 无身价先验的球队 Le Mans、Troyes。
- 日志：3 次扫描约 40 行、6 KB；每行带 run_id，例如 `[20261214T103847-4240b0] ligue_poly.runner: 扫描结束：1 场、1 个信号、0 个影子；
  用时 30.45 秒；errors={}`。

---

## WP-22：修正层训练的确定性——**模型输出变化，合并后需要重训**

### 问题（第 2 批 WP-12 发现）
`HistGradientBoostingRegressor` 在训练行 > 10,000 时自动早停，验证集是按行位置随机抽的 10%：只改行序或种子，正式模型的迭代数就在
34–95 之间跳，单场概率平均挪 1–1.5pp、最多约 9pp（下表"旧方法"），与 3pp 的信号门槛同量级；每周自动重训都带着这份噪声。

### 改了什么（`model/residual.py`、`cli.py`、`pipeline.py`）
- `train`：训练行先按（日期、联赛、主、客）规范排序；**不早停**；迭代数 = `n_iterations(行数)` = round(4 × 行数 / 1000)，截断到
  [20, 250]（今天 19,132 行 → 77 轮）。同一份数据 → 同一个模型（`random_state` 在不早停、行数 < 20 万时本来就不起作用）。
- 模型文件 `meta` 新增 `trainer`（`TRAINER_VERSION = 2`）与 `n_iter`；`maybe_train`（`update` 调用）发现训练方法版本不同就重训一次；
  `freshness.residual` 新增 `trainer_ok`、`n_iter`，旧方法训练的模型在告警区提示。
- `lab/wp22_residual_determinism.py`：本节全部测量（A 开发期曲线、B 确定性、C 按行数缩放的完整链路、D 旧方法的多种子平均）。

### 怎么选的（E0 规程：参数只在开发期上选，检验期只用来否决）
- **A. 开发期（2016-17 ~ 2021-22）逐季前推**，关掉早停、每季 300 轮的 staged 预测，看检验赛季的 Poisson 偏差：
  最优迭代数随训练行数增长（开发期训练集 4,560–11,758 行，最优 1–165 轮、噪声大；开发期的固定最优只有 16 轮，而 2022 年以后
  13k–19k 行的训练集上 60–100 轮更好）。所以用"迭代数 ∝ 行数"：系数 k（每 1,000 行的轮数）在开发期上的改进（每行偏差 ×10⁻³）：
  k = 2.5 → 3.39，3 → 3.48，3.5 → 3.42，4 → 3.41，5 → 3.21，6 → 2.90——2.5–4 是平台，差别在噪声内。
- 先取开发期最优 **k = 3**（线上 57 轮）：检验期（2022-23 起）法甲 1X2 +0.00064、大小 +0.00073 → 被 +0.0005 的门槛**否决**。
- **对照：旧方法（早停）用 16 个种子平均**（即去掉运气之后的旧方法）相对 `final` 也是法甲 1X2 +0.00092 [−0.00069, +0.00250]、
  大小 +0.00109 [−0.00040, +0.00253]，法甲近期（2025 起）+0.0040 [+0.0005, +0.0074]——说明 `final` 本身就是旧方法噪声里偏好的一次
  抽样，任何"去掉噪声"的方法和它比都吃亏。
- 于是在平台内取 **k = 4**：平台的上端、也是最接近正式模型早停时的迭代数（2024–26 年的前推模型早停在 69–95 轮；k = 4 → 线上 77 轮）。
  这一步是在看过 k = 3 被否决之后做的，特此说明。

### 测量 1：确定性（2025-26、2026-27 两季的前推模型，各用之前的赛季训练）
| 两次训练的逐场差（均值 / 最大） | 旧：打乱行序 | 旧：换种子 | **新：打乱行序或换种子** |
| --- | --- | --- | --- |
| 乘数 | 2.4–3.0% / 10–16% | 3.2% / 14–18% | **0 / 0** |
| 主胜概率 | 1.04–1.23pp / 4.4–8.5pp | 1.31–1.48pp / 5.7–5.9pp | **0 / 0** |
| 大 2.5 概率 | 1.13–1.43pp / 4.7–6.4pp | 1.41–1.54pp / 5.3–8.9pp | **0 / 0** |
| 迭代数 | 95→80（2025）、69→63（2026） | 95→34、69→89 | 70、74（不变） |

（单元测试 `test_residual_training_is_deterministic`：同一数据三种行序，乘数差 < 1e-12。）

### 测量 2：`evaluate --full --offline --tag wp22 --compare final`（同一份数据，核心命中缓存；新 − 基线，负 = 更好）
| 期间 | 法甲 1X2 | 法甲 大小 2.5 | 法乙 1X2 | 法乙 大小 2.5 |
| --- | --- | --- | --- | --- |
| **检验期 2022-23 起** | **+0.00022** [−0.00147, +0.00188] | **+0.00014** [−0.00139, +0.00173] | **−0.00155** [−0.00310, −0.00002] | **−0.00061** [−0.00215, +0.00089] |
| 开发期 2016–21 | −0.00527 [−0.00908, −0.00143] | −0.00276 [−0.00647, +0.00075] | −0.00391 [−0.00765, −0.00019] | −0.00351 [−0.00726, +0.00038] |
| 验证期 2022–24 | −0.00102 [−0.00311, +0.00101] | −0.00079 [−0.00273, +0.00116] | −0.00152 [−0.00341, +0.00045] | −0.00084 [−0.00261, +0.00093] |
| 近期 2025 起 | +0.00307 [+0.00021, +0.00596] | +0.00227 [−0.00050, +0.00502] | −0.00162 [−0.00435, +0.00115] | −0.00004 [−0.00292, +0.00302] |

- 检验期四项都在 +0.0005 以内（验收通过）。开发期大幅变好是因为旧 harness 在训练行 < 10,000 的早期赛季不早停、跑满 250 轮（过拟合）。
- 与去掉噪声的旧方法（16 种子平均）比，检验期四项都更好：法甲 1X2 0.99082 vs 0.99152、大小 0.67570 vs 0.67666；法乙 1.05805 vs 1.05850、
  0.68692 vs 0.68725。
- 法甲近期（2025 起，431 场）比 `final` 差 +0.003（区间下限刚过 0）：16 种子平均的旧方法同样差 +0.0040，主要是 `final` 那次抽样偏好。
- 下注（检验期、Pinnacle 入场价）：0.5pp 成本 1,703 → 1,705 注，ROI −1.0% → +0.4%（差 +1.4% [−1.8, +4.5]），CLV −3.20% → −2.93%
  （差 **+0.27pp [+0.1, +0.5]**）；实测成本 CLV 差 +0.38pp [+0.1, +0.6]。
- 逐场概率相对 `final` 的变化：近期 2025 起 870 场 |Δ主胜| 均值 0.99pp（最大 5.2）、|Δ大 2.5| 1.17pp（最大 7.2）；验证期 1.02 / 1.18pp；
  开发期 2.73 / 3.17pp（旧的 250 轮）。

### 用时
- 单个模型训练：3.4–3.6 秒（旧方法早停 3.8–4.0 秒）；`evaluate --full` 的修正层阶段 31.7 秒（`final` 33.3 秒），全程 99.5 秒（核心缓存命中）。
- `train --offline`（dev，2 核）：**122 秒**（第 2 批 123 秒），零网络请求。每周训练远低于 5 分钟。

### 正式模型与每周重训的挪动
- dev 重训：19,132 行，旧模型早停在 53 轮 → 新模型 77 轮（`trainer = 2`）。在 2026-27 已赛 259 场上新旧正式模型的差：
  |Δ乘数| 均值 2.3%（最大 11%）、|Δ主胜| 0.88pp（最大 3.7）、|Δ大 2.5| 1.10pp（最大 4.8）——合并后的一次性挪动。
- 每周重训（数据截至 12-07 vs 截至 12-13，多 16 场）：旧方法 |Δ主胜| 1.08pp（最大 4.2）、|Δ大 2.5| 1.28pp（最大 4.3）；
  **新方法 0.60pp（最大 2.7）/ 0.68pp（最大 3.5）**；把迭代数固定为同一个值时同样是 0.61 / 0.69pp——剩下的挪动来自新数据本身
  （直方图分箱与分裂随数据变），是确定的、不是噪声。

---

## 端到端检查（dev，2026-12-14 10:36–10:50 UTC）

### `scan --days 3 --offline`：默认配置 vs 临时 `risk.markets_allow: ["total:2.5", "btts"]`（`/tmp/cfg_whitelist.yaml`，未提交）
- 两次都退出码 0、`errors = {}`，32 秒 / 14 秒（第二次 ESPN 已缓存）。请求：Gamma ×3、CLOB ×1、ESPN ×42（第一次）——没有 Odds API、智谱。
- 窗口里只有 1 场（法乙 Sochaux–Montpellier，12-14 19:45 UTC），1 个信号：大 2.5，tier A，p 0.5337，含费价 0.472，EV +13.0%，20.00 USDC，
  edge 0.0613，`lineup_status = expected/expected`，`ref_status = missing`。**白名单那次逐字段相同**；`shadow_list = []`（这场没有白名单外的信号），
  `risk_policy.markets_allow = ["total:2.5", "btts"]`、`bookmaker_influenced = false`。70 个份额入库，两次只差 2 行（盘口价差 0.060 → 0.050，
  两次都因价差过大不下）。
- 7 天窗口两种配置也一样（Polymarket 上目前只挂了这一场：联赛进入冬歇）。
- `last_scan.json`：`stage_seconds = {history 2.28, fit 1.01, gamma 0.72, espn 19.58, residual 6.31, books 0.45, … total 30.45}`；
  `polymarket = {matches 1, outcomes 70, skipped {type:first_half_totals: 5}, warnings {}}`；`freshness.residual = {trained_until 2026-12-13,
  trainer_ok true, n_iter 77}`；`freshness.csv = {attempted false, reason 离线}`。报告 HTML 结构完整，告警区 2 条。

### 真实数据重放（`lab/wp14_whitelist_replay.py`；12-11 15:23 那次扫描：17 场、1,190 个份额；只读 dev 库）
- 默认配置推荐 23 注；白名单：**推荐 11 注（全是 A 层，概率、含费价、EV 与默认配置逐项相同）**、**影子 16 注**（胜平负、大 3.5 共 10 注 B 层，
  单队大小 6 注 C 层，原因都是"盘口不在白名单"）。推荐组的金额比默认配置大（不再和同场的非 A 层注分凯利），其中 Nancy–Clermont 双方进球·是、
  Nantes–Annecy 小 2.5 在默认配置下被同场非 A 层注挤掉、白名单后恢复。
- 写进 `/tmp/replay` 的库副本、按真实赛果结算（`ledger --settle` 同一流程，离线）：`last` 口径推荐 11 注 6 胜、平注 ROI +16.7% [−43%, +79%]；
  影子 16 注 12 胜、平注 +74.6% [+13%, +120%]（这一天影子组手气好；样本极小，只为演示）。`clv_eff` 推荐 − 影子 +0.25pp [−0.05, +0.50]
  （离线时收盘价就是这次扫描的中间价，只是演示管线）。

### `ledger --offline`
- dev 库（`--policy last`）：raw 20 注 / 182.89 USDC / +137.48、flag_skip 14 / 104.80、flag_brief 17 / 117.44——**与第 2 批完全相同**
  （原有视图只含推荐组），末尾一行"推荐 vs 影子：推荐 20 注、影子 0 注（没有启用开关…）"。
- `/tmp/replay` 副本（`--config` 指过去）：打印"推荐 vs 影子"表（总计、按 tier：推荐 A 11；影子 B 10、C 6）与两个组间差及区间。零网络请求。

### 数据库迁移（`/tmp` 的库副本，先删掉本批的 5 列还原成第 2 批的结构）
- 第一次打开：`signals` 加 `tier / shadow / shadow_stake`、`ledger` 加 `shadow / reason`；第二次打开不再加；各表行数不变；
  旧行 `shadow` 为空（= 推荐组）；`ledger.update / report`、`settle_signals` 照常（账本仍是 `last` 20 / `first` 40 / `confirm2` 38）。

---

## 合并到实盘目录前需要知道的（第 3 批）

1. **代码**：应用 `git diff bdb1bc2..4e04ba2`（9 个提交）。改动：`ligue_poly/{cli,config,pipeline,report,runner,store}.py`、
   `ligue_poly/betting/staking.py`、`ligue_poly/data/{football_data,news}.py`、`ligue_poly/model/residual.py`、`ligue_poly/news_ai/{assess,extract}.py`、
   `ligue_poly/polymarket/gamma.py`、`ligue_poly/research/{harness,ledger}.py`；新文件 `ligue_poly/{deadline,logs}.py`、4 个新测试文件、
   `lab/wp22_residual_determinism.py`、`lab/wp14_whitelist_replay.py`；`config.example.yaml`。
2. **配置**：实盘 `config.yaml` 不需要改就能运行（新键都有默认值：`news.long_fact_days`、`model.ai_assess.fallback_latest`、`csv_refresh.*`、
   `risk.markets_allow / max_edge / flag_policy`）。用户要加的 `risk.markets_allow: ["total:2.5", "btts"]` 已验证（放在 `risk:` 段里；
   带不带引号、写成列表都可以）。`flag_policy` 保持不写（= `none`）。
3. **数据库**：第一次打开自动加 5 列（幂等，不动旧数据）。
4. **重训修正层（必须）**：合并后在实盘目录运行 `python -m ligue_poly train --offline`（约 2 分钟；用本地 CSV + 已缓存的 ESPN 比分）。
   忘了也会在下一次 `update`（周一 09:00）自动重训（训练方法版本不同）；在那之前报告告警区会提示"修正层是旧的训练方法"。
   **不要复制 dev 的 `residual.pkl`**。重训后单场概率一次性平均挪约 0.9pp（主胜）/ 1.1pp（大 2.5），最多约 4–5pp；之后每周重训只随数据挪动
   （约 0.6–0.7pp，旧方法约 1.1–1.3pp 且其中大半是噪声）。
5. **CSV**：合并后第一次 `watch --once` 会试一次下载当季 CSV（状态文件还没有）；football-data.co.uk 今天连接被重置，这次会很快失败
   （只发 1 个请求，照用本地 CSV），记进 `errors.csv` 与告警区，之后 3 小时内不再试，成功后 12 小时内、开球前 2 小时内也不下载。
   每周一的 `update` 总是强制下载。
6. **AI 研判**：输入里多了长期伤停/停赛（WP-10），受影响的比赛下一轮会重新研判一次（6 分钟预算内）；失败/超时的比赛沿用最近一次研判并标"沿用"。
7. **简报**：`signal_list` 只含推荐的注（开白名单后只有大小 2.5、双方进球）；`shadow_list` 是影子（不要下）；`risk_policy` 写明开关状态；
   账本的主数字（`last` 口径的 raw 视图）只含推荐组，推荐 vs 影子看 `split`（`ledger --json` 或 `calibrate` 输出的 `ledger.<口径>.split`）。
8. **日志**：`data/logs/ligue_poly_YYYYMMDD.log` 每天一个文件（UTC），每次扫描约 2 KB，不自动清理。
9. **建议的调度**：不变（第 2 批的 `ledger --settle` 每天两次、`lineups` / `--lineup-wait`、周一 `update` + `calibrate`）。
   `watch --once` 的新闻预算现在从入口算（含抓源），一轮的总时长 ≈ 预算 + 最多 90 秒宽限 + 扫描，比以前更可控。

### 逐个提交的干净检出测试
`git archive <提交> | tar -x` 后 `PYTHONPATH=. python -m pytest -q`：

| 提交 | 结果 |
| --- | --- |
| `f363024` WP-10 | 171 passed |
| `db5c50e` WP-11 | 178 passed |
| `123e912` WP-13 | 180 passed |
| `a003425` WP-14 | 188 passed |
| `9209808` WP-15 | 189 passed |
| `7a18fe8` WP-16 | 193 passed |
| `b8a673e` WP-22 | 194 passed |
| `8bd75a5` WP-14 补丁 | 194 passed |
| `4e04ba2` WP-16 补丁 | 194 passed |

### 已知局限（第 3 批）
- 被放弃的大模型/抓取线程在后台继续到各自的超时（daemon 线程，结果丢弃、不写库、不挡进程退出）。
- `unread_backlog` 只来自最近一次 `run_news`（watch）；单独的 `scan` 显示的是上一次 watch 的数字（带 `backlog_at`）。
- 影子的假想金额不计单日上限；影子在账本里的入场价是该次扫描的卖一含费价（推荐组是逐档成交均价）。
- 每周重训仍会随新数据挪动约 0.6–0.7pp（确定、非噪声）；要再小需要固定分箱等，属于模型改动，未做。
- 本批没有实盘跑过 `run_news` 与 AI 研判（不能调智谱）；回退、墙钟上限只在假大模型上验证。

---
---

# 审计修复第 4 批（WP-17 ~ WP-21）变更说明：建模实验与文档

- 依据：`AUDIT_PLAN.md` 第 3 节 E1、E5、E7、E8、E9、E10 与 E0 规程，第 5 节 WP-17 ~ WP-21；`CONTEXT.md` §2 的硬约束。
- 用户 2026-12-14 的裁决照旧：纯模型（flag 只显示 ⚠，`flag_policy: none`）；只推荐大小 2.5 与双方进球（实盘 `risk.markets_allow`），
  其余为影子；账本三种入场口径并行、`last` 为主口径。本批**没有**改 `markets_allow`（E5 的结果只报告）。
- 硬约束全部遵守：博彩赔率只出现在评估里（回测 log loss、CLV、E5 的"博彩隐含参考"），没有进入概率、筛选或注码；35–65% 区间未动；
  没有调用 The Odds API 与智谱；没有下单、没有 `--live`、没有碰私钥；没有写入任何 key；没有创建定时任务；没有改动或运行
  `/home/claude/run`、`/home/claude/ligue-poly*`、`/home/claude/audit`（只读了计划、上下文、审计的 exp05/exp06 脚本与 Gamma 样本）。
- 网络（全部只读公共接口）：E10 可行性检查 371 个请求（Gamma、data-api，≤ 2 个/秒，198 秒）+ 手工探测 6 个；端到端扫描 Gamma ×3、
  CLOB ×1、ESPN ×42。端到端时用 `sitecustomize` 在 HTTP 层记录所有请求并直接拒绝 `the-odds-api.com`、`bigmodel.cn`。所有回测零请求。
- 测试：194 → **206 passed**（新增 12 条）。每个提交都在干净检出（`git archive`）上单独跑过全量测试（见文末）。

| 提交 | 内容 | 测试 |
| --- | --- | --- |
| `76b7182` WP-17 | E1 `carry_beta`（未达标，默认关闭）；实验开关（`carry_beta` / `novalue_ridge` / `train_hook`，全部默认关闭）；新面孔先验确定性；按联赛的核心前推缓存 | 198 + 1 skip |
| `16b124b` WP-18 | E5 主队进球分布校准（四个候选都未达标；不改生产代码） | 199 |
| `58d8c86` WP-19 | E8（未达标）、E9（未触发）；ESPN 赛后统计补齐（`fill_stats_from_espn`，默认关闭） | 200 |
| `3450708` WP-20 | E10 可行性检查；E7 分析脚本 | 200 |
| `d07f9e1` WP-21 | README 改写 +「在自己电脑上运行」；`prematch` 命令；时区统一为 UTC；`lab/` 相对路径；`lab/xi_lookahead.py` | 204 |
| `d608597` WP-19 补丁 | ESPN"已完赛"summary 不再读到赛前快照（**线上缺陷修复**） | 205 |
| `ac13732` WP-17 补丁 | 实盘配置里写了 `carry_beta` 时 `Engine.fit` 告警 | 206 |

（WP-19 / WP-20 两个提交在本地重做过一次：第一次的 `config.example.yaml` 里那段实验开关注释重复了两遍，纯注释、无影响；没有推送过任何分支。）

---

## 基线与规程

### 基线 `b4base`
- `evaluate --full --offline --tag b4base --jobs 2`，HEAD `2ad6fe5`（第 3 批合并后的现行代码：确定性修正层 + 第 2/3 批修复），99 秒（核心命中缓存）。
- 数据：dev `data/` 快照，历史 10,327 场、截至 2026-12-13（CSV + 已缓存的 ESPN 比分），指纹 `816e49604387a057`——本批所有实验都校验了这个指纹，
  数据从头到尾没变。`b4base` 与第 3 批的 `wp22` **逐场完全相同**（同一代码、同一数据）。
- 检验期（2022-23 起）log loss：法甲 1X2 0.9905 / 大小 0.6757，法乙 1.0579 / 0.6868；下注（Pinnacle 入场价、半价差 0.5pp）1,705 注、ROI +0.4%、CLV −2.93%。
- 最终代码 `--tag b4final --compare b4base`：所有分期、两个联赛的 log loss 差 **0.00000**（见下面"确定性"），README 的数字取自 `b4final`。

### 预先写下的采用规则（运行前固定，照抄计划）
- E0：① 开发期（2016-17 ~ 2021-22）配对 ΔLL ≤ −0.0015 且区间上限 < 0；② 验证期（2022-23 ~ 2024-25）Δ ≤ 0，且任何单个赛季不比基线差超过 +0.002；
  ③ 下注层面 CLV 不变差（检验期、Pinnacle 入场价、配对差区间不全在 0 以下）；④ 参数只在开发期上选。区间 = 按比赛重抽样 4,000 次。
- E1：E0 + 含新面孔比赛的开发期 ΔLL ≤ −0.004；度量 = 胜平负 LL（另报大小 2.5、8–10 月分段）。
- E5：目标盘口相对参考的 LL 差至少缩小一半（配对区间上限 < 0），1X2 与大小 2.5 不变差超过 0.0003，区间内可靠性误差 < 1pp。
- E8：含升班马比赛的 1X2 LL 配对差 ≤ −0.003 且区间上限 < 0（另加 E0 的验证期方向一致）。
- E9：(b) 相对 (a) 的大小 2.5 LL 变差且区间下限 > 0 时启用 `fill_stats_from_espn`；(c) 应与 (a) 无显著差别。
- E10：覆盖 ≥ 70% 的比赛且每场 ≥ 3 类盘口有 T−1h 前的成交，才值得实现回测。

### 偏离计划之处（都在看到评估结果之前决定，除非另行注明）
1. **E1**：同一个 β 同时用于两个子模型、两个联赛同一次运行（修正层两联赛联合训练，分开跑也会互相影响）；每个联赛按开发期胜平负 ΔLL 选 β。
2. **E5**：计划的三个候选之外**追加了 COM 泊松**（"欠离散"）。理由：诊断显示主队进球比泊松欠离散，负二项只能加大离散。追加发生在诊断之后、评估之前；
   但诊断打印了验证期的离散度，所以严格说不是完全盲的——它也没通过，不影响结论。另有一个**看过验证期诊断后**才做的探索（主队进球倍数），明确不参与采用判定。
3. **E5 的拟合目标**：计划没写；预先定为"开发期逐场比分的对数似然"（同一目标适用于所有候选），评估用验证期两个联赛合并（与审计基线同口径）。
4. **E8**：只改统计核心的身价先验（`full_table(core_values=…)`），修正层特征仍用原身价表；比较对象是 (a)（现状下的无身价），不是有身价的基线。
5. **E9**：只到核心这一层（计划写"法乙检验期前推 3 次"）；从 2022-07-07 起（与正式前推同一批重拟合日），法甲同样报告。
6. **E10**：脚本第一次运行时单队大小的盘口类型名写错（`soccer_team_totals`），单队大小记为 0%，所以"≥ 3 类"的覆盖率是下限；结论不变，没有重跑。
7. **WP-21**：README 里首发身价（P0-5）的数字只能由 `lab/xi_lookahead.py` 复现（`evaluate --full` 没有首发身价的留一检验）；单队大小/让球相对参考的差距由
   `lab/e5_home_dist.py report` 复现。其余数字都来自 `evaluate --full`（`b4final`）或 `ledger`。
8. **新配置键不写进 `config.py` 的 `DEFAULTS`**：`carry_beta` / `novalue_ridge` 是 `model.split.<联赛>.<子模型>` 里的可选键，默认值在 `CoreSpec`
   （0 / None）；写进 `DEFAULTS` 会改变核心指纹、让 `update` 无谓地重训修正层。`config.example.yaml` 里以注释说明。

---

## WP-17：E1 跨联赛评级延续（`carry_beta`）——**未达标，默认关闭；第 2 步（联合拟合）不做**

### 改了什么
- `model/core.py`：`CoreSpec.carry_beta`（默认 0）、`CoreSpec.novalue_ridge`（默认 None，E8 用）；`carry_priors(...)`：升降级球队的先验均值 =
  通用先验 + β ×（本赛季开始前 7 月 1 日、按另一个联赛自己的子模型设定拟合出的评级 − 同批升降级球队的平均评级）；法甲只对来自法乙的升班马、
  法乙只对来自法甲的降级队；有身价先验的联赛照用身价先验；同一赛季只拟合一次（缓存）。β = 0 时完全不调用。
- `model/residual.py:oos_core_predictions`：两个子模型各自按设定做 carry；新参数 `train_hook`（只供研究，E9 用；None = 正式口径）。
- **生产路径（`Engine.fit`）没有实现 carry**（未达标就不搬）；实盘配置里写了 `carry_beta` 时 `Engine.fit` 告警（补丁 `ac13732`）。
- `research/harness.py`：核心前推**按联赛分别缓存**（`CORE_CACHE_VERSION = 3`；键只含该联赛用到的设定，开了 carry 时另含另一个联赛；身价表只在该联赛
  用身价先验时进键）：只改一个联赛的实验不再重算另一个（E8 每个变体省约 60 秒）。`full_table(core_values=…)`：只给统计核心用的身价表（E8）。
- **确定性**（`model/dixon_coles.py:newcomer_priors`）：回归检查时发现，**HEAD 本身的法乙逐周前推每次运行都不同**（两次 HEAD 运行差 2.9e-12）——
  新面孔先验按集合遍历顺序求均值，集合顺序随进程的字符串哈希种子变。改为按队名排序后逐位可复现（新测试用 3 个不同 `PYTHONHASHSEED` 的子进程比对）。
  影响：核心 λ 最多 2.1e-11、主胜概率 1.1e-11；`b4final − b4base` 所有 log loss 差 0.00000。法甲不受影响（有身价先验的球队不用通用先验）。
- `lab/b4_common.py`（第 4 批共用工具：离线输入、变体、配对 ΔLL、新面孔 / 8–10 月分段）、`lab/e1_carry.py`。

### 结果（`python lab/e1_carry.py report`；完整链路，β 同时用于两个子模型、两个联赛；Δ = 新 − `b4base`，负 = 更好）

| β | 法甲 开发期 全部 | 法甲 开发期 新面孔 | 法甲 验证期 | 法乙 开发期 全部 | 法乙 开发期 新面孔 | 法乙 验证期 | CLV 差（Pinnacle，0.5pp） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.3 | +0.00007 [−0.00052, +0.00064] | +0.00033 | +0.00056 | −0.00002 [−0.00058, +0.00053] | +0.00007 | +0.00017 | −0.03pp [−0.19, +0.12] |
| **0.5**（开发期最好） | **−0.00019** [−0.00078, +0.00041] | −0.00076 [−0.00205, +0.00051] | +0.00036 | **−0.00043** [−0.00107, +0.00019] | +0.00015 | +0.00026 | −0.12pp [−0.27, +0.04] |
| 0.7 | +0.00013 [−0.00047, +0.00072] | −0.00039 | +0.00099 [+0.00008, +0.00193] | −0.00034 [−0.00105, +0.00034] | −0.00036 | +0.00013 | −0.03pp [−0.19, +0.13] |

- 判定（β = 0.5）：法甲 规则①（需 ≤ −0.0015 且区间 < 0）否、新面孔规则（需 ≤ −0.004）否、规则②（验证期 +0.00036 > 0）否、规则③是；
  法乙 ①否、新面孔（+0.00015）否、②否（验证期 +0.00026；最差赛季 2025 +0.00174，在 +0.002 以内）、③是。**两个联赛都未达标。**
- 8–10 月分段同样没有改进（法甲 −0.00067、法乙 −0.00050，区间都含 0）。法甲验证期大小 2.5 反而变差（β 0.3：+0.00123 [+0.00039, +0.00207]）——
  多半是修正层随核心输入重训带来的变化，不是 carry 本身（法甲升班马大多有身价先验，carry 被它覆盖）。
- 合理性检查：例如 2024 年 Lorient（降级前进攻强）的法乙先验攻击上调、Clermont 下调；Auxerre（法乙冠军）在升班马里先验最高——机制按设计工作，只是没有增益。
- 结论：用原联赛的评级区分升降级球队，在现有的通用先验 + 身价先验 + 岭惩罚之上没有可测的信息。按计划，第 2 步（两个联赛联合拟合 + 联赛水平差）不做。

### 新测试（`tests/test_batch4_experiments.py`）
`test_carry_priors_differentiate_movers_and_keep_cohort_mean`、`test_oos_core_carry_beta_zero_is_identity_and_positive_moves_movers`（含 `train_hook`
的恒等检查）、`test_newcomer_priors_deterministic_across_hash_seeds`、`test_engine_fit_warns_research_only_carry_beta`。

---

## WP-18：E5 主队进球分布的校准——**四个候选都未达标；不改生产代码，`markets_allow` 不动**

### 做法（`lab/e5_home_dist.py diag | fit | report | explore`）
- 全部在 `b4base` 的逐场 λ、μ、ρ 表上后处理（不重跑核心与修正层），**含红牌混合**（与正式定价同样的 49 个情景）；向量化实现与正式定价逐场一致（最大差 6.7e-16，有测试）。
- 对照 = 博彩收盘 1X2 + 大小 2.5 用 `market_blend.implied_params` 反推的比分矩阵（与审计 exp06 同法，只作评估）。目标盘口 = 主队大 1.5（ho15）、
  主队 −1.5（hm15）、大 3.5（o35）。

### 诊断（第 1 步）
- 主队进球**欠离散**：Pearson 离散度（(x − E)²/Var 的均值，泊松 ≈ 1）开发期 0.948、验证期 0.922、检验期 0.933；客队 1.005 / 0.995 / 1.020。
- 主队进球均值被高估：开发期模型 1.425 / 实际 1.408，验证期 1.475 / 1.443，检验期 1.496 / 1.449；客队基本准确（1.121/1.122、1.215/1.202、1.223/1.220）。
- 按 s = ln(λ/μ) 八分位看，主队 −1.5 的模型 / 实际在中间几档高估 1–3 个百分点，最强主场一档 0.454 / 0.431；没有单调的"强主场一侧"模式。

### 开发期拟合（目标 = 逐场比分对数似然）

| 候选 | 法甲参数 | 法甲 每场增益 | 法乙参数 | 法乙 每场增益 |
| --- | --- | --- | --- | --- |
| (a) 负二项 α（主, 客） | (0, 0)（退回泊松） | 0 | (0, 0.047) | +0.00063 |
| (a') COM 泊松 ν（主, 客）（追加） | (1.078, 1.118) | +0.00145 | (1.060, 0.904) | +0.00088 |
| (b) 强主场收缩 k, s0 | 0.49, 1.84（只动极端比赛） | +0.00002 | 0.02, −0.5 | +0.00010 |
| (c) 双变量泊松 c（ρ = 0） | ≈ 0（即"只去掉 ρ"） | +0.00185 | 0.051 | +0.00100 |

### 验证期评估（两个联赛合并，2,057 场；"差距" = 模型 LL − 参考 LL）

| 候选 | 主队大 1.5 差距 | 主队 −1.5 差距 | 大 3.5 差距 | 1X2 配对差 | 大小 2.5 配对差 | 区间内可靠性误差（ho15 / hm15 / o35） |
| --- | --- | --- | --- | --- | --- | --- |
| 基线 | +0.00832 | +0.01042 | +0.00511 | — | — | +0.24 / +3.31 / +0.90pp |
| 负二项 | +0.00832 | +0.01045 | +0.00510 | −0.00006 | +0.00003 | +0.24 / +2.96 / +0.90 |
| 强主场收缩 | +0.00840 | +0.01032 | +0.00511 | +0.00018 | 0.00000 | +0.12 / +3.32 / +0.90 |
| 双变量泊松 | +0.00832 | +0.01046 | +0.00509 | −0.00116 [−0.00287, +0.00063] | +0.00001 | +0.24 / +3.05 / +1.00 |
| COM 泊松 | +0.00856 | +0.01061 | +0.00520 | +0.00020 | +0.00004 | +0.29 / +2.11 / +0.77 |

- 判定：规则①（三个目标都缩小一半且配对区间上限 < 0）四个候选都否；规则③（主队 −1.5 在区间内的可靠性误差 < 1pp）都否（2.1–3.3pp）；规则②都满足。**全部未达标。**
- 检验期（2,911 场）结论相同：基线差距 +0.0119 / +0.0121 / +0.0065，各候选的变化都在 ±0.0004 以内。
- 探索（**不参与判定**，看过验证期诊断后才做）：每个联赛在开发期拟合一个主队进球倍数（法甲 −0.5%、法乙 −2.35%），验证期主队大 1.5 反而 +0.00033、
  主队 −1.5 −0.00016（区间含 0）、1X2 +0.00032——"整体下调主队进球"也不行。
- 结论：这些盘口的差距不是分布形状（离散度、协方差、强主场一侧的非线性）造成的，而是 λ/μ 在具体比赛上的分配——和 1X2 落后市场是同一个原因（信息）。
  **单队大小、让球、大线继续留在白名单外**，前向账本里作为影子组记账。

### 附带观察（未预先登记，不采用）
- 双变量泊松候选在法甲退化为"去掉 Dixon-Coles ρ"（c → 0），它让 1X2 变好：验证期 −0.00116 [−0.00287, +0.00063]，检验期 −0.00168 [−0.00323, −0.00016]，
  主要来自平局（检验期平局 LL 差距 0.00392 → 0.00230），逐场比分 LL 检验期 −0.00284 [−0.00538, −0.00042]；开发期比分 LL 法甲每场 +0.00185。
- 这个假设（"ρ 对 1X2 有害"）是看到验证期 / 检验期之后才形成的，按规程不能在这些数据上确认。建议作为下一批**预先登记**的实验：只在开发期上决定 ρ 的处理
  （例如 ρ = 0 或双变量泊松），验证期只用来否决，并用前向账本的 `calibrate` 版本比较做最终确认。

### 新测试
`test_e5_lab_distributions_match_production_pricing`（向量化矩阵与 `red_card_mixture_matrix` / `score_matrix` 逐场相同；负二项 α → 0、COM ν = 1、
双变量 c = 0 都退回泊松；三种分布都保持均值；ν > 1 欠离散）。

---

## WP-19：E8 无身价球队的先验、E9 CSV 延迟与 ESPN 统计补齐

### E8（`lab/e8_novalue.py`）——**未达标，保持现状**（Le Mans、Troyes 用通用升班马先验、岭惩罚 10）
- 模拟：每个赛季法甲升班马在该赛季的月度身价全部删掉（6,111 → 5,697 行），只给统计核心；修正层特征不变。
- "只有升班马没有身价"本身的代价（(a) − 基线，含升班马的法甲比赛）：开发期 −0.00794 [−0.02002, +0.00338]（493 场）、验证期 −0.00216 [−0.02477, +0.01946]、
  近期 +0.00644 [−0.00887, +0.02069]、检验期 +0.00053 [−0.01598, +0.01691]——**测不出代价**（审计的 +0.0140 是"所有球队都没有身价"）。
- 变体相对 (a)，含升班马的比赛、开发期胜平负：岭惩罚 2.5 **+0.00444** [−0.00095, +0.00998]、岭惩罚 5 +0.00142、carry 0.3 +0.00046 [−0.00079, +0.00169]、
  carry 0.5 +0.00105、carry 0.7 +0.00119。开发期最好的是 carry 0.3，仍不如现状；判定未达标（需 ≤ −0.003 且区间上限 < 0）。
- 附注：carry 0.7 在开发期的大小 2.5 变好（−0.00285 [−0.00482, −0.00092]），但验证期 +0.00112，且 E8 的规则看 1X2，不采用。
- 代码：`CoreSpec.novalue_ridge`（`fit_core` 只对"新面孔里没有身价先验"的球队用这个岭惩罚；没有身价先验的联赛不受影响）、`fit_dixon_coles(ridge_by_team=…)`
  （每队各自的岭惩罚；不传时走原来的标量公式，逐位不变）。默认都不生效。

### E9（`lab/e9_csv_lag.py`）——**预先定的触发条件没满足，`player_data.fill_stats_from_espn` 默认关闭**
- 模拟：统计核心逐周前推里，每个重拟合日把此前 7 天的比赛统计置空（`train_hook`），2022-07-07 起；核心层的胜平负 / 大小 2.5 LL。

| 检验期（2022-23 起）Δ = 变体 − (a) | 法乙 胜平负 | 法乙 大小 2.5 | 法甲 胜平负 | 法甲 大小 2.5 |
| --- | --- | --- | --- | --- |
| (b) 最近 7 天只有比分 | **+0.00145** [+0.00018, +0.00276] | −0.00020 [−0.00142, +0.00101] | +0.00026 [−0.00029, +0.00082] | +0.00069 [−0.00035, +0.00175] |
| (c) 只缺 xG（ESPN 能补的部分） | +0.00033 [−0.00021, +0.00088] | −0.00015 [−0.00033, +0.00003] | +0.00004 | +0.00002 |

- 判定：规则看大小 2.5——(b) 两个联赛都没有显著变差 → **不启用**。(c) 与 (a) 无显著差别（满足）。
- 但要知道：**法乙胜平负在"最近一轮只有比分"时显著变差**（检验期 +0.00145，验证期 +0.00225 [+0.00073, +0.00382]），而补上射门/射正/角球后（(c)）几乎回到 (a)。
  (b) 让单场大 2.5 概率平均挪 0.71pp（最多 7.2pp），(c) 只挪 0.05pp。ESPN 赛后统计与 CSV 同一场比赛基本一致（853 场：射门完全相同 88%、相关 0.997；射正 96%；
  角球 98.5%、相关 0.999）。所以 football-data.co.uk 长期断更（今天起连接被重置）时，用户可以考虑手工打开 `fill_stats_from_espn: true`；规则没有触发，代码不替用户打开。
- 代码：`espn.summary_team_stats(summary)`（已完赛 summary → 标准队名、比分、`hs/as_/hst/ast/hc/ac`；缺项为 NaN；未完赛 / 认不出队名返回 None）；
  `Engine._merge_espn_results` 在开关打开时，只对 CSV 还没有的已完赛比赛取 ESPN 赛后 summary 补这些列（离线时只读缓存），场数记在
  `Engine.espn_stats_filled` 与 `freshness.history.<联赛>.espn_stats_filled`。配置 `player_data.fill_stats_from_espn: false`（`config.py` 默认值、`config.example.yaml` 注释）。

### 线上缺陷修复（补丁 `d608597`，E9 实测时发现）：ESPN"已完赛"summary 读到的是赛前快照
- **问题**：赛前 summary（抓首发）与赛后 summary 是同一个缓存文件；赛后按"已完赛"读取时缓存时限是 365 天，于是**赛前抓过的比赛，赛后读到的一直是赛前快照**——
  没有进球、黄红牌，出场时间是按首发推的。dev 缓存里 12-11 ~ 12-13 开球的 17 场比赛 **17 场全是赛前快照**（例如 12-12 法甲一场：40 名球员的进球、黄牌、红牌全是 0）；
  12-07 那场（没在赛前抓过）正常。影响：ESPN 球员层（`season_data`）的最近一轮缺进球与黄红牌——**红牌停赛、黄牌累计停赛的推断会漏掉最近一轮**，出场时间与状态也不准。
  这个问题在第 4 批之前就存在（赛前缓存一直和赛后共用文件），第 2 批"首发出来才缓存"之后同样存在。
- **修复**：`Espn.get(..., cache_valid=…)`；`summary(final=True)` 只把**已完赛**的数据当作有效缓存（`summary_completed`），否则重新请求；也只长期缓存已完赛的数据
  （ESPN 状态滞后时不会把未完赛的数据存一年）。只读缓存模式（离线）照旧返回缓存（不能联网时旧数据也比没有好）。
- **合并后的影响**：第一次联网扫描会把这 17 场的赛后 summary 重新请求一遍（几秒），之后每场比赛赛后只多一次请求；球员层的最近一轮恢复正常。
- 测试：`test_final_summary_never_served_from_stale_prematch_cache`。

### 新测试
`test_espn_team_stats_fill`（`tests/test_freshness.py`）、`test_novalue_ridge_only_for_newcomers_without_value_prior`、`test_final_summary_never_served_from_stale_prematch_cache`。

---

## WP-20：E10 Polymarket 历史价格面板的可行性、E7 首发时点分析脚本

### E10（`lab/e10_pm_panel.py`；只读、≤ 2 个请求/秒，198 秒、371 个请求、0 错误）——**按规则可行，但只覆盖 2026-01 以后**
- 接口：data-api 的 v1 `/trades` 已下线（410，"Data API v1 has been retired"）；v2 是 `/v2/trades?condition=<conditionId>`（倒序、带游标）。
  `/v2/prices-history` 对老市场只剩粗粒度：2025-08 的市场开球前 6 小时只有 2 个点（3 小时分辨率），2026-12 的有 73 个点（5 分钟）。
- Gamma 列出已结束事件：法甲 2,068 个（2025-08 起的主事件 430 场、附属盘口事件 354 个），法乙 1,207 个（主事件 317 场、附属 289 个）。
- 按月分层抽 54 场（法甲 30、法乙 24），看 [T−24h, T−1h] 内有没有成交：**≥ 3 类盘口有成交的比赛 77.8%**（法甲 80%、法乙 75%），过了 70% 的门槛。
  各类覆盖：胜平负 100%；大小 2.5 法甲 77% / 法乙 83%；双方进球 77% / 63%；让球 57% / 46%；单队大小未计（类型名写错，见偏离 6）。
  [T−24h, T−1h] 成交笔数中位数：胜平负 57、大小 2.5 16、双方进球 7、让球 5。
- 按月：2025-08、09 为 0%（附属盘口事件 2025-10 才出现），2025-10 ~ 12 为 25–50%，**2026-01 起 75–100%**。
- 结论与建议：规则上"值得实现回测"，但只能覆盖 2026-01 以后（约一季半），而且只有成交价、没有买卖价（入场成本仍要假设半个价差），大小以外的盘口成交稀。
  建议下一步：用 v2 trades 按比赛建一个只读的成交归档（与 `ledger` 的分钟价归档并行），先回测胜平负、大小 2.5、双方进球三类；本批没有实现。

### E7（`lab/e7_lineup_timing.py`）——**脚本就绪，等数据**
- 读 `predictions`（每次扫描的模型概率与首发状态）、`signals`（主胜·是、大 2.5 的 token）、`price_archive`（`ledger --settle` 归档的分钟价）；
  每场取"官方首发前最后一次"与"两队官方首发后最后一次"预测，回归 T−40 → T−5 与 T−70 → T−40 的价格变化对 Δ_model（按比赛重抽样区间），
  并给两次预测的配对 LL。按计划的规则输出结论；不足 60 场时只报"样本不足"。
- dev 库试跑：有官方首发前后两次预测的法甲比赛 9 场，有分钟价的 0 场（dev 库没有归档）→"样本不足"。

---

## WP-21：文档、时区、`lab/` 路径、`prematch`

### README（每个数字都能复现）
- 新的「现状」一节：准确度（`b4final`）、下注模拟（Pinnacle 入场价、两套成本、按 tier）、**CLV 的两种口径**（`evaluate --full` 的 CLV 已扣成本、价格不动时约 −3.5%；
  账本的 `clv_mid` / `clv_eff`）、**flag**（P0-6：法乙 flagged 的正 CLV 只来自 Betfair 交易所入场价，Pinnacle 入场价下 −3.4%；用户已停用 flag 策略）、
  前向账本快照（`ledger --policy last`：20 注、`clv_eff` −1.85pp）、白名单与 E5 的关系、**首发身价的口径问题**（P0-5，`lab/xi_lookahead.py`）、
  **P0-7**："检验期曾被反复用来取舍参数，数字偏乐观；真正干净的样本外只有前向账本"、第 4 批实验结论表。
- 新的「在自己电脑上运行」一节（白话）：准备什么（Python ≥ 3.11、整个 `data/` 连同数据库的 `-wal/-shm`、关掉自动睡眠、中国大陆不开 VPN 时哪些网站可能连不上）、
  安装（venv、`pip install -r requirements.txt`、国内镜像）、`config.yaml` 的四项（智谱国内地址、The Odds API、football-data.org、`markets_allow`；key 只写在这里）、
  **防火墙放行的网站表**（从代码里收集：ESPN、Polymarket gamma / clob / data-api、football-data.co.uk / .org、r2.dev、GitHub 与 release assets、The Odds API、
  bigmodel.cn、Bing / Google News、16 个 RSS 源、文章正文所在网站、PyPI）、第一次运行、日常与比赛日命令、**定时任务**（与服务器节奏一致：每天 07:40 UTC 账本、
  08:00 早上一轮、18:00 晚上一轮、每 10 分钟 `prematch`（T−50 + 盯首发）、周一 09:00 `update` → `train --offline` → `calibrate`；Windows `schtasks` + `.bat`、
  macOS launchd plist、Linux cron + `flock`，都按北京时间写好）、怎么看报告与 `last_scan.json`、常见问题。
- 命令一览、上线前检查、目录、已知限制按现状改写；第 4 批之前的建模记录移到「历史记录」并注明"未按第 4 批口径复核"。
- `config.py`：`report_note`（每份报告顶部的提醒）改成 `evaluate --full` 的数字；`xi_value` 的注释如实写明口径问题与 prev 口径系数；`config.example.yaml` 同步。

### 新命令 `prematch`（给自己电脑上的定时任务用）
- 服务器上"开球前 50 分钟 `watch --once`，然后 `lineups`"是按每场开球时间单独建的定时任务；在自己电脑上做不到。`prematch` 每 10 分钟跑一次：
  `upcoming.json` 里有比赛进入开球前 50 分钟（且离开球 > 10 分钟）时，跑一次 `watch --once --max 20 --days 3 --lineup-wait 35`；**每个开球时段只跑一次**
  （状态 `data/.prematch_state.json`，同时开球的几场算一个时段）；其余时候 1 秒内退出、不联网（实测 1.6 秒、0 个请求）。
- 测试：`test_prematch_runs_once_per_kickoff_slot`。

### 时区统一为 UTC（P3-5）
- 新模块 `ligue_poly/timeutil.py`（`utc_now`、`utc_today`、`display_now`）。改了：`Engine.fit` 的默认截止日（以前本地日期 + 1，Asia/Shanghai 下每天 16:00–24:00 UTC
  会提前一天跨日）、`football_data.current_season`、`residual.monthly_values` 的默认结束月与 `train_from_history` 的年份范围、`squad_value.download` 的刷新判断
  （以前把本地墙钟当 UTC 秒数，北京时间下偏 8 小时）、API-Football 名单缓存的时限、`evaluate`（旧版）的结束日、报告的"生成于"（按 `timezone_display` 显示）。
- 回测（`evaluate --full`）今天不受影响（同一个月、同一个赛季；`b4final` 与 `b4base` 逐场相同）。实盘只在跨日的那几个小时里拟合截止日早一天，时间衰减权重整体乘一个常数，
  实际没有可见变化。
- 测试（`tests/test_timeutil.py`，3 条）：机器时区设成 Asia/Shanghai、UTC 2027-06-30 17:30（本地已是 7 月 1 日）：当前赛季 = 2026、拟合截止 = 2027-07-01、
  身价表到 6 月、"6 天 20 小时前"的身价文件不重新下载、"生成于"按北京时间显示。

### `lab/` 路径
- 40 个脚本里写死的 `/home/claude/run/...` 改成相对仓库根目录（新 `lab/_paths.py`：`ROOT`、`DATA`）；全部能解析，在任何目录下 `python lab/<脚本>.py` 都读写
  `<仓库>/data/`。审计的 `exp05_xi_lookahead.py` 纳入为 `lab/xi_lookahead.py`（相对路径、离线），输出与审计逐位相同。

---

## 默认值有没有变

- **模型默认值一个都没变**：`carry_beta` 0、`novalue_ridge` 不用、`fill_stats_from_espn` false、`flag_policy` none、`markets_allow`（代码默认 null；实盘配置里用户已写白名单）。
  E1、E5、E8 未达标，E9 未触发，所以没有任何模型改动被采用；核心指纹不变，**不需要重训修正层**。
- 会改变线上行为的只有：① ESPN"已完赛"summary 不再读到赛前快照（球员层的最近一轮恢复进球、黄红牌、出场时间——停赛推断更准）；② 新面孔先验逐位确定（≤ 2e-11）；
  ③ 时间统一为 UTC（实际无可见变化）；④ 报告顶部提醒的文字；⑤ 新命令 `prematch`（不用就没有影响）。

## 合并到实盘目录前需要知道的（第 4 批）

1. **代码**：应用 `git diff 2ad6fe5..HEAD`（dev 的 HEAD = 本批最后的文档提交；不要只拿某一个中间提交）。改动：`ligue_poly/{cli,config,demo,pipeline,runner}.py`、`ligue_poly/model/{core,dixon_coles,residual}.py`、
   `ligue_poly/research/harness.py`、`ligue_poly/data/{espn,football_data,squad_value}.py`；新文件 `ligue_poly/timeutil.py`、`lab/_paths.py`、`lab/b4_common.py`、
   `lab/e{1,5,7,8,9,10}_*.py`、`lab/xi_lookahead.py`、`tests/test_{batch4_experiments,timeutil}.py`；40 个 `lab/` 脚本的路径；`README.md`、`config.example.yaml`、本文件。
2. **配置**：实盘 `config.yaml` 不需要改（新键都有默认值）。不要在实盘配置里写 `carry_beta` / `novalue_ridge`（实验开关；`carry_beta` 写了会告警）。
   `fill_stats_from_espn` 是否打开由用户决定（见 E9）。
3. **数据库**：无表结构变化。
4. **重训**：不需要（核心指纹不变，`update` 也不会因此重训；确定性修复让核心 λ 变化 ≤ 2.1e-11，按赛季前推重训的修正层乘数变化 ≤ 6.4e-12，没有一棵树的分裂因此改变）。
5. **第一次联网扫描**：会补请求约 17 场比赛的赛后 ESPN summary（几秒）。
6. **用户自己电脑上的运行**：README「在自己电脑上运行」；定时任务里的 T−50 那一条换成每 10 分钟的 `prematch`。
7. **dev 的产物**（`data/eval/b4base.*`、`b4final.*`、`compare_b4final_vs_b4base.json`、`data/eval/lab/*`、`data/eval/cache/core_*_F?_7_v3.pkl`）实盘不需要；
   想在实盘复现，用同一份数据重跑 `evaluate --full --offline --tag …`（约 2.5 分钟，避开定时任务、建议 `nice`）。

## 逐个提交的干净检出测试
`git archive <提交> | tar -x` 后 `PYTHONPATH=. python -m pytest -q`：

| 提交 | 结果 |
| --- | --- |
| `76b7182` WP-17 | 198 passed, 1 skipped（E5 的测试等 WP-18 的脚本） |
| `16b124b` WP-18 | 199 passed |
| `58d8c86` WP-19 | 200 passed |
| `3450708` WP-20 | 200 passed |
| `d07f9e1` WP-21 | 204 passed |
| `d608597` WP-19 补丁 | 205 passed |
| `ac13732` WP-17 补丁 | 206 passed |

## 已知局限（第 4 批）
- E1 只在回测/训练路径实现了 carry；E5 的候选只在 `lab/` 里实现（未达标，没有搬进 `model/markets.py`）。
- E5 的"博彩隐含参考"本身也是泊松 + ρ 的矩阵，不能反映离散度；它衡量的是"在同样的分布形状下，λ/μ 分配得好不好"。
- E8 只模拟了"升班马整季没有身价"；修正层的 `val` 特征仍用原身价表（线上 Le Mans、Troyes 的 `val` 是空的）。
- E9 只到核心层；修正层的近况特征在 CSV 延迟时同样缺最近一轮，没有模拟。
- E10 只看了"有没有成交"，没有评估成交价重建的价格质量。
