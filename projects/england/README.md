# engpoly：英超 / 英冠 Polymarket 预测与下注工具

一个比分概率模型统一给五类盘口定价（胜平负、让球、全场大小球、单队大小球、双进），
红黄牌、伤病、球员状态、球队新闻（AI 读新闻）作为有上限的调整层作用在两队预期进球 λ 上，
完全按自己的模型定价（2026-12-08 起 Pinnacle 赔率只作参考和 ⚠ 标注，不参与计算，也不触发撤单），
只在 Polymarket 价格扣掉手续费后仍有足够边际时挂单。

完整的建模思路见设计文档《英超·英冠 Polymarket 预测工具：建模设计》。

> 默认不会真实下单：`scan` 只出报告，`--bet --mode paper` 只记录纸面订单。实盘需要同时打开三道开关（见文末）。

## 1. 安装

需要 Python 3.10+。

```bash
cd england-soccer-poly
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .                                         # 安装依赖并注册 engpoly 命令
cp .env.example .env                                     # 按需填写免费 key
engpoly demo                                             # 离线演示，不需要任何 key
pytest -q                                                # 206 个离线测试（2026-12-14；不访问网络）
```

实盘下单还需要官方 SDK：`pip install polymarket-client`。

## 2. 需要申请的免费 key（都可以先不填）

| 用途 | 服务 | 不填会怎样 |
| --- | --- | --- |
| 赛程、裁判、休息天数 | football-data.org | 用 FPL 赛程（只有英超），没有裁判与休息天数；**英冠没有赛程就不会下单**（开球时间和主客方向无法核验） |
| 英冠伤病（可选） | API-Football | 免费档只开放 2022–2024 赛季，拿不到本赛季数据，默认不用；英冠伤病靠新闻抽取 |
| Pinnacle 赔率（只作参考） | The Odds API（每月 500 credits） | 报告里没有 Pinnacle 参考价和 ⚠ 标注；定价、下单、影子记录都不受影响（`betting.require_bookmaker: false`） |
| 新闻全文 | The Guardian Open Platform | 只用 Google News / BBC / Sky 的标题和摘要 |
| 读新闻的大模型 | 智谱 GLM-5.3-Flash，思考等级 max（编程套餐 Key 或标准 Key） | `engpoly news` 无法运行，模型不用新闻层 |

football-data.co.uk（比分、xG、红黄牌、裁判、收盘赔率）、FPL（英超伤病与球员数据）、
Polymarket 行情接口都不需要 key。

智谱有两种接法：`LLM_PROVIDER=zhipu_coding` 用编程套餐 Key 和套餐专用地址
`https://open.bigmodel.cn/api/coding/paas/v4`；`LLM_PROVIDER=zhipu` 用标准 API Key 和
`https://open.bigmodel.cn/api/paas/v4`。智谱规定编程套餐只限官方支持的工具使用，脚本调用有被限制的风险，
程序会在日志里提示一次；每篇新闻都会消耗套餐额度。GLM-5.3 不能关闭思考，默认 `reasoning_effort: max`，
单篇可能要一两分钟，所以 `llm.timeout` 设为 600 秒、`llm.concurrency` 为 2，可按需要调。

填好 `.env` 后运行 `engpoly keys`，逐个检查每个 key 能不能用（尽量走不耗额度的接口）；再运行 `engpoly doctor`，
用真实数据检查队名、盘口映射、订单簿、价格历史、结算价、赔率匹配等（见第 3 节）。

## 3. 日常流程

```bash
engpoly update                      # 下载 football-data.co.uk 与 FPL 数据
engpoly fit                         # 拟合 Dixon–Coles 与红牌模型（每周一次即可）
engpoly backtest --league EPL --start 2023-08-01 --save-calibration   # 首次使用先回测
engpoly odds                        # Pinnacle 赔率快照（注意 credits）
engpoly news --hours 72             # 新闻采集 + AI 抽取（英冠按场搜）
engpoly injuries --leagues ELC      # 未来比赛的伤停一览和对 λ 的调整
engpoly scan                        # 扫描 Polymarket，生成 reports/scan_*.html
engpoly scan --bet --mode paper     # 纸面交易：记录订单，不花钱
engpoly paper-session --minutes 40 --leagues ELC  # 纸面交易时段：取赔率 → 每 5 分钟（首发 + 扫描）→ 结束时撤掉全部纸面挂单
engpoly lineups                     # 开球前 65 分钟内读取首发（ESPN 公开接口，免费、无需 key；首发约赛前 60 分钟公布）
engpoly cancel --mode paper         # 撤掉即将开球的挂单
engpoly settle                      # 结算、记录 CLV 与盈亏
engpoly perf --mode paper           # 绩效：注数、成交率（按注）、ROI、CLV 及置信区间，并显示实盘闸门状态
engpoly status                      # 运行状态（只读）：额度、football-data 文件日期、模型拟合时点、锁、D 段记录条数；--strict 有异常时退出码 1
engpoly sessions-plan --hours 48    # 按赛程给出未来 48 小时要跑的纸面时段（UTC，夏令时自动换算）和下一个决策时点
engpoly prune-reports --days 7      # 删 7 天前的 scan_*.html / .md（CSV 保留）
engpoly geoblock                    # 检查当前 IP 能否在 Polymarket 下单
engpoly keys                        # 检查 .env 里每个 key 是否可用
engpoly doctor                      # 真实数据自检（第一次使用、或报告里少了比赛 / 盘口时运行）
engpoly live-check                  # 实盘冒烟测试（上 live 前必须跑通）
engpoly export-research             # 导出研究用历史数据（见 docs/策略与建模研究.md 第 6 节）
engpoly e1                          # 研究 E1：Polymarket 与庄家的价差、准确度、按价差下注的 CLV
```

`engpoly doctor` 把每一项标成“通过 / 警告 / 失败”，原始样本（已去掉 key）存在 `data/doctor/<时间>/`。
有失败或警告时，把这个目录打包发给开发者，可以据此补修。它不调用 API-Football、The Odds API 的计费接口。

### 下单规则（v1.1）

- 每次 `scan --bet` 先复核所有未成交挂单：按现价已不满足门槛、应挂价格变了一跳以上、比赛下架或数据出错，都会撤单；
  同一代币已有挂单就不再加单，联合凯利把已有持仓算进去，只补差额。重复扫描不会叠加仓位。
- 只有同时满足这些条件的比赛才下单，否则只出报告并写明原因：两队队名都能识别、评分窗口里都有 ≥ 5 场比赛
  （或是核实过的升降级球队）、能在赛程里找到这场比赛且主客方向一致、开球时间来自赛程、
  距开球不超过 24 小时（`betting.max_hours_before_kickoff`）。没有 Pinnacle 赔率也下单（`betting.require_bookmaker: false`）。
- 复核挂单时，只有“现在不能交易”（单边盘口、价差过宽、和盘口差距过大、价格过于极端）或按现价不满足门槛才撤单；
  和 Pinnacle 差得多（⚠ / ⚠⚠）只是提示，不撤单（v1.2）。
- 纸面成交（v1.2，`betting.paper_fill_rule: trade`）：吃单按当时卖单深度立即成交；挂单（价格 X）按 Polymarket 公开成交记录判定：
  卖一 ≤ X，或本代币有低于 X 的成交、同一市场另一个代币有高于 1 − X 的成交，或正好等于 X 的成交超过下单时排在前面的买量，
  才算成交（可以部分成交）；撤单时当场定结果。成交记录取不到时成交待定、敞口按全额计。
  v1.1 用价格历史（中间价）判成交，买盘撤走也会拉低中间价，出过假成交；绩效和闸门只统计引擎 1.2 以后的订单。
- 纸面账户的定位：下单链路演练 + 挂单成交率测量。挂单只在价格朝不利方向走时成交，CLV 天然不为正，
  有没有额外胜率只看 D 段前向检验（`docs/D段登记.md`）。
- 收盘价（算 CLV 用）：影子记录里开球前 5 分钟的盘口（价差 ≤ 4 分）→ 开球前 30 分钟内最后一个价差合格的盘口 →
  没有影子记录时才用价格历史开球前 5 分钟的点（不取开球那一刻）；盘口太薄时没有收盘价。来源记在 `orders.closing_source`。
- 风控按 paper / live 分开：单代币累计、单场、单日、全部未结算敞口（`max_open_frac`）都有上限；live 还受钱包余额限制。
- `scan --bet`、`cancel`、`settle`、`live-check` 共用一个交易锁（macOS / Linux 用系统文件锁，进程退出自动释放），
  不会同时运行；撤单会等锁最多 5 分钟。
- live 下单先写数据库再调接口；接口报错、结果未知的单，下一轮扫描前和交易所对账：能认领挂单就认领，
  否则用持仓核对。始终无法确认的，比赛结束后标为“未决”，不计入绩效，请到 Polymarket 网页核对持仓。
- 纸面挂单在开球前 2 分钟失效、开球前 4 分钟内不下新单（与 live 一致）；价格历史一天都取不到的纸面单标为未决。

报告每行是一个可交易的代币：模型概率、庄家隐含概率、Polymarket 买一卖一、实际成本（含手续费）、边际、
联合凯利给出的金额。“庄家隐含”与 Polymarket 价格差得多的地方，往往就是机会（或数据错误，先人工看一眼）。

## 4. 定时任务（机器时区设为北京时间）

英国冬令时 15:00 开球 = 北京 23:00，20:00 开球 = 次日 04:00，所以需要自动跑。`crontab -e`：

```cron
0 7 * * *    cd ~/england-soccer-poly && .venv/bin/engpoly news >> reports/cron.log 2>&1
0 10 * * *   cd ~/england-soccer-poly && .venv/bin/engpoly update  >> reports/cron.log 2>&1
5 10 * * 1   cd ~/england-soccer-poly && .venv/bin/engpoly fit     >> reports/cron.log 2>&1
30 10 * * *  cd ~/england-soccer-poly && .venv/bin/engpoly odds    >> reports/cron.log 2>&1
0 11 * * *   cd ~/england-soccer-poly && .venv/bin/engpoly scan --bet --mode paper >> reports/cron.log 2>&1
30 18 * * *  cd ~/england-soccer-poly && { .venv/bin/engpoly odds; .venv/bin/engpoly news --hours 12; } >> reports/cron.log 2>&1
*/5 19-23,0-5 * * * cd ~/england-soccer-poly && { .venv/bin/engpoly lineups; .venv/bin/engpoly scan --bet --mode paper --hours 3; .venv/bin/engpoly cancel --mode paper; } >> reports/cron.log 2>&1
0 12 * * *   cd ~/england-soccer-poly && .venv/bin/engpoly settle  >> reports/cron.log 2>&1
```

不能整天每 5 分钟扫描时（比如在 Claude 会话里按时段唤醒运行），用 `engpoly paper-session`：只在时段内挂单、
每 5 分钟复核，时段结束撤掉全部纸面挂单。这样没人盯着时不会留下挂单，纸面成交不会因为复核太少而偏差。

新闻抽取用 GLM-5.3-Flash 思考等级 max，单篇约 1.5 分钟。英超按队搜（FPL 已有伤病状态），英冠没有免费的
结构化伤病数据，按场搜（每场比赛搜“主队 vs 客队 team news”和两队各自的伤病新闻，每队最多 4 篇并抓正文）。
一轮 12 场英冠约 50 篇、并发 2 时约 45 分钟，所以安排在早上 7 点；之后已抽取的文章走缓存，只处理新文章。
上一次还没跑完时，新的 `engpoly news` 会自动跳过。想快一点就调大 `config/config.yaml` 里的 `llm.concurrency`。

`engpoly injuries` 列出未来比赛的伤停和每名球员对两队 λ 的调整（只读已抽取的新闻，不调用大模型）。
英冠球员的分量用 ESPN 本赛季的出场、进球、助攻估算；首发也从 ESPN 取（开球前约 1 小时公布）。

The Odds API 免费档每月 500 credits：每个联赛每次快照 2 credits（h2h、totals 两个盘口）。2026-12-14 起的规则：
每批比赛在开球前 2 小时（单独跑 `engpoly odds`）和开球前 1 小时（开球前时段开头，`--odds-every 0`）各取一次，白天时段用 `--no-odds`。
护栏在 `config.yaml` 的 `ops` 段（不进任何配置哈希）：剩余额度记在 `data/odds_quota.json`，≤ `ops.odds_reserve`（10）就不取；
某联赛最新快照不到 `ops.odds_min_age_min`（30）分钟就不取这个联赛（`paper-session --odds-min-age` 可覆盖）。
网络出错时异常文本里的 key 会被换成 `***`，不会进日志。
API-Football 免费档拿不到本赛季数据，已停用。

### 运维参数（`ops` 段，2026-12-14 起）与监控

- `ops.odds_reserve`、`ops.odds_min_age_min`、`ops.odds_quota_recheck_h`：The Odds API 护栏（见上）。
- `team_ignore_unmatched`（顶层键）：对不上也不告警的队名（欧冠对手），只影响日志。
- `engpoly status --strict`：额度到保留线、football-data 当季文件超过 5 天没更新、模型超过 8 天没重拟合、
  交易锁被卡住、已开球却缺首发后 / 收盘记录、`kickoff_source` 不是 `fixtures`、上一个决策批次缺失时退出码 1。
- 退出码：`paper-session` 时段里出过错返回 2；`shadow decision` 赛程里有这一批的比赛却一场都没记上返回 2。
- 扫描时把每场比赛的调整明细写进 `adjust_items` 表（每场每个状态只留最后一次），以后用来判断每类调整有没有用。

## 5. 目录

```
config/config.yaml        所有参数（半衰期、先验、红牌效应、新闻事件效应、门槛、风控……）
engpoly/data/             football-data.co.uk、FPL、football-data.org、API-Football、The Odds API、新闻、Polymarket
engpoly/model/            Dixon–Coles、比分矩阵与红牌混合、五类盘口定价、伤病阵容、状态赛程、市场融合、校准、整场预测
engpoly/ai/               大模型客户端、抽取提示词与结构、证据校验、新闻聚合
engpoly/betting/          手续费与边际、联合凯利、风控、订单计划、执行（dry / paper / live）
engpoly/backtest/         滚动回测、融合权重、校准表、下注模拟
engpoly/research/         研究：E1、模型独立定价检验、模型实验室（model_lab）、英超 FPL xG、首发阵容指标、影子记录（D 段）
engpoly/runner.py         把以上串起来；engpoly/cli.py 是命令行
tests/                    单元测试 + 端到端冒烟测试（网络部分用假数据）
```

## 6. 调参顺序（都在回测里做）

> 2026-12-08 起，基础模型的改动按 `docs/模型改进计划.md` 的规则做：A 段开发、B/C 段只判一次、D 段前向检验，
> 通过判定的联赛专用参数写在 `model.league_overrides`（目前只有英冠）。下面是早期的调参说明，仅供参考；
> 改模型参数或代码会让 D 段已登记的方案作废、样本重新计（见 `docs/D段登记.md`）。

1. `model.half_life_days`（120–480）、`model.goals_weight`（0.2–0.6）、`model.ridge`：看胜平负 RPS 与大小 2.5 对数损失。
2. `market.blend_weight_model`：`engpoly backtest` 会打印最优 w（按收盘赔率拟合，和实际下单时点不完全一致，谨慎写回配置）。
3. `--save-calibration` 按联赛生成校准表（`data/models/calibration_<联赛>.json`）；每类盘口样本少于 500 不校准。
   校准表只进报告的“校准概率”列（没有庄家数据时），门槛和凯利都用未校准的概率（v1.2）。
4. `cards.*`：用 `engpoly.model.discipline.fit_gammas` 在多赛季数据上估计 γ；红牌效应量级很小，别过度调。
5. `betting.min_edge`：纸面交易跑出 CLV 后再调（看 `engpoly perf`）；CLV 不为正就提高门槛或减少盘口类别。
6. AI 新闻层的事件效应（`news.event_effects`）没有免费历史数据可回测，先用默认的小数值，
   积累一个赛季的抽取记录（全部带时间戳存在 `data/engpoly.db`）后再校准。

## 7. 实盘前检查

1. `engpoly geoblock` 返回 `blocked: false`，并确认你所在地的法律允许参与。
2. 在 Polymarket 网页上充值 pUSD，并先手动下一笔小单（会顺带完成授权；胜平负市场是 negRisk，需要额外授权）。
3. `.env` 填 `POLYMARKET_PRIVATE_KEY`、`POLYMARKET_WALLET_ADDRESS`，并设 `ENGPOLY_LIVE=1`。
4. 运行 `engpoly live-check`：在一个普通代币和一个胜平负（negRisk）代币上，以 0.01 的价格挂最小数量的
   post-only 测试单 → 查询（核对挂单列表里的字段能解析回下单值）→ 撤单，并读取、解析账户持仓
   （第 2 步手动买的那笔就是为此准备的）。全部“通过”才算 SDK 下单链路可用（结果记入数据库）。
   持仓接口用 SDK；字段对不上时改用公开接口 Data API `/v2/positions`（v1 已下线），需要在 `.env` 填 `POLYMARKET_WALLET_ADDRESS`。
   上实盘前要重新跑一次 `live-check`（v1.2 改过持仓兜底的接口）。
5. `engpoly perf --mode paper` 显示“实盘闸门：通过”：纸面已结算、有成交的注数 ≥ 300，CLV 均值的 95% 区间
   下限 > 0，并且有 live-check 成功记录。闸门没通过时，live 扫描只管理已有挂单、不下新单。
   注意：纸面挂单只在价格朝不利方向走时成交，CLV 天然不为正，这一条几乎不可能满足，也说明不了策略好坏；
   闸门改成引用什么指标（比如 D 段的判定结果）由你决定（审核 P16）。
6. 先把 `betting.live_bankroll` 设成计划资金的 1/4、`max_bet_frac` 设成 0.01。live 的各项上限按
   min(live_bankroll + 已实现盈亏, 钱包现金 + 未结算持仓成本) 计算，已结算的奖金请及时在网页上赎回，否则额度会变小。
7. 命令行加 `--mode live`；同时一定要有“开球前撤单”的定时任务（`engpoly cancel --mode live`）。
   Polymarket 体育盘开赛时也会自动撤掉挂单，下单的 GTD 到期时间设在开球前 2 分钟，都是额外保险。
8. 急停：`engpoly cancel --mode live --all` 撤掉本程序的全部挂单；`--everything` 撤掉账户里所有挂单（包括手动单）；
   `--unknown` 只撤交易所里有、数据库里没有的挂单。

## 8. 已知限制

- Polymarket Protocol V2（2026-12 起新比赛上线）接口仍在演进，`engpoly/data/polymarket.py` 同时兼容
  `clobTokenIds` 与 `positionIds`；官方 SDK 方法名以 docs.polymarket.com 为准。
- 单队大小球只在部分英超比赛开盘且成交很少。
- FPL 数据只允许个人使用；Guardian 免费 key 只限非商业；抓新闻请遵守各站条款。
- 模型在英超主流盘口上很难长期赢 Pinnacle 收盘价；更现实的机会是 Polymarket 与庄家的价差、英冠与次级盘口，
  以及首发公布后的几分钟。
