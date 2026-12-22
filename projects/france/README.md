# ligue-poly：法甲 / 法乙 × Polymarket 预测与下注工具

给 Polymarket 上法甲、法乙比赛的五类盘口定价：胜平负、让球、全场总进球大小、全场单队大小、双方是否都进球。概率**完全由本模型计算**：统计核心（强弱与总进球分开估计、法甲球队身价先验）→ 修正层（近期状态、积分榜/战意、欧战杯赛赛程密度）→ 红黄牌、伤停、首发、AI 读新闻的信息层。Pinnacle 等博彩赔率**只作参考**：报告里对照，差距过大时标 ⚠，不参与概率、不影响下不下注、不影响金额（`model.market_blend.mode: reference`、`risk.flag_policy: none`）。下注只看我方模型概率：**只保留模型概率 35%–65% 的注**，再扣手续费、用组合凯利给出金额。默认**只出信号、不下单**。

用户 2026-12-14 的决定（已写进实盘 `config.yaml`）：只推荐**大小 2.5 与双方进球**（`risk.markets_allow: ["total:2.5", "btts"]`），其余盘口照常定价、记为"影子"进账本对照；flag 只显示 ⚠；账本三种入场口径并行，`last`（开球前最后一次扫描）为主口径。

## 现状（2026-12-14，审计第 4 批之后）

**一句话**：模型在胜平负上明显不如博彩收盘价，大小 2.5 与博彩赛前价持平；回测里被选中的注，命中率只比市场隐含高约 1–2 个百分点（大小 2.5 约 3–4 个），扣掉价差和手续费后 CLV 为负。**还没有证实的优势**。上线（实盘）前必须看前向账本：主口径 ≥ 150 注、`clv_eff` 的 95% 区间下限 > 0。

### 这一节的数字怎么复现

```bash
python -m ligue_poly evaluate --full --offline --tag 我的基线 --jobs 2      # 完整链路回测，约 2.5 分钟（2 核）
python -m ligue_poly evaluate --full --offline --tag 新版本 --compare 我的基线  # 改了模型以后：逐场配对比较
python -m ligue_poly ledger                                               # 前向账本报表（只读，不联网）
```

- `evaluate --full` 和正式扫描走同一条链路（统计核心逐周前推 → 修正层按赛季前推 → 风格校准 → 红牌混合 → 比分矩阵），每个日期只用当时之前的数据；结果存 `data/eval/<tag>.pkl` 与 `.json`。下面的数字来自 `--tag b4final`（2026-12-14 的数据快照，与第 4 批基线 `b4base` 逐场相同）。数据更新后数字会小幅变化。
- 分期：**开发期** 2016-17 ~ 2021-22（选参数）、**验证期** 2022-23 ~ 2024-25（只用来否决）、**近期** 2025-26 起；"检验期"= 2022-23 起。
- **检验期曾被反复用来取舍参数，数字偏乐观；真正干净的样本外只有前向账本（`ledger`）。**

### 准确度：模型 vs 博彩（log loss，越小越好）

| 检验期 2022-23 起（开、收盘赔率都有的比赛） | 法甲 胜平负 | 法甲 大小 2.5 | 法乙 胜平负 | 法乙 大小 2.5 |
| --- | --- | --- | --- | --- |
| 场数 | 1,415 | 1,415 | 1,496 | 1,496 |
| **模型（完整链路）** | **0.9905** | **0.6757** | **1.0579** | **0.6868** |
| 博彩赛前价 | 0.9777 | 0.6761 | 1.0508 | 0.6853 |
| 博彩收盘价 | 0.9764 | 0.6710 | 1.0377 | 0.6838 |
| 模型 − 收盘（95% 区间） | +0.0141（+0.0053 ~ +0.0227） | +0.0047（−0.0011 ~ +0.0107） | +0.0202（+0.0121 ~ +0.0282） | +0.0030（−0.0024 ~ +0.0084） |

胜平负的差距集中在模型和市场意见差得多的比赛：法乙"模型主胜概率与收盘差 ≥ 10 个百分点"的 12% 比赛贡献了 43% 的差距。缺的是市场已经知道的球队信息（转会、伤停、阵容深度），不是函数形式——第 4 批的建模实验（E1、E5、E8、E9）都没能缩小它（见下）。

### 下注模拟：命中率、ROI、CLV

规则 = 正式配置（模型概率 35%–65%、优势 ≥ 3 个百分点、EV ≥ 5%，每场每类盘口最多一注），**平注**（每注 1 单位）；Polymarket 成交价用博彩去水价 + 半个价差 + 吃单手续费近似（没有 Polymarket 的历史价格，见 E10）。CLV 只在 **Pinnacle 入场价** 的注上看（football-data 在 Pinnacle 缺失时退到 Betfair 交易所等，那些价格不可靠，见下面的 flag 一节）。

| 检验期，Pinnacle 入场价 | 注数 | 命中 | 市场隐含 | 命中 − 市场隐含 | ROI（95% 区间） | CLV（已扣成本） | 价格移动 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 全部（半个价差 0.5pp） | 1,705 | 44.9% | 43.2% | +1.7pp | +0.4%（−5.3% ~ +6.3%） | −2.9%（−3.3% ~ −2.5%） | +0.46pp |
| 　大小 2.5（A 层） | 633 | 49.4% | 45.1% | +4.4pp | +6.0%（−2.9% ~ +14.8%） | −2.5% | +0.61pp |
| 　胜平负（B 层） | 885 | 41.1% | 40.5% | +0.6pp | −1.6%（−9.6% ~ +6.4%） | −3.2% | +0.38pp |
| 　亚盘半球线（C 层） | 187 | 47.1% | 49.6% | −2.5pp | −8.9%（−22.8% ~ +5.3%） | −2.9% | +0.20pp |
| 全部（实测成本：半个价差约 1pp） | 1,482 | 43.7% | 42.8% | +1.0pp | −2.1%（−8.6% ~ +4.2%） | −4.0%（−4.4% ~ −3.6%） | +0.50pp |
| 　大小 2.5（实测成本） | 530 | 47.7% | 44.6% | +3.2pp | +2.3%（−6.5% ~ +11.5%） | −3.6% | +0.63pp |

- 模型自估的命中率是 51.1%，实际 44.9%：大部分"优势"是模型误差。
- 大小 2.5 是唯一命中率稳定高于市场隐含的盘口（两套成本下选出的注都是），但 ROI 的区间仍包含亏损。
- 实盘的买卖价差比旧假设的 0.5pp 半价差大（`backtest.half_spread` 按实盘信号测得约 1pp），所以"实测成本"那两行更接近现实。

### CLV 的口径

- `evaluate --full` 里：成本 = 公平价 + 半个价差 + 0.05·a·(1−a) 手续费；**CLV = 收盘公平价 ÷ 成本 − 1，已经扣了成本**。价格完全不动时它约为 −3.5%（a ≈ 0.5），所以 "CLV −2.9%" 的意思是"收盘价向我方移动了约 0.5pp，不够付成本"，不是"市场朝反方向走"。表里同时给"价格移动"（收盘公平价 − 入场公平价，不含成本）。
- 前向账本（`ledger`）里：`clv_mid` = 收盘中间价 − 入场卖一价；`clv_eff` = 收盘中间价 − 含费价（都是概率点）。收盘价优先用 Polymarket 分钟价归档（`ledger --settle` 赛后 1–3 天内抓），没有时退回开球前最后一次扫描的中间价。
- 为什么看 CLV：用 ROI 证明 +3% 的真实优势要约 5,000 注；用 `clv_eff`（单注标准差约 2.6pp）证明 +1pp 只要 50–150 注。

### 「与博彩差距过大」（flag）：只标注 ⚠，不影响下注

任一份额模型与博彩参考相差 ≥ 10 个百分点（或预期总进球差 ≥ 0.4）时标 ⚠。用户 2026-12-14 决定**停用 flag 策略**（以前简报里手工做的"法甲 flagged 跳过、法乙 flagged 半注"）：`risk.flag_policy: none`，下注只看我方模型。理由（检验期、半价差 0.5pp）：

| 分组 | 注数 | 命中 / 模型自估 / 市场隐含 | ROI（95% 区间） | CLV（区间） |
| --- | --- | --- | --- | --- |
| 法甲 flagged，Pinnacle 入场价 | 167 | 40.1% / 54.4% / 41.4% | −8.1%（−27.1% ~ +10.9%） | −2.2%（−3.7% ~ −0.8%） |
| 法乙 flagged，Pinnacle 入场价 | 157 | 33.1% / 50.3% / 37.7% | −14.4%（−34.6% ~ +7.0%） | −3.4%（−4.8% ~ −2.0%） |
| 法乙 flagged，Betfair 交易所 / 均价入场 | 94 | 35.1% / 48.8% / 33.8% | +15.3%（−23.8% ~ +57.9%） | **+28.7%**（+9.9% ~ +51.3%） |
| 法甲 非 flagged，Pinnacle 入场价 | 636 | 47.3% / 52.2% / 45.4% | +0.4%（−8.5% ~ +9.6%） | −3.1% |
| 法乙 非 flagged，Pinnacle 入场价 | 745 | 46.3% / 49.6% / 42.9% | +5.5%（−3.6% ~ +14.4%） | −2.9% |

- flagged 的注在两个联赛的命中率都约等于市场隐含、远低于模型自估：分歧大时多半是市场对。
- 以前说的"法乙 flagged CLV 为正"**完全来自 Betfair 交易所的赛前薄价**（第三行）：换成 Pinnacle 入场价就是负的。它不是可用的信号。
- 账本仍然并列记三种视图（`raw`、`flag_skip` = flagged 全跳过、`flag_brief` = 旧的手工规则），只作对照；代码不按 flag 改信号。

### 前向账本（`ledger`）

`python -m ligue_poly ledger --settle`（每天一次）：把开球已过的信号按三种入场口径记账（`last` = 开球前最后一次扫描通过的注，主口径；`first` = 第一次通过就入场；`confirm2` = 连续两次通过），抓 Polymarket 分钟价算收盘价，按赛果结算；`ledger`（不带 `--settle`）只出报表。2026-12-14 的数据快照（`ledger --policy last`）：

| `last` 口径（12-11 ~ 12-13 开球） | 注数 | 胜 | 下注 USDC | 盈亏 | 平注 ROI（95% 区间） | `clv_mid` | `clv_eff`（95% 区间） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| raw（推荐组） | 20 | 14 | 182.89 | +137.48 | +56%（−4% ~ +109%） | −0.63pp | −1.85pp（−1.95 ~ −1.76） |
| flag_brief（旧手工规则，只作对照） | 17 | 11 | 117.44 | +58.76 | +39% | −0.63pp | −1.84pp |

20 注的盈利不是证据：同一批注的 `clv_eff` 显著为负（买入后价格没有向我方移动、成本没有被覆盖）。开白名单之后，影子组（被白名单拦下的注）也按同样的口径记账，`ledger` 最后一行是"推荐 vs 影子"的对比。

### 只推荐大小 2.5 与双方进球（`risk.markets_allow`）

实盘接受过的信号里约四成落在从没做过价格回测的盘口（双方进球、单队大小、让球、2.5 以外的大小球）；其中单队大小与让球相对"博彩隐含参考"（博彩收盘胜平负 + 大小 2.5 反推的比分矩阵，只作评估）差得最多：检验期主队大 1.5 差 +0.0119、主队 −1.5 差 +0.0121 log loss（`python lab/e5_home_dist.py report`），实盘成本也最高。所以默认推荐只限大小 2.5 与双方进球，其余照常定价、入库，记为影子。第 4 批的 E5 试了四种改比分分布的办法，都没能把这些盘口的差距缩小一半（见下），所以**它们继续留在白名单外**；要不要放回来由用户根据账本里影子组的 CLV 决定（计划 E3：A 层与非 A 层各 ≥ 150 注后比较）。

### 首发身价（法甲）：口径与证据

本场首发（公布前 = 上一场首发 + 伤停/停赛/新闻给出的出场概率 + 同位置最强替补；公布后 = 官方首发）相对"常规首发"的 Transfermarkt 身价差 → 攻防修正：本队预期进球 × e^(0.096 × 中前场差)，对手 × e^(−0.050 × 后场差)，每项最多 ±0.08（`model.xi_value`）。实力值 = ln(估值) − 0.15·(24 − 年龄)⁺ + 0.10·(年龄 − 29)⁺。

审计（P0-5）发现：拟合这组系数时的"预计首发"用了**本场**的 18–20 人大名单——它开球前约 1 小时才公布——而当时支持它的下注模拟是按赛前 1–3 天的价格入场。留一赛季（2016–2025，10 个赛季 3,473 场）的增益，三种口径的区间都包含 0：

| 口径（法甲，留一赛季） | 什么时候知道 | 系数 k_攻 / k_防 | 胜平负 ΔLL（95% 区间） | 大小 2.5 ΔLL（95% 区间） |
| --- | --- | --- | --- | --- |
| 上一场首发（prev） | 赛前几天 | 0.064 / 0.002 | −0.00023（−0.00085 ~ +0.00042） | −0.00010（−0.00073 ~ +0.00051） |
| 预计首发（exp，现用） | 要本场大名单 | 0.096 / 0.050 | −0.00046（−0.00153 ~ +0.00067） | −0.00074（−0.00170 ~ +0.00023） |
| 官方首发（act） | 开球前约 1 小时 | 0.152 / 0.079 | −0.00040（−0.00235 ~ +0.00155） | −0.00172（−0.00359 ~ +0.00011） |

复现：`python lab/xi_lookahead.py`（这一项 `evaluate --full` 里没有）。这层幅度小、有封顶，代码行为没改；"用 prev 还是 exp 的系数"交给前向实验 E7（`lab/e7_lineup_timing.py`，攒够约 60 场有官方首发且归档了分钟价的比赛后运行）。以前写的"法甲 ROI −0.4% → +2.0%"两端区间都是 ±8%，差别在噪声内。首发估值 99.4% 取自比赛日之前，没有用到未来的估值；反方向的问题是线上用的估值停在 2026-06。

### 第 4 批建模实验（2026-12-14）

全部按审计计划预先写下的采用规则判定（开发期 ΔLL ≤ −0.0015 且区间上限 < 0；验证期方向一致、任何赛季不差超过 +0.002；CLV 不变差；参数只在开发期上选）。细节与全部数字见 `CHANGELOG_AUDIT.md` 第 4 批；脚本在 `lab/e*.py`，结果在 `data/eval/lab/`。

| 实验 | 内容 | 结论 | 关键数字 |
| --- | --- | --- | --- |
| E1 | 升降级球队按上赛季在另一个联赛的评级区分强弱（`carry_beta`） | 未达标，默认关闭；联合拟合（第 2 步）因此不做 | 开发期选 β = 0.5：法甲 ΔLL −0.00019（−0.00078 ~ +0.00041），法乙 −0.00043（−0.00107 ~ +0.00019）；新面孔分段需要 ≤ −0.004，实际 −0.00076 / +0.00015；验证期两个联赛都略差 |
| E5 | 主队进球分布：负二项、强主场一侧收缩 ln(λ/μ)、双变量泊松协方差，另试 COM 泊松（欠离散） | 四个候选都未达标；单队大小、让球、大线继续不推荐 | 验证期目标盘口（主队大 1.5 / 主队 −1.5 / 大 3.5）相对参考的差距：基线 +0.0083 / +0.0104 / +0.0051，最好的候选也只变 ±0.0003 |
| E8 | 没有身价的升班马（Le Mans、Troyes）的先验 | 未达标，保持现状（通用先验、岭惩罚 10） | 回测里删掉升班马的身价，含它们的比赛胜平负几乎不变（检验期 +0.0005，区间 ±0.016）；更小的岭惩罚、跨联赛先验在开发期都更差 |
| E9 | CSV 延迟时用 ESPN 赛后统计补射门/射正/角球 | 预先定的触发条件没满足，`player_data.fill_stats_from_espn` 默认关闭 | 最近一轮只有比分时法乙大小 2.5 不变差（−0.0002），但法乙胜平负显著变差 +0.0015（+0.0002 ~ +0.0028）；ESPN 与 CSV 的统计几乎一致（相关 0.997–0.999）。CSV 长期断更时可以手工打开 |
| E10 | 能不能重建 Polymarket 历史赛前价格 | 按规则可行（但只覆盖 2026-01 以后） | 抽样 54 场，77.8% 的比赛 ≥ 3 类盘口在开球前 1 小时之前有成交（门槛 70%）；2025-08 ~ 12 很稀（附属盘口 2025-10 才有）；只有成交价、没有买卖价 |
| E7 | 首发公布后 Polymarket 价格什么时候动 | 脚本已就绪，等数据 | dev 库里有首发前后两次预测的法甲比赛 9 场，有分钟价的 0 场（需要 60 场） |

## 在自己电脑上运行

这台服务器上的工作区大约 2027-01-07 会被回收。之后请在自己的电脑上运行。下面按步骤写，不需要编程经验；遇到报错先看「常见问题」。

### 1. 需要准备什么

- 一台能常开机的电脑：Windows 10/11、macOS 或 Linux 都行。**定时任务只在电脑开着、没有睡眠时才会运行**：把系统的"自动睡眠"关掉（Windows：设置 → 系统 → 电源；macOS：系统设置 → 电池/节能 →"防止自动进入睡眠"）。
- Python **3.11 或更新**（3.10 起能用；推荐 3.12 或 3.13）。
- 整个项目文件夹，**包括 `data/` 子文件夹**（里面有历史数据、缓存、修正层模型和数据库 `ligue_poly.sqlite`——前向账本都在这个数据库里，别丢）。从服务器拷贝时先停掉所有正在运行的命令，把 `ligue_poly.sqlite` 连同旁边的 `ligue_poly.sqlite-wal`、`ligue_poly.sqlite-shm`（如果有）一起拷走。
- 不需要 VPN。注意：在中国大陆不开 VPN 时，有些网站可能打不开或很慢（例如 GitHub、Google，部分法国报纸，可能还有 Polymarket）。第 5 步的 `check` 会逐项告诉你哪些能连上；连不上的功能会自动跳过，但 **ESPN 和 Polymarket 是必需的**——连不上 Polymarket 就不会有任何信号。Polymarket 的条款禁止用 VPN 绕过地区限制；本工具只读公开报价、不下单。

### 2. 安装

1. 安装 Python：到 python.org 下载安装包。Windows 安装时**勾选 "Add Python to PATH"**。
2. 打开"终端"（Windows：开始菜单搜"命令提示符"或"PowerShell"；macOS：应用程序 → 实用工具 → 终端），进入项目文件夹：
   ```bash
   cd D:\ligue-poly          # Windows 举例（换成你的实际位置）
   cd ~/ligue-poly           # macOS / Linux 举例
   ```
3. 建一个独立的 Python 环境并装依赖（只需做一次）：
   ```bash
   python -m venv .venv
   .venv\Scripts\activate           # Windows
   source .venv/bin/activate        # macOS / Linux
   python -m pip install -r requirements.txt
   ```
   下载慢可以用国内镜像：`python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`。
   Windows 的 PowerShell 里激活环境用 `.venv\Scripts\Activate.ps1`；如果提示"禁止运行脚本"，改用"命令提示符"（cmd）运行上面的 `activate`。
4. 确认装好了：`python -m pytest -q` 应该全部通过（不联网，约 1 分钟）。

以后每次打开新终端，先进入项目文件夹并激活环境（上面第 3 步的第二行），再运行命令。

### 3. 填写 `config.yaml`

如果文件夹里还没有 `config.yaml`：`python -m ligue_poly init`（从 `config.example.yaml` 复制一份）。用记事本或任何文本编辑器打开，填这几项（不填哪一项，对应的功能就自动跳过，其余照常运行）：

| 配置项 | 填什么 | 不填会怎样 |
| --- | --- | --- |
| `llm.api_key` | 智谱开放平台（bigmodel.cn，国内注册）的 key；`llm.base_url` 保持 `https://open.bigmodel.cn/api/paas/v4`（国内地址） | 不读新闻、不做 AI 研判，只用统计模型和 ESPN 数据 |
| `odds_api.key` | The Odds API（the-odds-api.com，免费 500 credits/月）的 key | 报告里没有博彩参考（显示"未对照"），不影响信号 |
| `football_data_org.token` | football-data.org 的免费 token | 法甲最新比分只靠 ESPN 补 |
| `risk.markets_allow` | `["total:2.5", "btts"]`（已决定：只推荐大小 2.5 与双方进球） | 不写 = 五类盘口都推荐 |

- **key 只写在 `config.yaml` 里**：不要发给别人、不要截图、不要上传到网盘或 GitHub。`.gitignore` 已经排除了这个文件。
- 不要把 Polymarket 私钥写进任何文件；这个工具只出信号，不需要私钥。
- `risk.flag_policy` 不要写（默认 `none`：flag 只显示 ⚠）。
- 改完保存，运行 `python -m ligue_poly check`，看每一项 key 是否有效。

### 4. 防火墙 / 安全软件要放行的网站

| 网站 | 用途 | 连不上会怎样 |
| --- | --- | --- |
| `site.api.espn.com` | 赛程、比分、大名单、首发、球员数据、欧战/杯赛赛程 | **必需**：没有它就没有首发、球员层和最新比分 |
| `gamma-api.polymarket.com`、`clob.polymarket.com` | Polymarket 的比赛、盘口与订单簿（公开、免 key） | **必需**：没有它就没有信号 |
| `data-api.polymarket.com` | 账本归档 Polymarket 分钟价（`ledger --settle`） | 收盘价退回"开球前最后一次扫描的中间价" |
| `polymarket.com` | 只有 `check` 的地区检查用 | 只出信号时没影响 |
| `www.football-data.co.uk` | 历史比分与统计 CSV（每周 `update`） | 照用本地已有的 CSV（2026-12-14 起这个网站连接经常被重置） |
| `api.football-data.org` | 法甲最新比分（需要 token） | 只靠 ESPN 补比分 |
| `pub-e682421888d945d684bcae8890b0ec20.r2.dev` | Transfermarkt 公开数据集（球队身价，每 7 天检查一次） | 照用本地缓存（数据集本身 2026-06 以后没更新） |
| `github.com`、`objects.githubusercontent.com`、`release-assets.githubusercontent.com` | 历史 xG（worldfootballR_data，30 天检查一次） | 照用本地缓存 |
| `api.the-odds-api.com` | 博彩参考（需要 key） | 显示"未对照" |
| `open.bigmodel.cn` | 智谱大模型（需要 key） | 不读新闻 |
| `www.bing.com`（可选 `news.google.com`） | 按球队检索新闻 | 只用 RSS |
| `dwh.lequipe.fr`、`rmcsport.bfmtv.com`、`www.footmercato.net`、`www.lfp.fr`、`rss.maxifoot.com`、`www.ouest-france.fr`、`www.laprovence.com`、`www.leprogres.fr`、`www.dna.fr`、`www.ladepeche.fr`、`www.sudouest.fr`、`www.estrepublicain.fr`、`www.republicain-lorrain.fr`、`www.bienpublic.com`、`www.ledauphine.com`、`www.sportsmole.co.uk` | 新闻 RSS（`news.rss_feeds`） | 少了这些来源的新闻 |
| 新闻文章所在的网站（多为上面这些媒体，以及 `www.lequipe.fr`、`www.maxifoot.fr` 和 Bing 结果里的其它网站） | 抓文章正文给大模型读 | 只用 RSS 摘要，不影响运行 |
| `pypi.org`、`files.pythonhosted.org`（或镜像 `pypi.tuna.tsinghua.edu.cn`） | 安装依赖 | 只在安装时需要 |

`v3.football.api-sports.io`（API-Football）默认关闭，不用放行。

### 5. 第一次运行

```bash
python -m ligue_poly check                          # 网络、key、RSS 是否可用（看结果里哪些是 false）
python -m ligue_poly update                         # 下载/刷新历史数据、ESPN 球员数据、身价；修正层过期时自动训练
python -m ligue_poly train --offline                # 训练修正层（约 2 分钟；update 已经训练过就不必）
python -m ligue_poly watch --once --max 20 --days 3 # 读新闻 + 扫描一次，生成报告
```

如果是从服务器拷来的完整 `data/`，`update` 只补新数据，几分钟就好；全新开始的第一次约 10 分钟。

### 6. 日常与比赛日用到的命令

| 命令 | 什么时候用 | 做什么 |
| --- | --- | --- |
| `watch --once --max 20 --days 3` | 每天早上、赛前一天晚上 | 读新闻（大模型最多读 20 篇新文章）→ 扫描 3 天内的比赛 → 报告 |
| `prematch` | 定时每 10 分钟跑一次 | 有比赛进入开球前 50 分钟时，跑一次上面那条 `watch --once`，然后盯首发（同 `lineups`）；每个开球时段只跑一次，其余时候 1 秒内退出、不联网 |
| `lineups` | 开球前 75 分钟内（`prematch` 会自动做） | 每 2 分钟看一次 ESPN 首发，首发一出来就快速重扫（不调大模型） |
| `ledger --settle` | 每天一次（赛后 1–3 天内必须跑，分钟价过期就抓不到了） | 前向账本：记账、归档收盘价、结算 |
| `update` → `train --offline` → `calibrate` | 每周一 | 刷新历史数据、重训修正层、各版本预测与信号复盘 |
| `scan --days 3 --offline` | 想立刻看一下、但不想读新闻时 | 只扫描（历史不下载、博彩参考只用缓存） |
| `evaluate --full --offline --tag 名字` | 改了模型参数之后 | 完整链路回测（约 2.5 分钟） |

### 7. 定时任务（与现在服务器上的节奏一致）

| 任务 | 命令 | UTC | 北京时间 |
| --- | --- | --- | --- |
| 账本结算 | `ledger --settle` | 每天 07:40 | 每天 15:40 |
| 早上一轮 | `watch --once --max 20 --days 3` | 每天 08:00 | 每天 16:00 |
| 赛前一天晚上一轮 | `watch --once --max 20 --days 3` | 每天 18:00 | 每天 02:00（次日） |
| 开球前 50 分钟 + 盯首发 | `prematch` | 每 10 分钟 | 每 10 分钟 |
| 每周复盘 | `update`，然后 `train --offline`，然后 `calibrate` | 周一 09:00 | 周一 17:00 |

（服务器上"赛前一天 18:00"只在第二天有比赛时跑；在自己电脑上每天跑也没关系，没有比赛时只是多读几篇新闻。比赛日的 08:00 就是"早上一轮"。）下面的例子都按**北京时间**写（电脑的时区设成中国时）。把 `D:\ligue-poly`、`~/ligue-poly` 换成你自己的文件夹。

#### Windows（任务计划程序）

1. 在项目文件夹里新建一个文本文件，改名为 `run.bat`，内容：
   ```bat
   @echo off
   cd /d D:\ligue-poly
   if not exist data\logs mkdir data\logs
   call .venv\Scripts\activate.bat
   python -m ligue_poly %* >> data\logs\tasks.log 2>&1
   ```
2. 再建一个 `weekly.bat`：
   ```bat
   @echo off
   cd /d D:\ligue-poly
   if not exist data\logs mkdir data\logs
   call .venv\Scripts\activate.bat
   python -m ligue_poly update >> data\logs\tasks.log 2>&1
   python -m ligue_poly train --offline >> data\logs\tasks.log 2>&1
   python -m ligue_poly calibrate >> data\logs\tasks.log 2>&1
   ```
3. 打开"命令提示符"，逐行运行（创建 5 个定时任务）：
   ```bat
   schtasks /Create /TN "ligue_poly 账本" /TR "D:\ligue-poly\run.bat ledger --settle" /SC DAILY /ST 15:40
   schtasks /Create /TN "ligue_poly 早上" /TR "D:\ligue-poly\run.bat watch --once --max 20 --days 3" /SC DAILY /ST 16:00
   schtasks /Create /TN "ligue_poly 晚上" /TR "D:\ligue-poly\run.bat watch --once --max 20 --days 3" /SC DAILY /ST 02:00
   schtasks /Create /TN "ligue_poly 赛前" /TR "D:\ligue-poly\run.bat prematch" /SC MINUTE /MO 10
   schtasks /Create /TN "ligue_poly 每周" /TR "D:\ligue-poly\weekly.bat" /SC WEEKLY /D MON /ST 17:00
   ```
4. 在"任务计划程序"里能看到它们；双击可以改时间。同一个任务上一次还没跑完时，Windows 默认不会再启动一份。删除：`schtasks /Delete /TN "ligue_poly 赛前" /F`。

#### macOS（launchd）

每个定时任务是 `~/Library/LaunchAgents/` 里的一个 `.plist` 文件。下面是"每 10 分钟跑一次 `prematch`"的例子，存成 `~/Library/LaunchAgents/com.ligue.prematch.plist`（把两处 `你的用户名` 换掉）：

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.ligue.prematch</string>
  <key>ProgramArguments</key><array>
    <string>/bin/zsh</string><string>-lc</string>
    <string>cd /Users/你的用户名/ligue-poly &amp;&amp; .venv/bin/python -m ligue_poly prematch &gt;&gt; data/logs/tasks.log 2&gt;&amp;1</string>
  </array>
  <key>StartInterval</key><integer>600</integer>
</dict></plist>
```

每天固定时间的任务把 `StartInterval` 那一行换成（例：每天 15:40 跑 `ledger --settle`；`Label` 和命令也相应改掉）：

```xml
  <key>StartCalendarInterval</key><dict><key>Hour</key><integer>15</integer><key>Minute</key><integer>40</integer></dict>
```

每周一 17:00 的那条用 `<key>Weekday</key><integer>1</integer><key>Hour</key><integer>17</integer><key>Minute</key><integer>0</integer>`，命令写成 `… update && .venv/bin/python -m ligue_poly train --offline && .venv/bin/python -m ligue_poly calibrate …`（在 plist 里 `&&` 要写成 `&amp;&amp;`）。写好后加载：`launchctl load ~/Library/LaunchAgents/com.ligue.prematch.plist`；停用：`launchctl unload …`。也可以像下面 Linux 那样用 `crontab -e`（macOS 同样支持）。

#### Linux（cron）

先 `mkdir -p ~/ligue-poly/data/logs`，再 `crontab -e` 加这几行（按电脑本地时间、即北京时间；`flock -n` 防止同一个任务重叠运行）：

```cron
40 15 * * *  cd ~/ligue-poly && flock -n /tmp/lp_ledger.lock .venv/bin/python -m ligue_poly ledger --settle >> data/logs/tasks.log 2>&1
0 16 * * *   cd ~/ligue-poly && flock -n /tmp/lp_watch.lock .venv/bin/python -m ligue_poly watch --once --max 20 --days 3 >> data/logs/tasks.log 2>&1
0 2 * * *    cd ~/ligue-poly && flock -n /tmp/lp_watch.lock .venv/bin/python -m ligue_poly watch --once --max 20 --days 3 >> data/logs/tasks.log 2>&1
*/10 * * * * cd ~/ligue-poly && flock -n /tmp/lp_prematch.lock .venv/bin/python -m ligue_poly prematch >> data/logs/tasks.log 2>&1
0 17 * * 1   cd ~/ligue-poly && flock -n /tmp/lp_weekly.lock sh -c '.venv/bin/python -m ligue_poly update && .venv/bin/python -m ligue_poly train --offline && .venv/bin/python -m ligue_poly calibrate' >> data/logs/tasks.log 2>&1
```

### 8. 怎么看结果

**报告**：每次扫描生成 `data/reports/report_<时间>.html`，用浏览器打开。从上往下：

1. **红框「⚠ 告警」**（没有告警时只有一行灰字）：博彩参考缺失或过期、数据不新鲜（CSV 下载失败、历史缺一轮比分、修正层过期、身价数据停更、没有身价先验的球队）、扫描某一步失败、离开球不到 75 分钟仍没有官方首发、AI 研判沿用了旧结果。**有告警时，先想想这次的信号还靠不靠得住。**
2. **「建议下注」**：每行一注——比赛、盘口、层（A = 大小 2.5 / 双方进球）、首发（官方 / 预计）、模型概率、博彩参考（"未对照" = 这次没有参考价，不代表没有分歧）、分歧（模型 − 参考；⚠ = 差距 ≥ 10 个百分点，只是提醒，不影响下注）、买一/卖一、含费价（要付的价格，含手续费）、EV（期望收益）、金额 USDC、份数、吃单限价 / 挂单价（只供参考，工具不下单）。
3. **「影子记录（不推荐）」**：被白名单拦下的注，**不要下**，只是记账对照。
4. **「与博彩参考差距过大」** 与 **「逐场明细」**：每场的预期进球、各盘口概率、阵容/伤停/首发身价的修正、AI 研判（文字是定性描述，实际计入的幅度见数值，单队封顶 ±4%）。

**`data/last_scan.json`**（最近一次扫描的结果，给程序或简报用）：

| 字段 | 含义 |
| --- | --- |
| `signal_list` | 推荐的注：`match`、`bet`、`p_model`（模型概率）、`price`（含费价）、`ev`、`stake_usdc`、`p_ref`（博彩参考概率）、`flag`；另有 `kickoff`、`tier`、`edge`、`ref_status`（`missing` = 没有参考价）、`lineup_status`（如 `official/expected`）、`token_id` |
| `shadow_list` | 影子（不推荐） |
| `risk_policy` | 白名单 / `max_edge` / `flag_policy` 的状态；`bookmaker_influenced: true` 表示博彩赔率影响了下注（默认不会） |
| `reference` | 博彩参考：`status` = ok / cache / stale / missing |
| `freshness.alerts` | 与报告红框相同的数据新鲜度提示 |
| `lineups` | 每场两队的首发状态与抓取时间 |
| `errors` | 每一步的失败（空 = 全部正常） |
| `next_kickoff` | 下一场开球时间（UTC） |

**账本**：`python -m ligue_poly ledger` 打印三种入场口径 × 三种 flag 视图的注数、命中率、平注 ROI 与 CLV。主口径看 `last` 口径的 `raw` 一行：**`clv_eff` 才是判断有没有优势的指标**，ROI 在几百注之内主要是运气。

### 9. 常见问题

- **报告里一个信号都没有**：正常——Polymarket 上可能没有比赛（冬歇期常这样），或者没有份额同时满足"概率 35%–65%、优势 ≥ 3 个百分点、EV ≥ 5%"。
- **`check` 显示 Polymarket 连不上**：没有 Polymarket 就没有信号，其余（数据、模型、报告）照常。不要用 VPN 绕过地区限制。
- **`football-data.co.uk` 连不上**：照用本地 CSV；最近一轮只有 ESPN 比分（没有射门数据）。断更超过一两周时，可以在 `config.yaml` 的 `player_data` 下加 `fill_stats_from_espn: true`，用 ESPN 赛后统计补（见第 4 批 E9）。
- **想停掉所有定时任务**：Windows 用 `schtasks /Delete`，macOS 用 `launchctl unload`，Linux 用 `crontab -e` 删掉那几行。
- **日志在哪**：`data/logs/ligue_poly_YYYYMMDD.log`（程序自己写，按 UTC 日期）和 `data/logs/tasks.log`（定时任务的输出）。
- **备份**：定期复制整个 `data/` 文件夹（先停掉正在运行的任务）。数据库也可以用 `python -c "import sqlite3; sqlite3.connect('data/ligue_poly.sqlite').backup(sqlite3.connect('备份.sqlite'))"` 在线备份。

## 命令一览

| 命令 | 作用 |
| --- | --- |
| `init` | 从 `config.example.yaml` 生成 `config.yaml` |
| `check` | 检查网络、各个 key、地区限制、RSS 源 |
| `update` | 下载/刷新法甲 F1、法乙 F2 最近 15 个赛季的 CSV（强制刷新当季），用 football-data.org、ESPN 补最新比分，ESPN 本赛季球员数据，Transfermarkt 身价；修正层超过 7 天或训练方法变了就自动重训 |
| `train [--offline]` | 训练修正层：统计核心逐周前推（2013-08 起）+ 赛前特征 + 梯度提升树（确定性训练，约 2 分钟） |
| `watch [--days 4] [--max N] [--once] [--lineup-wait MIN]` | 新闻 + 扫描；不带 `--once` 时一直运行（2 小时内有开球每 15 分钟、30 小时内每小时、其余每 3 小时）；只出信号、不下单 |
| `prematch [--lead 50]` | 给定时任务用：有比赛进入开球前 50 分钟时跑一次 `watch --once` + 盯首发；每个开球时段只跑一次 |
| `lineups [--within 75] [--until 10]` | 首发快速通道：即将开球的比赛一出首发就快速重扫（不调大模型） |
| `scan [--days 3] [--offline]` | 扫描 Polymarket → 预测 → 订单簿 → 信号 + HTML 报告（`--offline`：历史不下载、博彩参考只用缓存） |
| `news [--max N]` | 只读新闻（RSS + Bing → 正文 → 大模型抽取伤停/停赛/首发预测等） |
| `ledger [--settle] [--policy last\|first\|confirm2] [--json] [--offline]` | 前向账本：三种入场口径、Polymarket 分钟价归档、结算、flag / tier / 首发状态视图、挂单纸面模拟、推荐 vs 影子 |
| `calibrate [--offline]` | 每周复盘：full / no_news / no_ai / stat_only 四版预测的 log loss（共同样本）、信号结算与 CLV，并含 `ledger` 的汇总 |
| `evaluate --full [--offline] [--tag 名字] [--compare 基线] [--jobs 2]` | 完整链路回测（见上）；不带 `--full` 是旧的"只有统计核心"的回测 |
| `fit [--offline]` | 拟合两个联赛并打印球队攻防评分 |
| `predict --league F1 --home Lyon --away Monaco` | 给单场定价 |
| `research-players` | 用 ESPN 真实首发重估阵容层 κ |
| `backtest` | 旧版单一 Dixon-Coles 的滚动回测（`core: single`） |
| `demo` | 离线合成数据演示 |

## 上线（实盘）前的检查

1. 前向账本：主口径（`last`、推荐组）≥ 150 注，`clv_eff` 的 95% 区间下限 > 0。现在（20 注）是 −1.85pp，显著为负。
2. 任何模型参数改动：先 `evaluate --full --offline --tag 新 --compare 基线`，按审计计划 E0 的规则（开发期变好且区间不含 0、验证期方向一致、CLV 不变差）判断，参数只在开发期上选；不要在 2022 年以后的数据上挑参数。
3. 真实下单默认关闭：需要同时满足 `polymarket.live_trading: true`、命令行 `--live`、逐笔确认，下单前会检查地区限制。所在地法律与 Polymarket 条款是否允许，请自行确认。

## 目录

```
ligue_poly/
  data/        football_data.py（历史 CSV）  football_data_org.py  espn.py（赛程、首发、球员、欧战杯赛、赛后统计）
               squad_value.py（身价）  tm_players.py  xg_history.py  rds.py  api_football.py（可选）  odds_api.py（带缓存）  news.py
  model/       core.py（统计核心 v2；carry_beta / novalue_ridge 实验开关）  dixon_coles.py  features.py  residual.py（修正层）
               markets.py（五类盘口）  cards.py（红牌混合）  lineup.py（法乙阵容）  lineup_value.py（法甲首发身价）  market_blend.py
  news_ai/     llm.py  extract.py  assess.py
  research/    harness.py（evaluate --full）  ledger.py（前向账本）  calibrate.py  model_lab.py  player_layer.py
  polymarket/  gamma.py  clob.py  history.py（分钟价，只读）  trade.py（可选下单）
  betting/     staking.py（EV、凯利、组合凯利、风控、白名单）
  pipeline.py  runner.py  report.py  store.py  cli.py  logs.py  deadline.py  timeutil.py（统一用 UTC）  backtest.py  demo.py
lab/           一次性研究脚本（路径都相对仓库根目录）；第 4 批：b4_common.py、e1_carry.py、e5_home_dist.py、e8_novalue.py、
               e9_csv_lag.py、e10_pm_panel.py、e7_lineup_timing.py、xi_lookahead.py
tests/         206 个单元测试（不联网）
```

## 已知限制

- 没有免费的结构化伤病名单：伤病来自新闻 AI 与"主力上一场不在大名单"的推断；停赛按 LFP 规则推断（红牌下一场停赛；每满 5 张联赛黄牌，周三纪律委员会、次周二生效后的第一场）。
- Transfermarkt 公开数据集停在 2026-06：本赛季的身价先验用的是 6 月的估值和当时的球队归属；Le Mans、Troyes 没有身价，退回通用升班马先验（第 4 批 E8：回测里这一项的代价测不出来）。数据集停更后程序会继续沿用最后一批估值。法乙没有身价数据。
- football-data.co.uk 自 2026-12-14 起经常连接被重置：照用本地 CSV，最近几轮只有 ESPN 比分（见 E9 与 `fill_stats_from_espn`）。2026-27 赛季的 CSV 已没有 Pinnacle 列，回测基准退到 Betfair 交易所价。
- 历史 xG 的两个来源（FBref/Opta、Understat 存档）都已停更：2025-26 两个联赛都没有 xG。
- ESPN、Polymarket 都是会变的接口；`check` 和报告的告警区会提示失败。
- 回测里的 Polymarket 价格是用博彩去水价近似的；真实的 Polymarket 历史价格只能从 2026-01 以后的成交重建（E10）。
- 修正层需要 scikit-learn；没装时自动跳过，只用统计核心。
- 本工具只输出模型结果，不构成投资建议。

## 历史记录（2026-12-07 / 08）

以下是第 4 批之前的建模记录，数字来自当时的一次性脚本（`lab/`），没有按第 4 批的口径（`evaluate --full`、E0 规程）复核；其中"检验期也变好才采用"的做法后来被审计指出会让检验期数字偏乐观（P0-7）。现行的数字以上面「现状」一节为准。

**分联赛调参（2026-12-08）**：开发期 2016–22 按联赛做坐标搜索（强弱子模型看胜平负 log loss，总进球子模型看大小球），只保留在检验期 2022 起也变好的改动：

| 联赛 | 调整 | 含义 |
| --- | --- | --- |
| 法甲 | 强弱时间衰减 ξ 0.004 → 0.006（半衰期 173 → 116 天） | 法甲球队强弱变化更快（转会、换帅更频繁） |
| 法甲 | 总进球：身价权重 β 0.45 → 0.6，进球占比提高 | 身价高的球队所在比赛进球更多 |
| 法乙 | 总进球岭惩罚 3 → 8 | 法乙各队的进球倾向更趋同，要更多地向联赛平均收缩 |
| 法乙 | 强弱子模型不变（ξ 0.003，半衰期 231 天） | 法乙强弱变化慢，需要更长的记忆 |
| 两个联赛 | 风格校准：主场优势 +0.033；法乙进球水平 +3.1% | 模型原本低估了主场优势和法乙进球（检验期每场少约 0.03 球） |

试过但没采用：法甲总进球更快的衰减（开发期变好、检验期变差，属于过拟合）；修正层分联赛单独训练（数据减半，两个联赛检验期都变差）；平局膨胀与 ρ 单独校准（两者互相抵消，不稳定）。

**新闻来源与 AI 量化（2026-12-08）**（`data/news.py`、`news_ai/extract.py`，配置 `news.rss_feeds`）：新闻只通过两条路进模型，并且能在前向测试里单独打分。

| 类别 | 来源 | 用途 |
| --- | --- | --- |
| 全国媒体 | L'Équipe（足球、法甲、法乙）、RMC Sport（足球、法甲）、Foot Mercato、Maxifoot、LFP 官方 | 伤停、停赛、发布会、首发预测 |
| 地方报纸（俱乐部所在地，训练和伤停消息最早） | Ouest-France（雷恩、南特、布雷斯特、洛里昂、昂热、卡昂、勒芒、拉瓦勒、甘冈）、La Provence（马赛）、Le Progrès（里昂、圣埃蒂安）、DNA（斯特拉斯堡）、La Dépêche（图卢兹、罗德兹）、Sud Ouest（波尔多、波城）、L'Est Républicain（南锡）、Le Républicain Lorrain（梅斯）、Le Bien Public（第戎）、Le Dauphiné（格勒诺布尔、安纳西） | 同上，更早 |
| 英文 | Sports Mole | 每场赛前的伤停与预测首发 |
| 检索 | Bing 新闻（每队两条：伤停；大名单/赛前发布会/首发预测；按时间排序） | 覆盖上面没有 RSS 的媒体 |

- 22 个 RSS 逐个验证过 48 小时内有新文章。返回 403/406、拒绝程序访问的报纸（La Voix du Nord、Le Télégramme、Nice-Matin、La Montagne、L'Union 等）不绕过，只通过 Bing 检索看到标题和摘要。
- 修好了 Bing：默认按相关度排序，常常只给出两周前的旧闻；改成按时间排序后，每队检索 48 小时内的文章从 0–3 篇变成约 12 篇。
- 实测一轮（80 篇）：Bing 33 篇、RMC 11、Ouest-France 11、La Provence 6、Sports Mole 6……；抽出 109 条事实（伤停 37、首发线索 16、首发预测 9、换帅 7……），81% 来自这次新增或修好的来源。
- 进模型的路一：球员出场概率（伤停、停赛、复出、大名单、首发）。法甲进"首发身价"（十个赛季验证过的系数），法乙进 ESPN 球员价值修正。
- 新增"大名单"：俱乐部赛前公布的比赛名单（"le groupe"、"convoqués"）。名单完整时，名单里的人可以出场，不在名单里的人按缺阵计（官方名单 0%、媒体转述 10%），和首发身价检验时"预计首发"的口径完全一致。
- 只针对联赛：所有出场概率都按下一场联赛判断，欧战、杯赛的首发预测和大名单不用。实例：巴黎欧冠客战维拉之前，"鲁伊斯缺席维拉"原来会被记成联赛也缺阵（3%），维拉那场的预测首发会被当成周末联赛的首发；现在鲁伊斯记为联赛"存疑 30–40%"，欧冠首发不用。
- 进模型的路二：软因素（换帅、内讧、战意、天气）与 AI 比赛研判，小权重、封顶（单条 3%、合计 8%；AI 研判 4%）。
- 怎么知道有没有用：新闻没有带时间戳的历史存档，不能回测。每次扫描存四个版本：完整、不含新闻（no_news）、不含 AI 研判、只有统计模型；赛后 `calibrate` 比较它们的 log loss，满 60 场给出"新闻让 log loss 下降/上升多少"和调权重建议。
- 本周（赛前 3–5 天）新闻对概率的影响很小：14 场主胜概率平均只动 0.24 个百分点，最大 0.9（里昂—马赛、雷恩—摩纳哥），因为长期伤停已经被"上一场不在大名单"的规则算进去了。新闻真正起作用的是赛前一天（大名单、发布会）和开球前 1 小时（官方首发），所以加了 `watch`。
- `watch`：一直运行，抓新闻（大模型只读新文章）→ 扫描；开球前 2 小时内每 15 分钟、30 小时内每 60 分钟，其余每 3 小时。只出信号、不下单；`--once` 只跑一轮，给系统定时任务用。GLM-5.3-Flash（思考 max）正常每篇约 16 秒，`--max` 控制每轮篇数。
- 准时：离开球最近的球队的新闻先读；读新闻有时间预算（2 小时内有开球时 5 分钟，否则 12 分钟，`--news-minutes` 可改），到点没读的留到下一轮；AI 比赛研判也有 6 分钟预算（`model.ai_assess.max_minutes`）。GLM 偶尔会很慢（实测一次单篇卡住超过 10 分钟），没有预算的话开球前的扫描可能赶不上首发。

**历史 xG（2026-12-08）**（`data/xg_history.py`、`data/rds.py`，配置 `model.xg_history`）：之前只有本赛季有 xG，权重没法用历史检验。现在从 GitHub 上 worldfootballR_data 公开的数据补上了历史 xG（R 的 .rds 文件，用自带的纯 Python 读取器读，不需要 R）：FBref 的 Opta xG（法甲 2017-18 ~ 2024-25，法乙 2017-18 ~ 2023-24）和 Understat 的逐脚射门（法甲 2014-15 ~ 2024-25）。两个来源每场的 xG 相关系数 0.94。2025-26 两个来源都没有（FBref 2025 年起没有 Opta 数据，Understat 2025-09 起停服），本赛季仍用 football-data.co.uk 的 xG。

| 对数损失变化（负 = 更好），开发期 2016–21 / 检验期 2022–25 | 胜平负 | 大小 2.5 |
| --- | --- | --- |
| 单看子模型：法甲强弱 xG 0.35 | −0.0015 / −0.0003 | — |
| 单看子模型：法甲总进球用 xG 换掉射正 | — | −0.0005 / −0.0007 |
| 单看子模型：法乙强弱 xG 0.35 → 0.5 | −0.0006 / −0.0045 | — |
| 整条流程（核心 + 修正层 + 风格校准），四项全改：法甲 | −0.0006 / +0.0008 | −0.0006 / −0.0006 |
| 整条流程，四项全改：法乙 | +0.0001 / −0.0019 | −0.0001 / −0.0003 |
| **整条流程，只改法乙（采用）**：法乙 | −0.0001 / −0.0015 | −0.0003 / −0.0006 |
| 修正层加 xG 特征（近 5/10 场 xG、进球 − xG）：法甲 | −0.0001 / −0.0002 | −0.0014 / +0.0014 |

- 法甲：xG 在"进球 + 射门 + 射正 + 角球 + 修正层"之上没有可测的增益。只重训一次修正层（法甲核心完全不变），法甲胜平负就会差 0.0008，和上面所有法甲的差别一样大。所以法甲不补历史 xG，权重不变。
- 法乙：强弱子模型 xG 权重 0.35 → 0.5，并补上 2017-18 ~ 2023-24 的 Opta xG。下注模拟（35%–65%，赛前价，2022 起）CLV −1.84% → −1.76%（法乙 −0.88% → −0.71%）；ROI +0.8% → −1.6%，在噪音范围内（95% 区间约 ±5%）。
- 修正层加 xG 特征：开发期变好、检验期大小球变差，属于过拟合，没用。
- 结论：xG 不是我们落后市场的原因。射门、射正与 xG 在一个赛季以上的样本里携带的信息差不多。

**这次的建模改进**（`python -m ligue_poly evaluate` 可复现统计核心的回测）：

1. **强弱与总进球分开估计**（`model/core.py`）：胜平负里真实进球比射正更准（终结能力是可持续的球队特质），大小球里射正/射门/角球明显更准（机会数量比进球稳定）。于是"谁强"（λ/μ 的比）用以真实进球为主的 Dixon-Coles，"进几个"（λ+μ）用以射门类代理为主的 Dixon-Coles。
2. **球队身价先验**（法甲）：Transfermarkt 公开数据集（dcaribou/transfermarkt-datasets，CC0，免 key）。岭惩罚不再把球队拉向联赛平均，而是拉向"相对 log 身价 × β"。这是单项最有效的改动：开发期胜平负 −0.0032、大小球 −0.0033。
3. **修正系统性少算进球**：旧模型每场少算约 0.1 球；总进球子模型在拟合后用近期实际进球校准水平。
4. **修正层**（`model/residual.py`，梯度提升树，以统计核心的 λ 为偏移）：近期 5/10 场与赛季至今的进球/射门/射正/角球得失、积分榜与战意（离争冠/欧战/保级线的分差与剩余场次）、欧战与杯赛造成的赛程密度（含下一场是否欧战，用 ESPN 赛程）、身价。训练赛季 ≥ 9 个时在检验期稳定有效（法甲胜平负 −0.0023、大小球 −0.0041；法乙胜平负 −0.0026），训练赛季少时反而略差，所以 `history_seasons` 改成 15。
5. 本赛季起加入 xG（football-data.co.uk 从 2026-27 开始提供）：只有本赛季能检验，逐周前推 9 月以来法甲 90 场胜平负 log loss −0.0012 ± 0.0023、法乙 81 场 −0.0061 ± 0.0045，方向一致但样本小；历史比赛没有 xG，权重自动按其余项归一化（≈ 回测选出的权重）。
6. 试过但没用的：法乙"俱乐部底蕴"先验（近 10 年联赛级别，增益 < 0.001）；单纯调 ξ/岭惩罚在检验期没有增益。

### 旧版（融合模式，`mode: blend`）的检验结果（2026-12-07）

- **统计模型赢不了博彩公司收盘价，这是预期之内的。** 2024-08 起逐周前推回测（每个联赛约 730 场）：法甲 log loss 模型 0.983 / 开盘 0.965 / 收盘 0.963；法乙 1.053 / 1.047 / 1.031。法甲模型相对开盘价没有增量信息（最优融合权重 0）；法乙有一点（相对开盘最优权重约 0.35，相对收盘约 0）。所以默认把定价锚定在 Pinnacle 上，模型权重法甲 0.05、法乙 0.3，并随开球临近递减到 0。
- **Polymarket 的足球价格基本跟着 Pinnacle 走。** 实测 10 场比赛、204 个有流动性的份额，模型公平价与 Polymarket 中间价平均只差 0.6 个百分点，最多 2.9 个。因此真正的下注信号会很少，主要来自：Polymarket 报价滞后、开赛前首发/伤停等新信息、以及开赛前几天盘口很薄时的错价。没有信号是正常结果，不是故障。
- 融合模式下，没有博彩公司赔率锚点的比赛只给概率、不给下注信号（`require_anchor_for_bets`，reference 模式默认关闭）。
- 实测修掉的一个大问题：Pinnacle 的主盘大小球线常是 2.25/2.75/3.0/3.25，旧版只认 2.5，导致 10 场里 8 场只能用胜平负反推总进球（把 3.0 球的比赛解成 2.4 球），在小球和"双方进球-否"上造出 5 个假信号。现在任意盘口线（含亚洲走盘、四分之一线）都能用，并同时解出 ρ，让胜平负、大小球与庄家完全一致。

### 新闻、球员资讯与 AI 量化（2026-12-07 第二轮）

信息层分三块，各管一件事，互不重复计算：

| 信息 | 来源 | 怎么变成数字 | 权重怎么来的 |
| --- | --- | --- | --- |
| 谁缺阵、谁首发 | ESPN 大名单（红牌/黄牌停赛、主力上一场缺席）+ 新闻 + 首发名单 | 球员价值（进球、助攻、射正，按位置收缩）→ 本场阵容强度 / 平时强度 → Δ → λ × e^(κΔ) | κ 用真实首发回测校准（下表） |
| 新闻里的伤停细节 | 正文全文 → 大模型抽取 | 出场概率 = 0.5 × 映射表 + 0.5 × 大模型给的概率；缺阵场次决定这条新闻管几轮；媒体"compos probables"按 0.6 权重当首发用 | 映射表是先验，`calibrate` 前向测试后调 |
| 数据看不到的软因素 | 每场一次 AI 研判：积分形势、近况、休息与下一场（含欧战）、缺阵名单、新闻事实 | 进球/丢球 ±%、轮换风险、战意、置信度；计入 = 百分比 × 置信度 × 0.5，单队封顶 ±4% | 默认只进模型一侧，`calibrate` 证明有用再叠加到市场上 |

**阵容层的真实检验**（ESPN 2025-26 + 2026-27 赛季大名单，2025-09 起逐场前推、只用赛前数据，法甲 385 场、法乙 369 场）：

| | 法甲 进攻 κ | 法甲 防守 κ | 法乙 进攻 κ | 法乙 防守 κ |
| --- | --- | --- | --- | --- |
| 首发"意外"公布后市场的移动（最干净的估计） | 0.18 ± 0.03 | 0.34 ± 0.06 | 0.16 ± 0.04 | ≈ 0 |
| 收盘价相对模型的偏离 | 0.27 ± 0.05 | 0.60 ± 0.11 | 0.08 ± 0.06 | 0.09 ± 0.12 |
| 只用比分做似然估计（噪声大） | 0.16 ± 0.31 | 0.64 ± 0.59 | 0.03 ± 0.35 | 0.37 ± 0.68 |
| **现在的设定** | **0.2** | **0.4** | **0.15** | **0.1** |

结论：阵容模型抓到的是市场真正会定价的信息（法甲首发公布后盘口按它预测的方向移动，t≈6），但力度只有原先先验 0.6 的三分之一左右；法乙市场对阵容几乎不反应。另一个发现：法甲开盘价对"主力后卫/门将上一场缺席"反应不足，开盘到收盘会继续往这个方向走（4σ），但幅度约 1% 的 λ，扣掉手续费后不足以单独下注。

**新闻全文**：RMC Sport、Foot Mercato 等能取到正文（L'Équipe 拒绝程序访问，只用 RSS 摘要）。实测 16 篇文章从正文里抽出 51 条事实（之前只读摘要时 8 篇 8 条），包括整队伤停名单、停赛场次与生效日、换帅。代价是速度：思考等级 max 时每篇约 2 分钟（并发 4），16 篇约 9 分钟、0.05 美元。嫌慢可以把 `llm.extra_body.reasoning_effort` 改成 `high`，或调大 `llm.concurrency`（以智谱账号允许的并发为准）。

**AI 研判实测**：10 场比赛全部成功，约 2.7 万输出 token（约 0.013 美元）、2 分钟。给出的调整大多在 1%–2%，会引用具体证据，例如"摩纳哥 4.2 天后欧协联主场对弱旅，本场轮换风险低（0.15）""雷恩换帅，临时主帅接任"。

**前向测试闭环**：每次 `scan` 同时存 "full"（全部）、"no_ai"（不含 AI 研判）、"stat_only"（纯统计）三版预测和博彩锚点。比赛踢完后运行 `python -m ligue_poly calibrate`，它按赛果和收盘赔率给各版本打分、结算信号盈亏与 CLV，样本够了（默认 60 场）会给出调权重的建议。

完整的建模思路见设计文档《法甲/法乙 × Polymarket 预测与下注系统：建模设计方案》。
