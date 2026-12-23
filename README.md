# poly-beta

五大联赛足球和 NBA 的 Polymarket 定价工具，放在一个仓库、一个项目里，用一个入口 `poly` 运行。

所有项目都只做模拟盘，只读公开数据，不会替你下单。仓库里没有、也不应该有任何钱包私钥或交易所密钥。

## 目录

```
poly-beta/
├── poly.py               入口（不安装也能用：python3 poly.py ...）
├── pyproject.toml        一次安装全部依赖，装好后有 poly 命令
├── .env.example          所有密钥的名字，复制成 .env 再填
├── src/polybeta/         入口本身：项目登记、.env、实盘保护、测试、核对、导入
│   └── core/             共用规则：手续费、订单簿、兑付、读 Polymarket、下结论
├── settings/             德国、西班牙、法国现行前向检验用的设置（poly setup 放到各项目）
├── docs/                 样本记录、怎么把正在跑的模拟盘搬过来
├── logs/                 每次运行记一行（自动生成，不进仓库）
├── manifests/            各项目代码和配置的指纹（poly verify 用）
├── tests/                入口自己的测试
└── projects/
    ├── nba/              NBA（包 nbapoly）
    ├── england/          英超、英冠（包 engpoly）
    ├── spain/            西甲、西乙（包 lpoly）
    ├── germany/          德甲、德乙（包 blpoly）
    ├── italy/            意甲、意乙（包 calcio_edge）
    ├── france/           法甲、法乙（包 ligue_poly）
    └── soccer/           上面十个联赛，从市场价出发的新程序（包 polysoccer）
```

每个项目放在 `projects/<项目>/` 下，自己的代码、文档、`data/`、`reports/` 都在里面。安装、依赖、密钥、测试命令、入口和实盘保护是统一的。2026-12-23 起各项目的内部代码也在改，改了什么看 `CHANGELOG.md`；改动前的版本留在分支 `archive/before-optimization-2026-12-23`，照样能跑。

## 安装

需要 Python 3.11 或更高版本。

```bash
python3 -m pip install -e ".[dev,soccer]"   # 只用 NBA 就写 ".[dev]"
poly setup      # 把现行前向检验用的设置放进各项目的 config.yaml（已有的不动）
poly doctor
```

`poly doctor` 会检查 Python 版本、各项目的依赖、哪些密钥已经填了（只列名字，不显示内容），以及实盘开关的状态。

不想安装也可以，把下面所有的 `poly` 换成 `python3 poly.py`。

## 怎么用

```bash
poly                      # 列出所有项目、别名和它们在不在
poly <项目> <参数...>      # 运行某个项目，参数原样交给它
poly test                 # 跑入口和所有项目的测试
poly test nba             # 只跑一个项目的测试
poly verify               # 核对各项目的代码和配置有没有变过
poly import <项目> <zip>   # 把一个项目的代码包原样放进来
poly doctor               # 检查环境
poly results              # 各项目模拟盘的成绩，用同一把尺子算
poly health               # 哪条定时命令上次没跑好、哪条很久没跑
poly backup <目录>         # 把足球各项目的账本备份一份，过期的副本盖不掉新的
poly restore <目录>        # 这里没有的账本从备份取回来，已有的不动
```

`<项目>` 可以写项目名，也可以写联赛别名，比如 `poly 英超 ...` 和 `poly england ...` 一样，`poly 西乙 ...` 和 `poly spain ...` 一样。完整的别名表看 `poly` 的输出。

每个项目都在自己的目录里运行，所以它们原来的相对路径（`data/`、`config.yaml`、`reports/`）照旧可用。

### NBA

```bash
poly nba scan --bankroll 1000 --db data/nbapoly.sqlite --own   # 定时扫描用的那条
poly nba review                                               # 复盘、结算模拟盘
poly nba ledger --tz Asia/Shanghai --csv 模拟盘账本.csv         # 模拟盘账本
poly nba routine REPORT_DIR BACKUP_DIR [--daily]               # 一次完整的定时运行（scripts/routine_scan.sh）
poly nba demo                                                 # 离线示例，不联网
poly nba --help                                               # 全部命令
```

各命令的说明在 `projects/nba/README.md`。那份说明里的 `python -m nbapoly ...` 在这里写成 `poly nba ...`；它开头的 `pip install -e ".[dev]"` 改成在仓库根目录装一次。

代码从 nba-poly 的 `claude/updates`（397f3ec）同步过来，之后在这里继续改。

### 足球：新程序

```bash
poly soccer scan      # 十个联赛一起看，用主盘给同场其他盘口定价，记模拟注单
poly soccer settle    # 收盘价、挂单成交、结算
poly soccer report    # 成绩
```

不需要 key，也不需要设置。做法、规则和依据在 `projects/soccer/README.md`。

### 足球：旧的五个项目（对照）

```bash
poly england scan --bet --mode paper   # 英格兰：update、fit、odds、news、scan、paper-session、shadow、settle、status……
poly spain scan --days 3 --paper       # 西班牙：update、lineups、fit、news、scan、settle、perf、shadow-eval……
poly germany --kickoff-within 9        # 德国：比赛日扫描；另有 settle、fetch、keys、backtest、demo
poly italy paper-run                   # 意大利：fetch、news、calibrate、scan、paper-run、paper-eval……
poly france watch --once               # 法国：update、fit、news、scan、watch、lineups、ledger……
```

各命令的说明在各项目自己的 README 里，那里的 `engpoly ...`、`python main.py ...`、`python -m calcio_edge.cli ...`、`python -m ligue_poly ...` 在这里分别写成 `poly england ...`、`poly spain ...`、`poly italy ...`、`poly france ...`。

德国、西班牙、法国第一次用之前先运行 `poly setup`，放好各自的 `config.yaml`；没运行时入口会提醒。法国的密钥填在 `projects/france/config.yaml` 里，这个文件不进仓库。

代码来自 2026-12-22 各项目打好的包，之后的改动看 `CHANGELOG.md`。

这些没有放进公开仓库，原包在私有的 nba-poly 仓库 `soccer-import` 分支：德国的模拟盘账本，西班牙、德国、意大利、法国的审核和登记文件，以及西班牙、法国拟合好的模型。

## 前向检验和样本

一份前向检验的样本，只有在产生它的代码和参数不变时才能放在一起算。所以会改变预测、选单或结算的改动，都要换一个样本编号，旧样本的记录留着、不改写，也不和新的混着评估。

| 项目 | 样本编号在哪里 | 现在 |
| --- | --- | --- |
| nba | 登记文件点名的常数和规则（`projects/nba/docs/preregistration/`） | 三个登记的检验继续，2027-02-08 判定 |
| england | `engpoly.__version__`，每条影子记录都带着 | 1.2.0 |
| spain | `betting.strategy`，每笔注单都带着 | s1223 |
| germany | `blpoly/paper.py` 的 `RULESET` | 3 |
| italy | 账本里的规则名 | RULE_GEN v2 |
| france | `ligue_poly.SAMPLE_ID`，每一行信号和账本都带着 | 2026-12-23 |
| soccer | `polysoccer.VERSION`，每次扫描、每个报价和每笔注单都带着 | anchor-2 |

每份旧样本到哪个版本为止、为什么换，记在 `docs/samples.md`。

`poly verify` 按 `manifests/` 里的 SHA-256 逐个文件核对代码和配置，`poly test` 也会查，免得有人无意中改了什么。有意的改动改完后运行 `poly verify <项目> --update`，新的指纹和改动放在同一个提交里。`.gitattributes` 不许 Git 在 Windows 上改换行。

## 成绩、漏跑和备份

`poly results` 把各项目的账本读成同样几个数：每份连手续费的成本、收盘价、盈亏，再问同样的问题：收盘价比成本高吗，赚了多少，市场后来有没有往模型那边走。只读账本，不改。不同规则和样本分开列，不合计。结论只看最先结算的 100、200、400、800 场。

`poly <项目> <命令>` 每跑一次，在 `logs/runs/` 里记一行：哪条命令、什么时候、多久、退出码，不记参数。`poly health` 说出哪条命令上次没跑好；足球新程序和 NBA 的定时命令还会看有没有漏跑，一天之内断过又恢复的也会说。各自最多能隔多久写在 `src/polybeta/upkeep.py` 的 `EVERY` 里，换了运行时间就改那里。有问题时退出码是 1。

`poly backup` 每次给备份换一个标记，两边各留一份：这里的账本不是接着备份里那份写的，或者记录比它少，就拒绝覆盖。每天另留一份前一天的（`.prev`）。`poly restore` 只取回这里没有的账本。NBA 用它自己的备份（`poly nba routine`）。

## 导入一个项目

```bash
poly import england ~/Downloads/england-soccer-poly.zip
poly test england
```

代码按原样放进 `projects/england/`。`.env`、`config.yaml`、数据库、报告、日志和 `data/` 不会带进来，会逐个列出。代码包里只要有像 key 的内容，就什么都不写，只告诉你在哪个文件哪一行。

## 密钥

```bash
cp .env.example .env
```

然后在 `.env` 里填需要的项。`.env` 已经在 `.gitignore` 里，不会被提交。

入口把统一的名字转给各项目自己用的名字，比如 `POLY_GLM_API_KEY` 会作为 `NBAPOLY_GLM_API_KEY` 交给 NBA，作为 `LLM_API_KEY` 交给英格兰，作为 `ZHIPU_API_KEY` 交给西班牙、德国和意大利。NBA 和英格兰走智谱的 Coding Plan 接口，另外三个走按量付费的接口；两边的 key 不同时，在 `.env` 里直接写项目自己的名字，它优先。法国的密钥写在它的 `config.yaml` 里。你在命令行里已经设了的变量优先，`.env` 不会覆盖它。

| 名字 | 用途 |
| --- | --- |
| `POLY_GLM_API_KEY`、`POLY_GLM_BASE_URL` | 智谱 GLM（新闻、伤病消息） |
| `POLY_ANTHROPIC_API_KEY` | Claude API（可选） |
| `POLY_ODDS_API_KEY` | The Odds API |
| `POLY_FOOTBALL_DATA_ORG_TOKEN` | football-data.org |
| `POLY_API_FOOTBALL_KEY` | API-Football |

## 实盘保护

钱包相关的变量（`POLY_PRIVATE_KEY`、`POLY_FUNDER_ADDRESS`、`POLY_CLOB_API_KEY`、`POLY_CLOB_SECRET`、`POLY_CLOB_PASSPHRASE`）只是占位。各项目自己的叫法（`POLYMARKET_PRIVATE_KEY`、`POLYMARKET_WALLET_ADDRESS`、`POLY_FUNDER`、`ENGPOLY_LIVE`）也算在内：默认交给项目的都是空值，项目目录里自己的 `.env` 也就补不回来。跑测试时同样是空的。

带实盘参数的命令（`--live`、`--real`、`--real-money`、`--mode live`，它们的缩写如 `--li`，以及个别项目自己的实盘命令）会被入口直接拒绝，退出码 4。只有在命令行里设了 `POLY_ALLOW_LIVE=1` 才放行；写在 `.env` 里的这个开关会被忽略，免得误开。

## 测试

```bash
poly test            # 全部，几组同时跑
poly test nba -j 1   # 一个接一个，边跑边显示
```

每个项目的测试在各自的进程里跑（几个项目的测试辅助模块同名，放在一起会冲突），最后给一张汇总表，有失败就返回 1。测试期间一律不联网，连外网的请求当场失败，不会因为别人的网站慢而变慢或失败。推到 main 和开合并请求时，GitHub 会自动跑同样的测试（`.github/workflows/test.yml`）。

## 还没完成的部分

- **搬过来跑**：NBA 的模拟盘 2026-12-23 已经换到这个仓库的代码；旧的五个足球还在各自的聊天里。换不换、怎么换、怎么退回去写在 `docs/moving.md`。
- **足球新程序**：在真实的 Polymarket 上试读过，也用 60 天的历史检验过，还没有正式记过单。
- **赔率检验**：开发环境读不到 football-data.co.uk，用收盘赔率比较足球模型的那部分没有做。
