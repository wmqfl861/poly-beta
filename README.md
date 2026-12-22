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
├── manifests/            各项目代码和配置的指纹（poly verify 用）
├── tests/                入口自己的测试
└── projects/
    ├── nba/              原 nba-poly（包 nbapoly）
    ├── england/          英超、英冠（包 engpoly）            待并入
    ├── spain/            西甲、西乙（laliga_poly，包 lpoly）  待并入
    ├── germany/          德甲（bundesliga-polymarket，包 blpoly） 待并入
    ├── italy/            意甲（包 calcio_edge）               待并入
    └── france/           法甲（ligue-poly，包 ligue_poly）    待并入
```

每个项目原样放在 `projects/<项目>/` 下，自己的代码、文档、`data/`、`reports/` 都在里面。好几个项目正在做事先登记的前向检验（比如 NBA 到 2027-02-08、英格兰 D 段按代码指纹核对），改它们的内部代码会让检验作废，所以这次没有动各项目的内部，只统一了外面这一层：安装、依赖、密钥、测试命令、入口和实盘保护。

## 安装

需要 Python 3.11 或更高版本。

```bash
python3 -m pip install -e ".[dev,soccer]"   # 只用 NBA 就写 ".[dev]"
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

代码来自 nba-poly 的 `claude/updates`（14c76bb），加上还没合并的 PR 16（作废未开赛的模拟单、每场一条综合推荐）。和原仓库相比只少了打包文件 `pyproject.toml`、`.gitignore`，另外 README、`news-morale.md` 和 `morale.py` 的一处注释措辞不同，程序没有区别。

### 足球五个联赛

代码还没并进来，见下面“还没完成的部分”。入口按各项目的说明先登记好了：

```bash
poly england scan ...           # engpoly 的命令：update、fit、scan、paper-session、shadow、status……
poly spain scan --days 3 --paper # main.py 的命令：update、fit、news、scan、settle、perf……
poly germany --no-news          # scripts/run_matchday.py；另有 settle、fetch、keys、backtest、demo
poly italy paper-run            # calcio_edge.cli 的命令：fetch、news、scan、paper-run……
poly france watch --once        # ligue_poly 的命令：update、fit、scan、watch、ledger……
```

## 前向检验和代码冻结

几个项目在做事先登记的前向检验，样本只在代码不变时才算数。所以各项目的代码一个字节都不改，优化只做在外面这一层。

| 项目 | 不能改的 | 到什么时候 |
| --- | --- | --- |
| nba | 登记文件点名的常数、规则、记录时刻 | 2027-02-08 判定 |
| england | 模型、AI、数据读取、影子记录、runner 里和预测有关的函数，以及对应的配置（按代码指纹核对） | 英冠约 300 场、英超约 200 场 |
| spain | 规则 s1214 的模型和参数 | 约 950 笔 |
| germany | RULESET 和现行做法 | 50 注、200 注两关 |
| italy | `RULE_GEN` 开关、门槛、时段、仓位 | 50 / 100 / 200 个盘口的检查点 |
| france | 模型、`risk` 段、白名单 | 150 注 |

`poly verify` 按 `manifests/` 里的 SHA-256 逐个文件核对，`poly test` 也会查。`.gitattributes` 不许 Git 在 Windows 上改换行，根目录的 ruff 也不碰 `projects/`。确实要改某个项目时，先看它自己的登记文件，改完运行 `poly verify <项目> --update`，新的指纹和改动放在同一个提交里。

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

入口把统一的名字转给各项目自己用的名字，比如 `POLY_GLM_API_KEY` 会作为 `NBAPOLY_GLM_API_KEY` 交给 NBA，作为 `ZHIPU_API_KEY` 交给西班牙、德国和意大利。你在命令行里已经设了的变量优先，`.env` 不会覆盖它。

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

每个项目的测试在各自的进程里跑（几个项目的测试辅助模块同名，放在一起会冲突），最后给一张汇总表，有失败就返回 1。推到 main 和开合并请求时，GitHub 会自动跑同样的测试（`.github/workflows/test.yml`）。

## 还没完成的部分

- **足球五个联赛**：代码只在 claude.ai 对话里，还没传上来。拿到代码包后用 `poly import` 放进 `projects/`，核对入口、依赖和密钥名，跑通各自的测试。英格兰和德国要用最新的代码重新打包：英格兰 12-14 以后在换首发后的方案（adj2），德国的包还是 12-08 的，之后上线过两批改动。
- **合并重复代码**：几个足球项目各自有一份类似的 Polymarket 读取、手续费、订单簿和结算代码。冻结的检验结束前不合并，之后可以抽到共用的包里。
- **定时任务**：NBA 的定时扫描现在还在 nba-poly 仓库里跑。要不要换到 poly-beta（用 `poly nba routine ...`），等你决定。
