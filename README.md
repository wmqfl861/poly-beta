# poly-beta

五大联赛足球和 NBA 的 Polymarket 定价工具，放在一个仓库、一个项目里，用一个入口 `poly` 运行。

所有项目都只做模拟盘，只读公开数据，不会替你下单。仓库里没有、也不应该有任何钱包私钥或交易所密钥。

## 目录

```
poly-beta/
├── poly.py               入口（不安装也能用：python3 poly.py ...）
├── pyproject.toml        一次安装全部依赖，装好后有 poly 命令
├── .env.example          所有密钥的名字，复制成 .env 再填
├── src/polybeta/         入口本身：项目登记、.env、实盘保护、测试命令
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
python3 -m pip install -e ".[dev]"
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

### 足球五个联赛

足球代码还没并进来，见下面“还没完成的部分”。并进来以后，每个联赛的运行方法写在这里。

## 密钥

```bash
cp .env.example .env
```

然后在 `.env` 里填需要的项。`.env` 已经在 `.gitignore` 里，不会被提交。

入口把统一的名字转给各项目自己用的名字，比如 `POLY_GLM_API_KEY` 会作为 `NBAPOLY_GLM_API_KEY` 交给 NBA。你在命令行里已经设了的变量优先，`.env` 不会覆盖它。

| 名字 | 用途 |
| --- | --- |
| `POLY_GLM_API_KEY`、`POLY_GLM_BASE_URL` | 智谱 GLM（新闻、伤病消息） |
| `POLY_ANTHROPIC_API_KEY` | Claude API（可选） |
| `POLY_ODDS_API_KEY` | The Odds API |
| `POLY_FOOTBALL_DATA_ORG_TOKEN` | football-data.org |
| `POLY_API_FOOTBALL_KEY` | API-Football |

## 实盘保护

钱包相关的变量（`POLY_PRIVATE_KEY`、`POLY_FUNDER_ADDRESS`、`POLY_CLOB_API_KEY`、`POLY_CLOB_SECRET`、`POLY_CLOB_PASSPHRASE`）只是占位，默认不会交给任何项目。

带实盘参数的命令（`--live`、`--real`、`--real-money`、`--mode live`，以及个别项目自己的实盘命令）会被入口直接拒绝，退出码 4。只有在命令行里设了 `POLY_ALLOW_LIVE=1` 才放行；写在 `.env` 里的这个开关会被忽略，免得误开。

## 测试

```bash
poly test
```

每个项目的测试在各自的进程里跑（几个项目的测试辅助模块同名，放在一起会冲突），最后给一张汇总表，有失败就返回 1。

## 还没完成的部分

- **足球五个联赛**：代码目前只在 claude.ai 对话里的 zip 包中，还没传到 GitHub。传上来以后并进 `projects/` 下对应目录，核对入口命令、依赖和密钥名，并跑通各自的测试。
- **合并重复代码**：几个足球项目各自有一份类似的 Polymarket 读取、手续费、订单簿和结算代码。冻结的检验结束前不合并，之后可以抽到共用的包里。
- **定时任务**：NBA 的定时扫描现在还在 nba-poly 仓库里跑。要不要换到 poly-beta（用 `poly nba routine ...`），等你决定。
