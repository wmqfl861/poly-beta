# 把正在跑的模拟盘换到这个仓库

NBA 的模拟盘 2026-12-23 已经换到这个仓库的代码，账本和报告还在私有的 nba-poly；旧的五个足球工具还在各自的聊天里。这里写每一个换不换、怎么换、换坏了怎么退回去。

## 换不换

| 哪一个 | 建议 | 原因 |
| --- | --- | --- |
| 足球新程序 | 现在就开始跑 | 没有旧账本，不用搬；越早开始，样本攒得越快 |
| NBA | 已经换了 | 能用上备份、收盘价、延期比赛的修正，并开始记总分新算法；登记过的三个检验接着算 |
| 旧的五个足球 | 先不换，在原地跑完这个赛季 | 它们是对照，还没有哪个证明能赢市场；搬一次要你下载再上传，样本也要重新开始 |

旧的五个里，哪个想提前停就停，账本留着就行。

## 每次搬之前

1. 停掉旧的定时任务，等正在跑的那一次结束。
2. 旧账本先备份两份，一份放在两边都不会改到的地方。SQLite 的账本要连同旁边的 `-wal`、`-shm` 一起拷。
3. 新地方在仓库根目录装一次，再跑两项检查，都正常才往下走：

   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -e ".[dev,soccer]"
   .venv/bin/poly doctor
   .venv/bin/poly verify
   ```

   用完就没的云端机器不用建 `.venv`，直接 `python3 -m pip install -e ".[dev,soccer]"`，下面的 `poly` 写成 `python3 poly.py`。

账本不要放进这个公开仓库。`data/`、`reports/`、`logs/` 都已经被 Git 忽略。

## 足球新程序

不需要 key，只要能访问 `*.polymarket.com`。

**一直开着的机器**（北京时间）：

```cron
CRON_TZ=Asia/Shanghai
5 */3 * * *   cd ~/poly-beta && .venv/bin/poly soccer scan
35 10 * * *   cd ~/poly-beta && { .venv/bin/poly soccer settle; .venv/bin/poly backup ~/poly-backup soccer; }
0 11 * * *    cd ~/poly-beta && .venv/bin/poly health
```

**每次都从空机器开始的云端任务**：一次做完，账本从备份取、最后放回去。`备份目录` 换成会留下来的目录，放在仓库外面，第一次先手动建好。

```bash
python3 poly.py restore 备份目录 soccer || exit 1
python3 poly.py soccer scan
python3 poly.py soccer settle
python3 poly.py backup 备份目录 soccer
python3 poly.py health
```

- `restore` 没成功就停，不要扫描，否则会从一份空账本重新开始。
- 中间哪一步没跑好，最后的 `health` 都会说出来，退出码是 1。`backup` 没成功时，这一次的记录只在这台机器上，要趁它还在时补一次。
- 只能有一个这样的任务。两个同时跑，后放回去的那份会被拒绝，那一次的记录就丢了。
- 每 3 小时一次就够，最少每 6 小时一次，夜里也要跑。间隔定下来就不要常改，它会影响在什么价格上记单。
- 第一次运行后看“没用上”那一行。胜平负报价不全、大小球报价不够是正常的；如果几乎所有比赛都没用上，说明接口的格式和开发时不一样，先别往下跑。

## NBA

`projects/nba` 和 nba-poly 用同一个备份目录、同一种数据库，不用转换。

1. 停掉 nba-poly 的定时扫描。
2. 把备份目录整个复制一份留底。
3. 用新仓库跑一次，报告目录和备份目录都写原来的：

   ```bash
   python3 poly.py nba routine 报告目录 备份目录
   ```

   开头应当看到 `restored data/nbapoly.sqlite from the backup`，结尾有报告路径，退出码是 0。
4. 打开新的 `模拟盘账本.md`，和旧的比：旧规则的记录数不能变少，已结算的盈亏要相同，延期和取消的比赛除外（以前延期的按错的时间找比分，取消的一直显示“未赛”）。
5. 没问题就把定时任务改成这条命令。原来带 `--daily` 的那一次照样带。

运行的时间照原来的，不要改：记单的时刻变了，登记过的检验就不是同一回事了。所以 NBA 和足球新程序分开两个定时任务，NBA 白天停的那十几个小时足球还要跑。

每次都从空机器开始的云端任务，前后各加一步，把运行记录带上，漏跑才看得出来：

```bash
python3 poly.py restore 备份目录 nba
python3 poly.py nba routine 报告目录 备份目录
python3 poly.py backup 备份目录 nba
python3 poly.py health
```

## 旧的五个足球（要搬的时候再看）

| 项目 | 带过来的文件（放到 `projects/<项目>/` 下同样的位置） | 搬完先跑 | 样本 |
| --- | --- | --- | --- |
| england | `data/engpoly.db` | `poly england update`、`poly england fit` | 从 1.1.0 换成 1.2.0，重新开始 |
| spain | `data/lpoly.sqlite` | `poly setup`、`poly spain update`、`poly spain fit` | 从 s1214 换成 s1223，重新开始 |
| germany | `data/paper/` 整个文件夹 | `poly setup`、`poly germany fetch` | RULESET 3，接着算 |
| italy | `data/paper_trades.csv` | `poly italy fetch` | RULE_GEN v2，接着算 |
| france | `data/ligue_poly.sqlite`、`config.yaml` | `poly france update`（会重训修正层） | 旧账本换成 2026-12-23，重新开始 |

- key 填进仓库根目录的 `.env`，名字看 `.env.example`；法国的写在它自己的 `config.yaml` 里。不要把 key 发到聊天里。
- 没开球的旧注单会在新地方照常结算，仍然算在旧样本里。
- 定时的命令和时间照各项目 README 里原来的，把开头换成 `poly <项目>`。
- 搬完用 `poly results <项目>` 看一眼：旧样本的笔数和盈亏要和搬之前一样。

## 换坏了怎么退回去

1. 停掉新的定时任务。
2. 用搬之前留的那份备份，放回原来的地方。`poly backup` 也会留一份前一天的，文件名结尾是 `.prev`。
3. 重新打开原来的定时任务。

旧代码一直在：NBA 在 nba-poly，全部六个项目改动前的样子在分支 `archive/before-optimization-2026-12-23`。新记的那几天留着，单独算一份样本，不要并回旧账本。

## 平时看什么

- `poly results`：所有项目用同一把尺子算的成绩。
- `poly health`：哪条命令上次没跑好、哪条很久没跑、这一天里断过多久。有问题时退出码是 1，可以接提醒。漏跑只看四条：`soccer scan` 超过 8 小时、`soccer settle` 和 `soccer backup` 超过 30 小时、`nba routine` 超过 16 小时没跑就提醒，至少跑过 4 次、跨两天才开始算。旧的五个足球搬过来的话，把它们的间隔加进 `src/polybeta/upkeep.py` 的 `EVERY`。
- `poly soccer report`、`poly nba review`：单个项目的细账。
