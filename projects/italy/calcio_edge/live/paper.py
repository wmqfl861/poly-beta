"""模拟交易账本：记下每一笔纸面交易，赛后结算，方便以后评估。

- 记录：`scan` 每次给出的吃单 / 挂单都写进账本（默认 data/paper_trades.csv），记下当时的模型价、买卖价、下单价和份数。
  同一个规则下，同一个 token 已经有没结算的记录就不重复记：开赛前多扫几次，只算第一次给出的那一笔。
- 结算（开球 2.5 小时以后跑 `paper-settle`）：
  - 吃单：按记录时的卖一成交（含手续费），份数不超过当时卖一的挂单量。
  - 挂单：看记录时刻到开球之间 Polymarket 上的真实成交（同一盘口另一边的成交按 1 − 价格换算）。
    比我们的挂单价更低的成交一定会先成交我们的单；正好等于挂单价的成交，只有我们当时比买一高（排在最前）才算。
    成交量够我们的份数算全部成交，不够按比例；一笔都没有就是“未成交”，盈亏 0。Polymarket 体育盘开球时会清空挂单，所以只看到开球为止。
  - 赛果：用 Polymarket 自己的结算（0 / 1，走水 0.5）；还没结算的按比分算（比分也取自 Polymarket 的赛事信息，拿不到再用本地历史数据）。
  - 开赛价：开球前最后一个价格（10 分钟一个点，我们买的那一边）。收盘线价值 = 开赛价 − 买入价（吃单用卖一、不含手续费），正数 = 比开赛时买得便宜。
  挂单期间我们这一边的报价（10 分钟一个点）连续两个点跌到挂单价 − 0.05 以下，记为“报价穿价”：实盘里可能会成交，
  也可能只是做市商撤单造成的中间价跳动（分不清），所以不算进成交和盈亏，报告里单独给“穿价也算成交”时的盈亏。
- 报告：reports/paper/report.md（主线：默认规则；去重口径；各规则明细（不可加总）；没成交的挂单、逐笔明细）。

2026-12-14 起（审核报告 reports/review/review_plan.md 的 P0-2、P1-6）：
- 挂单成交判定的成交价先取整到 0.001（data-api 的成交价有 37% 不在价位网格上，如 0.6099999984），
  “低于挂单价” = 取整后 ≤ 挂单价 − 0.0005，“等于” = 相差不到 0.0005；新结算的行在“结算口径”一栏写 2。
- 记录时有“买一数量”的挂单（挂单价等于当时的买一、排在别人后面）：同价位上消耗买单的成交（卖出本 token，
  或买入另一边 token、价格 = 1 − 挂单价）先吃掉排在前面的“买一数量”，超出的部分才算成交我们的单；价格穿过挂单价的成交照旧全算。
  这类行的“结算口径”写 3。旧行（没有“买一数量”）按口径 2。
- 已经结算过的旧行不改；按新口径重算的结果只写到 reports/paper/fill_audit.csv（audit_fills）。
- 账本读写加文件锁（账本旁边的 .lock 文件），写之前重新读一遍磁盘上的账本，把这次的改动按“编号 + 规则”合并进去再写，
  不会覆盖别的进程（另一轮 paper-run、手动 scan）刚记的行。
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..model.markets import AWAY, HOME, Market, fair_value

LEDGER = "data/paper_trades.csv"
COLS = ["编号", "记录时间", "规则", "联赛", "主队", "客队", "开球", "盘口", "方向", "token", "condition_id",
        "盘口类型", "盘线", "球队", "模型价", "公允价", "PM中间价", "买一", "卖一", "优势", "动作", "单价", "份数", "金额",
        "状态", "成交比例", "成交依据", "成交时间", "报价穿价", "比分", "结果", "开赛价", "收盘线价值", "盈亏", "结算时间", "备注",
        # 2026-12-14 起新加的列（只加在最后；旧行留空）：结算口径（2 = 成交价取整、3 = 再加排队位置）、
        # uid（编号 + 规则名的短哈希，唯一）、买一数量（记录时买一价位上的挂单量，排队位置用）、
        # 撤单时间（v2：之后的扫描发现挂单不再满足条件就撤单，成交只算到撤单为止）
        "结算口径", "uid", "买一数量", "撤单时间"]
TEXT_COLS = ("编号", "记录时间", "规则", "联赛", "主队", "客队", "开球", "盘口", "方向", "token", "condition_id", "盘口类型",
             "球队", "动作", "状态", "成交依据", "成交时间", "报价穿价", "比分", "结算时间", "备注", "结算口径", "uid", "撤单时间")
FILL_METHOD = "3"       # 有“买一数量”时的挂单成交口径；没有时退回 "2"
TICK_ROUND = 3          # 成交价取整到 0.001（Polymarket 最细的价位）
HALF_TICK = 0.0005
OPEN = ("待开赛", "待结算")
SETTLE_AFTER = pd.Timedelta(hours=2.5)
CROSS_GAP = 0.05        # 报价比挂单价低这么多才算“穿价”
CROSS_QUIET = 15 * 60   # 开球前 15 分钟内做市商常撤单，这段时间的报价不看
CLOSE_RETRY_DAYS = 14   # 开赛价没读到的，两周内每次结算都再读一次
CLOSE_WINDOW = 40 * 60  # 开赛价 = 开球前 40 分钟内各点的中位数（单个点可能是撤单时的跳动）
FINAL_PERIODS = {"FT", "VFT", "AET", "PEN"}
LEAGUE_CN = {"serie_a": "意甲", "serie_b": "意乙"}


def _ts(x) -> pd.Timestamp:
    """统一成不带时区的 UTC 时间。"""
    t = pd.Timestamp(x)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t


def _epoch(x) -> int:
    return int(_ts(x).tz_localize("UTC").timestamp())


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f


def load(path: str | Path = LEDGER) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=COLS)
    # float_precision="round_trip"：读出来的数和写进去的逐位相同（默认的快速解析偶尔差 1 个 ulp，
    # 写回时像 0.10999999999999902 这样的旧数字会变样，旧行就不再逐字节不变）
    d = pd.read_csv(p, dtype={c: str for c in TEXT_COLS}, float_precision="round_trip")
    for c in COLS:
        if c not in d:
            d[c] = pd.Series(np.nan, index=d.index, dtype=str if c in TEXT_COLS else float)
    for c in COLS:
        if c not in TEXT_COLS:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    return d[COLS + [c for c in d.columns if c not in COLS]]


def save(d: pd.DataFrame, path: str | Path = LEDGER) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    d.to_csv(tmp, index=False)
    tmp.replace(p)


@contextlib.contextmanager
def ledger_lock(path: str | Path = LEDGER):
    """账本的写锁（账本旁边的 .lock 文件，fcntl.flock 排他锁）：记账、结算写回时持有，几毫秒就放。
    没有 fcntl（Windows）时什么都不做。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    f = open(p.with_name(p.name + ".lock"), "a")
    try:
        try:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX)
        except ImportError:  # pragma: no cover
            pass
        yield
    finally:
        f.close()  # 关闭即释放锁


def make_uid(code: str, rule: str) -> str:
    return f"{code}-{hashlib.sha1(str(rule).encode('utf-8')).hexdigest()[:6]}"


# ---------- 规则族（v2：同一规则族共用单场预算、未结算合计上限；同一盘口不重复下单） ----------

TIME_SUFFIXES = ("·不限时段", "·首发后")


_WHEN = re.compile(r"^(不限时段|首发后|开赛前[\d.]+-[\d.]+小时)$")


def rule_family(rule: str) -> str:
    """规则名去掉时段后缀：挑剔规则v2+新闻·首发后 → 挑剔规则v2+新闻。“·吃单对照”不是时段后缀，自成一族。
    改过参数的“自定义：a，b，不限时段，…”去掉其中表示时段的那一段。"""
    r = str(rule)
    if r.startswith("自定义："):
        parts = r[len("自定义："):].split("，")
        return "自定义：" + "，".join(x for x in parts if not _WHEN.match(x))
    for suf in TIME_SUFFIXES:
        if r.endswith(suf):
            return r[: -len(suf)]
    return re.sub(r"·开赛前[\d.]+-[\d.]+小时$", "", r)


def open_exposure(led: pd.DataFrame, family: str) -> tuple[dict, set, float]:
    """同一规则族里还没结算的记录：({(主队, 客队): 已占用金额}, 已持有的盘口（condition_id，旧行没有时用 token，
    另外两个 token 都放进去，任一方向都算持有）, 未结算合计)。挂单按全额算占用（可能全部成交）；
    已经撤掉的挂单只算撤单前成交的那部分：一份都没成交的不占预算，也不算持有，这个盘口可以重新挂。
    撤单时没查到成交记录的（成交比例为空）仍按全额算。"""
    if led is None or led.empty:
        return {}, set(), 0.0
    fam = led["规则"].astype(str).map(rule_family)
    op = led[(fam == family) & led["状态"].isin(OPEN)]
    committed: dict = {}
    held: set = set()
    total = 0.0
    for r in op.itertuples():
        amt = float(r.金额) if pd.notna(r.金额) else 0.0
        if _cancel_epoch(r._asdict()) is not None and pd.notna(getattr(r, "成交比例", np.nan)):
            amt *= float(r.成交比例)
            if amt <= 0:
                continue
        committed[(r.主队, r.客队)] = committed.get((r.主队, r.客队), 0.0) + amt
        total += amt
        if isinstance(r.condition_id, str) and r.condition_id:
            held.add(r.condition_id)
        held.add(str(r.token))
    return committed, held, total


def market_from_label(label: str, home: str, away: str) -> Market | None:
    """把盘口名称（Market.label 的写法）还原成 Market，给老日志用（老日志没记盘口类型和盘线）。"""
    s = str(label).strip()
    side = {home: HOME, away: AWAY}
    if s == "平局":
        return Market("draw")
    if s == "双方进球":
        return Market("btts")
    if s == f"{home} 胜":
        return Market("home_win")
    if s == f"{away} 胜":
        return Market("away_win")
    m = re.fullmatch(r"让球 (.+) ([+-]\d+(?:\.\d+)?)", s)
    if m and m.group(1) in side:
        return Market("spread", float(m.group(2)), side[m.group(1)])
    m = re.fullmatch(r"总进球 大(\d+(?:\.\d+)?)", s)
    if m:
        return Market("total", float(m.group(1)))
    m = re.fullmatch(r"(.+)进球 大(\d+(?:\.\d+)?)", s)
    if m and m.group(1) in side:
        return Market("team_total", float(m.group(2)), side[m.group(1)])
    return None


def _market_of(r: dict) -> Market | None:
    kind = r.get("盘口类型")
    if isinstance(kind, str) and kind:
        team = r.get("球队")
        return Market(kind, _num(r.get("盘线")), team if isinstance(team, str) and team else None)
    return market_from_label(r.get("盘口", ""), r.get("主队", ""), r.get("客队", ""))


# ---------- 记录 ----------

def record(signals: pd.DataFrame, path: str | Path, rule: str, family_dedupe: bool = False) -> tuple[int, int]:
    """把扫描结果里要下单的行（吃单 / 挂单）记进账本。返回 (新记笔数, 同一规则下已有未结算仓位而跳过的笔数)。
    family_dedupe=True（v2）：同一规则族里这个盘口（condition_id，任一方向）已有未结算记录的也跳过。
    整个读-改-写在账本锁里做，别的进程同时记账不会互相覆盖。"""
    act = signals[signals["动作"].isin(["吃单", "挂单"])]
    if act.empty:
        return 0, 0
    with ledger_lock(path):
        return _record_locked(act, path, rule, family_dedupe)


def _record_locked(act: pd.DataFrame, path, rule: str, family_dedupe: bool) -> tuple[int, int]:
    led = load(path)
    op = led[led["状态"].isin(OPEN)]
    open_keys = set(zip(op["token"].astype(str), op["规则"].astype(str)))
    fam_held = open_exposure(led, rule_family(rule))[1] if family_dedupe else set()
    rows, skipped = [], 0
    for r in act.to_dict("records"):
        tok = str(r.get("token"))
        if (tok, rule) in open_keys:
            skipped += 1
            continue
        cid0 = r.get("condition_id")
        if family_dedupe and ((isinstance(cid0, str) and cid0 in fam_held) or tok in fam_held):
            skipped += 1
            continue
        taker = r["动作"] == "吃单"
        price = _num(r.get("含费成本")) if taker else _num(r.get("挂单价"))
        shares = _num(r.get("份数")) or 0.0
        if price is None or shares <= 0:
            continue
        mk = _market_of(r)
        t = _ts(r["扫描时间"])
        cid = r.get("condition_id")
        code = f"{t:%Y%m%d%H%M}-{tok[-8:]}"
        rows.append({
            "编号": code, "记录时间": t, "规则": rule, "联赛": r["联赛"], "主队": r["主队"],
            "客队": r["客队"], "开球": _ts(r["开球"]), "盘口": r["盘口"], "方向": r["方向"], "token": tok,
            "condition_id": cid if isinstance(cid, str) and cid else np.nan,
            "盘口类型": mk.kind if mk else np.nan, "盘线": mk.line if mk else np.nan, "球队": mk.team if mk else np.nan,
            "模型价": _num(r.get("模型价")) if _num(r.get("模型价")) is not None else _num(r.get("公允价")),
            "公允价": _num(r.get("公允价")), "PM中间价": _num(r.get("PM中间价")), "买一": _num(r.get("买一")),
            "卖一": _num(r.get("卖一")), "优势": _num(r.get("优势")), "动作": r["动作"], "单价": price, "份数": shares,
            "金额": shares * price, "状态": "待开赛", "uid": make_uid(code, rule), "买一数量": _num(r.get("买一数量"))})
        open_keys.add((tok, rule))
        if family_dedupe:
            fam_held.add(tok)
            if isinstance(cid0, str) and cid0:
                fam_held.add(cid0)
    if rows:
        new = pd.DataFrame(rows, columns=COLS)
        led = new if led.empty else pd.concat([led, new], ignore_index=True)
        save(led, path)
    return len(rows), skipped


def stale_makers(led: pd.DataFrame, signals: pd.DataFrame, family: str, edge_min: dict, now) -> list[tuple[str, str]]:
    """v2（P2-6）：同一规则族里还没开球、没撤过的挂单，按这次扫描的公允价重新检查：公允价 − 门槛 < 挂单价（这个价已经不够便宜），
    就该撤单。返回要撤的 (编号, 规则)。这次扫描里没有这个 token（比赛不在扫描范围）的不动。edge_min：{联赛: 门槛}。"""
    if led is None or led.empty or signals is None or signals.empty:
        return []
    now = _ts(now)
    fam = led["规则"].astype(str).map(rule_family)
    cancel_col = led["撤单时间"] if "撤单时间" in led else pd.Series(np.nan, index=led.index)
    cancelled = cancel_col.fillna("").astype(str).str.strip().str.len() > 0
    mask = ((fam == family) & (led["状态"] == "待开赛") & (led["动作"] == "挂单")
            & (pd.to_datetime(led["开球"]) > now) & ~cancelled)
    op = led[mask]
    fair = {str(t): _num(f) for t, f in zip(signals["token"].astype(str), signals["公允价"])}
    out = []
    for r in op.itertuples():
        f = fair.get(str(r.token))
        if f is None:
            continue
        if f - edge_min.get(r.联赛, 0.04) < float(r.单价) - 1e-9:
            out.append((str(r.编号), str(r.规则)))
    return out


def mark_cancelled(path: str | Path, keys: list[tuple[str, str]], when, trades_fn=None) -> int:
    """把这些挂单（编号, 规则）记上撤单时间（只改还没撤过的），在账本锁里读-改-写。返回改了几行。
    同时查撤单前已经成交了多少，写进“成交比例”（赛后结算时重算）；查不到就留空，占用按全额算。"""
    if not keys:
        return 0
    trades_fn = trades_fn or _default_trades
    filled: dict = {}
    snap = load(path)               # 查成交要联网，放在账本锁外面
    for r in snap[[(str(a), str(b)) in set(keys) for a, b in zip(snap["编号"], snap["规则"])]].to_dict("records"):
        cid = r.get("condition_id")
        if not (isinstance(cid, str) and cid):
            continue
        try:
            trades = trades_fn(cid)
        except Exception:  # noqa: BLE001 —— 查不到成交不影响撤单
            trades = None
        if trades is not None:
            filled[(str(r["编号"]), str(r["规则"]))] = maker_fill({**r, "撤单时间": str(_ts(when))}, trades)[0]
    with ledger_lock(path):
        led = load(path)
        if "撤单时间" not in led:
            led["撤单时间"] = pd.Series(np.nan, index=led.index, dtype=object)
        led["撤单时间"] = led["撤单时间"].astype(object)
        want = set(keys)
        n = 0
        for i in led.index:
            k = (str(led.at[i, "编号"]), str(led.at[i, "规则"]))
            c = led.at[i, "撤单时间"]
            if k in want and not (isinstance(c, str) and c.strip()):
                led.at[i, "撤单时间"] = str(_ts(when).floor("s"))
                if k in filled:
                    led.at[i, "成交比例"] = filled[k]
                n += 1
        if n:
            save(led, path)
    return n


def import_signals(log_path: str | Path, ledger_path: str | Path, rule: str, since, until=None) -> tuple[int, int]:
    """把信号日志里某段时间扫描出的吃单 / 挂单补记进账本（老日志没有盘口定义和 condition_id：盘口从名称还原，
    condition_id 结算时从 Polymarket 补）。"""
    s = pd.read_csv(log_path, dtype={"token": str, "condition_id": str})
    t = pd.to_datetime(s["扫描时间"])
    keep = t >= pd.Timestamp(since)
    if until is not None:
        keep &= t <= pd.Timestamp(until)
    s = s[keep & s["动作"].isin(["吃单", "挂单"])]
    added = skipped = 0
    for _, g in s.groupby("扫描时间", sort=True):
        a, b = record(g, ledger_path, rule)
        added, skipped = added + a, skipped + b
    return added, skipped


# ---------- 结算 ----------

def _gamma_market(token: str, get) -> dict | None:
    from ..data.polymarket import GAMMA

    for params in ({"clob_token_ids": token}, {"clob_token_ids": token, "closed": "true"}):
        try:
            r = get(f"{GAMMA}/markets", params)
        except Exception:  # noqa: BLE001
            continue
        if r:
            return r[0]
    return None


def _as_list(v):
    return json.loads(v) if isinstance(v, str) else (v or [])


def pm_result(mkt: dict | None, token: str) -> float | None:
    """Polymarket 已结算：我们买的那个 token 拿到多少（1 / 0，走水 0.5）；没结算返回 None。"""
    if not mkt or not mkt.get("closed"):
        return None
    ids = [str(x) for x in _as_list(mkt.get("clobTokenIds"))]
    prices = _as_list(mkt.get("outcomePrices"))
    if str(token) not in ids or len(prices) != len(ids):
        return None
    p = float(prices[ids.index(str(token))])
    if p in (0.0, 1.0) or (mkt.get("umaResolutionStatus") == "resolved" and p == 0.5):
        return p
    return None


def final_score(mkt: dict | None) -> tuple[int, int] | None:
    """Polymarket 赛事信息里的终场比分（主-客）。"""
    for e in (mkt or {}).get("events") or []:
        sc, per = e.get("score"), str(e.get("period") or "").upper()
        if sc and (e.get("ended") or per in FINAL_PERIODS):
            m = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", str(sc))
            if m:
                return int(m.group(1)), int(m.group(2))
    return None


def _history_score(r: dict, history: pd.DataFrame | None) -> tuple[int, int] | None:
    if history is None or history.empty:
        return None
    ko = _ts(r["开球"])
    h = history[(history["home"] == r["主队"]) & (history["away"] == r["客队"])
                & ((pd.to_datetime(history["date"]) - ko.normalize()).abs() <= pd.Timedelta(days=1))]
    if h.empty or pd.isna(h["hg"].iloc[0]):
        return None
    return int(h["hg"].iloc[0]), int(h["ag"].iloc[0])


def result_from_score(market: Market, side: str, hg: int, ag: int) -> float:
    """按比分算我们买的那一边拿到多少（1 / 0，整数盘走水 0.5）。"""
    n = max(11, hg + 1, ag + 1)
    P = np.zeros((n, n))
    P[hg, ag] = 1.0
    y = float(fair_value(P, market))
    return y if side == "YES" else 1.0 - y


def _cancel_epoch(r: dict) -> int | None:
    c = r.get("撤单时间")
    return _epoch(c) if isinstance(c, str) and c.strip() else None


def _trade(x) -> tuple:
    """成交记录统一成 (时间戳, token, 价格, 数量, 买卖方向或 None)：新缓存每行 5 个元素，旧缓存 4 个（没有方向）。"""
    return int(x[0]), str(x[1]), float(x[2]), float(x[3]), (str(x[4]).upper() if len(x) > 4 and x[4] else None)


def fill_method(r: dict) -> str:
    """这一行按哪个口径结算：挂单有“买一数量”→ 3（排队位置）；其余 → 2（成交价取整）。"""
    return FILL_METHOD if r.get("动作") == "挂单" and _num(r.get("买一数量")) is not None else "2"


def maker_fill(r: dict, trades: list | None, method: str | int | None = None) -> tuple[float, str | None]:
    """挂单成交比例：记录时刻到开球之间，比挂单价低的成交量（+ 等于挂单价的成交量，见下）/ 我们的份数。

    method（默认按 fill_method(r)）：
    - 1：2026-12-14 之前的口径（成交价不取整，容差 1e-9；只用于审计对照）；
    - 2：成交价取整到 0.001；我们比当时的买一高（排第一）时，等于挂单价的成交全算，否则不算；
    - 3：在 2 的基础上，挂单价等于当时买一（排在别人后面）、又记了“买一数量”时，等于挂单价、并且消耗买单的成交
      （卖出本 token，或买入另一边 token）先吃掉排在前面的数量，超出的部分才算我们的。不知道方向的旧缓存按消耗买单算。"""
    if not trades:
        return 0.0, None
    method = str(method or fill_method(r))
    t0, ko = _epoch(r["记录时间"]), _epoch(r["开球"])
    ko = min(ko, _cancel_epoch(r) or ko)  # v2 撤了单：成交只算到撤单为止
    limit = float(r["单价"])
    bid = _num(r.get("买一"))
    tok0 = str(r["token"])
    if method == "1":
        front = bid is None or limit > bid + 1e-9
    else:
        front = bid is None or limit > bid + HALF_TICK  # 我们的价比当时的买一高：这个价位我们排第一
    queue = _num(r.get("买一数量")) if method == "3" and not front else None
    shares = max(float(r["份数"]), 1e-9)
    vol, first = 0.0, None
    for x in sorted(map(_trade, trades), key=lambda t: (t[0], t[1], t[2], t[3], t[4] or "")):
        ts, tok, p, sz, side = x
        if not (t0 <= ts <= ko):
            continue
        mine = tok == tok0
        eq = p if mine else 1.0 - p
        if method == "1":
            below, equal = eq < limit - 1e-9, abs(eq - limit) <= 1e-9
        else:
            eq = round(eq, TICK_ROUND)
            below, equal = eq <= limit - HALF_TICK, abs(eq - limit) < HALF_TICK
        got = 0.0
        if below or (front and equal):
            got = sz
        elif equal and queue is not None:
            consumes = side is None or (side == "SELL" if mine else side == "BUY")
            if consumes:
                eat = min(queue, sz)  # 先吃掉排在我们前面的
                queue -= eat
                got = sz - eat
        if got > 0:
            vol += got
            first = first if first is not None else ts
        if vol >= shares:
            break
    frac = min(1.0, vol / shares)
    return frac, (None if first is None else str(pd.Timestamp(first, unit="s")))


def quote_cross(r: dict, points: list | None, trades: list | None) -> str | None:
    """挂单期间我们这一边的报价（10 分钟一个点）连续两个点跌到挂单价 − 0.05 以下（开球前 15 分钟内的不看）。
    这可能是有人把卖价挂到了我们的挂单价以下（实盘里我们会被成交，真实成交记录里没有，只是因为当时盘口上没有我们这张单），
    也可能只是做市商撤掉买单、中间价往下跳（我们不会成交）——光看价格历史分不清，所以只做标记，不算进成交。
    等于最近一笔成交价的点不算（价差大时 Polymarket 显示的是最近成交价）。返回第一次穿价的时间，没有返回 None。"""
    if not points:
        return None
    t0, ko = _epoch(r["记录时间"]), _epoch(r["开球"])
    c = _cancel_epoch(r)
    if c is not None:
        ko = min(ko, c + CROSS_QUIET)  # 撤单之后的报价不看（下面的条件是 < ko − CROSS_QUIET）
    limit = float(r["单价"])
    tr = sorted((x[0], x[2] if x[1] == str(r["token"]) else 1.0 - x[2]) for x in map(_trade, trades or []))

    def low(ts, p):
        if not (t0 < ts < ko - CROSS_QUIET) or p > limit - CROSS_GAP + 1e-9:
            return False
        last = [eq for t, eq in tr if t <= ts]
        return not (last and abs(last[-1] - p) < 0.006)

    pts = sorted(points)
    for (ta, pa), (tb, pb) in zip(pts, pts[1:]):
        if low(ta, pa) and low(tb, pb):
            return str(pd.Timestamp(ta, unit="s"))
    return None


def close_price(points: list | None, ko) -> float | None:
    """开赛价：开球前 40 分钟内各点（10 分钟一个）的中位数；这段时间没有点就用 3 小时内最后一个点。
    不直接用最后一个点：开球前几分钟做市商撤单，中间价会乱跳（例如 Juve Stabia 进球大 0.5 开球前 5 分钟从 0.60 跳到 0.405）。"""
    from ..backtest.pm_history import price_at

    k = _epoch(ko)
    near = [p for t, p in (points or []) if k - CLOSE_WINDOW <= t <= k - 60]
    if near:
        return float(np.median(near))
    return price_at(points, k - 60, max_age_hours=3.0)


TRADES_CACHE = Path("data/cache/pm_trades_live")


def _default_trades(cid: str):
    from ..backtest.pm_history import fetch_trades

    return fetch_trades([cid], TRADES_CACHE, workers=1, refresh=True, with_side=True).get(cid)


def _cached_trades(cid: str):
    """审计用：已结束的盘口直接读缓存（结算时已经按开球之后抓过一次），没有缓存才联网。"""
    from ..backtest.pm_history import fetch_trades

    return fetch_trades([cid], TRADES_CACHE, workers=1, refresh=False, with_side=True).get(cid)


class _RunCache:
    """一次结算运行内的缓存：同一盘口在几套规则下各有一行，Gamma、成交、价格只抓一次（P1-5）。"""

    def __init__(self, get, trades_fn, prices_fn):
        self.get, self.trades_fn, self.prices_fn = get, trades_fn, prices_fn
        self.mkts, self.trades, self.prices = {}, {}, {}

    def market(self, token: str):
        if token not in self.mkts:
            self.mkts[token] = _gamma_market(token, self.get)
        return self.mkts[token]

    def trades_of(self, cid: str):
        if cid not in self.trades:
            self.trades[cid] = self.trades_fn(cid)
        return self.trades[cid]

    def prices_of(self, token: str, start: int, end: int):
        k = (token, start, end)
        if k not in self.prices:
            self.prices[k] = self.prices_fn(token, start, end)
        return self.prices[k]


def _default_prices(token: str, start: int, end: int):
    """我们这一边从 start 到 end 的显示价，10 分钟一个点，每个点是那一格开始时的价格
    （小时级的点会把开球前一小时的短暂报价跳动当成开赛价）。读不到返回 None（开赛价、报价穿价都留空）。"""
    from ..backtest.pm_history import _get
    from ..data.polymarket import price_points

    try:
        return price_points(token, start, end, 600, get=_get)
    except Exception:  # noqa: BLE001
        return None


def settle(path: str | Path = LEDGER, now=None, history: pd.DataFrame | None = None, get=None, trades_fn=None,
           prices_fn=None, log=print, redo: bool = False) -> pd.DataFrame:
    """结算开球已超过 2.5 小时、还没结算的记录（redo=True 时已结算的也按现在的口径重算一遍）。
    get / trades_fn / prices_fn 可以换掉（测试用）；prices_fn(token, 开始时间戳, 结束时间戳)。"""
    if get is None:
        from ..data.polymarket import _get as get
    trades_fn = trades_fn or _default_trades
    prices_fn = prices_fn or _default_prices
    now = _ts(pd.Timestamp.now(tz="UTC") if now is None else now)
    led = load(path)
    if led.empty:
        if log:
            log("账本是空的")
        return led
    ko_all = pd.to_datetime(led["开球"])
    states = OPEN + (("已结算", "未成交") if redo else ())
    todo = led.index[led["状态"].isin(states) & (ko_all + SETTLE_AFTER <= now)]
    cache = _RunCache(get, trades_fn, prices_fn)
    changes: dict = {}  # {(编号, 规则): {列: 新值}}：写回时合并到磁盘上最新的账本

    def put(i, col, val):
        led.at[i, col] = val
        changes.setdefault((str(led.at[i, "编号"]), str(led.at[i, "规则"])), {})[col] = val

    done = 0
    for i in todo:
        r = led.loc[i].to_dict()
        tok = str(r["token"])
        mkt = cache.market(tok)
        if mkt and not isinstance(r.get("condition_id"), str):
            r["condition_id"] = mkt.get("conditionId")
            put(i, "condition_id", r["condition_id"])
        score = final_score(mkt) or _history_score(r, history)
        if score:
            put(i, "比分", f"{score[0]}-{score[1]}")
        y, src = pm_result(mkt, tok), "Polymarket 结算"
        mk = _market_of(r)
        if y is None and score and mk is not None:
            y, src = result_from_score(mk, r["方向"], *score), "按比分（Polymarket 还没结算）"
        if y is None:
            put(i, "状态", "待结算")
            put(i, "备注", "还没有赛果（Polymarket 没结算，也拿不到比分）")
            continue
        t0, ko = _epoch(r["记录时间"]), _epoch(r["开球"])
        pts = cache.prices_of(tok, t0 - 1800, ko + 600)
        method = fill_method(r)
        if r["动作"] == "吃单":
            frac, ft, how = 1.0, str(r["记录时间"]), "按卖一吃单"
        else:
            cid = r.get("condition_id")
            trades = cache.trades_of(cid) if isinstance(cid, str) and cid else None
            if trades is None:
                put(i, "状态", "待结算")
                put(i, "备注", "拿不到这个盘口的成交记录，下次再试")
                continue
            frac, ft = maker_fill(r, trades, method)
            how = "真实成交" if frac > 0 else ""
            cross = quote_cross(r, pts, trades) if frac < 1.0 else None
        cp = close_price(pts, r["开球"])
        paid = _num(r.get("卖一")) if r["动作"] == "吃单" and _num(r.get("卖一")) is not None else float(r["单价"])
        put(i, "开赛价", cp)
        put(i, "收盘线价值", np.nan if cp is None else cp - paid)
        put(i, "成交比例", frac)
        put(i, "成交依据", how)
        put(i, "成交时间", ft)
        put(i, "报价穿价", cross if r["动作"] == "挂单" else None)
        put(i, "结果", y)
        put(i, "盈亏", float(r["份数"]) * frac * (y - float(r["单价"])))
        put(i, "状态", "已结算" if frac > 0 else "未成交")
        put(i, "结算时间", str(now.floor("s")))
        put(i, "备注", src + ("" if frac in (0.0, 1.0) else f"；挂单只成交了 {frac:.0%}") + (
            "；挂单期间报价跌破挂单价 0.05 以上（可能会成交，不算进盈亏）" if r["动作"] == "挂单" and cross else "") + (
            f"；{r['撤单时间']} 撤单，成交只算到撤单为止" if r["动作"] == "挂单" and _cancel_epoch(r) else ""))
        put(i, "结算口径", method)
        done += 1
    # 已经结算、但当时没读到价格的行：补开赛价。以前只在结算那一次读，读失败就永远缺，收盘线价值的样本跟着少一笔
    lost = led.index[led["状态"].isin(("已结算", "未成交")) & led["开赛价"].isna()
                     & (ko_all + pd.Timedelta(days=CLOSE_RETRY_DAYS) >= now)]
    for i in lost.difference(todo):
        r = led.loc[i].to_dict()
        ko = _epoch(r["开球"])
        cp = close_price(cache.prices_of(str(r["token"]), _epoch(r["记录时间"]) - 1800, ko + 600), r["开球"])
        if cp is not None:
            paid = _num(r.get("卖一")) if r["动作"] == "吃单" and _num(r.get("卖一")) is not None else float(r["单价"])
            put(i, "开赛价", cp)
            put(i, "收盘线价值", cp - paid)
    with ledger_lock(path):
        led = _merge_changes(load(path), changes)
        started = led["状态"].eq("待开赛") & (pd.to_datetime(led["开球"]) <= now)
        led.loc[started, "状态"] = "待结算"
        save(led, path)
    led.attrs["n_settled"] = done
    if log:
        log(f"这次结算 {done} 笔；账本共 {len(led)} 笔：" + "，".join(f"{k} {v}" for k, v in led["状态"].value_counts().items()))
    return led


def _merge_changes(disk: pd.DataFrame, changes: dict) -> pd.DataFrame:
    """把结算算出的改动按“编号 + 规则”写进磁盘上最新的账本（结算期间别的进程新记的行原样保留）。"""
    if not changes or disk.empty:
        return disk
    key = list(zip(disk["编号"].astype(str), disk["规则"].astype(str)))
    pos: dict = {}
    for j, k in enumerate(key):
        pos.setdefault(k, []).append(disk.index[j])
    for k, cols in changes.items():
        for j in pos.get(k, []):
            for c, v in cols.items():
                if c not in disk.columns:
                    disk[c] = np.nan
                if c in TEXT_COLS and disk[c].dtype != object:
                    disk[c] = disk[c].astype(object)
                disk.at[j, c] = v
    return disk


# ---------- 审计（只输出差异表，不改账本） ----------

AUDIT_COLS = ["行号", "编号", "规则", "主队", "客队", "盘口", "方向", "单价", "买一", "份数", "结果", "原成交比例", "新成交比例",
              "原成交时间", "新成交时间", "原盈亏", "新盈亏", "盈亏差", "说明"]


def audit_fills(led: pd.DataFrame, trades_fn=None, method: str = "2") -> pd.DataFrame:
    """按修正后的口径（默认 2：成交价取整到 0.001）重算“结算口径”一栏为空的旧挂单，只返回成交比例或成交时间变了的行。
    “行号”是账本数据行从 0 数起的位置。不写账本。"""
    trades_fn = trades_fn or _cached_trades
    rows, cache = [], {}
    for pos, r in enumerate(led.to_dict("records")):
        if r.get("动作") != "挂单" or r.get("状态") not in ("已结算", "未成交"):
            continue
        if isinstance(r.get("结算口径"), str) and r["结算口径"].strip():
            continue  # 已经按新口径结算的行不用审计
        cid = r.get("condition_id")
        if not isinstance(cid, str) or not cid:
            continue
        if cid not in cache:
            try:
                cache[cid] = trades_fn(cid)
            except Exception:  # noqa: BLE001
                cache[cid] = None
        tr = cache[cid]
        if tr is None:
            continue
        f_new, t_new = maker_fill(r, tr, method)
        f_old = _num(r.get("成交比例")) or 0.0
        t_old = r.get("成交时间") if isinstance(r.get("成交时间"), str) and r.get("成交时间") else None
        if abs(f_new - f_old) < 1e-9 and t_new == t_old:
            continue
        y = _num(r.get("结果"))
        pnl_old = _num(r.get("盈亏")) or 0.0
        pnl_new = float(r["份数"]) * f_new * (y - float(r["单价"])) if y is not None else np.nan
        why = ("应为未成交" if f_old > 0 and f_new == 0 else "成交比例变了" if abs(f_new - f_old) >= 1e-9
               else "只是成交时间变了")
        rows.append({"行号": pos, "编号": r["编号"], "规则": r["规则"], "主队": r["主队"], "客队": r["客队"], "盘口": r["盘口"],
                     "方向": r["方向"], "单价": r["单价"], "买一": r.get("买一"), "份数": r["份数"], "结果": y,
                     "原成交比例": f_old, "新成交比例": f_new, "原成交时间": t_old, "新成交时间": t_new,
                     "原盈亏": round(pnl_old, 6), "新盈亏": round(pnl_new, 6), "盈亏差": round(pnl_new - pnl_old, 6), "说明": why})
    return pd.DataFrame(rows, columns=AUDIT_COLS)


def write_audit(audit: pd.DataFrame, out_dir: str | Path = "reports/paper") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "fill_audit.csv"
    tmp = p.with_suffix(".tmp")
    audit.to_csv(tmp, index=False)
    tmp.replace(p)
    return p


def verify_results(led: pd.DataFrame, out_dir: str | Path = "reports/paper", get=None, now=None) -> pd.DataFrame:
    """按比分结算的行（Polymarket 当时还没结算），等 Polymarket 正式结算后再核对一次；结果写到 result_check.csv（不改账本）。
    已经核对过（拿到了 Polymarket 结算）的行不再联网。"""
    if get is None:
        from ..data.polymarket import _get as get
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "result_check.csv"
    old = pd.read_csv(p, dtype=str) if p.exists() else pd.DataFrame(columns=["编号", "规则"])
    seen = set(zip(old["编号"].astype(str), old["规则"].astype(str)))
    now = _ts(pd.Timestamp.now(tz="UTC") if now is None else now)
    rows, mkts = [], {}
    for pos, r in enumerate(led.to_dict("records")):
        if r.get("状态") not in ("已结算", "未成交") or not str(r.get("备注") or "").startswith("按比分"):
            continue
        if (str(r["编号"]), str(r["规则"])) in seen:
            continue
        tok = str(r["token"])
        if tok not in mkts:
            mkts[tok] = _gamma_market(tok, get)
        y_pm = pm_result(mkts[tok], tok)
        if y_pm is None:
            continue  # Polymarket 还没结算：下次再核对
        y = _num(r.get("结果"))
        rows.append({"行号": pos, "编号": r["编号"], "规则": r["规则"], "主队": r["主队"], "客队": r["客队"], "盘口": r["盘口"],
                     "方向": r["方向"], "比分": r.get("比分"), "账本结果": y, "Polymarket结算": y_pm,
                     "一致": y is not None and abs(y - y_pm) < 1e-9, "复核时间": str(now.floor("s"))})
    if rows:
        allr = pd.concat([old, pd.DataFrame(rows).astype(str)], ignore_index=True) if len(old) else pd.DataFrame(rows)
        tmp = p.with_suffix(".tmp")
        allr.to_csv(tmp, index=False)
        tmp.replace(p)
    return pd.DataFrame(rows)


# ---------- 报告 ----------

MAIN_RULES = ("挑剔规则+新闻", "挑剔规则v2+新闻")  # 主线（默认规则）：第一代、第二代各一张表，不合并
MIN_CLUSTERS_T = 30                            # 不足 30 场比赛不写 t 值


def cluster_mean_se(x, groups) -> tuple[float, float, int]:
    """平均数、按比赛聚类的标准误（CR1：× G/(G−1)）、比赛场数。同一场的几注残差相关，不能当独立样本。"""
    x = pd.Series(x, dtype=float).reset_index(drop=True)
    g = pd.Series(groups).reset_index(drop=True)
    ok = x.notna()
    x, g = x[ok], g[ok]
    n, G = len(x), g.nunique()
    if n == 0:
        return np.nan, np.nan, 0
    m = float(x.mean())
    if G < 2:
        return m, np.nan, G
    s = (x - m).groupby(g).sum()
    return m, float(np.sqrt((s ** 2).sum() * G / (G - 1)) / n), G


def luck_z(y, p, groups) -> float:
    """运气 z = Σ(结果 − 开赛价) / 按比赛聚类的标准误：|z| < 2 说明盈亏和开赛价给的概率没有显著差别（主要是运气）。"""
    e = pd.Series(y, dtype=float).reset_index(drop=True) - pd.Series(p, dtype=float).reset_index(drop=True)
    g = pd.Series(groups).reset_index(drop=True)
    ok = e.notna()
    e, g = e[ok], g[ok]
    G = g.nunique()
    if G < 2:
        return np.nan
    sg = e.groupby(g).sum()
    var = float((sg ** 2).sum() * G / (G - 1))
    return float(e.sum() / np.sqrt(var)) if var > 0 else np.nan


def _prep(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["_stake"] = d["份数"] * d["成交比例"] * d["单价"]
    d["_match"] = d["主队"].astype(str) + " vs " + d["客队"].astype(str) + " " + pd.to_datetime(d["开球"]).dt.strftime("%m-%d")
    d["_clv_cost"] = d["开赛价"] - d["单价"]  # 收盘线价值含费：吃单的单价已含手续费
    return d


def _main_line(g: pd.DataFrame) -> dict:
    g = _prep(g)
    m, se, G = cluster_mean_se(g["_clv_cost"], g["_match"])
    flat = g["盈亏"] / g["_stake"]
    fm, fse, _ = cluster_mean_se(flat, g["_match"])
    stake = g["_stake"].sum()
    return {"注数": len(g), "比赛场数": g["_match"].nunique(), "下注金额": stake, "盈亏": g["盈亏"].sum(),
            "回报率%": 100 * g["盈亏"].sum() / stake if stake else np.nan,
            "按开赛价应赢": g["开赛价"].sum(), "实际赢": g["结果"].sum(), "运气z": luck_z(g["结果"], g["开赛价"], g["_match"]),
            "收盘线价值含费(点)": 100 * m, "标准误(点)": 100 * se,
            "平注回报t": ("样本不足" if G < MIN_CLUSTERS_T or not np.isfinite(fse) or fse == 0 else f"{fm / fse:+.2f}")}


def dedupe(done: pd.DataFrame) -> pd.DataFrame:
    """去重口径：全部规则里同一盘口同一方向（condition_id + 方向，等价于 token）只取第一次成交的记录。"""
    if done.empty:
        return done
    key = done["token"].astype(str)
    return done.assign(_key=key).sort_values("记录时间", kind="stable").groupby("_key", sort=False).head(1).drop(columns="_key")


def _dedupe_table(done: pd.DataFrame) -> pd.DataFrame:
    f = _prep(dedupe(done))
    rows = []
    for name, g in list(f.groupby("动作")) + ([("合计（去重）", f)] if f["动作"].nunique() > 1 else []):
        m, se, G = cluster_mean_se(g["_clv_cost"], g["_match"])
        fm, fse, _ = cluster_mean_se(g["盈亏"] / g["_stake"], g["_match"])
        rows.append({"动作": name, "盘口数": len(g), "比赛场数": g["_match"].nunique(), "实际赢": g["结果"].sum(),
                     "按开赛价应赢": g["开赛价"].sum(), "运气z": luck_z(g["结果"], g["开赛价"], g["_match"]),
                     "平注回报率%": 100 * fm, "收盘线价值含费(点)": 100 * m, "标准误(点)": 100 * se})
    return pd.DataFrame(rows)


def _summary(g: pd.DataFrame) -> pd.Series:
    stake = g["份数"] * g["成交比例"] * g["单价"]
    clv = pd.to_numeric(g["收盘线价值"], errors="coerce").dropna()
    clv_cost = (pd.to_numeric(g["开赛价"], errors="coerce") - g["单价"]).dropna()
    return pd.Series({"注数": len(g), "下注金额": stake.sum(), "盈亏": g["盈亏"].sum(),
                      "回报率%": 100 * g["盈亏"].sum() / stake.sum() if stake.sum() else np.nan,
                      "模型胜率%": 100 * g["公允价"].mean(), "实际胜率%": 100 * g["结果"].mean(),
                      "买入价%": 100 * g["单价"].mean(),
                      "收盘线价值(点)": 100 * clv.mean() if len(clv) else np.nan,
                      "收盘线价值为正%": 100 * (clv > 0).mean() if len(clv) else np.nan,
                      "收盘线价值含费(点)": 100 * clv_cost.mean() if len(clv_cost) else np.nan})


def _fmt(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    for c in t.columns:
        if c in ("注数", "盘口数", "比赛场数"):
            t[c] = t[c].astype(int)
        elif t[c].dtype.kind == "f":
            fmt = "{:+.2f}" if c == "运气z" else "{:.2f}" if "(点)" in c else "{:.1f}"
            t[c] = t[c].map(lambda v, f=fmt: "" if pd.isna(v) else f.format(v))
    return t


def report(led: pd.DataFrame, out_dir: str | Path = "reports/paper", now=None, audit: pd.DataFrame | None = None) -> Path:
    """评估报告。第一屏只讲默认规则（主线）；再给去重口径；各规则分开列，不做跨规则的合计（同一盘口常在几套规则里重复出现）。
    t 值和标准误按比赛聚类，不足 30 场比赛不写 t 值。audit 不给时读 out_dir/fill_audit.csv（如果有）。"""
    from ..backtest.real import _md

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="Asia/Shanghai") if now is None else pd.Timestamp(now)
    d = led.copy()
    for c in ("份数", "成交比例", "单价", "盈亏", "公允价", "结果", "收盘线价值", "开赛价"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["联赛"] = d["联赛"].map(LEAGUE_CN).fillna(d["联赛"])
    cn_kind = {"home_win": "胜平负", "draw": "胜平负", "away_win": "胜平负", "btts": "双方进球", "spread": "让球",
               "total": "总进球大小", "team_total": "单队进球大小"}
    d["类型"] = d["盘口类型"].map(cn_kind).fillna("其他")
    lines = ["# 模拟交易评估", "",
             f"更新时间：{now:%Y-%m-%d %H:%M}（北京时间）。账本：`data/paper_trades.csv`，每一笔扫描给出的吃单 / 挂单都在里面。",
             "只统计已结算、真的成交了的单；挂单按 Polymarket 的真实成交判断有没有成交，没成交的单独列出。",
             "**几套规则常常买同一个盘口（内部对照、不同时段），所以不同规则的数字不能相加**；"
             "主线只看默认规则，跨规则的结论看“去重口径”。标准误和 t 值按比赛聚类（同一场的几注不是独立的），"
             f"不足 {MIN_CLUSTERS_T} 场比赛不写 t 值。", ""]
    if d.empty:
        lines += ["账本还是空的。", ""]
    else:
        lines += ["状态：" + "，".join(f"{k} {v} 笔" for k, v in d["状态"].value_counts().items()) + "。", ""]
    done = d[d["状态"] == "已结算"]
    if done.empty:
        lines += ["还没有已结算的成交。", ""]
    else:
        lines += ["## 主线：默认规则", "",
                  "“按开赛价应赢” = 各注开赛价（开球前的 Polymarket 价格，当作当时市场给的胜率）之和；"
                  "运气 z = (实际赢 − 应赢) / 按比赛聚类的标准误。收盘线价值含费 = 开赛价 − 单价（吃单的单价已含手续费，挂单是挂单价），"
                  "正数说明买得比开赛时便宜；它比盈亏更早能看出有没有优势。", ""]
        shown = False
        for rule in MAIN_RULES:
            g = done[done["规则"] == rule]
            if g.empty:
                continue
            shown = True
            lines += [f"### {rule}", "", _md(_fmt(pd.DataFrame([_main_line(g)]))), ""]
            for by, title in (("动作", "吃单 / 挂单"), ("联赛", "按联赛"), ("类型", "按盘口类型")):
                t = pd.DataFrame([{by: k, **_main_line(x)} for k, x in g.groupby(by)])
                lines += [f"{rule}：{title}（探索性，分组越细越不可靠）", "", _md(_fmt(t)), ""]
            day = g.assign(日期=(pd.to_datetime(g["开球"]) + pd.Timedelta(hours=8)).dt.strftime("%Y-%m-%d"))
            t = day.groupby("日期").agg(注数=("盈亏", "size"), 盈亏=("盈亏", "sum")).reset_index()
            t["累计盈亏"] = t["盈亏"].cumsum()
            lines += [f"{rule}：按日期（北京时间）", "", _md(_fmt(t)), ""]
        if not shown:
            lines += ["默认规则还没有已结算的成交。", ""]
        lines += ["## 去重口径（全部规则，同一盘口同一方向只算第一次成交的那一笔）", "",
                  "回答“这些盘口本身怎么样”：几套规则重复买的同一个盘口只算一次。平注回报率 = 每注 (结果 − 单价) / 单价 的平均。", "",
                  _md(_fmt(_dedupe_table(done))), ""]
    if audit is None and (out / "fill_audit.csv").exists():
        try:
            audit = pd.read_csv(out / "fill_audit.csv")
        except Exception:  # noqa: BLE001
            audit = None
    if audit is not None and len(audit):
        a = audit.copy()
        for c in ("原成交比例", "新成交比例", "盈亏差"):
            a[c] = pd.to_numeric(a[c], errors="coerce")
        nf = int(((a["原成交比例"] > 0) & (a["新成交比例"] == 0)).sum())
        lines += ["## 挂单成交口径审计", "",
                  f"按修正口径（成交价取整到 0.001），旧记录里有 {nf} 笔挂单应为未成交，"
                  f"另有 {int((a['说明'] == '只是成交时间变了').sum())} 笔只是成交时间推后；"
                  f"盈亏相差 {a['盈亏差'].sum():+.1f}（各规则合计，同一盘口可能重复计）。"
                  "账本里的旧记录没有改，明细见 `fill_audit.csv`。", ""]
    if not done.empty:
        t = done.groupby("规则").apply(_summary, include_groups=False).reset_index()
        lines += ["## 各规则明细（同一盘口在几套规则里重复出现，不可加总）", "", _md(_fmt(t)), ""]
    settled = d[d["状态"].isin(["已结算", "未成交"])]
    cr = settled[settled["报价穿价"].notna() & (settled["成交比例"] < 1)]
    if len(cr):
        cr = cr.assign(_extra=cr["份数"] * (1 - cr["成交比例"]) * (cr["结果"] - cr["单价"]))
        t = cr.groupby("规则").agg(笔数=("_extra", "size"), 也成交时多出的盈亏=("_extra", "sum")).reset_index()
        lines += [f"## 报价穿价的挂单（{len(cr)} 笔，各规则分开）", "",
                  "挂单期间我们这一边的报价连续两个点（10 分钟一个）跌到挂单价 − 0.05 以下，但没有真实成交。"
                  "可能是有人把卖价挂到了我们的价以下（实盘会成交），也可能只是做市商撤单（不会成交），分不清，所以没算进上面的盈亏。"
                  "下表是“如果这些也按挂单价全部成交”时各规则的盈亏要再加多少（不可跨规则相加）。", "", _md(_fmt(t)), ""]
    nf = d[d["状态"] == "未成交"]
    if len(nf):
        nf = nf.assign(_hyp=nf["份数"] * (nf["结果"] - nf["单价"]))
        t = nf.groupby("规则").agg(笔数=("_hyp", "size"), 假设全部成交的盈亏=("_hyp", "sum")).reset_index()
        lines += [f"## 没成交的挂单（{len(nf)} 笔，各规则分开）", "",
                  "挂单没成交，往往是价格往对我们有利的方向走了（没人愿意按我们的价卖）。", "", _md(_fmt(t)), ""]
    show = d.sort_values(["开球", "记录时间"], ascending=False).head(150).copy()
    if len(show):
        show["开球(北京)"] = (pd.to_datetime(show["开球"]) + pd.Timedelta(hours=8)).dt.strftime("%m-%d %H:%M")
        t = show[["开球(北京)", "联赛", "主队", "客队", "盘口", "方向", "规则", "动作", "公允价", "单价", "份数", "状态",
                  "成交比例", "比分", "结果", "开赛价", "收盘线价值", "盈亏"]].copy()
        for c in ("公允价", "单价", "开赛价", "收盘线价值"):
            t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
        for c in ("份数", "盈亏"):
            t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
        t["成交比例"] = t["成交比例"].map(lambda v: "" if pd.isna(v) else f"{v:.0%}")
        t["结果"] = t["结果"].map(lambda v: "" if pd.isna(v) else {1.0: "赢", 0.0: "输", 0.5: "走水"}.get(float(v), f"{v:.2f}"))
        lines += ["## 逐笔（最近 150 笔，开球时间倒序）", "", _md(t.fillna("")), ""]
    lines += ["## 口径", "",
              "- 吃单按记录时的卖一成交，含手续费；挂单只有在记录之后、开球之前出现了不高于挂单价的真实成交才算成交"
              "（成交价先取整到 0.001；等于挂单价的成交，我们当时比买一高、排在最前时全算；"
              "排在别人后面时，记了“买一数量”的新记录先扣掉排在前面的量，旧记录不算）。“结算口径”一栏：空 = 2026-12-14 之前结算的，2 = 成交价取整，3 = 再加排队位置。",
              "- 挂单期间报价跌破挂单价 0.05 以上（连续两个 10 分钟点，开球前 15 分钟内不看）记为“报价穿价”，单独列出，不算进成交：",
              "  光看价格历史分不清是有人挂了更低的卖价（实盘会成交），还是做市商撤单（不会成交）。",
              "- 开赛价 = 开球前 40 分钟内 10 分钟价的中位数（开球前几分钟做市商撤单，单个点会乱跳）。",
              "- 赛果以 Polymarket 的结算为准；收盘线价值 = 开赛价 − 买入价（吃单用卖一、不含手续费）；"
              "收盘线价值含费 = 开赛价 − 单价（吃单含手续费）。正数说明买在了比开赛时更好的价。",
              "- 同一规则下同一个盘口只记第一次给出的单；“挑剔规则·不限时段”是 12 月 8 日 14:26 那次不限开赛前时段的扫描补记的。", ""]
    p = out / "report.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def upcoming_windows(log_path: str | Path, now=None, hours: tuple[float, float] = (1.0, 3.0),
                     fixtures: pd.DataFrame | None = None) -> pd.DataFrame:
    """还没开球的比赛和它们的下单时段（开球前 hours 小时）。fixtures（Gamma 赛程，paper-run 每轮取一次）给了就用它；
    没有时退回信号日志里最近一次扫描的比赛列表（上次如果只扫了部分比赛，其余比赛就看不到）。"""
    now = _ts(pd.Timestamp.now(tz="UTC") if now is None else now)
    if fixtures is not None and not fixtures.empty:
        s = fixtures[["联赛", "主队", "客队", "开球"]].drop_duplicates(["主队", "客队"]).copy()
        ko = pd.to_datetime(s["开球"])
        s = s.assign(开球=ko)[ko > now].sort_values("开球")
        s["时段开始"] = s["开球"] - pd.Timedelta(hours=hours[1])
        s["时段结束"] = s["开球"] - pd.Timedelta(hours=hours[0])
        return s[["联赛", "主队", "客队", "开球", "时段开始", "时段结束"]].reset_index(drop=True)
    p = Path(log_path)
    if not p.exists():
        return pd.DataFrame()
    s = pd.read_csv(p, usecols=["扫描时间", "联赛", "主队", "客队", "开球"])
    s = s[s["扫描时间"] == s["扫描时间"].max()].drop_duplicates(["主队", "客队"])
    ko = pd.to_datetime(s["开球"])
    s = s.assign(开球=ko)[ko > now].sort_values("开球")
    s["时段开始"] = s["开球"] - pd.Timedelta(hours=hours[1])
    s["时段结束"] = s["开球"] - pd.Timedelta(hours=hours[0])
    return s[["联赛", "主队", "客队", "开球", "时段开始", "时段结束"]].reset_index(drop=True)
