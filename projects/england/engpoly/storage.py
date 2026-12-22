"""SQLite 存储：新闻、抽取结果、赔率快照、预测、订单、结算、API 配额。

所有表都带时间戳，方便日后做前向回测（尤其是 AI 新闻特征，没有免费的历史数据可回测）。
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS news_items (
    id TEXT PRIMARY KEY,
    team TEXT,
    league TEXT,
    source TEXT,
    url TEXT,
    title TEXT,
    summary TEXT,
    body TEXT,
    published_utc TEXT,
    fetched_utc TEXT
);
CREATE INDEX IF NOT EXISTS idx_news_team ON news_items(team, published_utc);

CREATE TABLE IF NOT EXISTS extractions (
    news_id TEXT,
    team TEXT,
    model TEXT,
    payload TEXT,
    n_players INTEGER,
    n_events INTEGER,
    n_dropped INTEGER,
    created_utc TEXT,
    PRIMARY KEY (news_id, team)
);

CREATE TABLE IF NOT EXISTS odds_snapshots (
    snapshot_utc TEXT,
    league TEXT,
    commence_utc TEXT,
    home TEXT,
    away TEXT,
    bookmaker TEXT,
    market TEXT,
    outcome TEXT,
    point REAL,
    price REAL
);
CREATE INDEX IF NOT EXISTS idx_odds_match ON odds_snapshots(home, away, commence_utc);

CREATE TABLE IF NOT EXISTS lineups (
    fixture_key TEXT,
    team TEXT,
    player TEXT,
    is_starter INTEGER,
    fetched_utc TEXT
);

CREATE TABLE IF NOT EXISTS forecasts (
    created_utc TEXT,
    league TEXT,
    match_key TEXT,
    home TEXT,
    away TEXT,
    kickoff_utc TEXT,
    lam_home_model REAL,
    lam_away_model REAL,
    lam_home_market REAL,
    lam_away_market REAL,
    lam_home REAL,
    lam_away REAL,
    rho REAL,
    p_red_home REAL,
    p_red_away REAL,
    uncertain INTEGER,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS selections (
    created_utc TEXT,
    match_key TEXT,
    market_id TEXT,
    token_id TEXT,
    market_type TEXT,
    label TEXT,
    p_model REAL,
    best_bid REAL,
    best_ask REAL,
    cost REAL,
    edge REAL,
    ev REAL
);

CREATE TABLE IF NOT EXISTS orders (
    order_ref TEXT PRIMARY KEY,
    created_utc TEXT,
    mode TEXT,
    status TEXT,
    match_key TEXT,
    kickoff_utc TEXT,
    market_id TEXT,
    condition_id TEXT,
    token_id TEXT,
    market_type TEXT,
    label TEXT,
    side TEXT,
    price REAL,
    size REAL,
    stake_usd REAL,
    p_model REAL,
    edge REAL,
    exchange_order_id TEXT,
    closing_price REAL,
    filled_size REAL,
    pnl REAL,
    settled_utc TEXT,
    raw TEXT
);

-- 影子记录（D 段前向检验）：只追加，不更新、不删除。见 docs/模型改进计划.md 2.6、docs/D段登记.md
CREATE TABLE IF NOT EXISTS shadow_records (
    record_id TEXT PRIMARY KEY,
    batch_id TEXT,              -- 同一次记录（同一时刻、同一场比赛、同一方案）的所有代币共用
    created_utc TEXT,           -- 记录时刻（价格和模型都是这一刻的）
    kind TEXT,                  -- decision（周五 / 周二 16:00）/ post_lineup（首发公布后）/ close（开球前 5 分钟）
    scheme TEXT,                -- base（现有基础模型，对照）/ base+adj（冻结的基础模型 + 调整层）/ market（只记盘口）
    config_hash TEXT,
    code_version TEXT,
    train_cutoff TEXT,          -- 训练数据里最后一场比赛
    fit_ref TEXT,               -- 模型拟合时点
    league TEXT,
    match_key TEXT,
    home TEXT,
    away TEXT,
    kickoff_utc TEXT,
    kickoff_source TEXT,        -- 开球时间来源：fixtures（赛程核实）/ gamma / slug_fallback
    lam_h REAL,
    lam_a REAL,
    rho REAL,
    token_id TEXT,
    family TEXT,
    sel_kind TEXT,
    sel_side TEXT,
    sel_line REAL,
    label TEXT,
    p_model REAL,
    p_book REAL,                -- 庄家参考概率（只作参考，不参与计算）
    bid REAL,
    ask REAL,
    bid_size REAL,
    ask_size REAL,
    bid_depth5 REAL,            -- 买一往下 5 分以内的总股数
    ask_depth5 REAL,
    extra TEXT
);

CREATE TABLE IF NOT EXISTS shadow_results (
    match_key TEXT PRIMARY KEY,
    league TEXT,
    home TEXT,
    away TEXT,
    kickoff_utc TEXT,
    hg INTEGER,
    ag INTEGER,
    source TEXT,
    added_utc TEXT
);

CREATE TABLE IF NOT EXISTS api_quota (
    api TEXT,
    day TEXT,
    calls INTEGER,
    PRIMARY KEY (api, day)
);

CREATE TABLE IF NOT EXISTS live_checks (
    created_utc TEXT,
    ok INTEGER,
    details TEXT
);

-- 调整明细（A8，2026-12-14）：扫描时每场比赛的调整项和备注；每场每个状态（首发前 / 首发后）只留最后一次。
-- 以后回答“每一类调整各自有没有用”，联赛平均调整量也从这里取。存的是冻结调整层的原始输出。
CREATE TABLE IF NOT EXISTS adjust_items (
    created_utc TEXT,
    league TEXT,
    match_key TEXT,
    home TEXT,
    away TEXT,
    kickoff_utc TEXT,
    has_lineup INTEGER,         -- 1 = 两队首发都已知（首发后）；0 = 首发前
    team TEXT,
    player TEXT,
    kind TEXT,                  -- attack / defence / role …；note = 预测备注（detail 里是原文）
    target TEXT,                -- own（本队进攻）/ opp（对手进攻）
    delta_log REAL,
    detail TEXT,
    fresh INTEGER,
    lam_base_h REAL,            -- 基础模型 λ
    lam_base_a REAL,
    lam_adj_h REAL,             -- 调整后 λ（市场融合之前）
    lam_adj_a REAL
);
CREATE INDEX IF NOT EXISTS idx_adjust_match ON adjust_items(match_key, has_lineup);

-- D 段评估（A12）：每算一次统计量记一行（条数模式不写）。表结构和 engpoly/research/d_eval.py 的 RUNS_TABLE 一致
CREATE TABLE IF NOT EXISTS d_eval_runs (
    created_utc TEXT,
    test_id TEXT,
    scheme TEXT,
    league TEXT,
    kind TEXT,
    n_matches INTEGER,
    n_required INTEGER,
    status TEXT,
    code_sha256 TEXT,
    result TEXT
);

-- 查询用索引（A8）：影子记录按时点 / 比赛、按代币查；订单按模式 / 状态查；预测按比赛查
CREATE INDEX IF NOT EXISTS idx_shadow_kind_match ON shadow_records(kind, match_key);
CREATE INDEX IF NOT EXISTS idx_shadow_token_kind ON shadow_records(token_id, kind);
CREATE INDEX IF NOT EXISTS idx_orders_mode_status ON orders(mode, status);
CREATE INDEX IF NOT EXISTS idx_forecasts_match ON forecasts(match_key, created_utc);
"""

# 老数据库缺的列（v1.1 新增）：启动时自动补上
MIGRATIONS: dict[str, dict[str, str]] = {
    "orders": {
        "league": "TEXT",
        "order_kind": "TEXT",          # maker / taker
        "fee_per_share": "REAL",       # 吃单每股手续费；挂单为 0
        "cancelled_utc": "TEXT",       # 撤单或过期时间：纸面成交判定窗口的终点
        "fill_checked_utc": "TEXT",    # 成交量最终确认的时间；为空表示还没确认
        "engine_version": "TEXT",
        "fill_rule": "TEXT",           # 纸面挂单成交规则：through / touch
        "exchange_status": "TEXT",     # 交易所返回的原始状态
        "p_book": "REAL",              # 下单时的 Pinnacle 参考概率
        "pricing": "TEXT",             # 定价方式：model / market / blend
        "closing_source": "TEXT",      # 收盘价来源：shadow_close / shadow_pre_close / history；空 = 没有可信收盘价（v1.2）
    },
}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def utcnow_iso() -> str:
    return utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


class DB:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as con:
            con.executescript(SCHEMA)
            for table, cols in MIGRATIONS.items():
                have = {r[1] for r in con.execute(f"PRAGMA table_info({table})").fetchall()}
                for col, typ in cols.items():
                    if col not in have:
                        con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")

    @contextmanager
    def connect(self):
        con = sqlite3.connect(self.path, timeout=30)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()

    def execute(self, sql: str, params: Iterable[Any] = ()) -> None:
        with self.connect() as con:
            con.execute(sql, tuple(params))

    def executemany(self, sql: str, rows: Iterable[Iterable[Any]]) -> None:
        with self.connect() as con:
            con.executemany(sql, [tuple(r) for r in rows])

    def query(self, sql: str, params: Iterable[Any] = ()) -> pd.DataFrame:
        with self.connect() as con:
            return pd.read_sql_query(sql, con, params=tuple(params))

    def update(self, table: str, key_col: str, key: Any, **fields: Any) -> None:
        if not fields:
            return
        cols = list(fields)
        vals = [json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for v in fields.values()]
        self.execute(f"UPDATE {table} SET {', '.join(c + '=?' for c in cols)} WHERE {key_col}=?", [*vals, key])

    def insert_rows(self, table: str, rows: list[dict[str, Any]], replace: bool = False) -> int:
        if not rows:
            return 0
        cols = list(dict.fromkeys(k for r in rows for k in r))  # 各行的列取并集，缺的填 NULL
        verb = "INSERT OR REPLACE" if replace else "INSERT OR IGNORE"
        sql = f"{verb} INTO {table} ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})"
        vals = []
        for r in rows:
            vals.append([json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for v in (r.get(c) for c in cols)])
        with self.connect() as con:
            con.executemany(sql, vals)
        return len(rows)

    # ---- API 配额（API-Football 每天 100 次） ----
    def quota_used(self, api: str, day: str | None = None) -> int:
        day = day or utcnow().strftime("%Y-%m-%d")
        df = self.query("SELECT calls FROM api_quota WHERE api=? AND day=?", (api, day))
        return int(df["calls"].iloc[0]) if len(df) else 0

    def quota_add(self, api: str, n: int = 1) -> None:
        day = utcnow().strftime("%Y-%m-%d")
        with self.connect() as con:
            con.execute(
                "INSERT INTO api_quota(api, day, calls) VALUES(?,?,?) "
                "ON CONFLICT(api, day) DO UPDATE SET calls = calls + excluded.calls",
                (api, day, n),
            )
