"""SQLite 存储：新闻、AI 抽取结果、预测、模拟/实盘注单、大模型缓存。"""
from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
  id TEXT PRIMARY KEY, url TEXT, title TEXT, summary TEXT, text TEXT, source TEXT, domain TEXT,
  tier REAL, published TEXT, fetched TEXT, teams TEXT
);
CREATE TABLE IF NOT EXISTS facts (
  id INTEGER PRIMARY KEY AUTOINCREMENT, article_id TEXT, team TEXT, player TEXT, status TEXT, reason TEXT,
  role TEXT, expected_return TEXT, confidence REAL, evidence TEXT, verified INTEGER, tier REAL,
  published TEXT, source_url TEXT, model TEXT, created TEXT
);
CREATE INDEX IF NOT EXISTS facts_team ON facts(team, published);
CREATE TABLE IF NOT EXISTS team_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, article_id TEXT, team TEXT, type TEXT, direction TEXT,
  magnitude TEXT, confidence REAL, evidence TEXT, verified INTEGER, tier REAL, published TEXT,
  source_url TEXT, created TEXT
);
CREATE TABLE IF NOT EXISTS extracted (
  article_id TEXT, team TEXT, model TEXT, created TEXT, PRIMARY KEY(article_id, team)
);
CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, response TEXT, model TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS player_status (
  id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT, div TEXT, team TEXT, player TEXT, status TEXT,
  detail TEXT, start_pct REAL, updated TEXT, fetched TEXT
);
CREATE INDEX IF NOT EXISTS ix_player_status ON player_status(source, fetched, team);
CREATE TABLE IF NOT EXISTS availability_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, match_key TEXT, div TEXT, kickoff TEXT, team TEXT,
  player TEXT, in_xi INTEGER, att_imp REAL, def_imp REAL, p_out REAL, status TEXT, sources TEXT,
  m_att REAL, m_def REAL
);
CREATE INDEX IF NOT EXISTS ix_avail_snap ON availability_snapshots(match_key, created);
CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, match_key TEXT, div TEXT, kickoff TEXT,
  home TEXT, away TEXT, lh_base REAL, la_base REAL, lh REAL, la REAL, probs TEXT, adjustments TEXT
);
CREATE TABLE IF NOT EXISTS bets (
  id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, mode TEXT, match_key TEXT, div TEXT, kickoff TEXT,
  home TEXT, away TEXT, market TEXT, token_id TEXT, outcome TEXT, label TEXT, model_q REAL, price REAL,
  eff_price REAL, shares REAL, stake REAL, fee REAL, maker INTEGER, status TEXT, order_id TEXT,
  settled_at TEXT, hg REAL, ag REAL, pnl REAL, close_price REAL, clv REAL, notes TEXT
);
CREATE INDEX IF NOT EXISTS bets_status ON bets(status, kickoff);
CREATE TABLE IF NOT EXISTS disagreements (
  id INTEGER PRIMARY KEY AUTOINCREMENT, first_seen TEXT, last_seen TEXT, n_seen INTEGER,
  match_key TEXT, div TEXT, kickoff TEXT, home TEXT, away TEXT, market TEXT, token_id TEXT, opp_token_id TEXT,
  outcome TEXT, label TEXT, q REAL, q_pin REAL, mid REAL, bid REAL, ask REAL, eff_price REAL,
  opp_ask REAL, opp_eff REAL, gap REAL, volume REAL, status TEXT, reasons TEXT, checks TEXT, news_verdict TEXT,
  bet_id INTEGER, last_mid REAL, last_q REAL,
  result INTEGER, hg REAL, ag REAL, close_price REAL, clv REAL, pnl_model REAL, pnl_reverse REAL, settled_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS disagreements_key ON disagreements(match_key, token_id);
CREATE TABLE IF NOT EXISTS quotes (
  id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, match_key TEXT, div TEXT, kickoff TEXT, token_id TEXT,
  condition_id TEXT, market TEXT, line REAL, label TEXT, outcome TEXT, is_first INTEGER, q REAL,
  bid REAL, ask REAL, mid REAL, bid_size REAL, ask_size REAL, volume REAL, fee_rate REAL, fee_exp REAL,
  decision TEXT, reason TEXT, strategy TEXT, event_id TEXT,
  close_mid REAL, clv_mid REAL, y INTEGER, settled_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_quotes_settle ON quotes(y, kickoff);
CREATE INDEX IF NOT EXISTS ix_quotes_match ON quotes(match_key, created);
"""

# 旧数据库补列（启动时自动执行，可重复执行：只加列，不改已有数据）。
# 2026-12-14 起（独立审核方案 P0-1 / P0-4 / P1-4 / P1-6 / P2-4）新增的列都在这里，旧注单这些列为空。
MIGRATIONS: tuple[tuple[str, str, str], ...] = (
    ("bets", "tag", "TEXT"), ("bets", "q_pin", "REAL"), ("bets", "model_base", "TEXT"),
    ("bets", "flags", "TEXT"), ("bets", "mid", "REAL"), ("bets", "strategy", "TEXT"),
    ("disagreements", "model_base", "TEXT"), ("disagreements", "flags", "TEXT"),
    # P0-4 记单时多存的盘口信息（挂单按成交记录判成交要用）
    ("bets", "condition_id", "TEXT"), ("bets", "opp_token_id", "TEXT"), ("bets", "best_bid", "REAL"),
    ("bets", "best_ask", "REAL"), ("bets", "queue_ahead", "REAL"), ("bets", "fill_rule", "TEXT"),
    ("bets", "min_size", "REAL"), ("bets", "shares_ordered", "REAL"),
    # P0-1 同一结果（兑付掩码）的键
    ("bets", "payoff_key", "TEXT"),
    # P0-4 旧单按成交记录补算的新口径（不改写原来的 status / pnl）
    ("bets", "status_v2", "TEXT"), ("bets", "pnl_v2", "REAL"), ("bets", "fill_shares_v2", "REAL"),
    ("bets", "fill_v2_note", "TEXT"),
    # P1-6 结算核对
    ("bets", "event_id", "TEXT"), ("bets", "kickoff_actual", "TEXT"), ("bets", "settle_mismatch", "INTEGER"),
    ("bets", "settle_note", "TEXT"),
    # P1-4 是否在回测覆盖的盘口线内
    ("bets", "bt_universe", "INTEGER"),
    ("disagreements", "invalid_reason", "TEXT"), ("disagreements", "event_id", "TEXT"),
    ("disagreements", "settle_mismatch", "INTEGER"),
    # 2026-12-23 每股付多少（1 / 0，取消的比赛按 Polymarket 的结算是 0.5）；以前的注单为空，按 won / lost 算
    ("bets", "pays", "REAL"),
)

# P1-9：这些列一律存 UTC ISO 字符串（带 T 和 +00:00）。手写 SQL 比较时间请用 now_iso()，不要用 datetime('now')
TIME_COLUMNS = {"created", "kickoff", "published", "fetched", "settled_at", "first_seen", "last_seen"}
_ISO_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?\+00:00$")


def check_time_value(col: str, value: Any) -> None:
    """时间列写入前检查格式；不符合就抛 ValueError（None 和空串放过）。"""
    if value is None or value == "":
        return
    if not isinstance(value, str) or not _ISO_UTC.match(value):
        raise ValueError(f"时间列 {col} 必须是 UTC ISO 格式（YYYY-MM-DDTHH:MM:SS[.ffffff]+00:00），收到 {value!r}")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | Path, timeout: float = 60.0):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # P3-3：等锁最多 60 秒；WAL 模式下读写互不阻塞（夜间任务和手动查询同时进行时不再 database is locked）
        self.con = sqlite3.connect(str(path), timeout=timeout)
        self.con.row_factory = sqlite3.Row
        self.con.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
        try:
            self.con.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError:      # 只读介质等情况：沿用原来的日志模式
            pass
        # P1-9：手写 SQL 用 now_iso() 和库里的时间列比较（格式一致）
        self.con.create_function("now_iso", 0, now_iso)
        self._tx_depth = 0
        self.con.executescript(SCHEMA)
        self.migrate()

    def migrate(self) -> list[tuple[str, str]]:
        """补列（可重复执行）。返回这次新加的 (表, 列)。"""
        added = []
        for table, col, typ in MIGRATIONS:
            cols = {r[1] for r in self.con.execute(f"PRAGMA table_info({table})").fetchall()}
            if col not in cols:
                self.con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
                added.append((table, col))
        self.con.commit()
        return added

    @contextmanager
    def transaction(self):
        """一组写入一次提交（中途出错整组回滚）。可以嵌套，最外层结束时才提交。"""
        self._tx_depth += 1
        try:
            yield self
        except BaseException:
            self._tx_depth -= 1
            if self._tx_depth == 0:
                self.con.rollback()
            raise
        else:
            self._tx_depth -= 1
            if self._tx_depth == 0:
                self.con.commit()

    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        cur = self.con.execute(sql, tuple(params))
        if self._tx_depth == 0:
            self.con.commit()
        return cur

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[dict]:
        return [dict(r) for r in self.con.execute(sql, tuple(params)).fetchall()]

    def insert(self, table: str, row: dict, or_ignore: bool = False) -> int:
        for col in TIME_COLUMNS.intersection(row):
            check_time_value(col, row[col])
        cols = ",".join(row)
        qs = ",".join("?" for _ in row)
        verb = "INSERT OR IGNORE" if or_ignore else "INSERT"
        vals = [json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for v in row.values()]
        cur = self.execute(f"{verb} INTO {table} ({cols}) VALUES ({qs})", vals)
        return cur.lastrowid

    # ---- 大模型缓存 ----
    def llm_get(self, key: str) -> str | None:
        r = self.con.execute("SELECT response FROM llm_cache WHERE key=?", (key,)).fetchone()
        return r[0] if r else None

    def llm_put(self, key: str, response: str, model: str) -> None:
        self.execute("INSERT OR REPLACE INTO llm_cache VALUES (?,?,?,?)", (key, response, model, now_iso()))
