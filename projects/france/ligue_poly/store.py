"""SQLite 审计库：新闻、AI 事实、每次预测与信号都带时间戳入库，用于前向测试和复盘。"""
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
  id TEXT PRIMARY KEY, url TEXT, title TEXT, source TEXT, published TEXT, teams TEXT,
  fetched_at TEXT, processed INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS facts (
  id INTEGER PRIMARY KEY AUTOINCREMENT, article_id TEXT, team TEXT, player TEXT, player_id INTEGER,
  fact_type TEXT, status TEXT, published TEXT, created_at TEXT, payload TEXT
);
CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, created_at TEXT, match_key TEXT, league TEXT,
  home TEXT, away TEXT, kickoff TEXT, variant TEXT, lam REAL, mu REAL, payload TEXT
);
CREATE TABLE IF NOT EXISTS signals (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, created_at TEXT, match_key TEXT, market TEXT,
  token_id TEXT, p_model REAL, p_used REAL, best_bid REAL, best_ask REAL, eff_price REAL, ev REAL,
  stake REAL, shares REAL, accepted INTEGER, reason TEXT, order_payload TEXT
);
CREATE TABLE IF NOT EXISTS assessments (
  id INTEGER PRIMARY KEY AUTOINCREMENT, match_key TEXT, input_hash TEXT, created_at TEXT, model TEXT,
  tokens_out INTEGER, context TEXT, payload TEXT
);
CREATE INDEX IF NOT EXISTS idx_assess ON assessments(match_key, input_hash);
CREATE INDEX IF NOT EXISTS idx_facts_team ON facts(team, published);
CREATE INDEX IF NOT EXISTS idx_pred_match ON predictions(match_key);
-- 前向账本（research/ledger.py）：每个入场口径 × 份额一行；收盘价、挂单代理、赛果与盈亏结算后补上
CREATE TABLE IF NOT EXISTS ledger (
  id INTEGER PRIMARY KEY AUTOINCREMENT, policy TEXT, match_key TEXT, token_id TEXT, market TEXT,
  kind TEXT, selection TEXT, tier TEXT, league TEXT, kickoff TEXT,
  entry_run_id TEXT, entry_at TEXT, lead_min REAL, p_model REAL, p_ref REAL, flag INTEGER, ref_status TEXT,
  best_bid REAL, best_ask REAL, eff_price REAL, edge REAL, stake REAL, lineup_status TEXT, maker_price REAL,
  close_mid REAL, close_at TEXT, close_src TEXT, maker_filled INTEGER,
  hg INTEGER, ag INTEGER, won INTEGER, pnl REAL, pnl_flat REAL, clv_mid REAL, clv_eff REAL, settled_at TEXT,
  UNIQUE(policy, match_key, token_id)
);
-- Polymarket 分钟价归档（只存价格变化点：阶梯函数无损压缩）与每个份额的归档记录（避免重复请求）
CREATE TABLE IF NOT EXISTS price_archive (token_id TEXT, ts INTEGER, price REAL, PRIMARY KEY(token_id, ts)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS price_archive_log (token_id TEXT PRIMARY KEY, kickoff TEXT, fetched_at TEXT, points INTEGER,
  status TEXT);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # 定时任务（watch --once）和手工 scan 可能同时写库：锁最多等 30 秒（默认 5 秒）；WAL 让读不挡写、写不挡读
        self.conn = sqlite3.connect(str(path), timeout=30)
        try:
            self.conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError as e:  # 只读介质等：照旧用默认日志模式
            log.warning("SQLite 无法切换到 WAL（继续用默认模式）：%s", e)
        self.conn.executescript(SCHEMA)
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(signals)")}
        # 旧库升级：outcome = 盘口类型与选项（赛后结算、CLV）；p_ref / flag = 博彩参考概率与"差距过大"标注；
        # ref_status = 有没有和博彩参考对照过（ok / missing；旧行为 NULL = 未记录）；
        # tier = 盘口分层 A/B/C；shadow / shadow_stake = 只因策略开关（白名单等）不推荐的影子份额与其假想金额
        for col, typ in (("outcome", "TEXT"), ("p_ref", "REAL"), ("flag", "INTEGER"), ("ref_status", "TEXT"),
                         ("tier", "TEXT"), ("shadow", "INTEGER"), ("shadow_stake", "REAL"),
                         ("sample", "TEXT"), ("engine", "TEXT")):        # 样本编号；代码、参数、修正层的版本
            if col not in cols:
                self.conn.execute(f"ALTER TABLE signals ADD COLUMN {col} {typ}")
        lcols = {r[1] for r in self.conn.execute("PRAGMA table_info(ledger)")}
        # 账本：shadow = 影子组（不推荐、假想下注）；reason = 入场那次扫描的结论（影子写明被哪个开关拦下）
        for col, typ in (("shadow", "INTEGER"), ("reason", "TEXT"), ("sample", "TEXT"), ("engine", "TEXT")):
            if col not in lcols:
                self.conn.execute(f"ALTER TABLE ledger ADD COLUMN {col} {typ}")
        self.conn.commit()

    def article_seen(self, article_id: str) -> bool:
        cur = self.conn.execute("SELECT processed FROM articles WHERE id=?", (article_id,))
        row = cur.fetchone()
        return bool(row and row[0])

    def save_article(self, a, processed: bool) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO articles VALUES (?,?,?,?,?,?,?,?)",
            (a.id, a.url, a.title, a.source, a.published.isoformat() if a.published else None,
             json.dumps(sorted(a.teams)), now_iso(), int(processed)),
        )
        self.conn.commit()

    def save_facts(self, article_id: str, facts) -> None:
        for f in facts:
            d = f.as_dict()
            self.conn.execute(
                "INSERT INTO facts (article_id, team, player, player_id, fact_type, status, published, created_at, payload)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (article_id, f.team, f.player, f.player_id, f.fact_type, f.status, d["published"], now_iso(),
                 json.dumps(d, ensure_ascii=False)),
            )
        self.conn.commit()

    # 自带有效期的事实（缺阵场次、预计复出日、停赛场次、停赛生效日）：不受 hours 窗口限制，long_hours 内都加载
    LONG_LIVED_KEYS = ("absence_matches", "expected_return", "suspension_matches", "effective_from")

    def recent_facts(self, hours: int = 96, long_hours: float | None = 24 * 60) -> list[dict]:
        """hours 内发布的全部事实 + long_hours 内发布、且自带有效期的事实（审计 P1-9：长伤停、多场停赛以前过了
        120 小时就不再加载，球员从"缺阵"回到推断值）。是否仍然适用由 aggregate 按各自的有效期判断。"""
        now = datetime.now(timezone.utc)
        since = (now - timedelta(hours=hours)).isoformat()
        cur = self.conn.execute("SELECT payload FROM facts WHERE COALESCE(published, created_at) >= ?", (since,))
        out = [json.loads(r[0]) for r in cur.fetchall()]
        if long_hours and long_hours > hours:
            since_long = (now - timedelta(hours=long_hours)).isoformat()
            cur = self.conn.execute("SELECT payload FROM facts WHERE COALESCE(published, created_at) >= ? AND "
                                    "COALESCE(published, created_at) < ?", (since_long, since))
            for (p,) in cur.fetchall():
                d = json.loads(p)
                if any(d.get(k) for k in self.LONG_LIVED_KEYS):
                    out.append(d)
        return out

    def save_prediction(self, run_id: str, pred, variant: str = "full") -> None:
        self.conn.execute(
            "INSERT INTO predictions (run_id, created_at, match_key, league, home, away, kickoff, variant, lam, mu, payload)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, now_iso(), pred.match_key, pred.league, pred.home, pred.away,
             pred.kickoff.isoformat() if pred.kickoff else None, variant, pred.lam, pred.mu,
             json.dumps(pred.summary(), ensure_ascii=False, default=str)),
        )
        self.conn.commit()

    def commit(self) -> None:
        self.conn.commit()

    def save_signal(self, run_id: str, cand, order_payload: dict | None = None, commit: bool = True,
                    sample: str | None = None, engine: str | None = None) -> None:
        """commit=False：先不提交（扫描时每场比赛的几十行一起提交一次，见 Store.commit）。"""
        d = cand.as_dict()
        self.conn.execute(
            "INSERT INTO signals (run_id, created_at, match_key, market, token_id, p_model, p_used, best_bid, best_ask,"
            " eff_price, ev, stake, shares, accepted, reason, order_payload, outcome, p_ref, flag, ref_status,"
            " tier, shadow, shadow_stake, sample, engine)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, now_iso(), d["match"], d["market"], d["token_id"], d["p_model"], d["p_used"], d["best_bid"],
             d["best_ask"], d["eff_price"], d["ev"], d["stake_usdc"], d["shares"], int(d["accepted"]), d["reason"],
             json.dumps(order_payload, ensure_ascii=False) if order_payload else None,
             json.dumps(d.get("outcome") or {}, ensure_ascii=False), d.get("p_ref"), int(bool(d.get("flag"))),
             d.get("ref_status"), d.get("tier"), int(bool(d.get("shadow"))), d.get("shadow_stake"),
             sample, engine),
        )
        if commit:
            self.conn.commit()

    def save_assessment(self, match_key: str, input_hash: str, context: dict, payload: dict, model: str = "",
                        tokens_out: int = 0) -> None:
        self.conn.execute(
            "INSERT INTO assessments (match_key, input_hash, created_at, model, tokens_out, context, payload)"
            " VALUES (?,?,?,?,?,?,?)",
            (match_key, input_hash, now_iso(), model, int(tokens_out), json.dumps(context, ensure_ascii=False),
             json.dumps(payload, ensure_ascii=False)),
        )
        self.conn.commit()

    def get_assessment(self, match_key: str, input_hash: str, max_age_hours: float = 12.0) -> dict | None:
        """同一场、输入完全相同、且不太旧的研判直接复用（省时间和 token）。"""
        since = (datetime.now(timezone.utc) - timedelta(hours=max_age_hours)).isoformat()
        cur = self.conn.execute(
            "SELECT payload FROM assessments WHERE match_key=? AND input_hash=? AND created_at>=?"
            " ORDER BY id DESC LIMIT 1", (match_key, input_hash, since))
        row = cur.fetchone()
        return json.loads(row[0]) if row else None

    def latest_assessment(self, match_key: str, max_age_hours: float = 12.0) -> dict | None:
        """该场最近一次 AI 研判（不比对输入哈希）：首发快速通道（run_scan(fast=True)）不调大模型时沿用它。"""
        since = (datetime.now(timezone.utc) - timedelta(hours=max_age_hours)).isoformat()
        cur = self.conn.execute("SELECT payload FROM assessments WHERE match_key=? AND created_at>=? ORDER BY id DESC"
                                " LIMIT 1", (match_key, since))
        row = cur.fetchone()
        return json.loads(row[0]) if row else None
