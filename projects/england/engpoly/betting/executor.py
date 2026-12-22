"""下单执行：dry（只出报告）/ paper（记录假设订单）/ live（真实下单）。

live 需要同时满足：命令行 --mode live、环境变量 ENGPOLY_LIVE=1、POLYMARKET_PRIVATE_KEY（以及可选的
POLYMARKET_WALLET_ADDRESS），并通过 Polymarket 地区自检。下单用官方 SDK `polymarket-client`（同步 SecureClient）：
    SecureClient.create(private_key=…, wallet=…)
    place_limit_order(asset_id=…, side="BUY", price="0.52", size="10", post_only=True, expiration=…)
        → 回包 ok / order_id / status（live / matched / delayed / unmatched），被拒时 code / message
    get_order(order_id=…) → OpenOrder（original_size、size_matched、status …）
    list_open_orders() → 分页；cancel_orders(order_ids=[…]) → canceled / not_canceled
GTD 订单在 expiration 前 1 分钟失效，expiration 至少要在 3 分钟之后。

状态：paper_open / paper_filled / paper_cancelled / paper_expired；
live_submitting（已写库、等待回包）/ live_open / live_filled / live_cancelled / live_expired /
live_failed（交易所拒绝或确认没挂上）/ live_error（结果未知，等对账）/ skipped_too_late。
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import pandas as pd

from engpoly import ENGINE_VERSION
from engpoly.betting.paper import FILLED, PARTIAL, PENDING, UNFILLED, TradeFill, paper_fill_status, trade_fill_status
from engpoly.data.polymarket import Book, geoblock
from engpoly.storage import DB, utcnow_iso

log = logging.getLogger(__name__)

HistoryFn = Callable[[str, int, int], pd.DataFrame]
TradesFn = Callable[[str, int, int], pd.DataFrame]     # (condition_id, 起点秒, 终点秒) → time / token_id / price / size


@dataclass
class OrderPlan:
    match_key: str
    kickoff_utc: pd.Timestamp
    market_id: str
    condition_id: str
    token_id: str
    market_type: str
    label: str
    price: float
    size: float              # 股数
    p_model: float
    edge: float
    post_only: bool = True
    league: str = ""
    fee_per_share: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)
    p_book: float | None = None      # 下单时的 Pinnacle 参考概率（只记录，不参与定价时也记）
    pricing: str = ""                # model / market / blend

    @property
    def order_kind(self) -> str:
        return "maker" if self.post_only else "taker"

    @property
    def stake_usd(self) -> float:
        return round((self.price + self.fee_per_share) * self.size, 2)


# ---------------------------------------------------------------- SDK 返回值的兼容读取
def _get(obj: Any, *names: str, default: Any = None) -> Any:
    for n in names:
        v = getattr(obj, n, None)
        if v is None and isinstance(obj, dict):
            v = obj.get(n)
        if v is not None:
            return v
    return default


def _f(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def iter_items(pages: Any) -> Iterable[Any]:
    """SDK 分页对象 → 逐条；也接受普通列表。"""
    if pages is None:
        return []
    if hasattr(pages, "iter_items"):
        return pages.iter_items()
    if isinstance(pages, (list, tuple)):
        return list(pages)
    out = []
    for page in pages:
        items = _get(page, "items")
        if items is None:
            out.append(page)
        else:
            out.extend(items)
    return out


def _ts(v: Any) -> pd.Timestamp | None:
    """时间统一成 UTC：接受 datetime、ISO 字符串、秒或毫秒的数字（含数字字符串）。"""
    try:
        if v is None or pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, str) and v.strip().replace(".", "", 1).isdigit():
        v = float(v)
    try:
        if isinstance(v, (int, float)):
            t = pd.Timestamp(float(v), unit="ms" if float(v) > 1e11 else "s")
        else:
            t = pd.Timestamp(v)
    except Exception:
        return None
    if pd.isna(t):
        return None
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def usd_from_balance(v: Any) -> float | None:
    """余额换成美元。接口原始值是 6 位小数的整数（"9000000" = 9 美元）；SDK 可能已换算成美元。

    认不准时宁可算小：整数类型、纯数字字符串，或没有小数部分且 ≥ 100000 的值，都按 6 位小数处理。
    """
    if v is None:
        return None
    if isinstance(v, bool):
        return None
    if isinstance(v, int) or (isinstance(v, str) and v.strip().isdigit()):
        return int(v) / 1e6
    f = _f(v)
    if f is None:
        return None
    if f >= 1e5 and float(f).is_integer():
        return f / 1e6
    return f


class Executor:
    def __init__(self, db: DB, mode: str = "dry", cfg: dict | None = None, client: Any = None,
                 trades_fn: TradesFn | None = None):
        if mode not in ("dry", "paper", "live"):
            raise ValueError("mode 只能是 dry / paper / live")
        self.db = db
        self.mode = mode
        self.cfg = cfg or {}
        self.cancel_before_min = float(self.cfg.get("cancel_before_kickoff_min", 2))
        self.fill_rule = str(self.cfg.get("paper_fill_rule", "through"))
        self.trades_fn = trades_fn          # 规则 trade 用的成交记录函数；各方法也可以单独传入
        self._client = client
        self.last_reconcile_ok = False

    # ------------------------------------------------------------ live client
    def _live_client(self):
        if self._client is not None:
            return self._client
        if os.environ.get("ENGPOLY_LIVE") != "1":
            raise RuntimeError("实盘被锁定：请在 .env 设置 ENGPOLY_LIVE=1 后再用 --mode live")
        pk = os.environ.get("POLYMARKET_PRIVATE_KEY") or os.environ.get("SIGNER_PRIVATE_KEY")
        if not pk:
            raise RuntimeError("缺少 POLYMARKET_PRIVATE_KEY")
        geo = geoblock()
        if geo.get("blocked"):
            raise RuntimeError(f"Polymarket 地区限制：{geo}")
        try:
            from polymarket import SecureClient  # pip install polymarket-client
        except ImportError as exc:
            raise RuntimeError("未安装官方 SDK：pip install polymarket-client") from exc
        kwargs = {"private_key": pk}
        wallet = os.environ.get("POLYMARKET_WALLET_ADDRESS")
        if wallet:
            kwargs["wallet"] = wallet
        self._client = SecureClient.create(**kwargs)
        return self._client

    def wallet_balance(self) -> float | None:
        """钱包里可用的抵押品（pUSD）余额（美元）；SDK 没有对应方法时返回 None（只用配置里的 live_bankroll）。"""
        client = self._live_client()
        for name in ("get_collateral_balance", "get_balance", "get_balance_allowance"):
            fn = getattr(client, name, None)
            if fn is None:
                continue
            try:
                res = fn()
            except Exception as exc:
                log.debug("%s 失败：%s", name, exc)
                continue
            raw = _get(res, "balance", "available") if (isinstance(res, dict) or hasattr(res, "__dict__")) else res
            v = usd_from_balance(raw)
            if v is not None:
                return v
        return None

    # ------------------------------------------------------------ 下单
    def _row(self, plan: OrderPlan) -> dict:
        return {
            "order_ref": uuid.uuid4().hex[:16], "created_utc": utcnow_iso(), "mode": self.mode, "status": "planned",
            "league": plan.league, "match_key": plan.match_key, "kickoff_utc": plan.kickoff_utc.isoformat(),
            "market_id": plan.market_id, "condition_id": plan.condition_id, "token_id": plan.token_id,
            "market_type": plan.market_type, "label": plan.label, "side": "BUY",
            "price": plan.price, "size": plan.size, "stake_usd": plan.stake_usd,
            "p_model": plan.p_model, "edge": plan.edge, "exchange_order_id": None,
            "order_kind": plan.order_kind, "fee_per_share": plan.fee_per_share, "engine_version": ENGINE_VERSION,
            "fill_rule": self.fill_rule if self.mode == "paper" else None, "raw": plan.extra,
            "p_book": plan.p_book, "pricing": plan.pricing,
        }

    def place(self, plan: OrderPlan, book: Book | None = None) -> dict:
        row = self._row(plan)
        if self.mode == "dry":
            return row
        if self.mode == "paper":
            now = utcnow_iso()
            # 与 live 对齐：开球前 4 分钟内不下单（live 的 GTD 至少要 3 分钟后到期、开球前 2 分钟失效）。
            # 只记日志，不落库（以前每次扫描插一行，订单表里堆了 38 行，审核 P24）
            if (plan.kickoff_utc - pd.Timestamp.now(tz="UTC")).total_seconds() < 240:
                row["status"] = "skipped_too_late"
                log.info("开球前 4 分钟内不下新单（纸面）：%s @%.2f", plan.label, plan.price)
                return row
            if plan.order_kind == "taker":
                depth = book.ask_depth_within(plan.price) if book is not None else plan.size
                filled = round(min(plan.size, depth), 2)
                row.update(status="paper_filled" if filled > 0 else "paper_cancelled", filled_size=filled,
                           fill_checked_utc=now, cancelled_utc=None if filled >= plan.size else now)
            else:
                row["status"] = "paper_open"
            self.db.insert_rows("orders", [row])
            return row
        # ---------------- live：先写库再下单，进程中途退出也能对账
        kick_exp = int(plan.kickoff_utc.timestamp() - self.cancel_before_min * 60 + 60)
        now_s = int(time.time())
        if kick_exp < now_s + 180:
            row["status"] = "skipped_too_late"
            self.db.insert_rows("orders", [row])
            return row
        # 吃单：限价 GTD 只留约 3 分钟，没吃到的部分自动失效，不变成长期挂单
        expiration = kick_exp if plan.post_only else min(kick_exp, now_s + 240)
        row["status"] = "live_submitting"
        self.db.insert_rows("orders", [row])
        client = self._live_client()
        fields: dict[str, Any] = {}
        try:
            resp = client.place_limit_order(
                asset_id=plan.token_id, side="BUY", price=f"{plan.price:.4f}".rstrip("0").rstrip("."),
                size=f"{plan.size:.2f}", post_only=plan.post_only, expiration=expiration,
            )
            oid = _get(resp, "order_id", "orderID", "id")
            ok = _get(resp, "ok", default=oid is not None)
            if ok and oid:
                fields = {"status": "live_open", "exchange_order_id": str(oid),
                          "exchange_status": str(_get(resp, "status", default="")),
                          "raw": {"resp": str(resp)[:500]}}
            else:
                fields = {"status": "live_failed", "fill_checked_utc": utcnow_iso(), "filled_size": 0.0,
                          "raw": {"code": str(_get(resp, "code", default="")),
                                  "message": str(_get(resp, "message", default=resp))[:500]}}
                log.error("交易所拒绝 %s：%s", plan.label, fields["raw"])
        except Exception as exc:  # 结果未知：可能已经挂上，留给对账
            log.error("下单结果未知 %s：%s（下次扫描前对账）", plan.label, exc)
            fields = {"status": "live_error", "raw": {"error": str(exc)[:500]}}
        self.db.update("orders", "order_ref", row["order_ref"], **fields)
        row.update(fields)
        return row

    # ------------------------------------------------------------ 纸面成交
    def _paper_end(self, r: pd.Series, now: pd.Timestamp) -> pd.Timestamp:
        """纸面挂单的成交窗口终点：与 live 一样在开球前 cancel_before_min 分钟失效。"""
        ko = _ts(r["kickoff_utc"])
        if ko is None:
            return now
        return min(now, ko - pd.Timedelta(minutes=self.cancel_before_min))

    def _history(self, history_fn: HistoryFn | None, token: str, start: pd.Timestamp, end: pd.Timestamp):
        if history_fn is None:
            return None
        try:
            return history_fn(token, int(start.timestamp()) - 300, int(end.timestamp()) + 600)
        except Exception as exc:
            log.debug("价格历史失败 %s：%s", token, exc)
            return None

    # ------------------------------------------------------------ 纸面成交：按成交记录（规则 trade，v1.2）
    def _rule(self, r: pd.Series) -> str:
        return str(r.get("fill_rule") or self.fill_rule)

    @staticmethod
    def _raw(r: pd.Series) -> dict:
        v = r.get("raw")
        if isinstance(v, dict):
            return v
        try:
            out = json.loads(v) if isinstance(v, str) and v else {}
        except ValueError:
            return {}
        return out if isinstance(out, dict) else {}

    def _trades(self, trades_fn: TradesFn | None, condition_id: str, start: pd.Timestamp, end: pd.Timestamp,
                cache: dict) -> pd.DataFrame | None:
        """同一次调用里同一个市场只取一次（两个代币的成交在一起）。取不到返回 None。"""
        fn = trades_fn or self.trades_fn
        if fn is None or not condition_id:
            return None
        hit = cache.get(condition_id)
        if hit is not None:
            lo, hi, df = hit
            if df is None or (lo <= start and hi >= end):
                return df
        lo = min(start, hit[0]) if hit is not None else start
        hi = max(end, hit[1]) if hit is not None else end
        try:
            df = fn(condition_id, int(lo.timestamp()) - 60, int(hi.timestamp()) + 60)
        except Exception as exc:
            log.warning("成交记录读取失败 %s：%s（纸面成交待定）", str(condition_id)[:12], exc)
            df = None
        cache[condition_id] = (lo, hi, df)
        return df

    def _trade_fill(self, r: pd.Series, created: pd.Timestamp, end: pd.Timestamp, book: Book | None,
                    trades_fn: TradesFn | None, cache: dict, now: pd.Timestamp) -> TradeFill:
        raw = self._raw(r)
        trades = self._trades(trades_fn, str(r.get("condition_id") or ""), created, end, cache)
        return trade_fill_status(float(r["price"]), float(r["size"]), created, end, token_id=str(r["token_id"]),
                                 trades=trades, complement_token=raw.get("complement_token"),
                                 queue_ahead=raw.get("queue_ahead"), best_ask=book.best_ask if book else None,
                                 ask_depth=book.ask_depth_within(float(r["price"])) if book else None, now=now)

    def check_paper_fills(self, rows: pd.DataFrame, books: dict[str, Book] | None = None,
                          history_fn: HistoryFn | None = None, trades_fn: TradesFn | None = None) -> int:
        """开着的纸面挂单：看订单簿和成交记录（规则 trade）或价格历史（through / touch），判定是否已经全部成交。
        部分成交的挂单继续挂着，撤单或过期时按窗口内的成交量定结果。"""
        if rows is None or rows.empty:
            return 0
        now = pd.Timestamp.now(tz="UTC")
        n = 0
        cache: dict = {}
        for _, r in rows[rows["status"] == "paper_open"].iterrows():
            created = _ts(r["created_utc"])
            end = self._paper_end(r, now)
            bk = (books or {}).get(str(r["token_id"])) if now < end + pd.Timedelta(seconds=1) else None
            if self._rule(r) == "trade":
                st = self._trade_fill(r, created, end, bk, trades_fn, cache, now).status
            else:
                hist = self._history(history_fn, str(r["token_id"]), created, end)
                st = paper_fill_status(float(r["price"]), created, end, best_ask=bk.best_ask if bk else None,
                                       hist=hist, rule=self._rule(r), now=now)
            if st == FILLED:
                self.db.update("orders", "order_ref", r["order_ref"], status="paper_filled",
                               filled_size=float(r["size"]), fill_checked_utc=utcnow_iso())
                n += 1
        return n

    def finalize_paper_fills(self, history_fn: HistoryFn | None, trades_fn: TradesFn | None = None) -> int:
        """已撤或已过期、成交量还没确认的纸面挂单：价格历史覆盖撤单时刻（through / touch）或取到成交记录（trade）
        后做最终判定。"""
        df = self.db.query("SELECT * FROM orders WHERE mode='paper' AND status IN ('paper_cancelled','paper_expired') "
                           "AND fill_checked_utc IS NULL")
        now = pd.Timestamp.now(tz="UTC")
        n = 0
        cache: dict = {}
        for _, r in df.iterrows():
            created, end = _ts(r["created_utc"]), _ts(r["cancelled_utc"]) or _ts(r["kickoff_utc"])
            if self._rule(r) == "trade":
                tf = self._trade_fill(r, created, end, None, trades_fn, cache, now)
                if tf.status == PENDING:
                    if end is not None and now > end + pd.Timedelta(hours=24):
                        self.db.update("orders", "order_ref", r["order_ref"], status="paper_unresolved",
                                       fill_checked_utc=utcnow_iso(), settled_utc=utcnow_iso())
                        log.warning("纸面挂单 %s 取不到成交记录，标为未决（不计入绩效）", r["label"])
                        n += 1
                    continue
                if tf.status == FILLED:
                    self.db.update("orders", "order_ref", r["order_ref"], status="paper_filled",
                                   filled_size=float(r["size"]), fill_checked_utc=utcnow_iso())
                else:
                    self.db.update("orders", "order_ref", r["order_ref"], filled_size=float(tf.shares),
                                   fill_checked_utc=utcnow_iso())
                n += 1
                continue
            hist = self._history(history_fn, str(r["token_id"]), created, end)
            if hist is None and end is not None and now > end + pd.Timedelta(hours=24):
                # 价格历史一天都取不到：无法判定成交，标为未决，不计入绩效，也不再占用敞口
                self.db.update("orders", "order_ref", r["order_ref"], status="paper_unresolved",
                               fill_checked_utc=utcnow_iso(), settled_utc=utcnow_iso())
                log.warning("纸面挂单 %s 取不到价格历史，标为未决（不计入绩效）", r["label"])
                n += 1
                continue
            st = paper_fill_status(float(r["price"]), created, end, hist=hist,
                                   rule=str(r.get("fill_rule") or self.fill_rule), now=now)
            if st == FILLED:
                self.db.update("orders", "order_ref", r["order_ref"], status="paper_filled",
                               filled_size=float(r["size"]), fill_checked_utc=utcnow_iso())
            elif st == UNFILLED:
                self.db.update("orders", "order_ref", r["order_ref"], filled_size=0.0, fill_checked_utc=utcnow_iso())
            else:
                continue
            n += 1
        return n

    # ------------------------------------------------------------ 撤单
    def cancel(self, rows: pd.DataFrame, reason: str, *, books: dict[str, Book] | None = None,
               history_fn: HistoryFn | None = None, expired: bool = False, trades_fn: TradesFn | None = None) -> int:
        """撤掉一批挂单。paper：先判是否已成交；live：只把回包确认撤掉的单标为已撤。返回确认处理的数量。
        paper 规则 trade：撤单当场按成交记录定结果（成交 / 部分成交 / 未成交）并写 fill_checked_utc；
        成交记录取不到时才留待定。"""
        if rows is None or rows.empty or self.mode == "dry":
            return 0
        now = pd.Timestamp.now(tz="UTC")
        n = 0
        cache: dict = {}
        paper = rows[(rows["mode"] == "paper") & (rows["status"] == "paper_open")]
        for _, r in paper.iterrows():
            created = _ts(r["created_utc"])
            end = self._paper_end(r, now)
            bk = (books or {}).get(str(r["token_id"])) if now < end + pd.Timedelta(seconds=1) else None
            if self._rule(r) == "trade":
                tf = self._trade_fill(r, created, end, bk, trades_fn, cache, now)
                if tf.status == FILLED:
                    self.db.update("orders", "order_ref", r["order_ref"], status="paper_filled",
                                   filled_size=float(r["size"]), fill_checked_utc=utcnow_iso())
                else:
                    fields = {"status": "paper_expired" if expired else "paper_cancelled",
                              "cancelled_utc": end.strftime("%Y-%m-%dT%H:%M:%SZ")}
                    if tf.status in (PARTIAL, UNFILLED):
                        fields.update(filled_size=float(tf.shares), fill_checked_utc=utcnow_iso())
                    self.db.update("orders", "order_ref", r["order_ref"], **fields)
                    log.info("撤单（纸面）%s @%.2f：%s%s", r["label"], float(r["price"]), reason,
                             f"（部分成交 {tf.shares:g} 股）" if tf.status == PARTIAL else
                             "（成交待定：成交记录取不到）" if tf.status == PENDING else "")
                n += 1
                continue
            hist = self._history(history_fn, str(r["token_id"]), created, end)
            st = paper_fill_status(float(r["price"]), created, end, best_ask=bk.best_ask if bk else None,
                                   hist=hist, rule=str(r.get("fill_rule") or self.fill_rule), now=now)
            if st == FILLED:
                self.db.update("orders", "order_ref", r["order_ref"], status="paper_filled",
                               filled_size=float(r["size"]), fill_checked_utc=utcnow_iso())
            else:
                fields: dict[str, Any] = {"status": "paper_expired" if expired else "paper_cancelled",
                                          "cancelled_utc": end.strftime("%Y-%m-%dT%H:%M:%SZ")}
                if st == UNFILLED:
                    fields.update(filled_size=0.0, fill_checked_utc=utcnow_iso())
                self.db.update("orders", "order_ref", r["order_ref"], **fields)
                log.info("撤单（纸面）%s @%.2f：%s", r["label"], float(r["price"]), reason)
            n += 1
        live = rows[(rows["mode"] == "live") & (rows["status"] == "live_open") & rows["exchange_order_id"].notna()]
        if len(live) and self.mode == "live":
            ids = [str(i) for i in live["exchange_order_id"]]
            try:
                resp = self._live_client().cancel_orders(order_ids=ids)
            except Exception as exc:
                log.error("撤单请求失败（下次重试）：%s", exc)
                return n
            canceled = {str(i) for i in (_get(resp, "canceled", default=()) or ())}
            not_canceled = dict(_get(resp, "not_canceled", default={}) or {})
            for _, r in live.iterrows():
                oid = str(r["exchange_order_id"])
                if oid in canceled:
                    fields = {"status": "live_expired" if expired else "live_cancelled", "cancelled_utc": utcnow_iso()}
                    filled = self.filled_size(oid)
                    if filled is not None:
                        fields.update(filled_size=filled, fill_checked_utc=utcnow_iso())
                    self.db.update("orders", "order_ref", r["order_ref"], **fields)
                    log.info("撤单 %s @%.2f：%s", r["label"], float(r["price"]), reason)
                    n += 1
                else:
                    why = not_canceled.get(oid, "回包里没有这笔订单")
                    log.warning("撤单未确认 %s：%s（下次对账）", r["label"], why)
                    self._refresh_live_order(r)
        return n

    def cancel_due(self, minutes_before: float | None = None, *, books: dict[str, Book] | None = None,
                   history_fn: HistoryFn | None = None, trades_fn: TradesFn | None = None) -> int:
        """撤掉“开球前 N 分钟内”的挂单（标记为过期）。"""
        mb = self.cancel_before_min if minutes_before is None else minutes_before
        df = self.db.query("SELECT * FROM orders WHERE mode=? AND status IN ('live_open','paper_open')", (self.mode,))
        if df.empty:
            return 0
        now = pd.Timestamp.now(tz="UTC")
        ko = pd.to_datetime(df["kickoff_utc"], utc=True)
        due = df[ko - pd.Timedelta(minutes=mb) <= now]
        return self.cancel(due, "开球前撤单", books=books, history_fn=history_fn, expired=True,
                           trades_fn=trades_fn) if len(due) else 0

    def cancel_all_ours(self, history_fn: HistoryFn | None = None, trades_fn: TradesFn | None = None) -> int:
        df = self.db.query("SELECT * FROM orders WHERE mode=? AND status IN ('live_open','paper_open')", (self.mode,))
        return self.cancel(df, "手动全部撤单", history_fn=history_fn, trades_fn=trades_fn)

    def cancel_everything(self) -> dict:
        """急停：撤掉账户里全部挂单（包括手动下的单），然后对账。"""
        resp = self._live_client().cancel_all()
        self.reconcile_live()
        return {"canceled": list(_get(resp, "canceled", default=()) or ()),
                "not_canceled": dict(_get(resp, "not_canceled", default={}) or {})}

    def cancel_unknown(self, ids: list[str]) -> dict:
        if not ids:
            return {"canceled": [], "not_canceled": {}}
        resp = self._live_client().cancel_orders(order_ids=list(ids))
        return {"canceled": list(_get(resp, "canceled", default=()) or ()),
                "not_canceled": dict(_get(resp, "not_canceled", default={}) or {})}

    # ------------------------------------------------------------ live 查询与对账
    def get_order(self, order_id: str) -> Any | None:
        try:
            return self._live_client().get_order(order_id=order_id)
        except Exception as exc:
            log.warning("查询订单失败 %s：%s", order_id, exc)
            return None

    def filled_size(self, order_id: str) -> float | None:
        od = self.get_order(order_id)
        if od is None:
            return None
        return _f(_get(od, "size_matched", "sizeMatched", "filled_size", "matched_size"))

    def _refresh_live_order(self, r: pd.Series) -> None:
        """单笔 live 订单：按交易所状态更新成交量；已不在挂单中的标为成交 / 撤销。"""
        od = self.get_order(str(r["exchange_order_id"]))
        if od is None:
            return
        matched = _f(_get(od, "size_matched", "sizeMatched")) or 0.0
        orig = _f(_get(od, "original_size", "originalSize", "size")) or float(r["size"])
        status = str(_get(od, "status", default="")).upper()
        fields: dict[str, Any] = {"filled_size": matched, "exchange_status": status}
        if matched >= orig - 1e-6:
            fields.update(status="live_filled", fill_checked_utc=utcnow_iso())
        elif status and not any(k in status for k in ("LIVE", "OPEN", "DELAY", "UNMATCHED")):
            fields.update(status="live_expired" if "EXPIR" in status else "live_cancelled",
                          cancelled_utc=r.get("cancelled_utc") or utcnow_iso(), fill_checked_utc=utcnow_iso())
        self.db.update("orders", "order_ref", r["order_ref"], **fields)

    def reconcile_live(self, unknown_age_min: float = 15.0) -> list[dict]:
        """和交易所核对本账户的挂单与持仓。返回“交易所有、数据库里没有”的挂单（可能是手动单）。

        1. 挂单中的单：按交易所的已成交股数更新；已不在挂单列表的，查单确认成交 / 撤销。
        2. 已撤或已过期、成交量还没确认的单：查单补上成交量。
        3. 结果未知的单（live_submitting / live_error）：先按代币、价格、股数、时间认领交易所挂单；
           认领不到时，若同一代币上还有数据库不认识的挂单，说明无法排除，继续按全额计；
           否则用持仓核对：持仓 − 其他已知订单的成交 = 这笔单的成交（≈0 则确认没下成）。
           成交记录里 maker / taker 的字段归属不好判断，所以不用成交记录归属。
        """
        self.last_reconcile_ok = False
        client = self._live_client()
        try:
            exch = list(iter_items(client.list_open_orders()))
        except Exception as exc:
            log.error("读取交易所挂单失败，本次不对账：%s", exc)
            return []
        by_id = {str(_get(o, "id", "order_id")): o for o in exch}
        db_rows = self.db.query("SELECT * FROM orders WHERE mode='live' AND settled_utc IS NULL AND (status IN "
                                "('live_open','live_submitting','live_error') OR (status IN "
                                "('live_cancelled','live_expired') AND fill_checked_utc IS NULL))")
        known_ids = set(self.db.query("SELECT exchange_order_id FROM orders WHERE mode='live' "
                                      "AND exchange_order_id IS NOT NULL")["exchange_order_id"].astype(str))
        now = pd.Timestamp.now(tz="UTC")
        for _, r in db_rows[db_rows["status"] == "live_open"].iterrows():
            oid = str(r["exchange_order_id"])
            if oid in by_id:
                o = by_id[oid]
                matched = _f(_get(o, "size_matched", "sizeMatched")) or 0.0
                fields: dict[str, Any] = {"filled_size": matched}
                if matched >= float(r["size"]) - 1e-6:
                    fields.update(status="live_filled", fill_checked_utc=utcnow_iso())
                self.db.update("orders", "order_ref", r["order_ref"], **fields)
            else:
                self._refresh_live_order(r)
        for _, r in db_rows[db_rows["status"].isin(["live_cancelled", "live_expired"])].iterrows():
            if pd.notna(r["exchange_order_id"]):
                filled = self.filled_size(str(r["exchange_order_id"]))
                if filled is not None:
                    self.db.update("orders", "order_ref", r["order_ref"], filled_size=filled,
                                   fill_checked_utc=utcnow_iso())
        claimed: set[str] = set()
        for _, r in db_rows[db_rows["status"].isin(["live_submitting", "live_error"])].iterrows():
            created = _ts(r["created_utc"])
            tok = str(r["token_id"])
            hit = None
            for oid, o in by_id.items():
                if oid in known_ids or oid in claimed:
                    continue
                if str(_get(o, "asset_id", "token_id", default="")) != tok:
                    continue
                side = str(_get(o, "side", default="BUY")).upper()
                px = _f(_get(o, "price"))
                sz = _f(_get(o, "original_size", "size"))
                ct = _ts(_get(o, "created_at", "createdAt"))
                same = (side == "BUY" and px is not None and abs(px - float(r["price"])) < 1e-6 and sz is not None
                        and abs(sz - float(r["size"])) <= max(0.01, 0.005 * float(r["size"])))
                if same and (ct is None or created is None or abs((ct - created).total_seconds()) < 30 * 60):
                    hit = (oid, o)
                    break
            if hit:
                oid, o = hit
                claimed.add(oid)
                self.db.update("orders", "order_ref", r["order_ref"], status="live_open", exchange_order_id=oid,
                               filled_size=_f(_get(o, "size_matched", "sizeMatched")) or 0.0)
                log.warning("对账：认领交易所挂单 %s → %s", oid, r["label"])
                continue
            if created is not None and (now - created).total_seconds() < unknown_age_min * 60:
                continue  # 太新，交易所可能还没显示
            others_open = [oid for oid, o in by_id.items() if oid not in known_ids and oid not in claimed
                           and str(_get(o, "asset_id", "token_id", default="")) == tok]
            if others_open:
                log.warning("对账：%s 结果未知，同一代币上有不认识的挂单 %s，无法排除，继续按全额计入敞口",
                            r["label"], others_open[:3])
                continue
            pos = self._position_size(client, str(r["condition_id"]), tok)
            if pos is None:
                continue  # 查不到持仓：继续按全额计入敞口
            others = self.db.query("SELECT COALESCE(SUM(filled_size), 0) AS s FROM orders WHERE mode='live' "
                                   "AND token_id=? AND order_ref<>? AND status<>'live_failed'",
                                   (tok, r["order_ref"]))
            excess = pos - float(others["s"].iloc[0] or 0.0)
            if excess <= max(0.01, 0.001 * float(r["size"])):
                self.db.update("orders", "order_ref", r["order_ref"], status="live_failed", filled_size=0.0,
                               fill_checked_utc=utcnow_iso())
                log.warning("对账：%s 交易所里没有挂单、持仓也没有多出来，确认未下单", r["label"])
            else:
                self.db.update("orders", "order_ref", r["order_ref"], status="live_filled",
                               filled_size=min(excess, float(r["size"])), fill_checked_utc=utcnow_iso())
                log.warning("对账：%s 没有挂单，但持仓比已知成交多 %.2f 股，按这笔单已成交记账", r["label"], excess)
        unknown = []
        for oid, o in by_id.items():
            if oid not in known_ids and oid not in claimed:
                unknown.append({"id": oid, "asset_id": str(_get(o, "asset_id", default="")),
                                "price": _f(_get(o, "price")), "size": _f(_get(o, "original_size", "size")),
                                "created_at": str(_get(o, "created_at", default=""))})
        if unknown:
            log.warning("交易所里有 %d 笔数据库没有的挂单（可能是手动单）；需要时用 engpoly cancel --mode live --unknown 撤掉",
                        len(unknown))
        self.last_reconcile_ok = True
        return unknown

    def list_positions(self, client: Any, condition_id: str | None = None) -> list[tuple[str, float]] | None:
        """本账户持仓 [(代币, 股数)]。先用 SDK，字段解析不出来或接口不可用时改用公开 Data API /v2/positions
        （需要 POLYMARKET_WALLET_ADDRESS）。都不行返回 None——绝不把“解析失败”当成“没有持仓”。
        v1 的 /positions 已下线（HTTP 410）；v2 返回 {"data": [...], "pagination": {...}}，
        每条的股数在 current_size，只能按 next_cursor 翻页（2026-12-14 实测，审核 P21）。"""
        items = None
        fn = getattr(client, "list_positions", None)
        if fn is not None:
            try:
                if condition_id:
                    try:
                        pages = fn(market=[condition_id])
                    except TypeError:
                        pages = fn(market=condition_id)
                else:
                    pages = fn()
                items = _parse_positions(list(iter_items(pages)))
            except Exception as exc:
                log.warning("SDK 查询持仓失败：%s", exc)
        if items is None:
            wallet = os.environ.get("POLYMARKET_WALLET_ADDRESS")
            if wallet:
                try:
                    items = _parse_positions(_data_api_positions(wallet, condition_id))
                except Exception as exc:
                    log.warning("Data API 查询持仓失败：%s", exc)
        return items

    def _position_size(self, client: Any, condition_id: str, token_id: str) -> float | None:
        """本账户在该代币上的持仓股数；查不到或解析不出时返回 None。

        不带过滤条件查全部持仓、在本地按代币筛选：和 live-check 实测的调用方式一致，
        避免过滤参数含义不同时返回空列表、被当成 0 股。
        """
        items = self.list_positions(client)
        if items is None:
            return None
        return float(sum(sz for tok, sz in items if tok == str(token_id)))


def _data_api_positions(wallet: str, condition_id: str | None = None, max_pages: int = 20) -> list[Any]:
    """公开 Data API v2 的持仓：按 next_cursor 翻页，返回全部条目（不过滤）。"""
    from engpoly.data.polymarket import DATA_API
    from engpoly.utils.http import get_json

    out: list[Any] = []
    cursor = None
    for _ in range(max_pages):
        params: dict[str, Any] = {"user": wallet, "sizeThreshold": 0}
        if condition_id:
            params["market"] = condition_id
        if cursor:
            params["cursor"] = cursor
        body = get_json(f"{DATA_API}/v2/positions", params=params)
        if isinstance(body, list):          # 兼容：直接返回列表
            return out + body
        if not isinstance(body, dict) or not isinstance(body.get("data"), list):
            raise ValueError(f"持仓接口返回格式无法识别：{str(body)[:120]}")
        out += body["data"]
        pag = body.get("pagination") or {}
        cursor = pag.get("next_cursor")
        if not pag.get("has_more") or not cursor:
            return out
    raise RuntimeError(f"持仓翻了 {max_pages} 页还没完")


def _parse_positions(raw: list[Any]) -> list[tuple[str, float]] | None:
    """持仓条目 → [(代币, 股数)]；任何一条解析不出代币或股数就返回 None。
    股数字段：v2 Data API 是 current_size（total_size 不是当前持仓）；SDK 可能是 size / shares / balance。"""
    out = []
    for item in raw:
        tok = _get(item, "asset_id", "asset", "token_id", "position_id", "tokenId", "assetId")
        size = _f(_get(item, "current_size", "currentSize", "size", "shares", "balance", "amount"))
        if tok is None or size is None:
            log.warning("持仓条目解析不出代币或股数：%s", str(item)[:200])
            return None
        out.append((str(tok), size))
    return out
