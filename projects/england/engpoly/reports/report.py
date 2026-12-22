"""扫描报告：每场比赛每个代币的模型概率、庄家隐含概率、Polymarket 买卖价、成本、边际、建议仓位。"""
from __future__ import annotations

import html
from pathlib import Path

import pandas as pd

from engpoly.betting.executor import OrderPlan
from engpoly.betting.planner import Candidate
from engpoly.data.polymarket import PolyGame
from engpoly.model.pipeline import MatchForecast

FAMILY_CN = {"moneyline": "胜平负", "spreads": "让球", "totals": "全场大小球", "team_totals": "单队大小球",
             "both_teams_to_score": "双进"}


def _snapshot_age_min(fc: MatchForecast) -> float | None:
    """庄家快照已经多旧（分钟）：“与 Pinnacle 差”要和它一起看（A9）。"""
    mk = getattr(getattr(fc, "inputs", None), "market", None) or {}
    snap = mk.get("snapshot_utc")
    if not snap:
        return None
    t = pd.Timestamp(snap)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return round((pd.Timestamp.now(tz="UTC") - t).total_seconds() / 60, 0)


def rows_for_game(league: str, game: PolyGame, fc: MatchForecast, cands: list[Candidate],
                  plans: list[OrderPlan], tz: str) -> list[dict]:
    planned = {p.token_id: p for p in plans}
    ko = game.kickoff_utc.tz_convert(tz).strftime("%m-%d %H:%M") if game.kickoff_utc is not None else ""
    age = _snapshot_age_min(fc)
    rows = []
    for c in cands:
        p = planned.get(c.outcome.token_id)
        rows.append({
            "联赛": league, "开球": ko, "比赛": f"{fc.inputs.home} vs {fc.inputs.away}",
            "盘口": FAMILY_CN.get(c.family, c.family), "选项": c.outcome.selection.label or c.outcome.label,
            "模型概率": round(c.p, 4), "庄家隐含": None if c.p_book is None else round(c.p_book, 4),
            "与Pinnacle差": None if c.p_book is None else round(c.p - c.p_book, 4),
            "Pinnacle快照分钟前": None if c.p_book is None else age,
            "买一": c.q.best_bid, "卖一": c.q.best_ask,
            "方式": {"maker": "挂单", "taker": "吃单", "none": ""}[c.order_kind],
            "成本": None if c.cost is None else round(c.cost, 4),
            "边际": None if c.edge is None else round(c.edge, 4),
            "期望收益": None if c.ev is None else round(c.ev, 4),
            "门槛": round(c.required, 4),
            "校准概率": None if getattr(c, "p_cal", None) is None else round(c.p_cal, 4),   # 只作参考，不参与下单
            "下单金额": p.stake_usd if p else 0.0, "股数": p.size if p else 0.0, "备注": c.note,
            "token_id": c.outcome.token_id,
        })
    return rows


def match_header(fc: MatchForecast) -> str:
    i = fc.inputs
    lb, lm, lf = fc.lam_base, fc.lam_model, fc.lam_final
    mk = f"庄家隐含 λ {fc.lam_market[0]:.2f}/{fc.lam_market[1]:.2f}，" if fc.lam_market else "无庄家数据，"
    s = (f"{i.home} vs {i.away}：基础 λ {lb[0]:.2f}/{lb[1]:.2f} → 调整后 {lm[0]:.2f}/{lm[1]:.2f}，{mk}"
         f"最终 {lf[0]:.2f}/{lf[1]:.2f}，ρ={fc.rho:.3f}，红牌概率 {fc.p_red[0]:.1%}/{fc.p_red[1]:.1%}")
    if fc.uncertain:
        s += "，有不确定标记"
    return s


def _md_table(df: pd.DataFrame) -> str:
    """不依赖 tabulate 的简单 Markdown 表格。"""
    if df.empty:
        return ""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        cells = ["" if (v is None or (isinstance(v, float) and pd.isna(v))) else str(v) for v in r.tolist()]
        lines.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
    return "\n".join(lines)


def write_report(rows: list[dict], headers: list[str], details: list[str], out_dir: Path, stamp: str) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    paths = {"csv": out_dir / f"scan_{stamp}.csv", "md": out_dir / f"scan_{stamp}.md", "html": out_dir / f"scan_{stamp}.html"}
    df.to_csv(paths["csv"], index=False, encoding="utf-8-sig")
    show = df.drop(columns=["token_id"], errors="ignore")
    act = show[show["下单金额"] > 0] if not show.empty else show
    md = [f"# 扫描报告 {stamp}", "", "## 计划下单", ""]
    md.append(_md_table(act) if len(act) else "（没有满足门槛的盘口）")
    if "与Pinnacle差" in show and len(show):
        gap = pd.to_numeric(show["与Pinnacle差"], errors="coerce").abs()
        big = show.assign(_g=gap)[gap >= 0.05].sort_values("_g", ascending=False).drop(columns="_g")
    else:
        big = show.iloc[0:0]
    md += ["", "## 与 Pinnacle 差距大的盘口（≥ 5 个点，⚠⚠ 为 ≥ 10 个点）", ""]
    md.append(_md_table(big) if len(big) else "（没有）")
    md += ["", "## 比赛与调整", ""] + [f"- {h}" for h in headers] + [""] + [f"  - {d}" for d in details]
    md += ["", "## 全部盘口", "", _md_table(show) if len(show) else "（无）"]
    paths["md"].write_text("\n".join(md), encoding="utf-8")
    style = ("body{font-family:-apple-system,'PingFang SC','Microsoft YaHei',sans-serif;margin:24px;color:#222}"
             "table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ddd;padding:4px 8px;text-align:right}"
             "th{background:#f4f4f4}td:nth-child(-n+5){text-align:left}.act{background:#eef7ee}")
    body = [f"<h1>扫描报告 {html.escape(stamp)}</h1>", "<h2>计划下单</h2>",
            act.to_html(index=False, classes="act", na_rep="") if len(act) else "<p>没有满足门槛的盘口</p>",
            "<h2>与 Pinnacle 差距大的盘口（≥ 5 个点）</h2>",
            big.to_html(index=False, na_rep="") if len(big) else "<p>没有</p>",
            "<h2>比赛与调整</h2><ul>" + "".join(f"<li>{html.escape(h)}</li>" for h in headers) + "</ul>",
            "<ul>" + "".join(f"<li>{html.escape(d)}</li>" for d in details) + "</ul>",
            "<h2>全部盘口</h2>", show.to_html(index=False, na_rep="") if len(show) else ""]
    paths["html"].write_text(f"<!doctype html><meta charset='utf-8'><title>扫描报告 {stamp}</title>"
                             f"<style>{style}</style>{''.join(body)}", encoding="utf-8")
    return paths


def prune_scan_reports(report_dir: Path, days: float = 7.0, *, now: float | None = None,
                       dry_run: bool = False) -> dict:
    """删掉 days 天前的扫描报告（scan_*.html、scan_*.md，按文件修改时间）；CSV 和其他文件都保留（A8）。"""
    import time

    now = time.time() if now is None else now
    cutoff = now - float(days) * 86400
    out = {"deleted": 0, "bytes": 0, "kept_csv": 0, "dry_run": bool(dry_run)}
    report_dir = Path(report_dir)
    if not report_dir.exists():
        return out
    for p in sorted(report_dir.glob("scan_*")):
        if not p.is_file():
            continue
        if p.suffix == ".csv":
            out["kept_csv"] += 1
            continue
        if p.suffix not in (".html", ".md") or p.stat().st_mtime >= cutoff:
            continue
        out["bytes"] += p.stat().st_size
        out["deleted"] += 1
        if not dry_run:
            p.unlink()
    return out
