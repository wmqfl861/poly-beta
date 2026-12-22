"""把预测与下注建议写成 Markdown 报告和 CSV，同时打印精简版到终端。"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import json

import pandas as pd

from .teams import zh as zh_team_name


def zh_label(outcome, home: str, away: str, fallback: str = "") -> str:
    """盘口名称用中文队名显示（数据库里的 label 仍是英文规范名）。"""
    from .model.markets import Outcome
    try:
        o = Outcome.from_dict(json.loads(outcome) if isinstance(outcome, str) else outcome)
        return o.label(zh_team_name(home), zh_team_name(away))
    except (TypeError, ValueError, KeyError):
        return fallback


def zh_match(home: str, away: str) -> str:
    return f"{zh_team_name(home)} vs {zh_team_name(away)}"


def _local(iso: str, tz: str) -> str:
    try:
        return pd.Timestamp(iso).tz_convert(ZoneInfo(tz)).strftime("%m-%d %H:%M")
    except (ValueError, TypeError):
        return str(iso)[:16]


def md_table(df: pd.DataFrame) -> str:
    """不依赖 tabulate 的简单 Markdown 表格。"""
    cols = [str(c) for c in df.columns]
    esc = lambda v: str(v).replace("|", "/").replace("\n", " ")
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(esc(v) for v in row) + " |")
    return "\n".join(lines)


def _pct(x) -> str:
    return "" if x is None else f"{100 * x:.1f}%"


def _pin_gap(q: float, q_pin, flags: str = "") -> str:
    """模型概率 − Pinnacle 概率（只作参照）；超过阈值的标“差距过大”。"""
    if q_pin is None:
        return "—"
    return f"{(q - q_pin) * 100:+.1f}点" + ("·差距过大" if "pin_gap" in (flags or "") else "")


def predictions_table(preds: list[dict], tz: str) -> pd.DataFrame:
    rows = []
    for p in preds:
        t = p["table"]
        miss = sorted(p["home_missing"] + p["away_missing"], key=lambda e: -e["p_out"] * e.get("att_imp", 0))
        rows.append({
            "开球(北京时间)": _local(p["kickoff"], tz), "联赛": {"SP1": "西甲", "SP2": "西乙"}.get(p["div"], p["div"]),
            "主队": zh_team_name(p["home"]), "客队": zh_team_name(p["away"]),
            "λ主(基础→调整)": f"{p['lh_base']:.2f}→{p['lh']:.2f}", "λ客(基础→调整)": f"{p['la_base']:.2f}→{p['la']:.2f}",
            "主胜": _pct(t["home"]), "平": _pct(t["draw"]), "客胜": _pct(t["away"]),
            "大2.5": _pct(t["over_2.5"]), "双进": _pct(t["btts"]),
            "主队大1.5": _pct(t["home_over_1.5"]), "客队大1.5": _pct(t["away_over_1.5"]),
            "主让1.5": _pct(t["home_spread_-1.5"]),
            "缺阵(概率·来源)": "; ".join(
                f"{e['player']}({e['p_out']:.0%}·{e['source']}" + (f"·已计入{e['priced_in']:.0%}" if e.get("priced_in") else "") + ")"
                for e in miss[:4]) + ("；早已缺席（市场已计入）：" + "、".join(e["player"] for e in
                                      (p.get("home_priced_in") or []) + (p.get("away_priced_in") or []))
                                     if (p.get("home_priced_in") or p.get("away_priced_in")) else ""),
            "首发已出": "是" if p.get("lineup_confirmed") else "",
        })
    return pd.DataFrame(rows)


def candidates_table(cands, tz: str) -> pd.DataFrame:
    rows = []
    for c in cands:
        rows.append({
            "开球(北京时间)": _local(c.kickoff, tz), "比赛": zh_match(c.home, c.away),
            "盘口": zh_label(c.outcome, c.home, c.away, c.label),
            "方式": "挂单" if c.maker else "吃单", "模型概率": _pct(c.q),
            "Pinnacle 推算（参照）": _pct(c.q_pin) if c.q_pin is not None else "—",
            "模型比Pin": _pin_gap(c.q, c.q_pin, c.flags),
            "价格": f"{c.price:.3f}", "含费成本": f"{c.eff_price:.3f}", "EV": _pct(c.ev),
            "金额USDC": f"{c.stake:.2f}", "股数": f"{c.shares:.1f}",
            "备注": (c.notes + ("（同场复核没通过、方向相同：只标记）" if "sibling_review_failed" in (c.flags or "") else "")).strip(),
        })
    return pd.DataFrame(rows)


def reviews_table(reviews: list[dict], tz: str) -> pd.DataFrame:
    from .betting.review import STEP_ZH
    rows = []
    for r in reviews:
        c = r["cand"]
        reasons = [m for ck in r["checks"] for m in ck.reasons]
        rows.append({
            "开球(北京时间)": _local(c.kickoff, tz), "比赛": zh_match(c.home, c.away),
            "盘口": zh_label(c.outcome, c.home, c.away, c.label),
            "模型": _pct(c.q), "市场": _pct(c.mid) if c.mid is not None else "—", "差距": f"{c.gap * 100:.0f}点",
            "Pinnacle 推算（参照）": _pct(r["q_pin"]) if r.get("q_pin") is not None else "—",
            "模型比Pin": _pin_gap(c.q, r.get("q_pin"), c.flags),
            "结论": STEP_ZH.get(r["status"], r["status"]) + ("" if r["status"] == "passed" else "有问题"),
            "原因": reasons[0] if reasons else "四步都没发现问题，记为大分歧模拟单",
        })
    return pd.DataFrame(rows)


def review_details(reviews: list[dict]) -> list[str]:
    from .betting.review import STEP_ZH
    lines = []
    for r in reviews:
        c = r["cand"]
        mid = f"{c.mid:.0%}" if c.mid is not None else "—"
        lines.append(f"### {zh_match(c.home, c.away)} · {zh_label(c.outcome, c.home, c.away, c.label)}（模型 {c.q:.0%}，市场 {mid}）")
        for ck in r["checks"]:
            mark = "通过" if ck.ok else "有问题"
            lines.append(f"- **{STEP_ZH[ck.step]}：{mark}**" + ("；" + "；".join(ck.reasons) if ck.reasons else ""))
            for n in ck.notes:
                lines.append(f"    - {n}")
        lines.append("")
    return lines


def _order_line(x: dict, tz: str) -> str:
    """“#编号 北京时间开球 主队 vs 客队 盘口：状态”（P3-6）。"""
    if x.get("home") and x.get("away"):
        label = zh_label(x.get("outcome"), x["home"], x["away"], x.get("label", ""))
        if x.get("label", "").endswith("（大分歧）"):
            label += "（大分歧）"
        return f"- #{x.get('id', '?')} {_local(x.get('kickoff', ''), tz)} {zh_match(x['home'], x['away'])} {label}：{x.get('status', '')}"
    return f"- #{x.get('id', '?')} {x.get('match', '')} {x.get('label', '')}：{x.get('status', '')}"


def health_lines(meta: dict | None) -> list[str]:
    """报告开头“本次运行的数据情况”（P1-2 / P1-6 / P3-6）。"""
    if not meta:
        return []
    lines = ["## 本次运行的数据情况", ""]
    last = meta.get("data_last") or {}
    if last:
        n = meta.get("espn_backfill", 0)
        by = meta.get("espn_backfill_by_div") or {}
        when = "，".join(f"{'西甲' if d == 'SP1' else '西乙' if d == 'SP2' else d} {pd.Timestamp(v):%m 月 %d 日}"
                        for d, v in sorted(last.items()))
        div_zh = {"SP1": "西甲", "SP2": "西乙"}
        lines.append(f"- 模型数据截至：{when}；其中 ESPN 补了 {n} 场 football-data 还没有的比赛"
                     + (f"（{'、'.join(f'{div_zh.get(k, k)} {v} 场' for k, v in by.items())}）" if by else ""))
    if meta.get("strategy"):
        lines.append(f"- 下注规则版本：{meta['strategy']}")
    for h in meta.get("health") or []:
        lines.append(f"- ！{h}")
    mism = meta.get("settle_mismatch") or []
    if mism:
        def one(m):
            kind = "注单" if m["table"] == "bets" else "大分歧记录"
            lab = zh_label(m.get("outcome"), m["home"], m["away"], m.get("label", ""))
            why = "（已确认：映射错误）" if m.get("invalid_reason") else ""
            return f"{kind} #{m['id']} {zh_match(m['home'], m['away'])} {lab}{why}"
        lines.append(f"- **【结算不一致】{len(mism)} 条记录和 Polymarket 的结算价对不上（perf / review-stats 里单独列出、不计入统计）：**"
                     + "；".join(one(m) for m in mism[:8]))
    if len(lines) == 2:
        lines.append("- 各数据源正常")
    return lines + [""]


def write_report(preds: list[dict], scan: dict | None, out_dir: str, tz: str, title: str = "预测与下注建议",
                 meta: dict | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    pt = predictions_table(preds, tz)
    tz_zh = "北京时间" if tz in ("Asia/Shanghai", "Asia/Chongqing", "PRC") else tz
    lines = [f"# {title}", "", f"生成时间：{datetime.now(ZoneInfo(tz)):%Y-%m-%d %H:%M}（{tz_zh}；表里的开球时间也是{tz_zh}）", ""]
    lines += health_lines(meta)
    lines += ["## 比赛预测", "", md_table(pt) if not pt.empty else "（没有比赛）", ""]
    pt.to_csv(out / f"predictions_{stamp}.csv", index=False, encoding="utf-8-sig")
    if scan is not None:
        ct = candidates_table(scan["candidates"], tz)
        lines += [f"## 下注建议（资金 {scan['bankroll']:.2f} USDC，匹配到 {scan['n_games']} 场 Polymarket 比赛）", ""]
        lines += ["下注只看自己的模型和 Polymarket 价格。“Pinnacle 推算（参照）”一栏只作参照，不参与判断："
                  "胜平负、大小 2.5 是 Pinnacle 的去水报价，双方进球、单队进球、让球是用它的胜平负和大小 2.5 反推的"
                  "（套用和模型同一个双方进球形状校正）。“模型比Pin”是模型概率减这个参照概率，"
                  "标“差距过大”的赛后单独统计（`python main.py perf`）。", ""]
        lines += [md_table(ct) if not ct.empty else "没有达到门槛的下注。", ""]
        ct.to_csv(out / f"candidates_{stamp}.csv", index=False, encoding="utf-8-sig")
        if scan.get("reviews"):
            rt = reviews_table(scan["reviews"], tz)
            lines += [f"## 大分歧复核（模型比市场高出 10 个百分点以上，共 {len(rt)} 条）", "",
                      "依次检查抓取/映射、新闻、流动性、模型；四步都没问题的记为带标记的模拟单（固定小额），"
                      "所有条目都会在赛后结算“按模型下注”和“反着下注”的收益（`python main.py review-stats`）。", "",
                      md_table(rt), ""] + review_details(scan["reviews"])
            rt.to_csv(out / f"reviews_{stamp}.csv", index=False, encoding="utf-8-sig")
        if scan.get("dropped"):
            lines += ["## 被放弃的候选（过了价值门槛，但在仓位 / 限额这一步没记）", ""]
            for d in scan["dropped"]:
                mk = str(d.get("match", ""))
                parts = mk.split("|")
                m = zh_match(parts[1], parts[2]) if len(parts) == 3 else mk
                lines.append(f"- {m} {d.get('label', '')}：{d.get('reason', '')}")
            lines.append("")
        if scan["placed"]:
            lines += ["## 已记录的订单", ""] + [_order_line(x, tz) for x in scan["placed"]] + [""]
        if scan.get("failed"):
            lines += ["## ！没记上的单（写库失败）", ""] + [
                f"- {zh_match(x['home'], x['away']) if x.get('home') else x.get('match', '')} {x.get('label', '')}：{x.get('error', '')}"
                for x in scan["failed"]] + [""]
        reasons = Counter(r["reason"] for r in scan["skipped"])
        if reasons:
            lines += ["## 未能映射的盘口（原因统计）", ""] + [f"- {k}：{v}" for k, v in reasons.most_common()] + [""]
        if scan["unmatched"]:
            lines += ["## Polymarket 上未匹配到预测的比赛", ""] + [
                f"- {u['title']}（{zh_team_name(u['home']) if u.get('home') else '?'} / "
                f"{zh_team_name(u['away']) if u.get('away') else '?'}，{_local(u['kickoff'], tz) if u.get('kickoff') not in (None, 'None') else '?'}）"
                for u in scan["unmatched"]] + [""]
    path = out / f"report_{stamp}.md"
    from .util.io import atomic_write_text
    atomic_write_text(path, "\n".join(lines))
    return path
