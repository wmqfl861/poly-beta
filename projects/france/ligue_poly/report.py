"""生成中文 HTML 报告：信号汇总 + 每场比赛的概率、调整明细、Polymarket 报价与新闻证据。"""
from __future__ import annotations

import html
import math
from datetime import datetime, timezone

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None

CSS = """
body{font-family:-apple-system,'PingFang SC','Microsoft YaHei',sans-serif;margin:24px;color:#1d1d1f;background:#fafafa}
h1{font-size:22px;margin:0 0 4px} h2{font-size:18px;margin:28px 0 8px} h3{font-size:15px;margin:16px 0 6px}
.meta{color:#666;font-size:13px;margin-bottom:16px}
table{border-collapse:collapse;width:100%;background:#fff;font-size:13px;margin:6px 0 12px}
th,td{border-bottom:1px solid #e5e5e5;padding:6px 8px;text-align:right;white-space:nowrap}
th{background:#f2f2f2;font-weight:600} td.l,th.l{text-align:left;white-space:normal}
.card{background:#fff;border:1px solid #e2e2e2;border-radius:8px;padding:12px 16px;margin:14px 0}
.ok{color:#0a7a32;font-weight:600} .no{color:#999} .warn{color:#b35c00}
.chain{font-size:13px;color:#333} .small{font-size:12px;color:#666}
.ai{font-size:13px;color:#333;background:#f6f7fb;border-left:3px solid #4a6cf7;padding:6px 10px;margin:6px 0}
.pill{display:inline-block;padding:1px 8px;border-radius:10px;background:#eef3ff;color:#2a4cb3;font-size:12px;margin-right:4px}
.flag{color:#b3261e;font-weight:600} tr.flagrow td{background:#fff4f2}
.ref{font-size:13px;color:#333;background:#fbf8f1;border-left:3px solid #c9a227;padding:6px 10px;margin:6px 0}
.ref.hot{background:#fff4f2;border-left-color:#b3261e}
"""


def _pp(x) -> str:
    """概率差，单位：百分点。"""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{100 * x:+.1f}"


UNREF = "未对照"  # 没有博彩参考价：flag 恒为否，不代表模型与市场没有分歧


def _ref_cell(c) -> str:
    """信号表里"博彩参考"一格：没有参考价时写"未对照"而不是"-"（免得被读成"没有分歧"）。"""
    if c.p_ref is None and getattr(c, "ref_status", "missing") != "ok":
        return f"<span class='warn'>{UNREF}</span>"
    return _p(c.p_ref)


def _reference_banner(ref: dict | None) -> str:
    """报告顶部：博彩参考缺失、过期或部分比赛没有参考时的提示。"""
    if not ref:
        return ""
    st, age, err = ref.get("status"), ref.get("snapshot_age_min"), ref.get("error")
    why = f"（{_e(err)}）" if err else ""
    if st in ("missing", "disabled"):
        return (f"<div class='ref hot'><b>⚠ 本次没有博彩参考</b>{why}：所有份额都是「{UNREF}」，"
                "flag 恒为否，不代表模型与市场没有分歧。</div>")
    if st == "stale":
        when = f"约 {age:.0f} 分钟前的缓存" if age is not None else "旧缓存"
        return (f"<div class='ref hot'><b>⚠ 博彩参考已过期</b>：来自{when}{why}，"
                "分歧对照与标注可能过时。</div>")
    n = int(ref.get("matches_missing") or 0)
    if n:
        return f"<div class='ref hot'><b>⚠ {n} 场比赛没有博彩参考</b>（{UNREF}，这些场次的 flag 恒为否）。</div>"
    if st == "cache" and age is not None:
        return f"<div class='small'>博彩参考来自 {age:.0f} 分钟前的缓存（未超过缓存时限）。</div>"
    return ""


def _ref_line(pred) -> str:
    """模型 vs 博彩参考（不参与计算）的一行摘要；差距过大的项目标红。"""
    ref = (pred.details or {}).get("reference")
    if not ref:
        return (f"<div class='ref'><b>博彩参考：{UNREF}</b>（本场没有取得参考价，"
                "flag 恒为否，不代表没有分歧）</div>")
    parts = []
    for it in ref.get("items") or []:
        txt = f"{_e(it['market'])} 模型 {_p(it['model'])} / 参考 {_p(it['ref'])}（{_pp(it['diff'])}）"
        parts.append(f"<span class='flag'>⚠ {txt}</span>" if it.get("flag") else txt)
    g = ref.get("goals") or {}
    gtxt = f"预期总进球 模型 {g.get('model', 0):.2f} / 参考 {g.get('ref', 0):.2f}（{g.get('diff', 0):+.2f}）"
    parts.append(f"<span class='flag'>⚠ {gtxt}</span>" if g.get("flag") else gtxt)
    head = (f"<b>{'⚠ 与博彩参考差距过大' if ref.get('flag') else '博彩参考'}</b>"
            f"（{_e(ref.get('source') or 'Pinnacle')}，去水后；只作对照，不参与计算；"
            f"标注门槛：概率差 ≥ {100 * ref.get('flag_pts', 0.08):.0f} 个百分点或总进球差 ≥ {ref.get('flag_goals', 0.4):g}）：")
    return f"<div class='ref{' hot' if ref.get('flag') else ''}'>{head}" + "；".join(parts) + "</div>"


def _policy_banner(rp: dict | None) -> str:
    """策略开关：flag_policy 生效时（博彩参考影响了下注决策，硬约束 1）必须在顶部写明；白名单 / max_edge 一行说明。"""
    if not rp:
        return ""
    out = []
    if rp.get("bookmaker_influenced"):
        out.append(f"<div class='ref hot'><b>⚠ 本次信号受博彩参考影响</b>：risk.flag_policy = {_e(rp.get('flag_policy'))}"
                   "（与博彩参考差距过大的份额被跳过或半注）。默认 none = 博彩赔率只作参考、不影响下注。</div>")
    bits = []
    if rp.get("markets_allow") is not None:
        bits.append("只推荐盘口：" + ("、".join(_e(x) for x in rp["markets_allow"]) or "（空）"))
    if rp.get("max_edge") is not None:
        bits.append(f"优势超过 {100 * float(rp['max_edge']):.0f} 个百分点不下")
    if bits:
        out.append("<div class='small'>策略开关：" + "；".join(bits) + f"。其余通过筛选的份额记为影子（{rp.get('shadow', 0)} 笔，"
                   "见下方「影子记录」），账本里与推荐组对照。</div>")
    return "".join(out)


def _freshness_banner(f: dict | None) -> str:
    """数据新鲜度：有越界项时列在顶部（历史缺一轮、修正层过期、身价数据停更、无身价先验的球队……）。"""
    if not f:
        return ""
    alerts = f.get("alerts") or []
    if alerts:
        return ("<div class='ref hot'><b>数据新鲜度提示</b>：" + "；".join(_e(a) for a in alerts) + "</div>")
    hist = "；".join(f"{lg} 最近比分 {v.get('last_result') or '-'}" for lg, v in (f.get("history") or {}).items())
    res = f.get("residual") or {}
    return (f"<div class='small'>数据新鲜度：{_e(hist)}"
            + (f"；修正层训练截至 {_e(res.get('trained_until'))}" if res.get("trained_until") else "") + "</div>")


def _reference_warning(ref: dict | None) -> tuple[str | None, str]:
    """博彩参考的告警条目（没有 / 过期 / 部分比赛没有）与灰色小字（未过期的缓存）。"""
    if not ref:
        return None, ""
    st, age, err = ref.get("status"), ref.get("snapshot_age_min"), ref.get("error")
    why = f"（{_e(err)}）" if err else ""
    if st in ("missing", "disabled"):
        return (f"<b>本次没有博彩参考</b>{why}：所有份额都是「{UNREF}」，flag 恒为否，不代表模型与市场没有分歧。", "")
    if st == "stale":
        when = f"约 {age:.0f} 分钟前的缓存" if age is not None else "旧缓存"
        return f"<b>博彩参考已过期</b>：来自{when}{why}，分歧对照与标注可能过时。", ""
    n = int(ref.get("matches_missing") or 0)
    if n:
        return f"<b>{n} 场比赛没有博彩参考</b>（{UNREF}，这些场次的 flag 恒为否）。", ""
    if st == "cache" and age is not None:
        return None, f"<div class='small'>博彩参考来自 {age:.0f} 分钟前的缓存（未超过缓存时限）。</div>"
    return None, ""


STEP_NAMES = {"gamma": "Polymarket 赛事", "espn": "ESPN 球员层", "api_football": "API-Football", "odds_api": "博彩参考",
              "residual": "修正层", "assess": "AI 研判", "books": "订单簿", "pricing": "预测/定价", "db": "入库",
              "freshness": "数据新鲜度", "report": "报告", "csv": "当季 CSV 下载"}


def warnings_area(meta: dict, preds: list, now: datetime | None = None) -> str:
    """报告顶部的告警区（审计 P3-3）：博彩参考缺失/过期、数据新鲜度越界项（历史缺一轮、修正层过期、身价停更、
    无身价先验的球队、CSV 下载失败）、扫描步骤失败、临近开球仍无官方首发、AI 研判沿用旧结果。没有告警时只出灰色小字。"""
    now = now or datetime.now(timezone.utc)
    items = []
    ref_item, ref_small = _reference_warning(meta.get("reference"))
    if ref_item:
        items.append(ref_item)
    f = meta.get("freshness") or {}
    items += [_e(a) for a in f.get("alerts") or []]
    errs = {k: v for k, v in (meta.get("errors") or {}).items() if v and k != "csv"}  # CSV 失败已在新鲜度里
    if errs:
        items.append("本次扫描有步骤失败（其余照常）：" + "；".join(
            f"{_e(STEP_NAMES.get(k, k))} {len(v)} 条（{_e(v[0][:80])}）" for k, v in errs.items()))
    late = []
    for p in preds:
        ls = (p.details or {}).get("lineup_status") or {}
        if p.kickoff and 0 <= (p.kickoff - now).total_seconds() <= 75 * 60:
            miss = [t for side, t in (("home", p.home), ("away", p.away)) if not str(ls.get(side) or "").startswith("official")]
            if miss:
                late.append(f"{_e(p.home)} vs {_e(p.away)}（{'、'.join(_e(t) for t in miss)}）")
    if late:
        items.append("离开球不到 75 分钟仍没有官方首发：" + "；".join(late) + "（用的是预计/媒体首发）")
    ai = meta.get("ai_assess") or {}
    if ai.get("fallback"):
        items.append(f"{ai['fallback']} 场的 AI 研判本轮调用失败或超时，沿用了最近一次的结果（卡片里标「沿用」）")
    out = []
    if items:
        out.append(f"<div class='ref hot'><b>⚠ 告警（{len(items)}）</b><ul>"
                   + "".join(f"<li>{x}</li>" for x in items) + "</ul></div>")
    out.append(ref_small)
    if not f.get("alerts") and f:
        out.append(_freshness_banner(f))
    return "".join(out)


LINEUP_NAMES = {"official": "官方首发", "official_partial": "官方首发（部分球员未知）", "media": "媒体预测首发",
                "expected": "预计首发（官方未公布）", "none": "无球员数据"}


LINEUP_SHORT = {"official": "官方", "official_partial": "官方*", "media": "媒体", "expected": "预计", "none": "无"}


def _lineup_short(ls: dict | None) -> str:
    """信号表里的首发状态（主/客）：官方 / 官方*（部分未知）/ 媒体 / 预计 / 无。"""
    ls = ls or {}
    return "/".join(LINEUP_SHORT.get(str(ls.get(k)), _e(ls.get(k) or "-")) for k in ("home", "away"))


def _lineup_line(pred, tz: str) -> str:
    """逐场卡片里的首发状态：主队 / 客队各用了哪种首发，官方首发的抓取时间。"""
    ls = (pred.details or {}).get("lineup_status") or {}
    if not ls:
        return ""
    txt = f" · 首发：{_e(pred.home)} {LINEUP_NAMES.get(ls.get('home'), _e(ls.get('home') or '-'))} / " \
          f"{_e(pred.away)} {LINEUP_NAMES.get(ls.get('away'), _e(ls.get('away') or '-'))}"
    if ls.get("fetched_at"):
        from .pipeline import _utc

        txt += f"（抓取于北京 {_fmt_time(_utc(ls['fetched_at']), tz)}）"
    return txt


def _utc_any(x) -> datetime | None:
    from .pipeline import _utc

    return _utc(x)


def _fmt_time(dt: datetime | None, tz: str) -> str:
    if dt is None:
        return "-"
    if ZoneInfo is not None:
        try:
            return dt.astimezone(ZoneInfo(tz)).strftime("%m-%d %H:%M")
        except Exception:  # noqa: BLE001
            pass
    return dt.astimezone(timezone.utc).strftime("%m-%d %H:%M UTC")


def _p(x, digits=1):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{100 * x:.{digits}f}%"


def _odds(p):
    return f"{1 / p:.2f}" if p and p > 0 else "-"


def _e(s) -> str:
    return html.escape(str(s if s is not None else ""))


def render_report(preds: list, cands_by_match: dict, meta: dict) -> str:
    tz_cn, tz_fr = meta.get("tz_display", "Asia/Shanghai"), "Europe/Paris"
    out = [f"<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'><title>法甲法乙 Polymarket 信号</title>"
           f"<style>{CSS}</style></head><body>"]
    out.append("<h1>法甲 / 法乙 × Polymarket 定价与下注信号</h1>")
    mode = meta.get("market_mode", "reference")
    mode_txt = "概率：纯模型（博彩赔率只作参考与分歧标注）" if mode == "reference" else "概率：模型与博彩赔率融合"
    out.append(f"<div class='meta'>生成于 {_e(meta.get('generated'))} · 资金 {meta.get('bankroll')} USDC · "
               f"{'实盘模式' if meta.get('live') else '只出信号（未下单）'} · {mode_txt} · 运行编号 {_e(meta.get('run_id'))}</div>")
    if meta.get("model_note"):
        out.append(f"<div class='ref hot'>{_e(meta['model_note'])}</div>")
    out.append(_policy_banner(meta.get("risk_policy")))
    out.append(warnings_area(meta, preds))
    lineup_of = {p.match_key: (p.details or {}).get("lineup_status") or {} for p in preds}

    acc = [c for cs in cands_by_match.values() for c in cs if c.accepted and c.stake > 0]
    out.append(f"<h2>建议下注（{len(acc)} 笔）</h2>")
    if acc:
        out.append("<table><tr><th class='l'>比赛</th><th class='l'>盘口</th><th>层</th><th class='l'>首发</th>"
                   "<th>模型</th><th>博彩参考</th>"
                   "<th>分歧</th><th>折扣后</th><th>买一/卖一</th><th>含费价</th><th>EV</th><th>金额 USDC</th><th>份数</th>"
                   "<th>吃单限价</th><th>挂单价</th></tr>")
        for c in sorted(acc, key=lambda c: -c.ev):
            div = c.p_model - c.p_ref if c.p_ref is not None else None
            out.append(
                f"<tr class='{'flagrow' if c.flag else ''}'><td class='l'>{_e(c.match_key)}</td>"
                f"<td class='l'>{'⚠ ' if c.flag else ''}{_e(c.label)}</td><td>{_e(c.tier)}</td>"
                f"<td class='l small'>{_lineup_short(lineup_of.get(c.match_key))}</td><td>{_p(c.p_model)}</td>"
                f"<td>{_ref_cell(c)}</td><td class='{'flag' if c.flag else ''}'>{_pp(div)}</td>"
                f"<td>{_p(c.p_used)}</td><td>{c.best_bid or '-'} / {c.best_ask or '-'}</td><td>{c.a_eff:.3f}</td>"
                f"<td class='ok'>{_p(c.ev)}</td><td>{c.stake:.2f}</td><td>{c.shares:.1f}</td>"
                f"<td>{c.limit_price or '-'}</td><td>{c.maker_price or '-'}</td></tr>")
        out.append("</table>")
    else:
        out.append("<p class='no'>本次没有满足条件的盘口。</p>")
    shadows = [c for cs in cands_by_match.values() for c in cs if c.shadow]
    if shadows:
        out.append(f"<h2>影子记录（不推荐）（{len(shadows)} 笔）</h2>")
        out.append("<p class='small'>这些份额通过了模型的全部筛选（概率区间、优势、EV、价差、深度），只因策略开关不推荐；"
                   "不要下注。账本把它们记成假想下注，与推荐组前向对照（假想金额单独定额，不计单日上限）。</p>")
        out.append("<table><tr><th class='l'>比赛</th><th class='l'>盘口</th><th>层</th><th>模型</th><th>博彩参考</th>"
                   "<th>含费价</th><th>优势</th><th>EV</th><th>假想金额</th><th class='l'>原因</th></tr>")
        for c in sorted(shadows, key=lambda c: -c.ev):
            out.append(f"<tr class='{'flagrow' if c.flag else ''}'><td class='l'>{_e(c.match_key)}</td>"
                       f"<td class='l'>{'⚠ ' if c.flag else ''}{_e(c.label)}</td><td>{_e(c.tier)}</td>"
                       f"<td>{_p(c.p_model)}</td><td>{_ref_cell(c)}</td><td>{c.a_eff:.3f}</td><td>{_pp(c.edge)}</td>"
                       f"<td>{_p(c.ev)}</td><td>{c.shadow_stake:.2f}</td><td class='l no'>{_e(c.reason)}</td></tr>")
        out.append("</table>")

    flagged = [p for p in preds if ((p.details or {}).get("reference") or {}).get("flag")]
    n_ref = sum(1 for p in preds if (p.details or {}).get("reference"))
    n_unref = len(preds) - n_ref
    out.append(f"<h2>与博彩参考差距过大（{len(flagged)} / {n_ref} 场有参考价"
               + (f"；{n_unref} 场{UNREF}" if n_unref else "") + "）</h2>")
    if flagged:
        out.append("<table><tr><th class='l'>比赛</th><th class='l'>差距过大的项目（模型 / 参考，百分点）</th>"
                   "<th>预期总进球 模型/参考</th><th class='l'>Polymarket 上被标注的份额</th></tr>")
        for p in sorted(flagged, key=lambda p: -((p.details or {}).get("reference") or {}).get("max_abs_diff", 0)):
            ref = p.details["reference"]
            items = "；".join(f"{_e(i['market'])} {_p(i['model'])} / {_p(i['ref'])}（{_pp(i['diff'])}）"
                             for i in ref.get("items") or [] if i.get("flag")) or "-"
            g = ref.get("goals") or {}
            cs = [c for c in cands_by_match.get(p.match_key) or [] if c.flag]
            ctxt = "；".join(f"{_e(c.label)} {_p(c.p_model)} / {_p(c.p_ref)}" for c in cs[:6]) or "-"
            out.append(f"<tr class='flagrow'><td class='l'>{_e(p.home)} vs {_e(p.away)} <span class='pill'>{_e(p.league)}</span></td>"
                       f"<td class='l'>{items}</td><td class='{'flag' if g.get('flag') else ''}'>"
                       f"{g.get('model', 0):.2f} / {g.get('ref', 0):.2f}</td><td class='l'>{ctxt}</td></tr>")
        out.append("</table>")
    elif preds and not n_ref:
        out.append(f"<p class='warn'>所有比赛都没有博彩参考（{UNREF}），无法判断模型与市场有没有分歧。</p>")
    else:
        out.append("<p class='no'>没有差距过大的比赛" + (f"（另有 {n_unref} 场{UNREF}）" if n_unref else "") + "。</p>")

    out.append("<h2>逐场明细</h2>")
    for pred in sorted(preds, key=lambda p: p.kickoff or datetime.max.replace(tzinfo=timezone.utc)):
        pr = pred.pricer
        out.append("<div class='card'>")
        out.append(f"<h3>{_e(pred.home)} vs {_e(pred.away)} <span class='pill'>{_e(pred.league)}</span></h3>")
        out.append(f"<div class='small'>开球：巴黎 {_fmt_time(pred.kickoff, tz_fr)} · 北京 {_fmt_time(pred.kickoff, tz_cn)}"
                   f"{_lineup_line(pred, tz_cn)}</div>")
        chain = (f"预期进球 λ（主/客）：基线 {pred.lam_base:.2f}/{pred.mu_base:.2f} → 信息修正 {pred.lam_model:.2f}/{pred.mu_model:.2f}")
        mk = (pred.details or {}).get("market") or {}
        reference = mk.get("mode") == "reference" or (pred.details or {}).get("reference") is not None
        if pred.lam_market and not reference:
            chain += f" → 市场 {pred.lam_market:.2f}/{pred.mu_market:.2f}"
        if reference:
            chain += f" → <b>最终（纯模型）{pred.lam:.2f}/{pred.mu:.2f}</b>，ρ={pred.rho:.3f}"
            if pred.lam_market:
                chain += f"；博彩参考 λ {pred.lam_market:.2f}/{pred.mu_market:.2f}（不参与计算）"
        elif mk.get("weight_model") is not None:
            chain += f"（模型权重 {mk['weight_model']:.2f}"
            if mk.get("total_line") is not None:
                chain += f"，锚点 {_e(mk.get('source'))}，大小球线 {mk['total_line']:g}"
            fl = mk.get("fresh_log") or [0, 0]
            if any(abs(x) > 1e-4 for x in fl):
                chain += f"，快照后新信息 {fl[0]:+.3f}/{fl[1]:+.3f}"
            chain += "）"
        if not reference:
            chain += f" → <b>最终 {pred.lam:.2f}/{pred.mu:.2f}</b>，ρ={pred.rho:.3f}"
        if pred.p_red_home is not None:
            chain += f"；红牌概率 主 {_p(pred.p_red_home)} / 客 {_p(pred.p_red_away)}"
        out.append(f"<div class='chain'>{chain}</div>")
        out.append(_ref_line(pred))
        ai = (pred.details or {}).get("ai")
        if ai:
            parts = []
            for side, team in (("home", pred.home), ("away", pred.away)):
                t = ai.get(side) or {}
                parts.append(f"{_e(team)}：进球 {t.get('goals_for_pct', 0):+.1f}% / 丢球 {t.get('goals_against_pct', 0):+.1f}%，"
                             f"轮换风险 {t.get('rotation_risk', 0):.0%}，战意 {t.get('motivation', 0):+.1f}，"
                             f"置信度 {t.get('confidence', 0):.2f} → 计入 进攻 {t.get('soft_att', 0):+.3f} / 防守 {t.get('soft_def', 0):+.3f}")
            pts = [f"{_e(team)}：{_e(x)}" for side, team in (("home", pred.home), ("away", pred.away))
                   for x in ((ai.get(side) or {}).get("key_points_zh") or [])[:3]]
            cap = float(meta.get("ai_cap") or 0.04)
            stale = ""
            if ai.get("stale"):
                stale = (f"<span class='warn'>（沿用 {_e(_fmt_time(_utc_any(ai.get('assessed_at')), tz_cn))} 的研判："
                         "本轮调用失败或超时）</span>")
            out.append("<div class='ai'><b>AI 研判</b>" + stale + "：" + _e(ai.get("summary_zh") or "")
                       + f"<span class='small'>（文字为定性描述；实际计入见本行数值，单队封顶 ±{100 * cap:.0f}%）</span>"
                       + "<br>" + "；".join(parts)
                       + ("<br><span class='small'>" + "；".join(pts) + "</span>" if pts else "") + "</div>")
        s = pr.summary()
        out.append("<table><tr><th class='l'>盘口</th><th>概率</th><th>公平赔率</th><th class='l'>盘口</th><th>概率</th><th>公平赔率</th></tr>")
        rows = [("主胜", s["1x2"]["home"]), ("平局", s["1x2"]["draw"]), ("客胜", s["1x2"]["away"]),
                ("双方进球·是", s["btts_yes"])]
        rows += [(f"总进球 大{line:g}", p) for line, p in s["totals"].items()]
        rows += [(f"主队 大{line:g}", p) for line, p in s["team_totals"]["home"].items()]
        rows += [(f"客队 大{line:g}", p) for line, p in s["team_totals"]["away"].items()]
        rows += [(f"主队 {line:+g}", p) for line, p in s["spreads"]["home"].items()]
        rows += [(f"客队 {line:+g}", p) for line, p in s["spreads"]["away"].items()]
        for k in range(0, len(rows), 2):
            a = rows[k]
            b = rows[k + 1] if k + 1 < len(rows) else ("", None)
            out.append(f"<tr><td class='l'>{a[0]}</td><td>{_p(a[1])}</td><td>{_odds(a[1])}</td>"
                       f"<td class='l'>{b[0]}</td><td>{_p(b[1])}</td><td>{_odds(b[1])}</td></tr>")
        out.append("</table>")
        top = ", ".join(f"{i}-{j} {_p(p)}" for i, j, p in pr.most_likely_scores(5))
        out.append(f"<div class='small'>最可能比分：{top}</div>")

        det = pred.details or {}
        lu = det.get("lineup") or {}
        miss = []
        for side, team in (("home", pred.home), ("away", pred.away)):
            d = lu.get(side) or {}
            names = ", ".join((f"{m.get('player')}(出场 {m.get('pi')}" + (f"，{m['reason']}" if m.get("reason") else "") + ")")
                              if m.get("pi") is not None else str(m.get("player"))
                              for m in (d.get("missing") or [])[:10])
            miss.append(f"{_e(team)}：进攻 {d.get('d_att', 0):+.3f} / 防守 {d.get('d_def', 0):+.3f}" +
                        (f"；{_e(names)}" if names else ""))
        rot = det.get("rotation") or {}
        rot_txt = "；".join(f"{_e(t)} 轮换系数 ×{rot.get(sd):.2f}" for sd, t in (("home", pred.home), ("away", pred.away))
                           if rot.get(sd) is not None and rot.get(sd) < 0.999)
        rd = det.get("rest_days") or {}
        rest_txt = "；".join(f"{_e(t)} 休息 {rd[t]:.1f} 天" for t in (pred.home, pred.away) if t in rd)
        extra = "；".join(x for x in (rot_txt, rest_txt) if x)
        out.append(f"<div class='small'>阵容修正（对数尺度）— {' ｜ '.join(miss)}" + (f"；{extra}" if extra else "") + "</div>")
        notes = (det.get("news_notes") or {})
        news_rows = [n for side in ("home", "away") for n in notes.get(side, [])]
        if news_rows:
            out.append("<table><tr><th class='l'>球队</th><th class='l'>AI 摘要</th><th class='l'>原文证据</th><th>权重</th><th class='l'>来源</th></tr>")
            for n in news_rows[:12]:
                out.append(f"<tr><td class='l'>{_e(n.get('team'))}</td><td class='l'>{_e(n.get('summary_zh'))}</td>"
                           f"<td class='l'>{_e(n.get('evidence'))}</td><td>{n.get('weight', '')}</td>"
                           f"<td class='l'><a href='{_e(n.get('url'))}'>{_e(n.get('source'))}</a></td></tr>")
            out.append("</table>")
        cands = cands_by_match.get(pred.match_key) or []
        if cands:
            out.append("<table><tr><th class='l'>Polymarket 份额</th><th>层</th><th>模型</th><th>博彩参考</th><th>分歧</th>"
                       "<th>买一</th><th>卖一</th><th>含费价</th><th>EV</th><th class='l'>结论</th></tr>")
            for c in sorted(cands, key=lambda c: (not c.accepted, -(c.ev if math.isfinite(c.ev) else -9))):
                cls = "ok" if c.accepted else "no"
                div = c.p_model - c.p_ref if c.p_ref is not None else None
                out.append(f"<tr class='{'flagrow' if c.flag else ''}'><td class='l'>{'⚠ ' if c.flag else ''}{_e(c.label)}</td>"
                           f"<td>{_e(c.tier)}</td><td>{_p(c.p_model)}</td><td>{_ref_cell(c)}</td>"
                           f"<td class='{'flag' if c.flag else ''}'>{_pp(div)}</td><td>{c.best_bid or '-'}</td>"
                           f"<td>{c.best_ask or '-'}</td><td>{'-' if not math.isfinite(c.a_eff) else f'{c.a_eff:.3f}'}</td>"
                           f"<td>{_p(c.ev)}</td><td class='l {cls}'>{_e(c.reason)}</td></tr>")
            out.append("</table>")
        out.append("</div>")
    out.append("<p class='small'>说明：概率为 90 分钟+补时结果；含费价 = 卖一价 + 吃单手续费；EV 使用折扣后概率。"
               "博彩参考 = Pinnacle 等去水后的价格（胜平负与其大小球线直接取，其余由其反推的比分矩阵算出），只用于对照与标注；"
               "分歧 = 模型 − 参考（百分点），⚠ 表示差距超过标注门槛。本报告仅为模型输出，不构成投资建议。</p></body></html>")
    return "".join(out)
