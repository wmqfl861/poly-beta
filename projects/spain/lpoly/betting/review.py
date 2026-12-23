"""大分歧复核：模型概率比 Polymarket 中间价高出很多时，不直接拦下，也不直接下注，按四步排查：

1. 抓取 / 映射：同场其他盘口是否也有分歧、报价是否自洽、模型数据是否缺最近的比赛；
2. 新闻：已抽取的伤停和球队事件能否解释市场的看法，再让大模型读近几天原文（只给定性结论和原文证据）；
3. 流动性：买卖价差、卖价附近深度、成交额；
4. 模型：Pinnacle 赔率站在哪边、本赛季表现是否与模型相反、样本量是否太少。

四步都没发现问题 → 记为带“大分歧”标记的模拟单（固定小额）。不论结论如何，每一条都写进 disagreements 表，
赛后同时结算“按模型下注”和“反着下注”的单位收益，用来判断模型在这类比赛上有没有优势、能否当反向信号。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from ..model.markets import Outcome
from ..util.text import contains_fuzzy

STEPS = ("data", "news", "liquidity", "model")
STEP_ZH = {"data": "抓取/映射", "news": "新闻", "liquidity": "流动性", "model": "模型", "passed": "复核通过"}
STATUS_ZH = {"out": "缺阵", "suspended": "停赛", "doubtful": "出战成疑", "rotation_risk": "可能轮换"}
EVENT_ZH = {"coach_change": "换帅", "coach_under_pressure": "主帅下课压力", "dressing_room_conflict": "更衣室矛盾",
            "financial_problems": "财务问题", "high_motivation": "战意强", "low_motivation": "战意弱",
            "heavy_rotation_expected": "预计大轮换", "travel_or_schedule_issue": "旅途/赛程问题",
            "weather_or_pitch": "天气/场地", "other": "其他"}


@dataclass
class Check:
    step: str
    ok: bool = True
    reasons: list[str] = field(default_factory=list)   # 发现的问题（任一条即不通过）
    notes: list[str] = field(default_factory=list)     # 不影响结论的提示

    def fail(self, msg: str) -> None:
        self.ok = False
        self.reasons.append(msg)


def conclude(checks: list[Check]) -> str:
    """按用户给的顺序（抓取 → 新闻 → 流动性 → 模型）取第一个没通过的步骤；都通过返回 passed。"""
    by = {c.step: c for c in checks}
    for s in STEPS:
        if s in by and not by[s].ok:
            return s
    return "passed"


def checks_to_json(checks: list[Check]) -> str:
    return json.dumps([asdict(c) for c in checks], ensure_ascii=False)


# ---------------------------------------------------------------------- 市场相对模型的看法
def market_lean(o: Outcome, home: str, away: str) -> dict:
    """候选注的模型概率高于市场价，说明市场对这个结果更悲观。把它翻译成“市场比模型更不看好谁 / 预期进球更少还是更多”。"""
    k, neg = o.kind, bool(o.negate)
    side = {"home": home, "away": away}
    if k in ("home", "away", "spread"):
        t = side[k] if k != "spread" else side[o.team]
        other = away if t == home else home
        return {"type": "team", "weaker": other if neg else t, "stronger": t if neg else other}
    if k == "draw":
        return {"type": "draw", "more_draw": neg}
    over_like = {"total_over": True, "total_under": False, "team_over": True, "team_under": False,
                 "btts_yes": True, "btts_no": False}
    if k in over_like:
        lean = {"type": "goals", "fewer": over_like[k] != neg}
        if k.startswith("team"):
            lean["team"] = side[o.team]
        return lean
    return {"type": "other"}


def lean_text(lean: dict, lang: str = "zh") -> str:
    t = lean.get("type")
    if lang == "zh":
        if t == "team":
            return f"市场比模型更不看好{lean['weaker']}（相对{lean['stronger']}）"
        if t == "goals":
            who = f"{lean['team']}的" if lean.get("team") else ""
            return f"市场预期{who}进球比模型{'少' if lean['fewer'] else '多'}"
        if t == "draw":
            return f"市场认为平局{'更' if lean['more_draw'] else '不太'}可能"
        return "市场与模型看法不同"
    if t == "team":
        return (f"The betting market rates {lean['weaker']} clearly weaker (relative to {lean['stronger']}) "
                f"than a statistical model built from past results does.")
    if t == "goals":
        who = f" by {lean['team']}" if lean.get("team") else ""
        return f"The betting market expects {'fewer' if lean['fewer'] else 'more'} goals{who} than a statistical model does."
    if t == "draw":
        return f"The betting market considers a draw {'more' if lean['more_draw'] else 'less'} likely than a statistical model does."
    return "The betting market disagrees with a statistical model on this outcome."


# ---------------------------------------------------------------------- 第 1 步：抓取 / 映射
def check_data(gap: float, sibling_gaps: list[float], ml_mids: list[float] | None, ask: float | None,
               bid: float | None, opp_ask: float | None, missing_recent: dict[str, int],
               notes: list[str], cfg: dict) -> Check:
    c = Check("data")
    others = [abs(x) for x in sibling_gaps]
    if len(others) >= 3:
        med = float(np.median(others))
        if med < cfg.get("isolated_median", 0.04) and gap >= 3 * max(med, 0.01):
            c.fail(f"同场其他 {len(others)} 个盘口与模型的差距中位数只有 {med * 100:.1f} 个百分点，"
                   f"只有这个盘口差 {gap * 100:.0f} 个，疑似映射或报价错误")
        else:
            c.notes.append(f"同场其他 {len(others)} 个盘口与模型的差距中位数 {med * 100:.1f} 个百分点（分歧不是孤立的）")
    if ml_mids and len(ml_mids) == 3:
        s = float(sum(ml_mids))
        if not 0.94 <= s <= 1.08:
            c.fail(f"胜平负三个盘口中间价之和为 {s:.2f}，报价异常")
    if bid is not None and ask is not None and bid > ask + 1e-9:
        c.fail("最优买价高于卖价，订单簿异常")
    if ask is not None and opp_ask is not None and ask + opp_ask < 0.98:
        c.fail(f"同一盘口两边卖价之和只有 {ask + opp_ask:.2f}，报价异常或已过期")
    for team, n in missing_recent.items():
        if n >= 2:
            c.fail(f"模型缺少{team}最近 {n} 场比赛（先运行 update）")
        elif n == 1:
            c.notes.append(f"{team}最近 1 场比赛还没进模型")
    c.notes += notes
    return c


# ---------------------------------------------------------------------- 第 2 步：新闻（规则部分）
def _key_absences(missing: list[dict], aspect: str) -> list[str]:
    out = []
    for m in missing or []:
        if (m.get("p_out") or 0) < 0.5:
            continue
        imp = {"att": m.get("att_imp", 0.0), "def": m.get("def_imp", 0.0)}.get(
            aspect, (m.get("att_imp", 0.0) or 0) + (m.get("def_imp", 0.0) or 0)) or 0.0
        if m.get("role") in ("key", "starter") or imp >= 0.08:
            out.append(f"{m['player']}（{STATUS_ZH.get(m.get('status'), m.get('status'))}，缺阵概率 {m['p_out']:.0%}）")
    return out


TEAM_EVENT_TYPES = {"coach_change", "coach_under_pressure", "dressing_room_conflict", "financial_problems",
                    "low_motivation", "high_motivation", "heavy_rotation_expected", "travel_or_schedule_issue"}


def news_rule_check(lean: dict, home: str, away: str, missing: dict[str, list], events: dict[str, list]) -> list[str]:
    """已抽取的伤停与球队事件里，有没有指向市场那一边的。返回可以解释分歧的理由。
    “其他”类事件太杂，不在这里用（交给大模型读原文判断）。"""
    reasons: list[str] = []

    def good(e, direction):
        return (e.get("type") in TEAM_EVENT_TYPES and e.get("direction") == direction
                and (e.get("confidence") or 0) >= 0.6)

    if lean["type"] == "team":
        t, o = lean["weaker"], lean["stronger"]
        ab = _key_absences(missing.get(t, []), "any")
        if ab:
            reasons.append(f"{t} 主力缺阵：" + "、".join(ab[:4]) + "（模型已按伤停调整，但市场可能看得更重）")
        for e in [e for e in events.get(t, []) if good(e, "negative")][:2]:
            reasons.append(f"{t} 负面消息：{EVENT_ZH.get(e.get('type'), e.get('type'))}「{(e.get('evidence') or '')[:50]}」")
        for e in [e for e in events.get(o, []) if good(e, "positive")][:2]:
            reasons.append(f"{o} 正面消息：{EVENT_ZH.get(e.get('type'), e.get('type'))}「{(e.get('evidence') or '')[:50]}」")
    elif lean["type"] == "goals":
        if lean.get("team"):
            t = lean["team"]
            opp = away if t == home else home
            pairs = [(t, "att")] if lean["fewer"] else [(opp, "def")]
        else:
            pairs = [(home, "att"), (away, "att")] if lean["fewer"] else [(home, "def"), (away, "def")]
        for t, aspect in pairs:
            ab = _key_absences(missing.get(t, []), aspect)
            if ab:
                reasons.append(f"{t} {'进攻' if aspect == 'att' else '防守'}主力缺阵：" + "、".join(ab[:4]))
        if lean["fewer"]:
            for e in [e for t in (home, away) for e in events.get(t, [])
                      if e.get("type") in ("heavy_rotation_expected", "weather_or_pitch") and (e.get("confidence") or 0) >= 0.6][:2]:
                reasons.append(f"{EVENT_ZH.get(e['type'])}「{(e.get('evidence') or '')[:50]}」")
    return reasons


# ---------------------------------------------------------------------- 第 2 步：新闻（大模型读原文）
REVIEW_SYSTEM = """You check whether recent Spanish football news explains why a betting market disagrees with a \
statistical model that only uses past match results. You only judge the direction of each disagreement; you never \
output probabilities, prices or betting advice, and you never use outside knowledge.

You get one or more statements, each with an id (L1, L2, ...). Judge EACH statement separately and return ONE JSON object:
{"leans": [{"id": "L1", "verdict": "explains|partly|no",
            "reasons": [{"article_id": "<id from the input>",
                         "explanation": "<one short sentence in Simplified Chinese>",
                         "evidence": "<verbatim quote from that article, max 25 words>"}]}]}

Rules:
- A reason counts for a statement ONLY if the news pushes a sensible bettor in exactly that statement's direction. \
Example: for "the market rates Team X weaker than the model", news that weakens Team X or strengthens its opponent \
counts (injuries or suspensions of Team X's important players, Team X's bad run, Team X's coach crisis, Team X resting \
players, the opponent getting key players back); good news about Team X does NOT count. For "the market expects fewer \
goals", absent attackers, rotation, bad weather or a defensive context count; absent defenders do not.
- "explains": at least one specific article clearly points in the statement's direction.
- "partly": something relevant but minor, uncertain or only weakly pointing in that direction.
- "no": nothing points in that direction.
- Evidence must be copied word for word from the article (Spanish, not translated).
- If there are no useful articles, return "no" with no reasons for every statement."""


def build_review_prompt(match_desc: str, leans: list[str], facts: list[dict], articles: list[dict],
                        chars_per_article: int = 600) -> str:
    """leans 的顺序就是 L1、L2……"""
    lines = [f"Match: {match_desc}", "", "Statements to explain:"]
    lines += [f"- L{i + 1}: {x}" for i, x in enumerate(leans)] + [""]
    if facts:
        lines.append("Facts already extracted from earlier news:")
        for f in facts[:20]:
            lines.append(f"- {f['team']}: {f['player']} — {f['status']} (role: {f.get('role') or 'unknown'})")
        lines.append("")
    lines.append("Articles:")
    for a in articles:
        lines.append(f"### article_id: {a['id']} | source: {a.get('domain') or a.get('source')} | published: {a.get('published')}")
        lines.append(f"Title: {a.get('title') or ''}")
        body = (a.get("text") or a.get("summary") or "").strip()
        if body:
            lines.append(f"Text: {body[:chars_per_article]}")
        lines.append("")
    return "\n".join(lines)


def parse_review(out: dict, articles: list[dict], lean_id: str = "L1") -> tuple[str, list[str], list[str]]:
    """取出某个方向（L1、L2……）的结论，并核对证据是否真在原文里。返回 (结论, 核实过的理由, 提示)。"""
    by_id = {str(a["id"]): a for a in articles}
    entry = None
    for x in out.get("leans", []) or []:
        if str(x.get("id", "")).strip().upper() == lean_id.upper():
            entry = x
            break
    if entry is None and "verdict" in out and lean_id == "L1":     # 兼容只给一个结论的输出
        entry = out
    if entry is None:
        return "no", [], ["大模型没有给这个方向的结论"]
    verdict = str(entry.get("verdict", "no")).strip().lower()
    if verdict not in ("explains", "partly", "no"):
        verdict = "no"
    ok, notes = [], []
    for r in entry.get("reasons", []) or []:
        a = by_id.get(str(r.get("article_id", "")))
        ev = (r.get("evidence") or "").strip()
        text = f"{a.get('title') or ''} {a.get('text') or ''} {a.get('summary') or ''}" if a else ""
        if a and ev and contains_fuzzy(text, ev):
            ok.append(f"{(r.get('explanation') or '').strip()}「{ev[:60]}」（{a.get('domain') or a.get('source')}）")
    if verdict != "no" and not ok:
        notes.append("大模型认为新闻能解释，但给出的证据在原文里找不到，已忽略")
        verdict = "no"
    return verdict, ok, notes


# ---------------------------------------------------------------------- 第 3 步：流动性
def check_liquidity(bid: float | None, ask: float | None, asks: list, volume: float | None, cfg: dict) -> Check:
    c = Check("liquidity")
    if ask is None:
        c.fail("没有卖单")
        return c
    if bid is None:
        c.fail("只有卖单没有买单，价格参考性低")
    else:
        spread = ask - bid
        c.notes.append(f"买卖价差 {spread * 100:.1f} 个百分点")
        if spread > cfg.get("max_spread", 0.05) + 1e-9:
            c.fail(f"买卖价差 {spread * 100:.1f} 个百分点，报价参考性低")
    depth = sum(float(p) * float(s) for p, s in (asks or []) if float(p) <= ask + 0.02 + 1e-9)
    c.notes.append(f"卖价附近深度约 {depth:,.0f} USDC")
    if asks and depth < cfg.get("min_depth_usdc", 50):
        c.fail(f"卖价附近只有约 {depth:,.0f} USDC，盘口很薄")
    if volume is not None:
        c.notes.append(f"成交额约 {volume:,.0f} USDC")
        if volume < cfg.get("min_volume_usdc", 1000):
            c.fail(f"成交额只有约 {volume:,.0f} USDC，价格可能没人认真定")
    return c


# ---------------------------------------------------------------------- 第 4 步：模型
def season_form(results: pd.DataFrame, div: str, season: int) -> dict[str, dict]:
    """本赛季每队的场次、场均积分、场均进球 / 失球。"""
    d = results[(results["div"] == div) & (results["season"] == season)].dropna(subset=["hg", "ag"])
    out = {}
    for t in set(d["home"]) | set(d["away"]):
        h, a = d[d["home"] == t], d[d["away"] == t]
        n = len(h) + len(a)
        pts = 3 * ((h["hg"] > h["ag"]).sum() + (a["ag"] > a["hg"]).sum()) + (h["hg"] == h["ag"]).sum() + (a["hg"] == a["ag"]).sum()
        gf, ga = h["hg"].sum() + a["ag"].sum(), h["ag"].sum() + a["hg"].sum()
        out[t] = {"n": int(n), "ppg": pts / n if n else None, "gf": gf / n if n else None, "ga": ga / n if n else None}
    return out


def check_model(lean: dict, q: float, mid: float, q_pin: float | None, home: str, away: str,
                lam: dict[str, float], p_win: dict[str, float], form: dict[str, dict],
                eff: dict[str, float], unknown: list[str], cfg: dict) -> Check:
    c = Check("model")
    for t in unknown:
        c.fail(f"{t} 不在模型评分里，只有新军先验")
    for t, n in eff.items():
        if n is not None and n < cfg.get("min_eff_matches", 10):
            c.fail(f"{t} 有效样本只有 {n:.0f} 场，评分主要靠先验")
    if q_pin is not None:
        if cfg.get("pinnacle_check", False):
            c.notes.append(f"Pinnacle 约 {q_pin:.0%}")
            if abs(q_pin - mid) <= 0.05 and q - q_pin >= 0.06:
                c.fail(f"Pinnacle（{q_pin:.0%}）和 Polymarket（{mid:.0%}）一致，只有模型（{q:.0%}）偏离")
            elif q - q_pin <= 0.03:
                c.notes.append("Pinnacle 站在模型这边")
        else:   # 默认只作参照：写进备注，不影响结论
            c.notes.append(f"Pinnacle 约 {q_pin:.0%}（仅参照，模型比它{'高' if q >= q_pin else '低'} "
                           f"{abs(q - q_pin) * 100:.0f} 个点）")
    else:
        c.notes.append("没有 Pinnacle 赔率参照")
    nmin = cfg.get("form_min_matches", 5)
    fh, fa = form.get(home, {}), form.get(away, {})
    enough = (fh.get("n") or 0) >= nmin and (fa.get("n") or 0) >= nmin
    if lean["type"] == "team" and enough:
        t, o = lean["weaker"], lean["stronger"]
        ft, fo = form[t], form[o]
        c.notes.append(f"本赛季场均积分：{t} {ft['ppg']:.2f}，{o} {fo['ppg']:.2f}")
        if fo["ppg"] - ft["ppg"] >= cfg.get("form_ppg_diff", 0.25) and p_win.get(t, 0) >= p_win.get(o, 0):
            c.fail(f"本赛季{o}场均 {fo['ppg']:.2f} 分、{t} {ft['ppg']:.2f} 分，模型却更看好{t}（往季权重可能过高）")
    elif lean["type"] == "goals" and enough:
        if lean.get("team"):
            t = lean["team"]
            opp = away if t == home else home
            season = (form[t]["gf"] + form[opp]["ga"]) / 2
            model = lam.get(t, 0.0)
            what = f"{t}场均进球"
        else:
            season = (fh["gf"] + fh["ga"] + fa["gf"] + fa["ga"]) / 2
            model = lam.get(home, 0.0) + lam.get(away, 0.0)
            what = "两队比赛场均总进球"
        c.notes.append(f"本赛季{what}约 {season:.2f}，模型预期 {model:.2f}")
        d = cfg.get("form_goals_diff", 0.4)
        if lean["fewer"] and model - season >= d:
            c.fail(f"本赛季{what}约 {season:.2f}，模型预期 {model:.2f}，模型偏高")
        if not lean["fewer"] and season - model >= d:
            c.fail(f"本赛季{what}约 {season:.2f}，模型预期 {model:.2f}，模型偏低")
    elif lean["type"] in ("team", "goals"):
        c.notes.append("本赛季场次太少，没做状态对比")
    return c


# ---------------------------------------------------------------------- 赛后结算（单位收益）
def unit_pnl(won: bool, eff_price: float | None) -> float | None:
    """以含费成本 eff_price 买入 1 USDC 的收益：赢了 1/eff − 1，输了 −1。"""
    if eff_price is None or not eff_price or eff_price <= 0 or eff_price >= 1:
        return None
    return 1.0 / eff_price - 1.0 if won else -1.0


def stats_table(df: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """已结算分歧的汇总：命中率 vs 模型 vs 市场；按模型下注与反着下注的单位收益；CLV。"""
    if df.empty:
        return pd.DataFrame()
    groups = [("全部", df)] if by is None else list(df.groupby(by, observed=True))
    rows = []
    for name, g in groups:
        n = len(g)
        hit = g["result"].mean()
        p = g["mid"].mean()
        se = float(np.sqrt(max(p * (1 - p), 1e-9) / n))
        rows.append({
            "分组": name, "笔数": n, "模型平均": f"{g['q'].mean():.0%}", "市场平均": f"{p:.0%}",
            "实际命中": f"{hit:.0%}", "命中-市场": f"{(hit - p) * 100:+.1f}±{1.96 * se * 100:.1f}",
            "按模型下注收益": f"{g['pnl_model'].mean():+.1%}" if g["pnl_model"].notna().any() else "—",
            "反着下注收益": f"{g['pnl_reverse'].mean():+.1%}" if g["pnl_reverse"].notna().any() else "—",
            "平均CLV": f"{g['clv'].mean() * 100:+.1f}点" if g["clv"].notna().any() else "—",
        })
    return pd.DataFrame(rows)


def gap_bucket(g: float) -> str:
    return "10–15 点" if g < 0.15 else "15–20 点" if g < 0.20 else "20 点以上"


def pin_bucket(gap: float | None, flag_pts: float = 0.10) -> str:
    """模型概率 − Pinnacle 概率 的分组（Pinnacle 只作参照，用来事后看“和 Pinnacle 差很多时谁更准”）。"""
    if gap is None or not np.isfinite(gap):
        return "没有 Pinnacle"
    if gap < 0:
        return "Pinnacle 更看好"
    if gap >= flag_pts - 1e-9:
        return f"模型高 {flag_pts * 100:.0f} 点以上（差距过大）"
    mid = min(0.05, flag_pts / 2)
    return f"模型高 0–{mid * 100:.0f} 点" if gap < mid else f"模型高 {mid * 100:.0f}–{flag_pts * 100:.0f} 点"


def paid_share(df: pd.DataFrame, status: str = "status") -> pd.Series:
    """每股付多少：1 / 0，取消的比赛 0.5（bets.pays）。没有这一列的旧注单按 won / lost 算。"""
    by_status = (df[status] == "won").astype(float)
    return pd.to_numeric(df["pays"]).fillna(by_status) if "pays" in df else by_status


def bet_stats(df: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """已结算注单（won/lost）的汇总。每股赢了拿 1 USDC，所以平均含费成本就是盈亏平衡命中率。"""
    if df.empty:
        return pd.DataFrame()
    groups = [("全部", df)] if by is None else list(df.groupby(by, observed=True, dropna=False))
    rows = []
    for name, g in groups:
        n, st, pnl = len(g), float(g["stake"].sum()), float(g["pnl"].sum())
        hit = float(paid_share(g).mean())
        be = float(g["eff_price"].mean())
        se = float(np.sqrt(max(be * (1 - be), 1e-9) / n))
        rows.append({
            "分组": name, "笔数": n, "投入USDC": round(st, 2), "盈亏USDC": round(pnl, 2),
            "收益率": f"{pnl / st:+.1%}" if st else "—",
            "命中率": f"{hit:.0%}", "盈亏平衡命中率": f"{be:.0%}",
            "命中-平衡": f"{(hit - be) * 100:+.1f}±{1.96 * se * 100:.1f}",
            "模型平均概率": f"{g['model_q'].mean():.0%}",
            "平均CLV": f"{g['clv'].mean() * 100:+.1f}点" if g["clv"].notna().any() else "—",
        })
    return pd.DataFrame(rows)
