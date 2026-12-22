"""球员价值、出场概率与"预期阵容强度"修正。

基线强度 = 按历史上场分钟占比(presence)加权的阵容价值 → 正是基线模型"看到"的平均阵容；
本场强度 = 按本场出场概率 π 替换缺阵球员（由同位置替补水平补上）后的阵容价值；
λ 修正 = κ · ln(本场 / 基线)，带上限。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# 出场概率映射表（与设计文档第 7 节一致）。None 表示"无信息 → 保持历史出场比例"。
STATUS_TO_PI = {
    "out": 0.0,
    "suspended": 0.0,
    "doubtful": 0.40,
    "probable": 0.75,
    "returning": 0.85,
    "available": 1.0,
    "unknown": None,
    "starting": 1.0,
    "bench": 0.25,
}

POS_ALIASES = {
    "goalkeeper": "G", "g": "G", "gk": "G",
    "defender": "D", "d": "D", "df": "D",
    "midfielder": "M", "m": "M", "mf": "M",
    "attacker": "F", "forward": "F", "f": "F", "fw": "F", "a": "F",
}

DEF_POS_WEIGHT = {"G": 3.0, "D": 1.4, "M": 0.8, "F": 0.3}


@dataclass
class LineupConfig:
    kappa_att: float = 0.6
    kappa_def: float = 0.6
    max_abs_log_adj: float = 0.25
    shrink_k90: float = 8.0  # 进攻产出向位置均值收缩的强度（以 90 分钟为单位）
    rating_k: float = 5.0
    rating_gamma: float = 0.8
    starter_share: float = 0.88  # 首发球员平均踢满比赛的比例
    backup_presence: float = 0.35
    replacement_ratio: float = 0.9  # 替补价值上限 = 该位置主力平均价值 × 此比例


def normalize_position(pos) -> str:
    if not isinstance(pos, str) or not pos:
        return "M"
    return POS_ALIASES.get(pos.strip().lower(), pos.strip()[0].upper() if pos.strip()[0].upper() in "GDMF" else "M")


def compute_player_values(players: pd.DataFrame, cfg: LineupConfig | None = None) -> pd.DataFrame:
    """计算 v_att、v_def、presence。

    需要列：team, player_id, name, position, minutes, team_matches；
    可选：goals, assists, shots_on, key_passes, rating, appearances, xg, xa, form。
    """
    cfg = cfg or LineupConfig()
    df = players.copy()
    df["pos"] = df["position"].map(normalize_position)
    for col in ("goals", "assists", "shots_on", "key_passes", "rating", "appearances", "xg", "xa", "form"):
        if col not in df:
            df[col] = np.nan
    df["minutes"] = df["minutes"].fillna(0).clip(lower=0)
    n90 = df["minutes"] / 90.0
    has_xg = df["xg"].notna() & df["xa"].notna()
    prod_total = (
        df["goals"].fillna(0)
        + 0.75 * df["assists"].fillna(0)
        + 0.10 * df["shots_on"].fillna(0)
        + 0.05 * df["key_passes"].fillna(0)
    )
    prod_total = prod_total.where(~has_xg, df["xg"].fillna(0) + df["xa"].fillna(0))
    df["_prod"] = prod_total
    regulars = df[df["minutes"] >= 450]
    pos_mean = (regulars.groupby("pos")["_prod"].sum() / (regulars.groupby("pos")["minutes"].sum() / 90)).to_dict()
    overall = regulars["_prod"].sum() / max(regulars["minutes"].sum() / 90, 1)
    k = cfg.shrink_k90
    df["v_att"] = [
        (p + k * pos_mean.get(pos, overall)) / (m + k)
        for p, pos, m in zip(df["_prod"], df["pos"], n90)
    ]
    form = df["form"].fillna(1.0).clip(0.8, 1.2)
    df["v_att"] = df["v_att"] * form

    rating = df["rating"].astype(float)
    pos_rating = regulars.groupby("pos")["rating"].mean().to_dict() if regulars["rating"].notna().any() else {}
    apps = df["appearances"].fillna(n90).astype(float)
    mean_r = df["pos"].map(lambda p: pos_rating.get(p, 6.8))
    r_shrunk = (rating.fillna(mean_r) * apps + cfg.rating_k * mean_r) / (apps + cfg.rating_k)
    df["v_def"] = df["pos"].map(DEF_POS_WEIGHT).fillna(0.8) * np.exp(cfg.rating_gamma * (r_shrunk - mean_r))
    if "form_def" in df:
        df["v_def"] = df["v_def"] * df["form_def"].fillna(1.0).clip(0.9, 1.1)

    tm = df["team_matches"].replace(0, np.nan)
    df["presence"] = (df["minutes"] / (90.0 * tm)).clip(0, 1).fillna(0)
    return df.drop(columns=["_prod"])


def _replacement_values(team_df: pd.DataFrame, cfg: LineupConfig) -> dict:
    """每个位置的替补水平：替补球员（presence 低）按分钟加权的平均价值，且不超过主力平均的 replacement_ratio 倍。

    出场少的球员每 90 分钟数据噪声大（常常是垃圾时间刷出来的），所以必须封顶。
    """
    out = {}
    r = cfg.replacement_ratio
    for pos, g in team_df.groupby("pos"):
        regs = g[g["presence"] >= 0.5]
        reg_att = float(regs["v_att"].mean()) if len(regs) else float(g["v_att"].mean())
        reg_def = float(regs["v_def"].mean()) if len(regs) else float(g["v_def"].mean())
        backups = g[g["presence"] < cfg.backup_presence]
        if len(backups):
            w = backups["minutes"].to_numpy(dtype=float) + 1
            b_att = float(np.average(backups["v_att"], weights=w))
            b_def = float(np.average(backups["v_def"], weights=w))
            out[pos] = (min(b_att, r * reg_att), min(b_def, r * reg_def))
        else:
            out[pos] = (0.85 * reg_att, 0.85 * reg_def)
    return out


def _capped_values(team_df: pd.DataFrame, repl: dict, cfg: LineupConfig) -> tuple[np.ndarray, np.ndarray]:
    """替补球员的价值不超过所在位置的替补水平（防止小样本噪声让"替补登场"反而加强球队）。"""
    va = team_df["v_att"].to_numpy(dtype=float).copy()
    vd = team_df["v_def"].to_numpy(dtype=float).copy()
    backup = team_df["presence"].to_numpy(dtype=float) < cfg.backup_presence
    for k, pos in enumerate(team_df["pos"]):
        if backup[k] and pos in repl:
            va[k] = min(va[k], repl[pos][0])
            vd[k] = min(vd[k], repl[pos][1])
    return va, vd


@dataclass
class StrengthResult:
    team: str
    att_base: float
    def_base: float
    att_match: float
    def_match: float
    delta_att: float
    delta_def: float
    missing: list

    def as_dict(self) -> dict:
        return {
            "team": self.team,
            "delta_att": round(self.delta_att, 4),
            "delta_def": round(self.delta_def, 4),
            "missing": self.missing,
        }


def team_strength_adjustment(
    team_df: pd.DataFrame,
    availability: dict | None = None,
    lineup: dict | None = None,
    rotation_mult: float = 1.0,
    cfg: LineupConfig | None = None,
) -> StrengthResult:
    """计算一支球队本场的攻防修正（对数尺度）。

    availability：{player_id: π}（来自伤停接口和新闻 AI，已映射为概率）。
    lineup：{"starting": [player_id...], "bench": [player_id...]}（首发公布后提供）。
    rotation_mult：轮换系数，乘在主力（presence ≥ 0.6）的出场概率上。
    """
    cfg = cfg or LineupConfig()
    availability = availability or {}
    team = str(team_df["team"].iloc[0]) if len(team_df) else ""
    repl = _replacement_values(team_df, cfg)
    pres = team_df["presence"].to_numpy(dtype=float)
    va, vd = _capped_values(team_df, repl, cfg)
    w_base = pres.sum()
    if w_base <= 0:
        return StrengthResult(team, 0, 0, 0, 0, 0.0, 0.0, [])
    att_base = float((pres * va).sum() / w_base)
    def_base = float((pres * vd).sum() / w_base)

    missing = []
    if lineup and lineup.get("starting"):
        # 本场强度 = 首发 11 人的平均价值 × 首发分钟占比 + 该队平时替补的贡献 ×（1 − 占比）。
        # 不直接用替补席名单：替补席里有替补门将、很少上场的年轻人，按人头平均会系统性抬高或压低强度。
        order = list(dict.fromkeys(lineup.get("starting") or []))
        starters = set(order)
        bench = set(lineup.get("bench") or [])
        idx = {pid: k for k, pid in enumerate(team_df["player_id"])}
        ra_m, rd_m = repl.get("M", (0.9 * att_base, 0.9 * def_base))
        sa = sd = 0.0
        for pid in order:
            k = idx.get(pid)
            if k is None:  # 名单里没有的首发（新援、首秀）：按替补水平计
                sa, sd = sa + ra_m, sd + rd_m
            else:
                sa, sd = sa + va[k], sd + vd[k]
        n = max(len(order), 1)
        att_match = float(cfg.starter_share * sa / n + (1 - cfg.starter_share) * att_base)
        def_match = float(cfg.starter_share * sd / n + (1 - cfg.starter_share) * def_base)
        for pid, name, p in zip(team_df["player_id"], team_df["name"], pres):
            if p >= 0.5 and pid not in starters:
                missing.append({"player": name, "pi": 0.0 if pid not in bench else STATUS_TO_PI["bench"], "presence": round(float(p), 2)})
    else:
        att_num = def_num = 0.0
        for k, row in enumerate(team_df.itertuples(index=False)):
            explicit = availability.get(row.player_id)
            pi = 1.0 if explicit is None else explicit
            if pres[k] >= 0.6:
                pi *= rotation_mult
            r_att, r_def = repl.get(row.pos, (va[k], vd[k]))
            r_att, r_def = min(r_att, va[k]), min(r_def, vd[k])  # 缺阵永远不会让球队变强
            att_num += pres[k] * (pi * va[k] + (1 - pi) * r_att)
            def_num += pres[k] * (pi * vd[k] + (1 - pi) * r_def)
            if explicit is not None and pi < 0.999 and pres[k] >= 0.15:
                missing.append({"player": row.name, "pi": round(float(pi), 2), "presence": round(float(pres[k]), 2)})
        att_match = att_num / w_base
        def_match = def_num / w_base

    cap = cfg.max_abs_log_adj
    d_att = float(np.clip(cfg.kappa_att * np.log(max(att_match, 1e-9) / max(att_base, 1e-9)), -cap, cap))
    d_def = float(np.clip(cfg.kappa_def * np.log(max(def_match, 1e-9) / max(def_base, 1e-9)), -cap, cap))
    return StrengthResult(team, att_base, def_base, att_match, def_match, d_att, d_def, missing)


def apply_strength(lam: float, mu: float, home: StrengthResult | None, away: StrengthResult | None) -> tuple[float, float]:
    """λ' = λ·exp(Δatt_主 − Δdef_客)，μ' = μ·exp(Δatt_客 − Δdef_主)。"""
    dah = home.delta_att if home else 0.0
    ddh = home.delta_def if home else 0.0
    daa = away.delta_att if away else 0.0
    dda = away.delta_def if away else 0.0
    return lam * float(np.exp(dah - dda)), mu * float(np.exp(daa - ddh))


def _first_names_compatible(a: list[str], b: list[str]) -> bool:
    """名字不冲突：任一方只有姓、名相同、或一方是另一方的首字母（"S. Diop" 对 "Sofiane Diop"）。"""
    if len(a) < 2 or len(b) < 2:
        return True
    if a == b[-len(a):] or b == a[-len(b):]:  # 复姓只写姓（"Lees Melou" 对 "Pierre Lees-Melou"）
        return True
    x, y = a[0], b[0]
    return x == y or (len(x) == 1 and y.startswith(x)) or (len(y) == 1 and x.startswith(y))


def match_player(name: str, candidates: dict, cutoff: float = 0.82):
    """把新闻里的球员名匹配到名单。candidates: {player_id: 名字}。返回 player_id 或 None。

    同姓不同名（"Sofiane Diop" 对 "Mamadou Diop"）一律不匹配：宁可丢掉这条新闻，也不能把别人标成缺阵。
    """
    import difflib

    from ..teams import normalize_text

    target = normalize_text(name)
    if not target:
        return None
    t_tok = target.split()
    norm = {pid: normalize_text(n) for pid, n in candidates.items()}
    for pid, n in norm.items():
        if n == target:
            return pid
    # 姓氏匹配（新闻常只写姓；也处理 "Alejandro Gomes Rodríguez" 对 "Alejandro Rodríguez"）：唯一且名不冲突才接受
    last = t_tok[-1]
    by_last = [pid for pid, n in norm.items() if n.split() and n.split()[-1] == last and len(last) >= 4]
    if len(by_last) == 1:
        return by_last[0] if _first_names_compatible(t_tok, norm[by_last[0]].split()) else None
    if len(by_last) > 1:
        ok = [pid for pid in by_last if _first_names_compatible(t_tok, norm[pid].split()) and len(t_tok) >= 2]
        return ok[0] if len(ok) == 1 else None
    best, best_score = None, 0.0
    for pid, n in norm.items():
        if not _first_names_compatible(t_tok, n.split()):
            continue
        sc = difflib.SequenceMatcher(None, target, n).ratio()
        if sc > best_score:
            best, best_score = pid, sc
    if best is None or best_score < cutoff:
        return None
    # 姓也必须足够像（防止 "Jonathan David" 匹配到 "Jonathan Davis" 之外的同名人）
    b_last = norm[best].split()[-1]
    return best if difflib.SequenceMatcher(None, last, b_last).ratio() >= 0.8 else None


def form_factors(recent: pd.DataFrame, squad: pd.DataFrame, k: float = 6.0, bounds=(0.8, 1.2),
                 rating_gamma: float = 0.5, rating_bounds=(0.9, 1.1)) -> pd.DataFrame:
    """球员状态系数（经验贝叶斯收缩，见设计文档第 8 节）。

    form     = clip((近期产出 + k·b) / ((近期分钟/90 + k)·b))，b 为赛季每 90 分钟产出 → 乘在 v_att 上
    form_def = clip(exp(γ·(近期评分 − 赛季评分)·n/(n+k)))                               → 乘在 v_def 上
    recent：player_match_stats 的输出；squad：球员赛季数据（同一支队）。
    """
    if recent is None or recent.empty or squad is None or squad.empty:
        return pd.DataFrame(columns=["player_id", "form", "form_def"])
    sq = squad.set_index("player_id")
    n90 = (sq["minutes"].clip(lower=1) / 90.0)
    prod = (sq.get("goals", 0) + 0.75 * sq.get("assists", 0) + 0.10 * sq.get("shots_on", 0)
            + 0.05 * sq.get("key_passes", 0))
    base = (prod / n90).replace([np.inf, -np.inf], np.nan)
    pos_floor = base[base > 0].median() if (base > 0).any() else 0.1
    rec = recent.copy()
    rec["_prod"] = rec["goals"] + 0.75 * rec["assists"] + 0.10 * rec["shots_on"] + 0.05 * rec["key_passes"]
    rec["_played"] = (rec["minutes"] > 0).astype(int)
    g = rec.groupby("player_id")
    agg = pd.DataFrame({"O": g["_prod"].sum(), "M": g["minutes"].sum(), "n": g["_played"].sum()})
    rated = rec.dropna(subset=["rating"]).copy() if "rating" in rec else rec.iloc[0:0]
    if not rated.empty:
        rated["_w"] = rated["minutes"].clip(lower=1)
        rated["_rw"] = rated["rating"] * rated["_w"]
        sums = rated.groupby("player_id")[["_rw", "_w"]].sum()
        agg["r_recent"] = sums["_rw"] / sums["_w"]
    rows = []
    for pid, r in agg.iterrows():
        if pid not in sq.index or r["M"] <= 0:
            continue
        b = max(float(base.get(pid, np.nan)) if pd.notna(base.get(pid, np.nan)) else 0.0, 0.25 * pos_floor)
        f = (r["O"] + k * b) / ((r["M"] / 90.0 + k) * b)
        f = float(np.clip(f, *bounds))
        fd = 1.0
        r_season = sq.at[pid, "rating"] if "rating" in sq.columns else np.nan
        if pd.notna(r.get("r_recent", np.nan)) and pd.notna(r_season):
            shrink = r["n"] / (r["n"] + k)
            fd = float(np.clip(np.exp(rating_gamma * (r["r_recent"] - r_season) * shrink), *rating_bounds))
        rows.append({"player_id": pid, "form": f, "form_def": fd})
    return pd.DataFrame(rows, columns=["player_id", "form", "form_def"])
