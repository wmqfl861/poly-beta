"""红黄牌模型：球队与裁判的罚牌倾向 → 本场红牌概率；以及累计黄牌提示。

罚牌分 BP = 10 × 黄牌 + 25 × 红牌（与 football-data.co.uk 的口径一致）。
E[红牌_t] = 联赛均值 × (球队BP比)^γt × (裁判BP比)^γr，p = 1 − exp(−E)。
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass
class CardModel:
    league: str
    red_rate: float                 # 每队每场平均红牌数
    bp_rate: float                  # 每队每场平均罚牌分
    team_ratio: dict[str, float] = field(default_factory=dict)
    ref_ratio: dict[str, float] = field(default_factory=dict)
    gamma_team: float = 1.0
    gamma_ref: float = 0.8

    def expected_reds(self, team: str, referee: str | None = None) -> float:
        tr = self.team_ratio.get(team, 1.0)
        rr = self.ref_ratio.get(referee, 1.0) if referee else 1.0
        return self.red_rate * (tr ** self.gamma_team) * (rr ** self.gamma_ref)

    def p_red(self, team: str, referee: str | None = None) -> float:
        return 1.0 - math.exp(-self.expected_reds(team, referee))

    @property
    def baseline_p(self) -> float:
        return 1.0 - math.exp(-self.red_rate)

    def to_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, ensure_ascii=False, indent=1)

    @classmethod
    def from_json(cls, path: str | Path) -> "CardModel":
        with open(path, "r", encoding="utf-8") as fh:
            return cls(**json.load(fh))


def _team_rows(df: pd.DataFrame) -> pd.DataFrame:
    """把每场比赛拆成两行（每队一行）。"""
    need = ["date", "home", "away", "hy", "ay", "hr", "ar"]
    d = df.dropna(subset=["hy", "ay", "hr", "ar"])[need + (["referee"] if "referee" in df.columns else [])]
    home = pd.DataFrame({"date": d["date"], "team": d["home"], "y": d["hy"], "r": d["hr"],
                         "referee": d.get("referee")})
    away = pd.DataFrame({"date": d["date"], "team": d["away"], "y": d["ay"], "r": d["ar"],
                         "referee": d.get("referee")})
    out = pd.concat([home, away], ignore_index=True)
    out["bp"] = 10 * out["y"] + 25 * out["r"]
    return out


def fit_card_model(
    matches: pd.DataFrame,
    ref_date: pd.Timestamp | str,
    league: str,
    *,
    half_life_days: float = 365.0,
    team_prior_matches: float = 30.0,
    ref_prior_matches: float = 20.0,
    gamma_team: float = 1.0,
    gamma_ref: float = 0.8,
    lookback_days: float = 1100.0,
) -> CardModel:
    ref = pd.Timestamp(ref_date)
    df = matches.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["date"] < ref) & (df["date"] >= ref - pd.Timedelta(days=lookback_days))]
    rows = _team_rows(df)
    if rows.empty:
        return CardModel(league=league, red_rate=0.06, bp_rate=20.0, gamma_team=gamma_team, gamma_ref=gamma_ref)
    w = np.power(0.5, (ref - rows["date"]).dt.days.to_numpy() / half_life_days)
    rows = rows.assign(w=w)
    red_rate = float(np.average(rows["r"], weights=rows["w"]))
    bp_rate = float(np.average(rows["bp"], weights=rows["w"]))

    g = rows.assign(wbp=rows["w"] * rows["bp"]).groupby("team").agg(wbp=("wbp", "sum"), w=("w", "sum"))
    team_ratio = ((g["wbp"] + team_prior_matches * bp_rate) / ((g["w"] + team_prior_matches) * bp_rate)).to_dict()

    ref_ratio: dict[str, float] = {}
    if "referee" in rows.columns and rows["referee"].notna().any():
        per_match = rows.dropna(subset=["referee"]).groupby(["referee", "date"]).agg(bp=("bp", "sum"), w=("w", "first"))
        per_match = per_match.assign(wbp=per_match["w"] * per_match["bp"])
        gr = per_match.groupby(level="referee").agg(wbp=("wbp", "sum"), w=("w", "sum"))
        base = 2.0 * bp_rate
        ref_ratio = ((gr["wbp"] + ref_prior_matches * base) / ((gr["w"] + ref_prior_matches) * base)).to_dict()

    return CardModel(league=league, red_rate=red_rate, bp_rate=bp_rate,
                     team_ratio={str(k): float(v) for k, v in team_ratio.items()},
                     ref_ratio={str(k): float(v) for k, v in ref_ratio.items()},
                     gamma_team=gamma_team, gamma_ref=gamma_ref)


def fit_gammas(matches: pd.DataFrame, team_prior_matches: float = 30.0, ref_prior_matches: float = 20.0) -> dict[str, float]:
    """用“赛前可知”的球队/裁判罚牌比，对每队红牌数做泊松回归，估计 γt、γr。

    为避免信息泄漏，比值只用该场之前的比赛（按日期累计）。
    """
    rows = _team_rows(matches.sort_values("date")).sort_values("date").reset_index(drop=True)
    if len(rows) < 500:
        return {"gamma_team": 1.0, "gamma_ref": 0.8, "n": len(rows)}
    bp_rate = rows["bp"].mean()
    rows["team_cum_bp"] = rows.groupby("team")["bp"].cumsum() - rows["bp"]
    rows["team_cum_n"] = rows.groupby("team").cumcount()
    team_ratio = (rows["team_cum_bp"] + team_prior_matches * bp_rate) / ((rows["team_cum_n"] + team_prior_matches) * bp_rate)
    if "referee" in rows.columns and rows["referee"].notna().any():
        m = rows.groupby(["referee", "date"], dropna=True)["bp"].sum().reset_index().sort_values("date")
        m["cum_bp"] = m.groupby("referee")["bp"].cumsum() - m["bp"]
        m["cum_n"] = m.groupby("referee").cumcount()
        base = 2 * bp_rate
        m["ref_ratio"] = (m["cum_bp"] + ref_prior_matches * base) / ((m["cum_n"] + ref_prior_matches) * base)
        rows = rows.merge(m[["referee", "date", "ref_ratio"]], on=["referee", "date"], how="left")
        ref_ratio = rows["ref_ratio"].fillna(1.0)
    else:
        ref_ratio = pd.Series(1.0, index=rows.index)
    x1 = np.log(team_ratio.to_numpy())
    x2 = np.log(ref_ratio.to_numpy())
    y = rows["r"].to_numpy(dtype=float)

    def nll(b: np.ndarray) -> float:
        eta = b[0] + b[1] * x1 + b[2] * x2
        return float((np.exp(eta) - y * eta).sum())

    res = minimize(nll, np.array([math.log(max(y.mean(), 1e-3)), 1.0, 0.8]), method="L-BFGS-B")
    return {"gamma_team": float(res.x[1]), "gamma_ref": float(res.x[2]), "n": int(len(rows))}


def suspension_watch(players: pd.DataFrame, thresholds: list[dict], current_round: int) -> pd.DataFrame:
    """FPL 球员表（含 yellow_cards）→ 再吃一张黄牌就会停赛的球员列表（只做提示）。"""
    if players.empty or "yellow_cards" not in players.columns:
        return players.iloc[0:0]
    flags = []
    for _, p in players.iterrows():
        yc = int(p.get("yellow_cards") or 0)
        for th in thresholds:
            if current_round <= int(th["before_round"]) and yc == int(th["count"]) - 1:
                flags.append({"team": p.get("team"), "player": p.get("name"), "yellow_cards": yc,
                              "next_threshold": th["count"], "ban_matches": th["ban"]})
                break
    return pd.DataFrame(flags)
