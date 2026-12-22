"""Transfermarkt 球员（公开数据集）：ESPN 球员 → Transfermarkt 球员的对应，以及按日期取估值/年龄。

对应规则（名字统一成小写、去重音、ø→o 等转写、去标点）：
1) 全名完全一致；多名同名时优先"最近估值时效力于同一球队"的，再优先最近还在踢的；
2) 名字的词相同、顺序不同（Lee Kang-in / Kang-in Lee，Aiyegun Tosin / Tosin Aiyegun）；
3) 姓 + 名首字母一致，且候选只限同一球队或近两季仍有记录的球员；
4) 同一球队里姓（最后一个词）唯一（Pierre Ganiou / Ismaëlo Ganiou）；
5) 仍对不上的算"未知球员"：本赛季常规首发按该队已对上首发的中位数，其余按最低值
   （数据集 2026 年 6 月后停更：升班马球员、夏窗从非顶级联赛来的新援多属此类）。
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from ..teams import canonical_team

BASE = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/{name}.csv.gz"
TABLES = ("players", "player_valuations", "clubs")


TRANSLIT = str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "Ae", "ß": "ss", "ł": "l", "Ł": "L", "đ": "d",
                          "Đ": "D", "ı": "i", "œ": "oe", "Œ": "Oe", "þ": "th", "ð": "d"})


def norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s or "").translate(TRANSLIT)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z ]+", " ", s.lower().replace("-", " ").replace("'", " "))
    return re.sub(r"\s+", " ", s).strip()


class TMPlayers:
    def __init__(self, cache_dir: str | Path):
        cache = Path(cache_dir)
        pl = pd.read_csv(cache / "players.csv.gz", usecols=["player_id", "name", "first_name", "last_name",
                                                             "date_of_birth", "position", "sub_position",
                                                             "last_season", "current_club_id"])
        pl["date_of_birth"] = pd.to_datetime(pl["date_of_birth"], errors="coerce")
        clubs = pd.read_csv(cache / "clubs.csv.gz", usecols=["club_id", "name"])
        cmap = {cid: canonical_team(n) for cid, n in zip(clubs["club_id"], clubs["name"])}
        pv = pd.read_csv(cache / "player_valuations.csv.gz", usecols=["player_id", "date", "market_value_in_eur",
                                                                      "current_club_id"])
        pv["date"] = pd.to_datetime(pv["date"])
        pv = pv.sort_values("date")
        pv["team"] = pv["current_club_id"].map(cmap)
        last_team = pv.groupby("player_id")["team"].last()
        pl["team"] = pl["player_id"].map(last_team).fillna(pl["current_club_id"].map(cmap))
        pl["key_full"] = pl["name"].map(norm)
        pl["key_last"] = pl["last_name"].map(norm)
        pl["key_first1"] = pl["first_name"].map(lambda x: norm(x)[:1])
        self.players = pl.set_index("player_id")
        self.vals = pv
        pl["key_set"] = pl["key_full"].map(lambda k: " ".join(sorted(k.split())))
        pl["key_tail"] = pl["key_full"].map(lambda k: k.split()[-1] if k else "")
        self.by_full = pl.groupby("key_full")["player_id"].apply(list).to_dict()
        self.by_set = pl.groupby("key_set")["player_id"].apply(list).to_dict()
        self.by_last = pl.groupby("key_last")["player_id"].apply(list).to_dict()
        self.by_team_tail = pl.dropna(subset=["team"]).groupby(["team", "key_tail"])["player_id"].apply(list).to_dict()
        self._vals = {pid: (g["date"].to_numpy(), g["market_value_in_eur"].to_numpy(float))
                      for pid, g in pv.groupby("player_id")}

    def _pick(self, cands: list, team: str | None) -> int | None:
        if not cands:
            return None
        if len(cands) == 1:
            return int(cands[0])
        sub = self.players.loc[cands]
        same = sub[sub["team"] == team] if team else sub.iloc[0:0]
        if len(same) >= 1:
            return int(same.sort_values("last_season", ascending=False).index[0])
        recent = sub[sub["last_season"] >= sub["last_season"].max() - 1]
        return int(recent.sort_values("last_season", ascending=False).index[0]) if len(recent) == 1 else None

    def match(self, name: str, team: str | None = None, min_season: int = 2023) -> int | None:
        key = norm(name)
        pid = self._pick(self.by_full.get(key, []), team)
        if pid is not None:
            return pid
        toks = key.split()
        pid = self._pick(self.by_set.get(" ".join(sorted(toks)), []), team)
        if pid is not None:
            return pid
        if len(toks) >= 2:
            first1, last = toks[0][:1], " ".join(toks[1:])
            for cand_last in (last, toks[-1]):
                cands = [c for c in self.by_last.get(cand_last, []) if self.players.at[c, "key_first1"] == first1]
                cands = [c for c in cands if self.players.at[c, "team"] == team or
                         (self.players.at[c, "last_season"] or 0) >= min_season]
                pid = self._pick(cands, team)
                if pid is not None:
                    return pid
            same = self.by_team_tail.get((team, toks[-1]), []) if team else []
            if len(same) == 1:
                return int(same[0])
        elif len(toks) == 1:  # 单名球员（巴西球员等）
            cands = [c for c in self.by_last.get(toks[0], []) + self.by_full.get(toks[0], [])
                     if self.players.at[c, "team"] == team]
            return self._pick(list(dict.fromkeys(cands)), team)
        return None

    def value_age(self, pid: int, when: pd.Timestamp) -> tuple[float, float, str]:
        """(估值欧元, 年龄, Transfermarkt 位置)；估值取该日前最近一次（没有就取之后 180 天内第一笔）。"""
        dates, vals = self._vals.get(pid, (np.array([], dtype="datetime64[ns]"), np.array([])))
        k = int(np.searchsorted(dates, np.datetime64(when), side="right"))
        if k > 0:
            val = float(vals[k - 1])
        elif len(dates) and dates[0] <= np.datetime64(when + pd.Timedelta(days=180)):
            val = float(vals[0])
        else:
            val = np.nan
        p = self.players.loc[pid]
        dob = p["date_of_birth"]
        age = (when - dob).days / 365.25 if pd.notna(dob) else np.nan
        pos = p["sub_position"] if isinstance(p["sub_position"], str) else p["position"]
        return val, age, pos


ESPN_DEF = {"D", "CD", "CD-L", "CD-R", "CB", "LCB", "RCB", "LB", "RB", "LWB", "RWB", "WB", "SW"}


def espn_group(pos: str | None) -> str:
    """ESPN 位置缩写 → GK / DEF / ATT（只给对不上 Transfermarkt 的球员用）。"""
    p = str(pos or "").upper().strip()
    if p.startswith("G"):
        return "GK"
    if p in ESPN_DEF or p.startswith("CD"):
        return "DEF"
    return "ATT"


def player_table(tm: TMPlayers, espn_rows: pd.DataFrame, when: pd.Timestamp, young: float, old: float) -> pd.DataFrame:
    """本赛季出场过的 ESPN 球员 → 实力值表（player_id = ESPN id）：team、name、group、ab、tm_id、matched。"""
    from ..model.lineup_value import ability, position_group

    rows = espn_rows.copy()
    rows["starter"] = rows["starter"].fillna(False).astype(bool)
    p = (rows.sort_values("date").groupby(["team", "player_id"])
         .agg(name=("name", "last"), position=("position", "last"), starts=("starter", "sum")).reset_index())
    n_team = rows.groupby("team")["event_id"].nunique()
    tm_ids, vals, ages, groups = [], [], [], []
    for r in p.itertuples():
        tid = tm.match(r.name, r.team)
        tm_ids.append(tid)
        if tid is not None:
            v, a, pos = tm.value_age(tid, when)
            g = position_group(pos) if pos else espn_group(r.position)
        else:
            v, a, g = np.nan, np.nan, espn_group(r.position)
        vals.append(v)
        ages.append(a)
        groups.append(g)
    p["tm_id"], p["value"], p["age"], p["group"] = tm_ids, vals, ages, groups
    p["matched"] = p["value"].notna()
    # 对不上的：本赛季首发过半的按该队已对上首发球员的估值中位数，其余按最低值
    ok = p[p["matched"] & (p["starts"] > 0)].groupby("team")["value"]
    regular = p["starts"] >= 0.5 * p["team"].map(n_team).fillna(1)
    fill = np.where(regular, p["team"].map(ok.median()), p["team"].map(ok.min()))
    p["value"] = p["value"].fillna(pd.Series(fill, index=p.index)).fillna(5e5)
    p["ab"] = ability(p["value"], p["age"], young, old)
    return p
