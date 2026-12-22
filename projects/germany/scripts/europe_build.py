"""德国球队欧战赛程表（欧冠、欧联、欧协联及资格赛、超级杯），给欧战特征和回测用。

- 2012/13–2025/26：Transfermarkt 公开数据集 dcaribou/transfermarkt-datasets 的 games.csv.gz（截至 2026-07-06，之后停更）
- 2026/27 起：OpenLigaDB（ucl、uel<年>、uecl<年>）
俱乐部编号按同日同比分的德甲比赛对上 football-data.co.uk 的队名。输出 data/raw/europe_games.csv（team, date, comp, ko, season, src）。

    python scripts/europe_build.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

from blpoly.data.football_data_uk import load_history  # noqa: E402
from blpoly.model.goal_glm import season_of  # noqa: E402
from blpoly.textutil import best_match  # noqa: E402

TM_URL = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/games.csv.gz"
EU = ["CL", "CLQ", "EL", "ELQ", "UCOL", "ECLQ", "USC"]
OLDB = {"CL": "ucl", "EL": "uel{y}", "UCOL": "uecl{y}"}  # OpenLigaDB 2026/27 的代码；以后赛季可能要按实际条目调整


def main(current: int = 2026) -> None:
    ext = ROOT / "data/raw/ext"
    ext.mkdir(parents=True, exist_ok=True)
    tm = ext / "transfermarkt_games.csv.gz"
    if not tm.exists():
        r = requests.get(TM_URL, timeout=120)
        r.raise_for_status()
        tm.write_bytes(r.content)
    hist = load_history(("D1",), list(range(2011, current + 1)), ROOT / "data/raw", refresh_current=False)
    d1 = hist[["date", "home", "away", "hg", "ag"]].copy()
    d1["date"] = pd.to_datetime(d1["date"]).dt.normalize()
    g = pd.read_csv(tm, parse_dates=["date"])
    l1 = g[g["competition_id"] == "L1"].copy()
    l1["date"] = l1["date"].dt.normalize()
    m = l1.merge(d1, left_on=["date", "home_club_goals", "away_club_goals"], right_on=["date", "hg", "ag"])
    votes = pd.concat([m[["home_club_id", "home"]].set_axis(["cid", "name"], axis=1), m[["away_club_id", "away"]].set_axis(["cid", "name"], axis=1)])
    cmap = votes.groupby("cid")["name"].agg(lambda s: s.value_counts().index[0]).to_dict()
    rows = []
    for r in g[g["competition_id"].isin(EU)].itertuples(index=False):
        rnd = str(r.round).lower()
        ko = r.competition_id in ("CL", "EL", "UCOL") and not any(k in rnd for k in ("group", "matchday", "league phase", "qualifying", "play-off", "playoff"))
        for cid in (r.home_club_id, r.away_club_id):
            if cid in cmap:
                rows.append({"team": cmap[cid], "date": pd.Timestamp(r.date).normalize(), "comp": r.competition_id, "ko": ko,
                             "season": season_of(pd.Timestamp(r.date)), "src": "transfermarkt"})
    bl1 = sorted(set(d1.loc[d1["date"] >= f"{current}-07-01", "home"]) | set(d1.loc[d1["date"] >= f"{current}-07-01", "away"]))
    s = requests.Session()
    for comp, code in OLDB.items():
        code = code.format(y=current)
        r = s.get(f"https://api.openligadb.de/getmatchdata/{code}/{current}", timeout=30, headers={"Accept": "application/json"})
        for mt in (r.json() if r.ok else []):
            if not mt.get("matchDateTimeUTC"):
                continue
            day = pd.Timestamp(mt["matchDateTimeUTC"]).tz_convert("Europe/Berlin").tz_localize(None).normalize()
            grp = ((mt.get("group") or {}).get("groupName") or "").lower()
            for side in ("team1", "team2"):
                hit = best_match((mt.get(side) or {}).get("teamName") or "", bl1)
                if hit:
                    rows.append({"team": hit, "date": day, "comp": comp, "ko": bool(grp) and "spieltag" not in grp and "liga" not in grp,
                                 "season": current, "src": "openligadb"})
    E = pd.DataFrame(rows).drop_duplicates(["team", "date"])
    E.to_csv(ROOT / "data/raw/europe_games.csv", index=False)
    print(E.groupby("season").size().to_dict())


if __name__ == "__main__":
    main()
