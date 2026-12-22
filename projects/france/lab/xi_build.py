"""法甲历史首发名单（Transfermarkt）→ 对上 football-data 场次，并给每名首发球员挂上比赛日的估值与年龄。
输出 data/xi_lineups.pkl：每行 = 一场比赛的一名首发/替补球员。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import time
import numpy as np, pandas as pd
from ligue_poly.teams import canonical_team

T = f"{DATA}/tm"
t0 = time.time()
games = pd.read_csv(f"{T}/games.csv.gz", usecols=["game_id", "competition_id", "season", "date", "home_club_id",
                                                  "away_club_id", "home_club_goals", "away_club_goals"])
clubs = pd.read_csv(f"{T}/clubs.csv.gz", usecols=["club_id", "name"])
cmap = {cid: canonical_team(n) for cid, n in zip(clubs.club_id, clubs.name)}
g = games[games.competition_id == "FR1"].copy()
g["date"] = pd.to_datetime(g["date"])
g["home"], g["away"] = g.home_club_id.map(cmap), g.away_club_id.map(cmap)
hist = pd.read_pickle(f"{DATA}/hist_all_fair.pkl")
h1 = hist[hist.league == "F1"].reset_index().rename(columns={"index": "mid"})
m = g.merge(h1[["mid", "date", "home", "away", "hg", "ag"]], on=["date", "home", "away"], how="left")
# 日期差一天（时区/改期）时再按 ±1 天、同一对球队补对
miss = m[m.mid.isna()].drop(columns=["mid", "hg", "ag"])
for dd in (-1, 1, -2, 2):
    if miss.empty:
        break
    x = miss.assign(date2=miss.date + pd.Timedelta(days=dd)).merge(
        h1[["mid", "date", "home", "away", "hg", "ag"]].rename(columns={"date": "date2"}), on=["date2", "home", "away"], how="left")
    ok = x.mid.notna()
    m.loc[m.game_id.isin(x.loc[ok, "game_id"]), "mid"] = x.loc[ok].set_index("game_id").loc[m.loc[m.game_id.isin(x.loc[ok, "game_id"]), "game_id"], "mid"].to_numpy()
    miss = miss[~miss.game_id.isin(x.loc[ok, "game_id"])]
print("FR1 games", len(g), "matched to football-data", int(m.mid.notna().sum()), "| by season:",
      m.groupby("season").mid.apply(lambda s: f"{s.notna().sum()}/{len(s)}").to_dict())
fr1_ids = set(m.loc[m.mid.notna(), "game_id"])
# 首发名单（分块读，只留法甲比赛）
parts = []
for ch in pd.read_csv(f"{T}/game_lineups.csv.gz", usecols=["date", "game_id", "player_id", "club_id", "player_name",
                                                            "type", "position"], chunksize=500_000):
    parts.append(ch[ch.game_id.isin(fr1_ids)])
lu = pd.concat(parts, ignore_index=True)
lu["date"] = pd.to_datetime(lu["date"])
lu["team"] = lu.club_id.map(cmap)
lu = lu.merge(m[["game_id", "mid", "home", "away"]], on="game_id", how="left")
lu["side"] = np.where(lu.team == lu.home, "home", np.where(lu.team == lu.away, "away", None))
print("lineup rows", len(lu), "starters per game-side:",
      lu[lu.type == "starting_lineup"].groupby(["game_id", "side"]).size().describe().round(2).to_dict())
# 球员：出生日期、位置
pl = pd.read_csv(f"{T}/players.csv.gz", usecols=["player_id", "date_of_birth", "position", "sub_position"])
pl["date_of_birth"] = pd.to_datetime(pl["date_of_birth"], errors="coerce")
lu = lu.merge(pl, on="player_id", how="left", suffixes=("", "_pl"))
lu["age"] = (lu["date"] - lu["date_of_birth"]).dt.days / 365.25
# 比赛日估值：该日之前最近一次（向后看 ≤ 730 天）
pv = pd.read_csv(f"{T}/player_valuations.csv.gz", usecols=["player_id", "date", "market_value_in_eur"])
pv["date"] = pd.to_datetime(pv["date"])
pv = pv[pv.player_id.isin(set(lu.player_id))].sort_values("date")
lu = lu.sort_values("date")
lu = pd.merge_asof(lu, pv.rename(columns={"date": "val_date"}), left_on="date", right_on="val_date", by="player_id",
                   direction="backward", tolerance=pd.Timedelta(days=730))
# 没有更早估值的（新人）：用该球员之后 180 天内的第一笔估值
nxt = pd.merge_asof(lu[["date", "player_id"]].reset_index(), pv.rename(columns={"date": "val_date2", "market_value_in_eur": "v2"}),
                    left_on="date", right_on="val_date2", by="player_id", direction="forward",
                    tolerance=pd.Timedelta(days=180)).set_index("index")
lu["value"] = lu["market_value_in_eur"].fillna(nxt["v2"])
lu["value_src"] = np.where(lu.market_value_in_eur.notna(), "past", np.where(nxt["v2"].notna(), "next180", "none"))
st = lu[lu.type == "starting_lineup"]
print("starters with value:", st.value_src.value_counts(normalize=True).round(3).to_dict())
print("starter value coverage by season:", st.assign(season=st.date.dt.year - (st.date.dt.month < 7)).groupby("season").value.apply(lambda s: round(s.notna().mean(), 3)).to_dict())
lu.to_pickle(f"{DATA}/xi_lineups.pkl")
print("saved", len(lu), "rows in", round(time.time() - t0), "s")
