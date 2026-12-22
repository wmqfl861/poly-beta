"""修正层特征的训练/线上一致性（P1-2）与非联赛赛事的队名严格匹配（P1-11）。"""
import numpy as np
import pandas as pd

from ligue_poly.data.espn import events_to_df
from ligue_poly.model.features import all_features, congestion_features
from ligue_poly.runner import future_schedule
from ligue_poly.synthetic import synthetic_league
from ligue_poly.teams import canonical_team

CONG = ["rest_any", "next_any", "next_euro", "prev_euro", "prev_cup", "n21"]


def _sb(pairs, slug_day="2026-12-10T20:00Z"):
    ev = []
    for k, (h, a) in enumerate(pairs):
        ev.append({"id": str(k), "date": slug_day, "status": {"type": {"completed": False, "state": "pre"}},
                   "competitions": [{"competitors": [
                       {"homeAway": "home", "team": {"id": str(100 + k), "displayName": h, "shortDisplayName": h.split()[-1],
                                                     "name": h, "location": h}},
                       {"homeAway": "away", "team": {"id": str(200 + k), "displayName": a, "shortDisplayName": a.split()[0],
                                                     "name": a, "location": a}}]}]})
    return {"events": ev}


def test_foreign_clubs_not_mapped_to_french_teams():
    foreign = ["Rangers", "Red Star Belgrade", "CA Bastia", "Amiens AC", "Olympique Strasbourg", "US Marseille Endoume",
               "ESAP Metz", "Aiglon du Lamentin"]
    assert canonical_team("Rangers") == "Angers"  # 宽松匹配（联赛、Polymarket、新闻）不变
    assert all(canonical_team(n, strict=True) is None for n in foreign)
    good = {"SC Amiens": "Amiens", "Red Star FC 93": "Red Star", "FC Chambly": "Chambly", "Beziers AS": "Beziers",
            "Chamois Niortais FC": "Niort", "Paris Saint-Germain": "Paris SG", "AS Monaco": "Monaco", "Angers SCO": "Angers"}
    assert all(canonical_team(n, strict=True) == c for n, c in good.items())
    # 非联赛赛事：只用 displayName 精确匹配（Red Star Belgrade 不再经 shortDisplayName "Belgrade"/"Red Star" 回退）
    sb = _sb([("Rangers", "Red Star Belgrade"), ("CA Bastia", "SC Amiens"), ("Olympique Strasbourg", "Red Star FC 93")])
    strict = events_to_df(sb, "uefa.europa", strict_names=True)
    assert strict["home"].isna().all() and strict["away"].isna().tolist() == [True, False, False]
    assert strict["away"].tolist()[1:] == ["Amiens", "Red Star"]
    loose = events_to_df(sb, "uefa.europa")
    assert loose.loc[0, "home"] == "Angers"  # 旧行为（联赛赛程仍用它）


def _season_hist():
    df, _ = synthetic_league("F1", n_teams=8, seasons=(2024, 2025), seed=11)
    return df.sort_values("date").reset_index(drop=True)


def _other(hist):
    """几场欧战/杯赛：有的在联赛前 3 天，有的在联赛后 3 天。"""
    rows = []
    teams = sorted(set(hist["home"]))
    for k, d in enumerate(sorted(hist.loc[hist["season"] == 2025, "date"].unique())[2:30:3]):
        t = teams[k % len(teams)]
        for delta, slug in ((-3, "uefa.europa"), (3, "fra.coupe_de_france")):
            rows.append({"league": slug, "kickoff": pd.Timestamp(d, tz="UTC") + pd.Timedelta(days=delta, hours=19),
                         "home": t, "away": None})
    return pd.DataFrame(rows)


def test_live_congestion_matches_training():
    hist = _season_hist()
    other = _other(hist)
    full = congestion_features(hist, other)  # 训练：整个赛季都在表里
    days = sorted(hist.loc[hist["season"] == 2025, "date"].unique())
    checked = moved = 0
    for D in days[3:40:6]:
        D = pd.Timestamp(D)
        fx = hist[hist["date"] == D].copy()
        fx[["hg", "ag"]] = np.nan  # 正在定价的这一轮：还没踢
        live_hist = pd.concat([hist[hist["date"] < D], fx])
        later = hist[hist["date"] > D]
        sched = pd.DataFrame({"league": "F1", "kickoff": pd.to_datetime(later["date"]).dt.tz_localize("UTC")
                              + pd.Timedelta(hours=19), "home": later["home"], "away": later["away"]})
        live = congestion_features(live_hist, other, sched).loc[fx.index]
        want = full.loc[fx.index]
        pd.testing.assert_frame_equal(live, want, check_dtype=False)
        checked += len(fx)
        old = congestion_features(live_hist, other).loc[fx.index]  # 不补赛程（旧行为）：下一场缺失或错成远处的杯赛
        moved += int(sum((old[c].fillna(-1) != want[c].fillna(-1)).sum() for c in ("h_next_any", "a_next_any")))
    assert checked >= 6 and moved >= checked // 2  # 旧行为与训练不一致的队次
    # all_features 透传 schedule，且只影响赛程密度那几列
    D = pd.Timestamp(days[10])
    fx = hist[hist["date"] == D].copy()
    fx[["hg", "ag"]] = np.nan
    live_hist = pd.concat([hist[hist["date"] < D], fx])
    later = hist[hist["date"] > D]
    sched = pd.DataFrame({"league": "F1", "kickoff": pd.to_datetime(later["date"]).dt.tz_localize("UTC")
                          + pd.Timedelta(hours=19), "home": later["home"], "away": later["away"]})
    a, b = all_features(live_hist, other, None, schedule=sched), all_features(live_hist, other, None)
    diff = [c for c in a.columns if not a[c].equals(b[c])]
    assert diff and all(any(c.endswith(x) for x in CONG) for c in diff)


def test_future_schedule_filters_played_and_postponed():
    now = pd.Timestamp("2026-12-14 08:00", tz="UTC")
    ev = pd.DataFrame({"kickoff": [now - pd.Timedelta(days=1), now + pd.Timedelta(days=2), now + pd.Timedelta(days=9),
                                   now + pd.Timedelta(days=5)],
                       "completed": [True, False, False, False], "status": ["STATUS_FULL_TIME", "STATUS_SCHEDULED",
                                                                            "STATUS_SCHEDULED", "STATUS_POSTPONED"],
                       "home": ["Lyon", "Nice", "Lens", "Brest"], "away": ["Lille", "Monaco", None, "Lorient"]})
    s = future_schedule(ev, "F1", now.to_pydatetime())
    assert s[["home", "away"]].values.tolist() == [["Nice", "Monaco"]] and list(s.columns) == ["league", "kickoff",
                                                                                               "home", "away"]


def test_residual_training_is_deterministic():
    """WP-22：同一份数据、任意行序 → 同一个模型（不早停、规范排序、迭代数由行数决定）。"""
    import numpy as np
    import pandas as pd

    from ligue_poly.model import residual as R

    rng = np.random.default_rng(7)
    n = 6000  # 12,000 个训练行：旧方法在这里会自动早停（随机 10% 验证集）
    teams = [f"T{k}" for k in range(20)]
    df = pd.DataFrame({"league": np.where(rng.random(n) < 0.5, "F1", "F2"),
                       "date": pd.Timestamp("2014-08-01") + pd.to_timedelta(rng.integers(0, 4000, n), unit="D"),
                       "home": rng.choice(teams, n), "away": rng.choice(teams, n)})
    df["season"] = df["date"].dt.year
    df["lam"], df["mu"] = rng.uniform(0.8, 2.2, n), rng.uniform(0.6, 1.8, n)
    for side in ("h", "a"):
        for c in ("gf_l5", "ga_l5", "pts_l10", "next_any"):
            df[f"{side}_{c}"] = rng.normal(1.3, 0.4, n)
    df["hg"] = rng.poisson(df["lam"] * np.exp(0.15 * (df["h_gf_l5"] - 1.3)))
    df["ag"] = rng.poisson(df["mu"] * np.exp(0.15 * (df["a_gf_l5"] - 1.3)))
    m1 = R.train(df)
    m2 = R.train(df.sample(frac=1.0, random_state=3))
    m3 = R.train(df.iloc[::-1])
    test = df.head(300)
    a, b, c = m1.multipliers(test), m2.multipliers(test), m3.multipliers(test)
    assert np.abs(a.to_numpy() - b.to_numpy()).max() < 1e-12 and np.abs(a.to_numpy() - c.to_numpy()).max() < 1e-12
    assert m1.meta["trainer"] == R.TRAINER_VERSION and m1.meta["n_iter"] == R.n_iterations(2 * n) == 48
    assert m1.meta["params"]["early_stopping"] is False
    assert R.n_iterations(19_000) == 76 and R.n_iterations(1000) == 20 and R.n_iterations(10**6) == 250
