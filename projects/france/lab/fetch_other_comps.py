"""ESPN：法国球队在联赛以外的比赛（欧冠/欧联/欧协联/法国杯/超级杯/联赛杯），按自然年一次取完。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import json, time
from pathlib import Path
import pandas as pd, requests
from ligue_poly.data.espn import events_to_df

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
UA = {"User-Agent": "Mozilla/5.0 (compatible; ligue-poly/1.0; personal research)"}
SLUGS = ["uefa.champions", "uefa.europa", "uefa.europa.conf", "fra.coupe_de_france", "fra.super_cup", "fra.league_cup",
         "uefa.champions_qual", "uefa.europa_qual", "uefa.europa.conf_qual"]
cache = Path(f"{DATA}/cache/espn_years")
frames = []
for slug in SLUGS:
    for year in range(2012, 2027):
        p = cache / f"{slug}_{year}.json"
        if p.exists():
            d = json.loads(p.read_text())
        else:
            r = requests.get(BASE.format(slug=slug), params={"dates": str(year), "limit": 1000}, headers=UA, timeout=30)
            if r.status_code != 200:
                print(slug, year, r.status_code)
                time.sleep(0.4)
                continue
            d = r.json()
            p.write_text(json.dumps(d))
            time.sleep(0.4)
        df = events_to_df(d, slug)
        if len(df):
            frames.append(df)
        print(slug, year, len(df), flush=True)
ev = pd.concat(frames, ignore_index=True).drop_duplicates("event_id")
ev.to_pickle(f"{DATA}/other_comps.pkl")
print(ev.shape)
