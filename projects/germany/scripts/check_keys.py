"""检查 .env 里的各个 key 能否正常使用（尽量只调用不耗额度的接口）。

    python scripts/check_keys.py

- The Odds API：/v4/sports 不消耗 credits，同时显示剩余额度。
- API-Football：/status 查看套餐与今日用量；再用 2 次请求确认免费档能否取到当季德甲伤停（关键！）。
- football-data.org：查德甲未来赛程（每分钟限 10 次，不按天计）。
- 大模型：按 config.yaml 的 llm 设置（如 GLM-5.3-Flash 思考模式）调用一次，只回复几个字。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

TIMEOUT = 20


def current_season(today: pd.Timestamp | None = None) -> int:
    t = today or pd.Timestamp.now()
    return t.year if t.month >= 7 else t.year - 1


def odds_api():
    k = os.getenv("ODDS_API_KEY")
    if not k:
        return False, "未设置 ODDS_API_KEY"
    r = requests.get("https://api.the-odds-api.com/v4/sports", params={"apiKey": k}, timeout=TIMEOUT)
    if r.status_code != 200:
        return False, f"HTTP {r.status_code}：{r.text[:150]}"
    keys = {s.get("key") for s in r.json()}
    return True, (f"剩余 credits {r.headers.get('x-requests-remaining')}；"
                  f"德甲 {'有' if 'soccer_germany_bundesliga' in keys else '暂无'}、德乙 {'有' if 'soccer_germany_bundesliga2' in keys else '暂无'}")


def api_football():
    k = os.getenv("API_FOOTBALL_KEY")
    if not k:
        return False, "未设置 API_FOOTBALL_KEY"
    h = {"x-apisports-key": k}
    j = requests.get("https://v3.football.api-sports.io/status", headers=h, timeout=TIMEOUT).json()
    if j.get("errors"):
        return False, f"{j['errors']}"
    resp = j.get("response") or {}
    sub, req = resp.get("subscription", {}), resp.get("requests", {})
    season = current_season()
    inj = requests.get("https://v3.football.api-sports.io/injuries", headers=h, timeout=TIMEOUT,
                       params={"league": 78, "season": season}).json()
    if inj.get("errors"):
        return True, (f"key 有效（{sub.get('plan')}，今日 {req.get('current')}/{req.get('limit_day')}），"
                      f"但免费档取不到 {season} 赛季伤停：{inj['errors']} → 伤停改用 DFB 停赛页、新闻和手工 CSV")
    return True, (f"key 有效（{sub.get('plan')}，今日 {req.get('current')}/{req.get('limit_day')}）；"
                  f"{season} 赛季德甲伤停记录 {inj.get('results', 0)} 条，当季可用")


def football_data_org():
    k = os.getenv("FOOTBALL_DATA_ORG_KEY")
    if not k:
        return False, "未设置 FOOTBALL_DATA_ORG_KEY"
    today = pd.Timestamp.now().normalize()
    r = requests.get("https://api.football-data.org/v4/competitions/BL1/matches", timeout=TIMEOUT,
                     headers={"X-Auth-Token": k},
                     params={"dateFrom": f"{today:%Y-%m-%d}", "dateTo": f"{today + pd.Timedelta(days=10):%Y-%m-%d}"})
    if r.status_code != 200:
        return False, f"HTTP {r.status_code}：{r.text[:150]}"
    return True, f"未来 10 天德甲比赛 {len(r.json().get('matches', []))} 场"


def llm():
    import time

    from blpoly.config import load_config
    from blpoly.news.llm_client import from_config

    cfg = load_config(ROOT / "config.yaml" if (ROOT / "config.yaml").exists() else None)
    client = from_config(cfg.llm)
    t0 = time.time()
    txt = client.chat("你是测试助手。", "只回复两个字：正常", json_mode=False)
    return True, f"{client.provider} / {client.model} 回复：{txt.strip()[:20]}（{time.time() - t0:.0f} 秒）"


def main() -> None:
    from blpoly.logutil import install_redaction, redact

    install_redaction()  # 未捕获异常、日志里的 key 换成 ***；下面打印的文本也过一遍 redact
    for name, fn in (("The Odds API", odds_api), ("API-Football", api_football),
                     ("football-data.org", football_data_org), ("大模型", llm)):
        try:
            ok, info = fn()
            print(redact(f"{'[通过]' if ok else '[失败]'} {name}：{info}"))
        except requests.RequestException as e:
            print(f"[网络不通] {name}：{e.__class__.__name__}（检查本机网络或代理）")
        except Exception as e:  # noqa: BLE001
            print(redact(f"[失败] {name}：{e}"))


if __name__ == "__main__":
    main()
