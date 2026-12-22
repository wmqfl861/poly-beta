"""排查工具：查看某个 Polymarket 比赛事件的标签、系列、gameId 和全部市场类型。

    python scripts/find_polymarket_tags.py bun-bay-hof-2026-02-08
    python scripts/find_polymarket_tags.py --sports        # 列出 /sports 里所有联赛代码与标签

如果自动发现找不到德甲/德乙比赛，把这里打印出的联赛标签 id 填进 config.yaml 的 polymarket.extra_tag_ids。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blpoly.polymarket.gamma import GammaClient, build_game  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug", nargs="?")
    ap.add_argument("--sports", action="store_true")
    args = ap.parse_args()
    g = GammaClient()
    if args.sports or not args.slug:
        for s in g.sports():
            print(s.get("sport"), "| tags:", s.get("tags"), "| series:", s.get("series"), "|", s.get("resolution"))
        return
    ev = g.event_by_slug(args.slug)
    if not ev:
        print("找不到该事件")
        return
    print("标题:", ev.get("title"), "| gameId:", ev.get("gameId"))
    print("标签:", json.dumps([{"id": t.get("id"), "slug": t.get("slug"), "label": t.get("label")} for t in ev.get("tags", [])], ensure_ascii=False))
    print("球队:", json.dumps(ev.get("teams"), ensure_ascii=False))
    comps = [c for c in [g.event_by_slug(args.slug + "-more-markets")] if c]
    game = build_game("BL1" if args.slug.startswith("bun") else "BL2", ev, comps)
    if game:
        for t in game.tokens:
            print(f"{t.sports_market_type:<22} {t.outcome:<28} → {t.spec.label(game.home, game.away)}")
        if game.skipped:
            print("未建模的市场:", game.skipped)


if __name__ == "__main__":
    main()
