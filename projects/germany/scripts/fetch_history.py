"""下载 football-data.co.uk 的德甲/德乙历史 CSV 到 data/raw/。

    python scripts/fetch_history.py --seasons 2019 2020 2021 2022 2023 2024 2025 2026
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blpoly.data.football_data_uk import load_history  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="+", type=int, default=list(range(2019, 2027)))
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()
    df = load_history(("D1", "D2"), args.seasons, args.out, refresh_current=True)
    print(df.groupby(["league", "season"]).size().to_string())
    cols = [c for c in ("hs", "hst", "hy", "hr", "PSCH", "PC>2.5") if c in df.columns]
    print("可用的关键列：", cols)


if __name__ == "__main__":
    main()
