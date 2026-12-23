"""calcio_edge：意甲 / 意乙比分模型 + Polymarket 定价与下注原型。

核心思路：为每场比赛估计一张比分概率矩阵 P[i, j]（主队 i 球、客队 j 球，常规时间），
胜平负、让球、总进球大小、单队大小、双进五类盘口全部从这一张矩阵推导。
"""

__version__ = "0.1.0"

try:
    import polybeta  # noqa: F401  （共用规则；装过 poly-beta 或从 poly 命令进来时已经能找到）
except ModuleNotFoundError:     # 直接在本目录运行脚本、又没装 poly-beta：从仓库里找
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[3] / "src"))
