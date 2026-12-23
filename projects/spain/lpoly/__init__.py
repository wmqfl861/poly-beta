"""lpoly：西甲 / 西乙 比分模型 + AI 新闻 + Polymarket 下注工具。"""

__version__ = "0.1.0"

try:
    import polybeta  # noqa: F401  （共用规则；装过 poly-beta 或从 poly 命令进来时已经能找到）
except ModuleNotFoundError:     # 直接在本目录运行脚本、又没装 poly-beta：从仓库里找
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[3] / "src"))
