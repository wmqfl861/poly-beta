"""法甲/法乙 × Polymarket 预测与下注工具。"""
__version__ = "1.1.0"

# 前向账本的样本编号：会改变选单、概率或结算的改动就换一个。账本报表默认只统计当前样本，旧样本用 ledger --sample all 看。
# 2026-12-23：修正层缺失时不再悄悄换模型出信号、订单簿取不到时不再覆盖上一轮，并记下每一笔用的是哪份代码和模型。
SAMPLE_ID = "2026-12-23"

try:
    import polybeta  # noqa: F401  （共用规则；装过 poly-beta 或从 poly 命令进来时已经能找到）
except ModuleNotFoundError:     # 直接在本目录运行脚本、又没装 poly-beta：从仓库里找
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[3] / "src"))
