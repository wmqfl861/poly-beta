"""德甲 / 德乙比赛预测、在 Polymarket 上比价（只出建议，不下单）。"""

# 规则版本：纸面记录和模拟账户每一行的 ruleset 列。会改变线上概率或选单方式的上线，要把它加 1，
# 汇总里按版本分别给注数和收益率（审核方案 4.4）。
#   1 = 2026-12-14 及以前（订单簿在读新闻之前取）
#   2 = 2026-12-14 第一批修复上线：读完新闻后重取订单簿再记账（F3）；CLV 只认有效的收盘报价（F1）；
#       特征模型退回 DC 时不记账（F11）；开球后 105 分钟才结算（F13）
#   3 = 第二批修复上线（12-21 结算之后）。会改变线上概率或选单的：
#       - F7：新闻要明确写「可出场」、把握度 ≥ 0.7（adjustments.news.clear_min_certainty）才清掉 LigaInsider / 手工的缺阵；
#         不够格的「可出场」只让新闻这边不记缺阵
#       - F6 / F8：读新闻按文章缓存、提示词加边界（EXTRACT_VERSION 3，上线后全部重读一次）；球员名必须出现在文章里；
#         「2-3」、90 这类字段不再让整条事件被拒；没有发布时间的联赛级 feed 文章不再进来
#       - F12：欧战赛程改用 OpenLigaDB（踢完的也在），「休息不足 3.5 天，λ 降 1.5%」在开球前 24 / 1 小时的扫描里也生效
#         （以前欧战一踢完就从 The Odds API /events 里消失，这层修正只在 72 小时扫描里有）
#       - F14：Polymarket 显示已经开球的比赛不再比价；主客方向判断不了的比赛、题目里的线和 line 字段对不上的盘口跳过
RULESET = 3

try:
    import polybeta  # noqa: F401  （共用规则；装过 poly-beta 或从 poly 命令进来时已经能找到）
except ModuleNotFoundError:     # 直接在本目录运行脚本、又没装 poly-beta：从仓库里找
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[3] / "src"))
