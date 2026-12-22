"""lab/ 脚本共用的路径（审计 WP-21）：一律相对仓库根目录，不再写死 /home/claude/run。
在任何目录下运行 `python lab/<脚本>.py` 都读写 <仓库>/data/ 与 <仓库>/config.yaml。"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
