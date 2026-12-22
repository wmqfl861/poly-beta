#!/usr/bin/env python3
"""poly-beta 的入口：不安装也能用，在仓库根目录运行 ``python poly.py <项目> <命令...>``。

安装后（``pip install -e .``）同样的命令是 ``poly <项目> <命令...>``。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from polybeta.cli import entry  # noqa: E402

if __name__ == "__main__":
    entry()
