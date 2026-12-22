"""跑衍生盘检验（用临时库，不碰 data/engpoly.db）。"""
import logging
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engpoly.config import load_settings
from engpoly.runner import Context
from engpoly.storage import DB
from engpoly.research import derivatives

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
tmp = Path(tempfile.mkdtemp(prefix="deriv_")) / "tmp.db"
ctx = Context(cfg=load_settings(None), db=DB(tmp))
res = derivatives.run_derivatives(ctx)
print(res["summary"])
