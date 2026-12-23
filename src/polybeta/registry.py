"""Every project in poly-beta: where it lives, how its own command line is started.

Each project keeps its own code, tests and docs under ``projects/<key>/``. What
poly-beta adds on top is one entry point (``poly``), one install, one ``.env`` and one
test command. A forward test counts only while the code that made its forecasts stays
the same, so a change to a project says which sample it ends and which one it starts
(``sample`` below, ``docs/samples.md``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# The repository: poly-beta is installed editable (pip install -e .), so this file
# stays in src/polybeta/. POLY_BETA_ROOT points elsewhere when it is not.
ROOT = Path(os.environ.get("POLY_BETA_ROOT") or Path(__file__).resolve().parents[2])
PROJECTS_DIR = ROOT / "projects"


@dataclass(frozen=True)
class Project:
    key: str
    """Directory name under ``projects/`` and the first word after ``poly``."""
    name: str
    """Chinese display name."""
    leagues: tuple[str, ...]
    aliases: tuple[str, ...]
    """Other words that select this project (league names and codes)."""
    entry: tuple[str, ...]
    """Arguments after ``python`` that start the project's own command line,
    run from the project's directory: ``("-m", "nbapoly")`` or ``("main.py",)``."""
    marker: str
    """A path, relative to the project's directory, that exists once its code is in."""
    source: str
    """Where the code came from."""
    python_paths: tuple[str, ...] = ("src",)
    """Directories (relative to the project's directory) put on PYTHONPATH."""
    tests: str = "tests"
    shortcuts: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """``poly <key> <shortcut> ...`` runs these instead of the entry, e.g. a scheduled
    script: the arguments after the shortcut follow the command."""
    live_words: tuple[str, ...] = ()
    """Arguments that would make this project's own command line trade for real
    (on top of the words every project shares, see ``safety.py``)."""
    requires: tuple[str, ...] = ()
    """Modules it imports at start; ``poly doctor`` says which are missing."""
    keep: tuple[str, ...] = ()
    """Data files that ``poly import`` brings in all the same, as patterns relative to
    the project (its tests or its registered forward test read them)."""
    leave: tuple[str, ...] = ()
    """Files of its package that ``poly import`` leaves out, as patterns: what the
    packaging added beside the project's own files (audits, ledgers, fitted models)."""
    defaults: dict[str, str] = field(default_factory=dict)
    """Environment variables, not keys, that its registered runs and tests rely on."""
    settings: bool = False
    """Whether ``settings/<key>.yaml`` holds the settings its forward test runs with;
    ``poly setup`` copies it to the project's ``config.yaml``."""
    sample: str = ""
    """The forward-test sample its code belongs to, and what starts another one
    (shown by ``poly verify``)."""

    @property
    def path(self) -> Path:
        return PROJECTS_DIR / self.key

    @property
    def present(self) -> bool:
        return (self.path / self.marker).exists()


PROJECTS: tuple[Project, ...] = (
    Project(
        key="nba",
        name="NBA",
        leagues=("NBA",),
        aliases=("nba-poly", "nbapoly", "basketball", "篮球"),
        entry=("-m", "nbapoly"),
        marker="src/nbapoly/__init__.py",
        source="github.com/wmqfl861/nba-poly 分支 claude/updates @ 397f3ec（2026-12-22，含 PR 16、PR 17），之后在 poly-beta 里改",
        shortcuts={
            "routine": ("bash", "scripts/routine_scan.sh"),
            "demo": ("python", "examples/offline_demo.py"),
        },
        requires=("numpy", "requests", "pdfplumber"),
        sample="own-model、players、news-morale 三个登记的检验到 2027-02-08 判定；"
        "改登记文件点名的常数、规则或记录时刻（docs/preregistration/）就换一份样本",
    ),
    Project(
        key="england",
        name="英超 / 英冠",
        leagues=("英超 EPL", "英冠 ELC"),
        aliases=("epl", "elc", "premier-league", "championship", "engpoly", "英超", "英冠"),
        entry=("-m", "engpoly.cli"),
        marker="engpoly/__init__.py",
        source="england-soccer-poly_d7b7af2.zip（2026-12-22 打包，提交 d7b7af2，指纹 1.1.0+faa3877739）",
        python_paths=(".",),
        live_words=("live-check",),
        requires=(
            "numpy",
            "scipy",
            "pandas",
            "requests",
            "yaml",
            "dotenv",
            "pydantic",
            "click",
            "bs4",
            "lxml",
        ),
        keep=("data/.keep", "data/research/**"),
        leave=("IMPORT_INFO.md",),
        # Without it the registered base+adj configuration hashes to something else.
        defaults={"LLM_MODEL": "glm-5.3-flash"},
        sample="engpoly.__version__ = 1.2.0；会改变预测的改动升一版，旧版本的影子记录不混进来评估",
    ),
    Project(
        key="spain",
        name="西甲 / 西乙",
        leagues=("西甲 LaLiga", "西乙 Segunda"),
        aliases=("laliga", "segunda", "laliga-poly", "lpoly", "西甲", "西乙"),
        entry=("main.py",),
        marker="main.py",
        source="laliga_poly_soccer-import-laliga_20261222.zip（代码最后改于 2026-12-15，规则 s1214）",
        python_paths=(".",),
        requires=(
            "numpy",
            "scipy",
            "pandas",
            "requests",
            "yaml",
            "lxml",
            "bs4",
            "dateutil",
            "pypdf",
        ),
        leave=("IMPORT_NOTES.md", "SHA256SUMS", "docs/audit/**", "forward_test/**"),
        settings=True,
        sample="betting.strategy = s1223；会改变选单或结算的改动换一个编号",
    ),
    Project(
        key="germany",
        name="德甲 / 德乙",
        leagues=("德甲 BL1", "德乙 BL2"),
        aliases=("bundesliga", "bl1", "bl2", "blpoly", "德甲", "德乙"),
        entry=("scripts/run_matchday.py",),
        marker="blpoly/__init__.py",
        source="bundesliga-polymarket_d1729f6.zip（提交 d1729f6，2026-12-21，RULESET 3）",
        python_paths=(".",),
        shortcuts={
            "settle": ("python", "scripts/paper_settle.py"),
            "fetch": ("python", "scripts/fetch_history.py"),
            "keys": ("python", "scripts/check_keys.py"),
            "backtest": ("python", "scripts/backtest.py"),
            "demo": ("python", "scripts/demo_offline.py"),
        },
        requires=(
            "numpy",
            "scipy",
            "pandas",
            "requests",
            "yaml",
            "pydantic",
            "dotenv",
            "lxml",
            "bs4",
            "sklearn",
        ),
        keep=("data/manual/**",),
        settings=True,
        sample="blpoly/paper.py 的 RULESET；改规则或结算就加一",
    ),
    Project(
        key="italy",
        name="意甲 / 意乙",
        leagues=("意甲 Serie A", "意乙 Serie B"),
        aliases=("serie-a", "serie-b", "seriea", "calcio", "calcio-edge", "意甲", "意乙"),
        entry=("-m", "calcio_edge.cli"),
        marker="calcio_edge/cli.py",
        source="calcio_edge_serie-a-b_20261222.zip（2026-12-22 打包，RULE_GEN v2）",
        python_paths=(".",),
        requires=("numpy", "scipy", "pandas", "requests", "pydantic"),
        keep=("data/calibration.json", "data/pm_combo.json"),
        leave=("IMPORT_NOTES.md", "SHA256SUMS", "docs/**"),
        # Its own server had both set. OpenBLAS picks other kernels otherwise, which moves
        # probabilities by some 5e-10 and fails the byte-for-byte comparison with v1.
        defaults={"OPENBLAS_CORETYPE": "Haswell", "OPENBLAS_NUM_THREADS": "1"},
        sample="账本里的规则名（RULE_GEN v2）；改门槛、时段或仓位就换名字",
    ),
    Project(
        key="france",
        name="法甲 / 法乙",
        leagues=("法甲 Ligue 1", "法乙 Ligue 2"),
        aliases=(
            "ligue1",
            "ligue2",
            "ligue-1",
            "ligue-2",
            "ligue-poly",
            "ligue_poly",
            "法甲",
            "法乙",
        ),
        entry=("-m", "ligue_poly"),
        marker="ligue_poly/__init__.py",
        source="soccer-import-france-ligue1-ligue2.zip（提交 46327f4，2026-12-14）",
        python_paths=(".",),
        requires=("numpy", "scipy", "pandas", "requests", "yaml", "sklearn"),
        leave=("IMPORT.md", "MANIFEST.sha256", "docs/AUDIT_PLAN.md", "forward_test/**"),
        settings=True,
        sample="ligue_poly.SAMPLE_ID = 2026-12-23；ledger 默认只算当前样本，--sample all 看全部",
    ),
    Project(
        key="soccer",
        name="足球（十个联赛，从市场价出发）",
        leagues=("英超", "英冠", "西甲", "西乙", "德甲", "德乙", "意甲", "意乙", "法甲", "法乙"),
        aliases=("football", "polysoccer", "anchor", "足球"),
        entry=("-m", "polysoccer"),
        marker="polysoccer/__init__.py",
        source="2026-12-23 在 poly-beta 里新写，用共用规则 polybeta.core",
        python_paths=(".",),
        requires=("numpy", "requests"),
        sample="polysoccer.VERSION = anchor-1；会改变价格、下注或结算的改动换一个编号，report 只算一个编号",
    ),
)


def find(word: str) -> Project | None:
    """The project a word selects: its key or one of its aliases, any case."""
    low = word.strip().lower()
    for project in PROJECTS:
        if low == project.key or low in (a.lower() for a in project.aliases):
            return project
    return None
