"""Every project in poly-beta: where it lives, how its own command line is started.

Each project keeps its own code, tests and docs under ``projects/<key>/`` exactly as
it was developed (several have registered forward tests whose code is frozen, so
their insides are not rewritten here). What poly-beta adds on top is one entry
point (``poly``), one install, one ``.env`` and one test command.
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
    frozen: str = ""
    """What must not change, and until when (shown by ``poly verify``)."""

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
        source="github.com/wmqfl861/nba-poly 分支 claude/updates @ 14c76bb（2026-12-16），加上 PR 16 @ 273b665（2026-12-18，在 nba-poly 里还没合并）",
        shortcuts={
            "routine": ("bash", "scripts/routine_scan.sh"),
            "demo": ("python", "examples/offline_demo.py"),
        },
        requires=("numpy", "requests", "pdfplumber"),
        frozen="own-model、players、news-morale 三个登记的检验到 2027-02-08 判定，"
        "之前不改登记文件点名的常数、规则和记录时刻（docs/preregistration/）",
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
        frozen="D 段前向检验按代码指纹和配置哈希认样本：engpoly/model、ai、data、research/shadow.py、"
        "runner 里和预测有关的函数，以及 config 的 model、market、betting 等段都不能改（docs/D段登记.md）",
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
        frozen="模拟盘规则 s1214：模型和规则参数不改，改了就另起规则名重新计（评估口径约需 950 笔）",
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
        frozen="纸面记录按 RULESET 计样本，现行做法是用户定的规则，不经同意不改（转正要过 50 注和 200 注两关）",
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
        frozen="纸面账本按规则名计样本：RULE_GEN 开关、门槛、时段和仓位都不改（50 / 100 / 200 个盘口的检查点）",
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
        frozen="前向账本三种口径并行，满 150 注才定主口径：模型、risk 段和白名单不改",
    ),
)


def find(word: str) -> Project | None:
    """The project a word selects: its key or one of its aliases, any case."""
    low = word.strip().lower()
    for project in PROJECTS:
        if low == project.key or low in (a.lower() for a in project.aliases):
            return project
    return None
