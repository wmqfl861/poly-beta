import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture
def store():
    from polysoccer.store import Store

    kept = Store(":memory:")
    yield kept
    kept.close()
