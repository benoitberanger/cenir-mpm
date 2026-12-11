"""Fixtures shared by all test files (pytest finds them here, no import needed)."""
from pathlib import Path

import pytest

from fake_session import make_bids_session, make_session

# typing_usage.py is only read by mypy (tests/test_typing.py), never run:
# with `pytest --doctest-modules`, pytest would import it and run its code (on paths that do not exist).
collect_ignore = ["typing_usage.py"]


@pytest.fixture
def session(tmp_path: Path) -> Path:
    """The fake MRI session described in fake_session.py, written in a temp dir. Fresh for each test."""
    return make_session(tmp_path / "session")


@pytest.fixture
def bids_session(tmp_path: Path) -> Path:
    """The fake BIDS subject described in fake_session.py, written in a temp dir. Fresh for each test."""
    return make_bids_session(tmp_path / "bids")

