"""Fixtures shared by all test files (pytest finds them here, no import needed)."""
from pathlib import Path

import pytest

from fake_session import make_session


@pytest.fixture
def session(tmp_path: Path) -> Path:
    """The fake MRI session described in fake_session.py, written in a temp dir. Fresh for each test."""
    return make_session(tmp_path / "session")
