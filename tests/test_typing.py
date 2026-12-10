"""Static typing of the package, checked with mypy: what the IDE shows (completion, hover, errors).

mypy settings are in pyproject.toml, [tool.mypy] (strict mode).
mypy is in the `dev` dependency group: `pip install --group dev`.
"""
from pathlib import Path

import pytest

mypy_api = pytest.importorskip("mypy.api")

ROOT = Path(__file__).parent.parent


def test_package_is_typed():
    """The `py.typed` marker tells IDEs and type checkers that the package has type hints.
    Without it, everything from `cenir` is seen as `Any` (no checks)."""
    assert (ROOT / "src" / "cenir" / "py.typed").is_file()


def test_package_passes_strict_mypy():
    assert run_mypy(ROOT / "src" / "cenir") == ""


def test_typical_usage():
    """tests/typing_usage.py : the types the IDE shows, and the errors it must show."""
    assert run_mypy(ROOT / "tests" / "typing_usage.py") == ""


# --- helpers --------------------------------------------------------------------------------------

def run_mypy(*files: Path) -> str:
    """Run mypy on `files` with the project settings; return its report (empty when there is no error)."""
    stdout, stderr, status = mypy_api.run(["--config-file", str(ROOT / "pyproject.toml"), *map(str, files)])
    return "" if status == 0 else stdout + stderr
