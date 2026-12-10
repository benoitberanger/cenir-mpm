"""PathList has ALL the members of pathlib.Path, with the same parameters.

Path changes with the Python version: these tests say what to add to / change in PathList after an upgrade.
The behaviour of each method is tested in test_methods.py.
"""
import inspect
from pathlib import Path

import pytest

# the thing to test
from cenir.path import PathList


# Above the tests, not with the helpers at the bottom: @pytest.mark.parametrize uses them when the file is imported.

# Public members of Path (for the Python running the tests) that PathList does NOT have, on purpose.
PATH_NOT_ON_A_LIST = {
    "cwd", "home",        # class methods: no path needed
    "open",               # one file at a time, in a `with` block
    "link_to", "lchmod",  # deprecated
}
PATH_MEMBERS = sorted(name for name in dir(Path) if not name.startswith("_") and name not in PATH_NOT_ON_A_LIST)


def _is_property(cls: type, name: str) -> bool:
    return isinstance(inspect.getattr_static(cls, name), property)


class TestCoversPath:
    """PathList has the same properties and methods as Path, with the same parameters.

    Path changes with the Python version (new methods, new parameters, removed ones).
    If one of these tests fails after a Python upgrade, it says what to add to / change in PathList.
    A member that makes no sense on a list goes in PATH_NOT_ON_A_LIST instead."""

    def test_no_missing_member(self):
        """Every public member of Path exists in PathList (except PATH_NOT_ON_A_LIST)."""
        missing = [name for name in PATH_MEMBERS if not hasattr(PathList, name)]
        assert missing == []

    @pytest.mark.parametrize("name", PATH_MEMBERS)
    def test_same_kind(self, name):
        """A Path property is a PathList property, a Path method is a PathList method:
        `pl.name` like `path.name`, `pl.exists()` like `path.exists()`."""
        assert _is_property(PathList, name) == _is_property(Path, name)

    @pytest.mark.parametrize("name", [name for name in PATH_MEMBERS if not _is_property(Path, name)])
    def test_same_parameters(self, name):
        """Each method takes the same parameters as in Path: same names, same kinds, same defaults."""
        assert _parameters(PathList, name) == _parameters(Path, name)


# --- helpers --------------------------------------------------------------------------------------

def _parameters(cls: type, name: str) -> list[tuple]:
    """(name, kind, default) of each parameter of the method `cls.name`."""
    params = inspect.signature(getattr(cls, name)).parameters.values()
    return [(p.name, p.kind.name, p.default) for p in params]
