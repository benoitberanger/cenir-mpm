import cenir
from cenir.path import PathList


def test_version():
    assert isinstance(cenir.__version__, str)
    assert cenir.__version__


def test_pathlist_exists():
    assert isinstance(PathList, type)
