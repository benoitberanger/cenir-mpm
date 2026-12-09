"""The >>> examples in the docstrings print what they claim."""
import doctest

from fake_session import make_session

# the thing to test
import cenir.path.pathlist


def test_pathlist_examples(tmp_path, monkeypatch):
    """Runs every >>> example of cenir.path.pathlist ; a failing one is shown in the pytest output.
    Section 5 of help(PathList) searches `data/sub1`: it is the fake session (fake_session.py), written here."""
    sub1 = make_session(tmp_path / "data" / "sub1")
    (sub1 / "S13_MPM_PDw" / "S13_MPM_PDw_e6_ph.json").unlink()  # the missing sidecar shown in the doc
    monkeypatch.chdir(tmp_path)                                 # so the relative "data/sub1" is found ; restored after the test

    result = doctest.testmod(cenir.path.pathlist)
    assert result.attempted >  0  # the examples were found (not silently skipped)
    assert result.failed    == 0
