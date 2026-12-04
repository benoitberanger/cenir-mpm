"""The >>> examples in the docstrings print what they claim."""
import doctest

# the thing to test
import cenir.path


def test_path_examples():
    """Runs every >>> example of cenir.path ; a failing one is shown in the pytest output."""
    result = doctest.testmod(cenir.path)
    assert result.attempted >  0  # the examples were found (not silently skipped)
    assert result.failed    == 0
