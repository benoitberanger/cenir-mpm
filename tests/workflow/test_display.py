"""format_duration: a duration as a short text. The titles and the messages of the steps are tested in test_workflow.py, with run()."""
import pytest

# the thing to test
from cenir.workflow.display import format_duration


class TestFormatDuration:

    @pytest.mark.parametrize(("seconds", "text"), [
        (   0.2, "0 s"            ),
        (  42.5, "42 s"           ),
        (  59.8, "1 min 00 s"     ),
        ( 185  , "3 min 05 s"     ),
        (3725  , "1 h 02 min 05 s"),
    ])
    def test_text(self, seconds, text):
        assert format_duration(seconds) == text
