"""cenir.log: what is printed is shown in the terminal AND written to a .log file (log_to, @logged), or kept as a text (capture_prints)."""
import io
import sys
from pathlib import Path

import pytest

# the things to test
from cenir.command import run_command
from cenir.log     import capture_prints, colored, log_to, logged, prefix_prints


class TestLogTo:

    def test_terminal_false(self, tmp_path, capsys):
        """In the file only: print, errors (stderr), and the output of a command."""
        with log_to(tmp_path / "a.log", terminal=False):
            print("hello")
            print("oops", file=sys.stderr)
            run_command("echo hi")
        assert (tmp_path / "a.log").read_text() == "hello\noops\n$ echo hi\nhi\n"
        assert capsys.readouterr()              == ("", "")

    def test_terminal_false_nested(self, tmp_path):
        """Not in the log around it either: this log has what the terminal shows."""
        with log_to(tmp_path / "all.log"):
            print("one")
            with log_to(tmp_path / "two.log", terminal=False):
                print("two")
        assert (tmp_path / "all.log").read_text() == "one\n"
        assert (tmp_path / "two.log").read_text() == "two\n"

    def test_print_in_the_terminal_and_in_the_file(self, tmp_path, capsys):
        """The errors (stderr) too."""
        with log_to(tmp_path / "a.log"):
            print("hello")
            print("oops", file=sys.stderr)
        assert capsys.readouterr()              == ("hello\n", "oops\n")
        assert (tmp_path / "a.log").read_text() == "hello\noops\n"

    def test_progress_line(self, tmp_path, capsys):
        r"""A line written again on itself, with "\r": only its last state in the file."""
        with log_to(tmp_path / "a.log"):
            print(" 1%", end="\r")
            print(" 2%", end="\r")
            print(" 3%")
        assert capsys.readouterr().out          == " 1%\r 2%\r 3%\n"
        assert (tmp_path / "a.log").read_text() == " 3%\n"

    def test_progress_line_finished_by_a_line_break(self, tmp_path):
        """The line break alone replaces nothing: the last state is kept."""
        with log_to(tmp_path / "a.log"):
            print(" 99%", end="\r")
            print("100%", end="\r")
            print()
            print("done")
        assert (tmp_path / "a.log").read_text() == "100%\ndone\n"

    def test_progress_line_stopped(self, tmp_path):
        """Nothing printed after it: the last state is kept."""
        with log_to(tmp_path / "a.log"):
            print(" 1%", end="\r")
            print(" 2%", end="\r")
        assert (tmp_path / "a.log").read_text() == " 2%"

    def test_append(self, tmp_path):
        (tmp_path / "a.log").write_text("old\n")
        with log_to(tmp_path / "a.log", append=True):
            print("new")
        assert (tmp_path / "a.log").read_text() == "old\nnew\n"

    def test_written_again_by_default(self, tmp_path):
        (tmp_path / "a.log").write_text("old\n")
        with log_to(tmp_path / "a.log"):
            print("new")
        assert (tmp_path / "a.log").read_text() == "new\n"

    def test_the_folder_is_created(self, tmp_path):
        with log_to(tmp_path / "logs" / "sub1" / "a.log"):
            print("hello")
        assert (tmp_path / "logs" / "sub1" / "a.log").read_text() == "hello\n"

    def test_a_str_path(self, tmp_path):
        with log_to(str(tmp_path / "a.log")):
            print("hello")
        assert (tmp_path / "a.log").read_text() == "hello\n"

    def test_after_the_with_not_logged(self, tmp_path):
        with log_to(tmp_path / "a.log"):
            print("in")
        print("out")
        assert (tmp_path / "a.log").read_text() == "in\n"

    def test_nested(self, tmp_path):
        """A print goes to every open log."""
        with log_to(tmp_path / "all.log"):
            print("one")
            with log_to(tmp_path / "two.log"):
                print("two")
        assert (tmp_path / "all.log").read_text() == "one\ntwo\n"
        assert (tmp_path / "two.log").read_text() == "two\n"

    def test_written_as_it_comes(self, tmp_path):
        """Each line is in the file at once (`tail -f` follows it), not only at the end."""
        with log_to(tmp_path / "a.log"):
            print("first")
            assert (tmp_path / "a.log").read_text() == "first\n"

    def test_an_exception_closes_the_log(self, tmp_path):
        with pytest.raises(ValueError, match="oops"):
            print_then_raise(tmp_path / "a.log")
        print("after")
        assert (tmp_path / "a.log").read_text() == "before\n"


class TestLogged:

    def test_log_file_by_keyword(self, tmp_path, capsys):
        assert preprocess("sub1", log_file=tmp_path / "a.log") == "sub1 done"
        assert (tmp_path / "a.log").read_text() == "preprocess sub1\n"
        assert capsys.readouterr().out          == "preprocess sub1\n"

    def test_log_file_by_position(self, tmp_path):
        preprocess("sub1", tmp_path / "a.log")
        assert (tmp_path / "a.log").read_text() == "preprocess sub1\n"

    def test_no_log_file(self, tmp_path, capsys):
        assert preprocess("sub1") == "sub1 done"
        assert capsys.readouterr().out == "preprocess sub1\n"
        assert list(tmp_path.iterdir()) == []

    def test_function_identity_kept(self):
        assert preprocess.__name__ == "preprocess"
        assert preprocess.__doc__  == "Prints, gives a text."

    def test_a_function_without_log_file_raises(self):
        with pytest.raises(TypeError, match="needs a parameter `log_file"):
            @logged
            def no_log_file(subject: str) -> None:
                pass


class TestCapturePrints:

    def test_shown_and_kept(self, capsys):
        with capture_prints() as captured:
            print("hello")
            print("oops", file=sys.stderr)
        assert captured.getvalue() == "hello\noops\n"
        assert capsys.readouterr() == ("hello\n", "oops\n")

    def test_after_the_with_not_kept(self):
        with capture_prints() as captured:
            print("in")
        print("out")
        assert captured.getvalue() == "in\n"


class TestPrefixPrints:

    def test_each_line_starts_with_the_prefix(self, capsys):
        """The errors (stderr) and the empty lines too."""
        with prefix_prints("| "):
            print("one\n\ntwo")
            print("oops", file=sys.stderr)
        assert capsys.readouterr() == ("| one\n| \n| two\n", "| oops\n")

    def test_one_line_in_several_prints(self, capsys):
        """One prefix per line, not per print."""
        with prefix_prints("| "):
            print("one, ", end="")
            print("two")
        assert capsys.readouterr().out == "| one, two\n"

    def test_last_line_is_finished(self, capsys):
        with prefix_prints("| "):
            print("one", end="")
        print("two")
        assert capsys.readouterr().out == "| one\ntwo\n"

    def test_progress_line(self, capsys):
        r"""Written again on itself, with "\r": the prefix too."""
        with prefix_prints("| "):
            print(" 1%", end="\r")
            print(" 2%")
        assert capsys.readouterr().out == "|  1%\r|  2%\n"

    def test_progress_line_is_finished(self, capsys):
        """Stopped at 1%: the next print does not erase it."""
        with prefix_prints("| "):
            print(" 1%", end="\r")
        print("two")
        assert capsys.readouterr().out == "|  1%\r\ntwo\n"

    def test_nested(self, capsys):
        with prefix_prints("a "), prefix_prints("b "):
            print("one\ntwo")
        assert capsys.readouterr().out == "a b one\na b two\n"

    def test_not_in_a_log_inside(self, tmp_path):
        """Only what is shown has the prefix."""
        with prefix_prints("| "), log_to(tmp_path / "a.log"):
            print("hello")
        assert (tmp_path / "a.log").read_text() == "hello\n"


class TestColored:

    def test_in_a_terminal(self, monkeypatch):
        monkeypatch.setattr(sys, "stdout", FakeTerminal())
        assert colored("done", "green") == "\033[32mdone\033[0m"

    def test_not_in_a_terminal(self, monkeypatch):
        """e.g. a job: its output goes to a file."""
        monkeypatch.setattr(sys, "stdout", io.StringIO())
        assert colored("done", "green") == "done"

    def test_in_the_terminal_but_not_in_the_file(self, tmp_path, monkeypatch):
        terminal = FakeTerminal()
        monkeypatch.setattr(sys, "stdout", terminal)
        with log_to(tmp_path / "a.log"):
            print(colored("done", "green"))
        assert terminal.getvalue()              == "\033[32mdone\033[0m\n"
        assert (tmp_path / "a.log").read_text() == "done\n"

    def test_with_a_prefix(self, monkeypatch):
        terminal = FakeTerminal()
        monkeypatch.setattr(sys, "stdout", terminal)
        with prefix_prints("| "):
            print(colored("done", "green"))
        assert terminal.getvalue() == "| \033[32mdone\033[0m\n"


# --- helpers --------------------------------------------------------------------------------------

class FakeTerminal(io.StringIO):
    """A text stream that says it is a real terminal."""

    def isatty(self) -> bool:
        return True


@logged
def preprocess(subject: str, log_file: str | Path | None = None) -> str:
    """Prints, gives a text."""
    print(f"preprocess {subject}")
    return f"{subject} done"


def print_then_raise(log_file: Path) -> None:
    with log_to(log_file):
        print("before")
        raise ValueError("oops")
