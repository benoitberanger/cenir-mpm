"""cenir.log: what is printed is shown in the terminal AND written to a .log file (log_to, @logged), or kept as a text (capture_prints)."""
import sys
from pathlib import Path

import pytest

# the things to test
from cenir.command import run_command
from cenir.log     import capture_prints, log_to, logged
from cenir.path    import PathList


class TestLogTo:

    def test_terminal_false(self, tmp_path, capsys):
        """In the file only: print, errors (stderr), and the output of a command."""
        with log_to(tmp_path / "a.log", terminal=False):
            print("hello")
            print("oops", file=sys.stderr)
            run_command("echo hi")
        print("after")
        assert (tmp_path / "a.log").read_text() == "hello\noops\n$ echo hi\nhi\n"
        assert capsys.readouterr() == ("after\n", "")

    def test_terminal_false_append(self, tmp_path, capsys):
        (tmp_path / "a.log").write_text("old\n")
        with log_to(tmp_path / "a.log", terminal=False, append=True):
            print("new")
        assert (tmp_path / "a.log").read_text() == "old\nnew\n"
        assert capsys.readouterr().out == ""

    def test_terminal_false_nested(self, tmp_path):
        """Not in the log around it either: this log has what the terminal shows."""
        with log_to(tmp_path / "all.log"):
            print("one")
            with log_to(tmp_path / "two.log", terminal=False):
                print("two")
        assert (tmp_path / "all.log").read_text() == "one\n"
        assert (tmp_path / "two.log").read_text() == "two\n"

    def test_print_in_the_terminal_and_in_the_file(self, tmp_path, capsys):
        with log_to(tmp_path / "a.log"):
            print("hello")
        assert capsys.readouterr().out          == "hello\n"
        assert (tmp_path / "a.log").read_text() == "hello\n"

    def test_a_command_with_its_command_line(self, tmp_path):
        with log_to(tmp_path / "a.log"):
            run_command("echo hello")
        assert (tmp_path / "a.log").read_text() == "$ echo hello\nhello\n"

    def test_path_list_run(self, tmp_path):
        """PathList.run has no log_file parameter: log_to() does it."""
        with log_to(tmp_path / "a.log"):
            PathList(["/data/a", "/data/b"]).run("echo hello", each=True)
        assert (tmp_path / "a.log").read_text() == ("$ echo hello /data/a\n" "hello /data/a\n"
                                                    "$ echo hello /data/b\n" "hello /data/b\n")

    def test_stderr_is_logged(self, tmp_path, capsys):
        with log_to(tmp_path / "a.log"):
            print("oops", file=sys.stderr)
        assert capsys.readouterr().err          == "oops\n"
        assert (tmp_path / "a.log").read_text() == "oops\n"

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

    def test_nested(self, tmp_path):
        """A print goes to every open log."""
        with log_to(tmp_path / "all.log"):
            print("one")
            with log_to(tmp_path / "two.log"):
                print("two")
        assert (tmp_path / "all.log").read_text() == "one\ntwo\n"
        assert (tmp_path / "two.log").read_text() == "two\n"

    def test_after_the_with_not_logged(self, tmp_path):
        with log_to(tmp_path / "a.log"):
            print("in")
        print("out")
        assert (tmp_path / "a.log").read_text() == "in\n"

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

    def test_written_again(self, tmp_path):
        preprocess("sub1", log_file=tmp_path / "a.log")
        preprocess("sub2", log_file=tmp_path / "a.log")
        assert (tmp_path / "a.log").read_text() == "preprocess sub2\n"  # the last call only

    def test_no_log_file(self, tmp_path, capsys):
        assert preprocess("sub1") == "sub1 done"
        assert capsys.readouterr().out == "preprocess sub1\n"
        assert list(tmp_path.iterdir()) == []

    def test_name_and_docstring_kept(self):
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
        screen = capsys.readouterr()
        assert screen.out == "hello\n"
        assert screen.err == "oops\n"

    def test_after_the_with_not_kept(self):
        with capture_prints() as captured:
            print("in")
        print("out")
        assert captured.getvalue() == "in\n"


# --- helpers --------------------------------------------------------------------------------------

@logged
def preprocess(subject: str, log_file: str | Path | None = None) -> str:
    """Prints, gives a text."""
    print(f"preprocess {subject}")
    return f"{subject} done"


def print_then_raise(log_file: Path) -> None:
    with log_to(log_file):
        print("before")
        raise ValueError("oops")
