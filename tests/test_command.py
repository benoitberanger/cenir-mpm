"""run_command(): prints the command line and its output, gives the exit code and the log."""
import shlex

import pytest

# the thing to test
from cenir.command import RunResult, run_command


class TestRunCommand:

    def test_success_gives_0_and_the_log(self, capsys):
        """The output is printed as it comes, AND given back in the log (without the command line)."""
        assert run_command(["echo", "hello world"]) == RunResult(exit_code=0, log="hello world\n")
        assert capsys.readouterr().out == "$ echo 'hello world'\nhello world\n"

    def test_command_not_printed(self, capsys):
        """print_command=False: the output only."""
        assert run_command(["echo", "hello"], print_command=False) == RunResult(exit_code=0, log="hello\n")
        assert capsys.readouterr().out == "hello\n"

    def test_unpack(self):
        exit_code, log = run_command(["echo", "hello"])
        assert exit_code == 0
        assert log       == "hello\n"

    def test_no_output_gives_an_empty_log(self):
        assert run_command(["true"]) == RunResult(exit_code=0, log="")

    def test_failure_gives_the_exit_code(self, capsys):
        """A failure is not an error here: the caller decides (PathList.run ignores it, Workflow.run writes it in the log)."""
        result = run_command(["bash", "-c", "echo hello; echo oops >&2; exit 3"])
        assert result.exit_code == 3
        assert result.log       == "hello\noops\n"  # stderr with the normal output, in order
        assert capsys.readouterr().out.endswith("oops\n")

    def test_command_not_found(self):
        with pytest.raises(FileNotFoundError):
            run_command(["no_such_command_xyz"])


class TestRunCommandLine:
    """The command as ONE str: split like a shell does, then run like a list."""

    def test_str_is_split_into_arguments(self, capsys):
        assert run_command("echo hello world") == RunResult(exit_code=0, log="hello world\n")
        assert capsys.readouterr().out == "$ echo hello world\nhello world\n"

    def test_quotes_make_one_argument(self):
        assert run_command("echo 'a  b'").log == "a  b\n"  # one argument: the 2 spaces are kept

    def test_f_string(self, tmp_path):
        (tmp_path / "mag.nii").touch()
        assert run_command(f"ls {tmp_path}").log == "mag.nii\n"

    def test_f_string_with_a_space_in_a_path(self, tmp_path):
        """A value with spaces must be quoted, or it is split into 2 arguments."""
        path = tmp_path / "my dir"
        path.mkdir()
        (path / "mag.nii").touch()
        assert run_command(f"ls {path}").exit_code              != 0           # 2 arguments: .../my and dir
        assert run_command(f"ls {shlex.quote(str(path))}").log  == "mag.nii\n"
        assert run_command(["ls", str(path)]).log               == "mag.nii\n"  # or a list

    def test_same_as_the_list(self):
        assert run_command("echo -n a b") == run_command(["echo", "-n", "a", "b"])


class TestRunCommandLogFile:
    """log_file: the command line and the output, also written to a file."""

    def test_log_file(self, tmp_path, capsys):
        run_command("echo hi", log_file=tmp_path / "a.log")
        assert (tmp_path / "a.log").read_text() == "$ echo hi\nhi\n"
        assert capsys.readouterr().out          == "$ echo hi\nhi\n"  # and in the terminal

    def test_written_again(self, tmp_path):
        run_command("echo one", log_file=tmp_path / "a.log")
        run_command("echo two", log_file=tmp_path / "a.log")
        assert (tmp_path / "a.log").read_text() == "$ echo two\ntwo\n"  # the last run only

    def test_given_by_position(self, tmp_path):
        run_command("echo hi", str(tmp_path / "a.log"))
        assert (tmp_path / "a.log").read_text() == "$ echo hi\nhi\n"

    def test_the_result_is_unchanged(self, tmp_path):
        assert run_command("echo hi", log_file=tmp_path / "a.log") == RunResult(exit_code=0, log="hi\n")
