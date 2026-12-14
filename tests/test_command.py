"""run_command(): prints the command line and its output, gives the exit code."""
import pytest

# the thing to test
from cenir.command import run_command


class TestRunCommand:

    def test_success_gives_0(self, capsys):
        assert run_command(["echo", "hello world"]) == 0
        assert capsys.readouterr().out == "$ echo 'hello world'\nhello world\n"

    def test_failure_gives_the_exit_code(self, capsys):
        """A failure is not an error here: the caller decides (PathList.run ignores it, CommandStep raises)."""
        assert run_command(["bash", "-c", "echo oops >&2; exit 3"]) == 3
        assert capsys.readouterr().out.endswith("oops\n")  # stderr printed with the normal output

    def test_command_not_found(self):
        with pytest.raises(FileNotFoundError):
            run_command(["no_such_command_xyz"])
