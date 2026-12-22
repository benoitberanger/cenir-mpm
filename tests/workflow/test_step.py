"""CommandStep and PythonStep: their description (the [command] of the log), if they are done, and their execution."""
from pathlib import Path

import pytest

# the thing to test
from cenir.command  import RunResult
from cenir.path     import PathList
from cenir.workflow import CommandStep, PythonStep


# --- CommandStep ----------------------------------------------------------------------------------

class TestCommandStep:

    def test_description_is_quoted(self):
        """As typed in a terminal: an argument with special characters is quoted."""
        step = CommandStep(name="step", command="echo [a,b] 'hello world'", inputs=PathList(), outputs=PathList())
        assert step.description() == "echo '[a,b]' 'hello world'"

    def test_f_string_on_several_lines(self):
        """Written on several lines in the code: ONE command line."""
        image    = PathList("/data/dir1/in.nii")
        smoothed = PathList("/data/dir2/out.nii")
        step     = CommandStep(name    = "smooth",
                               command = f"""
                                   SmoothImage 3
                                       {image}
                                       8.0
                                       {smoothed}
                                       1
                                   """,
                               inputs  = image,
                               outputs = smoothed)
        assert step.description() == "SmoothImage 3 /data/dir1/in.nii 8.0 /data/dir2/out.nii 1"

    def test_program(self):
        """The first word of the command, even written on several lines."""
        step = CommandStep(name="smooth", command="""
                               SmoothImage 3
                                   /data/dir1/in.nii
                               """, inputs=PathList(), outputs=PathList())
        assert step.program == "SmoothImage"

    def test_keyword_arguments_only(self):
        with pytest.raises(TypeError):
            CommandStep("smooth", ["true"], PathList(), PathList())

    def test_execute(self, tmp_path, capsys):
        step = CommandStep(name="step", command=f"touch {tmp_path / 'out.txt'}", inputs=PathList(), outputs=PathList(tmp_path / "out.txt"))
        assert step.execute() == RunResult(exit_code=0, log="")
        assert (tmp_path / "out.txt").exists()
        assert capsys.readouterr().out == ""  # the command line is printed by the Workflow, not here

    def test_execute_prints_the_output(self, capsys):
        """The output of the command, without its command line ; it is in the log too."""
        result = make_echo_step("hello world").execute()
        assert capsys.readouterr().out == "hello world\n"
        assert result.log == "hello world\n"

    def test_execute_failure_gives_the_exit_code(self):
        """A failure does not raise here: check_result() decides."""
        step = CommandStep(name="step", command="bash -c 'echo oops; exit 2'", inputs=PathList(), outputs=PathList())
        assert step.execute() == RunResult(exit_code=2, log="oops\n")


# --- is_done --------------------------------------------------------------------------------------

class TestIsDone:

    @pytest.mark.parametrize("grouped", [False, True], ids=["flat", "in a group"])
    def test_all_the_outputs_exist(self, tmp_path, grouped):
        """2 outputs: done when both exist."""
        files = [tmp_path / "out1.txt", tmp_path / "out2.txt"]
        step  = PythonStep(name="step", function=do_nothing, inputs=PathList(), outputs=PathList([files] if grouped else files))
        assert step.is_done() is False
        files[0].touch()
        assert step.is_done() is False
        files[1].touch()
        assert step.is_done() is True

    def test_always_run_is_never_done(self):
        """No outputs: without always_run, it would be done (all of nothing exists)."""
        step = PythonStep(name="check", function=do_nothing, inputs=PathList(), outputs=PathList(), always_run=True)
        assert step.is_done() is False


# --- status ---------------------------------------------------------------------------------------

class TestStatus:

    def test_to_do(self, tmp_path):
        step = PythonStep(name="step", function=do_nothing, inputs=PathList(), outputs=PathList(tmp_path / "out.txt"))
        assert step.status() == "to do"

    def test_done(self, tmp_path):
        (tmp_path / "out.txt").touch()
        step = PythonStep(name="step", function=do_nothing, inputs=PathList(), outputs=PathList(tmp_path / "out.txt"))
        assert step.status() == "done"

    def test_always(self):
        step = PythonStep(name="check", function=do_nothing, inputs=PathList(), outputs=PathList(), always_run=True)
        assert step.status() == "always"


# --- PythonStep -----------------------------------------------------------------------------------

class TestPythonStep:

    def test_description_is_the_call(self):
        """module.function(name=repr(value), ...): a PathList is written with its paths."""
        step = make_python_step(PathList("/data/dir1/out.txt"))
        assert step.description() == (f"{write_text.__module__}.write_text("
                                      "output=PathList(['/data/dir1/out.txt']), text='hello', repeat=2)")

    def test_no_kwargs(self):
        step = PythonStep(name="step", function=do_nothing, inputs=PathList(), outputs=PathList())
        assert step.description() == f"{do_nothing.__module__}.do_nothing()"

    def test_execute(self, tmp_path, capsys):
        """Calls the function: exit code 0, nothing printed -> empty log."""
        step = make_python_step(PathList(tmp_path / "out.txt"))
        assert step.execute() == RunResult(exit_code=0, log="")
        assert (tmp_path / "out.txt").read_text() == "hellohello"
        assert capsys.readouterr().out == ""  # the call is printed by the Workflow, not here

    def test_execute_prints_are_shown_and_kept(self, capsys):
        """What the function prints is shown as it comes, AND is the log."""
        step   = PythonStep(name="step", function=say_hello, inputs=PathList(), outputs=PathList())
        result = step.execute()
        assert result == RunResult(exit_code=0, log="hello\nworld\n")
        assert capsys.readouterr().out == "hello\nworld\n"

    def test_execute_exception_is_raised(self):
        """A Python error is raised as usual: it is not a log."""
        step = PythonStep(name="step", function=fail, inputs=PathList(), outputs=PathList())
        with pytest.raises(ValueError, match="a Python error"):
            step.execute()


# --- helpers --------------------------------------------------------------------------------------


def make_echo_step(text: str) -> CommandStep:
    return CommandStep(name="echo", command=f"echo '{text}'", inputs=PathList(), outputs=PathList())


def make_python_step(output: PathList) -> PythonStep:
    return PythonStep(name     = "write",
                      function = write_text,
                      kwargs   = dict(output=output, text="hello", repeat=2),
                      inputs   = PathList(),
                      outputs  = output)


def write_text(output: PathList, text: str, repeat: int = 1) -> None:
    Path(output).write_text(text * repeat)


def do_nothing() -> None:
    pass


def say_hello() -> None:
    print("hello")
    print("world", flush=True)


def fail() -> None:
    raise ValueError("a Python error")
