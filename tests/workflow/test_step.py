"""CommandStep and PythonStep: their description (recorded, compared at the next run) and their execution."""
import subprocess
from pathlib import Path

import pytest

# the thing to test
import cenir.workflow.step
from cenir.path     import PathList
from cenir.workflow import CommandStep, PythonStep, Step


# --- CommandStep ----------------------------------------------------------------------------------

class TestCommandStep:

    def test_is_a_step(self):
        assert isinstance(make_command_step(), Step)

    def test_fields(self):
        step = make_command_step()
        assert step.name    == "smooth"
        assert step.command == ["SmoothImage", "3", "/data/dir1/in.nii", "8.0", "/data/dir2/out.nii", "1"]
        assert step.inputs  == ["/data/dir1/in.nii" ]
        assert step.outputs == ["/data/dir2/out.nii"]

    def test_description_is_the_command_line(self):
        assert make_command_step().description() == "SmoothImage 3 /data/dir1/in.nii 8.0 /data/dir2/out.nii 1"

    def test_description_is_quoted(self):
        """As typed in a terminal: an argument with special characters is quoted."""
        step = CommandStep(name="step", command=["echo", "[a,b]", "hello world"], inputs=PathList(), outputs=PathList())
        assert step.description() == "echo '[a,b]' 'hello world'"

    def test_keyword_arguments_only(self):
        with pytest.raises(TypeError):
            CommandStep("smooth", ["true"], PathList(), PathList())

    def test_execute(self, tmp_path, capsys):
        step = CommandStep(name="step", command=["touch", str(tmp_path / "out.txt")], inputs=PathList(), outputs=PathList(tmp_path / "out.txt"))
        step.execute()
        assert (tmp_path / "out.txt").exists()
        assert capsys.readouterr().out == f"$ touch {tmp_path / 'out.txt'}\n"

    def test_execute_failure_raises(self):
        step = CommandStep(name="step", command=["false"], inputs=PathList(), outputs=PathList())
        with pytest.raises(subprocess.CalledProcessError):
            step.execute()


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

    def test_unstable_argument_raises(self):
        """An object shown with its memory address: its text changes at each run, the step would always run again."""
        with pytest.raises(ValueError, match="no stable text"):
            PythonStep(name="step", function=write_text, kwargs=dict(output=object()), inputs=PathList(), outputs=PathList())

    def test_execute(self, tmp_path, capsys):
        """Prints the call, then calls the function."""
        step = make_python_step(PathList(tmp_path / "out.txt"))
        step.execute(prefix="[step] ")
        assert (tmp_path / "out.txt").read_text() == "hellohello"
        assert capsys.readouterr().out == f"[step] >>> {step.description()}\n"


# --- _run: the command runner ---------------------------------------------------------------------

class TestRunCommand:

    def test_output_printed(self, capsys):
        cenir.workflow.step._run(["echo", "hello world"])
        assert capsys.readouterr().out == "$ echo 'hello world'\nhello world\n"

    def test_prefix(self, capsys):
        """Steps in parallel: each line starts with the name of its step."""
        cenir.workflow.step._run(["echo", "hello"], prefix="[smooth] ")
        assert capsys.readouterr().out == "[smooth] $ echo hello\n[smooth] hello\n"

    def test_failure_raises(self):
        """Unlike PathList.run: a failing step must stop the workflow."""
        with pytest.raises(subprocess.CalledProcessError):
            cenir.workflow.step._run(["false"])


# --- helpers --------------------------------------------------------------------------------------

def make_command_step() -> CommandStep:
    return CommandStep(name    = "smooth",
                       command = ["SmoothImage", "3", "/data/dir1/in.nii", "8.0", "/data/dir2/out.nii", "1"],
                       inputs  = PathList("/data/dir1/in.nii"),
                       outputs = PathList("/data/dir2/out.nii"))


def make_python_step(output: PathList) -> PythonStep:
    return PythonStep(name     = "write",
                      function = write_text,
                      kwargs   = dict(output=output, text="hello", repeat=2),
                      inputs   = PathList(),
                      outputs  = output)


def write_text(output: PathList, text: str, repeat: int = 1) -> None:
    Path(output[0]).write_text(text * repeat)


def do_nothing() -> None:
    pass
