"""Workflow: when each step runs (done / to do), logs, errors.

Most tests use a toy workflow of PythonSteps that write small text files, no external tool. A diamond:

    raw.txt ──> [a] ──> a.txt ──> [b] ──> b.txt ──┐
                          │                       ├──> [d] ──> d.txt
                          └─────> [c] ──> c.txt ──┘

`CALLS` lists the steps actually run, in order.
"""
import os
import re
import shlex
import shutil
from datetime import datetime
from pathlib import Path

import pytest

# the thing to test
from cenir.command  import RunResult
from cenir.path     import PathList
from cenir.workflow import CommandStep, MissingToolError, PythonStep, Step, Workflow


# --- status, before any run -----------------------------------------------------------------------

class TestStatusFirstRun:

    def test_all_to_do(self, tmp_path):
        assert statuses(make_diamond(tmp_path)) == {"a": "to do", "b": "to do", "c": "to do", "d": "to do"}

    def test_nothing_written(self, tmp_path):
        make_diamond(tmp_path).structure()
        assert not (tmp_path / "work").exists()


# --- run, then status -----------------------------------------------------------------------------

class TestRun:

    def test_all_steps_in_order(self, tmp_path):
        make_diamond(tmp_path).run()
        assert CALLS == ["a", "b", "c", "d"]
        assert (tmp_path / "work" / "d.txt").read_text() == "d(b(a(raw)) c(a(raw)))"

    def test_all_done_after(self, tmp_path):
        workflow = make_diamond(tmp_path)
        workflow.run()
        assert statuses(workflow) == {"a": "done", "b": "done", "c": "done", "d": "done"}

    def test_second_run_does_nothing(self, tmp_path, capsys):
        make_diamond(tmp_path).run()
        CALLS.clear()
        capsys.readouterr()
        make_diamond(tmp_path).run()
        assert CALLS == []
        assert capsys.readouterr().out.splitlines() == [
            f"toy: work_dir is {tmp_path / 'work'}",
            "toy a: already done -> a.txt",
            "toy b: already done -> b.txt",
            "toy c: already done -> c.txt",
            "toy d: already done -> d.txt",
            "toy: all done",
        ]

    def test_messages(self, tmp_path, capsys):
        """One line per step."""
        make_diamond(tmp_path).run()
        assert capsys.readouterr().out.splitlines() == [
            f"toy: work_dir is {tmp_path / 'work'}",
            "toy a: running -> a.txt",
            "toy b: running -> b.txt",
            "toy c: running -> c.txt",
            "toy d: running -> d.txt",
            "toy: all done",
        ]

    def test_messages_aligned(self, tmp_path, capsys):
        """Step names of different lengths: the messages start in the same column."""
        steps = [write_step(tmp_path, "register", [], "a.txt"), write_step(tmp_path, "scale", [], "b.txt")]
        ToyWorkflow(tmp_path / "work", steps).run()
        assert capsys.readouterr().out.splitlines()[1:3] == [
            "toy register: running -> a.txt",
            "toy scale   : running -> b.txt",
        ]

    def test_creates_work_dir(self, tmp_path):
        make_diamond(tmp_path, work_dir=tmp_path / "deep" / "work").run()
        assert (tmp_path / "deep" / "work" / "a.txt").exists()

    def test_one_log_per_step(self, tmp_path):
        """work_dir/.workflow/<NAME>_<number>_<step>.log, and no other file."""
        make_diamond(tmp_path).run()
        assert sorted(os.listdir(tmp_path / "work" / ".workflow")) == ["toy_01_a.log", "toy_02_b.log", "toy_03_c.log", "toy_04_d.log"]


# --- what runs again ------------------------------------------------------------------------------

class TestRerun:
    """After a first complete run: a step runs again when an output is missing (and the next ones, with redo_next_steps)."""

    def test_output_missing(self, tmp_path):
        """b.txt deleted: b runs again. Only b: d.txt, made from the old b.txt, is kept."""
        make_diamond(tmp_path).run()
        (tmp_path / "work" / "b.txt").unlink()
        workflow = make_diamond(tmp_path)
        assert statuses(workflow) == {"a": "done", "b": "to do", "c": "done", "d": "done"}
        CALLS.clear()
        workflow.run()
        assert CALLS == ["b"]

    def test_redo_next_steps(self, tmp_path):
        """b.txt deleted: b runs again, and all the steps after it (c too, even if it does not read b.txt). Not a."""
        make_diamond(tmp_path).run()
        (tmp_path / "work" / "b.txt").unlink()
        CALLS.clear()
        make_diamond(tmp_path, label_b="B").run(redo_next_steps=True)
        assert CALLS == ["b", "c", "d"]
        assert (tmp_path / "work" / "d.txt").read_text() == "d(B(a(raw)) c(a(raw)))"

    def test_redo_next_steps_nothing_missing(self, tmp_path):
        """No step to do: nothing runs."""
        make_diamond(tmp_path).run()
        CALLS.clear()
        make_diamond(tmp_path).run(redo_next_steps=True)
        assert CALLS == []

    def test_redo_next_steps_first_run(self, tmp_path):
        """Nothing done yet: each step runs once, as without the option."""
        make_diamond(tmp_path).run(redo_next_steps=True)
        assert CALLS == ["a", "b", "c", "d"]

    def test_one_of_the_outputs_missing(self, tmp_path):
        """A step that writes 2 files is done when BOTH exist, also when they are in a group."""
        (tmp_path / "out1.txt").touch()
        step = PythonStep(name="two", function=do_nothing, inputs=PathList(), outputs=PathList([[tmp_path / "out1.txt", tmp_path / "out2.txt"]]))
        assert statuses(ToyWorkflow(tmp_path / "work", [step])) == {"two": "to do"}
        (tmp_path / "out2.txt").touch()
        assert statuses(ToyWorkflow(tmp_path / "work", [step])) == {"two": "done"}

    def test_setting_changed_is_not_seen(self, tmp_path):
        """Another setting of b: its output exists, so it is done. The user deletes b.txt to run it again."""
        make_diamond(tmp_path).run()
        workflow = make_diamond(tmp_path, label_b="B")
        assert statuses(workflow) == {"a": "done", "b": "done", "c": "done", "d": "done"}
        (tmp_path / "work" / "b.txt").unlink()
        workflow.run()
        assert (tmp_path / "work" / "b.txt").read_text() == "B(a(raw))"

    def test_logs_are_not_read(self, tmp_path):
        """Without its logs, a step whose outputs exist is still done."""
        make_diamond(tmp_path).run()
        shutil.rmtree(tmp_path / "work" / ".workflow")
        assert statuses(make_diamond(tmp_path)) == {"a": "done", "b": "done", "c": "done", "d": "done"}

    def test_raw_input_deleted_when_all_is_done(self, tmp_path):
        """No step runs: its inputs are not needed."""
        workflow = make_diamond(tmp_path)
        workflow.run()
        (tmp_path / "raw.txt").unlink()
        workflow.run()
        assert CALLS == ["a", "b", "c", "d"]  # the first run only

    def test_raw_input_deleted(self, tmp_path):
        """a must run, without its input: run() refuses, before running anything."""
        workflow = make_diamond(tmp_path)
        (tmp_path / "raw.txt").unlink()  # after make_diamond(), which writes raw.txt when it is missing
        with pytest.raises(FileNotFoundError, match=r"input not found, and written by no step before:\n  a: .*raw\.txt"):
            workflow.run()
        assert CALLS == []


# --- errors during the run ------------------------------------------------------------------------

class TestRunErrors:

    def test_step_fails(self, tmp_path):
        """b fails: c and d never start, the error is raised, the log of b does not say that it succeeded."""
        workflow = make_diamond(tmp_path, fail="b")
        with pytest.raises(ValueError, match="b failed"):
            workflow.run()
        assert CALLS == ["a", "b"]
        assert "succeeded" not in (tmp_path / "work" / ".workflow" / "toy_02_b.log").read_text()
        assert statuses(workflow)["a"] == "done"

    def test_failed_step_without_output_runs_again(self, tmp_path, capsys):
        """b fails before writing b.txt: it is still to do, nothing to delete."""
        with pytest.raises(ValueError, match="b failed"):
            make_diamond(tmp_path, fail="b").run()
        assert statuses(make_diamond(tmp_path)) == {"a": "done", "b": "to do", "c": "to do", "d": "to do"}
        assert "first delete" not in (tmp_path / "work" / ".workflow" / "toy_02_b.log").read_text()
        assert capsys.readouterr().out.splitlines() == [
            f"toy: work_dir is {tmp_path / 'work'}",
            "toy a: running -> a.txt",
            "toy b: running -> b.txt",
            f"toy b: FAILED, see {tmp_path / 'work' / '.workflow' / 'toy_02_b.log'}",
        ]

    def test_failed_step_with_old_output(self, tmp_path, capsys):
        """a and b run again, then b fails: its old output is still there, so b would be 'done' next time
        -> what to do is shown."""
        make_diamond(tmp_path).run()
        (tmp_path / "work" / "a.txt").unlink()
        with pytest.raises(ValueError, match="b failed"):
            make_diamond(tmp_path, fail="b").run(redo_next_steps=True)
        b_txt = tmp_path / "work" / "b.txt"
        b_log = tmp_path / "work" / ".workflow" / "toy_02_b.log"
        assert b_log.read_text().endswith("\n[status]\nfailed: ValueError: b failed\n")
        assert capsys.readouterr().out.splitlines()[-3:] == [
            f"toy b: FAILED, see {b_log}",
            f"toy b: to run it again, first delete: {b_txt}",
            "toy b: next time, use run(redo_next_steps=True) again",
        ]
        assert statuses(make_diamond(tmp_path)) == {"a": "done", "b": "done", "c": "done", "d": "done"}  # nothing is deleted by the workflow

        b_txt.unlink()
        CALLS.clear()
        make_diamond(tmp_path).run(redo_next_steps=True)
        assert CALLS == ["b", "c", "d"]

    def test_output_not_written(self, tmp_path):
        """A step that ends 'well' without writing its output: stop, the next step would fail anyway."""
        workflow = ToyWorkflow(tmp_path / "work", [PythonStep(name="lazy", function=do_nothing, inputs=PathList(),
                                                              outputs=PathList(tmp_path / "work" / "out.txt"))])
        with pytest.raises(RuntimeError, match=r"toy lazy: ended with exit code 0, without writing .*out\.txt"):
            workflow.run()

# --- the steps are checked ------------------------------------------------------------------------

class TestCheckedSteps:

    def test_same_name_twice(self, tmp_path):
        steps = [write_step(tmp_path, "a", [], "a1.txt"), write_step(tmp_path, "a", [], "a2.txt")]
        with pytest.raises(ValueError, match="toy: 2 steps named 'a'"):
            ToyWorkflow(tmp_path / "work", steps).run()

    def test_no_outputs(self, tmp_path):
        """Without outputs, a step would always be 'done'."""
        step = PythonStep(name="lazy", function=do_nothing, inputs=PathList(), outputs=PathList())
        with pytest.raises(ValueError, match="the step 'lazy' has no outputs"):
            ToyWorkflow(tmp_path / "work", [step]).run()

    def test_wrong_order(self, tmp_path):
        """b reads a.txt, but a comes after b in steps()."""
        steps = [write_step(tmp_path, "b", ["a.txt"], "b.txt"), write_step(tmp_path, "a", [], "a.txt")]
        with pytest.raises(FileNotFoundError, match=r"written by no step before:\n  b: .*a\.txt"):
            ToyWorkflow(tmp_path / "work", steps).run()
        assert CALLS == []

    def test_command_not_in_tools(self, tmp_path):
        """A CommandStep calls a tool not declared in TOOLS: run() would not check it."""
        step = CommandStep(name="list", command="ls", inputs=PathList(), outputs=PathList(tmp_path / "out.txt"))
        with pytest.raises(ValueError, match=r"the step 'list' calls 'ls', which is not in ToyWorkflow\.TOOLS"):
            ToyWorkflow(tmp_path / "work", [step]).run()

    def test_name_not_set(self, tmp_path):
        with pytest.raises(TypeError, match=r"NoNameWorkflow\.NAME is not set"):
            NoNameWorkflow(tmp_path / "work")

    def test_steps_is_abstract(self, tmp_path):
        with pytest.raises(TypeError, match="abstract"):
            Workflow(tmp_path / "work")


# --- work_dir ---------------------------------------------------------------------------------------

class TestWorkDir:

    @pytest.mark.parametrize("kind", [str, Path, PathList], ids=["str", "Path", "PathList"])
    def test_kinds(self, tmp_path, kind):
        workflow = ToyWorkflow(kind(tmp_path / "work"), [])
        assert workflow.work_dir == [tmp_path / "work"]

    def test_pathlist_with_a_group(self, tmp_path):
        """The group is removed: work_dir is ONE path."""
        workflow = ToyWorkflow(PathList([[tmp_path / "work"]]), [])
        assert workflow.work_dir == [tmp_path / "work"]

    def test_pathlist_of_2_raises(self, tmp_path):
        with pytest.raises(ValueError, match="work_dir: expected 1 path, got 2"):
            ToyWorkflow(PathList([tmp_path / "work1", tmp_path / "work2"]), [])


# --- tools ------------------------------------------------------------------------------------------

class TestTools:
    """CommandSteps with a real command (touch), declared in TOOLS."""

    def test_command_steps(self, tmp_path):
        out      = tmp_path / "work" / "out.txt"
        workflow = TouchWorkflow(tmp_path / "work", [CommandStep(name="touch", command=f"touch {out}", inputs=PathList(), outputs=PathList(out))])
        workflow.run()
        assert out.exists()
        assert statuses(workflow) == {"touch": "done"}

    def test_check_tools(self, tmp_path, monkeypatch):
        """Called by the user, without run(): nothing if the tools are found, else an error."""
        workflow = TouchWorkflow(tmp_path / "work", [])
        workflow.check_tools()
        monkeypatch.setenv("PATH", str(tmp_path))  # an empty dir: no tool
        with pytest.raises(MissingToolError, match=r"coreutils \(touch\)"):
            workflow.check_tools()

    def test_missing_tool_writes_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path))  # an empty dir: no tool
        out      = tmp_path / "work" / "out.txt"
        workflow = TouchWorkflow(tmp_path / "work", [CommandStep(name="touch", command=f"touch {out}", inputs=PathList(), outputs=PathList(out))])
        with pytest.raises(MissingToolError, match=r"coreutils \(touch\)"):
            workflow.run()
        assert not (tmp_path / "work").exists()

    def test_command_fails(self, tmp_path):
        workflow = TouchWorkflow(tmp_path / "work", [CommandStep(name="touch", command=f"touch {tmp_path / 'no_dir' / 'out.txt'}",
                                                                 inputs=PathList(), outputs=PathList(tmp_path / "no_dir" / "out.txt"))])
        with pytest.raises(RuntimeError, match=r"toy touch: ended with exit code 1, without writing .*out\.txt"):
            workflow.run()
        assert "No such file or directory" in (tmp_path / "work" / ".workflow" / "toy_01_touch.log").read_text()
        assert "succeeded"             not in (tmp_path / "work" / ".workflow" / "toy_01_touch.log").read_text()

    def test_command_fails_but_writes_its_output(self, tmp_path):
        """Exit code 2, but the output exists: the next step runs. The exit code is in the log."""
        out1     = tmp_path / "work" / "out1.txt"
        out2     = tmp_path / "work" / "out2.txt"
        step1    = bash_step("echo oops; touch out1.txt; exit 2", out1)
        step2    = PythonStep(name="hello", function=print_and_write, kwargs=dict(output=PathList(out2)), inputs=PathList(out1), outputs=PathList(out2))
        workflow = BashWorkflow(tmp_path / "work", [step1, step2])
        workflow.run()
        assert statuses(workflow) == {"bash": "done", "hello": "done"}
        assert read_log(tmp_path / "work" / ".workflow" / "toy_01_bash.log") == expected_log(step1, logs="oops\n", status="ended with exit code 2")


# --- after a step: its log, check_result() ---------------------------------------------------------

class TestLogAndCheckResult:

    def test_log_of_a_command(self, tmp_path):
        """4 sections: the command line, when it started, what it printed, if it succeeded."""
        out      = tmp_path / "work" / "out.txt"
        step     = bash_step("echo hello; touch out.txt", out)
        BashWorkflow(tmp_path / "work", [step]).run()
        assert read_log(tmp_path / "work" / ".workflow" / "toy_01_bash.log") == (
            "[command]\n"
            f"bash -c 'cd {tmp_path / 'work'} && echo hello; touch out.txt'\n"
            "\n"
            "[timestamp]\n"
            "2026-12-16T14:15:00\n"
            "\n"
            "[logs]\n"
            "hello\n"
            "\n"
            "[status]\n"
            "succeeded\n")

    def test_command_with_braces(self, tmp_path):
        """{ and } in a command (e.g. awk) are written as they are in [command]."""
        out      = tmp_path / "work" / "out.txt"
        step     = bash_step("echo 'a b' | awk '{print $2}'; exit 2", out)
        with pytest.raises(RuntimeError, match="ended with exit code 2, without writing"):
            BashWorkflow(tmp_path / "work", [step]).run()
        assert "{print $2}" in step.description()
        assert read_log(tmp_path / "work" / ".workflow" / "toy_01_bash.log") == expected_log(step, logs="b\n", status=f"failed: RuntimeError: toy bash: ended with exit code 2, without writing {out}")

    def test_timestamp(self, tmp_path):
        """The start of the step, e.g. 2026-12-16T14:15:00 (no fraction of a second)."""
        before   = datetime.now().replace(microsecond=0)
        BashWorkflow(tmp_path / "work", [bash_step("touch out.txt", tmp_path / "work" / "out.txt")]).run()
        lines    = (tmp_path / "work" / ".workflow" / "toy_01_bash.log").read_text().splitlines()
        assert before <= datetime.fromisoformat(lines[lines.index("[timestamp]") + 1]) <= datetime.now()

    def test_output_without_newline_at_the_end(self, tmp_path):
        """[status] still starts on its own line."""
        workflow = BashWorkflow(tmp_path / "work", [bash_step("printf hello; touch out.txt", tmp_path / "work" / "out.txt")])
        workflow.run()
        assert (tmp_path / "work" / ".workflow" / "toy_01_bash.log").read_text().endswith("[logs]\nhello\n[status]\nsucceeded\n")
        assert statuses(workflow) == {"bash": "done"}

    def test_log_of_a_python_step(self, tmp_path):
        """The same 4 sections, with the function call."""
        out      = tmp_path / "work" / "out.txt"
        step     = PythonStep(name="hello", function=print_and_write, kwargs=dict(output=PathList(out)), inputs=PathList(), outputs=PathList(out))
        ToyWorkflow(tmp_path / "work", [step]).run()
        assert read_log(tmp_path / "work" / ".workflow" / "toy_01_hello.log") == expected_log(step, logs="hello\n", status="succeeded")

    def test_log_written_when_the_step_fails(self, tmp_path):
        out      = tmp_path / "work" / "out.txt"
        step     = bash_step("echo oops; exit 2", out)
        with pytest.raises(RuntimeError, match="ended with exit code 2, without writing"):
            BashWorkflow(tmp_path / "work", [step]).run()
        assert read_log(tmp_path / "work" / ".workflow" / "toy_01_bash.log") == expected_log(step, logs="oops\n", status=f"failed: RuntimeError: toy bash: ended with exit code 2, without writing {out}")

    def test_log_when_an_output_is_not_written(self, tmp_path):
        out      = tmp_path / "work" / "out.txt"
        step     = bash_step("echo hello", out)
        with pytest.raises(RuntimeError, match="ended with exit code 0, without writing"):
            BashWorkflow(tmp_path / "work", [step]).run()
        assert read_log(tmp_path / "work" / ".workflow" / "toy_01_bash.log") == expected_log(step, logs="hello\n", status=f"failed: RuntimeError: toy bash: ended with exit code 0, without writing {out}")

    def test_log_written_as_it_comes(self, tmp_path):
        """A Python step that prints, then raises: what it printed before is in its log, and the error."""
        out      = tmp_path / "work" / "out.txt"
        step     = PythonStep(name="hello", function=print_and_raise, inputs=PathList(), outputs=PathList(out))
        with pytest.raises(ValueError, match="a Python error"):
            ToyWorkflow(tmp_path / "work", [step]).run()
        assert read_log(tmp_path / "work" / ".workflow" / "toy_01_hello.log") == expected_log(step, logs="hello\n", status="failed: ValueError: a Python error")

    def test_log_of_the_last_run_only(self, tmp_path):
        """A step that runs again: its log is written again, not appended."""
        out      = tmp_path / "work" / "out.txt"
        step     = bash_step("echo hello; touch out.txt", out)
        BashWorkflow(tmp_path / "work", [step]).run()
        out.unlink()
        BashWorkflow(tmp_path / "work", [step]).run()
        assert read_log(tmp_path / "work" / ".workflow" / "toy_01_bash.log") == expected_log(step, logs="hello\n", status="succeeded")

    def test_run_log_file(self, tmp_path, capsys):
        """run(log_file=...): what the terminal shows, also in the file. The output of the step (hello) is only in its own log."""
        out      = tmp_path / "work" / "out.txt"
        step     = bash_step("echo hello; touch out.txt", out)
        BashWorkflow(tmp_path / "work", [step]).run(log_file=tmp_path / "sub1.log")
        assert (tmp_path / "sub1.log").read_text() == f"toy: work_dir is {tmp_path / 'work'}\ntoy bash: running -> out.txt\ntoy: all done\n"
        assert capsys.readouterr().out             == (tmp_path / "sub1.log").read_text()
        assert read_log(tmp_path / "work" / ".workflow" / "toy_01_bash.log") == expected_log(step, logs="hello\n", status="succeeded")

        BashWorkflow(tmp_path / "work", [step]).run(log_file=tmp_path / "sub1.log")  # written again
        assert (tmp_path / "sub1.log").read_text() == f"toy: work_dir is {tmp_path / 'work'}\ntoy bash: already done -> out.txt\ntoy: all done\n"

    def test_override(self, tmp_path):
        """A tool that prints ERROR but exits with 0: the step catches it in check_result()."""
        out      = tmp_path / "work" / "out.txt"
        step     = ErrorInLogStep(name="bash", command=f"bash -c 'echo ERROR: no license; touch {out}'", inputs=PathList(), outputs=PathList(out))
        with pytest.raises(RuntimeError, match="bash: ERROR in its log"):
            BashWorkflow(tmp_path / "work", [step]).run()
        assert (tmp_path / "work" / ".workflow" / "toy_01_bash.log").read_text().endswith("[status]\nfailed: RuntimeError: bash: ERROR in its log\n")

    def test_override_lets_a_good_step_pass(self, tmp_path):
        out      = tmp_path / "work" / "out.txt"
        step     = ErrorInLogStep(name="bash", command=f"bash -c 'echo all good; touch {out}'", inputs=PathList(), outputs=PathList(out))
        workflow = BashWorkflow(tmp_path / "work", [step])
        workflow.run()
        assert statuses(workflow) == {"bash": "done"}


# --- display ----------------------------------------------------------------------------------------

class TestDisplay:

    def test_structure(self, tmp_path):
        workflow = make_diamond(tmp_path)
        steps    = workflow.steps()
        assert workflow.structure().splitlines() == [
            "ToyWorkflow",
            f"work_dir: {tmp_path / 'work'}",
            "",
            "[1] a : to do",
            f"    {steps[0].description()}",
            "    <- raw.txt",
            "    -> a.txt",
            "",
            "[2] b : to do",
            f"    {steps[1].description()}",
            "    <- a.txt",
            "    -> b.txt",
            "",
            "[3] c : to do",
            f"    {steps[2].description()}",
            "    <- a.txt",
            "    -> c.txt",
            "",
            "[4] d : to do",
            f"    {steps[3].description()}",
            "    <- b.txt, c.txt",
            "    -> d.txt",
        ]

    def test_structure_command_step_without_inputs(self, tmp_path):
        """A CommandStep: its command line ; no input: '-'."""
        out      = tmp_path / "work" / "out.txt"
        workflow = TouchWorkflow(tmp_path / "work", [CommandStep(name="touch", command=f"touch {out}", inputs=PathList(), outputs=PathList(out))])
        assert workflow.structure().splitlines()[3:] == [
            "[1] touch : to do",
            f"    touch {out}",
            "    <- -",
            "    -> out.txt",
        ]

    def test_repr(self, tmp_path):
        """No status: no file is looked at (a debugger calls repr() often)."""
        assert repr(make_diamond(tmp_path)) == f"ToyWorkflow(work_dir: {tmp_path / 'work'})"

    def test_print(self, tmp_path, capsys):
        workflow = make_diamond(tmp_path)
        workflow.print()
        assert capsys.readouterr().out == workflow.structure() + "\n"


# --- helpers --------------------------------------------------------------------------------------

CALLS: list[str] = []  # the steps run, in order


@pytest.fixture(autouse=True)
def clear_calls():
    CALLS.clear()


def read_log(path: Path) -> str:
    """The text of a log, with a fixed date: the real one changes at each run."""
    return re.sub(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", "2026-12-16T14:15:00", path.read_text())


def expected_log(step: Step, logs: str, status: str) -> str:
    """The log of a step, as read_log() gives it."""
    return f"[command]\n{step.description()}\n\n[timestamp]\n2026-12-16T14:15:00\n\n[logs]\n{logs}\n[status]\n{status}\n"


class ToyWorkflow(Workflow):
    """A workflow whose steps are given: to test the engine alone."""
    NAME = "toy"

    def __init__(self, work_dir, steps: list[Step]) -> None:
        super().__init__(work_dir)
        self._steps = steps

    def steps(self) -> list[Step]:
        return self._steps


class TouchWorkflow(ToyWorkflow):
    TOOLS = {"coreutils": ["touch"]}


class BashWorkflow(ToyWorkflow):
    TOOLS = {"bash": ["bash"]}


class ErrorInLogStep(CommandStep):
    """check_result() overridden: ERROR in the log is a failure, even with exit code 0."""

    def check_result(self, result: RunResult) -> None:
        if "ERROR" in result.log:
            raise RuntimeError(f"{self.name}: ERROR in its log")


def bash_step(script: str, output: Path) -> CommandStep:
    """A CommandStep named 'bash' that runs `script` in the dir of `output` (`touch out.txt` writes it)."""
    script = shlex.quote(f"cd {output.parent} && {script}")  # ONE argument of bash
    return CommandStep(name="bash", command=f"bash -c {script}", inputs=PathList(), outputs=PathList(output))


def print_and_write(output: PathList) -> None:
    print("hello")
    Path(output).write_text("hello")


def print_and_raise() -> None:
    print("hello")
    raise ValueError("a Python error")


class NoNameWorkflow(Workflow):
    def steps(self) -> list[Step]:
        return []


def statuses(workflow: Workflow) -> dict[str, str]:
    """{step name: status}: easy to compare."""
    return {step.name: "done" if step.is_done() else "to do" for step in workflow.steps()}


def make_diamond(tmp_path: Path, work_dir: Path | None = None, label_b: str = "b", fail: str = "") -> ToyWorkflow:
    """The diamond of the module docstring. raw.txt is written once (if missing). `fail`: the step that raises."""
    raw = tmp_path / "raw.txt"
    if not raw.exists():
        raw.write_text("raw")
    work = work_dir or tmp_path / "work"
    return ToyWorkflow(work, [
        write_step(work, "a", [raw]                           , "a.txt", label="a"    , fail=fail == "a"),
        write_step(work, "b", [work / "a.txt"]                , "b.txt", label=label_b, fail=fail == "b"),
        write_step(work, "c", [work / "a.txt"]                , "c.txt", label="c"    , fail=fail == "c"),
        write_step(work, "d", [work / "b.txt", work / "c.txt"], "d.txt", label="d"    , fail=fail == "d"),
    ])


def write_step(work: Path, name: str, inputs: list, output: str, label: str = "", fail: bool = False) -> PythonStep:
    """A PythonStep that writes `label(input1 input2)` in work/output."""
    return PythonStep(name     = name,
                      function = wrap_inputs,
                      kwargs   = dict(name=name, label=label or name, inputs=PathList([work / path for path in inputs]),
                                      output=PathList(work / output), fail=fail),
                      inputs   = PathList([work / path for path in inputs]),  # an absolute path stays as it is
                      outputs  = PathList(work / output))


def wrap_inputs(name: str, label: str, inputs: PathList, output: PathList, fail: bool) -> None:
    CALLS.append(name)
    if fail:
        raise ValueError(f"{name} failed")
    texts = " ".join(Path(path).read_text() for path in inputs.flatten())
    Path(output).write_text(f"{label}({texts})")


def do_nothing() -> None:
    pass
