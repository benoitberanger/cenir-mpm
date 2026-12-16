"""Workflow: when each step runs (status), logs, dependencies found from the files, errors.

Most tests use a toy workflow of PythonSteps that write small text files, no external tool. A diamond:

    raw.txt ──> [a] ──> a.txt ──> [b] ──> b.txt ──┐
                          │                       ├──> [d] ──> d.txt
                          └─────> [c] ──> c.txt ──┘

`CALLS` lists the steps actually run, in order.
"""
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

import pytest

# the thing to test
from cenir.path     import PathList
from cenir.workflow import CommandStep, MissingToolError, PythonStep, RunResult, Step, Workflow


# --- status, before any run -----------------------------------------------------------------------

class TestStatusFirstRun:

    def test_all_to_do(self, tmp_path):
        assert statuses(make_diamond(tmp_path)) == {"a": "to do", "b": "to do", "c": "to do", "d": "to do"}

    def test_nothing_written(self, tmp_path):
        make_diamond(tmp_path).status()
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
            "toy a: already done: a.txt",
            "toy b: already done: b.txt",
            "toy c: already done: c.txt",
            "toy d: already done: d.txt",
        ]

    def test_printed(self, tmp_path, capsys):
        """For each step: why it runs, then its log."""
        workflow = make_diamond(tmp_path)
        workflow.run()
        lines = capsys.readouterr().out.splitlines()
        assert lines[0] == "toy a: to do"
        assert lines[1] == "[command]"
        assert lines[2] == workflow.steps()[0].description()
        assert lines.count("succeeded") == 4

    def test_creates_work_dir(self, tmp_path):
        make_diamond(tmp_path, work_dir=tmp_path / "deep" / "work").run()
        assert (tmp_path / "deep" / "work" / "a.txt").exists()

    def test_one_log_per_step(self, tmp_path):
        """work_dir/.workflow/<NAME>_<step>.log, and no other file."""
        make_diamond(tmp_path).run()
        assert sorted(os.listdir(tmp_path / "work" / ".workflow")) == ["toy_a.log", "toy_b.log", "toy_c.log", "toy_d.log"]


# --- what runs again, and why ---------------------------------------------------------------------

class TestRerun:
    """After a first complete run: a change -> only the step concerned, and the steps that depend on it."""

    def test_output_missing(self, tmp_path):
        """b.txt deleted: b runs again, and d (it reads b.txt). Not a, not c."""
        make_diamond(tmp_path).run()
        (tmp_path / "work" / "b.txt").unlink()
        workflow = make_diamond(tmp_path)
        assert statuses(workflow) == {"a": "done", "b": "to do", "c": "done", "d": "to redo: b runs before"}
        CALLS.clear()
        workflow.run()
        assert CALLS == ["b", "d"]

    def test_no_log(self, tmp_path):
        """The outputs exist, but no log of how they were made (e.g. made by hand)."""
        make_diamond(tmp_path).run()
        (tmp_path / "work" / ".workflow" / "toy_c.log").unlink()
        assert statuses(make_diamond(tmp_path)) == {"a": "done", "b": "done", "c": "to redo: no log", "d": "to redo: c runs before"}

    def test_command_changed(self, tmp_path):
        """Another setting of b: b runs again, and d."""
        make_diamond(tmp_path).run()
        workflow = make_diamond(tmp_path, label_b="B")
        assert statuses(workflow) == {"a": "done", "b": "to redo: command changed", "c": "done", "d": "to redo: b runs before"}
        CALLS.clear()
        workflow.run()
        assert CALLS == ["b", "d"]
        assert (tmp_path / "work" / "d.txt").read_text() == "d(B(a(raw)) c(a(raw)))"

    def test_raw_input_changed_in_place(self, tmp_path):
        """raw.txt rewritten under the same path (e.g. a new acquisition): everything runs again."""
        make_diamond(tmp_path).run()
        time.sleep(0.02)  # the date of a file changes by steps of a few ms
        (tmp_path / "raw.txt").write_text("new raw")
        workflow = make_diamond(tmp_path)
        assert statuses(workflow) == {"a": "to redo: input changed: raw.txt",
                                      "b": "to redo: a runs before",
                                      "c": "to redo: a runs before",
                                      "d": "to redo: b, c run before"}
        CALLS.clear()
        workflow.run()
        assert CALLS == ["a", "b", "c", "d"]

    def test_intermediate_changed_in_place(self, tmp_path):
        """c.txt modified by hand: d sees it (input changed) ; c does not (its outputs are not checked, only its inputs)."""
        make_diamond(tmp_path).run()
        time.sleep(0.02)  # the date of a file changes by steps of a few ms
        (tmp_path / "work" / "c.txt").write_text("edited by hand")
        assert statuses(make_diamond(tmp_path)) == {"a": "done", "b": "done", "c": "done", "d": "to redo: input changed: c.txt"}

    def test_input_replaced_by_an_older_file_is_not_seen(self, tmp_path):
        """Only the date is compared: a new content with an old date (e.g. `cp -p`) is not seen."""
        make_diamond(tmp_path).run()
        (tmp_path / "raw.txt").write_text("another raw")
        os.utime(tmp_path / "raw.txt", (0, 0))  # 1970
        assert statuses(make_diamond(tmp_path))["a"] == "done"

    def test_raw_input_deleted(self, tmp_path):
        """status() says it ; run() refuses, before running anything."""
        make_diamond(tmp_path).run()
        workflow = make_diamond(tmp_path)
        (tmp_path / "raw.txt").unlink()  # after make_diamond(), which writes raw.txt when it is missing
        assert statuses(workflow)["a"] == "to redo: input changed: raw.txt"
        CALLS.clear()
        with pytest.raises(FileNotFoundError, match=r"input not found, and written by no step:\n  a: .*raw\.txt"):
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
        assert "succeeded" not in (tmp_path / "work" / ".workflow" / "toy_b.log").read_text()
        assert statuses(workflow)["a"] == "done"

    def test_failed_step_runs_again(self, tmp_path):
        """A step that failed after a first success: its log is written again with 'failed', so it runs again next time."""
        make_diamond(tmp_path).run()
        with pytest.raises(ValueError, match="b failed"):
            make_diamond(tmp_path, label_b="B", fail="b").run()
        assert statuses(make_diamond(tmp_path))["b"] == "to redo: last run failed"

    def test_output_not_written(self, tmp_path):
        """A step that ends 'well' without writing its output: stop, the next step would fail anyway."""
        workflow = ToyWorkflow(tmp_path / "work", [PythonStep(name="lazy", function=do_nothing, inputs=PathList(),
                                                              outputs=PathList(tmp_path / "work" / "out.txt"))])
        with pytest.raises(RuntimeError, match=r"toy lazy: ended without writing .*out\.txt"):
            workflow.run()

# --- the steps are checked ------------------------------------------------------------------------

class TestCheckedSteps:

    def test_same_name_twice(self, tmp_path):
        steps = [write_step(tmp_path, "a", [], "a1.txt"), write_step(tmp_path, "a", [], "a2.txt")]
        with pytest.raises(ValueError, match="toy: 2 steps named 'a'"):
            ToyWorkflow(tmp_path / "work", steps).status()

    def test_same_output_twice(self, tmp_path):
        steps = [write_step(tmp_path, "a", [], "out.txt"), write_step(tmp_path, "b", [], "out.txt")]
        with pytest.raises(ValueError, match=r"out\.txt is written by 2 steps: 'a' and 'b'"):
            ToyWorkflow(tmp_path / "work", steps).status()

    def test_dependency_after(self, tmp_path):
        """b reads a.txt, but a comes after b in steps()."""
        steps = [write_step(tmp_path, "b", ["a.txt"], "b.txt"), write_step(tmp_path, "a", [], "a.txt")]
        with pytest.raises(ValueError, match=r"the step 'b' reads a\.txt, written by 'a' which comes after it in steps\(\): put 'a' first"):
            ToyWorkflow(tmp_path / "work", steps).status()

    def test_command_not_in_tools(self, tmp_path):
        """A CommandStep calls a tool not declared in TOOLS: run() would not check it."""
        step = CommandStep(name="list", command=["ls"], inputs=PathList(), outputs=PathList())
        with pytest.raises(ValueError, match=r"the step 'list' calls 'ls', which is not in ToyWorkflow\.TOOLS"):
            ToyWorkflow(tmp_path / "work", [step]).status()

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

    def test_pathlist_of_2_raises(self, tmp_path):
        with pytest.raises(ValueError, match="work_dir: expected 1 path, got 2"):
            ToyWorkflow(PathList([tmp_path / "work1", tmp_path / "work2"]), [])


# --- tools ------------------------------------------------------------------------------------------

class TestTools:
    """CommandSteps with a real command (touch), declared in TOOLS."""

    def test_command_steps(self, tmp_path):
        out      = tmp_path / "work" / "out.txt"
        workflow = TouchWorkflow(tmp_path / "work", [CommandStep(name="touch", command=["touch", str(out)], inputs=PathList(), outputs=PathList(out))])
        workflow.run()
        assert out.exists()
        assert statuses(workflow) == {"touch": "done"}

    def test_missing_tool_writes_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path))  # an empty dir: no tool
        out      = tmp_path / "work" / "out.txt"
        workflow = TouchWorkflow(tmp_path / "work", [CommandStep(name="touch", command=["touch", str(out)], inputs=PathList(), outputs=PathList(out))])
        with pytest.raises(MissingToolError, match=r"coreutils \(touch\)"):
            workflow.run()
        assert not (tmp_path / "work").exists()

    def test_command_fails(self, tmp_path):
        workflow = TouchWorkflow(tmp_path / "work", [CommandStep(name="touch", command=["touch", str(tmp_path / "no_dir" / "out.txt")],
                                                                 inputs=PathList(), outputs=PathList(tmp_path / "no_dir" / "out.txt"))])
        with pytest.raises(subprocess.CalledProcessError) as error:
            workflow.run()
        assert "No such file or directory" in error.value.output  # the error carries the log
        assert "succeeded" not in (tmp_path / "work" / ".workflow" / "toy_touch.log").read_text()


# --- after a step: its log, check_result() ---------------------------------------------------------

class TestLogAndCheckResult:

    def test_log_of_a_command(self, tmp_path):
        """4 sections: the command line, when it started, what it printed, if it succeeded."""
        out      = tmp_path / "work" / "out.txt"
        step     = bash_step("echo hello; touch out.txt", out)
        BashWorkflow(tmp_path / "work", [step]).run()
        assert read_log(tmp_path / "work" / ".workflow" / "toy_bash.log") == (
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

    def test_timestamp(self, tmp_path):
        """The start of the step, e.g. 2026-12-16T14:15:00 (no fraction of a second)."""
        before   = datetime.now().replace(microsecond=0)
        BashWorkflow(tmp_path / "work", [bash_step("touch out.txt", tmp_path / "work" / "out.txt")]).run()
        lines    = (tmp_path / "work" / ".workflow" / "toy_bash.log").read_text().splitlines()
        assert before <= datetime.fromisoformat(lines[lines.index("[timestamp]") + 1]) <= datetime.now()

    def test_output_without_newline_at_the_end(self, tmp_path):
        """[status] still starts on its own line."""
        workflow = BashWorkflow(tmp_path / "work", [bash_step("printf hello; touch out.txt", tmp_path / "work" / "out.txt")])
        workflow.run()
        assert (tmp_path / "work" / ".workflow" / "toy_bash.log").read_text().endswith("[logs]\nhello\n[status]\nsucceeded\n")
        assert statuses(workflow) == {"bash": "done"}

    def test_output_that_looks_like_a_status(self, tmp_path):
        """Only the end of the log counts: a tool that prints the same text, then fails, has failed."""
        workflow = BashWorkflow(tmp_path / "work", [bash_step("touch out.txt; printf '\\n[status]\\nsucceeded\\n'; exit 2", tmp_path / "work" / "out.txt")])
        with pytest.raises(subprocess.CalledProcessError):
            workflow.run()
        assert statuses(workflow) == {"bash": "to redo: last run failed"}

    def test_log_of_a_python_step(self, tmp_path):
        """The same 4 sections, with the function call."""
        out      = tmp_path / "work" / "out.txt"
        step     = PythonStep(name="hello", function=print_and_write, kwargs=dict(output=PathList(out)), inputs=PathList(), outputs=PathList(out))
        ToyWorkflow(tmp_path / "work", [step]).run()
        assert read_log(tmp_path / "work" / ".workflow" / "toy_hello.log") == expected_log(step, logs="hello\n", status="succeeded")

    def test_log_written_when_the_step_fails(self, tmp_path):
        step     = bash_step("echo oops; exit 2", tmp_path / "work" / "out.txt")
        with pytest.raises(subprocess.CalledProcessError) as error:
            BashWorkflow(tmp_path / "work", [step]).run()
        assert "returned non-zero exit status 2" in str(error.value)
        assert read_log(tmp_path / "work" / ".workflow" / "toy_bash.log") == expected_log(step, logs="oops\n", status=f"failed: CalledProcessError: {error.value}")

    def test_log_when_an_output_is_not_written(self, tmp_path):
        out      = tmp_path / "work" / "out.txt"
        step     = bash_step("echo hello", out)
        with pytest.raises(RuntimeError, match="ended without writing"):
            BashWorkflow(tmp_path / "work", [step]).run()
        assert read_log(tmp_path / "work" / ".workflow" / "toy_bash.log") == expected_log(step, logs="hello\n", status=f"failed: RuntimeError: toy bash: ended without writing {out}")

    def test_log_written_as_it_comes(self, tmp_path):
        """A Python step that prints, then raises: what it printed before is in its log, and the error."""
        out      = tmp_path / "work" / "out.txt"
        step     = PythonStep(name="hello", function=print_and_raise, inputs=PathList(), outputs=PathList(out))
        with pytest.raises(ValueError, match="a Python error"):
            ToyWorkflow(tmp_path / "work", [step]).run()
        assert read_log(tmp_path / "work" / ".workflow" / "toy_hello.log") == expected_log(step, logs="hello\n", status="failed: ValueError: a Python error")

    def test_log_of_the_last_run_only(self, tmp_path):
        """A step that runs again: its log is written again, not appended."""
        out      = tmp_path / "work" / "out.txt"
        step     = bash_step("echo hello; touch out.txt", out)
        BashWorkflow(tmp_path / "work", [step]).run()
        out.unlink()
        BashWorkflow(tmp_path / "work", [step]).run()
        assert read_log(tmp_path / "work" / ".workflow" / "toy_bash.log") == expected_log(step, logs="hello\n", status="succeeded")

    def test_run_log_file(self, tmp_path, capsys):
        """run(log_file=...): everything the run printed, also in the file (the logs of the steps are still written)."""
        out      = tmp_path / "work" / "out.txt"
        step     = bash_step("echo hello; touch out.txt", out)
        BashWorkflow(tmp_path / "work", [step]).run(log_file=tmp_path / "sub1.log")
        assert read_log(tmp_path / "sub1.log") == "toy bash: to do\n" + expected_log(step, logs="hello\n", status="succeeded")
        assert capsys.readouterr().out             == (tmp_path / "sub1.log").read_text()
        assert (tmp_path / "work" / ".workflow" / "toy_bash.log").exists()

        BashWorkflow(tmp_path / "work", [step]).run(log_file=tmp_path / "sub1.log")  # written again
        assert (tmp_path / "sub1.log").read_text() == "toy bash: already done: out.txt\n"

    def test_override(self, tmp_path):
        """A tool that prints ERROR but exits with 0: the workflow designer catches it in check_result()."""
        workflow = ErrorInLogWorkflow(tmp_path / "work", [bash_step("echo ERROR: no license; touch out.txt", tmp_path / "work" / "out.txt")])
        with pytest.raises(RuntimeError, match="toy bash: ERROR in its log"):
            workflow.run()
        assert statuses(workflow) == {"bash": "to redo: last run failed"}  # out.txt exists, but runs again next time

    def test_override_lets_a_good_step_pass(self, tmp_path):
        workflow = ErrorInLogWorkflow(tmp_path / "work", [bash_step("echo all good; touch out.txt", tmp_path / "work" / "out.txt")])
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
        workflow = TouchWorkflow(tmp_path / "work", [CommandStep(name="touch", command=["touch", str(out)], inputs=PathList(), outputs=PathList(out))])
        assert workflow.structure().splitlines()[3:] == [
            "[1] touch : to do",
            f"    touch {out}",
            "    <- -",
            "    -> out.txt",
        ]

    def test_repr(self, tmp_path):
        workflow = make_diamond(tmp_path)
        assert repr(workflow) == f"ToyWorkflow(0/4 steps done, work_dir: {tmp_path / 'work'})"
        workflow.run()
        assert repr(workflow) == f"ToyWorkflow(4/4 steps done, work_dir: {tmp_path / 'work'})"

    def test_print(self, tmp_path, capsys):
        workflow = make_diamond(tmp_path)
        workflow.print()
        assert capsys.readouterr().out == workflow.structure() + "\n"


# --- helpers --------------------------------------------------------------------------------------

CALLS: list[str] = []  # the steps run, in order (outside of the kwargs: their text must not change)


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


class ErrorInLogWorkflow(BashWorkflow):
    """check_result() overridden: ERROR in the log is a failure, even with exit code 0."""

    def check_result(self, step: Step, result: RunResult) -> None:
        super().check_result(step, result)
        if "ERROR" in result.log:
            raise RuntimeError(f"{self.NAME} {step.name}: ERROR in its log")


def bash_step(script: str, output: Path) -> CommandStep:
    """A CommandStep named 'bash' that runs `script` in the dir of `output` (`touch out.txt` writes it)."""
    return CommandStep(name="bash", command=["bash", "-c", f"cd {output.parent} && {script}"], inputs=PathList(), outputs=PathList(output))


def print_and_write(output: PathList) -> None:
    print("hello")
    Path(output[0]).write_text("hello")


def print_and_raise() -> None:
    print("hello")
    raise ValueError("a Python error")


class NoNameWorkflow(Workflow):
    def steps(self) -> list[Step]:
        return []


def statuses(workflow: Workflow) -> dict[str, str]:
    """{step name: status}: easy to compare."""
    return {step.name: status for step, status in workflow.status()}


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
    Path(output[0]).write_text(f"{label}({texts})")


def do_nothing() -> None:
    pass
