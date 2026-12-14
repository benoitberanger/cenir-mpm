"""Workflow: when each step runs (status), records, dependencies found from the files, parallel run, errors.

Most tests use a toy workflow of PythonSteps that write small text files, no external tool. A diamond:

    raw.txt ──> [a] ──> a.txt ──> [b] ──> b.txt ──┐
                          │                       ├──> [d] ──> d.txt
                          └─────> [c] ──> c.txt ──┘

`CALLS` lists the steps actually run, in order.
"""
import json
import subprocess
import threading
from pathlib import Path

import pytest

# the thing to test
from cenir.path     import PathList
from cenir.workflow import CommandStep, MissingToolError, PythonStep, Step, Workflow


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
        """For each step: why it runs, then its call (or command line)."""
        workflow = make_diamond(tmp_path)
        workflow.run()
        lines = capsys.readouterr().out.splitlines()
        assert lines[0] == "toy a: to do"
        assert lines[1] == f">>> {workflow.steps()[0].description()}"

    def test_creates_work_dir(self, tmp_path):
        make_diamond(tmp_path, work_dir=tmp_path / "deep" / "work").run()
        assert (tmp_path / "deep" / "work" / "a.txt").exists()

    def test_record(self, tmp_path):
        """work_dir/.workflow/<NAME>_<step>.json: the description, and [size, mtime in ns] of each input."""
        workflow = make_diamond(tmp_path)
        workflow.run()
        raw    = tmp_path / "raw.txt"
        record = json.loads((tmp_path / "work" / ".workflow" / "toy_a.json").read_text())
        assert record == {"description": workflow.steps()[0].description(),
                          "inputs"     : {str(raw): [raw.stat().st_size, raw.stat().st_mtime_ns]}}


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

    def test_no_record(self, tmp_path):
        """The outputs exist, but no record of how they were made (e.g. made by hand)."""
        make_diamond(tmp_path).run()
        (tmp_path / "work" / ".workflow" / "toy_c.json").unlink()
        assert statuses(make_diamond(tmp_path)) == {"a": "done", "b": "done", "c": "to redo: no record", "d": "to redo: c runs before"}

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
        (tmp_path / "work" / "c.txt").write_text("edited by hand")
        assert statuses(make_diamond(tmp_path)) == {"a": "done", "b": "done", "c": "done", "d": "to redo: input changed: c.txt"}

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
        """b fails: c and d never start (n_jobs=1), the error is raised, b is not recorded."""
        workflow = make_diamond(tmp_path, fail="b")
        with pytest.raises(ValueError, match="b failed"):
            workflow.run()
        assert CALLS == ["a", "b"]
        assert not (tmp_path / "work" / ".workflow" / "toy_b.json").exists()
        assert statuses(workflow)["a"] == "done"

    def test_step_fails_in_parallel(self, tmp_path):
        """b fails while c runs (n_jobs=2): c finishes and is recorded, d never starts."""
        workflow = make_diamond(tmp_path, fail="b")
        with pytest.raises(ValueError, match="b failed"):
            workflow.run(n_jobs=2)
        assert sorted(CALLS) == ["a", "b", "c"]
        assert statuses(make_diamond(tmp_path)) == {"a": "done", "b": "to do", "c": "done", "d": "to do"}

    def test_2_steps_fail_in_parallel(self, tmp_path):
        """b and c fail at the same time: the first error is raised, d never starts."""
        with pytest.raises(ValueError, match="[bc] failed"):
            make_diamond(tmp_path, fail="b,c").run(n_jobs=2)
        assert sorted(CALLS) == ["a", "b", "c"]

    def test_failed_step_runs_again(self, tmp_path):
        """A step that failed after a first success: its record is removed before it runs, so it runs again next time."""
        make_diamond(tmp_path).run()
        with pytest.raises(ValueError, match="b failed"):
            make_diamond(tmp_path, label_b="B", fail="b").run()
        assert statuses(make_diamond(tmp_path))["b"] == "to redo: no record"

    def test_output_not_written(self, tmp_path):
        """A step that ends 'well' without writing its output: stop, the next step would fail anyway."""
        workflow = ToyWorkflow(tmp_path / "work", [PythonStep(name="lazy", function=do_nothing, inputs=PathList(),
                                                              outputs=PathList(tmp_path / "work" / "out.txt"))])
        with pytest.raises(RuntimeError, match=r"toy lazy: ended without writing .*out\.txt"):
            workflow.run()

    def test_n_jobs_not_positive(self, tmp_path):
        with pytest.raises(ValueError, match="n_jobs must be >= 1, got 0"):
            make_diamond(tmp_path).run(n_jobs=0)


# --- parallel ---------------------------------------------------------------------------------------

class TestParallel:
    """2 independent steps that wait for each other (a Barrier of 2): they succeed only if they run at the same time."""

    def test_run_at_the_same_time(self, tmp_path):
        make_barrier_workflow(tmp_path).run(n_jobs=2)
        assert sorted(CALLS) == ["left", "right"]

    def test_one_at_a_time(self, tmp_path):
        """n_jobs=1: the first one waits alone, the Barrier gives up: proves the test above really overlaps them."""
        with pytest.raises(threading.BrokenBarrierError):
            make_barrier_workflow(tmp_path).run(n_jobs=1)

    def test_dependencies_respected(self, tmp_path):
        """With many jobs, d still waits for b and c, which wait for a."""
        make_diamond(tmp_path).run(n_jobs=4)
        assert CALLS[0] == "a"
        assert CALLS[-1] == "d"
        assert sorted(CALLS[1:3]) == ["b", "c"]

    def test_lines_start_with_the_step(self, tmp_path, capsys):
        """n_jobs > 1: the printed lines of each step start with [step name]."""
        workflow = make_diamond(tmp_path)
        workflow.run(n_jobs=2)
        assert f"[d] >>> {workflow.steps()[3].description()}" in capsys.readouterr().out.splitlines()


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
        with pytest.raises(ValueError, match="work_dir: expected 1 dir, got 2"):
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
        with pytest.raises(subprocess.CalledProcessError):
            workflow.run()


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
            f"    >>> {steps[0].description()}",
            "    <- raw.txt",
            "    -> a.txt",
            "",
            "[2] b : to do",
            f"    >>> {steps[1].description()}",
            "    <- a.txt",
            "    -> b.txt",
            "",
            "[3] c : to do",
            f"    >>> {steps[2].description()}",
            "    <- a.txt",
            "    -> c.txt",
            "",
            "[4] d : to do",
            f"    >>> {steps[3].description()}",
            "    <- b.txt, c.txt",
            "    -> d.txt",
        ]

    def test_structure_command_step_without_inputs(self, tmp_path):
        """A CommandStep: its command line after `$` ; no input: '-'."""
        out      = tmp_path / "work" / "out.txt"
        workflow = TouchWorkflow(tmp_path / "work", [CommandStep(name="touch", command=["touch", str(out)], inputs=PathList(), outputs=PathList(out))])
        assert workflow.structure().splitlines()[3:] == [
            "[1] touch : to do",
            f"    $ touch {out}",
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
BARRIER = threading.Barrier(2)


@pytest.fixture(autouse=True)
def clear_calls():
    CALLS.clear()
    BARRIER.reset()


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


class NoNameWorkflow(Workflow):
    def steps(self) -> list[Step]:
        return []


def statuses(workflow: Workflow) -> dict[str, str]:
    """{step name: status}: easy to compare."""
    return {step.name: status for step, status in workflow.status()}


def make_diamond(tmp_path: Path, work_dir: Path | None = None, label_b: str = "b", fail: str = "") -> ToyWorkflow:
    """The diamond of the module docstring. raw.txt is written once (if missing). `fail`: the steps that raise, e.g. "b,c"."""
    raw = tmp_path / "raw.txt"
    if not raw.exists():
        raw.write_text("raw")
    work = work_dir or tmp_path / "work"
    return ToyWorkflow(work, [
        write_step(work, "a", [raw]                           , "a.txt", label="a"    , fail="a" in fail.split(",")),
        write_step(work, "b", [work / "a.txt"]                , "b.txt", label=label_b, fail="b" in fail.split(",")),
        write_step(work, "c", [work / "a.txt"]                , "c.txt", label="c"    , fail="c" in fail.split(",")),
        write_step(work, "d", [work / "b.txt", work / "c.txt"], "d.txt", label="d"    , fail="d" in fail.split(",")),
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


def make_barrier_workflow(tmp_path: Path) -> ToyWorkflow:
    work = tmp_path / "work"
    return ToyWorkflow(work, [
        PythonStep(name="left" , function=wait_for_the_other, kwargs=dict(name="left" , output=PathList(work / "left.txt" )),
                   inputs=PathList(), outputs=PathList(work / "left.txt" )),
        PythonStep(name="right", function=wait_for_the_other, kwargs=dict(name="right", output=PathList(work / "right.txt")),
                   inputs=PathList(), outputs=PathList(work / "right.txt")),
    ])


def wait_for_the_other(name: str, output: PathList) -> None:
    BARRIER.wait(timeout=0.5)  # BrokenBarrierError if the other step does not come within 0.5 s
    CALLS.append(name)
    Path(output[0]).write_text(name)


def do_nothing() -> None:
    pass
