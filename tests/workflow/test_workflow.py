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


# --- run ------------------------------------------------------------------------------------------

class TestRun:

    def test_all_steps_in_order(self, tmp_path):
        make_diamond(tmp_path).run()
        assert CALLS == ["a", "b", "c", "d"]
        assert (tmp_path / "work" / "d.txt").read_text() == "d(b(a(raw)) c(a(raw)))"

    def test_second_run_does_nothing(self, tmp_path, capsys):
        make_diamond(tmp_path).run()
        CALLS.clear()
        capsys.readouterr()
        make_diamond(tmp_path).run()
        assert CALLS == []
        assert terminal_text(capsys.readouterr().out).splitlines() == [
            "━━━ toy (ToyWorkflow)",
            f"    workdir: {tmp_path / 'work'}",
            "[1/4] 14:15:00 a  already done",
            "[2/4] 14:15:00 b  already done",
            "[3/4] 14:15:00 c  already done",
            "[4/4] 14:15:00 d  already done",
            "",
            "━━━ toy: all done",
        ]

    def test_messages(self, tmp_path, capsys):
        """A title for the workflow, then each step: when it starts, the files it writes, when it ends. These steps print nothing."""
        make_diamond(tmp_path).run()
        assert terminal_text(capsys.readouterr().out).splitlines() == [
            "━━━ toy (ToyWorkflow)",
            f"    workdir: {tmp_path / 'work'}",
            "",
            "[1/4] 14:15:00 a  running",
            "      -> a.txt",
            "[1/4] 14:15:00 a  succeeded     0 s",
            "",
            "[2/4] 14:15:00 b  running",
            "      -> b.txt",
            "[2/4] 14:15:00 b  succeeded     0 s",
            "",
            "[3/4] 14:15:00 c  running",
            "      -> c.txt",
            "[3/4] 14:15:00 c  succeeded     0 s",
            "",
            "[4/4] 14:15:00 d  running",
            "      -> d.txt",
            "[4/4] 14:15:00 d  succeeded     0 s",
            "",
            "━━━ toy: all done",
        ]

    def test_messages_aligned(self, tmp_path, capsys):
        """Step names of different lengths: the messages start in the same column."""
        steps = [write_step(tmp_path, "register", [], "a.txt"), write_step(tmp_path, "scale", [], "b.txt")]
        ToyWorkflow(tmp_path / "work", steps).run()
        assert terminal_text(capsys.readouterr().out).splitlines()[2:] == [
            "",
            "[1/2] 14:15:00 register  running",
            "      -> a.txt",
            "[1/2] 14:15:00 register  succeeded     0 s",
            "",
            "[2/2] 14:15:00 scale     running",
            "      -> b.txt",
            "[2/2] 14:15:00 scale     succeeded     0 s",
            "",
            "━━━ toy: all done",
        ]

    def test_title_width(self, tmp_path, capsys):
        """70 characters."""
        ToyWorkflow(tmp_path / "work", []).run()
        assert capsys.readouterr().out.splitlines()[0] == "━━━ toy (ToyWorkflow) ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    def test_one_log_per_step(self, tmp_path):
        """workdir/.workflow/<NAME>.<number>.<step>.log, and no other file."""
        make_diamond(tmp_path).run()
        assert sorted(os.listdir(tmp_path / "work" / ".workflow")) == ["toy.01.a.log", "toy.02.b.log", "toy.03.c.log", "toy.04.d.log"]

    def test_name_replaces_NAME(self, tmp_path, capsys):
        """name= : in the messages, the log names and the title of structure(), for this object only."""
        step     = write_step(tmp_path / "work", "a", [], "a.txt")
        workflow = ToyWorkflow(tmp_path / "work", [step], name="toy_anat")
        workflow.run()
        assert terminal_text(capsys.readouterr().out).splitlines() == [
            "━━━ toy_anat (ToyWorkflow)",
            f"    workdir: {tmp_path / 'work'}",
            "",
            "[1/1] 14:15:00 a  running",
            "      -> a.txt",
            "[1/1] 14:15:00 a  succeeded     0 s",
            "",
            "━━━ toy_anat: all done",
        ]
        assert os.listdir(tmp_path / "work" / ".workflow") == ["toy_anat.01.a.log"]
        assert terminal_text(workflow.structure()).splitlines()[0] == "━━━ toy_anat (ToyWorkflow)"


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

    def test_redo_next_steps_after_an_always_run_step(self, tmp_path):
        """A check (always_run) first: the redo starts at b, as without the check. a is not redone."""
        work  = tmp_path / "work"
        check = PythonStep(name="check", function=record_call, kwargs=dict(name="check"), inputs=PathList(), outputs=PathList(),
                           always_run=True)
        ToyWorkflow(work, [check, write_step(work, "a", [], "a.txt"), write_step(work, "b", [], "b.txt")]).run()
        (work / "b.txt").unlink()
        CALLS.clear()
        ToyWorkflow(work, [check, write_step(work, "a", [], "a.txt"), write_step(work, "b", [], "b.txt")]).run(redo_next_steps=True)
        assert CALLS == ["check", "b"]

    def test_redo_next_steps_nothing_missing(self, tmp_path):
        """No step to do: nothing runs."""
        make_diamond(tmp_path).run()
        CALLS.clear()
        make_diamond(tmp_path).run(redo_next_steps=True)
        assert CALLS == []

    def test_setting_changed_is_not_seen(self, tmp_path):
        """Another setting of b: its output exists, so it is done. The user must delete b.txt to run it again."""
        make_diamond(tmp_path).run()
        assert statuses(make_diamond(tmp_path, label_b="B")) == {"a": "done", "b": "done", "c": "done", "d": "done"}

    def test_logs_are_not_read(self, tmp_path):
        """Without its logs, a step whose outputs exist is still done: nothing runs."""
        make_diamond(tmp_path).run()
        shutil.rmtree(tmp_path / "work" / ".workflow")
        CALLS.clear()
        make_diamond(tmp_path).run()
        assert CALLS == []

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
        """b fails before writing b.txt: the error is raised, c and d never start. b is still to do."""
        workflow = make_diamond(tmp_path, fail="b")
        with pytest.raises(ValueError, match="b failed"):
            workflow.run()
        assert CALLS == ["a", "b"]
        assert statuses(workflow) == {"a": "done", "b": "to do", "c": "to do", "d": "to do"}

    def test_messages_when_a_step_fails(self, tmp_path, capsys):
        """Where to look: its log. It left no output: nothing to delete."""
        with pytest.raises(ValueError, match="b failed"):
            make_diamond(tmp_path, fail="b").run()
        assert terminal_text(capsys.readouterr().out).splitlines() == [
            "━━━ toy (ToyWorkflow)",
            f"    workdir: {tmp_path / 'work'}",
            "",
            "[1/4] 14:15:00 a  running",
            "      -> a.txt",
            "[1/4] 14:15:00 a  succeeded     0 s",
            "",
            "[2/4] 14:15:00 b  running",
            "      -> b.txt",
            "[2/4] 14:15:00 b  FAILED        0 s",
            f"      see {tmp_path / 'work' / '.workflow' / 'toy.02.b.log'}",
        ]

    def test_failed_step_with_old_output(self, tmp_path, capsys):
        """a and b run again, then b fails: its old output is still there, so b would be 'done' next time
        -> what to do is shown."""
        make_diamond(tmp_path).run()
        (tmp_path / "work" / "a.txt").unlink()
        with pytest.raises(ValueError, match="b failed"):
            make_diamond(tmp_path, fail="b").run(redo_next_steps=True)
        b_txt = tmp_path / "work" / "b.txt"
        b_log = tmp_path / "work" / ".workflow" / "toy.02.b.log"
        assert terminal_text(capsys.readouterr().out).splitlines()[-4:] == [
            "[2/4] 14:15:00 b  FAILED        0 s",
            f"      see {b_log}",
            f"      to run it again, first delete: {b_txt}",
            "      next time, use run(redo_next_steps=True) again",
        ]
        assert statuses(make_diamond(tmp_path)) == {"a": "done", "b": "done", "c": "done", "d": "done"}  # nothing is deleted by the workflow


# --- the steps are checked ------------------------------------------------------------------------

class TestCheckedSteps:

    def test_same_name_twice(self, tmp_path):
        steps = [write_step(tmp_path, "a", [], "a1.txt"), write_step(tmp_path, "a", [], "a2.txt")]
        with pytest.raises(ValueError, match="toy: 2 steps named 'a'"):
            ToyWorkflow(tmp_path / "work", steps).run()

    def test_no_outputs(self, tmp_path):
        """Without outputs, a step would always be 'done'."""
        step = PythonStep(name="lazy", function=do_nothing, inputs=PathList(), outputs=PathList())
        with pytest.raises(ValueError, match=r"the step 'lazy' has no outputs: .* \(or give it always_run=True"):
            ToyWorkflow(tmp_path / "work", [step]).run()

    def test_same_output_twice(self, tmp_path):
        """b would be 'done' as soon as a ran: never run."""
        steps = [write_step(tmp_path / "work", "a", [], "a.txt"), write_step(tmp_path / "work", "b", [], "a.txt")]
        with pytest.raises(ValueError, match=f"toy: the steps 'a' and 'b' both write {re.escape(str(tmp_path / 'work' / 'a.txt'))}$"):
            ToyWorkflow(tmp_path / "work", steps).run()
        assert not (tmp_path / "work").exists()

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

    def test_always_run_with_outputs(self, tmp_path):
        """It would write them at each run, but the steps that read them would stay 'done'."""
        step = PythonStep(name="check", function=do_nothing, inputs=PathList(), outputs=PathList(tmp_path / "qc.json"), always_run=True)
        with pytest.raises(ValueError, match="toy: the step 'check' has always_run=True and outputs: an always_run step writes no files"):
            ToyWorkflow(tmp_path / "work", [step]).run()

    def test_empty_name(self, tmp_path):
        with pytest.raises(ValueError, match=r"ToyWorkflow: name is empty: give a name, or None for NAME \('toy'\)"):
            ToyWorkflow(tmp_path / "work", [], name="")

    def test_name_not_set(self, tmp_path):
        with pytest.raises(TypeError, match=r"NoNameWorkflow\.NAME is not set"):
            NoNameWorkflow(tmp_path / "work")

    def test_steps_is_abstract(self, tmp_path):
        with pytest.raises(TypeError, match="abstract method steps"):
            NoStepsWorkflow(tmp_path / "work")

    def test_result_is_abstract(self, tmp_path):
        with pytest.raises(TypeError, match="abstract method result"):
            NoResultWorkflow(tmp_path / "work")


# --- workdir ----------------------------------------------------------------------------------------

class TestWorkDir:

    @pytest.mark.parametrize("kind", [str, Path, PathList], ids=["str", "Path", "PathList"])
    def test_kinds(self, tmp_path, kind):
        workflow = ToyWorkflow(kind(tmp_path / "work"), [])
        assert workflow.workdir == [tmp_path / "work"]

    def test_pathlist_of_2_raises(self, tmp_path):
        with pytest.raises(ValueError, match="workdir: expected 1 path, got 2"):
            ToyWorkflow(PathList([tmp_path / "work1", tmp_path / "work2"]), [])

    def test_get_next_step_workdir(self, tmp_path):
        """2 steps are already in the list: the next one is the number 03."""
        workflow = ToyWorkflow(tmp_path / "work", [])
        steps    = [write_step(tmp_path, "a", [], "a.txt"), write_step(tmp_path, "b", [], "b.txt")]
        assert workflow.get_next_step_workdir(steps, "Denoising") == PathList(tmp_path / "work" / "03_Denoising")


# --- a step with always_run=True ----------------------------------------------------------------------

class TestAlwaysRun:

    def test_runs_at_each_run(self, tmp_path):
        """No outputs: allowed. The second run runs it again."""
        check = PythonStep(name="check", function=record_call, kwargs=dict(name="check"), inputs=PathList(), outputs=PathList(),
                           always_run=True)
        ToyWorkflow(tmp_path / "work", [check]).run()
        ToyWorkflow(tmp_path / "work", [check]).run()
        assert CALLS == ["check", "check"]

    def test_message_without_outputs(self, tmp_path, capsys):
        """No file to show: '-'."""
        check = PythonStep(name="check", function=record_call, kwargs=dict(name="check"), inputs=PathList(), outputs=PathList(),
                           always_run=True)
        ToyWorkflow(tmp_path / "work", [check]).run()
        assert terminal_text(capsys.readouterr().out).splitlines()[3:5] == [
            "[1/1] 14:15:00 check  running",
            "[1/1] 14:15:00 check  succeeded     0 s",
        ]


# --- a workflow plugged into another one ------------------------------------------------------------

class TestWorkflowInAWorkflow:
    """steps() can contain a Workflow: it is replaced by its own steps, shown with 2 numbers: the block, then the step in the block."""

    def test_steps_run_in_order(self, tmp_path, capsys):
        make_plugged(tmp_path).run()
        assert terminal_text(capsys.readouterr().out).splitlines() == [
            "━━━ toy (ToyWorkflow)",
            f"    workdir: {tmp_path / 'work'}",
            "",
            "[1/3]       14:15:00 first  running",
            "            -> first.txt",
            "[1/3]       14:15:00 first  succeeded     0 s",
            "",
            "    ━━━ inner (InnerWorkflow)",
            "    [2/3] [1/2] 14:15:00 a      running",
            "                -> a.txt",
            "    [2/3] [1/2] 14:15:00 a      succeeded     0 s",
            "",
            "    [2/3] [2/2] 14:15:00 b      running",
            "                -> b.txt",
            "    [2/3] [2/2] 14:15:00 b      succeeded     0 s",
            "",
            "━━━ toy (ToyWorkflow)",
            "[3/3]       14:15:00 last   running",
            "            -> last.txt",
            "[3/3]       14:15:00 last   succeeded     0 s",
            "",
            "━━━ toy: all done",
        ]

    def test_files_in_their_own_workdir(self, tmp_path):
        """Each workflow writes its files in its own workdir (created by run())."""
        make_plugged(tmp_path).run()
        assert sorted(os.listdir(tmp_path / "work"          )) == [".workflow", "first.txt", "inner", "last.txt"]
        assert sorted(os.listdir(tmp_path / "work" / "inner")) == ["a.txt", "b.txt"]

    def test_logs_in_the_main_workdir(self, tmp_path):
        make_plugged(tmp_path).run()
        assert sorted(os.listdir(tmp_path / "work" / ".workflow")) == [
            "toy.01.first.log", "toy.02.inner.01.a.log", "toy.02.inner.02.b.log", "toy.03.last.log"]

    def test_several_levels(self, tmp_path):
        """A workflow, in a workflow, in a workflow."""
        step   = write_step(tmp_path / "inner", "a", [], "a.txt")
        inner  = InnerWorkflow(tmp_path / "inner" , [step])
        middle = ToyWorkflow  (tmp_path / "middle", [inner])
        outer  = ToyWorkflow  (tmp_path / "outer" , [middle])
        outer.run()
        assert [step.name for step in outer.all_steps()] == ["toy.inner.a"]
        assert (tmp_path / "inner" / "a.txt").exists()

    def test_redo_next_steps(self, tmp_path):
        """A file of the main workflow is deleted: the steps of the plugged workflow run again too."""
        make_plugged(tmp_path).run()
        (tmp_path / "work" / "first.txt").unlink()
        CALLS.clear()
        make_plugged(tmp_path).run(redo_next_steps=True)
        assert CALLS == ["first", "a", "b", "last"]

    def test_command_in_the_tools_of_the_plugged_workflow(self, tmp_path):
        """ToyWorkflow has no TOOLS: those of BashWorkflow are used."""
        out   = tmp_path / "inner" / "out.txt"
        inner = BashWorkflow(tmp_path / "inner", [bash_step("touch out.txt", out)])
        ToyWorkflow(tmp_path / "work", [inner]).run()
        assert out.exists()

    def test_same_workflow_twice_with_2_names(self, tmp_path, capsys):
        work  = tmp_path / "work"
        anat  = InnerWorkflow(work / "anat", [write_step(work / "anat", "a", [], "a.txt")], name="inner_anat")
        bold  = InnerWorkflow(work / "bold", [write_step(work / "bold", "a", [], "a.txt")], name="inner_bold")
        ToyWorkflow(work, [anat, bold]).run()
        assert terminal_text(capsys.readouterr().out).splitlines()[2:-2] == [
            "",
            "    ━━━ inner_anat (InnerWorkflow)",
            "    [1/2] [1/1] 14:15:00 a  running",
            "                -> a.txt",
            "    [1/2] [1/1] 14:15:00 a  succeeded     0 s",
            "",
            "    ━━━ inner_bold (InnerWorkflow)",
            "    [2/2] [1/1] 14:15:00 a  running",
            "                -> a.txt",
            "    [2/2] [1/1] 14:15:00 a  succeeded     0 s",
        ]

    def test_missing_tools_of_all_workflows_in_one_error(self, tmp_path, monkeypatch):
        """Tools missing in the main and the plugged workflow."""
        monkeypatch.setenv("PATH", str(tmp_path))  # an empty dir: no tool
        first = write_step(tmp_path / "work", "first", [], "first.txt")
        inner = TouchWorkflow(tmp_path / "work" / "inner", [])
        with pytest.raises(MissingToolError, match=r"^2 tools not found in the PATH: bash \(bash\), coreutils \(touch\)\n"):
            BashWorkflow(tmp_path / "work", [first, inner]).run()

    def test_structure(self, tmp_path):
        """The header of the main workflow, then the one of the plugged workflow, then the steps."""
        lines = terminal_text(make_plugged(tmp_path).structure()).splitlines()
        assert lines[:7] == [
            "━━━ toy (ToyWorkflow)",
            f"workdir: {tmp_path / 'work'}",
            "",
            "━━━ inner (InnerWorkflow)",
            f"workdir: {tmp_path / 'work' / 'inner'}",
            "",
            "[1/3] first : to do",
        ]
        assert lines[11] == "[2/3] [1/2] inner.a : to do"


# --- tools ------------------------------------------------------------------------------------------

class TestTools:
    """CommandSteps with a real command (touch, bash), declared in TOOLS."""

    def test_missing_tool_writes_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path))  # an empty dir: no tool
        out      = tmp_path / "work" / "out.txt"
        workflow = TouchWorkflow(tmp_path / "work", [CommandStep(name="touch", command=f"touch {out}", inputs=PathList(), outputs=PathList(out))])
        with pytest.raises(MissingToolError, match=r"coreutils \(touch\)"):
            workflow.run()
        assert not (tmp_path / "work").exists()

    def test_command_fails_but_writes_its_output(self, tmp_path):
        """Exit code 2, but the output exists: the next step runs. The exit code is in the log."""
        out1     = tmp_path / "work" / "out1.txt"
        out2     = tmp_path / "work" / "out2.txt"
        step1    = bash_step("echo oops; touch out1.txt; exit 2", out1)
        step2    = PythonStep(name="hello", function=print_and_write, kwargs=dict(output=PathList(out2)), inputs=PathList(out1), outputs=PathList(out2))
        workflow = BashWorkflow(tmp_path / "work", [step1, step2])
        workflow.run()
        assert statuses(workflow) == {"bash": "done", "hello": "done"}
        assert read_log(tmp_path, "toy.01.bash.log") == expected_log(step1, logs="oops\n", status="ended with exit code 2")


# --- after a step: its log, check_result() ---------------------------------------------------------

class TestLogAndCheckResult:

    def test_log_of_a_command(self, tmp_path):
        """4 sections: the command line, when it started, what it printed, if it succeeded."""
        out      = tmp_path / "work" / "out.txt"
        step     = bash_step("echo hello; touch out.txt", out)
        BashWorkflow(tmp_path / "work", [step]).run()
        assert read_log(tmp_path, "toy.01.bash.log") == (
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
        step     = bash_step("echo 'a b' | awk '{print $2}'; touch out.txt", out)
        BashWorkflow(tmp_path / "work", [step]).run()
        assert "{print $2}" in step.description()
        assert read_log(tmp_path, "toy.01.bash.log") == expected_log(step, logs="b\n", status="succeeded")

    def test_timestamp(self, tmp_path):
        """The start of the step, e.g. 2026-12-16T14:15:00 (no fraction of a second)."""
        before   = datetime.now().replace(microsecond=0)
        BashWorkflow(tmp_path / "work", [bash_step("touch out.txt", tmp_path / "work" / "out.txt")]).run()
        lines    = (tmp_path / "work" / ".workflow" / "toy.01.bash.log").read_text().splitlines()
        assert before <= datetime.fromisoformat(lines[lines.index("[timestamp]") + 1]) <= datetime.now()

    def test_output_without_newline_at_the_end(self, tmp_path):
        """[status] still starts on its own line."""
        workflow = BashWorkflow(tmp_path / "work", [bash_step("printf hello; touch out.txt", tmp_path / "work" / "out.txt")])
        workflow.run()
        assert read_log(tmp_path, "toy.01.bash.log").endswith("[logs]\nhello\n[status]\nsucceeded\n")
        assert statuses(workflow) == {"bash": "done"}

    def test_log_when_an_output_is_not_written(self, tmp_path):
        out      = tmp_path / "work" / "out.txt"
        step     = bash_step("echo hello", out)
        with pytest.raises(RuntimeError, match="ended with exit code 0, without writing"):
            BashWorkflow(tmp_path / "work", [step]).run()
        assert read_log(tmp_path, "toy.01.bash.log") == expected_log(step, logs="hello\n", status=f"failed: RuntimeError: toy bash: ended with exit code 0, without writing {out}")

    def test_log_of_a_python_step_that_fails(self, tmp_path):
        """The same 4 sections: the function call, when it started, what it printed before the error, the error."""
        out      = tmp_path / "work" / "out.txt"
        step     = PythonStep(name="hello", function=print_and_raise, inputs=PathList(), outputs=PathList(out))
        with pytest.raises(ValueError, match="a Python error"):
            ToyWorkflow(tmp_path / "work", [step]).run()
        assert read_log(tmp_path, "toy.01.hello.log") == expected_log(step, logs="hello\n", status="failed: ValueError: a Python error")

    def test_log_of_the_last_run_only(self, tmp_path):
        """A step that runs again: its log is written again, not appended."""
        out      = tmp_path / "work" / "out.txt"
        step     = bash_step("echo hello; touch out.txt", out)
        BashWorkflow(tmp_path / "work", [step]).run()
        out.unlink()
        BashWorkflow(tmp_path / "work", [step]).run()
        assert read_log(tmp_path, "toy.01.bash.log") == expected_log(step, logs="hello\n", status="succeeded")

    def test_step_output_is_shown_in_the_terminal(self, tmp_path, capsys):
        """Between the messages of run(): only what the step prints (hello), not the other sections of its log file."""
        step = bash_step("echo hello; touch out.txt", tmp_path / "work" / "out.txt")
        BashWorkflow(tmp_path / "work", [step]).run()
        assert terminal_text(capsys.readouterr().out).splitlines() == [
            "━━━ toy (BashWorkflow)",
            f"    workdir: {tmp_path / 'work'}",
            "",
            "[1/1] 14:15:00 bash  running",
            "      -> out.txt",
            "  │ hello",
            "[1/1] 14:15:00 bash  succeeded     0 s",
            "",
            "━━━ toy: all done",
        ]

    def test_output_of_a_failed_step_is_shown_in_the_terminal(self, tmp_path, capsys):
        """No need to open the log file."""
        step = bash_step("echo oops; exit 2", tmp_path / "work" / "out.txt")
        with pytest.raises(RuntimeError, match="ended with exit code 2"):
            BashWorkflow(tmp_path / "work", [step]).run()
        assert terminal_text(capsys.readouterr().out).splitlines() == [
            "━━━ toy (BashWorkflow)",
            f"    workdir: {tmp_path / 'work'}",
            "",
            "[1/1] 14:15:00 bash  running",
            "      -> out.txt",
            "  │ oops",
            "[1/1] 14:15:00 bash  FAILED        0 s",
            f"      see {tmp_path / 'work' / '.workflow' / 'toy.01.bash.log'}",
        ]

    def test_output_without_newline_at_the_end_in_the_terminal(self, tmp_path, capsys):
        """The next message still starts on its own line."""
        step = bash_step("printf hello; touch out.txt", tmp_path / "work" / "out.txt")
        BashWorkflow(tmp_path / "work", [step]).run()
        assert terminal_text(capsys.readouterr().out).splitlines()[5:7] == [
            "  │ hello",
            "[1/1] 14:15:00 bash  succeeded     0 s",
        ]

    def test_exit_code_not_0_is_shown_in_the_terminal(self, tmp_path, capsys):
        """The output is written: not a failure, but it is said."""
        step = bash_step("touch out.txt; exit 2", tmp_path / "work" / "out.txt")
        BashWorkflow(tmp_path / "work", [step]).run()
        assert terminal_text(capsys.readouterr().out).splitlines()[5] == "[1/1] 14:15:00 bash  ended with exit code 2  0 s"

    def test_run_log_file(self, tmp_path, capsys):
        """run(log_file=...): all that the terminal shows, also in the file."""
        out      = tmp_path / "work" / "out.txt"
        step     = bash_step("echo hello; touch out.txt", out)
        BashWorkflow(tmp_path / "work", [step]).run(log_file=tmp_path / "sub1.log")
        assert "\n  │ hello\n" in (tmp_path / "sub1.log").read_text()
        assert capsys.readouterr().out == (tmp_path / "sub1.log").read_text()

    def test_override(self, tmp_path):
        """A tool that prints ERROR but exits with 0: the step catches it in check_result()."""
        out      = tmp_path / "work" / "out.txt"
        step     = ErrorInLogStep(name="bash", command=f"bash -c 'echo ERROR: no license; touch {out}'", inputs=PathList(), outputs=PathList(out))
        with pytest.raises(RuntimeError, match="bash: ERROR in its log"):
            BashWorkflow(tmp_path / "work", [step]).run()
        assert read_log(tmp_path, "toy.01.bash.log").endswith("[status]\nfailed: RuntimeError: bash: ERROR in its log\n")


# --- display ----------------------------------------------------------------------------------------

class TestDisplay:

    def test_structure(self, tmp_path):
        workflow = make_diamond(tmp_path)
        steps    = workflow.steps()
        assert terminal_text(workflow.structure()).splitlines() == [
            "━━━ toy (ToyWorkflow)",
            f"workdir: {tmp_path / 'work'}",
            "",
            "[1/4] a : to do",
            f"    {steps[0].description()}",
            "    <- raw.txt",
            "    -> a.txt",
            "",
            "[2/4] b : to do",
            f"    {steps[1].description()}",
            "    <- a.txt",
            "    -> b.txt",
            "",
            "[3/4] c : to do",
            f"    {steps[2].description()}",
            "    <- a.txt",
            "    -> c.txt",
            "",
            "[4/4] d : to do",
            f"    {steps[3].description()}",
            "    <- b.txt, c.txt",
            "    -> d.txt",
        ]

    def test_structure_shows_the_status(self, tmp_path):
        """The status of Step.status(), after the step name."""
        make_diamond(tmp_path).run()
        assert make_diamond(tmp_path).structure().splitlines()[3] == "[1/4] a : done"

    def test_structure_writes_nothing(self, tmp_path):
        make_diamond(tmp_path).structure()
        assert not (tmp_path / "work").exists()

    def test_structure_command_step_without_inputs(self, tmp_path):
        """A CommandStep: its command line ; no input: '-'."""
        out      = tmp_path / "work" / "out.txt"
        workflow = TouchWorkflow(tmp_path / "work", [CommandStep(name="touch", command=f"touch {out}", inputs=PathList(), outputs=PathList(out))])
        assert workflow.structure().splitlines()[3:] == [
            "[1/1] touch : to do",
            f"    touch {out}",
            "    <- -",
            "    -> out.txt",
        ]

    def test_repr(self, tmp_path):
        """No status: no file is looked at (a debugger calls repr() often)."""
        assert repr(make_diamond(tmp_path)) == f"ToyWorkflow(workdir: {tmp_path / 'work'})"

    def test_print(self, tmp_path, capsys):
        workflow = make_diamond(tmp_path)
        workflow.print()
        assert capsys.readouterr().out == workflow.structure() + "\n"


# --- helpers --------------------------------------------------------------------------------------

CALLS: list[str] = []  # the steps run, in order


@pytest.fixture(autouse=True)
def clear_calls():
    CALLS.clear()


def terminal_text(text: str) -> str:
    """What run() or print() shows in the terminal, with a fixed time and duration (the real ones change at each run), and the end of the titles removed."""
    text = re.sub(r"\d\d:\d\d:\d\d", "14:15:00", text)
    text = re.sub(r"  \d+ s\n"         , "  0 s\n" , text)
    return re.sub(r" ━+\n"             , "\n"      , text)


def read_log(tmp_path: Path, name: str) -> str:
    """The text of the log work/.workflow/<name>, with a fixed date: the real one changes at each run."""
    path = tmp_path / "work" / ".workflow" / name
    return re.sub(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", "2026-12-16T14:15:00", path.read_text())


def expected_log(step: Step, logs: str, status: str) -> str:
    """The log of a step, as read_log() gives it."""
    return f"[command]\n{step.description()}\n\n[timestamp]\n2026-12-16T14:15:00\n\n[logs]\n{logs}\n[status]\n{status}\n"


class ToyWorkflow(Workflow):
    """A workflow whose steps are given: to test the engine alone."""
    NAME = "toy"

    def __init__(self, workdir, steps: list[Step | Workflow], name: str | None = None) -> None:
        super().__init__(workdir, name)
        self._steps = steps

    @property
    def result(self) -> PathList:
        return PathList()

    def steps(self) -> list[Step | Workflow]:
        return self._steps


class InnerWorkflow(ToyWorkflow):
    """The one plugged into a ToyWorkflow."""
    NAME = "inner"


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
    @property
    def result(self) -> PathList:
        return PathList()

    def steps(self) -> list[Step]:
        return []


class NoStepsWorkflow(Workflow):
    NAME = "nosteps"

    @property
    def result(self) -> PathList:
        return PathList()


class NoResultWorkflow(Workflow):
    NAME = "noresult"

    def steps(self) -> list[Step]:
        return []


def statuses(workflow: Workflow) -> dict[str, str]:
    """{step name: status}: easy to compare."""
    return {step.name: step.status() for step in workflow.steps()}


def make_diamond(tmp_path: Path, label_b: str = "b", fail: str = "") -> ToyWorkflow:
    """The diamond of the module docstring. raw.txt is written once (if missing). `fail`: the step that raises."""
    raw = tmp_path / "raw.txt"
    if not raw.exists():
        raw.write_text("raw")
    work = tmp_path / "work"
    return ToyWorkflow(work, [
        write_step(work, "a", [raw]                           , "a.txt", label="a"    , fail=fail == "a"),
        write_step(work, "b", [work / "a.txt"]                , "b.txt", label=label_b, fail=fail == "b"),
        write_step(work, "c", [work / "a.txt"]                , "c.txt", label="c"    , fail=fail == "c"),
        write_step(work, "d", [work / "b.txt", work / "c.txt"], "d.txt", label="d"    , fail=fail == "d"),
    ])


def make_plugged(tmp_path: Path) -> ToyWorkflow:
    """first, then an InnerWorkflow (a, b) in its own folder, then last. Each step reads the file of the step before."""
    work  = tmp_path / "work"
    inner = work / "inner"
    return ToyWorkflow(work, [
        write_step(work, "first", [], "first.txt"),
        InnerWorkflow(inner, [write_step(inner, "a", [work / "first.txt"], "a.txt"),
                              write_step(inner, "b", ["a.txt"]           , "b.txt")]),
        write_step(work, "last", [inner / "b.txt"], "last.txt"),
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


def record_call(name: str) -> None:
    CALLS.append(name)
