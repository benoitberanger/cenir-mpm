"""Workflow: a list of steps (CommandStep, PythonStep) run in a work dir, one after the other. A step whose
outputs exist is skipped.

A workflow is a subclass: it gives its NAME, the TOOLS its commands need, its steps() and its result.

    class Smooth(Workflow):
        NAME  = "smooth"
        TOOLS = {"ANTs": ["SmoothImage"]}

        def __init__(self, image: PathList, workdir: str | os.PathLike[str], sigma: float) -> None:
            super().__init__(workdir)
            self.image    = image
            self.sigma    = sigma
            self.smoothed = self.workdir / "smoothed.nii"

        @property
        def result(self) -> PathList:
            return self.smoothed

        def steps(self) -> list[Step]:
            return [CommandStep(name    = "smooth",
                                command = f"SmoothImage 3 {self.image:in} {self.sigma} {self.smoothed:out} 1")]

    workflow = Smooth(image, workdir, sigma=8.0)
    workflow.print()  # each step: done, or to do
    workflow.run()    # the steps not done, one after the other

A workflow can be plugged into another one, like a step: put it in steps(). It is replaced by its own steps.

    class Process(Workflow):
        NAME  = "process"
        TOOLS = {"FSL": ["fslmaths"]}  # only the tools of its own commands

        def __init__(self, image: PathList, workdir: str | os.PathLike[str]) -> None:
            super().__init__(workdir)
            self.smooth = Smooth(image, self.workdir / "smooth", sigma=8.0)  # its own folder
            self.mask   = self.workdir / "mask.nii"

        @property
        def result(self) -> PathList:
            return self.mask

        def steps(self) -> list[Step | Workflow]:
            mask = CommandStep(name    = "mask",
                               command = f"fslmaths {self.smooth.result:in} -bin {self.mask:out}")
            return [self.smooth, mask]  # run() runs 2 steps: smooth.smooth, mask

No parallel run inside a workflow: to process many subjects at the same time, run one workflow per job (HPC, Slurm).
"""

from __future__ import annotations

import dataclasses
import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import ClassVar, final

from cenir.checks import check_single_pathlist
from cenir.log    import log_to, logged, prefix_prints
from cenir.path   import PathList

from .display import OUTPUT_PREFIX, WORKFLOW_INDENT, StepMessages, file_names, print_title, title
from .step    import CommandStep, Step
from .tools   import check_tools

__all__ = ["Workflow"]  # public API


class Workflow(ABC):
    """The steps of a processing, run in `workdir`, one after the other. Subclass it: set NAME, TOOLS, write steps() and result.

    A step is 'done' when all its outputs exist: run() skips it. Otherwise it is 'to do'. Nothing else is looked at:
    after changing a setting (e.g. sigma) or an input file, the old result is kept.

    To run a step again: delete its outputs, then run(). The steps after it stay 'done', unless run(redo_next_steps=True).
    Do it also when a job was killed (kill -9, Slurm time limit) and the last log does not end with 'succeeded'.

    The log of each step is in workdir/.workflow/<name>.<number>.<step>.log, e.g. b1map.01.register.log,
    or for a plugged workflow (a block) <name>.<number>.<block>.<number>.<step>.log, e.g. preproc.02.b1map.01.register.log,
    written as it comes. run() shows its [logs] part in the terminal too:
        [command]
        SmoothImage 3 scaled.nii 8.0 smoothed.nii 1        <- the command line (or function call)

        [timestamp]
        2026-12-16T14:15:00                                <- the start of the step

        [logs]
        ...                                                <- everything it printed

        [status]
        succeeded                                          <- or 'ended with exit code 2' (outputs written), or 'failed: the error'. Nothing: it was killed
    It is for you: the workflow never reads it.

    Do not override run(): put everything in __init__, result, steps(), header(). A plugged workflow gives only its steps.
    """

    NAME : ClassVar[str]                  = ""  # e.g. "b1map": the start of the log files, and of the printed lines
    TOOLS: ClassVar[dict[str, list[str]]] = {}  # the commands of the CommandSteps: {package: [command, ...]}, checked by run()

    def __init__(self, workdir: str | os.PathLike[str], name: str | None = None) -> None:
        """name: replaces NAME for this object only, e.g. 2 B1 maps plugged in the same workflow: "b1map_anat", "b1map_bold"."""
        if not self.NAME:
            raise TypeError(f"{type(self).__name__}.NAME is not set: it names the log files of the steps")
        if name == "":
            raise ValueError(f"{type(self).__name__}: name is empty: give a name, or None for NAME ({self.NAME!r})")
        workdir = PathList(workdir)
        self.workdir: PathList = check_single_pathlist(workdir)  # must be ONE dir
        self.name    : str      = self.NAME if name is None else name

    @property
    @abstractmethod
    def result(self) -> PathList:
        """The final file(s), for the user or for the workflow that uses this one. PathList(): no result."""

    @abstractmethod
    def steps(self) -> Sequence[Step | Workflow]:
        """The steps, in an order where each step comes after the steps it depends on. Nothing is run.
        A Workflow can be one of them: see all_steps()."""

    def get_next_step_workdir(self, steps: Sequence[Step | Workflow], name:str) -> PathList:
        """Generate the workdir of the next step"""
        return self.workdir / f"{len(steps)+1:02d}_{name}"

    def all_steps(self) -> list[Step]:
        """The steps that run() runs: steps(), where each Workflow is replaced by its own steps, named <name>.<step>,
        e.g. b1map.register."""
        return [located.step for located in self._located_steps()]

    def check_tools(self) -> None:
        """MissingToolError if a tool of TOOLS is not in the PATH (also for the workflows in steps()).
        run() calls it before running anything. Can be called alone, e.g. before submitting a job."""
        check_tools(*[workflow.TOOLS for workflow in self._all_workflows()])

    @final
    @logged
    def run(self,
            log_file       : str | os.PathLike[str] | None = None,
            redo_next_steps: bool                          = False,
            ) -> None:
        """Runs the steps 'to do', in the order of all_steps(). Shows what it does, as it comes:

            ━━━ process (Process) ━━━━━━━━━━━━━            <- a title for each workflow: its name, and its class
                workdir: /data/work

                ━━━ smooth (Smooth) ━━━━━━━━━━━━━━━        <- a workflow plugged into the first one: shown inside it
                [1/2] [1/1] 14:15:00 smooth  already done  <- [the workflow in the first one] [the step in this workflow]

            ━━━ process (Process) ━━━━━━━━━━━━━
            [2/2]       14:15:00 mask    running
                        -> mask.nii                        <- the files that it writes
              │ ...                                        <- what the step prints: also in its log file (see Workflow)
            [2/2]       14:15:45 mask    succeeded     45 s

        log_file       : what is shown in the terminal is also written there (a file that exists is written again)
        redo_next_steps: True -> all the steps after the first one 'to do' run too, even if their outputs exist
                         (an always_run step is not a first one)

        Errors before running anything:
          ValueError         2 steps with the same name
                             a step without outputs (and without always_run), or an always_run step with outputs
                             2 steps that write the same file
                             a command not in TOOLS
          MissingToolError   a tool of TOOLS is not in the PATH
          FileNotFoundError  an input does not exist, and no step before writes it
        Then it creates the workdir of each workflow (and workdir/.workflow, for the logs).
        A step that fails stops the run: see Step.check_result(). RuntimeError if it ends without writing all its outputs.
        If a failed step left its outputs, the files to delete are shown: nothing is deleted here."""
        located_steps = self._located_steps()
        steps         = [located.step for located in located_steps]
        to_run        = self._steps_to_run(steps, redo_next_steps)

        # before running anything
        self._check_steps(steps)
        self.check_tools()
        self._check_inputs(steps, to_run)
        for workflow in self._all_workflows():
            workflow.workdir.mkdir(parents=True, exist_ok=True)

        print_title(f"{self.name} ({type(self).__name__})")
        print(f"    workdir: {self.workdir}", flush=True)
        position_width = max((len(located.position  ) for located in located_steps), default=0)  # to align the messages
        name_width     = max((len(located.short_name) for located in located_steps), default=0)
        title_workflow = self  # the workflow of the last title shown
        for located in located_steps:
            step      = located.step
            messages  = StepMessages(position = f"{located.position  :<{position_width}}",
                                     name     = f"{located.short_name:<{name_width}}")
            step_log  = self.workdir / ".workflow" / f"{self.name}.{located.log_name}.log"
            new_title = located.workflow is not title_workflow
            if new_title or step in to_run:
                print()  # an empty line before a title, and before a step that runs
            with prefix_prints(WORKFLOW_INDENT * located.depth):  # a plugged workflow is shown inside the one that uses it
                if new_title:
                    title_workflow = located.workflow
                    print_title(f"{located.workflow_name} ({type(located.workflow).__name__})")
                if step in to_run:
                    self._run_step(step, step_log, messages, redo_next_steps)
                else:
                    messages.already_done()
        print()
        print_title(f"{self.name}: all done", "green")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(workdir: {self.workdir})"

    def header(self) -> list[str]:
        """The lines under workdir in structure(): what a workflow wants to show (its inputs, settings). Default: nothing."""
        return []

    def structure(self) -> str:
        """For this workflow then those in its steps(): a title `<name> (<class>)`, workdir and header().
        Then each step: its position (the same as in run()), e.g. [2/3] [1/4], what run() will do with it,
        its command line (or function call), its inputs, its outputs. print() shows it in the terminal."""
        lines: list[str] = []
        for workflow in self._all_workflows():
            if lines:
                lines.append("")
            lines.append(title(f"{workflow.name} ({type(workflow).__name__})"))
            lines.append(f"workdir: {workflow.workdir}")
            lines += workflow.header()
        for located in self._located_steps():
            step = located.step
            lines.append("")
            lines.append(f"{located.position} {step.name} : {step.status()}")
            lines.append(f"    {step.description()}")
            lines.append(f"    <- {file_names(step.inputs ) or '-'}")
            lines.append(f"    -> {file_names(step.outputs) or '-'}")
        return "\n".join(lines)

    def print(self) -> None:
        """Shows structure() in the terminal."""
        print(self.structure())

    # --- the parts of run(), in order -----------------------------------------------------------------

    def _steps_to_run(self, steps: list[Step], redo_next_steps: bool) -> list[Step]:
        """The steps not done yet, with the always_run steps. redo_next_steps: also all the steps after the first one to do."""
        to_run = [step for step in steps if not step.is_done()]
        if redo_next_steps:
            to_redo = [step for step in to_run if not step.always_run]  # an always_run step does not start a redo
            if to_redo:
                first  = steps.index(to_redo[0])
                to_run = [step for index, step in enumerate(steps) if step.always_run or index >= first]
        return to_run

    def _check_steps(self, steps: list[Step]) -> None:
        """ValueError if the steps are not well written: their names, their outputs, their commands (see run())."""
        names    = [step.name for step in steps]
        commands = [command
                    for workflow         in self._all_workflows()
                    for package_commands in workflow.TOOLS.values()
                    for command          in package_commands]
        writers: dict[Path, str] = {}  # {output: the name of the step that writes it}
        for step in steps:
            if names.count(step.name) > 1:
                raise ValueError(f"{self.name}: 2 steps named {step.name!r}")  # the messages of run() would be ambiguous
            has_outputs = bool(step.outputs.paths())
            if not has_outputs and not step.always_run:
                raise ValueError(f"{self.name}: the step {step.name!r} has no outputs: it would always be 'done', so never run "
                                 "(or give it always_run=True: it runs at each run())")
            if     has_outputs and     step.always_run:  # it would write them at each run, but the steps that read them stay 'done'
                raise ValueError(f"{self.name}: the step {step.name!r} has always_run=True and outputs: an always_run step writes no files")
            for path in step.outputs.paths():
                if path in writers:  # the 2nd step would be 'done' as soon as the 1st one ran: never run
                    raise ValueError(f"{self.name}: the steps {writers[path]!r} and {step.name!r} both write {path}")
                writers[path] = step.name
            if isinstance(step, CommandStep) and step.program not in commands:
                raise ValueError(f"{self.name}: the step {step.name!r} calls {step.program!r}, which is not in "
                                 f"{type(self).__name__}.TOOLS: add it (in the list of its package), so that run() checks it")

    def _check_inputs(self, steps: list[Step], to_run: list[Step]) -> None:
        """FileNotFoundError if an input of a step to run does not exist, and no step before writes it."""
        written: set[Path] = set()
        missing: list[str] = []
        for step in steps:
            if step in to_run:
                missing += [f"{step.name}: {path}" for path in step.inputs.paths() if path not in written and not path.exists()]
            written.update(step.outputs.paths())
        if missing:
            raise FileNotFoundError("input not found, and written by no step before:\n  " + "\n  ".join(missing))

    def _run_step(self, step: Step, step_log: PathList, messages: StepMessages, redo_next_steps: bool) -> None:
        """Runs ONE step, and says in the terminal when it starts, when it ends, and what to do if it failed."""
        messages.running(step.outputs)
        try:
            status = self._execute_step(step, step_log)
        except BaseException:  # any error, and Ctrl+C: what to do is shown, then it is raised as usual
            advice = [f"see {step_log}"]
            if step.is_done():   # it left its outputs: the next run would skip it
                advice.append(f"to run it again, first delete: {', '.join(str(path) for path in step.outputs.paths())}")
            if redo_next_steps:  # the old outputs of the next steps can still be there
                advice.append("next time, use run(redo_next_steps=True) again")
            messages.failed(advice)
            raise
        messages.ended(status)

    def _execute_step(self, step: Step, step_log: PathList) -> str:
        """Executes ONE step, and writes its log file. Gives its status: "succeeded", or "ended with exit code 2" (its outputs are written).
        Raises if it failed: see Step.check_result(), or if an output is not written."""
        with log_to(step_log, terminal=False):  # a new log. Only in the file
            print(_LOG_START.format(command=step.description(), timestamp=datetime.now().isoformat(timespec="seconds")), end="")
        try:
            with prefix_prints(OUTPUT_PREFIX), log_to(step_log, append=True):  # what the step prints: in the file AND in the terminal, as it comes
                result = step.execute()
                step.check_result(result)  # the step decides if it failed: it raises
            missing = [str(path) for path in step.outputs.paths() if not path.exists()]
            if missing:
                raise RuntimeError(f"{self.name} {step.name}: ended with exit code {result.exit_code}, without writing {', '.join(missing)}")
        except BaseException as error:  # any error, and Ctrl+C: written in the log, then raised as usual
            with log_to(step_log, terminal=False, append=True):
                print(_LOG_END.format(status=f"failed: {type(error).__name__}: {error}"), end="")
            raise
        status = "succeeded" if result.exit_code == 0 else f"ended with exit code {result.exit_code}"
        with log_to(step_log, terminal=False, append=True):
            print(_LOG_END.format(status=status), end="")
        return status

    # --- the workflows and their steps ----------------------------------------------------------------

    def _located_steps(self) -> list[_LocatedStep]:
        """The steps of all_steps(), each one with the workflow it comes from."""
        located_steps: list[_LocatedStep] = []
        items        = self.steps()
        number_width = len(str(len(items)))
        for number, item in enumerate(items, start=1):
            position = f"[{number:>{number_width}}/{len(items)}]"
            log_name = f"{number:02}.{item.name}"
            if isinstance(item, Workflow):
                for located in item._located_steps():
                    located_steps.append(_LocatedStep(
                        step          = dataclasses.replace(located.step, name=f"{item.name}.{located.step.name}"),
                        short_name    = located.short_name,
                        position      = f"{position} {located.position}",
                        log_name      = f"{log_name}.{located.log_name}",
                        workflow      = located.workflow,
                        depth         = located.depth + 1,
                        workflow_name = f"{item.name}.{located.workflow_name}" if located.workflow is not item else item.name,
                    ))
            else:
                located_steps.append(_LocatedStep(
                    step          = item,
                    short_name    = item.name,
                    position      = position,
                    log_name      = log_name,
                    workflow      = self,
                    depth         = 0,
                    workflow_name = self.name,
                ))
        return located_steps

    def _all_workflows(self) -> list[Workflow]:
        """This workflow, then those in its steps(), and those in their steps(), ..."""
        workflows: list[Workflow] = [self]
        for item in self.steps():
            if isinstance(item, Workflow):
                workflows += item._all_workflows()
        return workflows


###############################################################################
# internals
###############################################################################

# the log file of a step
_LOG_TEMPLATE = """\
[command]
{command}

[timestamp]
{timestamp}

[logs]
{logs}
[status]
{status}
"""
_LOG_START, _LOG_END = _LOG_TEMPLATE.split("{logs}")  # the output of the step is written between them, as it comes


@dataclasses.dataclass(kw_only=True)
class _LocatedStep:
    """A step of all_steps(), and the workflow it comes from: for structure() and the messages of run()."""
    step         : Step      # its name is the one of all_steps(), e.g. "b1map.register"
    short_name   : str       # its name in its own workflow, "register"
    position     : str       # "[2/3] [1/4]": the block b1map is 2nd of 3, the step is 1st of 4 in it ; "[1/3]": a step of the main workflow
    log_name     : str       # "02.b1map.01.register" ; "01.register": a step of the main workflow
    workflow     : Workflow  # its own workflow
    workflow_name: str       # e.g. "b1map" ; "middle.b1map" when b1map is plugged into middle, itself plugged into the main one
    depth        : int       # 0: a step of the main workflow, 1: of a workflow plugged into it, ...
