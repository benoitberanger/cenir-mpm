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
from cenir.log    import log_to, logged
from cenir.path   import PathList

from .step  import CommandStep, Step
from .tools import check_tools

__all__ = ["Workflow"]  # public API


class Workflow(ABC):
    """The steps of a processing, run in `workdir`, one after the other. Subclass it: set NAME, TOOLS, write steps() and result.

    A step is 'done' when all its outputs exist: run() skips it. Otherwise it is 'to do'. Nothing else is looked at:
    after changing a setting (e.g. sigma) or an input file, the old result is kept.

    To run a step again: delete its outputs, then run(). The steps after it stay 'done', unless run(redo_next_steps=True).
    Do it also when a job was killed (kill -9, Slurm time limit) and the last log does not end with 'succeeded'.

    The log of each step is in workdir/.workflow/<name>_<number>_<step>.log, e.g. b1map_01_register.log,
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
        all_steps: list[Step] = []
        for item in self.steps():
            if isinstance(item, Workflow):
                all_steps += [dataclasses.replace(step, name=f"{item.name}.{step.name}") for step in item.all_steps()]
            else:
                all_steps.append(item)
        return all_steps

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
        """Runs the steps 'to do', in the order of all_steps(). Shows one line per step. For a step that runs, what it prints too, as it comes:
        the [logs] part of its log file (see Workflow).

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
        # the steps to run
        steps  = self.all_steps()
        to_run = [step for step in steps if not step.is_done()]  # with the always_run steps
        if redo_next_steps:
            to_redo = [step for step in to_run if not step.always_run]  # an always_run step does not start a redo
            if to_redo:
                first  = steps.index(to_redo[0])
                to_run = [step for index, step in enumerate(steps) if step.always_run or index >= first]

        # check the steps and the tools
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
        self.check_tools()

        # check the inputs: they must exist, or be written by a step before
        written: set[Path] = set()
        missing: list[str] = []
        for step in steps:
            if step in to_run:
                missing += [f"{step.name}: {path}" for path in step.inputs.paths() if path not in written and not path.exists()]
            written.update(step.outputs.paths())
        if missing:
            raise FileNotFoundError("input not found, and written by no step before:\n  " + "\n  ".join(missing))

        # run
        for workflow in self._all_workflows():
            workflow.workdir.mkdir(parents=True, exist_ok=True)
        print(f"{self.name}: workdir is {self.workdir}", flush=True)
        width = max((len(name) for name in names), default=0)  # to align the messages
        for number, step in enumerate(steps, start=1):
            title = f"{self.name} {step.name:<{width}}"
            if step not in to_run:
                print(f"{title}: already done -> {_names(step.outputs)}", flush=True)
                continue
            print(f"{title}: running -> {_names(step.outputs) or '-'}", flush=True)
            step_log = self.workdir / ".workflow" / f"{self.name}_{number:02}_{step.name}.log"
            try:
                with log_to(step_log, terminal=False):  # a new log. Only in the file
                    print(_LOG_START.format(command=step.description(), timestamp=datetime.now().isoformat(timespec="seconds")), end="")
                with log_to(step_log, append=True):     # what the step prints: in the file AND in the terminal, as it comes
                    result = step.execute()
                if result.log and not result.log.endswith("\n"):
                    print(flush=True)                   # only in the terminal: the next message starts on its own line
                with log_to(step_log, append=True):
                    step.check_result(result)           # the step decides if it failed: it raises
                missing = [str(path) for path in step.outputs.paths() if not path.exists()]
                if missing:
                    raise RuntimeError(f"{self.name} {step.name}: ended with exit code {result.exit_code}, without writing {', '.join(missing)}")
                status = "succeeded" if result.exit_code == 0 else f"ended with exit code {result.exit_code}"
                with log_to(step_log, terminal=False, append=True):
                    print(_LOG_END.format(status=status), end="")
            except BaseException as error:  # any error, and Ctrl+C: written in the log, then raised as usual
                with log_to(step_log, terminal=False, append=True):
                    print(_LOG_END.format(status=f"failed: {type(error).__name__}: {error}"), end="")
                print(f"{title}: FAILED, see {step_log}", flush=True)
                if step.is_done():   # it left its outputs: the next run would skip it
                    print(f"{title}: to run it again, first delete: {', '.join(str(path) for path in step.outputs.paths())}", flush=True)
                if redo_next_steps:  # the old outputs of the next steps can still be there
                    print(f"{title}: next time, use run(redo_next_steps=True) again", flush=True)
                raise
        print(f"{self.name}: all done", flush=True)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(workdir: {self.workdir})"

    def header(self) -> list[str]:
        """The lines under workdir in structure(): what a workflow wants to show (its inputs, settings). Default: nothing."""
        return []

    def structure(self) -> str:
        """For this workflow then those in its steps(): a title `<class> (<name>)`, workdir and header().
        Then each step: what run() will do with it, its command line (or function call), its inputs, its outputs.
        print() shows it in the terminal."""
        lines: list[str] = []
        for workflow in self._all_workflows():
            if lines:
                lines.append("")
            lines.append(f"{type(workflow).__name__} ({workflow.name})")
            lines.append(f"workdir: {workflow.workdir}")
            lines += workflow.header()
        for number, step in enumerate(self.all_steps(), start=1):
            lines.append("")
            lines.append(f"[{number}] {step.name} : {step.status()}")
            lines.append(f"    {step.description()}")
            lines.append(f"    <- {_names(step.inputs ) or '-'}")
            lines.append(f"    -> {_names(step.outputs) or '-'}")
        return "\n".join(lines)

    def print(self) -> None:
        """Shows structure() in the terminal."""
        print(self.structure())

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


def _names(pathlist: PathList) -> str:
    """The file names, groups removed, e.g. 'b1map_3_field_scaled.nii, b1map_4_field_smoothed.nii' ; '' for none."""
    return ", ".join(path.name for path in pathlist.paths())
