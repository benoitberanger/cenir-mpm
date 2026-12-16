"""Workflow: a list of steps (CommandStep, PythonStep) run in a work dir, one after the other. A step whose
outputs exist is skipped.

A workflow is a subclass: it gives its NAME, the TOOLS its commands need, and its steps().

    class Smooth(Workflow):
        NAME  = "smooth"
        TOOLS = {"ANTs": ["SmoothImage"]}

        def __init__(self, image: PathList, work_dir: PathList, sigma: float) -> None:
            super().__init__(work_dir)
            self.image  = image
            self.sigma  = sigma
            self.result = self.work_dir / "smoothed.nii"

        def steps(self) -> list[Step]:
            return [CommandStep(name    = "smooth",
                                command = ["SmoothImage", "3", str(self.image[0]), str(self.sigma), str(self.result[0]), "1"],
                                inputs  = self.image,
                                outputs = self.result)]

    workflow = Smooth(image, work_dir, sigma=8.0)
    workflow.print()  # each step: done, or to do
    workflow.run()    # the steps not done, one after the other

No parallel run inside a workflow: to process many subjects at the same time, run one workflow per job (HPC, Slurm).
"""

from __future__ import annotations

import os
import subprocess
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import ClassVar

from cenir.command import RunResult
from cenir.log     import log_to, logged
from cenir.path    import PathList

from .step  import CommandStep, Step
from .tools import check_tools

__all__ = ["Workflow"]  # public API


class Workflow(ABC):
    """The steps of a processing, run in `work_dir`, one after the other. Subclass it: set NAME, TOOLS, write steps().

    When a step runs (Step.is_done(), print() shows it before running):
      'to do'    an output is missing
      'done'     skipped: all its outputs exist

    Nothing else is looked at, each step on its own. To run a step again, delete its outputs (or use another work_dir).
    The next steps, made from its old outputs, stay 'done': run(redo_next_steps=True) runs them too. Do it:
      - after changing a setting (e.g. sigma) or an input file: it is not seen, the old result is kept
      - after a step that failed, or was stopped, but left a file: run() shows the files to delete.
        When the job was killed (kill -9, Slurm time limit), nothing is shown: check that the last log ends with 'succeeded'

    When a step runs:
      - run() shows one line: 'b1map smooth: running -> b1map_4_field_smoothed.nii'. The details are in its log
      - its log is written as it comes in work_dir/.workflow/<NAME>_<step>.log: also when it failed, or was stopped.
        It is for you: the workflow never reads it
          [command]
          SmoothImage 3 scaled.nii 8.0 smoothed.nii 1        <- the command line (or function call)

          [timestamp]
          2026-12-16T14:15:00                                <- the start of the step

          [logs]
          ...                                                <- everything it printed

          [status]
          succeeded                                          <- or 'failed: the error'. Nothing: it was killed
      - check_result() decides if it failed, from its exit code and its log: by default, exit code not 0.
        A workflow can override it (e.g. a tool that prints ERROR but exits with 0)
    """

    NAME : ClassVar[str]                  = ""  # e.g. "b1map": the start of the log files, and of the printed lines
    TOOLS: ClassVar[dict[str, list[str]]] = {}  # the commands of the CommandSteps: {package: [command, ...]}, checked by run()

    def __init__(self, work_dir: str | os.PathLike[str] | PathList) -> None:
        if not self.NAME:
            raise TypeError(f"{type(self).__name__}.NAME is not set: it names the log files of the steps")
        self._work_dir: Path     = PathList(work_dir).single("work_dir")  # must be ONE dir. For the code of this class
        self.work_dir : PathList = PathList(self._work_dir)               # for the user and the subclasses: self.work_dir / "a.nii"

    @abstractmethod
    def steps(self) -> list[Step]:
        """The steps, in an order where each step comes after the steps it depends on. Nothing is run."""

    def check_tools(self) -> None:
        """MissingToolError if a tool of TOOLS is not in the PATH. run() calls it before running anything.
        Can be called alone, e.g. before submitting a job."""
        check_tools(self.TOOLS)

    @logged
    def run(self,
            log_file       : str | Path | None = None,
            redo_next_steps: bool              = False,
            ) -> None:
        """Runs the steps not done, one after the other, in the order of steps().
        Shows one line per step. The command line and the output of a step are in its log, not in the terminal.
        log_file: what is shown in the terminal is also written there. A file that exists is written again (see cenir.log).
        redo_next_steps: True -> all the steps after the first one 'to do' run too, even if their outputs exist.
                         E.g. after deleting the output of a step, to make it again with another setting.

        Before running anything:
          - the steps are checked. ValueError: same name twice, a step without outputs, a command not in TOOLS
          - the tools are checked: MissingToolError
          - each input of a step that runs must exist, or be written by a step before it: FileNotFoundError
        Then, for each step:
          - shown: 'already done' or 'running', and its outputs
          - its log is written as it comes in work_dir/.workflow/<NAME>_<step>.log (its last run only), in 4 sections:
            [command], [timestamp], [logs], [status] (see the class docstring). To follow it: `tail -f`
          - check_result() decides if it failed (by default: exit code not 0 -> subprocess.CalledProcessError):
            'FAILED' and the path of its log are shown, the error is raised at once, the next steps do not run
          - a step that ends without writing all its outputs: RuntimeError
          - a step that fails but whose outputs exist: the files to delete before the next run are shown (nothing is deleted here)"""
        # the steps to run
        steps  = self.steps()
        to_run = [step for step in steps if not step.is_done()]
        if redo_next_steps and to_run:
            to_run = steps[steps.index(to_run[0]):]  # the first one to run, and all the steps after it

        # check the steps and the tools
        names    = [step.name for step in steps]
        commands = [command for package_commands in self.TOOLS.values() for command in package_commands]
        for step in steps:
            if names.count(step.name) > 1:
                raise ValueError(f"{self.NAME}: 2 steps named {step.name!r}")  # they would write the same log
            if not step.outputs.paths():
                raise ValueError(f"{self.NAME}: the step {step.name!r} has no outputs: it would always be 'done', so never run")
            if isinstance(step, CommandStep) and step.command and step.command[0] not in commands:
                raise ValueError(f"{self.NAME}: the step {step.name!r} calls {step.command[0]!r}, which is not in "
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
        print(f"{self.NAME}: work_dir is {self._work_dir}", flush=True)
        width = max((len(name) for name in names), default=0)  # to align the messages
        for step in steps:
            title = f"{self.NAME} {step.name:<{width}}"
            if step not in to_run:
                print(f"{title}: already done -> {_names(step.outputs)}", flush=True)
                continue
            print(f"{title}: running -> {_names(step.outputs)}", flush=True)
            step_log = self._work_dir / ".workflow" / f"{self.NAME}_{step.name}.log"
            try:
                with log_to(step_log, terminal=False):  # a new log, written as it comes: also there if the step fails
                    print(f"[command]\n{step.description()}\n")
                    print(f"[timestamp]\n{datetime.now().isoformat(timespec='seconds')}\n")
                    print("[logs]")
                    result = step.execute()
                    self.check_result(step, result)  # the workflow decides if the step failed: it raises
                    if not step.is_done():
                        missing = [str(path) for path in step.outputs.paths() if not path.exists()]
                        raise RuntimeError(f"{self.NAME} {step.name}: ended without writing {', '.join(missing)}")
                    print("\n[status]\nsucceeded")
            except BaseException as error:  # any error, and Ctrl+C: written in the log, then raised as usual
                with log_to(step_log, terminal=False, append=True):
                    print(f"\n[status]\nfailed: {type(error).__name__}: {error}")
                print(f"{title}: FAILED, see {step_log}", flush=True)
                if step.is_done():   # it left its outputs: the next run would skip it
                    print(f"{title}: to run it again, first delete: {', '.join(str(path) for path in step.outputs.paths())}", flush=True)
                if redo_next_steps:  # the old outputs of the next steps can still be there
                    print(f"{title}: next time, use run(redo_next_steps=True) again", flush=True)
                raise
        print(f"{self.NAME}: all done", flush=True)

    def check_result(self,
                     step  : Step,
                     result: RunResult,
                     ) -> None:
        """Called by run() after each step, with its exit code and its log: raise an error to say the step failed
        (the next steps do not run). Its output is already in .workflow/<NAME>_<step>.log.
        Default: exit code not 0 -> subprocess.CalledProcessError.

        Override it in a workflow, e.g. for a tool that prints ERROR but exits with 0:
            def check_result(self, step: Step, result: RunResult) -> None:
                super().check_result(step, result)  # exit code not 0: still an error
                if "ERROR" in result.log:
                    raise RuntimeError(f"{self.NAME} {step.name}: ERROR in its log")"""
        if result.exit_code != 0:
            raise subprocess.CalledProcessError(result.exit_code, step.description(), output=result.log)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(work_dir: {self._work_dir})"

    def header(self) -> list[str]:
        """The first lines of structure(): the class name and work_dir. A workflow can show more (its inputs, settings)."""
        return [type(self).__name__, f"work_dir: {self._work_dir}"]

    def structure(self) -> str:
        """header(), then each step: what run() will do with it, its command line (or function call), its inputs, its outputs.
        print() shows it in the terminal."""
        lines = self.header()
        for number, step in enumerate(self.steps(), start=1):
            lines.append("")
            lines.append(f"[{number}] {step.name} : {'done' if step.is_done() else 'to do'}")
            lines.append(f"    {step.description()}")
            lines.append(f"    <- {_names(step.inputs ) or '-'}")
            lines.append(f"    -> {_names(step.outputs) or '-'}")
        return "\n".join(lines)

    def print(self) -> None:
        """Shows structure() in the terminal."""
        print(self.structure())


###############################################################################
# internals
###############################################################################

def _names(pathlist: PathList) -> str:
    """The file names, groups removed, e.g. 'b1map_3_field_scaled.nii, b1map_4_field_smoothed.nii' ; '' for none."""
    return ", ".join(path.name for path in pathlist.paths())
