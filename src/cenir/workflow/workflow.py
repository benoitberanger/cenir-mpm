"""Workflow: a list of steps (CommandStep, PythonStep) run in a work dir, one after the other, each one only when needed.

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
    workflow.print()  # each step: done, or why it will run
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
    """The steps of a processing, run in `work_dir`, each one only when needed. Subclass it: set NAME, TOOLS, write steps().

    When a step runs (status(), print() shows it before running):
      'to do'                       an output is missing
      'to redo: no log'             the outputs exist, but there is no log of how they were made (e.g. made by hand)
      'to redo: last run failed'    the [status] of the log is not 'succeeded': the step failed, or was stopped
      'to redo: command changed'    the step is different (e.g. another sigma, another input file)
      'to redo: input changed: x'   an input file is more recent than the log, or is missing: e.g. a new acquisition
                                    (not seen: an input replaced by an older file that keeps its date, e.g. `cp -p`)
      'to redo: a, b run before'    a step that writes one of its inputs runs before (replaces 'done' and 'input changed')
      'done'                        skipped
    When a step runs:
      - its log is written as it comes in work_dir/.workflow/<NAME>_<step>.log: also when it failed, or was stopped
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
    status() reads these logs: there is no other file.

    Dependencies are found from the files: a step that reads a file written by another step depends on it.
    In steps(), a step must come after the steps it depends on: run() runs them in the order of the list.
    """

    NAME : ClassVar[str]                  = ""  # e.g. "b1map": the start of the log files, and of the printed lines
    TOOLS: ClassVar[dict[str, list[str]]] = {}  # the commands of the CommandSteps: {package: [command, ...]}, checked by run()

    def __init__(self, work_dir: str | os.PathLike[str] | PathList) -> None:
        if not self.NAME:
            raise TypeError(f"{type(self).__name__}.NAME is not set: it names the log files of the steps")
        if isinstance(work_dir, PathList):  # e.g. session / "work": must be ONE dir
            work_dir = work_dir.single("work_dir")
        self.work_dir: PathList = PathList(Path(work_dir))
        self._log_dir: Path     = Path(work_dir) / ".workflow"  # the logs of the steps: a hidden dir in work_dir

    @abstractmethod
    def steps(self) -> list[Step]:
        """The steps, in an order where each step comes after the steps it depends on. Nothing is run."""

    def check_tools(self) -> None:
        """MissingToolError if a tool of TOOLS is not in the PATH. run() calls it first."""
        check_tools(self.TOOLS)

    def status(self) -> list[tuple[Step, str]]:
        """Each step with what run() will do with it: 'done' (skipped), or why it runs (see the class docstring).
        Reads the logs of the last run, writes nothing.
        ValueError if the steps are not valid (same name twice, same output twice, a step before its dependency,
        a command not in TOOLS)."""
        steps = self.steps()

        # 1. check the steps. ValueError: same name twice, same output twice, a step before its dependency,
        #    a command not in TOOLS (run() would not check it)
        names    = [step.name for step in steps]
        commands = [command for package_commands in self.TOOLS.values() for command in package_commands]
        for name in names:
            if names.count(name) > 1:
                raise ValueError(f"{self.NAME}: 2 steps named {name!r}")
        writer: dict[Path, Step] = {}  # {output: the step that writes it}
        for step in steps:
            for output in step.outputs.paths():
                if output in writer:
                    raise ValueError(f"{self.NAME}: {output} is written by 2 steps: {writer[output].name!r} and {step.name!r}")
                writer[output] = step
        for position, step in enumerate(steps):
            for path in step.inputs.paths():
                if path in writer and steps.index(writer[path]) > position:
                    raise ValueError(f"{self.NAME}: the step {step.name!r} reads {path.name}, written by {writer[path].name!r} "
                                     f"which comes after it in steps(): put {writer[path].name!r} first")
            if isinstance(step, CommandStep) and step.command and step.command[0] not in commands:
                raise ValueError(f"{self.NAME}: the step {step.name!r} calls {step.command[0]!r}, which is not in "
                                 f"{type(self).__name__}.TOOLS: add it (in the list of its package), so that run() checks it")

        # 2. dependencies: the steps that write one of its inputs, in the order of steps()
        dependencies: dict[str, list[str]] = {}
        for step in steps:
            writer_names = {writer[path].name for path in step.inputs.paths() if path in writer}
            dependencies[step.name] = [other.name for other in steps if other.name in writer_names]

        # 3. status of each step, in order (the status of its dependencies is known before it)
        statuses: dict[str, str] = {}
        for step in steps:
            log_file = self._log_file(step)
            log      = log_file.read_text(encoding="utf-8") if log_file.exists() else ""
            log_date = log_file.stat().st_mtime_ns          if log_file.exists() else 0
            changed  = [path for path in step.inputs.paths() if not path.exists() or path.stat().st_mtime_ns > log_date]
            if   not all(step.outputs.exists())                          : status = "to do"
            elif not log                                                 : status = "to redo: no log"
            elif not log.endswith  ("\n[status]\nsucceeded\n")           : status = "to redo: last run failed"
            elif not log.startswith(f"[command]\n{step.description()}\n"): status = "to redo: command changed"
            elif changed                                                 : status = f"to redo: input changed: {changed[0].name}"
            else                                                         : status = "done"
            rerun = [dependency for dependency in dependencies[step.name] if statuses[dependency] != "done"]
            if rerun and (status == "done" or status.startswith("to redo: input changed")):  # its input will be written again
                status = f"to redo: {', '.join(rerun)} run{'s' if len(rerun) == 1 else ''} before"
            statuses[step.name] = status

        return [(step, statuses[step.name]) for step in steps]

    @logged
    def run(self, log_file: str | Path | None = None) -> None:
        """Runs the steps not done, one after the other, in the order of steps().
        log_file: everything printed by the run is also written there. A file that exists is written again (see cenir.log).

        Before running anything:
          - the steps are checked (see status())
          - the tools are checked: MissingToolError
          - every input not written by a step must exist: FileNotFoundError
        Then, for each step:
          - printed: 'already done', or why it runs ; then its log, as it comes
          - its log is written in work_dir/.workflow/<NAME>_<step>.log (its last run only), in 4 sections:
            [command], [timestamp], [logs], [status] (see the class docstring)
          - check_result() decides if it failed (by default: exit code not 0 -> subprocess.CalledProcessError):
            the error is raised at once, the next steps do not run
          - a step that ends without writing all its outputs: RuntimeError
          - a step whose [status] is not 'succeeded' runs again next time"""
        statuses = self.status()
        self.check_tools()

        # every input not written by a step must exist (e.g. a raw file moved): before running anything
        written = {output for step, status in statuses for output in step.outputs.paths()}
        missing = [f"{step.name}: {path}" for step, status in statuses for path in step.inputs.paths() if path not in written and not path.exists()]
        if missing:
            raise FileNotFoundError("input not found, and written by no step:\n  " + "\n  ".join(missing))

        for step, status in statuses:
            if status == "done":
                print(f"{self.NAME} {step.name}: already done: {_names(step.outputs)}", flush=True)
                continue
            print(f"{self.NAME} {step.name}: {status}", flush=True)
            with log_to(self._log_file(step)):   # a new log, written as it comes: also there if the step fails or is stopped
                print(f"[command]\n{step.description()}\n")
                print(f"[timestamp]\n{datetime.now().isoformat()}\n")
                print("[logs]", flush=True)
                try:
                    result = step.execute()
                    self.check_result(step, result)  # the workflow decides if the step failed: it raises
                    missing = [str(path) for path in step.outputs.paths() if not path.exists()]
                    if missing:
                        raise RuntimeError(f"{self.NAME} {step.name}: ended without writing {', '.join(missing)}")
                except BaseException as error:  # any error, and Ctrl+C: written in the log, then raised as usual
                    print(f"\n[status]\nfailed: {type(error).__name__}: {error}", flush=True)
                    raise
                print("\n[status]\nsucceeded", flush=True)

    def check_result(self, step: Step, result: RunResult) -> None:
        """Called by run() after each step, with its exit code and its log: raise an error to say the step failed
        (it runs again next time, the next steps do not run). Its output is already in .workflow/<NAME>_<step>.log.
        Default: exit code not 0 -> subprocess.CalledProcessError.

        Override it in a workflow, e.g. for a tool that prints ERROR but exits with 0:
            def check_result(self, step: Step, result: RunResult) -> None:
                super().check_result(step, result)  # exit code not 0: still an error
                if "ERROR" in result.log:
                    raise RuntimeError(f"{self.NAME} {step.name}: ERROR in its log")"""
        if result.exit_code != 0:
            raise subprocess.CalledProcessError(result.exit_code, step.description(), output=result.log)

    def __repr__(self) -> str:
        statuses = self.status()
        n_done   = sum(status == "done" for step, status in statuses)
        return f"{type(self).__name__}({n_done}/{len(statuses)} steps done, work_dir: {self.work_dir[0]})"

    def header(self) -> list[str]:
        """The first lines of structure(): the class name and work_dir. A workflow can show more (its inputs, settings)."""
        return [type(self).__name__, f"work_dir: {self.work_dir[0]}"]

    def structure(self) -> str:
        """header(), then each step: what run() will do with it, its command line (or function call), its inputs, its outputs.
        print() shows it in the terminal."""
        lines = self.header()
        for number, (step, status) in enumerate(self.status(), start=1):
            lines.append("")
            lines.append(f"[{number}] {step.name} : {status}")
            lines.append(f"    {step.description()}")
            lines.append(f"    <- {_names(step.inputs ) or '-'}")
            lines.append(f"    -> {_names(step.outputs) or '-'}")
        return "\n".join(lines)

    def print(self) -> None:
        """Shows structure() in the terminal."""
        print(self.structure())

    # --- internals -------------------------------------------------------------------------------

    def _log_file(self, step: Step) -> Path:
        """The log of the last run of a step. run() writes it, status() reads it."""
        return self._log_dir / f"{self.NAME}_{step.name}.log"


###############################################################################
# internals
###############################################################################

def _names(pathlist: PathList) -> str:
    """The file names, groups removed, e.g. 'b1map_3_field_scaled.nii, b1map_4_field_smoothed.nii' ; '' for none."""
    return ", ".join(path.name for path in pathlist.paths())
