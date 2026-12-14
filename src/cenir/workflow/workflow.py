"""Workflow: a list of steps (CommandStep, PythonStep) run in a work dir, each one only when needed, possibly in parallel.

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
    workflow.print()        # each step: done, or why it will run
    workflow.run(n_jobs=4)  # the steps not done, up to 4 at the same time
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, ClassVar

from cenir.path import PathList

from .step  import CommandStep, Step
from .tools import check_tools

__all__ = ["Workflow"]  # public API


class Workflow(ABC):
    """The steps of a processing, run in `work_dir`, each one only when needed. Subclass it: set NAME, TOOLS, write steps().

    When a step runs (status(), print() shows it before running):
      'to do'                       an output is missing
      'to redo: no record'          the outputs exist, but there is no record of how they were made (e.g. made by hand)
      'to redo: command changed'    the step is different (e.g. another sigma, another input file)
      'to redo: input changed: x'   an input file changed in place (size or modification time): e.g. a new acquisition
                                    (not seen: a rewrite with the same size within the same tick of the file system clock)
      'to redo: a, b run before'    a step that writes one of its inputs runs before (replaces 'done' and 'input changed')
      'done'                        skipped
    After a successful run, each step is recorded in work_dir/.workflow/<NAME>_<step>.json:
    its description (command line or function call), and the size and modification time of its inputs.

    Dependencies are found from the files: a step that reads a file written by another step runs after it.
    In steps(), a step must come after the steps it depends on (the order of the list is a valid order of execution).
    """

    NAME : ClassVar[str]                  = ""  # e.g. "b1map": the start of the record files, and of the printed lines
    TOOLS: ClassVar[dict[str, list[str]]] = {}  # the commands of the CommandSteps: {package: [command, ...]}, checked by run()

    def __init__(self, work_dir: str | os.PathLike[str] | PathList) -> None:
        if not self.NAME:
            raise TypeError(f"{type(self).__name__}.NAME is not set: it names the record files of the steps")
        self.work_dir: PathList = PathList(_one_dir(work_dir))

    @abstractmethod
    def steps(self) -> list[Step]:
        """The steps, in an order where each step comes after the steps it depends on. Nothing is run."""

    def check_tools(self) -> None:
        """MissingToolError if a tool of TOOLS is not in the PATH. run() calls it first."""
        check_tools(self.TOOLS)

    def status(self) -> list[tuple[Step, str]]:
        """Each step with what run() will do with it: 'done' (skipped), or why it runs (see the class docstring).
        ValueError if the steps are not valid (same name twice, same output twice, a step before its dependency,
        a command not in TOOLS)."""
        steps        = self._checked_steps()
        dependencies = _dependencies(steps)
        statuses: dict[str, str] = {}
        for step in steps:  # in order: the status of the dependencies is known
            status = self._own_status(step)
            rerun  = [dependency.name for dependency in dependencies[step.name] if statuses[dependency.name] != "done"]
            if rerun and (status == "done" or status.startswith("to redo: input changed")):  # its input will be written again
                status = f"to redo: {', '.join(rerun)} run{'s' if len(rerun) == 1 else ''} before"
            statuses[step.name] = status
        return [(step, statuses[step.name]) for step in steps]

    def run(self, n_jobs: int = 1) -> None:
        """Runs the steps not done, each one when the steps it depends on are finished, up to `n_jobs` at the same time.

        Before running anything:
          - the steps are checked (see status())
          - the tools are checked: MissingToolError
          - every input not written by a step must exist: FileNotFoundError
        Then:
          - each step is printed: 'already done', or why it runs ; then its command line (or function call) and output.
            With n_jobs > 1, the lines of each step start with [step name]
          - a step that fails: no new step starts, the running ones finish, then the error is raised
            (a command with exit code not 0: subprocess.CalledProcessError)
          - a step that ends without writing all its outputs: RuntimeError
          - a step is recorded only when it succeeded: a failed step runs again next time"""
        if n_jobs < 1:
            raise ValueError(f"n_jobs must be >= 1, got {n_jobs}")
        statuses = self.status()
        steps    = [step for step, status in statuses]
        self.check_tools()
        _check_raw_inputs_exist(steps)
        self._record_dir.mkdir(parents=True, exist_ok=True)

        dependencies = _dependencies(steps)
        status_of    = {step.name: status for step, status in statuses}
        finished: set[str]   = set()  # the names of the steps done, or run with success
        pending : list[Step] = []     # the steps to run, in order
        for step, status in statuses:
            if status == "done":
                print(f"{self.NAME} {step.name}: already done: {', '.join(step.outputs.flatten().name)}", flush=True)
                finished.add(step.name)
            else:
                pending.append(step)

        running    : dict[Future[None], Step] = {}
        first_error: BaseException | None     = None
        with ThreadPoolExecutor(max_workers=n_jobs) as pool:
            while pending or running:
                # start every step whose dependencies are finished, while there is room (and no error)
                for step in list(pending):
                    if first_error is not None or len(running) >= n_jobs:
                        break
                    if all(dependency.name in finished for dependency in dependencies[step.name]):
                        pending.remove(step)
                        print(f"{self.NAME} {step.name}: {status_of[step.name]}", flush=True)
                        prefix = f"[{step.name}] " if n_jobs > 1 else ""
                        running[pool.submit(self._run_step, step, prefix)] = step
                if not running:  # an error stopped the new steps, and the running ones are finished
                    break
                # wait for one step to finish
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    step  = running.pop(future)
                    error = future.exception()
                    if error is None:
                        finished.add(step.name)
                    elif first_error is None:
                        first_error = error
        if first_error is not None:
            raise first_error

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
            lines.append(f"    {'$' if isinstance(step, CommandStep) else '>>>'} {step.description()}")
            lines.append(f"    <- {', '.join(step.inputs .flatten().name) or '-'}")
            lines.append(f"    -> {', '.join(step.outputs.flatten().name) or '-'}")
        return "\n".join(lines)

    def print(self) -> None:
        """Shows structure() in the terminal."""
        print(self.structure())

    # --- internals -------------------------------------------------------------------------------

    @property
    def _record_dir(self) -> Path:
        """Where the records of the steps are: a hidden dir in work_dir."""
        work_dir = self.work_dir[0]
        assert isinstance(work_dir, Path)
        return work_dir / ".workflow"

    def _record(self, step: Step) -> Path:
        return self._record_dir / f"{self.NAME}_{step.name}.json"

    def _checked_steps(self) -> list[Step]:
        """steps(), after checking them. ValueError: same name twice, same output twice, a step before its dependency,
        a command not in TOOLS (it would not be checked by run())."""
        steps    = self.steps()
        names    = [step.name for step in steps]
        commands = [command for package_commands in self.TOOLS.values() for command in package_commands]
        for name in names:
            if names.count(name) > 1:
                raise ValueError(f"{self.NAME}: 2 steps named {name!r}")
        writer: dict[Path, Step] = {}
        for step in steps:
            for output in _paths(step.outputs):
                if output in writer:
                    raise ValueError(f"{self.NAME}: {output} is written by 2 steps: {writer[output].name!r} and {step.name!r}")
                writer[output] = step
        for position, step in enumerate(steps):
            for path in _paths(step.inputs):
                if path in writer and steps.index(writer[path]) > position:
                    raise ValueError(f"{self.NAME}: the step {step.name!r} reads {path.name}, written by {writer[path].name!r} "
                                     f"which comes after it in steps(): put {writer[path].name!r} first")
            if isinstance(step, CommandStep) and step.command and step.command[0] not in commands:
                raise ValueError(f"{self.NAME}: the step {step.name!r} calls {step.command[0]!r}, which is not in "
                                 f"{type(self).__name__}.TOOLS: add it (in the list of its package), so that run() checks it")
        return steps

    def _own_status(self, step: Step) -> str:
        """The status of the step alone, without its dependencies (see status())."""
        if not all(step.outputs.exists()):
            return "to do"
        record = self._record(step)
        if not record.exists():
            return "to redo: no record"
        recorded: dict[str, Any] = json.loads(record.read_text())
        if recorded["description"] != step.description():
            return "to redo: command changed"
        for path in _paths(step.inputs):
            if recorded["inputs"].get(str(path)) != _signature(path):
                return f"to redo: input changed: {path.name}"
        return "done"

    def _run_step(self, step: Step, prefix: str) -> None:
        """Runs ONE step (in a thread of run()): its record is removed first, written again only when it succeeded."""
        record = self._record(step)
        record.unlink(missing_ok=True)
        step.execute(prefix)
        missing = [path for path in _paths(step.outputs) if not path.exists()]
        if missing:
            raise RuntimeError(f"{self.NAME} {step.name}: ended without writing {', '.join(map(str, missing))}")
        record.write_text(json.dumps({"description": step.description(),
                                      "inputs"     : {str(path): _signature(path) for path in _paths(step.inputs)}},
                                     indent=2) + "\n")


###############################################################################
# internals
###############################################################################

def _paths(pathlist: PathList) -> list[Path]:
    """The paths of a PathList, groups removed."""
    paths = list(pathlist.flatten())
    assert all(isinstance(path, Path) for path in paths)
    return paths  # type: ignore[return-value]  # flatten() gives only paths, checked above


def _signature(path: Path) -> list[int] | None:
    """What says that a file changed: [size, modification time in ns] ; None when it does not exist."""
    if not path.exists():
        return None
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def _dependencies(steps: list[Step]) -> dict[str, list[Step]]:
    """For each step (by name): the steps that write one of its inputs, in the order of `steps`."""
    writer = {output: step for step in steps for output in _paths(step.outputs)}
    dependencies: dict[str, list[Step]] = {}
    for step in steps:
        writer_names = {writer[path].name for path in _paths(step.inputs) if path in writer}
        dependencies[step.name] = [other for other in steps if other.name in writer_names]
    return dependencies


def _check_raw_inputs_exist(steps: list[Step]) -> None:
    """FileNotFoundError when an input is written by no step and does not exist (e.g. a raw file moved): before running."""
    written = {output for step in steps for output in _paths(step.outputs)}
    missing = [f"{step.name}: {path}" for step in steps for path in _paths(step.inputs) if path not in written and not path.exists()]
    if missing:
        raise FileNotFoundError("input not found, and written by no step:\n  " + "\n  ".join(missing))


def _one_dir(work_dir: str | os.PathLike[str] | PathList) -> Path:
    """work_dir as ONE Path. ValueError for a PathList of 0 or several paths."""
    if not isinstance(work_dir, PathList):
        return Path(work_dir)
    paths = _paths(work_dir)
    if len(paths) != 1:
        raise ValueError(f"work_dir: expected 1 dir, got {len(paths)}:\n{work_dir.structure()}")
    return paths[0]

