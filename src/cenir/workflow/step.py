"""The steps of a Workflow: ONE command line (CommandStep) or ONE Python function call (PythonStep), the files they
read (inputs) and the files they write (outputs).

    CommandStep(name    = "smooth",
                command = f"SmoothImage 3 {scaled:in} 8.0 {smoothed:out} 1")  # scaled, smoothed: PathList. :in read, :out written

    PythonStep (name       = "stack",
                function   = stack_echoes,                      # a named function, that writes the outputs
                kwargs_in  = {"echoes": echoes},                # its arguments: the files read
                kwargs_out = {"output": work / "4D.nii"},       #                the files written
                kwargs     = {"dtype" : "float32"})             #                the others: settings

A step whose outputs all exist is done: it does not run again (see Workflow).
A step with always_run=True runs at each Workflow.run(), and writes no files, e.g. a check that raises if a result
looks wrong:

    PythonStep(name="check", function=check_b1_range, kwargs_in={"b1map": smoothed}, always_run=True)

execute() gives back the exit code and the log (RunResult): check_result() decides if it is a failure.
"""

from __future__ import annotations

import shlex
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cenir.command    import RunResult, run_command
from cenir.log        import capture_prints
from cenir.path       import PathList
from cenir.path.marks import read_marks, remove_marks

__all__ = ["Step", "CommandStep", "PythonStep"]  # public API


###############################################################################
# Step
###############################################################################

@dataclass(kw_only=True)  # keyword arguments only: Step(name=..., inputs=..., outputs=...)
class Step(ABC):
    """What every step has: a name, the files it reads, the files it writes. Use CommandStep or PythonStep."""
    name      : str           # e.g. "register": unique in its workflow
    inputs    : PathList      # the files read: they must exist, or be written by a step before
    outputs   : PathList      # the files written: at least one (none with always_run). The step is done when they all exist
    always_run: bool = False  # True: never done, it runs at each run(). No outputs

    @abstractmethod
    def description(self) -> str:
        """What the step runs, as text: the command line, or the function call.
        Shown by Workflow.print(), and written in the log of the step."""

    @abstractmethod
    def execute(self) -> RunResult:
        """Does the work: prints its output, writes the output files, gives back the exit code and the log.
        A failure of the tool does not raise here: check_result() decides what is a failure."""

    @abstractmethod
    def check_result(self, result: RunResult) -> None:
        """Decides if the step failed, from its exit code and its log: raise an error to say so, the next steps do not run.
        Called by Workflow.run() after execute(). In all cases, run() stops if an output is not written.

        e.g. in a subclass:
            def check_result(self, result: RunResult) -> None:
                if result.exit_code != 0:
                    raise RuntimeError(f"{self.name}: exit code {result.exit_code}")"""

    def is_done(self) -> bool:
        """True when all its outputs exist: Workflow.run() skips it. Always False with always_run."""
        if self.always_run:
            return False
        return all(path.exists() for path in self.outputs.paths())

    def status(self) -> str:
        """'always' (always_run), 'done' or 'to do': shown by Workflow.print()."""
        if self.always_run:
            return "always"
        return "done" if self.is_done() else "to do"


###############################################################################
# CommandStep
###############################################################################

@dataclass(kw_only=True)
class CommandStep(Step):
    """ONE command line, run without a shell (no pipe `|`, no `>`, no `*`), written on one or several lines.

    The files read and written are marked in the command, with `:in` and `:out` after a PathList:
        CommandStep(name="smooth", command=f"SmoothImage 3 {scaled:in} {sigma} {smoothed:out} 1")
        # .command: "SmoothImage 3 /work/scaled.nii 8.0 /work/smoothed.nii 1", .inputs: scaled, .outputs: smoothed

    `inputs` and `outputs` are for the files that are not written in the command, e.g. a tool that makes the file name from a prefix.
    They are added after the marked ones. A file given several times is kept once."""
    command: str                                         # e.g. f"SmoothImage 3 {scaled:in} {sigma} {smoothed:out} 1"
    inputs : PathList = field(default_factory=PathList)  # the files read   , when they are not marked in the command
    outputs: PathList = field(default_factory=PathList)  # the files written, when they are not marked in the command

    def __post_init__(self) -> None:
        """Moves the marked files into .inputs and .outputs, and removes the marks from the command."""
        marked_inputs, marked_outputs = read_marks(self.command)
        self.command = remove_marks(self.command)
        self.inputs  = _each_path_once(marked_inputs  + self.inputs .paths())
        self.outputs = _each_path_once(marked_outputs + self.outputs.paths())

    @property
    def program(self) -> str:
        """The program called: the first word of the command, e.g. "SmoothImage"."""
        return self.command.split()[0]

    def description(self) -> str:
        """The command line on ONE line, as typed in a terminal (quoted where needed)."""
        return shlex.join(shlex.split(self.command))

    def execute(self) -> RunResult:
        """Runs the command: prints its output (stdout and stderr) as it comes (see run_command).
        Gives its exit code and its log, even when it failed (exit code not 0)."""
        return run_command(self.command, print_command=False)  # the Workflow shows it

    def check_result(self, result: RunResult) -> None:
        """Default: nothing is checked, even if the exit code is not 0.

        Override it in a subclass to be stricter:
            class SmoothStep(CommandStep):
                def check_result(self, result: RunResult) -> None:
                    if result.exit_code != 0:
                        raise RuntimeError(f"{self.name}: exit code {result.exit_code}")
                    if "ERROR" in result.log:  # a tool that prints ERROR but exits with 0
                        raise RuntimeError(f"{self.name}: ERROR in its log")"""


###############################################################################
# PythonStep
###############################################################################

@dataclass(kw_only=True)
class PythonStep(Step):
    """ONE call of a Python function. The function writes the outputs (give it their paths).

    Its arguments, by name, are given in 3 dicts:
        kwargs_in   the files that it reads  : they are the .inputs  of the step
        kwargs_out  the files that it writes : they are the .outputs of the step
        kwargs      the others, e.g. settings
        PythonStep(name="stack", function=stack_echoes, kwargs_in={"echoes": echoes}, kwargs_out={"output": stacked}, kwargs={"dtype": "float32"})
        # calls stack_echoes(echoes=echoes, output=stacked, dtype="float32")

    `inputs` and `outputs` are for the files that are not an argument of the function, e.g. a JSON sidecar that it finds itself.
    They are added after the ones of kwargs_in and kwargs_out. A file given several times is kept once.
    ValueError if the same argument is in 2 dicts.

    description() is the call as text, e.g. `mymodule.stack_echoes(echoes=PathList([...]), output=PathList([...]))`.
    Use a named function (not a lambda): its name is in the text."""
    function  : Callable[..., None]
    kwargs_in : dict[str, PathList] = field(default_factory=dict)      # its arguments: the files read
    kwargs_out: dict[str, PathList] = field(default_factory=dict)      # its arguments: the files written
    kwargs    : dict[str, Any]      = field(default_factory=dict)      # its arguments: the others
    inputs    : PathList            = field(default_factory=PathList)  # the files read   , when they are not in kwargs_in
    outputs   : PathList            = field(default_factory=PathList)  # the files written, when they are not in kwargs_out

    def __post_init__(self) -> None:
        """Checks that each argument is given once, and adds the files of kwargs_in and kwargs_out to .inputs and .outputs."""
        names    = [*self.kwargs_in, *self.kwargs_out, *self.kwargs]
        repeated = [name for name in dict.fromkeys(names) if names.count(name) > 1]
        if repeated:
            raise ValueError(f"{self.name}: arguments given several times in kwargs_in, kwargs_out, kwargs: {', '.join(repeated)}")
        files_in     = PathList(self.kwargs_in .values()).paths()
        files_out    = PathList(self.kwargs_out.values()).paths()
        self.inputs  = _each_path_once(files_in  + self.inputs .paths())
        self.outputs = _each_path_once(files_out + self.outputs.paths())

    def description(self) -> str:
        """The function call as text: module.function(name=repr(value), ...)."""
        arguments = ", ".join(f"{name}={value!r}" for name, value in self._all_kwargs().items())
        return f"{self.function.__module__}.{self.function.__qualname__}({arguments})"

    def execute(self) -> RunResult:
        """Calls the function. Gives exit code 0 and the log: what the function printed
        (shown as it comes, and kept). An exception in the function is raised as usual: it is a Python error, not a log."""
        with capture_prints() as captured:
            self.function(**self._all_kwargs())
        return RunResult(exit_code=0, log=captured.getvalue())

    def check_result(self, result: RunResult) -> None:
        """Default: nothing is checked. A function that fails raises its own error, in execute(). The exit code is always 0.

        Override it in a subclass, e.g. for a function that prints a warning:
            class StackStep(PythonStep):
                def check_result(self, result: RunResult) -> None:
                    if "WARNING" in result.log:
                        raise RuntimeError(f"{self.name}: WARNING in its log")"""

    def _all_kwargs(self) -> dict[str, Any]:
        """All the arguments of the function: the files read, the files written, then the others."""
        return {**self.kwargs_in, **self.kwargs_out, **self.kwargs}


###############################################################################
# internals
###############################################################################

def _each_path_once(paths: list[Path]) -> PathList:
    """The paths in the same order, without the repeated ones."""
    return PathList(dict.fromkeys(paths))  # the keys of a dict: each one once, in order
