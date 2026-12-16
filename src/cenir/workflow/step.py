"""The steps of a Workflow: ONE command line (CommandStep) or ONE Python function call (PythonStep), the files they
read (inputs) and the files they write (outputs).

    CommandStep(name    = "smooth",
                command = ["SmoothImage", "3", "/work/scaled.nii", "8.0", "/work/smoothed.nii", "1"],
                inputs  = PathList("/work/scaled.nii"),
                outputs = PathList("/work/smoothed.nii"))

    PythonStep (name     = "stack",
                function = stack_echoes,                                  # a named function, that writes the outputs
                kwargs   = dict(echoes=echoes, output=work / "4D.nii"),
                inputs   = echoes,
                outputs  = PathList(work / "4D.nii"))

A step whose outputs all exist is done: it does not run again (see Workflow).
execute() gives back the exit code and the log (RunResult): the Workflow decides if it is a failure (check_result).
"""

from __future__ import annotations

import shlex
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from cenir.command import RunResult, run_command
from cenir.log     import capture_prints
from cenir.path    import PathList

__all__ = ["Step", "CommandStep", "PythonStep"]  # public API


###############################################################################
# Step
###############################################################################

@dataclass(kw_only=True)  # keyword arguments only: Step(name=..., inputs=..., outputs=...)
class Step(ABC):
    """What every step has: a name, the files it reads, the files it writes. Use CommandStep or PythonStep."""
    name   : str       # e.g. "register": unique in its workflow
    inputs : PathList  # the files read: they must exist, or be written by a step before
    outputs: PathList  # the files written: at least one. The step is done when they all exist

    @abstractmethod
    def description(self) -> str:
        """What the step runs, as text: the command line, or the function call.
        Shown by Workflow.print(), and written in the log of the step."""

    @abstractmethod
    def execute(self) -> RunResult:
        """Does the work: prints its output, writes the output files, gives back the exit code and the log.
        A failure of the tool does not raise here: the Workflow decides what is a failure (Workflow.check_result)."""

    def is_done(self) -> bool:
        """True when all its outputs exist: Workflow.run() skips it."""
        return all(path.exists() for path in self.outputs.paths())


###############################################################################
# CommandStep
###############################################################################

@dataclass(kw_only=True)
class CommandStep(Step):
    """ONE command line, run without a shell (no pipe `|`, no `>`, no `*`): each item of `command` is ONE argument."""
    command: list[str]

    def description(self) -> str:
        """The command line as typed in a terminal (quoted where needed)."""
        return shlex.join(self.command)

    def execute(self) -> RunResult:
        """Runs the command: prints its output (stdout and stderr) as it comes (see run_command).
        Gives its exit code and its log, even when it failed (exit code not 0)."""
        return run_command(self.command, print_command=False)  # the Workflow shows it


###############################################################################
# PythonStep
###############################################################################

@dataclass(kw_only=True)
class PythonStep(Step):
    """ONE call of a Python function: function(**kwargs). The function writes the outputs (give it their paths).

    description() is the call as text, e.g. `mymodule.stack_echoes(echoes=PathList([...]), output=PathList([...]))`.
    Use a named function (not a lambda): its name is in the text."""
    function: Callable[..., None]
    kwargs  : dict[str, Any] = field(default_factory=dict)

    def description(self) -> str:
        """The function call as text: module.function(name=repr(value), ...)."""
        arguments = ", ".join(f"{name}={value!r}" for name, value in self.kwargs.items())
        return f"{self.function.__module__}.{self.function.__qualname__}({arguments})"

    def execute(self) -> RunResult:
        """Calls the function. Gives exit code 0 and the log: what the function printed
        (shown as it comes, and kept). An exception in the function is raised as usual: it is a Python error, not a log."""
        with capture_prints() as captured:
            self.function(**self.kwargs)
        return RunResult(exit_code=0, log=captured.getvalue())

