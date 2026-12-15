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

The Workflow decides when a step runs (see Workflow): it compares description() with the first line of the log
of the last run, and the date of the inputs with the date of this log.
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
    inputs : PathList  # the files read: a step that writes one of them runs before (dependency)
    outputs: PathList  # the files written: the step is not done while one is missing

    @abstractmethod
    def description(self) -> str:
        """The line that shows what the step runs: `$ command line`, or `>>> function call`.
        It starts the log of the step, and is compared at the next run: a different text -> run again."""

    @abstractmethod
    def execute(self) -> RunResult:
        """Prints description(), does the work, writes the outputs, gives back the exit code and the log.
        A failure of the tool does not raise here: the Workflow decides what is a failure (Workflow.check_result)."""


###############################################################################
# CommandStep
###############################################################################

@dataclass(kw_only=True)
class CommandStep(Step):
    """ONE command line, run without a shell (no pipe `|`, no `>`, no `*`): each item of `command` is ONE argument."""
    command: list[str]

    def description(self) -> str:
        """The command line as typed in a terminal (quoted where needed), after `$ `: the line printed by run_command."""
        return f"$ {shlex.join(self.command)}"

    def execute(self) -> RunResult:
        """Runs the command: prints the command line, then its output (stdout and stderr) as it comes (see run_command).
        Gives its exit code and its log, even when it failed (exit code not 0)."""
        return run_command(self.command)


###############################################################################
# PythonStep
###############################################################################

@dataclass(kw_only=True)
class PythonStep(Step):
    """ONE call of a Python function: function(**kwargs). The function writes the outputs (give it their paths).

    description() is the call as text, e.g. `>>> mymodule.stack_echoes(echoes=PathList([...]), output=PathList([...]))`:
      - so the values of `kwargs` must have a stable text (repr): paths, PathList, numbers, str, lists, dicts of them.
        An object shown as `<... at 0x7f...>` changes at each run -> ValueError
      - use a named function (not a lambda): its name is in the text
      - a change in the CODE of the function is not seen: delete the outputs to run the step again"""
    function: Callable[..., None]
    kwargs  : dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if " at 0x" in self.description():
            raise ValueError(f"{self.name}: an argument has no stable text (its repr shows a memory address), "
                             f"the step would run again each time: {self.description()}")

    def description(self) -> str:
        """The function call as text: >>> module.function(name=repr(value), ...)."""
        arguments = ", ".join(f"{name}={value!r}" for name, value in self.kwargs.items())
        return f">>> {self.function.__module__}.{self.function.__qualname__}({arguments})"

    def execute(self) -> RunResult:
        """Prints the call, then calls the function. Gives exit code 0 and the log: what the function printed
        (shown as it comes, and kept). An exception in the function is raised as usual: it is a Python error, not a log."""
        print(self.description(), flush=True)
        with capture_prints() as captured:
            self.function(**self.kwargs)
        return RunResult(exit_code=0, log=captured.getvalue())

