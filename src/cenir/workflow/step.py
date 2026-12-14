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

The Workflow decides when a step runs (see Workflow): it compares description() with the one recorded at the last
successful run, and the size and modification time of the inputs.
"""

from __future__ import annotations

import shlex
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from cenir.path import PathList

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
        """The text recorded after a successful run, and compared at the next one: a different text -> run again."""

    @abstractmethod
    def execute(self, prefix: str = "") -> None:
        """Does the work, writes the outputs. `prefix`: put before each printed line (steps running in parallel)."""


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

    def execute(self, prefix: str = "") -> None:
        """Runs the command: prints it, then its output as it comes. Exit code not 0 -> subprocess.CalledProcessError."""
        _run(self.command, prefix)


###############################################################################
# PythonStep
###############################################################################

@dataclass(kw_only=True)
class PythonStep(Step):
    """ONE call of a Python function: function(**kwargs). The function writes the outputs (give it their paths).

    description() is the call as text, e.g. `mymodule.stack_echoes(echoes=PathList([...]), output=PathList([...]))`:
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
        """The function call as text: module.function(name=repr(value), ...)."""
        arguments = ", ".join(f"{name}={value!r}" for name, value in self.kwargs.items())
        return f"{self.function.__module__}.{self.function.__qualname__}({arguments})"

    def execute(self, prefix: str = "") -> None:
        """Prints the call, then calls the function."""
        print(f"{prefix}>>> {self.description()}", flush=True)
        self.function(**self.kwargs)


###############################################################################
# internals
###############################################################################

def _run(command: list[str], prefix: str = "") -> None:
    """Runs ONE command (no shell): prints the command line, then its output (stdout and stderr) as it comes,
    each line after `prefix`. The output is printed by Python, so it is shown in the VS Code debug console or Jupyter too
    (like PathList.run). Unlike PathList.run, a failure is NOT ignored: exit code not 0 -> subprocess.CalledProcessError."""
    print(f"{prefix}$ {shlex.join(command)}", flush=True)
    with subprocess.Popen(command,
                          stdout  = subprocess.PIPE,
                          stderr  = subprocess.STDOUT,   # errors with the normal output
                          text    = True,
                          errors  = "replace",           # bytes that are not text: shown as '?' instead of an error
                          bufsize = 1,                   # line by line
                          ) as process:
        assert process.stdout is not None  # for mypy: stdout=PIPE gives a stream
        for line in process.stdout:
            print(f"{prefix}{line}", end="", flush=True)
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, command)
