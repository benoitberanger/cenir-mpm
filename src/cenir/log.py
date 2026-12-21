"""Logging: what is shown in the terminal is ALSO written to a .log file, when asked.

Everything goes through print(): the Python code, and the commands (run_command prints their output). So copying what
is printed into a file (a "tee") logs all of it, with nothing to change in the code that prints.

Two ways, the same result:

    with log_to("/data/work/sub1.log"):                 # a block: everything printed inside is logged
        run_command(f"ls -l {data_dir}")
        workflow.run()

    @logged                                             # a function with a `log_file` parameter: the whole call is logged
    def preprocess_subject(subject_dir: Path, log_file: Path | None = None) -> None:
        ...

    preprocess_subject(sub1)                                        # terminal only
    preprocess_subject(sub1, log_file=sub1 / "preprocess.log")      # terminal AND file

run_command and Workflow.run are @logged: they have a `log_file` parameter.

To get what is printed as a text, instead of a file: `with capture_prints() as captured:` (used by PythonStep).
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import io
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

__all__ = ["log_to", "logged", "capture_prints"]  # public API

P = ParamSpec("P")
R = TypeVar("R")


@contextlib.contextmanager
def log_to(path    : str | os.PathLike[str],
           append  : bool = False,
           terminal: bool = True,
           ) -> Iterator[None]:
    """Everything printed inside the `with` is shown in the terminal AND written to the file, as it comes:
    print() of Python, and the output of commands run with run_command / PathList.run / a Workflow.

        with log_to("/data/work/sub1.log"):
            run_command(f"ls -l {data_dir}")
            workflow.run()

    A file that exists is written again: the log of the last run only. append=True: added at its end.
    terminal=False: only written to the file, not shown in the terminal (used by Workflow.run, for the log of each step).
    The folder of the file is created. Can be nested: a print goes to every open log
    (with terminal=False: to this file only, not to the logs around it).
    The errors printed (stderr, e.g. Python warnings) are logged too.
    Not logged: an exception raised out of the `with` (Python shows it after), and what a program writes directly to
    the terminal without being printed by Python (a command run with subprocess, not with run_command).
    The file is written line by line: `tail -f sub1.log` follows it live."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with (open(path, "a" if append else "w", encoding="utf-8", buffering=1) as file,
          contextlib.redirect_stdout(_Tee(sys.stdout, file) if terminal else file),
          contextlib.redirect_stderr(_Tee(sys.stderr, file) if terminal else file)):
        yield


def logged(function: Callable[P, R]) -> Callable[P, R]:
    """Decorator: when a call gives `log_file` (not None), the whole call runs inside `log_to(log_file)`.
    A file that exists is written again. To put several calls in one log: `with log_to(path):` around them.

        @logged
        def preprocess_subject(subject_dir: Path, log_file: Path | None = None) -> None:
            ...                                                 # the body never uses log_file: it just prints

        preprocess_subject(sub1, log_file=sub1 / "preprocess.log")

    The function declares `log_file` itself: so its signature (help(), the IDE, mypy) shows it.
    A function without a `log_file` parameter -> TypeError, when it is decorated."""
    signature = inspect.signature(function)
    if "log_file" not in signature.parameters:
        raise TypeError(f"@logged {function.__qualname__}: it needs a parameter `log_file: str | os.PathLike[str] | None = None`")

    @functools.wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        log_file = signature.bind(*args, **kwargs).arguments.get("log_file")
        if log_file is None  : return function(*args, **kwargs)
        with log_to(log_file): return function(*args, **kwargs)

    return wrapper


@contextlib.contextmanager
def capture_prints() -> Iterator[io.StringIO]:
    """Everything printed inside the `with` is shown in the terminal AND kept as a text (errors, stderr, too):

        with capture_prints() as captured:
            print("hello")
        text = captured.getvalue()  # hello

    Like log_to(), with a text instead of a file."""
    captured = io.StringIO()
    with (contextlib.redirect_stdout(_Tee(sys.stdout, captured)),
          contextlib.redirect_stderr(_Tee(sys.stderr, captured))):
        yield captured


###############################################################################
# internals
###############################################################################

class _Tee(io.TextIOBase):
    """A text stream that writes to 2 streams: the screen (shown as it comes) and a copy (a file, a StringIO)."""

    def __init__(self, screen: Any, copy: Any) -> None:
        self.screen = screen
        self.copy   = copy

    def write(self, text: str) -> int:
        self.screen.write(text)
        self.copy  .write(text)
        return len(text)

    def flush(self) -> None:
        self.screen.flush()
        self.copy  .flush()
