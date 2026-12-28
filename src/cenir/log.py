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
Used by Workflow.run to show its messages: prefix_prints(), colored().
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import io
import os
import re
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

__all__ = ["log_to", "logged", "capture_prints", "prefix_prints", "colored"]  # public API

P = ParamSpec("P")
R = TypeVar("R")


@contextlib.contextmanager
def log_to(path    : str | os.PathLike[str],
           append  : bool = False,
           terminal: bool = True,
           ) -> Iterator[None]:
    r"""Everything printed inside the `with` is shown in the terminal AND written to the file, as it comes:
    print() of Python, and the output of commands run with run_command / PathList.run / a Workflow.

        with log_to("/data/work/sub1.log"):
            run_command(f"ls -l {data_dir}")
            workflow.run()

    A file that exists is written again: the log of the last run only. append=True: added at its end.
    terminal=False: only written to the file, not shown in the terminal.
    The folder of the file is created. Can be nested: a print goes to every open log
    (with terminal=False: to this file only, not to the logs around it).
    The errors printed (stderr, e.g. Python warnings) are logged too.
    Not logged: an exception raised out of the `with` (Python shows it after), and what a program writes directly to
    the terminal without being printed by Python (a command run with subprocess, not with run_command).
    The colours (see colored()) are only in the terminal, not in the file.
    A progress line that ends with "\r" (1%, 2% ... on the same line) too: only its last state is in the file.
    The file is written line by line: `tail -f sub1.log` follows it live."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w", encoding="utf-8", buffering=1) as file:
        if terminal:
            with _tee_prints(file):
                yield
        else:
            with contextlib.redirect_stdout(file), contextlib.redirect_stderr(file):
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
    with _tee_prints(captured):
        yield captured


@contextlib.contextmanager
def prefix_prints(prefix: str) -> Iterator[None]:
    """Every line printed inside the `with` starts with `prefix` (errors, stderr, too):

        with prefix_prints("  | "):
            print("hello")          #   | hello

    If the last line is not finished (no line break), it is finished at the end of the `with`."""
    stdout = _Prefixed(sys.stdout, prefix)
    stderr = _Prefixed(sys.stderr, prefix)
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            yield
    finally:  # also after an error
        stdout.finish_line()
        stderr.finish_line()


def colored(text: str, color: str) -> str:
    """The text to print, in color: "bold", "green", "yellow", "red" or "grey".
    Only when it is shown in a real terminal: otherwise (a file, a pipe, Slurm), the text without color."""
    if not sys.stdout.isatty():
        return text
    return f"{_COLORS[color]}{text}{_NO_COLOR}"


###############################################################################
# internals
###############################################################################

# what a terminal understands as "change the color": it is not shown
_COLORS       = {"bold": "\033[1m", "green": "\033[32m", "yellow": "\033[33m", "red": "\033[31m", "grey": "\033[90m"}
_NO_COLOR     = "\033[0m"
_COLOR_CHANGE = re.compile(r"\033\[[0-9;]*m")


@contextlib.contextmanager
def _tee_prints(copy: Any) -> Iterator[None]:
    """Everything printed inside the `with` is shown in the terminal AND written to `copy` (errors, stderr, too)."""
    stdout = _Tee(sys.stdout, copy)
    stderr = _Tee(sys.stderr, copy)
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            yield
    finally:  # also after an error
        stdout.write_last_line()
        stderr.write_last_line()


# --- the fake terminals: _Tee and _Prefixed -------------------------------------------------------
#
# print("hello") only calls sys.stdout.write("hello"), then sys.stdout.write("\n").
# So an object with a write() method can take the place of sys.stdout (contextlib.redirect_stdout does it): it receives
# all the printed text, and passes it on to the stream that it replaces, `screen`: the terminal, or another fake terminal.
#
# write() receives pieces of text, not always whole lines. The end of a piece says what comes next:
#     "\n"     the line is finished
#     "\r"     back to the start of the same line: the next text replaces it (a progress line: 1%, 2% ...)
#     nothing  the line continues in the next piece

class _Tee(io.TextIOBase):
    r"""Writes to 2 streams: the screen, and a copy (a file, a StringIO). Used by log_to() and capture_prints().

    The screen receives everything, as it comes.
    The copy is made to be read later: without the colors, and only with the last state of a progress line.
    So the current line waits in `self.line`, until it is finished:

        received    self.line after    written in the copy
        " 1%\r"     " 1%"
        " 2%\r"     " 2%"              (" 1%" is replaced: never written)
        "\n"        ""                 " 2%\n"
    """

    def __init__(self, screen: Any, copy: Any) -> None:
        self.screen        = screen
        self.copy          = copy
        self.line          = ""     # the current line, not yet in the copy: it can still be replaced
        self.at_line_start = True   # the next text replaces the current line (after "\r"), or starts a new one

    def write(self, text: str) -> int:
        self.screen.write(text)
        for piece in io.StringIO(_COLOR_CHANGE.sub("", text), newline=""):  # newline="": a piece ends with "\n" or "\r" ; the last one can be without
            piece_text = piece.rstrip("\r\n")
            if piece_text and self.at_line_start:
                self.line = ""  # really replaced: there is a new text, not only a line break
            self.line         += piece_text
            self.at_line_start = piece.endswith(("\n", "\r"))
            if piece.endswith("\n"):
                self.line += "\n"
                self.write_last_line()
        return len(text)

    def write_last_line(self) -> None:
        """Writes the current line in the copy. Also called at the end of the `with`: the last line can be without line break."""
        self.copy.write(self.line)
        self.line = ""

    def flush(self) -> None:
        self.screen.flush()
        self.copy  .flush()

    def isatty(self) -> bool:
        """True if the screen is a real terminal: see colored()."""
        return bool(self.screen.isatty())


class _Prefixed(io.TextIOBase):
    r"""Writes `prefix` at the start of each line, then the line, to the screen. Used by prefix_prints().

    Nothing waits here: each piece is written immediately. Only 2 things are remembered about the last piece:

        last piece    at_line_start    is_finished
        "hello\n"     True             True
        " 1%\r"       True             False          the next text is written over it: it needs the prefix again
        "hel"         False            False          the next text continues the line: no prefix
    """

    def __init__(self, screen: Any, prefix: str) -> None:
        self.screen        = screen
        self.prefix        = prefix
        self.at_line_start = True   # the next text needs the prefix
        self.is_finished   = True   # the last line has its line break

    def write(self, text: str) -> int:
        for line in io.StringIO(text, newline=""):  # newline="": a line ends with "\n" or "\r" ; the last one can be without
            if self.at_line_start:
                self.screen.write(self.prefix)
            self.screen.write(line)
            self.at_line_start = line.endswith(("\n", "\r"))
            self.is_finished   = line.endswith("\n")
        return len(text)

    def finish_line(self) -> None:
        """Called at the end of the `with`: adds the missing line break, or the next print would continue the line, or erase it."""
        if not self.is_finished:
            self.screen.write("\n")
        self.flush()

    def flush(self) -> None:
        self.screen.flush()

    def isatty(self) -> bool:
        """True if the screen is a real terminal: see colored()."""
        return bool(self.screen.isatty())
