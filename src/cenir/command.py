"""run_command(): run ONE command line, print its output as it comes, and give back its exit code and its log.
Used by PathList.run and CommandStep.

    exit_code, log = run_command(["ls", "-l", "/data"])  # a list: each item is ONE argument
    exit_code, log = run_command(f"ls -l {data_dir}")    # or one command line (a str, an f-string), split like a shell
    run_command("ls -l /data", log_file="/work/ls.log")  # also written to a log file, see cenir.log
"""

from __future__ import annotations

import io
import os
import shlex
import subprocess
from typing import NamedTuple

from cenir.log import logged

__all__ = ["run_command", "RunResult"]  # public API


class RunResult(NamedTuple):
    """What a run gives back. Unpack it, `exit_code, log = run_command(...)`, or read result.exit_code, result.log."""
    exit_code: int  # 0: success (by convention of the tools)
    log      : str  # all the printed output (for a command: stdout and stderr, in the order they come), as one text


@logged
def run_command(args         : str | list[str]                     ,
                log_file     : str | os.PathLike[str] | None = None,
                print_command: bool                          = True,
                ) -> RunResult:
    """Runs ONE command, without a shell. Gives its exit code and its log.
    `args` is either:
        a list, each item is ONE argument     : ["ls", "-l", "/data"]
        one command line, a str or an f-string: "ls -l /data", f"ls -l {data_dir}"
                                                split like a shell does, quotes respected: "echo 'a b'" -> 2 arguments
    Careful with a str or a Path in an f-string: with spaces (/data/my dir), it is split into 2 arguments.
    Quote it, f"ls -l {shlex.quote(str(path))}", or give a list. A PathList does it itself: f"ls -l {files}".
    Still no shell, even with a str: no pipes |, no *, no $VAR, no &&.
    log_file: also written there (the command line and the output). A file that exists is written again (see cenir.log).
    print_command: False -> only the output is printed, not the command line (a Workflow shows it itself).

    Prints the command line first ($ ls -l /data), then the output of the command, line by line, as it comes.
    A failure (exit code not 0) does not raise: the caller decides what to do with it.

    The output is read here and printed by Python (not written directly by the command): so it is shown wherever
    print() is shown, e.g. the VS Code debug console or Jupyter, which do not show what a command writes directly.
    Its errors (stderr) are printed with its normal output, in the order they come.
    A progress line that the command writes again and again on itself (1%, 2% ...) stays ONE line in the terminal.
    Only its last state is in the log.
    A command that does not exist -> FileNotFoundError."""
    if isinstance(args, str):
        args = shlex.split(args)
    if print_command:
        print(f"$ {shlex.join(args)}", flush=True)
    with subprocess.Popen(args,
                          stdout  = subprocess.PIPE,
                          stderr  = subprocess.STDOUT,   # errors with the normal output
                          ) as process:
        assert process.stdout is not None  # for mypy: stdout=PIPE gives a stream
        output = io.TextIOWrapper(process.stdout,
                                  errors  = "replace",   # bytes that are not text: shown as '?' instead of an error
                                  newline = "",          # a line ends with "\n", or with "\r" (a progress line, written again): both are kept
                                  )
        lines: list[str] = []
        for line in output:
            line = line.replace("\r\n", "\n")  # the line break of Windows
            print(line, end="", flush=True)
            if not line.endswith("\r"):        # the next line replaces it
                lines.append(line)
    return RunResult(exit_code=process.returncode, log="".join(lines))
