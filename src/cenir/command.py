"""run_command(): run ONE command line and print its output as it comes. Used by PathList.run and CommandStep.

    exit_code = run_command(["ls", "-l", "/data"])
"""

from __future__ import annotations

import shlex
import subprocess

__all__ = ["run_command"]  # public API


def run_command(args: list[str]) -> int:
    """Runs ONE command, without a shell: each item of `args` is ONE argument. Gives its exit code (0: success).
    Prints the command line first ($ ls -l /data), then the output of the command, line by line, as it comes.

    The output is read here and printed by Python (not written directly by the command): so it is shown wherever
    print() is shown, e.g. the VS Code debug console or Jupyter, which do not show what a command writes directly.
    Its errors (stderr) are printed with its normal output, in the order they come.
    A command that does not exist -> FileNotFoundError."""
    print(f"$ {shlex.join(args)}", flush=True)
    with subprocess.Popen(args,
                          stdout  = subprocess.PIPE,
                          stderr  = subprocess.STDOUT,   # errors with the normal output
                          text    = True,
                          errors  = "replace",           # bytes that are not text: shown as '?' instead of an error
                          bufsize = 1,                   # line by line
                          ) as process:
        assert process.stdout is not None  # for mypy: stdout=PIPE gives a stream
        for line in process.stdout:
            print(line, end="", flush=True)
    return process.returncode
