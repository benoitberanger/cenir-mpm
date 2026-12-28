r"""The marks `:in` and `:out` of a PathList in an f-string: they say which files a command reads, and which ones it writes.

    f"SmoothImage 3 {image:in} 8.0 {smoothed:out} 1"

A mark is hidden in the text, around the paths:  \0in:/data/dir1/mag.nii\0
PathList.__format__() writes the marks, CommandStep reads them, then removes them from the command.

\0 (the null character) is never in a path, and no command accepts it: if a mark is left in a command, Python refuses to run it
(ValueError: embedded null byte).

Not part of the API: `from cenir.path import ...` does not give them.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path


def add_mark(text: str, mark: str) -> str:
    """`text`: paths, quoted where needed (str(pathlist)). `mark`: "in" or "out", ValueError if it is something else."""
    if mark not in ("in", "out"):
        raise ValueError(f"unknown mark {mark!r} for a PathList in an f-string: use {{files}}, {{files:in}} or {{files:out}}")
    return f"\0{mark}:{text}\0"


def read_marks(command: str) -> tuple[list[Path], list[Path]]:
    """The paths marked `:in`, and the paths marked `:out`, in the order of the command."""
    marked: dict[str, list[Path]] = {"in": [], "out": []}
    for mark, text in _MARK.findall(command):
        marked[mark] += [Path(path) for path in shlex.split(text)]
    return marked["in"], marked["out"]


def remove_marks(command: str) -> str:
    """The command as it is run: the paths stay, without their marks."""
    return _MARK.sub(r"\2", command)


###############################################################################
# internals
###############################################################################

_MARK = re.compile(r"\0(in|out):(.*?)\0", re.DOTALL)  # DOTALL: a path can have a line break in its name
