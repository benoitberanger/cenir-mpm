"""External tools (ANTs, FSL, AFNI, ...): check they are in the PATH before a preprocessing writes anything.

    check_tools({"ANTs": ["antsRegistration", "SmoothImage"], "FSL": ["fslmaths"], "AFNI": ["3dcalc"]})

Each workflow lists the tools it calls in its TOOLS attribute, and checks them first in run().
"""

import shutil

__all__ = ["check_tools", "MissingToolError"]  # public API


class MissingToolError(RuntimeError):
    """One or several external tools are not found in the PATH (see check_tools)."""


def check_tools(*tools: dict[str, list[str]]) -> None:
    """Checks that each command is in the PATH. `tools`: {package: [command, ...]}, always a list, even for 1 command.
    Several dicts (e.g. the TOOLS of several workflows) are merged: a command listed twice is checked once.

        check_tools({"ANTs": ["antsRegistration", "SmoothImage"], "FSL": ["fslmaths"]})
        check_tools({"ANTs": ["SmoothImage"]}, {"ANTs": ["SmoothImage", "ImageMath"]})

    MissingToolError if one or several are missing: ONE error that lists them all, by package, e.g.
        2 tools not found in the PATH: ANTs (SmoothImage), FSL (fslmaths)
        install them, or load their module (e.g. `module load ANTs`), then check with `which SmoothImage`
    TypeError if the commands of a package are a str, not a list: {"FSL": "fslmaths"} would check f, s, l, ..."""
    merged: dict[str, list[str]] = {}  # {package: [command, ...]}, each command once
    for package_commands in tools:
        for package, commands in package_commands.items():
            if isinstance(commands, str):
                raise TypeError(f"the commands of {package} must be a list, even for one: {{{package!r}: [{commands!r}]}}")
            merged.setdefault(package, [])
            merged[package] += [command for command in commands if command not in merged[package]]

    missing: dict[str, list[str]] = {}  # {package: [missing command, ...]}
    for package, commands in merged.items():
        for command in commands:
            if shutil.which(command) is None:
                missing.setdefault(package, []).append(command)
    if not missing:
        return

    n_missing     = sum(len(commands) for commands in missing.values())
    listed        = ", ".join(f"{package} ({', '.join(commands)})" for package, commands in missing.items())
    first_package = next(iter(missing))
    first_command = missing[first_package][0]
    raise MissingToolError(f"{n_missing} tool{'s' if n_missing > 1 else ''} not found in the PATH: {listed}\n"
                           f"install them, or load their module (e.g. `module load {first_package}`), "
                           f"then check with `which {first_command}`")
