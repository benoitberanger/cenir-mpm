"""External tools (ANTs, FSL, AFNI, ...): check they are in the PATH before a preprocessing writes anything.

    check_tools({"antsRegistration": "ANTs", "fslmaths": "FSL", "3dcalc": "AFNI"})

Each preprocessing lists the tools it calls in its TOOLS attribute, and checks them first in run().
"""

import shutil

__all__ = ["check_tools", "MissingToolError"]  # public API


class MissingToolError(RuntimeError):
    """One or several external tools are not found in the PATH (see check_tools)."""


def check_tools(tools: dict[str, str]) -> None:
    """Checks that each tool is in the PATH. `tools`: {command: package}, the package is only for the message.

        check_tools({"antsRegistration": "ANTs", "SmoothImage": "ANTs"})

    MissingToolError if one or several are missing: ONE error that lists them all, e.g.
        2 tools not found in the PATH: antsRegistration (ANTs), SmoothImage (ANTs)
        install them, or load their module (e.g. `module load ANTs`), then check with `which antsRegistration`"""
    missing = [command for command in tools if shutil.which(command) is None]
    if not missing:
        return
    listed   = ", ".join(f"{command} ({tools[command]})" for command in missing)
    packages = sorted(set(tools[command] for command in missing))
    raise MissingToolError(f"{len(missing)} tool{'s' if len(missing) > 1 else ''} not found in the PATH: {listed}\n"
                           f"install them, or load their module (e.g. `module load {packages[0]}`), "
                           f"then check with `which {missing[0]}`")
