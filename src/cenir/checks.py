"""Checks of the settings given by the user. ValueError if the value is wrong, with the name of the variable:

    fwhm = -8.0
    check_positive(fwhm)                          ValueError: fwhm must be > 0, got -8.0
    check_not_negative(border)                    ValueError: border must be >= 0, got -1
    check_between(percent, 0, 100)                ValueError: percent must be between 0 and 100, got 120
    check_choice(mode, ["linear", "nearest"])     ValueError: mode must be one of ['linear', 'nearest'], got 'cubic'
    check_int_or_none(max_items)                  ValueError: max_items must be >= 0, got -1
    check_type(missing_ok, bool)                  TypeError: missing_ok must be a bool, not int
    check_single_pathlist(target)                 ValueError: target: expected 1 path, got 0 (nothing found?)

Each check gives back the value, to check and store it on one line:

    self.fwhm  : float    = check_positive(fwhm)
    self.target: PathList = check_single_pathlist(target)    # a new PathList, of 1 path, without group

The name is not given: it is read in the source code of the call, only when the value is wrong.
When there is no source code (e.g. a line typed in the `python` terminal), the message says "value".
"""

from __future__ import annotations

import ast
import inspect
import sys
from collections.abc import Collection
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:  # for the type checker only: importing cenir.path at run time would be circular (it imports this file)
    from cenir.path import PathList

__all__ = ["check_positive", "check_not_negative", "check_between", "check_choice", "check_int_or_none", "check_type",
           "check_single_pathlist"]  # public API

# the result of a check has the same type as its input
T           = TypeVar("T"          )                      # any type
Number      = TypeVar("Number"     , bound=float       )  # float, or int
IntOrNone   = TypeVar("IntOrNone"  , bound="int | None")
AnyPathList = TypeVar("AnyPathList", bound="PathList"  )  # a PathList, or a subclass of it


# The `/`: the value is given without its name, check_positive(fwhm), so it is always the 1st argument of the call.

def check_positive(value: Number, /) -> Number:
    """ValueError if the value is not > 0."""
    if value <= 0:
        raise ValueError(f"{_name_of_the_value()} must be > 0, got {value}")
    return value


def check_not_negative(value: Number, /) -> Number:
    """ValueError if the value is not >= 0."""
    if value < 0:
        raise ValueError(f"{_name_of_the_value()} must be >= 0, got {value}")
    return value


def check_between(value: Number, low: float, high: float, /) -> Number:
    """ValueError if the value is not between low and high (both are accepted)."""
    if value < low or value > high:
        raise ValueError(f"{_name_of_the_value()} must be between {low} and {high}, got {value}")
    return value


def check_choice(value: T, choices: Collection[Any], /) -> T:
    """ValueError if the value is not one of the choices."""
    if value not in choices:
        raise ValueError(f"{_name_of_the_value()} must be one of {list(choices)}, got {value!r}")
    return value


def check_int_or_none(value: IntOrNone, /) -> IntOrNone:
    """For a number of items, or None. TypeError if the value is not an int or None, ValueError if it is not >= 0.
    True and False are refused: a bool is an int in Python."""
    if value is None:
        return value
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{_name_of_the_value()} must be an int or None, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{_name_of_the_value()} must be >= 0, got {value}")
    return value


def check_type(value: T, expected_type: type, /) -> T:
    """TypeError if the value is not of this type (or a subclass of it)."""
    if not isinstance(value, expected_type):
        raise TypeError(f"{_name_of_the_value()} must be a {expected_type.__name__}, not {type(value).__name__}")
    return value


def check_single_pathlist(pathlist: AnyPathList, /) -> AnyPathList:
    r"""Checks that there is exactly 1 path (groups do not matter), and gives a PathList of this path, without group.
    ValueError for 0 or several paths, with what was found.

        target = session.gdir(r"_mt0_.*_c9$").gfile(r"_e1\.nii$")
        target = check_single_pathlist(target)
        # ValueError: target: expected 1 path, got 0 (nothing found?):
        # PathList: empty
    """
    paths = pathlist.paths()
    if len(paths) != 1:
        hint = "nothing found?" if len(paths) == 0 else "search too broad?"
        raise ValueError(f"{_name_of_the_value()}: expected 1 path, got {len(paths)} ({hint}):\n{pathlist.structure()}")
    return type(pathlist)(paths[0])


###############################################################################
# internals
###############################################################################

def _name_of_the_value() -> str:
    """The 1st argument of the call of a check, as written in the source code: 'fwhm' for check_positive(fwhm).
    Called by a check only: the call is searched 2 levels up.

    Python knows the position of the call in the file (it is what draws the ^^^^ in a traceback):
    the call at this position is searched in the file."""
    caller        = sys._getframe(2)  # 0: this function, 1: the check, 2: the code that called the check
    call_position = inspect.getframeinfo(caller).positions

    try:
        source_lines, _ = inspect.findsource(caller)
        source_tree     = ast.parse("".join(source_lines))
    except (OSError, SyntaxError):  # no source code ; or the file was changed since the start of the script, and is not valid now
        source_tree     = ast.parse("")

    for node in ast.walk(source_tree):
        if isinstance(node, ast.Call):
            node_position = (node.lineno, node.end_lineno, node.col_offset, node.end_col_offset)
            if node_position == call_position:
                return ast.unparse(node.args[0])
    return "value"  # call not found
