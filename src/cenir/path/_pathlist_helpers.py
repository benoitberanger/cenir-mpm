"""Internals of PathList (pathlist.py): helpers used by its methods. Not part of the API.

The helpers that work on a PathList take it as first argument: `_apply(pathlist, func)` is what
`pathlist._apply(func)` would be as a method.
"""

from __future__ import annotations

import inspect
import os
import re
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar, get_args

from .search_warning import OnUnexpected, SearchWarning

if TYPE_CHECKING:  # for the type checker only: importing pathlist.py at run time would be circular (it imports this file)
    from .pathlist import Item, PathList, Pattern

P = TypeVar("P", bound="PathList")  # a PathList, or a subclass of it: the result has the same type as the input

# --- Conversion: str / PathLike / iterable -> Item, used by PathList.__init__ and the list methods ---

def _to_item(cls: type[PathList], item: Any) -> Item:
    """str / PathLike -> Path ; other iterable (a PathList too: it is copied) -> nested PathList of type `cls`."""
    if isinstance(item, Path)              : return item
    if isinstance(item, (str, os.PathLike)): return Path(item)
    if isinstance(item, Iterable)          : return cls(item)  # a new PathList: a group is never shared by 2 PathLists
    raise TypeError(f"PathList items must be str, PathLike or iterable of them, not {type(item).__name__}")

def _to_items(cls: type[PathList], items: Any) -> list[Item]:
    """A single str / PathLike counts as ONE path (never iterated character by character)."""
    if isinstance(items, (str, os.PathLike)):
        return [_to_item(cls, items)]
    return [_to_item(cls, item) for item in items]

# --- Applying a Path method on every path, used by every Path method of PathList ------------------

def _apply(pathlist: PathList,
           func    : Callable[..., Any],
           *args   : Any,
           **kwargs: Any,
           ) -> list[Any]:
    """func(path, *args, **kwargs) for every path, keeping the groups as nested lists."""
    n            = len(pathlist)
    split_args   = [_split(value, n) for value in args]
    split_kwargs = {key: _split(value, n) for key, value in kwargs.items()}
    out: list[Any] = []
    for i, item in enumerate(pathlist):
        item_args   = [values[i] for values in split_args]
        item_kwargs = {key: values[i] for key, values in split_kwargs.items()}
        if not isinstance(item, Path):  # a group: apply inside it
            out.append(_apply(item, func, *item_args, **item_kwargs))
            continue
        for value in [*item_args, *item_kwargs.values()]:
            if not _is_one_value(value):
                raise ValueError(f"expected ONE value for the path {item}, got an Iterable: {value!r}")
        out.append(func(item, *item_args, **item_kwargs))
    return out

def _apply_path(pathlist: P,
                func    : Callable[..., Any],
                *args   : Any,
                **kwargs: Any,
                ) -> P:
    """Same as _apply(), for a `func` that gives a Path (or a list of paths, which becomes a group)."""
    return type(pathlist)(_apply(pathlist, func, *args, **kwargs))

# --- Used by PathList.__repr__ --------------------------------------------------------------------

def _plain(pathlist: PathList) -> list[Any]:
    """Nested list of str, for __repr__."""
    return [str(item) if isinstance(item, Path) else _plain(item) for item in pathlist]

# --- Used by tree() -------------------------------------------------------------------------------

Tree: TypeAlias = dict[str, "Tree"]  # {name: {child name: {...}}}

# --- .nii.gz is ONE extension ---------------------------------------------------------------------

NIFTI_GZ = ".nii.gz"

def _suffix(path: Path) -> str:
    """Like Path.suffix, but `.nii.gz` is ONE extension: `T1w.nii.gz` -> `.nii.gz` (Path gives `.gz`)."""
    if path.name.endswith(NIFTI_GZ) and path.name != NIFTI_GZ:
        return NIFTI_GZ
    return path.suffix

def _stem(path: Path) -> str:
    """Like Path.stem, but `.nii.gz` is ONE extension: `T1w.nii.gz` -> `T1w` (Path gives `T1w.nii`)."""
    return path.name[: len(path.name) - len(_suffix(path))]

def _with_suffix(path: Path, suffix: str) -> Path:
    """Like Path.with_suffix, but `.nii.gz` is ONE extension: `T1w.nii.gz` -> `T1w.json` (Path gives `T1w.nii.json`)."""
    if suffix and (not suffix.startswith(".") or suffix == "."):
        raise ValueError(f"invalid suffix {suffix!r}: must start with '.', like '.json'")
    return path.with_name(_stem(path) + suffix)

def _with_stem(path: Path, stem: str) -> Path:
    """Like Path.with_stem, but `.nii.gz` is ONE extension: `T1w.nii.gz` -> `T2w.nii.gz` (Path gives `T2w.gz`)."""
    return path.with_name(stem + _suffix(path))

# --- Path methods giving several paths -> a sorted list, which becomes one group per path ---------

def _glob   (path: Path, pattern: str) -> list[Path]: return sorted(path.glob   (pattern))
def _rglob  (path: Path, pattern: str) -> list[Path]: return sorted(path.rglob  (pattern))
def _iterdir(path: Path              ) -> list[Path]: return sorted(path.iterdir(       ))
def _parents(path: Path              ) -> list[Path]: return list  (path.parents        )  # closest first, like Path

# --- Arguments of the Path methods applied on every path ------------------------------------------
#
#   ONE value (str, bytes, PathLike, int, bool, None, ...)  -> the same for all paths
#   an Iterable (list, tuple, PathList, generator, ...)    -> one value per item (same length)
#
#   The rule applies again inside each group: a group can get ONE value for all its paths,
#   or an Iterable with one value per path.

def _is_one_value(value: Any) -> bool:
    """str / bytes / PathLike are iterable, but count as ONE value (never split into characters)."""
    return isinstance(value, (str, bytes, bytearray, os.PathLike)) or not isinstance(value, Iterable)

def _split(value: Any, n: int) -> list[Any]:
    """ONE value -> repeated n times ; Iterable -> its values, which must be n."""
    if _is_one_value(value):
        return [value] * n
    values = list(value)
    if len(values) != n:
        raise ValueError(f"expected ONE value, or {n} values (one per item), got {len(values)}: {values!r}")
    return values

# --- Search helpers, used by gdir() / gfile() -----------------------------------------------------

def _compile(pattern: Pattern) -> list[re.Pattern[str]]:
    """One regex -> [regex] ; a list of regex -> all of them (a name matching ANY of them is found: OR)."""
    if isinstance(pattern, (str, re.Pattern)):
        return [re.compile(pattern)]
    regexes = [re.compile(p) for p in pattern]
    if not regexes:
        raise ValueError("empty list of patterns: give at least one regex")
    return regexes

def _check_n(n: int | None) -> None:
    """n must be None, or an int >= 0 (a bool is refused, though it is an int in Python)."""
    if n is None:
        return
    if not isinstance(n, int) or isinstance(n, bool):
        raise TypeError(f"n must be an int or None, not {type(n).__name__}")
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")

@dataclass
class _Level:
    """One level of a search (one pattern), and what went wrong in it: shown as ONE warning per level."""
    regexes   : list[re.Pattern[str]]                                   # a name matching ANY of them is found
    want_dir  : bool                                                    # True: search dirs ; False: search files
    n         : int | None                                              # expected matches in each dir ; None: at least 1
    missing_ok: bool                                                    # True: a dir without any match is fine
    searched  : int                    = 0                              # number of dirs searched
    wrong     : list[tuple[Path, int]] = field(default_factory=list)    # (dir, number found), when not expected

    def is_expected(self, found: int) -> bool:
        """Is `found` (number of matches in one dir) what this level expects?"""
        if found == 0 and self.missing_ok:
            return True
        return found >= 1 if self.n is None else found == self.n

    def scan(self, directory: Path) -> list[Path]:
        """Entries of `directory` whose name matches ANY of the regexes (re.search), sorted by name.
        Notes `directory` in `wrong` when the number found is not the expected one."""
        with os.scandir(directory) as entries:
            found = sorted(
                Path(entry.path)
                for entry in entries
                if any(regex.search(entry.name) for regex in self.regexes)
                and (entry.is_dir() if self.want_dir else entry.is_file())
            )
        self.searched += 1
        if not self.is_expected(len(found)):
            self.wrong.append((directory, len(found)))
        return found

    def warning(self) -> str:
        """e.g.  '^mni$' : not the expected number of directories (at least 1) in 2 of 11 searched dirs:
                     0 found in /data/sub1/S04_BOLD_run1_AP
                     0 found in /data/sub1/S05_BOLD_run1_PA"""
        patterns = " OR ".join(f"'{regex.pattern}'" for regex in self.regexes)  # as written in r"...": no doubled backslash
        if patterns == "''":  # gdir() / gfile() without pattern
            patterns = "'' (any name)"
        kind     = "directories" if self.want_dir else "files"
        expected = "at least 1"  if self.n is None else f"n={self.n}"
        if self.missing_ok and self.n is not None:  # (without n, missing_ok accepts any number: no warning)
            expected += ", or 0"
        dirs     = "dir" if self.searched == 1 else "dirs"
        header   = f"{patterns} : not the expected number of {kind} ({expected}) in {len(self.wrong)} of {self.searched} searched {dirs}:"
        lines    = [f"    {found} found in {directory}" for directory, found in self.wrong]
        return "\n".join([header, *lines])

def _search_levels(pathlist     : P,
                   patterns     : tuple[Pattern, ...],
                   n            : int | None,
                   missing_ok   : bool,
                   on_unexpected: OnUnexpected,
                   last_is_file : bool,
                   ) -> P:
    """gdir() / gfile(): one search per pattern, each one inside the dirs found by the previous one."""
    if not patterns:  # no pattern: every name matches ("" is found in any name)
        patterns = ("",)
    _check_n(n)
    if not isinstance(missing_ok, bool):
        raise TypeError(f"missing_ok must be a bool, not {type(missing_ok).__name__}")
    if not isinstance(on_unexpected, str):
        raise TypeError(f"on_unexpected must be a str, not {type(on_unexpected).__name__}")
    action = on_unexpected.lower()  # case insensitive: "Error" -> "error"
    if action not in get_args(OnUnexpected):
        raise ValueError(f"on_unexpected must be one of {get_args(OnUnexpected)} (any case), got {on_unexpected!r}")

    *dir_patterns, last_pattern = patterns
    levels  = [_Level(_compile(pattern), want_dir=True, n=None, missing_ok=missing_ok) for pattern in dir_patterns]
    levels += [_Level(_compile(last_pattern), want_dir=not last_is_file, n=n, missing_ok=missing_ok)]

    result = pathlist
    for level in levels:
        is_last = level is levels[-1]
        result  = _search(result, level, group=is_last and last_is_file)

    for level in levels:
        if not level.wrong:
            continue
        if action == "ignore":
            continue
        if action == "error":
            raise SearchWarning(level.warning())  # the first pattern with a problem ; same message as the warning
        warnings.warn(level.warning(), SearchWarning, stacklevel=3)  # 3: points to the line calling gdir() / gfile()
    return result

def _search(pathlist: P,
            level   : _Level,
            group   : bool,
            ) -> P:
    """One level of search on every dir, keeping the groups. group=True: one group of results per dir (gfile)."""
    out: list[Item] = []
    for item in pathlist:
        if not isinstance(item, Path):  # a group: search inside it, the results stay in their group
            out.append(_search(item, level, group))
        elif group:
            out.append(type(pathlist)(level.scan(item)))
        else:
            out.extend(level.scan(item))
    return type(pathlist)(out)

# --- Docstrings of the Path methods, for help() ---------------------------------------------------
#
#   The one-line Path methods of PathList have no docstring of their own.
#   Each one gets the docstring of the Path method, with what the PathList method gives, so that help() explains it:
#       help(PathList.exists)  ->  On every path: Path.exists()
#                                  Gives a list[bool]: one value per path, nested like the groups.
#                                  <the doc of Path.exists>
#   NB: only help() sees it. An IDE reads the source code, and shows the signature only.

GIVES_GROUPS = {"parents", "glob", "rglob", "iterdir"}  # Path gives several paths -> one group per path

def _gives(name: str, annotation: str) -> str:
    """What the PathList method `name` gives, from its return annotation (a str: `from __future__ import annotations`)."""
    if annotation == "None":
        return "Gives None: the action is done on every path."
    if annotation == "Self" and name == "parents":
        return "Gives a PathList: one group of paths per path (closest parent first)."
    if annotation == "Self" and name in GIVES_GROUPS:
        return "Gives a PathList: one group of paths per path (sorted)."
    if annotation == "Self":
        return "Gives a PathList: one path per path, with the same groups."
    if annotation.startswith("list["):
        return f"Gives a {annotation}: one value per path, nested like the groups."
    raise TypeError(f"PathList.{name}: unknown return annotation {annotation!r}: add it to _gives()")

def _copy_path_docstrings(cls: type) -> None:
    """Gives each Path method of `cls` (PathList) the docstring of the Path method. Called once, in pathlist.py."""
    for name in dir(Path):
        if name.startswith("_"):
            continue
        member   = cls.__dict__.get(name)  # defined in the class itself (not inherited from MutableSequence)
        path_doc = getattr(Path, name).__doc__
        if member is None or member.__doc__ is not None or not path_doc:
            continue
        is_property = isinstance(member, property)
        function    = member.fget if is_property else member
        call        = ""          if is_property else "()"
        gives       = _gives(name, function.__annotations__["return"])
        member.__doc__ = f"On every path: Path.{name}{call}\n{gives}\n\n{inspect.cleandoc(path_doc)}"
