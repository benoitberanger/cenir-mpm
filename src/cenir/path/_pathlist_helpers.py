"""Internals of PathList (pathlist.py): helpers used by its methods. Not part of the API.

The helpers that work on a PathList take it as first argument: `_apply(pathlist, func)` is what
`pathlist._apply(func)` would be as a method.

The file follows the order of pathlist.py:
  conversion (str -> Path) | search: gdir() gfile() | Path methods on every path | .nii.gz |
  symlink_tree() | run() | flatten() tree() structure() count | repr | help() of the Path methods
"""

from __future__ import annotations

import errno
import inspect
import os
import re
import shlex
import subprocess
import warnings
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar, get_args

from .search_warning import OnUnexpected, SearchWarning

if TYPE_CHECKING:  # for the type checker only: importing pathlist.py at run time would be circular (it imports this file)
    from .pathlist import Item, PathList, Pattern

P = TypeVar("P", bound="PathList")  # a PathList, or a subclass of it: the result has the same type as the input


# --- Conversion: str / PathLike / iterable -> Item, used by PathList.__init__ and the list methods ---

def _to_item(like: PathList, item: Any) -> Item:
    """str / PathLike -> Path ; other iterable (a PathList too: it is copied) -> nested PathList.
    The groups are of the same type as `like` (the PathList receiving the item)."""
    if isinstance(item, Path)              : return item
    if isinstance(item, (str, os.PathLike)): return Path(item)
    if isinstance(item, Iterable)          : return type(like)(item)  # a new PathList: a group is never shared by 2 PathLists
    raise TypeError(f"PathList items must be str, PathLike or iterable of them, not {type(item).__name__}")

def _to_items(like: PathList, items: Any) -> list[Item]:
    """A single str / PathLike counts as ONE path (never iterated character by character)."""
    if isinstance(items, (str, os.PathLike)):
        return [_to_item(like, items)]
    return [_to_item(like, item) for item in items]


# --- Search: gdir() / gfile() ---------------------------------------------------------------------

def _search_levels(pathlist     : P,
                   patterns     : tuple[Pattern, ...],
                   n            : int | None,
                   missing_ok   : bool,
                   on_unexpected: OnUnexpected,
                   last_is_file : bool,
                   ) -> P:
    """gdir() / gfile(): one search per pattern, each one inside the dirs found by the previous one."""
    action = _check_search_args(n, missing_ok, on_unexpected)
    if not patterns:  # no pattern: every name matches ("" is found in any name)
        patterns = ("",)

    *dir_patterns, last_pattern = patterns
    levels  = [_SearchLevel(_compile(pattern), want_dir=True, n=None, missing_ok=missing_ok) for pattern in dir_patterns]
    levels += [_SearchLevel(_compile(last_pattern), want_dir=not last_is_file, n=n, missing_ok=missing_ok)]

    found = pathlist  # what the searches have found so far: at first, the dirs to search
    for level in levels:
        is_last = level is levels[-1]
        found   = _search(found, level, group=is_last and last_is_file)

    for level in levels:
        if not level.unexpected or action == "ignore":
            continue
        if action == "error":
            raise SearchWarning(level.warning())  # the first pattern with a problem ; same message as the warning
        warnings.warn(level.warning(), SearchWarning, stacklevel=3)  # 3: points to the line calling gdir() / gfile()
    return found

def _check_search_args(n: int | None, missing_ok: bool, on_unexpected: OnUnexpected) -> str:
    """Checks the arguments of gdir() / gfile() ; gives on_unexpected in lower case: "Error" -> "error"."""
    if n is not None and (not isinstance(n, int) or isinstance(n, bool)):  # a bool is refused, though it is an int in Python
        raise TypeError(f"n must be an int or None, not {type(n).__name__}")
    if n is not None and n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if not isinstance(missing_ok, bool):
        raise TypeError(f"missing_ok must be a bool, not {type(missing_ok).__name__}")
    if not isinstance(on_unexpected, str):
        raise TypeError(f"on_unexpected must be a str, not {type(on_unexpected).__name__}")
    action = on_unexpected.lower()
    if action not in get_args(OnUnexpected):
        raise ValueError(f"on_unexpected must be one of {get_args(OnUnexpected)} (any case), got {on_unexpected!r}")
    return action

def _compile(pattern: Pattern) -> list[re.Pattern[str]]:
    """One regex -> [regex] ; a list of regex -> all of them (a name matching ANY of them is found: OR)."""
    if isinstance(pattern, (str, re.Pattern)):
        return [re.compile(pattern)]
    regexes = [re.compile(p) for p in pattern]
    if not regexes:
        raise ValueError("empty list of patterns: give at least one regex")
    return regexes

def _search(pathlist: P,
            level   : _SearchLevel,
            group   : bool,
            ) -> P:
    """One level of search on every dir, keeping the groups. group=True: one group of results per dir (gfile)."""
    found: list[Item] = []
    for item in pathlist:
        if not isinstance(item, Path):  # a group: search inside it, the results stay in their group
            found.append(_search(item, level, group))
        elif group:
            found.append(type(pathlist)(level.scan(item)))
        else:
            found.extend(level.scan(item))
    return type(pathlist)(found)

@dataclass
class _SearchLevel:
    """One level of a search (one pattern), and the dirs where it did not find what was expected: ONE warning per level."""
    regexes   : list[re.Pattern[str]]                                   # a name matching ANY of them is found
    want_dir  : bool                                                    # True: search dirs ; False: search files
    n         : int | None                                              # expected matches in each dir ; None: at least 1
    missing_ok: bool                                                    # True: a dir without any match is fine
    searched  : int                    = 0                              # number of dirs searched
    unexpected: list[tuple[Path, int]] = field(default_factory=list)    # (dir, number found), when not the expected number

    def is_expected(self, n_found: int) -> bool:
        """Is `n_found` (number of matches in one dir) what this level expects?"""
        if n_found == 0 and self.missing_ok:
            return True
        return n_found >= 1 if self.n is None else n_found == self.n

    def scan(self, directory: Path) -> list[Path]:
        """Entries of `directory` whose name matches ANY of the regexes (re.search), sorted by name.
        Notes `directory` in `unexpected` when the number found is not the expected one."""
        with os.scandir(directory) as entries:
            found = sorted(
                Path(entry.path)
                for entry in entries
                if any(regex.search(entry.name) for regex in self.regexes)
                and (entry.is_dir() if self.want_dir else entry.is_file())
            )
        self.searched += 1
        n_found        = len(found)
        if not self.is_expected(n_found):
            self.unexpected.append((directory, n_found))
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
        header   = f"{patterns} : not the expected number of {kind} ({expected}) in {len(self.unexpected)} of {self.searched} searched {dirs}:"
        lines    = [f"    {n_found} found in {directory}" for directory, n_found in self.unexpected]
        return "\n".join([header, *lines])


# --- Path methods applied on every path, used by every Path method of PathList ------------------
#
#   Arguments:
#     ONE value (str, bytes, PathLike, int, bool, None, ...)  -> the same for all paths
#     an Iterable (list, tuple, PathList, generator, ...)    -> one value per item (same length)
#
#   The rule applies again inside each group: a group can get ONE value for all its paths,
#   or an Iterable with one value per path.

def _apply(pathlist: PathList,
           func    : Callable[..., Any],
           *args   : Any,
           **kwargs: Any,
           ) -> list[Any]:
    """func(path, *args, **kwargs) for every path, keeping the groups as nested lists."""
    n            = len(pathlist)
    split_args   = [_split(value, n) for value in args]
    split_kwargs = {key: _split(value, n) for key, value in kwargs.items()}
    results: list[Any] = []
    for i, item in enumerate(pathlist):
        item_args   = [arg_values[i] for arg_values in split_args]
        item_kwargs = {key: arg_values[i] for key, arg_values in split_kwargs.items()}
        if not isinstance(item, Path):  # a group: apply inside it
            results.append(_apply(item, func, *item_args, **item_kwargs))
            continue
        for value in [*item_args, *item_kwargs.values()]:
            if not _is_one_value(value):
                raise ValueError(f"expected ONE value for the path {item}, got an Iterable: {value!r}")
        results.append(func(item, *item_args, **item_kwargs))
    return results

def _apply_path(pathlist: P,
                func    : Callable[..., Any],
                *args   : Any,
                **kwargs: Any,
                ) -> P:
    """Same as _apply(), for a `func` that gives a Path (or a list of paths, which becomes a group)."""
    return type(pathlist)(_apply(pathlist, func, *args, **kwargs))

def _split(value: Any, n: int) -> list[Any]:
    """ONE value -> repeated n times ; Iterable -> its values, which must be n."""
    if _is_one_value(value):
        return [value] * n
    values = list(value)
    if len(values) != n:
        raise ValueError(f"expected ONE value, or {n} values (one per item), got {len(values)}: {values!r}")
    return values

def _is_one_value(value: Any) -> bool:
    """str / bytes / PathLike are iterable, but count as ONE value (never split into characters)."""
    return isinstance(value, (str, bytes, bytearray, os.PathLike)) or not isinstance(value, Iterable)


# --- .nii.gz is ONE extension: .suffix .stem .with_suffix() .with_stem() .add_to_stem() ------------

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
    """Like Path.with_suffix, but `.nii.gz` is ONE extension: `T1w.nii.gz` -> `T1w.json` (Path gives `T1w.nii.json`).
    A function, not a lambda in pathlist.py: it checks the suffix, and a lambda cannot raise."""
    if suffix and (not suffix.startswith(".") or suffix == "."):
        raise ValueError(f"invalid suffix {suffix!r}: must start with '.', like '.json'")
    return path.with_name(_stem(path) + suffix)


# --- symlink_tree(): copy a dir tree, with one symlink per file -------------------------------------

def _symlink_tree(source: Path, new_root: Path) -> None:
    """Re-creates the dirs of `source` in `new_root`, and puts in them one symlink per file, pointing to the original.
    Already there (a 2nd run): the dirs are reused, a link or file already at the place of a link is kept as is."""
    if not source.is_dir():
        raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(source))  # same message as gdir() on a file
    source_abs   = source  .resolve()
    new_root_abs = new_root.resolve()
    if new_root_abs.is_relative_to(source_abs):  # os.walk would walk the new dirs too, again and again
        raise ValueError(f"the destination {new_root} is inside the source {source}: give a destination outside it")

    new_root.mkdir(parents=True, exist_ok=True)
    for root, dir_names, file_names in os.walk(source_abs):  # followlinks=False: a symlinked dir is not walked
        source_dir = Path(root)
        new_dir    = new_root / source_dir.relative_to(source_abs)
        for dir_name in dir_names:
            if (source_dir / dir_name).is_symlink():  # a link to a dir: linked, like a file
                _link(target=source_dir / dir_name, link=new_dir / dir_name)
            else:
                (new_dir / dir_name).mkdir(exist_ok=True)
        for file_name in file_names:
            _link(target=source_dir / file_name, link=new_dir / file_name)

def _link(target: Path, link: Path) -> None:
    """link -> target (absolute), unless something is already at the place of `link` (it is kept as is)."""
    if link.is_symlink() or link.exists():  # is_symlink(): a broken link does not "exist", but is there
        return
    link.symlink_to(target)


# --- run(): a Linux command on the paths ------------------------------------------------------------

PATH_PLACEHOLDER = "{}"  # where the path goes in the command, like `find -exec`

def _command_args(command: str | list[str]) -> list[str]:
    """The command as a list of arguments: a str is split like bash does (quotes kept together), a list is used as is."""
    if isinstance(command, str):
        args = shlex.split(command)
    else:
        args = [str(arg) for arg in command]
    if not args:
        raise ValueError(f"run() needs a command, got {command!r}")
    return args

def _with_paths(args: list[str], paths: list[Path]) -> list[str]:
    """The command with the paths in it, each path as ONE argument:
      `{}` alone as an argument   ->  all the paths, one argument each        ls {} /tmp   ->  ls <p1> <p2> /tmp
      `{}` inside a word          ->  needs ONE path, else ValueError          cp {} {}.bak ->  cp <p1> <p1>.bak
      no `{}` at all              ->  all the paths, added at the end         ls -l        ->  ls -l <p1> <p2>"""
    path_strings    = [str(path) for path in paths]
    has_placeholder = any(PATH_PLACEHOLDER in arg for arg in args)
    if not has_placeholder:
        return [*args, *path_strings]

    path_args: list[str] = []
    for arg in args:
        if arg == PATH_PLACEHOLDER:
            path_args.extend(path_strings)
        elif PATH_PLACEHOLDER in arg:
            if len(path_strings) != 1:
                raise ValueError(f"{arg!r}: {PATH_PLACEHOLDER} inside a word needs ONE path, got {len(path_strings)}: "
                                 f"use each=True (one call per path)")
            path_args.append(arg.replace(PATH_PLACEHOLDER, path_strings[0]))
        else:
            path_args.append(arg)
    return path_args

def _run_args(path_args: list[str]) -> None:
    """Runs ONE command (its paths already in it, see _with_paths).
    Prints the command line first, then the output of the command, line by line, as it comes. A non-zero exit code is ignored.

    The output is read here and printed by Python (not written directly by the command): so it is shown wherever
    print() is shown, e.g. the VS Code debug console or Jupyter, which do not show what a command writes directly.
    Its errors (stderr) are printed with its normal output, in the order they come."""
    print(f"$ {shlex.join(path_args)}", flush=True)
    with subprocess.Popen(path_args,
                          stdout  = subprocess.PIPE,
                          stderr  = subprocess.STDOUT,   # errors with the normal output
                          text    = True,
                          errors  = "replace",           # bytes that are not text: shown as '?' instead of an error
                          bufsize = 1,                   # line by line
                          ) as process:
        assert process.stdout is not None  # for mypy: stdout=PIPE gives a stream
        for line in process.stdout:
            print(line, end="", flush=True)
    # the exit code is ignored: with each=True, the next paths are still done


# --- flatten() tree() structure() count -----------------------------------------------------------

def _flatten(pathlist: PathList) -> list[Path]:
    """All the paths of `pathlist`, nested groups removed (like numpy's flatten): flatten() gives them as a PathList, count is their number."""
    flat_paths: list[Path] = []
    for item in pathlist:
        if isinstance(item, Path):
            flat_paths.append(item)
        else:  # a group
            flat_paths.extend(_flatten(item))
    return flat_paths

def _check_max_items(max_items: int | None) -> None:
    """tree() / structure() / print(): max_items is None (show all), or an int >= 0."""
    if max_items is not None and (not isinstance(max_items, int) or isinstance(max_items, bool)):
        raise TypeError(f"max_items must be an int or None, not {type(max_items).__name__}")
    if max_items is not None and max_items < 0:
        raise ValueError(f"max_items must be >= 0, got {max_items}")

def _root(flat_paths: list[Path]) -> Path | None:
    """The common parent dir of `flat_paths` (at least one), or None when relative and absolute paths are mixed.
    When the common path is one of the paths (e.g. only ONE path), its parent: a path is never its own root."""
    n_absolute = sum(path.is_absolute() for path in flat_paths)
    if 0 < n_absolute < len(flat_paths):
        return None
    root = Path(os.path.commonpath(flat_paths))  # relative paths without a common dir: "" -> Path(".")
    if root in flat_paths:
        root = root.parent
    return root

def _times(path: Path, times: Counter[Path]) -> str:
    """'  (x2)' when `path` is in the PathList several times ; '' when it is there once."""
    return f"  (x{times[path]})" if times[path] > 1 else ""

def _plural(n: int, word: str, plural: str | None = None) -> str:
    """_plural(1, "path") -> '1 path' ; _plural(3, "path") -> '3 paths' ;
    an irregular plural: _plural(3, "directory", "directories") -> '3 directories'."""
    if n == 1:
        return f"{n} {word}"
    return f"{n} {plural or word + 's'}"


# tree(): the folder view, groups removed, like the `tree` command

Tree: TypeAlias = dict[str, "Tree"]  # {name: {child name: {...}}}

def _tree(flat_paths: list[Path], max_items: int | None) -> str:
    """`tree`-like view of `flat_paths` (all the paths, groups removed), from their common parent directory,
    ending with the summary line of the `tree` command: 'N directories, M files'.
    Relative and absolute paths have no common dir: one tree for each kind, absolute first, and ONE summary for both."""
    absolute = [path for path in flat_paths if     path.is_absolute()]
    relative = [path for path in flat_paths if not path.is_absolute()]
    trees    = [_one_tree(paths, max_items) for paths in (absolute, relative) if paths]
    n_dirs   = sum(tree_n_dirs  for _, tree_n_dirs, _  in trees)
    n_files  = sum(tree_n_files for _, _, tree_n_files in trees)
    summary  = f"{_plural(n_dirs, 'directory', 'directories')}, {_plural(n_files, 'file')}"
    return "\n\n".join([text for text, _, _ in trees] + [summary])

def _one_tree(flat_paths: list[Path], max_items: int | None) -> tuple[str, int, int]:
    """One tree: all the paths are absolute, or all are relative (so they have a common root).
    Gives (the drawing, number of directories, number of files), the root not counted, like the `tree` command.
    A path given several times is drawn once, with '(x2)'. More than `max_items` entries in a dir: '... N more'."""
    root  = _root(flat_paths)
    assert root is not None  # all absolute or all relative: there is a common root
    times = Counter(flat_paths)

    nodes: Tree = {}
    for path in flat_paths:
        node = nodes
        for part in path.relative_to(root).parts:
            node = node.setdefault(part, {})

    lines = [str(root)]

    def walk(node: Tree, directory: Path, prefix: str) -> None:
        entries = list(node.items())
        shown   = entries if max_items is None else entries[:max_items]
        hidden  = len(entries) - len(shown)
        for i, (name, child) in enumerate(shown):
            last = i == len(shown) - 1 and not hidden
            lines.append(prefix + ("└── " if last else "├── ") + name + _times(directory / name, times))
            walk(child, directory / name, prefix + ("    " if last else "│   "))
        if hidden:
            lines.append(prefix + f"└── ... {hidden} more")

    walk(nodes, root, "")
    n_dirs, n_files = _count_entries(nodes, root)
    return "\n".join(lines), n_dirs, n_files

def _count_entries(node: Tree, directory: Path) -> tuple[int, int]:
    """(number of directories, number of files) below `directory`, the hidden entries (max_items) counted too.
    An entry with children is a directory ; a leaf (a path of the PathList) is a directory if it is one on disk
    (e.g. the results of gdir()), otherwise a file (a path that does not exist counts as a file)."""
    n_dirs  = 0
    n_files = 0
    for name, child in node.items():
        path = directory / name
        if child or path.is_dir():
            n_dirs  += 1
        else:
            n_files += 1
        child_n_dirs, child_n_files = _count_entries(child, path)
        n_dirs  += child_n_dirs
        n_files += child_n_files
    return n_dirs, n_files


# structure(): the PathList as it is built, with the groups and the index of each path

def _structure(pathlist: PathList, max_items: int | None) -> str:
    """One line per path, with its index ([i][j]: pl[i][j]) and its path relative to the common root.
    An empty group gets one line ; a path given several times is marked '(x2)' ; more than `max_items`
    items in a group: '[i][k:]  ... N more' (the slice of the hidden items)."""
    if len(pathlist) == 0:
        return f"{type(pathlist).__name__}: empty"

    flat_paths = _flatten(pathlist)
    root       = _root(flat_paths) if flat_paths else None
    times      = Counter(flat_paths)
    lines      = [f"{type(pathlist).__name__}: {_structure_counts(pathlist, flat_paths)}"]
    if root is not None:
        lines.append(f"root: {root}")

    rows: list[tuple[str, str]] = []  # (index, text)

    def walk(group: PathList, index_prefix: str) -> None:
        items  = list(group)
        shown  = items if max_items is None else items[:max_items]
        hidden = len(items) - len(shown)
        for i, item in enumerate(shown):
            index = f"{index_prefix}[{i}]"
            if isinstance(item, Path):
                text = str(item) if root is None else str(item.relative_to(root))
                rows.append((index, text + _times(item, times)))
            elif len(item) == 0:
                rows.append((index, "(empty group)"))
            else:
                walk(item, index)
        if hidden:
            rows.append((f"{index_prefix}[{len(shown)}:]", f"... {hidden} more"))

    walk(pathlist, "")
    width  = max(len(index) for index, _ in rows)
    lines += [f"{index:<{width}}  {text}" for index, text in rows]
    return "\n".join(lines)

def _structure_counts(pathlist: PathList, flat_paths: list[Path]) -> str:
    """'12 paths' (no group) ; '2 groups, 12 paths' (only groups) ; '3 items (2 groups), 12 paths' (paths and groups side by side)."""
    n_groups = sum(not isinstance(item, Path) for item in pathlist)
    paths    = _plural(len(flat_paths), "path")
    if n_groups == 0:
        return paths
    if n_groups == len(pathlist):
        return f"{_plural(n_groups, 'group')}, {paths}"
    return f"{_plural(len(pathlist), 'item')} ({_plural(n_groups, 'group')}), {paths}"


# --- repr -----------------------------------------------------------------------------------------

def _as_strings(pathlist: PathList) -> list[Any]:
    """Nested list of str, for __repr__."""
    return [str(item) if isinstance(item, Path) else _as_strings(item) for item in pathlist]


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
