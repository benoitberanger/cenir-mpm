from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Iterator, MutableSequence
from pathlib import Path
from typing import Any, Self, TypeAlias, TypeVar, Union, overload

T = TypeVar("T")

PathInput: TypeAlias = Union[str, os.PathLike[str], "PathList", Iterable[Any]]  # one path, or several (nested = groups)
Item     : TypeAlias = Union[Path, "PathList"]                                  # an item of a PathList: a path, or a group
Tree     : TypeAlias = dict[str, "Tree"]                                        # used by tree(): {name: {child name: {...}}}

# Argument of a Path method applied on every path: ONE value for all paths, or an Iterable with one value per item.
# Typed for 2 levels (per item, then per path inside a group). Deeper groups work, but are not checked.
OneOrEach: TypeAlias = Union[T, Iterable[Union[T, Iterable[T]]]]


def _to_item(item: Any) -> Item:
    """str / PathLike -> Path ; PathList stays ; other iterable -> nested PathList."""
    if isinstance(item, (Path, PathList))  : return item
    if isinstance(item, (str, os.PathLike)): return Path(item)
    if isinstance(item, Iterable)          : return PathList(item)
    raise TypeError(f"PathList items must be str, PathLike or iterable of them, not {type(item).__name__}")


def _to_items(items: Any) -> list[Item]:
    """A single str / PathLike counts as ONE path (never iterated character by character)."""
    if isinstance(items, (str, os.PathLike)):
        return [_to_item(items)]
    return [_to_item(item) for item in items]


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


# Path methods giving several paths: they give a sorted list, which becomes one group per path.
def _glob   (path: Path, pattern: str) -> list[Path]: return sorted(path.glob   (pattern))
def _rglob  (path: Path, pattern: str) -> list[Path]: return sorted(path.rglob  (pattern))
def _iterdir(path: Path              ) -> list[Path]: return sorted(path.iterdir(       ))
def _parents(path: Path              ) -> list[Path]: return list  (path.parents        )  # closest first, like Path


# --- Arguments of the Path methods applied on every path -------------------------------------------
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


def _scan(directory: Path, regex: re.Pattern[str], want_dir: bool) -> list[Path]:
    """Entries of `directory` whose name matches `regex` (re.search), sorted by name."""
    with os.scandir(directory) as entries:
        found = sorted(
            Path(entry.path)
            for entry in entries
            if regex.search(entry.name) and (entry.is_dir() if want_dir else entry.is_file())
        )
    if not found:
        kind = "directory" if want_dir else "file"
        raise FileNotFoundError(f"no {kind} matching {regex.pattern!r} in {directory}")
    return found


class PathList(MutableSequence[Item]):
    """Class behaving like a list[Path] with .gdir() .gfile() methods called on all its elements.

    Items are pathlib.Path, or nested PathList (groups, e.g. one group of files per directory).
    str / PathLike inputs are converted on the way in, and on comparisons (`in`, .index(), ==).

    Every Path method / attribute also exists here, applied on every path, keeping the groups:
      - giving a Path      -> PathList                           pl.with_suffix(".json"), pl / "anat", pl.parent
      - giving a value     -> list (nested lists for groups)     pl.exists(), pl.name, pl.stem
      - giving many paths  -> PathList, one group per path       pl.glob("*.nii"), pl.iterdir()
      - doing an action    -> None, done on every path           pl.mkdir(parents=True), pl.touch()

    Arguments: ONE value -> the same for all paths ; an Iterable -> one value per item.
      pl.with_suffix(".json") ; pl.with_suffix([".json", ".txt"]) ; links.symlink_to(targets)

    `.nii.gz` is ONE extension for .suffix .stem .with_suffix() .with_stem() (pathlib only sees `.gz`).
    """

    __slots__ = ("_data",)

    def __init__(self, paths: PathInput = ()) -> None:
        self._data: list[Item] = _to_items(paths)

    # --- MutableSequence abstract methods -------------------------------------------------------

    @overload
    def __getitem__(self, index: int  ) -> Item: ...
    @overload
    def __getitem__(self, index: slice) -> Self: ...
    def __getitem__(self, index: int | slice) -> Item | Self:
        if isinstance(index, slice):
            return type(self)(self._data[index])
        return self._data[index]

    def __setitem__(self, index: int | slice, value: Any) -> None:
        if isinstance(index, slice):
            self._data[index] = _to_items(value)
        else:
            self._data[index] = _to_item (value)

    def __delitem__(self, index: int | slice) -> None:
        del self._data[index]

    def __len__(self) -> int:
        return len(self._data)

    def insert(self, index: int, value: Any) -> None:
        self._data.insert(index, _to_item(value))

    # --- Overrides: speed, and str -> Path conversion for lookups -------------------------------

    def __iter__(self) -> Iterator[Item]:
        return iter(self._data)

    def __contains__(self, value: object) -> bool:
        try:
            return _to_item(value) in self._data
        except TypeError:
            return False

    def index(self, value: Any, start: int = 0, stop: int | None = None) -> int:
        stop = len(self._data) if stop is None else stop
        return self._data.index(_to_item(value), start, stop)

    @property
    def count(self) -> int:  # type: ignore[override]
        """Total number of paths, nested groups included (len() counts only the top level).
        NB: replaces list.count(value)."""
        return len(self.flat())

    def extend(self, values: PathInput) -> None:
        self._data.extend(_to_items(values))

    def copy(self) -> Self:
        return type(self)(self._data)

    def __add__ (self, other: PathInput) -> Self: return type(self)(self._data       + _to_items(other))
    def __radd__(self, other: PathInput) -> Self: return type(self)(_to_items(other) + self._data      )

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PathList):
            return self._data == other._data
        if isinstance(other, (list, tuple)):
            try:
                return self._data == _to_items(other)
            except TypeError:
                return False
        return NotImplemented

    __hash__ = None  # type: ignore[assignment]  # mutable, like list

    def _plain(self) -> list[Any]:
        return [item._plain() if isinstance(item, PathList) else str(item) for item in self._data]

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._plain()!r})"

    # --- Search ---------------------------------------------------------------------------------

    def gdir(self, pattern: str | re.Pattern[str]) -> Self:
        """Subdirectories whose name matches `pattern` (re.search).
        Keeps the shape: a flat list of dirs gives a flat list of matching subdirs."""
        return self._search(re.compile(pattern), want_dir=True, group=False)

    def gfile(self, pattern: str | re.Pattern[str]) -> Self:
        """Files whose name matches `pattern` (re.search).
        Adds one level: one group (PathList) of files per directory."""
        return self._search(re.compile(pattern), want_dir=False, group=True)

    def _search(self, regex: re.Pattern[str], want_dir: bool, group: bool) -> Self:
        out: list[Item] = []
        for item in self._data:
            if isinstance(item, PathList):
                out.append(item._search(regex, want_dir, group))
            elif group:
                out.append(type(self)(_scan(item, regex, want_dir)))
            else:
                out.extend(_scan(item, regex, want_dir))
        return type(self)(out)

    # --- Path methods and attributes, applied on every path ----------------------------------------
    #
    #   What the Path method gives   ->  what the PathList method gives (always with the same groups)
    #     a Path                     ->  a PathList                          _apply_path()
    #     a value (bool, str, ...)   ->  a list of values                    _apply()
    #     several paths              ->  a PathList with one group per path  _apply_path() with _glob, _parents, ...
    #     nothing (an action)        ->  None, the action is done on every path
    #
    #   `.nii.gz` is ONE extension for .suffix .stem .with_suffix() .with_stem().
    #   Arguments : ONE value -> the same for all paths ; an Iterable -> one value per item (see _split).
    #   Not here, on purpose: cwd() home() (no path needed), open() (one file at a time),
    #                         link_to() lchmod() (deprecated).
    #
    #   Typing: values are typed as a flat list, e.g. list[bool], for readability in the IDE.
    #           On groups, the real value is nested: [[True, True], [True]].

    def _apply(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> list[Any]:
        """func(path, *args, **kwargs) for every path, keeping the groups as nested lists."""
        n            = len(self._data)
        split_args   = [_split(value, n) for value in args]
        split_kwargs = {key: _split(value, n) for key, value in kwargs.items()}
        out: list[Any] = []
        for i, item in enumerate(self._data):
            item_args   = [values[i] for values in split_args]
            item_kwargs = {key: values[i] for key, values in split_kwargs.items()}
            if isinstance(item, PathList):
                out.append(item._apply(func, *item_args, **item_kwargs))
                continue
            for value in [*item_args, *item_kwargs.values()]:
                if not _is_one_value(value):
                    raise ValueError(f"expected ONE value for the path {item}, got an Iterable: {value!r}")
            out.append(func(item, *item_args, **item_kwargs))
        return out

    def _apply_path(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Self:
        """Same as _apply(), for a `func` that gives a Path (or a list of paths, which becomes a group)."""
        return type(self)(self._apply(func, *args, **kwargs))

    # Operator `/`, like Path:  pl / "anat"  ->  every path / "anat"  ;  "/data" / pl  ->  "/data" / every path
    def __truediv__ (self, other: OneOrEach[str | os.PathLike[str]]) -> Self: return self._apply_path(lambda path, other: path        / other, other)
    def __rtruediv__(self, other: OneOrEach[str | os.PathLike[str]]) -> Self: return self._apply_path(lambda path, other: Path(other) / path , other)

    # Attributes giving a value -> list
    @property
    def name    (self) -> list[str            ]: return self._apply(lambda path: path.name    )
    @property
    def suffix  (self) -> list[str            ]: return self._apply(_suffix                   )  # `.nii.gz` is ONE extension
    @property
    def suffixes(self) -> list[list[str]      ]: return self._apply(lambda path: path.suffixes)
    @property
    def stem    (self) -> list[str            ]: return self._apply(_stem                     )  # `.nii.gz` is ONE extension
    @property
    def parts   (self) -> list[tuple[str, ...]]: return self._apply(lambda path: path.parts   )
    @property
    def drive   (self) -> list[str            ]: return self._apply(lambda path: path.drive   )
    @property
    def root    (self) -> list[str            ]: return self._apply(lambda path: path.root    )
    @property
    def anchor  (self) -> list[str            ]: return self._apply(lambda path: path.anchor  )

    # Attributes giving path(s) -> PathList
    @property
    def parent (self) -> Self: return self._apply_path(lambda path: path.parent)  # one per path: repeated for files of the same dir
    @property
    def parents(self) -> Self: return self._apply_path(_parents                )  # one group per path

    # Methods giving a Path -> PathList
    def with_name  (self, name  : OneOrEach[str ]        ) -> Self: return self._apply_path(Path.with_name  , name  )
    def with_stem  (self, stem  : OneOrEach[str ]        ) -> Self: return self._apply_path(_with_stem      , stem  )  # `.nii.gz` is ONE extension
    def with_suffix(self, suffix: OneOrEach[str ]        ) -> Self: return self._apply_path(_with_suffix    , suffix)  # `.nii.gz` is ONE extension, '' removes it
    def joinpath   (self, *args : PathInput              ) -> Self: return self._apply_path(Path.joinpath   , *args )
    def relative_to(self, *other: PathInput              ) -> Self: return self._apply_path(Path.relative_to, *other)
    def resolve    (self, strict: OneOrEach[bool] = False) -> Self: return self._apply_path(Path.resolve    , strict)
    def absolute   (self                                 ) -> Self: return self._apply_path(Path.absolute           )
    def expanduser (self                                 ) -> Self: return self._apply_path(Path.expanduser         )
    def readlink   (self                                 ) -> Self: return self._apply_path(Path.readlink           )

    # Methods giving several paths -> PathList, one group per path (sorted)
    def glob   (self, pattern: OneOrEach[str]) -> Self: return self._apply_path(_glob   , pattern)
    def rglob  (self, pattern: OneOrEach[str]) -> Self: return self._apply_path(_rglob  , pattern)
    def iterdir(self                         ) -> Self: return self._apply_path(_iterdir         )

    # Methods giving a value -> list
    def exists         (self                              ) -> list[bool          ]: return self._apply(Path.exists                       )
    def is_file        (self                              ) -> list[bool          ]: return self._apply(Path.is_file                      )
    def is_dir         (self                              ) -> list[bool          ]: return self._apply(Path.is_dir                       )
    def is_symlink     (self                              ) -> list[bool          ]: return self._apply(Path.is_symlink                   )
    def is_mount       (self                              ) -> list[bool          ]: return self._apply(Path.is_mount                     )
    def is_socket      (self                              ) -> list[bool          ]: return self._apply(Path.is_socket                    )
    def is_fifo        (self                              ) -> list[bool          ]: return self._apply(Path.is_fifo                      )
    def is_block_device(self                              ) -> list[bool          ]: return self._apply(Path.is_block_device              )
    def is_char_device (self                              ) -> list[bool          ]: return self._apply(Path.is_char_device               )
    def is_absolute    (self                              ) -> list[bool          ]: return self._apply(Path.is_absolute                  )
    def is_reserved    (self                              ) -> list[bool          ]: return self._apply(Path.is_reserved                  )
    def is_relative_to (self, *other      : PathInput     ) -> list[bool          ]: return self._apply(Path.is_relative_to , *other      )
    def match          (self, path_pattern: OneOrEach[str]) -> list[bool          ]: return self._apply(Path.match          , path_pattern)
    def samefile       (self, other_path  : PathInput     ) -> list[bool          ]: return self._apply(Path.samefile       , other_path  )
    def as_posix       (self                              ) -> list[str           ]: return self._apply(Path.as_posix                     )
    def as_uri         (self                              ) -> list[str           ]: return self._apply(Path.as_uri                       )
    def owner          (self                              ) -> list[str           ]: return self._apply(Path.owner                        )
    def group          (self                              ) -> list[str           ]: return self._apply(Path.group                        )
    def lstat          (self                              ) -> list[os.stat_result]: return self._apply(Path.lstat                        )
    def read_bytes     (self                              ) -> list[bytes         ]: return self._apply(Path.read_bytes                   )

    def stat     (self, *, follow_symlinks: OneOrEach[bool] = True                                  ) -> list[os.stat_result]: return self._apply(Path.stat     , follow_symlinks=follow_symlinks)
    def read_text(self, encoding: OneOrEach[str | None] = None, errors: OneOrEach[str | None] = None) -> list[str           ]: return self._apply(Path.read_text, encoding, errors               )

    # Actions -> done on every path, give None
    def mkdir      (self, mode  : OneOrEach[int] = 0o777, parents: OneOrEach[bool] = False, exist_ok: OneOrEach[bool] = False) -> None: self._apply(Path.mkdir      , mode  , parents, exist_ok)
    def touch      (self, mode  : OneOrEach[int] = 0o666, exist_ok: OneOrEach[bool] = True                                   ) -> None: self._apply(Path.touch      , mode  , exist_ok         )
    def unlink     (self, missing_ok: OneOrEach[bool] = False                                                                ) -> None: self._apply(Path.unlink     , missing_ok               )
    def rmdir      (self                                                                                                     ) -> None: self._apply(Path.rmdir                                 )
    def write_bytes(self, data  : OneOrEach[bytes]                                                                           ) -> None: self._apply(Path.write_bytes, data                     )
    def symlink_to (self, target: PathInput, target_is_directory: OneOrEach[bool] = False                                    ) -> None: self._apply(Path.symlink_to , target, target_is_directory)
    def hardlink_to(self, target: PathInput                                                                                  ) -> None: self._apply(Path.hardlink_to, target                   )

    def chmod(self, mode: OneOrEach[int], *, follow_symlinks: OneOrEach[bool] = True) -> None:
        self._apply(Path.chmod, mode, follow_symlinks=follow_symlinks)

    def write_text(self, data    : OneOrEach[str       ],
                         encoding: OneOrEach[str | None] = None,
                         errors  : OneOrEach[str | None] = None,
                         newline : OneOrEach[str | None] = None) -> None:
        self._apply(Path.write_text, data, encoding, errors, newline)

    # Actions giving the new paths -> PathList
    def rename (self, target: PathInput) -> Self: return self._apply_path(Path.rename , target)
    def replace(self, target: PathInput) -> Self: return self._apply_path(Path.replace, target)

    # --- Display --------------------------------------------------------------------------------

    def flat(self) -> Self:
        """All paths, nested groups removed."""
        out: list[Item] = []
        for item in self._data:
            if isinstance(item, PathList):
                out.extend(item.flat())
            else:
                out.append(item)
        return type(self)(out)

    def tree(self) -> str:
        """`tree`-like view of all paths, from their common parent directory."""
        leaves = [leaf for leaf in self.flat() if isinstance(leaf, Path)]  # flat() gives only Path: isinstance is for the type checker
        if not leaves:
            return f"{type(self).__name__}([])"
        root = Path(os.path.commonpath(leaves))
        if root in leaves:
            root = root.parent

        nodes: Tree = {}
        for leaf in leaves:
            node = nodes
            for part in leaf.relative_to(root).parts:
                node = node.setdefault(part, {})

        lines = [str(root)]

        def walk(node: Tree, prefix: str) -> None:
            for i, (name, child) in enumerate(node.items()):
                last = i == len(node) - 1
                lines.append(prefix + ("└── " if last else "├── ") + name)
                walk(child, prefix + ("    " if last else "│   "))

        walk(nodes, "")
        return "\n".join(lines)

    def print(self) -> None:
        print(self.tree())
