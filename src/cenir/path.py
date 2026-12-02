from __future__ import annotations

import os
import re
from collections.abc import Iterable, Iterator, MutableSequence
from pathlib import Path
from typing import Any, Self, TypeAlias, Union, overload

PathInput: TypeAlias = Union[str, os.PathLike[str], "PathList", Iterable[Any]]
Item     : TypeAlias = Union[Path, "PathList"]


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
        leaves = list(self.flat())
        if not leaves:
            return f"{type(self).__name__}([])"
        root = Path(os.path.commonpath(leaves))
        if root in leaves:
            root = root.parent

        nodes: dict[str, dict] = {}
        for leaf in leaves:
            node = nodes
            for part in leaf.relative_to(root).parts:
                node = node.setdefault(part, {})

        lines = [str(root)]

        def walk(node: dict[str, dict], prefix: str) -> None:
            for i, (name, child) in enumerate(node.items()):
                last = i == len(node) - 1
                lines.append(prefix + ("└── " if last else "├── ") + name)
                walk(child, prefix + ("    " if last else "│   "))

        walk(nodes, "")
        return "\n".join(lines)

    def print(self) -> None:
        print(self.tree())
