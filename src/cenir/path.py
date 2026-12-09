r"""PathList: a list of paths, with every pathlib.Path method applied on all of them, and regex search (gdir, gfile).

Typical use:
    sub1     = PathList("/data/sub1")
    pdw_file = sub1.gfile(r"_MPM_PDw$", r"\.nii$", n=6)    # one group of 6 nifti files (1 per echo) per PDw dir
    pdw_file.with_suffix(".json").exists()                 # Path methods work on every path

The file reads top-down:
  - the end-user part first: the types shown in the signatures, SearchWarning, PathList
  - the internals at the bottom: helpers used by PathList (names starting with `_`)
"""

from __future__ import annotations

import inspect
import os
import re
import warnings
from collections.abc import Callable, Iterable, Iterator, MutableSequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Self, TypeAlias, TypeVar, Union, get_args, overload

__all__ = ["PathList", "Item", "SearchWarning"]  # public API ; the rest is internal


###############################################################################
# End-user part: types shown in the signatures
###############################################################################

T = TypeVar("T")  # placeholder for "any type", used by OneOrEach below

PathInput: TypeAlias = Union[str, os.PathLike[str], "PathList", Iterable[Any]]  # one path, or several (nested = groups)
Item     : TypeAlias = Union[Path, "PathList"]                                  # an item of a PathList: a path, or a group
Regex    : TypeAlias = Union[str, re.Pattern[str]]                              # a regex, as str or compiled
Pattern  : TypeAlias = Union[Regex, Iterable[Regex]]                            # a regex, or several: matched with OR

# gdir() / gfile(): what to do when a search does not find the expected number of matches. Any case: "Error" works too.
OnUnexpected: TypeAlias = Literal["warn", "error", "ignore"]

# Argument of a Path method applied on every path: ONE value for all paths, or an Iterable with one value per item.
# Typed for 2 levels (per item, then per path inside a group). Deeper groups work, but are not checked.
OneOrEach: TypeAlias = Union[T, Iterable[Union[T, Iterable[T]]]]


###############################################################################
# End-user part: PathList
###############################################################################

class PathList(MutableSequence[Item]):
    r"""A list of paths that you can use like ONE path: the pathlib.Path methods work on all of them at once.

    New to pathlib?
      A Path is the location of a file or a folder. It knows the parts of its name:
        >>> from pathlib import Path
        >>> path = Path("/data/sub1/T1w.nii")
        >>> path.name, path.stem, path.suffix
        ('T1w.nii', 'T1w', '.nii')
        >>> path.parent
        PosixPath('/data/sub1')

        For more information, check https://docs.python.org/3.11/library/pathlib.html

      A PathList does the same, on MANY paths at once.

      The parts of a path, in a PathList (`.nii.gz` is ONE extension; pathlib alone gives stem 'T1w.nii', suffix '.gz'):

                                +-------------------- path.stem   'T1w'
                                |         +---------- path.suffix '.nii.gz'
                              --+-- ------+------
        / d a t a / s u b 1 / T 1 w . n i i . g z
        ---------+---------   ---------+---------
                 |                     +------------- path.name   'T1w.nii.gz'
                 +----------------------------------- path.parent '/data/sub1'

    1. Create a PathList: from a str, a Path, or a list of them
        >>> pl = PathList(["/data/sub1/T1w.nii", "/data/sub2/T1w.nii"])
        >>> pl
        PathList(['/data/sub1/T1w.nii', '/data/sub2/T1w.nii'])
        >>> len(pl)
        2
        >>> pl[0]                                   # each item is a normal Path
        PosixPath('/data/sub1/T1w.nii')
        >>> PathList("/data/sub1")                  # a single str is ONE path (never split into letters)
        PathList(['/data/sub1'])
        >>> for path in pl:                         # a loop gives each Path, one by one
        ...     print(path.name)
        T1w.nii
        T1w.nii

    2. Use it like a Path: the method runs on every path
        >>> pl.name                                 # a value for each path -> a list
        ['T1w.nii', 'T1w.nii']
        >>> pl.exists()                             # these paths are only an example: they do not exist
        [False, False]
        >>> pl.parent                               # a Path for each path -> a PathList
        PathList(['/data/sub1', '/data/sub2'])
        >>> pl.with_suffix(".json")                 # e.g. the JSON sidecar of each image
        PathList(['/data/sub1/T1w.json', '/data/sub2/T1w.json'])
        >>> pl.parent / "anat"                      # `/` joins, like with a Path
        PathList(['/data/sub1/anat', '/data/sub2/anat'])
        >>> "/data" / PathList(["sub1", "sub2"])    # also with the str on the left
        PathList(['/data/sub1', '/data/sub2'])
        >>> PathList("/data/T1w.nii").name          # even with ONE path, the result is a list
        ['T1w.nii']
        >>> pl[0].name                              # for ONE value, take ONE Path first
        'T1w.nii'

      Actions (mkdir, touch, write_text, unlink, ...) are done on every path and give None:
        pl.parent.mkdir(parents=True, exist_ok=True)
      rename() and replace() return the new paths (a PathList)

    3. `.nii.gz` counts as ONE extension (pathlib only sees `.gz`), for .suffix .stem .with_suffix() .with_stem()
        >>> PathList("/data/T1w.nii.gz").stem       # pathlib gives 'T1w.nii'
        ['T1w']
        >>> PathList("/data/T1w.nii.gz").with_suffix(".json")
        PathList(['/data/T1w.json'])
        >>> PathList("/data/T1w.nii.gz").with_suffix("")   # "" removes the extension
        PathList(['/data/T1w'])

    4. Arguments: ONE value for all paths, or a list with one value per path (same order)
        >>> pl.with_stem("mask")                    # the same for all
        PathList(['/data/sub1/mask.nii', '/data/sub2/mask.nii'])
        >>> pl.with_stem(["mask_a", "mask_b"])      # one each
        PathList(['/data/sub1/mask_a.nii', '/data/sub2/mask_b.nii'])
        >>> pl.with_stem(["a", "b", "c"])           # not one value per path -> ValueError
        Traceback (most recent call last):
        ...
        ValueError: expected ONE value, or 2 values (one per item), got 3: ['a', 'b', 'c']

    5. Groups: a PathList can contain PathLists, e.g. one group of files per folder
        >>> echo = PathList([["/data/sub1/e1.nii", "/data/sub1/e2.nii"], ["/data/sub2/e1.nii"]])
        >>> len(echo)                               # len() counts the groups
        2
        >>> echo.count                              # .count counts all the paths
        3
        >>> echo.name                               # results keep the groups: a list of lists
        [['e1.nii', 'e2.nii'], ['e1.nii']]
        >>> echo.flat()                             # flat() removes the groups
        PathList(['/data/sub1/e1.nii', '/data/sub1/e2.nii', '/data/sub2/e1.nii'])
        >>> echo[0]                                 # an item is a group: a PathList
        PathList(['/data/sub1/e1.nii', '/data/sub1/e2.nii'])
        >>> echo.with_stem(["a", "b"])              # one value per group: the same for all its paths
        PathList([['/data/sub1/a.nii', '/data/sub1/a.nii'], ['/data/sub2/b.nii']])
        >>> echo.with_stem([["a", "b"], "c"])       # a list inside: one value per path of that group
        PathList([['/data/sub1/a.nii', '/data/sub1/b.nii'], ['/data/sub2/c.nii']])
        >>> echo.parent                             # one parent per FILE: repeated inside a group (see 8. for one per group)
        PathList([['/data/sub1', '/data/sub1'], ['/data/sub2']])
        >>> for path in echo.flat():                # with groups, a loop gives each GROUP: flat() gives each Path
        ...     print(path.name)
        e1.nii
        e2.nii
        e1.nii
        >>> echo.print()                            # draws all paths, like the `tree` command (tree() gives the str)
        /data
        ├── sub1
        │   ├── e1.nii
        │   └── e2.nii
        └── sub2
            └── e1.nii

      print(echo) shows the PathList as a list ; echo.print() draws the tree.

    6. Search folders with gdir(), and files with gfile(), by regex (see gdir() for a regex reminder)
      With this sub1 folder (each .nii has its .json sidecar, but S13_MPM_PDw_e6_ph.json is missing):
          data/sub1
          ├── S02_T1w
          │   └── S02_T1w.nii.gz, S02_T1w.json
          ├── S04_BOLD_run1_AP
          │   └── S04_BOLD_run1_AP.nii, S04_BOLD_run1_AP.json
          ├── S07_BOLD_run2_AP
          │   └── S07_BOLD_run2_AP.nii.gz, S07_BOLD_run2_AP.json
          ├── S10_MPM_PDw_ND
          │   └── S10_MPM_PDw_ND_e1.nii   ...   S10_MPM_PDw_ND_e6.nii    (and .json)
          ├── S12_MPM_PDw
          │   └── S12_MPM_PDw_e1.nii      ...   S12_MPM_PDw_e6.nii       (and .json: 1 per echo)
          ├── S13_MPM_PDw
          │   └── S13_MPM_PDw_e1_ph.nii   ...   S13_MPM_PDw_e6_ph.nii    (and .json, but not e6_ph.json)
          └── ...                                                        (other series)

        >>> sub1     = PathList("data/sub1")        # a relative path: from the current dir
        >>> pdw_dir  = sub1.gdir(r"_MPM_PDw$")      # `$`: the name ENDS with _MPM_PDw, so S10_MPM_PDw_ND is not found
        >>> pdw_dir
        PathList(['data/sub1/S12_MPM_PDw', 'data/sub1/S13_MPM_PDw'])

        >>> pdw_file = pdw_dir.gfile(r"\.nii$", n=6)    # one group of files per dir ; n=6 checks there are 6 in each
        >>> len(pdw_file), pdw_file.count               # 2 groups, 12 files
        (2, 12)
        >>> pdw_file.print()
        data/sub1
        ├── S12_MPM_PDw
        │   ├── S12_MPM_PDw_e1.nii
        │   ├── S12_MPM_PDw_e2.nii
        │   ├── S12_MPM_PDw_e3.nii
        │   ├── S12_MPM_PDw_e4.nii
        │   ├── S12_MPM_PDw_e5.nii
        │   └── S12_MPM_PDw_e6.nii
        └── S13_MPM_PDw
            ├── S13_MPM_PDw_e1_ph.nii
            ├── S13_MPM_PDw_e2_ph.nii
            ├── S13_MPM_PDw_e3_ph.nii
            ├── S13_MPM_PDw_e4_ph.nii
            ├── S13_MPM_PDw_e5_ph.nii
            └── S13_MPM_PDw_e6_ph.nii

        >>> pdw_file.with_suffix(".json").exists()      # has each file its .json sidecar? in the same 2 groups
        [[True, True, True, True, True, True], [True, True, True, True, True, False]]

        >>> sub1.gfile(r"_MPM_PDw$", r"\.nii$", n=6) == pdw_file    # the same in ONE call: dir pattern(s) first, file pattern last
        True

        >>> pdw_file.gdir("x")                          # gfile() gives files: no search inside them
        Traceback (most recent call last):
        ...
        NotADirectoryError: [Errno 20] Not a directory: 'data/sub1/S12_MPM_PDw/S12_MPM_PDw_e1.nii'

      When a search does not find what you expect, you get a SearchWarning, and the script goes on:
        sub1.gdir(r"_BOLD_run\d_AP$").gdir(r"^mni$")
            SearchWarning: '^mni$' : not the expected number of directories (at least 1) in 2 of 2 searched dirs:
                0 found in data/sub1/S04_BOLD_run1_AP
                0 found in data/sub1/S07_BOLD_run2_AP
      See help(SearchWarning) to turn it into an error, or to silence it.

    7. Order
        >>> subjects = PathList(["/data/sub2", "/data/sub1"])
        >>> subjects.sort()                         # sorts in place, like list.sort(): gives nothing (None)
        >>> subjects
        PathList(['/data/sub1', '/data/sub2'])

    8. Recipes
      Keep only some paths: a method gives a list of True/False, zip() pairs it with the paths
        >>> nii     = PathList(["/data/sub1/T1w.nii", "/data/sub2/T1w.nii"])
        >>> missing = PathList(path for path, ok in zip(nii, nii.with_suffix(".json").exists()) if not ok)
        >>> missing                                 # no file exists here: all are missing
        PathList(['/data/sub1/T1w.nii', '/data/sub2/T1w.nii'])
        >>> PathList(path for path in nii if "sub2" in path.parts)
        PathList(['/data/sub2/T1w.nii'])

      One folder per group (.parent gives one per file):
        >>> PathList(group[0].parent for group in echo)
        PathList(['/data/sub1', '/data/sub2'])

      or keep the dirs given by gdir(), before gfile().

      Pair files one by one, e.g. magnitude and phase of each echo:
        >>> magnitude = PathList(["/data/S12/e1.nii",    "/data/S12/e2.nii"   ])
        >>> phase     = PathList(["/data/S13/e1_ph.nii", "/data/S13/e2_ph.nii"])
        >>> for mag, pha in zip(magnitude, phase):
        ...     print(mag.name, pha.name)
        e1.nii e1_ph.nii
        e2.nii e2_ph.nii

      Give ONE path to a tool that does not know PathList (nibabel, subprocess, ...):
        for path in pdw_file.flat():
            image = nibabel.load(path)

      Several subjects: put each one in its own group, so that their results stay apart
        >>> subjects = PathList([["data/sub1"], ["data/sub1"]])          # here the same subject twice, for the example
        >>> subjects.gdir(r"_MPM_PDw$")                                  # one group of dirs per subject
        PathList([['data/sub1/S12_MPM_PDw', 'data/sub1/S13_MPM_PDw'], ['data/sub1/S12_MPM_PDw', 'data/sub1/S13_MPM_PDw']])
        >>> subjects.gdir(r"_MPM_PDw$").gfile(r"\.nii$", n=6).name[0][0]   # [subject][dir] -> 6 files
        ['S12_MPM_PDw_e1.nii', 'S12_MPM_PDw_e2.nii', 'S12_MPM_PDw_e3.nii', 'S12_MPM_PDw_e4.nii', 'S12_MPM_PDw_e5.nii', 'S12_MPM_PDw_e6.nii']
        >>> PathList(["data/sub1", "data/sub1"]).gdir(r"_MPM_PDw$")      # WITHOUT groups: all the dirs mixed in one list
        PathList(['data/sub1/S12_MPM_PDw', 'data/sub1/S13_MPM_PDw', 'data/sub1/S12_MPM_PDw', 'data/sub1/S13_MPM_PDw'])

      With real data, one group per subject dir:
        subjects = PathList([[subject] for subject in PathList("/data").gdir(r"^sub")])

      Or loop over subjects, then search inside each one:
        for subject in PathList("/data").gdir(r"^sub"):
            t1w = PathList(subject).gfile(r"_T1w$", r"\.nii(\.gz)?$", n=1)

    All methods (help(PathList.<name>) explains each one ; help(SearchWarning) for the search warnings):
      search          gdir()  gfile()
      give values     name  stem  suffix  suffixes  parts  drive  root  anchor
                      exists()  is_file()  is_dir()  is_symlink()  is_absolute()  is_relative_to()  match()  samefile()
                      is_mount()  is_socket()  is_fifo()  is_block_device()  is_char_device()  is_reserved()
                      read_text()  read_bytes()  stat()  lstat()  owner()  group()  as_posix()  as_uri()
      give paths      /  parent  with_name()  with_stem()  with_suffix()  joinpath()  relative_to()
                      resolve()  absolute()  expanduser()  readlink()
      give groups     parents  glob()  rglob()  iterdir()            (one group per path)
      actions         mkdir()  touch()  write_text()  write_bytes()  unlink()  rmdir()  chmod()
                      symlink_to()  hardlink_to()  rename()  replace()  (rename/replace give the new paths)
      show, count     print()  tree()  count  flat()  len()
      list            append()  insert()  extend()  pop()  remove()  clear()  reverse()  sort()  copy()  index()
                      +  +=  ==  in  pl[i]  pl[i:j]  del pl[i]

    Differences with a Path:
      - even with ONE path, the result is a list:  PathList("/data/T1w.nii").name  ->  ['T1w.nii']
        For ONE Path, take an item: pl[0].name  ->  'T1w.nii'
      - a PathList is not a path: open(pl), Path(pl), nibabel.load(pl) fail.
        Give them one path, pl[0], or loop: `for path in pl: ...`
      - no open(), cwd(), home():  use pl[0].open(), Path.cwd(), Path.home()
      - .glob() .rglob() .iterdir() give the paths sorted, one group per path (Path gives them in any order)
      - .parent gives one parent per path: files of the same folder give the same folder several times
      - .parents gives one group per path
      - `.nii.gz` is ONE extension (see 6.)
      - gdir() and gfile() search INSIDE dirs: after gfile() (files), another gdir() / gfile() -> NotADirectoryError
      - your IDE shows a flat type, e.g. list[bool], but with groups the value is nested: [[True, True], [True]]

    Differences with a normal list:
      Every list method works: append, insert, extend, pop, remove, clear, reverse, sort, copy, index, del pl[0].
      What differs:
      - items are always paths: a str becomes a Path ; PathList([1]) -> TypeError
      - a str is ONE path:  pl + "/data/x", pl += "/data/x", pl.extend("/data/x") add ONE path
        (with a list: + fails, += and extend() add each letter as an item)
      - .count is the number of paths (a list's .count(x) counts how many times x is in it)
      - `in`, .index() and == accept str as well as Path:  "/data/sub1/T1w.nii" in pl  ->  True
      - pl[1:3] gives a PathList
      - .sort() on groups sorts the paths inside each group, and keeps the order of the groups
      - groups are never shared: PathList(other), copy(), append(group), ... copy them.
        Changing a copy never changes the original (a list of lists shares its inner lists).
      - no `pl * 2`, and no `<` `>` comparison between PathLists
    """

    __slots__ = ("_data",)

    def __init__(self, paths: PathInput = ()) -> None:
        self._data: list[Item] = _to_items(paths)

    # --- Search -----------------------------------------------------------------------------------

    def gdir(self,
             *patterns    : Pattern,
             n            : int | None   = None,
             missing_ok   : bool         = False,
             on_unexpected: OnUnexpected = "warn",
             ) -> Self:
        r"""Subdirectories whose name matches the pattern (the pattern is found anywhere in the name: re.search).
        One PathList of dirs in -> one PathList of subdirs out (no group added ; gfile() adds one group per dir).
        Groups are kept: one group of dirs in (e.g. a subject) -> one group of subdirs out (see "Several subjects" in help(PathList)).

        Regex reminder (Python's `re` module ; write patterns as r"..." strings, so `\` is kept as is):
          "T1w"         the name CONTAINS "T1w", anywhere          S02_T1w, T1w_mni
          r"^S02"       the name STARTS with "S02"
          r"_PDw$"      the name ENDS with "_PDw"                   S12_MPM_PDw, but not S10_MPM_PDw_ND
          r"\.nii$"     ends with ".nii": `\.` is a real dot        (a lone `.` means "any character")
          r"_e\d+"      `\d` is a digit, `+` means "one or more"    _e1, _e12
          r"run[12]"    `[12]` means "1 or 2"                       run1, run2

          gdir()                                all subdirs (no pattern: every name matches)
          gdir("T1w")                           dirs matching "T1w"
          gdir("T1w", "raw")                    then, inside them, dirs matching "raw"   ==  gdir("T1w").gdir("raw")
          gdir(["T1w", "T2w"])                  dirs matching "T1w" OR "T2w"
          gdir("T1w", n=2)                      exactly 2 dirs expected, in each searched dir
          gdir("T1w", n=0)                      none expected: warns if one is found
          gdir("T1w", "raw", n=1)               n is checked for "raw" only (the last pattern)
          gdir("T1w", missing_ok=True)          a searched dir without any match is fine (no warning)
          gdir("T1w", n=2, missing_ok=True)     2 dirs expected, or none
          gdir("T1w", on_unexpected="error")    not the expected number -> raise a SearchWarning ; "ignore" -> nothing

        Not the expected number of matches -> by default, a SearchWarning (one per pattern, listing the dirs concerned),
        and the dirs found are returned anyway.
        Without n: at least 1 expected. n only checks the last pattern. missing_ok applies to all patterns."""
        return self._search_levels(patterns, n, missing_ok, on_unexpected, last_is_file=False)

    def gfile(self,
              *patterns    : Pattern,
              n            : int | None   = None,
              missing_ok   : bool         = False,
              on_unexpected: OnUnexpected = "warn",
              ) -> Self:
        r"""Files whose name matches the LAST pattern (re.search); the patterns before it are subdirectories.
        Adds one level: one group (PathList) of files per directory.

          gfile()                                   all files, one group per dir (no pattern: every name matches)
          gfile(r"\.nii$")                          files matching ".nii$"
          gfile("T1w", r"\.nii$")                   in the dirs matching "T1w", files matching ".nii$"  ==  gdir("T1w").gfile(r"\.nii$")
          gfile([r"\.nii$", r"\.json$"])            files matching ".nii$" OR ".json$"
          gdir().gfile(missing_ok=True)             all files of all subdirs, no warning for a dir without file
          gfile(r"\.nii$", n=6)                     exactly 6 files expected, in each dir
          gfile(r"\.nii$", missing_ok=True)         a dir without any match is fine (no warning): it gives an empty group
          gfile(r"\.nii$", n=6, missing_ok=True)    6 files expected in each dir, or none
          gfile(r"\.nii$", on_unexpected="error")   not the expected number -> raise a SearchWarning ; "ignore" -> nothing

        Not the expected number of matches -> by default, a SearchWarning (one per pattern, listing the dirs concerned),
        and the files found are returned anyway (a dir without match gives an empty group).
        Without n: at least 1 expected. n only checks the last pattern. missing_ok applies to all patterns."""
        return self._search_levels(patterns, n, missing_ok, on_unexpected, last_is_file=True)

    # --- Path methods and attributes, applied on every path ---------------------------------------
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
    #
    #   The _names are internals: see the bottom of the class, and the bottom of the file.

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

    # --- Display and counting ---------------------------------------------------------------------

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
        """Shows tree() in the terminal: all paths, drawn like the `tree` command."""
        print(self.tree())

    @property
    def count(self) -> int:  # type: ignore[override]
        """Total number of paths, nested groups included (len() counts only the top level).
        NB: replaces list.count(value)."""
        return len(self.flat())

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._plain()!r})"

    # --- List behaviour: MutableSequence methods, and str -> Path conversion for lookups ----------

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

    def extend(self, values: PathInput) -> None:
        self._data.extend(_to_items(values))

    def copy(self) -> Self:
        """A new PathList with the same paths. Its groups are copied too: changing the copy never changes the original."""
        return type(self)(self._data)

    def reverse(self) -> None:
        """Reverses the order in place, like list.reverse(). The groups are moved, not copied: g = pl[0] stays in pl."""
        self._data.reverse()

    def sort(self,
             *,
             key    : Callable[[Path], Any] | None = None,
             reverse: bool                         = False,
             ) -> None:
        """Sorts the paths in place, like list.sort(). With groups: sorts the paths INSIDE each group,
        and the groups keep their order.

          pl.sort()                                         alphabetical: '/data/sub1' before '/data/sub2'
          pl.sort(reverse=True)                             the other way
          pl.sort(key=lambda path: path.stat().st_mtime)    by date of last change, oldest first

        Paths and groups side by side cannot be compared: TypeError (like [1, "a"].sort())."""
        paths  = [item for item in self._data if isinstance(item, Path    )]
        groups = [item for item in self._data if isinstance(item, PathList)]
        if paths and groups:
            raise TypeError("cannot sort paths and groups side by side: sort a PathList of paths, or of groups")
        for group in groups:
            group.sort(key=key, reverse=reverse)
        if paths:
            self._data = [*sorted(paths, key=key, reverse=reverse)]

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

    # --- Internals --------------------------------------------------------------------------------

    # used by gdir() / gfile()
    def _search_levels(self,
                       patterns     : tuple[Pattern, ...],
                       n            : int | None,
                       missing_ok   : bool,
                       on_unexpected: OnUnexpected,
                       last_is_file : bool,
                       ) -> Self:
        """One search per pattern, each one inside the dirs found by the previous one."""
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

        result = self
        for level in levels:
            is_last = level is levels[-1]
            result  = result._search(level, group=is_last and last_is_file)

        for level in levels:
            if not level.wrong:
                continue
            if action == "ignore":
                continue
            if action == "error":
                raise SearchWarning(level.warning())  # the first pattern with a problem ; same message as the warning
            warnings.warn(level.warning(), SearchWarning, stacklevel=3)  # 3: points to the line calling gdir() / gfile()
        return result

    def _search(self,
                level: _Level,
                group: bool,
                ) -> Self:
        """One level of search on every dir, keeping the groups. group=True: one group of results per dir (gfile)."""
        out: list[Item] = []
        for item in self._data:
            if isinstance(item, PathList):
                out.append(item._search(level, group))
            elif group:
                out.append(type(self)(level.scan(item)))
            else:
                out.extend(level.scan(item))
        return type(self)(out)

    # used by every Path method
    def _apply(self,
               func    : Callable[..., Any],
               *args   : Any,
               **kwargs: Any,
               ) -> list[Any]:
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

    def _apply_path(self,
                    func    : Callable[..., Any],
                    *args   : Any,
                    **kwargs: Any,
                    ) -> Self:
        """Same as _apply(), for a `func` that gives a Path (or a list of paths, which becomes a group)."""
        return type(self)(self._apply(func, *args, **kwargs))

    # used by __repr__
    def _plain(self) -> list[Any]:
        """Nested list of str, for __repr__."""
        return [item._plain() if isinstance(item, PathList) else str(item) for item in self._data]


###############################################################################
# End-user part: SearchWarning
###############################################################################

class SearchWarning(UserWarning):
    """Warning from gdir() / gfile(): a search did not find the expected number of matches.

    When:
      - no match in a searched dir                  (default: at least 1 expected)
      - not exactly `n` matches in a searched dir   (with n=...)
      A searched dir without any match is fine with missing_ok=True: no warning.
      A searched dir that does NOT EXIST is an error (FileNotFoundError), not a warning.

    What you get:
      ONE warning per pattern, listing the dirs concerned, pointing to the line that called gdir() / gfile().
      The paths found are returned anyway: the script goes on.

        '^mni$' : not the expected number of directories (at least 1) in 2 of 11 searched dirs:
            0 found in /data/sub1/S04_BOLD_run1_AP
            0 found in /data/sub1/S05_BOLD_run1_PA

    Choose, for ONE search:   on_unexpected="warn" (default) | "error" | "ignore"   (any case)
        sub1.gdir("T1w", on_unexpected="error")     # the script stops, nothing is returned
        sub1.gdir("T1w", on_unexpected="ignore")    # no warning, the paths found are returned

    Choose, for the whole script:
        warnings.simplefilter("error",  SearchWarning)
        warnings.simplefilter("ignore", SearchWarning)
    """


###############################################################################
# Internals: helpers used by PathList
###############################################################################

# --- Used by tree() -------------------------------------------------------------------------------

Tree: TypeAlias = dict[str, "Tree"]  # {name: {child name: {...}}}

# --- Conversion: str / PathLike / iterable -> Item ------------------------------------------------

def _to_item(item: Any) -> Item:
    """str / PathLike -> Path ; PathList -> a copy of it ; other iterable -> nested PathList."""
    if isinstance(item, Path)              : return item
    if isinstance(item, PathList)          : return item.copy()  # its own copy: a group is never shared by 2 PathLists
    if isinstance(item, (str, os.PathLike)): return Path(item)
    if isinstance(item, Iterable)          : return PathList(item)
    raise TypeError(f"PathList items must be str, PathLike or iterable of them, not {type(item).__name__}")

def _to_items(items: Any) -> list[Item]:
    """A single str / PathLike counts as ONE path (never iterated character by character)."""
    if isinstance(items, (str, os.PathLike)):
        return [_to_item(items)]
    return [_to_item(item) for item in items]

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

def _copy_path_docstrings() -> None:
    for name in dir(Path):
        if name.startswith("_"):
            continue
        member   = PathList.__dict__.get(name)  # defined in PathList itself (not inherited from MutableSequence)
        path_doc = getattr(Path, name).__doc__
        if member is None or member.__doc__ is not None or not path_doc:
            continue
        is_property = isinstance(member, property)
        function    = member.fget if is_property else member
        call        = ""          if is_property else "()"
        gives       = _gives(name, function.__annotations__["return"])
        member.__doc__ = f"On every path: Path.{name}{call}\n{gives}\n\n{inspect.cleandoc(path_doc)}"

_copy_path_docstrings()


