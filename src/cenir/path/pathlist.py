r"""PathList: a list of paths, with every pathlib.Path method applied on all of them, and regex search (gdir, gfile).

Typical use:
    sub1     = PathList("/data/sub1")
    pdw_file = sub1.gfile(r"_MPM_PDw$", r"\.nii$", n=6)    # one group of 6 nifti files (1 per echo) per PDw dir
    pdw_file.with_suffix(".json").exists()                 # Path methods work on every path

This file is the end-user part: the types shown in the signatures, and PathList.
The helpers used by PathList, `helpers.<name>()`, are in helpers.py.
SearchWarning, the warning of gdir() / gfile(), is in search_warning.py.
"""

from __future__ import annotations

import os
import re
import shlex
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, MutableSequence
from pathlib import Path
from typing import Any, Self, TypeAlias, TypeVar, Union, overload

from cenir.checks  import check_int_or_none, check_single_pathlist, check_type
from cenir.command import run_command

from . import helpers, marks
from .search_warning import OnUnexpected

__all__ = ["PathList", "Item"]  # public API ; the rest is internal


###############################################################################
# Types shown in the signatures
###############################################################################

T = TypeVar("T")  # placeholder for "any type", used by OneOrEach below

PathInput: TypeAlias = Union[str, os.PathLike[str], Iterable[Any]]              # one path, or several (nested = groups)
Item     : TypeAlias = Union[Path, "PathList"]                                  # an item of a PathList: a path, or a group
Regex    : TypeAlias = Union[str, re.Pattern[str]]                              # a regex, as str or compiled
Pattern  : TypeAlias = Union[Regex, Iterable[Regex]]                            # a regex, or several: matched with OR

# OnUnexpected (gdir() / gfile(): what to do when a search does not find the expected number of matches): in search_warning.py

# Argument of a Path method applied on every path: ONE value for all paths, or an Iterable with one value per item.
# Typed for 2 levels (per item, then per path inside a group). Deeper groups work, but are not checked.
OneOrEach: TypeAlias = Union[T, Iterable[Union[T, Iterable[T]]]]


###############################################################################
# PathList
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

    3. `.nii.gz` counts as ONE extension (pathlib only sees `.gz`), for .suffix .stem .with_suffix() .with_stem() .add_to_stem()
        >>> PathList("/data/T1w.nii.gz").stem       # pathlib gives 'T1w.nii'
        ['T1w']
        >>> PathList("/data/T1w.nii.gz").with_suffix(".json")
        PathList(['/data/T1w.json'])
        >>> PathList("/data/T1w.nii.gz").with_suffix("")   # "" removes the extension
        PathList(['/data/T1w'])
        >>> PathList("/data/T1w.nii.gz").add_to_stem("_brain")     # text added BEFORE the extension
        PathList(['/data/T1w_brain.nii.gz'])
        >>> PathList("/data/T1w.nii.gz").add_prefix("sub-01_")     # text added before the name
        PathList(['/data/sub-01_T1w.nii.gz'])

    4. Arguments: ONE value for all paths, or a list with one value per path (same order)
        >>> pl.with_stem("mask")                    # the same for all
        PathList(['/data/sub1/mask.nii', '/data/sub2/mask.nii'])
        >>> pl.with_stem(["mask_a", "mask_b"])      # one each
        PathList(['/data/sub1/mask_a.nii', '/data/sub2/mask_b.nii'])
        >>> pl.with_stem(["a", "b", "c"])           # not one value per path -> ValueError
        Traceback (most recent call last):
        ...
        ValueError: expected ONE value, or 2 values (one per item), got 3: ['a', 'b', 'c']

       `/` accepts one more case, 1 dir and several names: one path per name
        >>> PathList("/data/work") / ["a.nii", "b.nii"]
        PathList(['/data/work/a.nii', '/data/work/b.nii'])

    5. Groups: a PathList can contain PathLists, e.g. one group of files per folder
        >>> echo = PathList([["/data/sub1/e1.nii", "/data/sub1/e2.nii"], ["/data/sub2/e1.nii"]])
        >>> len(echo)                               # len() counts the groups
        2
        >>> echo.count                              # .count counts all the paths
        3
        >>> echo.name                               # results keep the groups: a list of lists
        [['e1.nii', 'e2.nii'], ['e1.nii']]
        >>> echo.flatten()                          # flatten() removes the groups
        PathList(['/data/sub1/e1.nii', '/data/sub1/e2.nii', '/data/sub2/e1.nii'])
        >>> echo[0]                                 # an item is a group: a PathList
        PathList(['/data/sub1/e1.nii', '/data/sub1/e2.nii'])
        >>> echo.with_stem(["a", "b"])              # one value per group: the same for all its paths
        PathList([['/data/sub1/a.nii', '/data/sub1/a.nii'], ['/data/sub2/b.nii']])
        >>> echo.with_stem([["a", "b"], "c"])       # a list inside: one value per path of that group
        PathList([['/data/sub1/a.nii', '/data/sub1/b.nii'], ['/data/sub2/c.nii']])
        >>> echo.parent                             # one parent per FILE: repeated inside a group (see 8. for one per group)
        PathList([['/data/sub1', '/data/sub1'], ['/data/sub2']])
        >>> for path in echo.flatten():             # with groups, a loop gives each GROUP: flatten() gives each Path
        ...     print(path.name)
        e1.nii
        e2.nii
        e1.nii
        >>> echo.print()                            # HOW it is built: the groups, and the index of each path (structure() gives the str)
        PathList: 2 groups, 3 paths
        root: /data
        [0][0]  sub1/e1.nii
        [0][1]  sub1/e2.nii
        [1][0]  sub2/e1.nii
        >>> echo.flatten().print()                  # the same paths, without groups: one index each
        PathList: 3 paths
        root: /data
        [0]  sub1/e1.nii
        [1]  sub1/e2.nii
        [2]  sub2/e1.nii
        >>> echo.tree()                             # WHERE they are: the folder view, like the `tree` command (no groups)
        /data
        ├── sub1
        │   ├── e1.nii
        │   └── e2.nii
        └── sub2
            └── e1.nii
        <BLANKLINE>
        2 directories, 3 files

      repr(echo) shows the PathList as a list ; echo.print() its groups ; echo.tree() its folders.
      A long PathList: echo.print(max_items=3), echo.tree(max_items=3) show at most 3 items per group / per dir.
      (a doctest writes <BLANKLINE> for an empty line: the terminal shows an empty line)

      In the command of a CommandStep, {files:in} and {files:out} say which files are read and written, see help(CommandStep)
      In a command, an f-string gives the paths with a space between (a path with a space is quoted), like print(echo):
        >>> f"ls -l {PathList(['/data/T1w.nii', '/data/my dir/T1w.nii'])}"
        "ls -l /data/T1w.nii '/data/my dir/T1w.nii'"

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
        >>> pdw_file.print(max_items=2)                 # one group per dir ; at most 2 files shown per group
        PathList: 2 groups, 12 paths
        root: data/sub1
        [0][0]   S12_MPM_PDw/S12_MPM_PDw_e1.nii
        [0][1]   S12_MPM_PDw/S12_MPM_PDw_e2.nii
        [0][2:]  ... 4 more
        [1][0]   S13_MPM_PDw/S13_MPM_PDw_e1_ph.nii
        [1][1]   S13_MPM_PDw/S13_MPM_PDw_e2_ph.nii
        [1][2:]  ... 4 more
        >>> pdw_file.tree()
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
        <BLANKLINE>
        2 directories, 12 files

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

      Several files, one by one, for a tool that takes ONE path (nibabel, ...):
        for path in pdw_file.flatten():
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
                      add_prefix()  add_to_stem()                (not in Path: add text to the name)
                      resolve()  absolute()  expanduser()  readlink()
      give groups     parents  glob()  rglob()  iterdir()            (one group per path)
      actions         mkdir()  touch()  write_text()  write_bytes()  unlink()  rmdir()  chmod()
                      symlink_to()  hardlink_to()  rename()  replace()  (rename/replace give the new paths)
                      symlink_tree()                                   (not in Path: copy of a dir tree, one link per file)
                      run()                                            (not in Path: a Linux command on all the paths)
      show, count     print()  structure()  tree()  count  flatten()  paths()  common_dir()  len()
      list            append()  insert()  extend()  pop()  remove()  clear()  reverse()  sort()  copy()  index()
                      +  +=  ==  in  pl[i]  pl[i:j]  del pl[i]  item()   (item(): pl[i] as a PathList)

    Differences with a Path:
      - even with ONE path, the result is a list:  PathList("/data/T1w.nii").name  ->  ['T1w.nii']
        For ONE Path, take an item: pl[0].name  ->  'T1w.nii'
      - open(pl), Path(pl), nibabel.load(pl) work with ONE path only, else TypeError.
        With several paths, give them one, pl[0], or loop: `for path in pl: ...`
      - Path("/data") / pl gives a Path when pl has ONE path (Python does it, not PathList).
        To always have a PathList: PathList("/data") / pl
      - no open(), cwd(), home():  use pl[0].open(), Path.cwd(), Path.home()
      - .glob() .rglob() .iterdir() give the paths sorted, one group per path (Path gives them in any order)
      - .parent gives one parent per path: files of the same folder give the same folder several times
      - .parents gives one group per path
      - `.nii.gz` is ONE extension (see 3.)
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
        self._data: list[Item] = helpers.to_items(self, paths)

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
        return helpers.search_levels(self, patterns, n, missing_ok, on_unexpected, last_is_file=False)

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
        return helpers.search_levels(self, patterns, n, missing_ok, on_unexpected, last_is_file=True)

    # --- Path methods and attributes, applied on every path ---------------------------------------
    #
    #   What the Path method gives   ->  what the PathList method gives (always with the same groups)
    #     a Path                     ->  a PathList                          helpers.apply_path()
    #     a value (bool, str, ...)   ->  a list of values                    helpers.apply()
    #     several paths              ->  a PathList with one group per path  helpers.apply_path(), the lambda gives a list
    #     nothing (an action)        ->  None, the action is done on every path
    #
    #   `.nii.gz` is ONE extension for .suffix .stem .with_suffix() .with_stem() .add_to_stem().
    #   Arguments : ONE value -> the same for all paths ; an Iterable -> one value per item (see _split in helpers.py).
    #   Not here, on purpose: cwd() home() (no path needed), open() (one file at a time),
    #                         link_to() lchmod() (deprecated).
    #
    #   Typing: values are typed as a flat list, e.g. list[bool], for readability in the IDE.
    #           On groups, the real value is nested: [[True, True], [True]].
    #
    #   The helpers.<name>() are in helpers.py.

    # Operator `/`, like Path:  pl / "anat"  ->  every path / "anat"  ;  "/data" / pl  ->  "/data" / every path
    def __truediv__ (self, other: OneOrEach[str | os.PathLike[str]]) -> Self: return helpers.join(self, other)  # 1 dir / several names: one path per name
    def __rtruediv__(self, other: OneOrEach[str | os.PathLike[str]]) -> Self: return helpers.apply_path(self, lambda path, other: Path(other) / path , other)

    # Attributes giving a value -> list
    @property
    def name    (self) -> list[str            ]: return helpers.apply(self, lambda path: path.name    )
    @property
    def suffix  (self) -> list[str            ]: return helpers.apply(self, helpers.suffix            )  # `.nii.gz` is ONE extension
    @property
    def suffixes(self) -> list[list[str]      ]: return helpers.apply(self, lambda path: path.suffixes)
    @property
    def stem    (self) -> list[str            ]: return helpers.apply(self, helpers.stem              )  # `.nii.gz` is ONE extension
    @property
    def parts   (self) -> list[tuple[str, ...]]: return helpers.apply(self, lambda path: path.parts   )
    @property
    def drive   (self) -> list[str            ]: return helpers.apply(self, lambda path: path.drive   )
    @property
    def root    (self) -> list[str            ]: return helpers.apply(self, lambda path: path.root    )
    @property
    def anchor  (self) -> list[str            ]: return helpers.apply(self, lambda path: path.anchor  )

    # Attributes giving path(s) -> PathList
    @property
    def parent (self) -> Self: return helpers.apply_path(self, lambda path: path.parent       )  # one per path: repeated for files of the same dir
    @property
    def parents(self) -> Self: return helpers.apply_path(self, lambda path: list(path.parents))  # one group per path, closest first

    # Methods giving a Path -> PathList, with `.nii.gz` as ONE extension
    def with_stem  (self, stem  : OneOrEach[str]) -> Self: return helpers.apply_path(self, lambda path, stem: path.with_name(stem + helpers.suffix(path)), stem  )
    def with_suffix(self, suffix: OneOrEach[str]) -> Self: return helpers.apply_path(self, helpers.with_suffix                                          , suffix)  # '' removes it

    # Methods giving a Path -> PathList
    def with_name  (self, name  : OneOrEach[str ]        ) -> Self: return helpers.apply_path(self, Path.with_name  , name  )
    def joinpath   (self, *args : PathInput              ) -> Self: return helpers.apply_path(self, Path.joinpath   , *args )
    def relative_to(self, *other: PathInput              ) -> Self: return helpers.apply_path(self, Path.relative_to, *other)
    def resolve    (self, strict: OneOrEach[bool] = False) -> Self: return helpers.apply_path(self, Path.resolve    , strict)
    def absolute   (self                                 ) -> Self: return helpers.apply_path(self, Path.absolute           )
    def expanduser (self                                 ) -> Self: return helpers.apply_path(self, Path.expanduser         )
    def readlink   (self                                 ) -> Self: return helpers.apply_path(self, Path.readlink           )

    # Not in Path: add text to the name -> PathList
    def add_prefix(self, prefix: OneOrEach[str]) -> Self:
        """Adds `prefix` before the name of every path (file or dir).

        >>> PathList(["/data/T1w.nii.gz", "/data/anat"]).add_prefix("old_")
        PathList(['/data/old_T1w.nii.gz', '/data/old_anat'])
        """
        return helpers.apply_path(self, lambda path, prefix: path.with_name(prefix + path.name), prefix)

    def add_to_stem(self, text: OneOrEach[str]) -> Self:
        """Adds `text` at the end of the stem of every path: BEFORE the extension (`.nii.gz` is ONE extension).
        A name without extension (most dirs) gets it at the end. NB: a dir with a dot, like `run.1`, has an extension `.1`.

        >>> PathList(["/data/T1w.nii.gz", "/data/anat"]).add_to_stem("_old")
        PathList(['/data/T1w_old.nii.gz', '/data/anat_old'])
        """
        return helpers.apply_path(self, lambda path, text: path.with_name(helpers.stem(path) + text + helpers.suffix(path)), text)

    # Not in Path: copy a dir tree, with one symlink per file -> PathList of the new dirs
    def symlink_tree(self, destination: str | os.PathLike[str]) -> Self:
        """Copies every dir in `destination` (ONE dir for all), with all its subdirs, but with a symlink instead of each file.
        A working copy of the data: write your new dirs and files in it, the original data is never copied nor touched.
        Gives the new dirs: `destination / name of the dir`, with the same groups.

          PathList("/data/sub1").symlink_tree("/work")       ->  PathList(['/work/sub1'])

          /data/sub1                                         /work/sub1
          ├── S02_T1w                                        ├── S02_T1w                    a real dir
          │   ├── S02_T1w.nii.gz                             │   ├── S02_T1w.nii.gz         -> /data/sub1/S02_T1w/S02_T1w.nii.gz
          │   └── mni                                        │   └── mni                    a real dir
          │       └── wS02_T1w.nii                           │       └── wS02_T1w.nii       -> /data/sub1/S02_T1w/mni/wS02_T1w.nii
          └── ...                                            └── ...

          subjects.symlink_tree("/work")                     every dir in /work: they must have different names
          subjects.symlink_tree(main_dir / "work")           a PathList of ONE path works too, like a str or a Path

        - the links are absolute: they point to the real (resolved) path of each file
        - a link to a dir, inside the source, is copied as a link (its content is not walked)
        - run it again (e.g. new data has arrived): the dirs are reused, the new files are linked,
          and a link or file already in the copy is kept as is (never overwritten)
        - several destinations -> ValueError ; a destination inside the dir it copies -> ValueError
        - a file instead of a dir -> NotADirectoryError
        - NB: writing INTO a linked file writes into the original. Write new files, next to the links."""
        destination = PathList(destination)
        parent      = Path(check_single_pathlist(destination))  # a Path: parent / path.name must be ONE path
        new_root    = helpers.apply_path(self, lambda path: parent / path.name)
        times       = Counter(new_root.flatten())  # how many times each new dir is given
        repeated    = [str(path) for path, n in times.items() if n > 1]
        if repeated:
            raise ValueError(f"several dirs would be copied in the same place (same name, same destination): {repeated}")
        helpers.apply(self, helpers.symlink_tree, new_root)  # new_root has the same groups: one new dir for each dir
        return new_root

    # Not in Path: run a Linux command on the paths -> None
    def run(self,
            command: str | list[str],
            each   : bool = False,
            ) -> None:
        """Runs a Linux command with all the paths, in ONE call (groups removed, like flatten()), like `find -exec {} +`.
        With each=True: one call per path, one after the other, like `find -exec {} ;`.

          pl.run("ls -l")                                    ls -l <p1> <p2> <p3>                (no {}: the paths at the end)
          pl.run("fslmerge -t out.nii {}")                   fslmerge -t out.nii <p1> <p2>       ({} alone: all the paths)
          pl.run("mv {} /backup")                            mv <p1> <p2> /backup
          pl.run(["fslmerge", "-t", "out.nii", "{}"])        a list: each item is ONE argument

          pl.run("gzip -k", each=True)                       gzip -k <p1> ; gzip -k <p2> ; ...
          pl.run("cp {} {}.bak", each=True)                  cp <p1> <p1>.bak ; ...              ({} inside a word: each=True)
          pl.run("fslmaths {} -bin {}_mask", each=True)

        - `{}` alone as an argument: replaced by all the paths (with each=True: by the path), each path is ONE argument
        - `{}` inside a word ({}.bak): needs ONE path -> each=True (or a PathList of one path), else ValueError
        - an empty PathList: nothing is run (`ls` without path would list the current dir)
        - each command line is printed first ($ ls -l /data/sub1 /data/sub2), then the output of the command, as it comes
          (printed by Python: it is shown in the terminal, the VS Code debug console, Jupyter, ...)
        - its errors (stderr) are shown with its normal output
        - the command does not see a terminal: e.g. `ls` gives one name per line, without colors ;
          a command that asks a question (waits for input) is not supported
        - gives None
        - a command that fails (exit code not 0) is ignored: with each=True, the next paths are still done
        - a command that does not exist -> FileNotFoundError
        - no shell: a path with spaces is ONE argument (nothing to quote), but no pipe `|`, no `>`, no `*`.
          For them, call bash, with each=True the path is $1:
            pl.run(["bash", "-c", 'gzip -c "$1" > "$1.gz"', "_"], each=True)"""
        check_type(each, bool)
        args  = shlex.split(command) if isinstance(command, str) else [str(arg) for arg in command]  # a str: split like bash
        if not args:
            raise ValueError(f"run() needs a command, got {command!r}")
        paths = self.paths()
        if not paths:
            return
        if each:
            for path in paths:
                run_command(helpers.with_paths(args, [path]))  # the exit code is ignored: the next paths are still done
        else:
            run_command(helpers.with_paths(args, paths))

    # Methods giving several paths -> PathList, one group per path (sorted)
    def glob   (self, pattern: OneOrEach[str]) -> Self: return helpers.apply_path(self, lambda path, pattern: sorted(path.glob (pattern)), pattern)
    def rglob  (self, pattern: OneOrEach[str]) -> Self: return helpers.apply_path(self, lambda path, pattern: sorted(path.rglob(pattern)), pattern)
    def iterdir(self                         ) -> Self: return helpers.apply_path(self, lambda path         : sorted(path.iterdir()     )         )

    # Methods giving a value -> list
    def exists         (self                              ) -> list[bool          ]: return helpers.apply(self, Path.exists                       )
    def is_file        (self                              ) -> list[bool          ]: return helpers.apply(self, Path.is_file                      )
    def is_dir         (self                              ) -> list[bool          ]: return helpers.apply(self, Path.is_dir                       )
    def is_symlink     (self                              ) -> list[bool          ]: return helpers.apply(self, Path.is_symlink                   )
    def is_mount       (self                              ) -> list[bool          ]: return helpers.apply(self, Path.is_mount                     )
    def is_socket      (self                              ) -> list[bool          ]: return helpers.apply(self, Path.is_socket                    )
    def is_fifo        (self                              ) -> list[bool          ]: return helpers.apply(self, Path.is_fifo                      )
    def is_block_device(self                              ) -> list[bool          ]: return helpers.apply(self, Path.is_block_device              )
    def is_char_device (self                              ) -> list[bool          ]: return helpers.apply(self, Path.is_char_device               )
    def is_absolute    (self                              ) -> list[bool          ]: return helpers.apply(self, Path.is_absolute                  )
    def is_reserved    (self                              ) -> list[bool          ]: return helpers.apply(self, Path.is_reserved                  )
    def is_relative_to (self, *other      : PathInput     ) -> list[bool          ]: return helpers.apply(self, Path.is_relative_to , *other      )
    def match          (self, path_pattern: OneOrEach[str]) -> list[bool          ]: return helpers.apply(self, Path.match          , path_pattern)
    def samefile       (self, other_path  : PathInput     ) -> list[bool          ]: return helpers.apply(self, Path.samefile       , other_path  )
    def as_posix       (self                              ) -> list[str           ]: return helpers.apply(self, Path.as_posix                     )
    def as_uri         (self                              ) -> list[str           ]: return helpers.apply(self, Path.as_uri                       )
    def owner          (self                              ) -> list[str           ]: return helpers.apply(self, Path.owner                        )
    def group          (self                              ) -> list[str           ]: return helpers.apply(self, Path.group                        )
    def lstat          (self                              ) -> list[os.stat_result]: return helpers.apply(self, Path.lstat                        )
    def read_bytes     (self                              ) -> list[bytes         ]: return helpers.apply(self, Path.read_bytes                   )

    def stat     (self, *, follow_symlinks: OneOrEach[bool] = True                                  ) -> list[os.stat_result]: return helpers.apply(self, Path.stat     , follow_symlinks=follow_symlinks)
    def read_text(self, encoding: OneOrEach[str | None] = None, errors: OneOrEach[str | None] = None) -> list[str           ]: return helpers.apply(self, Path.read_text, encoding, errors               )

    # Actions -> done on every path, give None
    def mkdir      (self, mode  : OneOrEach[int] = 0o777, parents: OneOrEach[bool] = False, exist_ok: OneOrEach[bool] = False) -> None: helpers.apply(self, Path.mkdir      , mode  , parents, exist_ok)
    def touch      (self, mode  : OneOrEach[int] = 0o666, exist_ok: OneOrEach[bool] = True                                   ) -> None: helpers.apply(self, Path.touch      , mode  , exist_ok         )
    def unlink     (self, missing_ok: OneOrEach[bool] = False                                                                ) -> None: helpers.apply(self, Path.unlink     , missing_ok               )
    def rmdir      (self                                                                                                     ) -> None: helpers.apply(self, Path.rmdir                                 )
    def write_bytes(self, data  : OneOrEach[bytes]                                                                           ) -> None: helpers.apply(self, Path.write_bytes, data                     )
    def symlink_to (self, target: PathInput, target_is_directory: OneOrEach[bool] = False                                    ) -> None: helpers.apply(self, Path.symlink_to , target, target_is_directory)
    def hardlink_to(self, target: PathInput                                                                                  ) -> None: helpers.apply(self, Path.hardlink_to, target                   )

    def chmod(self, mode: OneOrEach[int], *, follow_symlinks: OneOrEach[bool] = True) -> None:
        helpers.apply(self, Path.chmod, mode, follow_symlinks=follow_symlinks)

    def write_text(self, data    : OneOrEach[str       ],
                         encoding: OneOrEach[str | None] = None,
                         errors  : OneOrEach[str | None] = None,
                         newline : OneOrEach[str | None] = None) -> None:
        helpers.apply(self, Path.write_text, data, encoding, errors, newline)

    # Actions giving the new paths -> PathList
    def rename (self, target: PathInput) -> Self: return helpers.apply_path(self, Path.rename , target)
    def replace(self, target: PathInput) -> Self: return helpers.apply_path(self, Path.replace, target)

    # --- Display and counting ---------------------------------------------------------------------

    def flatten(self) -> Self:
        """All paths, nested groups removed."""
        return type(self)(self.paths())

    def paths(self) -> list[Path]:
        """All paths as a plain list of Path, nested groups removed: for code that needs Path objects (a set, a dict key,
        Path.stat() ...). flatten() gives the same paths as a PathList."""
        return helpers.flatten(self)

    def common_dir(self) -> Path | None:
        """The deepest dir that contains all the paths (groups do not matter): the `root` shown by structure() and tree().
        A path is never its own common dir: ONE path -> its parent dir.
        None when there is no path, or when relative and absolute paths are mixed (no common dir).

        >>> PathList(["/data/sub1/T1w.nii", "/data/sub2/T1w.nii"]).common_dir()
        PosixPath('/data')
        """
        return helpers.common_dir(self.paths())

    def tree(self, max_items: int | None = None) -> None:
        """Prints WHERE the paths are: the folder view, like the `tree` command, from their common parent directory,
        ending with the same summary line: 'N directories, M files' (the root not counted).
        The groups are not shown (see print()): pl.tree() shows the same as pl.flatten().tree().

          pl.tree()                         all the paths
          pl.tree(max_items=3)              at most 3 entries per dir, then '... N more' (the summary counts them all)

        In the summary, a path of the PathList is a directory if it is one on disk (e.g. the results of gdir()),
        otherwise a file (a path that does not exist counts as a file).
        A path given several times is drawn once, with '(x2)'.
        Relative and absolute paths side by side: one tree for each kind, and one summary for both."""
        check_int_or_none(max_items)
        print(helpers.tree(self.paths(), max_items))

    def structure(self, max_items: int | None = None) -> str:
        """HOW the PathList is built: its groups, and the index of each path (pl[i][j]), paths relative to their common root.
        print() shows it in the terminal.

          pl.structure()                    all the paths
          pl.structure(max_items=3)         at most 3 items per group, then '[i][3:]  ... N more'

        An empty group (e.g. from gfile(missing_ok=True)) gets one line: '(empty group)'.
        A path given several times is marked '(x2)' on each of its lines.
        Relative and absolute paths side by side: no common root, the paths are written as they are."""
        check_int_or_none(max_items)
        return helpers.structure(self, max_items)

    def print(self, max_items: int | None = None) -> None:
        """Shows structure() in the terminal: the groups and the index of each path.
        For the folder view: pl.tree()."""
        print(self.structure(max_items))

    @property
    def count(self) -> int:  # type: ignore[override]
        """Total number of paths, nested groups included (len() counts only the top level).
        NB: replaces list.count(value)."""
        return len(self.paths())

    def __repr__(self) -> str:
        return f"{type(self).__name__}({helpers.as_strings(self)!r})"

    def __str__(self) -> str:
        """The paths, with a space between them (groups removed): to write a command as an f-string, f"ls -l {files}".
        A path with a space is quoted, '/data/my dir/mag.nii': it stays ONE argument. For the path itself: files[0]."""
        return shlex.join(str(path) for path in self.paths())

    def __format__(self, mark: str) -> str:
        """In an f-string: {files} gives str(files). In the command of a CommandStep, a mark says what the files are for:
            {files:in}   the command reads them : they go in the inputs  of the step
            {files:out}  the command writes them: they go in the outputs of the step
        The spaces around a mark are ignored, to align the curly brackets: {files:in }
        Only for a CommandStep: it removes the marks. ValueError for another mark."""
        mark = mark.strip()
        if mark == "":
            return str(self)
        return marks.add_mark(str(self), mark)

    def __fspath__(self) -> str:
        """With 1 path, a PathList can be used as a path: open(files), Path(files), nibabel.load(files).
        TypeError for 0 or several paths (a TypeError, so that Path / PathList of several names still gives a PathList)."""
        if self.count != 1:
            raise TypeError(f"a PathList can be used as a path only with 1 path, got {self.count}")
        return str(self.paths()[0])  # not str(self): no quotes here

    # --- List behaviour: MutableSequence methods, and str -> Path conversion for lookups ----------

    def item(self, index: int) -> Self:
        """The item at `index` as a PathList, e.g. for Step inputs: pl.item(0). pl[0] gives a Path (or a group).
        A group gives the same group as a PathList, not nested. IndexError as for pl[index]."""
        return type(self)(self._data[index])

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
            self._data[index] = helpers.to_items(self, value)
        else:
            self._data[index] = helpers.to_item (self, value)

    def __delitem__(self, index: int | slice) -> None:
        del self._data[index]

    def __len__(self) -> int:
        return len(self._data)

    def insert(self, index: int, value: Any) -> None:
        self._data.insert(index, helpers.to_item(self, value))

    def __iter__(self) -> Iterator[Item]:
        return iter(self._data)

    def __contains__(self, value: object) -> bool:
        try:
            return helpers.to_item(self, value) in self._data
        except TypeError:
            return False

    def index(self, value: Any, start: int = 0, stop: int | None = None) -> int:
        stop = len(self._data) if stop is None else stop
        return self._data.index(helpers.to_item(self, value), start, stop)

    def extend(self, values: PathInput) -> None:
        self._data.extend(helpers.to_items(self, values))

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
            self._data = [*sorted(paths, key=key, reverse=reverse)]  # [*...]: a list[Item] for mypy (sorted() gives a list[Path])

    def __add__ (self, other: PathInput) -> Self: return type(self)(self._data                    + helpers.to_items(self, other))
    def __radd__(self, other: PathInput) -> Self: return type(self)(helpers.to_items(self, other) + self._data                    )

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PathList):
            return self._data == other._data
        if isinstance(other, (list, tuple)):
            try:
                return self._data == helpers.to_items(self, other)
            except TypeError:
                return False
        return NotImplemented

    __hash__ = None  # type: ignore[assignment]  # mutable, like list


helpers.copy_path_docstrings(PathList)  # help(PathList.<Path method>) shows the doc of the Path method
