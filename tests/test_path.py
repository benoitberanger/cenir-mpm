import pytest

import re
from enum import Enum
from pathlib import Path

# the thing to test
from cenir.path import PathList


# --- fake MRI session, written in a temp dir ----------------------------------------------------
#
#   Notation, like in bash:
#     `.{json,nii}`  -> 2 files per echo: `.json` and `.nii`
#     `_e{1..6}`     -> echoes 1 to 6:    `_e1`, `_e2`, ... `_e6`
#   e.g. `S09_MPM_PDw_e{1..6}.{json,nii}` = 6 echoes x 2 files = 12 files
#
#   <tmp>/session/
#   ├── S02_T1w/                                   single echo: no `_e1` in the file name
#   │   └── S02_T1w.{json,nii}
#   ├── S03_BOLD_run1_AP/
#   │   └── S03_BOLD_run1_AP.{json,nii}
#   ├── S04_BOLD_run1_PA/                          reverse phase encoding of run1
#   │   └── S04_BOLD_run1_PA.{json,nii}
#   ├── S05_BOLD_run2_AP/
#   │   └── S05_BOLD_run2_AP.{json,nii}
#   ├── S06_BOLD_run2_PA/                          reverse phase encoding of run2
#   │   └── S06_BOLD_run2_PA.{json,nii}
#   ├── S07_MPM_PDw_ND/                            magnitude, 6 echoes, no distortion correction
#   │   └── S07_MPM_PDw_ND_e{1..6}.{json,nii}
#   ├── S08_MPM_PDw_ND/                            phase,     6 echoes, no distortion correction
#   │   └── S08_MPM_PDw_ND_e{1..6}_ph.{json,nii}
#   ├── S09_MPM_PDw/                               magnitude, 6 echoes, distortion corrected
#   │   └── S09_MPM_PDw_e{1..6}.{json,nii}
#   ├── S10_MPM_PDw/                               phase,     6 echoes, distortion corrected
#   │   └── S10_MPM_PDw_e{1..6}_ph.{json,nii}
#   ├── S11_MPM_MTw/                               magnitude, 3 echoes, distortion corrected
#   │   └── S11_MPM_MTw_e{1..3}.{json,nii}
#   ├── S12_MPM_MTw/                               phase,     3 echoes, distortion corrected
#   │   └── S12_MPM_MTw_e{1..3}_ph.{json,nii}
#   └── S99_BOLD_run1_AP                           decoy: a FILE (not a dir) whose name matches the BOLD dir regex


class Image(Enum):
    """Image type of a series. The value is the suffix added to its file names.
    This follows `dcm2niix` naming. At least for Siemens DICOMs
    """
    MAGNITUDE = ""
    PHASE     = "_ph"


# (sequence name, number of echoes, image type)
# Series numbers come from the position in this list, starting at S02 (S01 is the localizer).
SERIES = [
    ("T1w",          1, Image.MAGNITUDE),  # S02
    ("BOLD_run1_AP", 1, Image.MAGNITUDE),  # S03
    ("BOLD_run1_PA", 1, Image.MAGNITUDE),  # S04
    ("BOLD_run2_AP", 1, Image.MAGNITUDE),  # S05
    ("BOLD_run2_PA", 1, Image.MAGNITUDE),  # S06
    ("MPM_PDw_ND",   6, Image.MAGNITUDE),  # S07
    ("MPM_PDw_ND",   6, Image.PHASE),      # S08
    ("MPM_PDw",      6, Image.MAGNITUDE),  # S09
    ("MPM_PDw",      6, Image.PHASE),      # S10
    ("MPM_MTw",      3, Image.MAGNITUDE),  # S11
    ("MPM_MTw",      3, Image.PHASE),      # S12
]
FIRST_SERIES = 2

ALL_DIR        = r"^S\d+_"               # S02 .. S12, and the S99 file (skipped by gdir)
BOLD_DIR       = r"_BOLD_run\d_AP$"      # S03, S05
BOLD_REVPE_DIR = r"_BOLD_run\d_PA$"      # S04, S06
MPM_DIR        = r"_MPM_(PDw|MTw)$"      # S09 S10, S11 S12 : distortion corrected
MPM_ND_DIR     = r"_MPM_(PDw|MTw)_ND$"   # S07 S08          : not corrected
NII            = r"\.nii$"               # .nii files only (not .json)


@pytest.fixture
def session(tmp_path: Path) -> Path:
    """Write the fake session tree (empty files) and return its root. Fresh for each test."""
    root = tmp_path / "session"
    for num, (seq, n_echo, image) in enumerate(SERIES, start=FIRST_SERIES):
        d = root / f"S{num:02d}_{seq}"
        d.mkdir(parents=True)
        for echo in range(1, n_echo + 1):
            echo_suffix = f"_e{echo}" if n_echo > 1 else ""  # single echo: no `_e1`
            stem        = f"{d.name}{echo_suffix}{image.value}"
            (d / f"{stem}.nii" ).touch()
            (d / f"{stem}.json").touch()
    (root / "S99_BOLD_run1_AP").touch()
    return root


def test_pathlist_exists():
    assert isinstance(PathList, type)


def test_fake_session(session):
    """Sanity check of the fixture itself."""
    assert (session / "S02_T1w"          / "S02_T1w.nii"          ).is_file()
    assert (session / "S04_BOLD_run1_PA" / "S04_BOLD_run1_PA.nii" ).is_file()
    assert (session / "S07_MPM_PDw_ND"   / "S07_MPM_PDw_ND_e1.nii").is_file()
    assert (session / "S10_MPM_PDw"      / "S10_MPM_PDw_e6_ph.nii").is_file()
    assert (session / "S99_BOLD_run1_AP"                          ).is_file()


class TestCreate:
    """PathList(...) : the most basic features."""

    def test_empty(self):
        """PathList() is empty, like list()."""
        pl = PathList()
        assert len(pl)  == 0
        assert list(pl) == []

    def test_from_one_str(self):
        """A single str gives a PathList of ONE path."""
        pl = PathList("/data/T1w")
        assert len(pl) == 1
        assert pl[0]   == Path("/data/T1w")

    def test_from_one_path(self):
        """A single Path gives a PathList of ONE path."""
        pl = PathList(Path("/data/T1w"))
        assert len(pl) == 1
        assert pl[0]   == Path("/data/T1w")

    def test_from_list_of_str(self):
        pl = PathList(["/data/T1w", "/data/FLAIR"])
        assert len(pl) == 2
        assert pl[0]   == Path("/data/T1w")
        assert pl[1]   == Path("/data/FLAIR")

    def test_from_list_of_path(self):
        pl = PathList([Path("/data/T1w"), Path("/data/FLAIR")])
        assert len(pl) == 2
        assert pl[0]   == Path("/data/T1w")
        assert pl[1]   == Path("/data/FLAIR")

    def test_from_mixed_list(self):
        """Items given as str or Path are all stored as pathlib.Path."""
        pl = PathList(["/data/T1w", Path("/data/FLAIR")])
        assert isinstance(pl[0], Path)
        assert isinstance(pl[1], Path)

    def test_from_tuple(self):
        pl = PathList(("/data/T1w", "/data/FLAIR"))
        assert len(pl) == 2
        assert pl[0]   == Path("/data/T1w")
        assert pl[1]   == Path("/data/FLAIR")

    def test_from_generator(self):
        """Any iterable works, e.g. the generator returned by Path.glob()."""
        pl = PathList(f"/data/run{i}" for i in range(3))
        assert len(pl) == 3
        assert pl[2]   == Path("/data/run2")

    def test_from_pathlist_is_a_copy(self):
        """PathList(other) is a new, independent object: changing one does not change the other."""
        original = PathList(["/data/T1w", "/data/FLAIR"])
        copy     = PathList(original)
        copy.append("/data/3DT2")
        assert len(original) == 2
        assert len(copy)     == 3

    def test_keeps_input_order(self):
        """Items come out in the same order they were given (no sorting at creation)."""
        pl = PathList(["/data/FLAIR", "/data/T1w", "/data/3DT2"])
        assert [p.name for p in pl] == ["FLAIR", "T1w", "3DT2"]


class TestConvertToPath:
    """Every way of adding an item converts it to Path."""

    def test_append(self):
        pl = PathList("/data/T1w")
        pl.append("/data/FLAIR")
        assert pl[1] == Path("/data/FLAIR")

    def test_insert(self):
        pl = PathList("/data/T1w")
        pl.insert(0, "/data/FLAIR")
        assert pl[0] == Path("/data/FLAIR")

    def test_setitem(self):
        pl = PathList(["/data/T1w", "/data/FLAIR"])
        pl[1] = "/data/3DT2"
        assert pl[1] == Path("/data/3DT2")

    def test_slice_assignment(self):
        pl = PathList(["/data/T1w", "/data/FLAIR"])
        pl[1:] = ["/data/3DT2", "/data/dwi"]
        assert list(pl) == [Path("/data/T1w"), Path("/data/3DT2"), Path("/data/dwi")]

    def test_non_path_raises(self):
        """Only str and PathLike are accepted as items."""
        with pytest.raises(TypeError):
            PathList([1])
        with pytest.raises(TypeError):
            PathList("/data/T1w").append(1)


class TestStrIsOnePath:
    """A str is never split into characters.
    With a plain list, `["a"] + "bc"` fails and `lst += "bc"` adds 'b' and 'c' as 2 items.
    PathList treats a str as ONE path."""

    def test_pathlist_plus_str(self):
        pl = PathList("/data/T1w") + "/data/FLAIR"
        assert list(pl) == [Path("/data/T1w"), Path("/data/FLAIR")]

    def test_str_plus_pathlist(self):
        pl = "/data/FLAIR" + PathList("/data/T1w")
        assert list(pl) == [Path("/data/FLAIR"), Path("/data/T1w")]

    def test_iadd(self):
        pl = PathList("/data/T1w")
        pl += "/data/FLAIR"
        assert list(pl) == [Path("/data/T1w"), Path("/data/FLAIR")]

    def test_extend(self):
        pl = PathList("/data/T1w")
        pl.extend("/data/FLAIR")
        assert list(pl) == [Path("/data/T1w"), Path("/data/FLAIR")]


class TestCompare:
    """Lookups and comparisons accept str as well as Path."""

    def test_in(self):
        pl = PathList(["/data/T1w", "/data/FLAIR"])
        assert "/data/FLAIR"       in     pl
        assert Path("/data/FLAIR") in     pl
        assert "/data/3DT2"        not in pl

    def test_in_non_path_is_false(self):
        """Looking for something that is not a path returns False, it does not raise."""
        assert 3 not in PathList("/data/T1w")

    def test_index(self):
        pl = PathList(["/data/T1w", "/data/FLAIR"])
        assert pl.index("/data/FLAIR") == 1

    def test_remove(self):
        pl = PathList(["/data/T1w", "/data/FLAIR"])
        pl.remove("/data/T1w")
        assert list(pl) == [Path("/data/FLAIR")]

    def test_equal_list(self):
        assert PathList(["/data/T1w", "/data/FLAIR"]) == ["/data/T1w", "/data/FLAIR"]

    def test_equal_tuple(self):
        assert PathList(["/data/T1w", "/data/FLAIR"]) == ("/data/T1w", "/data/FLAIR")

    def test_equal_pathlist(self):
        assert PathList(["/data/T1w", "/data/FLAIR"]) == PathList(["/data/T1w", "/data/FLAIR"])

    def test_not_equal(self):
        pl = PathList(["/data/T1w", "/data/FLAIR"])
        assert pl != ["/data/T1w"]  # different length
        assert pl != [1, 2]         # not paths

    def test_unhashable(self):
        """A PathList is mutable, so like list it cannot be hashed (no use as dict key)."""
        with pytest.raises(TypeError):
            hash(PathList("/data/T1w"))


class TestIndexing:
    """pl[i] gives a Path, pl[a:b] gives a PathList."""

    def test_returns_path(self):
        pl = PathList(["/data/T1w", "/data/FLAIR"])
        assert isinstance(pl[0], Path)

    def test_negative(self):
        pl = PathList(["/data/T1w", "/data/FLAIR"])
        assert pl[-1] == Path("/data/FLAIR")

    def test_slice_returns_pathlist(self):
        pl = PathList(["/data/T1w", "/data/FLAIR", "/data/3DT2"])
        assert isinstance(pl[1:], PathList)
        assert pl[::-1] == ["/data/3DT2", "/data/FLAIR", "/data/T1w"]


class TestNesting:
    """A PathList can contain groups (nested PathList)."""

    def test_lists_become_groups(self):
        """A list inside the input becomes a nested PathList (a group).
        len() counts the top-level items (2 groups), .count counts all paths (3)."""
        pl = PathList([["/data/T1w", "/data/FLAIR"], ["/data/3DT2"]])
        assert isinstance(pl[0], PathList)
        assert isinstance(pl[1], PathList)
        assert len(pl)  == 2
        assert pl.count == 3

    def test_flat(self):
        """flat() removes the groups."""
        pl = PathList([["/data/T1w", "/data/FLAIR"], ["/data/3DT2"]])
        assert pl.flat() == ["/data/T1w", "/data/FLAIR", "/data/3DT2"]


class TestGdir:
    """gdir(pattern) on the fake session."""

    # Each row: pattern  ->  names of the dirs gdir must return, sorted.
    @pytest.mark.parametrize("pattern, expected_dirs", [
        (BOLD_DIR,       ["S03_BOLD_run1_AP", "S05_BOLD_run2_AP"]),
        (BOLD_REVPE_DIR, ["S04_BOLD_run1_PA", "S06_BOLD_run2_PA"]),
        (r"_MPM_PDw$",   ["S09_MPM_PDw", "S10_MPM_PDw"]),         # S07 S08 `_ND` are excluded by `$`
        (MPM_DIR,        ["S09_MPM_PDw", "S10_MPM_PDw",
                          "S11_MPM_MTw", "S12_MPM_MTw"]),
        (MPM_ND_DIR,     ["S07_MPM_PDw_ND", "S08_MPM_PDw_ND"]),
    ])
    def test_finds_expected_dirs(self, session, pattern, expected_dirs):
        """gdir returns the subdirectories whose name matches `pattern`, sorted by name."""
        found = PathList(session).gdir(pattern)
        assert [p.name for p in found] == expected_dirs

    def test_returns_flat_pathlist(self, session):
        """On 1 dir, gdir returns a flat PathList: Path items, no groups."""
        bold_dir = PathList(session).gdir(BOLD_DIR)
        assert isinstance(bold_dir, PathList)
        assert isinstance(bold_dir[0], Path)
        assert isinstance(bold_dir[1], Path)
        assert len(bold_dir)  == 2
        assert bold_dir.count == 2

    def test_skips_files(self, session):
        """gdir returns only directories: the FILE S99_BOLD_run1_AP matches the pattern but is skipped."""
        found = PathList(session).gdir(ALL_DIR)
        assert [p.name for p in found] == [
            "S02_T1w",
            "S03_BOLD_run1_AP",
            "S04_BOLD_run1_PA",
            "S05_BOLD_run2_AP",
            "S06_BOLD_run2_PA",
            "S07_MPM_PDw_ND",
            "S08_MPM_PDw_ND",
            "S09_MPM_PDw",
            "S10_MPM_PDw",
            "S11_MPM_MTw",
            "S12_MPM_MTw",
        ]  # no S99_BOLD_run1_AP

    def test_nested_keeps_groups(self, session):
        """On a nested PathList, gdir searches inside each group and keeps the groups.
        Input : 2 groups, each containing the session dir.
        Output: 2 groups, each containing the 2 BOLD AP dirs."""
        nested = PathList([[session], [session]])
        found  = nested.gdir(BOLD_DIR)
        assert len(found) == 2
        assert [p.name for p in found[0]] == ["S03_BOLD_run1_AP", "S05_BOLD_run2_AP"]
        assert [p.name for p in found[1]] == ["S03_BOLD_run1_AP", "S05_BOLD_run2_AP"]

    def test_compiled_regex(self, session):
        """gdir accepts a re.Pattern as well as a str."""
        found = PathList(session).gdir(re.compile(BOLD_DIR))
        assert [p.name for p in found] == ["S03_BOLD_run1_AP", "S05_BOLD_run2_AP"]

    def test_no_match_raises(self, session):
        """No matching dir raises FileNotFoundError, with the pattern in the message."""
        with pytest.raises(FileNotFoundError, match="nope"):
            PathList(session).gdir("nope")


class TestGfile:
    """gfile(pattern) on the fake session."""

    def test_one_group_per_dir(self, session):
        """gfile on 2 dirs returns 2 groups: the files of each dir stay together."""
        pdw_dir  = PathList(session).gdir(r"_MPM_PDw$")
        pdw_file = pdw_dir.gfile(NII)

        assert len(pdw_file)  == 2   # 2 groups
        assert pdw_file.count == 12  # 12 files in total
        assert isinstance(pdw_file[0], PathList)
        assert isinstance(pdw_file[1], PathList)

        # group 0: magnitude
        assert [p.name for p in pdw_file[0]] == [
            "S09_MPM_PDw_e1.nii",
            "S09_MPM_PDw_e2.nii",
            "S09_MPM_PDw_e3.nii",
            "S09_MPM_PDw_e4.nii",
            "S09_MPM_PDw_e5.nii",
            "S09_MPM_PDw_e6.nii",
        ]
        # group 1: phase
        assert [p.name for p in pdw_file[1]] == [
            "S10_MPM_PDw_e1_ph.nii",
            "S10_MPM_PDw_e2_ph.nii",
            "S10_MPM_PDw_e3_ph.nii",
            "S10_MPM_PDw_e4_ph.nii",
            "S10_MPM_PDw_e5_ph.nii",
            "S10_MPM_PDw_e6_ph.nii",
        ]

    def test_all_mpm(self, session):
        """Number of .nii files in each distortion-corrected MPM dir."""
        mpm_file = PathList(session).gdir(MPM_DIR).gfile(NII)
        assert [len(group) for group in mpm_file] == [
            6,  # S09_MPM_PDw  magnitude
            6,  # S10_MPM_PDw  phase
            3,  # S11_MPM_MTw  magnitude
            3,  # S12_MPM_MTw  phase
        ]
        assert mpm_file.count == 18

    def test_all_series(self, session):
        """Number of .nii files in every dir of the session."""
        all_file = PathList(session).gdir(ALL_DIR).gfile(NII)
        assert [len(group) for group in all_file] == [
            1,  # S02_T1w
            1,  # S03_BOLD_run1_AP
            1,  # S04_BOLD_run1_PA
            1,  # S05_BOLD_run2_AP
            1,  # S06_BOLD_run2_PA
            6,  # S07_MPM_PDw_ND  magnitude
            6,  # S08_MPM_PDw_ND  phase
            6,  # S09_MPM_PDw     magnitude
            6,  # S10_MPM_PDw     phase
            3,  # S11_MPM_MTw     magnitude
            3,  # S12_MPM_MTw     phase
        ]
        assert all_file.count == 35

    def test_no_match_raises(self, session):
        """A dir without any matching file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            PathList(session).gdir(BOLD_DIR).gfile(r"\.dcm$")


class TestDisplay:
    """repr(), tree() and print()."""

    def test_repr(self):
        assert repr(PathList(["/data/T1w", ["/data/FLAIR"]])) == "PathList(['/data/T1w', ['/data/FLAIR']])"

    def test_tree(self, session):
        """tree() draws all paths like the `tree` command, from their common parent dir."""
        mtw_file = PathList(session).gdir(r"_MPM_MTw$").gfile(NII)
        assert mtw_file.tree().splitlines() == [
            str(session),
            "├── S11_MPM_MTw",
            "│   ├── S11_MPM_MTw_e1.nii",
            "│   ├── S11_MPM_MTw_e2.nii",
            "│   └── S11_MPM_MTw_e3.nii",
            "└── S12_MPM_MTw",
            "    ├── S12_MPM_MTw_e1_ph.nii",
            "    ├── S12_MPM_MTw_e2_ph.nii",
            "    └── S12_MPM_MTw_e3_ph.nii",
        ]

    def test_print(self, session, capsys):
        """print() writes tree() to the terminal."""
        bold_dir = PathList(session).gdir(BOLD_DIR)
        bold_dir.print()
        assert capsys.readouterr().out == bold_dir.tree() + "\n"
