"""Path methods and attributes on a PathList: applied on every path, keeping the groups.

    Path gives a Path       ->  PathList     pl.with_suffix(".json"), pl / "anat", pl.parent
    Path gives a value      ->  list         pl.exists(), pl.name, pl.stem
    Path gives many paths   ->  PathList,    pl.glob("*.nii"), pl.iterdir()
                                one group per path
    Path does an action     ->  None         pl.mkdir(parents=True), pl.touch()
"""
import pytest

from fake_session import Dir, File

# the thing to test
from cenir.path import PathList


# --- the most used: name, parent, extension ------------------------------------------------------

class TestNameParent:
    """.name and .parent work like pathlib.Path, on every path of the PathList."""

    def test_name(self):
        pl = PathList(["/data/T1w.nii", "/data/FLAIR.nii.gz"])
        assert pl.name == ["T1w.nii", "FLAIR.nii.gz"]  # a list of str

    def test_parent(self):
        pl = PathList(["/data/sub1/T1w.nii", "/data/sub2/T1w.nii"])
        assert isinstance(pl.parent, PathList)
        assert pl.parent == ["/data/sub1", "/data/sub2"]

    def test_parent_is_repeated(self):
        """One parent per path: 3 files of the same dir give the same parent 3 times (not removed)."""
        pl = PathList(["/data/e1.nii", "/data/e2.nii", "/data/e3.nii"])
        assert pl.parent == ["/data", "/data", "/data"]

    def test_parent_of_parent(self):
        assert PathList("/data/sub1/T1w.nii").parent.parent == ["/data"]

    def test_nested_keeps_groups(self, session):
        """On groups of files, .name and .parent have the same groups."""
        mtw_file = PathList(session).gdir(Dir.MTW).gfile(File.NIFTI)
        assert mtw_file.name == [
            ["S15_MPM_MTw_e1.nii",    "S15_MPM_MTw_e2.nii",    "S15_MPM_MTw_e3.nii"   ],
            ["S16_MPM_MTw_e1_ph.nii", "S16_MPM_MTw_e2_ph.nii", "S16_MPM_MTw_e3_ph.nii"],
        ]
        assert mtw_file.parent == [
            [session / "S15_MPM_MTw", session / "S15_MPM_MTw", session / "S15_MPM_MTw"],
            [session / "S16_MPM_MTw", session / "S16_MPM_MTw", session / "S16_MPM_MTw"],
        ]

    def test_files_back_to_their_dir(self, session):
        """From files back to their dir: take the parent of the first file of each group."""
        mtw_dir  = PathList(session).gdir(Dir.MTW)
        mtw_file = mtw_dir.gfile(File.NIFTI)
        assert PathList(group[0] for group in mtw_file).parent == mtw_dir


class TestExtension:
    """.suffix .stem .with_suffix() .with_stem() work like pathlib.Path, on every path of the PathList.
    Except that `.nii.gz` is ONE extension (pathlib only sees `.gz`)."""

    # Each row: file name  ->  its suffix and its stem.
    @pytest.mark.parametrize("name, suffix, stem", [
        pytest.param("T1w.nii",        ".nii",    "T1w",         id=".nii"                          ),
        pytest.param("T1w.nii.gz",     ".nii.gz", "T1w",         id=".nii.gz is ONE extension"      ),  # pathlib: ".gz", "T1w.nii"
        pytest.param("T1w.json",       ".json",   "T1w",         id=".json"                         ),
        pytest.param("archive.tar.gz", ".gz",     "archive.tar", id=".tar.gz is not nifti: .gz only"),  # only .nii.gz is special, like pathlib here
        pytest.param("S02_T1w",        "",        "S02_T1w",     id="no extension"                  ),  # a dir
    ])
    def test_suffix_and_stem(self, name, suffix, stem):
        pl = PathList(f"/data/{name}")
        assert pl.suffix == [suffix]
        assert pl.stem   == [stem  ]

    # Each row: file name, new suffix  ->  new file name.
    @pytest.mark.parametrize("name, new_suffix, new_name", [
        pytest.param("T1w.nii",    ".json",   "T1w.json",   id=".nii -> .json"          ),
        pytest.param("T1w.nii.gz", ".json",   "T1w.json",   id=".nii.gz -> .json"       ),  # pathlib: "T1w.nii.json"
        pytest.param("T1w.json",   ".nii.gz", "T1w.nii.gz", id=".json -> .nii.gz"       ),
        pytest.param("T1w.nii.gz", ".nii",    "T1w.nii",    id=".nii.gz -> .nii"        ),  # gz -> plain
        pytest.param("T1w.nii.gz", "",        "T1w",        id=".nii.gz -> no extension"),  # "" removes the extension
    ])
    def test_with_suffix(self, name, new_suffix, new_name):
        pl = PathList(f"/data/{name}").with_suffix(new_suffix)
        assert pl == [f"/data/{new_name}"]

    # Each row: file name, new stem  ->  new file name.
    @pytest.mark.parametrize("name, new_stem, new_name", [
        pytest.param("T1w.nii",    "T2w", "T2w.nii",    id=".nii"   ),
        pytest.param("T1w.nii.gz", "T2w", "T2w.nii.gz", id=".nii.gz"),  # pathlib: "T2w.gz"
        pytest.param("T1w.json",   "T2w", "T2w.json",   id=".json"  ),
    ])
    def test_with_stem(self, name, new_stem, new_name):
        pl = PathList(f"/data/{name}").with_stem(new_stem)
        assert pl == [f"/data/{new_name}"]

    def test_with_suffix_returns_pathlist(self):
        pl = PathList(["/data/T1w.nii", "/data/FLAIR.nii.gz"]).with_suffix(".json")
        assert isinstance(pl, PathList)
        assert pl == ["/data/T1w.json", "/data/FLAIR.json"]

    def test_with_suffix_invalid_raises(self):
        """Like pathlib: the new suffix must start with '.'."""
        with pytest.raises(ValueError):
            PathList("/data/T1w.nii").with_suffix("json")

    def test_nested_keeps_groups(self, session):
        """On groups of files, the result has the same groups.
        BOLD run1 (S04) is .nii, BOLD run2 (S07) is .nii.gz."""
        bold_file = PathList(session).gdir(Dir.BOLD).gfile(File.NIFTI)
        assert bold_file.suffix == [[".nii"            ], [".nii.gz"         ]]
        assert bold_file.stem   == [["S04_BOLD_run1_AP"], ["S07_BOLD_run2_AP"]]

    def test_nifti_to_json_sidecar(self, session):
        """Main use: from nifti files (.nii or .nii.gz) to their .json sidecar, which exist."""
        bold_json = PathList(session).gdir(Dir.BOLD).gfile(File.NIFTI).with_suffix(".json")
        assert bold_json.name      == [["S04_BOLD_run1_AP.json"], ["S07_BOLD_run2_AP.json"]]
        assert bold_json.is_file() == [[True                   ], [True                   ]]


# --- by kind of result ------------------------------------------------------------------------------

class TestReturnsValues:
    """Path methods / attributes giving a value -> a list of values, nested like the groups."""

    def test_exists(self, session):
        pl = PathList([session / "S02_T1w", session / "nope"])
        assert pl.exists() == [True, False]

    def test_is_file_is_dir(self, session):
        pl = PathList([session / "S02_T1w", session / "S99_BOLD_run1_AP"])
        assert pl.is_dir()  == [True,  False]
        assert pl.is_file() == [False, True ]

    def test_match(self):
        pl = PathList(["/data/T1w.nii", "/data/T1w.json"])
        assert pl.match("*.nii") == [True, False]

    def test_parts(self):
        pl = PathList(["/data/T1w.nii"])
        assert pl.parts == [("/", "data", "T1w.nii")]

    def test_nested_keeps_groups(self, session):
        """On groups of files, the result has the same groups: here 2 groups of 1 file."""
        bold_file = PathList(session).gdir(Dir.BOLD).gfile(File.NIFTI)
        assert bold_file.is_file() == [[True], [True]]


class TestReturnsPaths:
    """Path methods / attributes giving a Path -> a PathList, with the same groups."""

    def test_joinpath(self):
        pl = PathList(["/data/sub1", "/data/sub2"])
        assert pl.joinpath("anat", "T1w.nii") == ["/data/sub1/anat/T1w.nii", "/data/sub2/anat/T1w.nii"]

    def test_slash(self):
        """`pl / "anat"` works like `path / "anat"`, on every path."""
        pl = PathList(["/data/sub1", "/data/sub2"])
        assert pl / "anat"          == ["/data/sub1/anat",      "/data/sub2/anat"     ]
        assert pl / "anat" / "func" == ["/data/sub1/anat/func", "/data/sub2/anat/func"]

    def test_slash_from_the_left(self):
        """`"/data" / pl` also works, like `"/data" / path`."""
        pl = PathList(["sub1", "sub2"])
        assert "/data" / pl == ["/data/sub1", "/data/sub2"]

    def test_with_name(self):
        pl = PathList(["/data/sub1/T1w.nii", "/data/sub2/T1w.nii"])
        assert pl.with_name("mask.nii") == ["/data/sub1/mask.nii", "/data/sub2/mask.nii"]

    def test_relative_to(self, session):
        pl = PathList(session).gdir(Dir.BOLD)
        assert pl.relative_to(session) == ["S04_BOLD_run1_AP", "S07_BOLD_run2_AP"]

    def test_parents(self):
        """.parents gives one group per path: all its parents, the closest first (like Path)."""
        pl = PathList(["/data/sub1/T1w.nii"])
        assert pl.parents == [["/data/sub1", "/data", "/"]]

    def test_glob(self, session):
        """.glob gives one group per path, sorted (Path.glob gives them in any order)."""
        mtw_dir = PathList(session).gdir(Dir.MTW)
        assert mtw_dir.glob("*_e1*.nii").name == [["S15_MPM_MTw_e1.nii"], ["S16_MPM_MTw_e1_ph.nii"]]

    def test_iterdir(self, session):
        """.iterdir gives files AND dirs, sorted (uppercase before lowercase)."""
        pl = PathList(session / "S02_T1w")
        assert pl.iterdir().name == [["S02_T1w.json", "S02_T1w.nii.gz", "mni", "native"]]


class TestActions:
    """Path methods doing something (mkdir, write_text, ...) -> done on every path, give None."""

    def test_mkdir(self, tmp_path):
        pl = PathList([tmp_path / "sub1" / "anat", tmp_path / "sub2" / "anat"])
        assert pl.mkdir(parents=True) is None
        assert pl.is_dir() == [True, True]

    def test_touch_and_unlink(self, tmp_path):
        pl = PathList([tmp_path / "a.nii", tmp_path / "b.nii"])
        pl.touch()
        assert pl.exists() == [True, True]
        pl.unlink()
        assert pl.exists() == [False, False]

    def test_write_text_read_text(self, tmp_path):
        pl = PathList([tmp_path / "a.txt", tmp_path / "b.txt"])
        pl.write_text("hello")
        assert pl.read_text() == ["hello", "hello"]

    def test_rename(self, tmp_path):
        """.rename gives the new paths, like Path.rename."""
        pl = PathList([tmp_path / "a.nii", tmp_path / "b.nii"])
        pl.touch()
        renamed = pl.with_suffix(".bak")
        assert pl.rename(renamed) == renamed  # one target per path
        assert renamed.exists()   == [True, True]

    def test_symlink_to(self, session, tmp_path):
        """One link per nifti file, pointing to that file: the typical `link the raw data` step."""
        bold_file = PathList(session).gdir(Dir.BOLD).gfile(File.NIFTI).flat()
        links     = tmp_path / PathList(bold_file.name)
        links.symlink_to(bold_file)  # one target per link
        assert links.is_symlink() == [True, True]
        assert links.resolve()    == bold_file.resolve()


class TestArguments:
    """Argument of a Path method on a PathList:
    ONE value     -> the same for all paths
    an Iterable   -> one value per item (same length).
    Inside a group, the rule applies again: ONE value for the whole group, or one value per path."""

    def test_one_value_for_all(self):
        pl = PathList(["/data/T1w.nii", "/data/FLAIR.nii"])
        assert pl.with_suffix(".json") == ["/data/T1w.json", "/data/FLAIR.json"]

    def test_one_value_per_path(self):
        pl = PathList(["/data/T1w.nii", "/data/FLAIR.nii"])
        assert pl.with_suffix([".json", ".nii.gz"]) == ["/data/T1w.json", "/data/FLAIR.nii.gz"]

    def test_str_is_one_value(self):
        """A str is never split into characters: "T2w" is ONE value, not "T", "2", "w"."""
        pl = PathList(["/data/a.nii", "/data/b.nii", "/data/c.nii"])
        assert pl.with_stem("T2w") == ["/data/T2w.nii", "/data/T2w.nii", "/data/T2w.nii"]

    def test_one_value_per_group(self):
        """On groups: one value per group, used for all the paths of that group."""
        pl = PathList([["/data/a1.nii", "/data/a2.nii"], ["/data/b1.nii"]])
        assert pl.with_suffix([".json", ".txt"]) == [["/data/a1.json", "/data/a2.json"], ["/data/b1.txt"]]

    def test_one_value_per_path_in_groups(self):
        """On groups: an Iterable of Iterables, same shape, gives one value per path."""
        pl = PathList([["/data/a1.nii", "/data/a2.nii"], ["/data/b1.nii"]])
        assert pl.with_stem([["x1", "x2"], ["y1"]]) == [["/data/x1.nii", "/data/x2.nii"], ["/data/y1.nii"]]

    def test_wrong_length_raises(self):
        pl = PathList(["/data/T1w.nii", "/data/FLAIR.nii"])
        with pytest.raises(ValueError, match="one per item"):
            pl.with_suffix([".json", ".json", ".json"])  # 3 values for 2 paths

    def test_iterable_for_one_path_raises(self):
        """A path needs ONE value: an Iterable reaching a single path is an error."""
        pl = PathList(["/data/T1w.nii", "/data/FLAIR.nii"])
        with pytest.raises(ValueError, match="ONE value"):
            pl.with_suffix([[".json", ".txt"], ".json"])

    def test_keyword_argument_per_path(self, tmp_path):
        """Keyword arguments follow the same rule."""
        pl = PathList([tmp_path / "exists", tmp_path / "new"])
        (tmp_path / "exists").mkdir()
        pl.mkdir(exist_ok=[True, False])
        assert pl.is_dir() == [True, True]
