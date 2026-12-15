"""Path methods and attributes on a PathList: applied on every path, keeping the groups.

    Path gives a Path       ->  PathList     pl.with_suffix(".json"), pl / "anat", pl.parent
    Path gives a value      ->  list         pl.exists(), pl.name, pl.stem
    Path gives many paths   ->  PathList,    pl.glob("*.nii"), pl.iterdir()
                                one group per path
    Path does an action     ->  None         pl.mkdir(parents=True), pl.touch()
"""
import os
from pathlib import Path

import pytest

from fake_session import Dir, File

# the thing to test
from cenir.path import PathList, _pathlist_helpers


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
    @pytest.mark.parametrize(("name", "suffix", "stem"), [
        pytest.param("T1w.nii",        ".nii",    "T1w",         id=".nii"                          ),
        pytest.param("T1w.nii.gz",     ".nii.gz", "T1w",         id=".nii.gz is ONE extension"      ),  # pathlib: ".gz", "T1w.nii"
        pytest.param("T1w.json",       ".json",   "T1w",         id=".json"                         ),
        pytest.param("archive.tar.gz", ".gz",     "archive.tar", id=".tar.gz is not nifti: .gz only"),  # like pathlib
        pytest.param("S02_T1w",        "",        "S02_T1w",     id="no extension"                  ),  # a dir
    ])
    def test_suffix_and_stem(self, name, suffix, stem):
        pl = PathList(f"/data/{name}")
        assert pl.suffix == [suffix]
        assert pl.stem   == [stem  ]

    # Each row: file name, new suffix  ->  new file name.
    @pytest.mark.parametrize(("name", "new_suffix", "new_name"), [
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
    @pytest.mark.parametrize(("name", "new_stem", "new_name"), [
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

    # Each row: an invalid new suffix  ->  ValueError, like pathlib.
    @pytest.mark.parametrize("new_suffix", [
        pytest.param("json", id="no dot"  ),
        pytest.param(".",    id="dot only"),
    ])
    def test_with_suffix_invalid_raises(self, new_suffix):
        """Like pathlib: the new suffix must start with '.', and have something after it."""
        with pytest.raises(ValueError, match="invalid suffix"):
            PathList("/data/T1w.nii").with_suffix(new_suffix)

    def test_name_is_only_nii_gz(self):
        """A file named exactly `.nii.gz` is a hidden file, not an extension alone: like pathlib, suffix `.gz`."""
        pl = PathList("/data/.nii.gz")
        assert pl.suffix == [".gz" ]
        assert pl.stem   == [".nii"]

    def test_suffixes_like_pathlib(self):
        """.suffixes is NOT changed: `.nii.gz` gives 2 suffixes, like pathlib."""
        assert PathList("/data/T1w.nii.gz").suffixes == [[".nii", ".gz"]]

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


class TestAddToName:
    """.add_prefix() .add_to_stem(): not in pathlib, add text to the name of every path (file or dir).
    add_to_stem() adds it BEFORE the extension, and `.nii.gz` is ONE extension."""

    # Each row: name, text  ->  name with the text added.
    @pytest.mark.parametrize(("name", "prefix", "new_name"), [
        pytest.param("T1w.nii",    "sub-01_", "sub-01_T1w.nii",    id=".nii"        ),
        pytest.param("T1w.nii.gz", "sub-01_", "sub-01_T1w.nii.gz", id=".nii.gz"     ),
        pytest.param("anat",       "old_",    "old_anat",          id="no extension"),  # a dir
        pytest.param("T1w.nii",    "",        "T1w.nii",           id="empty text"  ),
    ])
    def test_add_prefix(self, name, prefix, new_name):
        assert PathList(f"/data/{name}").add_prefix(prefix) == [f"/data/{new_name}"]

    @pytest.mark.parametrize(("name", "text", "new_name"), [
        pytest.param("T1w.nii",        "_brain", "T1w_brain.nii",        id=".nii"                 ),
        pytest.param("T1w.nii.gz",     "_brain", "T1w_brain.nii.gz",     id=".nii.gz is ONE ext"   ),  # not T1w.nii_brain.gz
        pytest.param("T1w.json",       "_brain", "T1w_brain.json",       id=".json"                ),
        pytest.param("archive.tar.gz", "_old",   "archive.tar_old.gz",   id=".tar.gz: .gz only"    ),  # like .stem
        pytest.param("S12_MPM_PDw",    "_old",   "S12_MPM_PDw_old",      id="no extension"         ),  # a dir
        pytest.param("run.1",          "_old",   "run_old.1",            id="dot in a dir name"    ),  # `.1` is an extension
    ])
    def test_add_to_stem(self, name, text, new_name):
        assert PathList(f"/data/{name}").add_to_stem(text) == [f"/data/{new_name}"]

    def test_one_value_per_item(self):
        pl = PathList(["/data/T1w.nii", "/data/FLAIR.nii"])
        assert pl.add_to_stem(["_a", "_b"]) == ["/data/T1w_a.nii", "/data/FLAIR_b.nii"]
        assert pl.add_prefix (["a_", "b_"]) == ["/data/a_T1w.nii", "/data/b_FLAIR.nii"]

    def test_groups(self):
        """Groups are kept: one value for all, per group, or per path."""
        pl = PathList([["/data/a1.nii", "/data/a2.nii"], ["/data/b1.nii"]])
        assert pl.add_to_stem("_x"               ) == [["/data/a1_x.nii", "/data/a2_x.nii"], ["/data/b1_x.nii"]]
        assert pl.add_to_stem(["_x", "_y"]       ) == [["/data/a1_x.nii", "/data/a2_x.nii"], ["/data/b1_y.nii"]]
        assert pl.add_prefix ([["1_", "2_"], "3_"]) == [["/data/1_a1.nii", "/data/2_a2.nii"], ["/data/3_b1.nii"]]

    def test_returns_pathlist(self):
        assert isinstance(PathList("/data/T1w.nii").add_prefix ("x_"), PathList)
        assert isinstance(PathList("/data/T1w.nii").add_to_stem("_x"), PathList)

    def test_empty_pathlist(self):
        assert PathList().add_prefix ("x_") == []
        assert PathList().add_to_stem("_x") == []

    @pytest.mark.parametrize("method", ["add_prefix", "add_to_stem"])
    def test_separator_raises(self, method):
        """The text is added to the NAME: a `/` in it would make a new dir -> ValueError, like Path.with_name."""
        with pytest.raises(ValueError, match="Invalid name"):
            getattr(PathList("/data/T1w.nii"), method)("sub/")


# --- by kind of result ------------------------------------------------------------------------------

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

    def test_rglob(self, session):
        """.rglob also looks into subdirs: one group per path, sorted."""
        pl = PathList(session / "S02_T1w")
        assert pl.rglob("*.nii") == [[
            session / "S02_T1w" / "mni"    / "wS02_T1w.nii",
            session / "S02_T1w" / "native" / "c1S02_T1w.nii",
        ]]

    def test_resolve_absolute(self, session, monkeypatch):
        """From relative paths: absolute() adds the current dir, resolve() also removes `..`."""
        monkeypatch.chdir(session)
        pl = PathList(["S02_T1w/../S04_BOLD_run1_AP"])
        assert pl.absolute() == [session / "S02_T1w" / ".." / "S04_BOLD_run1_AP"]
        assert pl.resolve()  == [session.resolve() / "S04_BOLD_run1_AP"]

    def test_readlink(self, session, tmp_path):
        """.readlink gives the target of each symlink."""
        target = session / "S02_T1w" / "S02_T1w.json"
        link   = tmp_path / "link.json"
        link.symlink_to(target)
        assert PathList(link).readlink() == [target]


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

    def test_is_relative_to(self, session):
        pl = PathList([session / "S02_T1w", "/elsewhere"])
        assert pl.is_relative_to(session) == [True, False]

    def test_as_posix(self):
        pl = PathList(["/data/T1w.nii", "/data/FLAIR.nii"])
        assert pl.as_posix() == ["/data/T1w.nii", "/data/FLAIR.nii"]

    def test_samefile(self, session, tmp_path):
        """A symlink and its target are the same file."""
        target = session / "S02_T1w" / "S02_T1w.json"
        link   = tmp_path / "link.json"
        link.symlink_to(target)
        assert PathList([link, target]).samefile(target) == [True, True]

    def test_stat_lstat(self, session, tmp_path):
        """stat() follows the symlink (gives the target), lstat() and stat(follow_symlinks=False) do not."""
        target = session / "S02_T1w" / "S02_T1w.json"
        link   = tmp_path / "link.json"
        link.symlink_to(target)
        pl = PathList(link)
        assert pl.stat()                     [0].st_ino == target.stat().st_ino
        assert pl.lstat()                    [0].st_ino == link.lstat()  .st_ino
        assert pl.stat(follow_symlinks=False)[0].st_ino == link.lstat()  .st_ino

    def test_nested_keeps_groups(self, session):
        """On groups of files, the result has the same groups: here 2 groups of 1 file."""
        bold_file = PathList(session).gdir(Dir.BOLD).gfile(File.NIFTI)
        assert bold_file.is_file() == [[True], [True]]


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

    def test_rmdir(self, tmp_path):
        pl = PathList([tmp_path / "sub1", tmp_path / "sub2"])
        pl.mkdir()
        pl.rmdir()
        assert pl.exists() == [False, False]

    def test_chmod_per_item(self, tmp_path):
        """One mode per file."""
        pl = PathList([tmp_path / "a.nii", tmp_path / "b.nii"])
        pl.touch()
        pl.chmod([0o600, 0o644])
        assert [stat.st_mode & 0o777 for stat in pl.stat()] == [0o600, 0o644]

    def test_write_bytes_read_bytes(self, tmp_path):
        pl = PathList([tmp_path / "a.bin", tmp_path / "b.bin"])
        pl.write_bytes([b"\x00\x01", b"\x02"])  # one value per file
        assert pl.read_bytes() == [b"\x00\x01", b"\x02"]

    def test_hardlink_to(self, session, tmp_path):
        """A hard link is the same file as its target."""
        target = PathList(session / "S02_T1w" / "S02_T1w.json")
        link   = PathList(tmp_path / "link.json")
        link.hardlink_to(target)
        assert link.samefile(target[0]) == [True]
        assert link.is_symlink()        == [False]

    def test_replace(self, tmp_path):
        """.replace gives the new paths, like Path.replace, and overwrites an existing target."""
        pl     = PathList([tmp_path / "a.nii", tmp_path / "b.nii"])
        target = pl.with_suffix(".bak")
        pl    .write_text("new")
        target.write_text("old")
        assert pl.replace(target) == target
        assert target.read_text() == ["new", "new"]
        assert pl.exists()        == [False, False]

    def test_symlink_to(self, session, tmp_path):
        """One link per nifti file, pointing to that file: the typical `link the raw data` step."""
        bold_file = PathList(session).gdir(Dir.BOLD).gfile(File.NIFTI).flatten()
        links     = tmp_path / PathList(bold_file.name)
        links.symlink_to(bold_file)  # one target per link
        assert links.is_symlink() == [True, True]
        assert links.resolve()    == bold_file.resolve()


class TestSymlinkTree:
    """symlink_tree(destination): a working copy of dir trees, with real dirs and one symlink per file.

    PathList(session).symlink_tree(tmp_path / "work")  ->  <tmp>/work/session/, same tree as the session
    """

    def test_returns_the_new_dir(self, session, tmp_path):
        """The copy is `destination / name of the dir`."""
        work = PathList(session).symlink_tree(tmp_path / "work")
        assert isinstance(work, PathList)
        assert work == [tmp_path / "work" / "session"]

    def test_same_tree(self, session, tmp_path):
        """Every dir and file of the session is in the copy, at the same place."""
        work = PathList(session).symlink_tree(tmp_path / "work")[0]
        in_session = sorted(path.relative_to(session) for path in session.rglob("*"))
        in_work    = sorted(path.relative_to(work   ) for path in work   .rglob("*"))
        assert in_work == in_session

    def test_dirs_are_real_dirs(self, session, tmp_path):
        """Dirs are created, not linked: you can write new files in them."""
        work = PathList(session).symlink_tree(tmp_path / "work")[0]
        t1w_dir = PathList([work / "S02_T1w", work / "S02_T1w" / "mni", work / "S02_T1w" / "native"])
        assert t1w_dir.is_dir()     == [True,  True,  True ]
        assert t1w_dir.is_symlink() == [False, False, False]

    def test_files_are_links_to_the_original(self, session, tmp_path):
        work = PathList(session).symlink_tree(tmp_path / "work")[0]
        link = PathList([work / "S02_T1w" / "S02_T1w.nii.gz", work / "S02_T1w" / "mni" / "wS02_T1w.nii", work / "S99_BOLD_run1_AP"])
        assert link.is_symlink() == [True, True, True]
        assert link.readlink()   == [session / "S02_T1w" / "S02_T1w.nii.gz", session / "S02_T1w" / "mni" / "wS02_T1w.nii", session / "S99_BOLD_run1_AP"]

    def test_links_are_absolute(self, session, tmp_path, monkeypatch):
        """Given as a relative path, the source is still linked with absolute paths."""
        monkeypatch.chdir(session.parent)
        work = PathList("session").symlink_tree(tmp_path / "work")[0]
        link = work / "S04_BOLD_run1_AP" / "S04_BOLD_run1_AP.nii"
        assert link.readlink().is_absolute()
        assert link.readlink() == session.resolve() / "S04_BOLD_run1_AP" / "S04_BOLD_run1_AP.nii"

    def test_search_in_the_copy(self, session, tmp_path):
        """The copy is searched like the session: gdir() / gfile() find the same names."""
        work = PathList(session).symlink_tree(tmp_path / "work")
        assert work.gfile(Dir.PDW, File.NII, n=6).name == PathList(session).gfile(Dir.PDW, File.NII, n=6).name

    def test_writing_in_the_copy_leaves_the_source_untouched(self, session, tmp_path):
        work = PathList(session).symlink_tree(tmp_path / "work")[0]
        (work / "derivatives").mkdir()
        (work / "S02_T1w" / "S02_T1w_brain.nii.gz").touch()
        assert (session / "derivatives"                    ).exists() is False
        assert (session / "S02_T1w" / "S02_T1w_brain.nii.gz").exists() is False

    def test_run_again_links_the_new_files(self, session, tmp_path):
        """2nd run, after new data has arrived: no error, the new file is linked."""
        PathList(session).symlink_tree(tmp_path / "work")
        (session / "S02_T1w" / "new.nii").touch()
        work = PathList(session).symlink_tree(tmp_path / "work")[0]
        assert (work / "S02_T1w" / "new.nii").is_symlink()

    def test_run_again_keeps_what_is_there(self, session, tmp_path):
        """A file already at the place of a link is kept as is, never overwritten."""
        work_t1w = tmp_path / "work" / "session" / "S02_T1w"
        work_t1w.mkdir(parents=True)
        (work_t1w / "S02_T1w.json").write_text("my own version")
        PathList(session).symlink_tree(tmp_path / "work")
        assert (work_t1w / "S02_T1w.json").is_symlink() is False
        assert (work_t1w / "S02_T1w.json").read_text()  == "my own version"

    def test_linked_dir_stays_a_link(self, session, tmp_path):
        """A link to a dir, inside the source, is copied as a link: its content is not walked."""
        (session / "T1w_link").symlink_to(session / "S02_T1w", target_is_directory=True)
        work = PathList(session).symlink_tree(tmp_path / "work")[0]
        assert (work / "T1w_link").is_symlink()
        assert (work / "T1w_link").readlink() == session / "T1w_link"
        assert (work / "T1w_link" / "S02_T1w.json").exists()  # through the links: the original file

    def test_several_dirs_in_one_destination(self, session, tmp_path):
        bold_dir = PathList(session).gdir(Dir.BOLD)
        work     = bold_dir.symlink_tree(tmp_path / "work")
        assert work == [tmp_path / "work" / "S04_BOLD_run1_AP", tmp_path / "work" / "S07_BOLD_run2_AP"]
        assert (work / "S04_BOLD_run1_AP.nii")[0].is_symlink()

    def test_destination_as_str(self, session, tmp_path):
        work = PathList(session).gdir(Dir.BOLD).symlink_tree(str(tmp_path / "work"))
        assert work == [tmp_path / "work" / "S04_BOLD_run1_AP", tmp_path / "work" / "S07_BOLD_run2_AP"]
        assert work.is_dir() == [True, True]

    def test_destination_as_path(self, session, tmp_path):
        work = PathList(session).gdir(Dir.BOLD).symlink_tree(tmp_path / "work")
        assert work == [tmp_path / "work" / "S04_BOLD_run1_AP", tmp_path / "work" / "S07_BOLD_run2_AP"]
        assert work.is_dir() == [True, True]

    def test_destination_as_pathlist_of_one_path(self, session, tmp_path):
        """`main_dir / "work"`, with main_dir a PathList of ONE dir: ONE destination for all the dirs."""
        main_dir = PathList(tmp_path)
        work     = PathList(session).gdir(Dir.BOLD).symlink_tree(main_dir / "work")
        assert work == [tmp_path / "work" / "S04_BOLD_run1_AP", tmp_path / "work" / "S07_BOLD_run2_AP"]
        assert work.is_dir() == [True, True]

    def test_destination_as_pathlist_of_several_paths_raises(self, session, tmp_path):
        """ONE destination only: a PathList of 2 paths is refused, nothing is created."""
        bold_dir = PathList(session).gdir(Dir.BOLD)
        with pytest.raises(ValueError, match=r"^symlink_tree\(\) destination: expected 1 path, got 2"):
            bold_dir.symlink_tree(PathList([tmp_path / "run1", tmp_path / "run2"]))
        assert (tmp_path / "run1").exists() is False
        assert (tmp_path / "run2").exists() is False

    def test_groups_are_kept(self, session, tmp_path):
        bold_dir = PathList([[session / "S04_BOLD_run1_AP", session / "S05_BOLD_run1_PA"], [session / "S07_BOLD_run2_AP"]])
        work     = bold_dir.symlink_tree(tmp_path / "work")
        assert work == [
            [tmp_path / "work" / "S04_BOLD_run1_AP", tmp_path / "work" / "S05_BOLD_run1_PA"],
            [tmp_path / "work" / "S07_BOLD_run2_AP"],
        ]
        assert work.is_dir() == [[True, True], [True]]

    def test_same_name_twice_raises(self, session, tmp_path):
        """Two dirs with the same name, in the same destination, would be mixed in one dir: refused, nothing is created."""
        with pytest.raises(ValueError, match="several dirs would be copied in the same place"):
            PathList([session, session]).symlink_tree(tmp_path / "work")
        assert (tmp_path / "work").exists() is False

    def test_destination_inside_the_source_raises(self, session):
        with pytest.raises(ValueError, match="is inside the source"):
            PathList(session).symlink_tree(session / "work")
        assert (session / "work").exists() is False

    def test_file_raises(self, session, tmp_path):
        with pytest.raises(NotADirectoryError):
            PathList(session / "S99_BOLD_run1_AP").symlink_tree(tmp_path / "work")


class TestRun:
    """run(command): a Linux command with all the paths in ONE call (groups removed) ; each=True: one call per path.
    `{}` alone is the paths, `{}` in a word needs ONE path ; without `{}`, the paths are added at the end.
    The command line is printed first ("$ ..."), then the output of the command (capfd / capsys see both)."""

    # --- default: ONE call with all the paths ---

    def test_paths_at_the_end(self, capfd):
        PathList(["/data/a", "/data/b"]).run("echo hello")
        assert capfd.readouterr().out == "$ echo hello /data/a /data/b\nhello /data/a /data/b\n"

    def test_placeholder_alone_is_all_paths(self, capfd):
        PathList(["/a", "/b"]).run("echo start {} end")
        assert self.output(capfd.readouterr().out) == ["start /a /b end"]

    def test_groups_are_flattened_in_one_call(self, capfd):
        PathList([["/a", "/b"], ["/c"]]).run("echo")
        assert capfd.readouterr().out == "$ echo /a /b /c\n/a /b /c\n"

    def test_placeholder_in_a_word_with_several_paths_raises(self):
        with pytest.raises(ValueError, match="use each=True"):
            PathList(["/a", "/b"]).run("cp {} {}.bak")

    def test_placeholder_in_a_word_with_one_path(self, capfd):
        PathList("/a").run("echo {}.bak")
        assert self.output(capfd.readouterr().out) == ["/a.bak"]

    # --- each=True: one call per path ---

    def test_each_one_call_per_path(self, capfd):
        PathList(["/data/a", "/data/b"]).run("echo hello", each=True)
        assert capfd.readouterr().out == ("$ echo hello /data/a\n" "hello /data/a\n"
                                          "$ echo hello /data/b\n" "hello /data/b\n")

    def test_each_placeholder_twice_and_inside_a_word(self, tmp_path):
        files = PathList([tmp_path / "a.txt", tmp_path / "b.txt"])
        files.write_text("x")
        files.run("cp {} {}.bak", each=True)
        assert PathList([tmp_path / "a.txt.bak", tmp_path / "b.txt.bak"]).exists() == [True, True]

    def test_each_groups_in_order(self, capfd):
        PathList([["/a", "/b"], ["/c"]]).run("echo", each=True)
        assert self.output(capfd.readouterr().out) == ["/a", "/b", "/c"]

    def test_log_file(self, tmp_path, capfd):
        """log_file: every command line and its output, also in the file."""
        PathList(["/data/a", "/data/b"]).run("echo hello", each=True, log_file=tmp_path / "run.log")
        assert (tmp_path / "run.log").read_text() == ("$ echo hello /data/a\n" "hello /data/a\n"
                                                      "$ echo hello /data/b\n" "hello /data/b\n")
        assert capfd.readouterr().out             == (tmp_path / "run.log").read_text()  # and in the terminal

    def test_each_failure_is_ignored(self, capfd):
        """`false` exits with 1: no error, and the next paths are still done."""
        PathList(["/a", "/b"]).run(["sh", "-c", "echo $1; false", "_"], each=True)
        assert self.output(capfd.readouterr().out) == ["/a", "/b"]

    def test_each_must_be_bool(self):
        with pytest.raises(TypeError, match="each must be a bool"):
            PathList("/a").run("echo", each="yes")

    # --- both ---

    def test_list_command(self, capfd):
        PathList("/data/a").run(["echo", "two words", "{}"])
        assert self.output(capfd.readouterr().out) == ["two words /data/a"]

    def test_quotes_in_str_command(self, capfd):
        PathList("/data/a").run("printf '%s|%s\\n' 'two words'")
        assert self.output(capfd.readouterr().out) == ["two words|/data/a"]

    def test_path_with_space_is_one_argument(self, capfd):
        PathList(["/data/my dir", "/b"]).run("printf '[%s]\\n'")
        out = capfd.readouterr().out.splitlines()
        assert out == ["$ printf '[%s]\\n' '/data/my dir' /b", "[/data/my dir]", "[/b]"]

    def test_gives_none(self, capfd):
        assert PathList("/data/a").run("true")            is None
        assert PathList("/data/a").run("true", each=True) is None

    def test_unknown_command_raises(self, capfd):
        with pytest.raises(FileNotFoundError):
            PathList("/data/a").run("no_such_command_xyz")

    @pytest.mark.parametrize("command", ["", "   ", []])
    def test_empty_command_raises(self, command):
        with pytest.raises(ValueError, match="needs a command"):
            PathList("/data/a").run(command)

    def test_output_goes_through_sys_stdout(self, capsys):
        """capsys only sees sys.stdout, like the VS Code debug console: the output of the command must be there."""
        PathList("/data/a").run("echo")
        assert capsys.readouterr().out == "$ echo /data/a\n/data/a\n"

    def test_stderr_is_shown(self, capsys):
        PathList("/data/a").run(["sh", "-c", "echo oops >&2", "_"])
        assert self.output(capsys.readouterr().out) == ["oops"]

    @pytest.mark.parametrize("each", [False, True])
    def test_empty_pathlist_runs_nothing(self, capfd, each):
        PathList().run("echo", each=each)
        assert capfd.readouterr().out == ""

    # --- helper ---

    @staticmethod
    def output(out: str) -> list[str]:
        """The lines printed by the command: without the "$ ..." command lines."""
        return [line for line in out.splitlines() if not line.startswith("$")]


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

    def test_empty_pathlist_one_value(self):
        """An empty PathList gives an empty result: ONE value is used for no path."""
        assert PathList().with_suffix(".json") == []

    def test_empty_pathlist_values_raises(self):
        """An empty PathList has 0 items: an Iterable of values must be empty too."""
        with pytest.raises(ValueError, match="one per item"):
            PathList().with_suffix([".json"])

    def test_keyword_argument_per_path(self, tmp_path):
        """Keyword arguments follow the same rule."""
        pl = PathList([tmp_path / "exists", tmp_path / "new"])
        (tmp_path / "exists").mkdir()
        pl.mkdir(exist_ok=[True, False])
        assert pl.is_dir() == [True, True]


# --- the rarely used Path methods: same result as Path, on every path -----------------------------

class TestSameAsPath:
    """Each one-line Path method of PathList gives the same as Path, for each path.
    (test_covers_path.py only checks that they EXIST: here, that each one calls the right Path method.)"""

    # The names of the Path methods and attributes not tested elsewhere.
    @pytest.mark.parametrize("name", [
        "drive", "root", "anchor",                   # parts of the path
        "is_absolute", "is_reserved", "as_uri",      # about the path itself
        "owner", "group",                            # who owns the file
        "is_mount", "is_socket", "is_fifo",          # special kinds of file
        "is_block_device", "is_char_device",         # special kinds of file
    ])
    def test_same_as_path(self, name, tmp_path):
        """pl.<name> == [path.<name> for each path]  (called, if it is a method).
        Different kinds of path, so that e.g. is_fifo() calling Path.is_socket by mistake would fail."""
        file_path = tmp_path / "a.nii"
        fifo_path = tmp_path / "fifo"
        file_path.touch()
        os.mkfifo(fifo_path)
        paths = [
            tmp_path,           # a dir
            file_path,          # a file
            fifo_path,          # a fifo                is_fifo() is True
            Path("/dev/null"),  # a character device    is_char_device() is True
            Path("/"),          # a mount point         is_mount() is True
        ]

        def get(obj):
            value = getattr(obj, name)
            return value() if callable(value) else value

        assert get(PathList(paths)) == [get(path) for path in paths]

    def test_expanduser(self):
        """`~` is replaced by the home directory of the user, in every path."""
        pl = PathList(["~/data", "/data"])
        assert pl.expanduser() == [Path("~/data").expanduser(), Path("/data")]

    def test_help_shows_path_doc(self):
        """help(PathList.exists) explains the method: the docstring of Path.exists is copied, after 2 lines:
        what is done, and what the PathList method gives."""
        assert PathList.exists.__doc__.startswith("On every path: Path.exists()\n"
                                                  "Gives a list[bool]: one value per path, nested like the groups.\n\n"
                                                  "Whether this path exists.")
        assert PathList.name  .__doc__.startswith("On every path: Path.name\n")  # a property: no ()
        no_doc = [name for name in dir(Path)
                  if not name.startswith("_") and hasattr(PathList, name) and not getattr(PathList, name).__doc__]
        assert no_doc == []

    # Each row: a method of each kind  ->  its "Gives" line in help()
    @pytest.mark.parametrize(("name", "gives"), [
        pytest.param("exists", "Gives a list[bool]: one value per path, nested like the groups.",       id="value"  ),
        pytest.param("parent", "Gives a PathList: one path per path, with the same groups.",            id="path"   ),
        pytest.param("glob",   "Gives a PathList: one group of paths per path (sorted).",               id="groups" ),
        pytest.param("parents","Gives a PathList: one group of paths per path (closest parent first).", id="parents"),
        pytest.param("mkdir",  "Gives None: the action is done on every path.",                         id="action" ),
    ])
    def test_help_says_what_it_gives(self, name, gives):
        """The 2nd line of help(PathList.<name>) says what the PathList method gives."""
        assert getattr(PathList, name).__doc__.splitlines()[1] == gives

    def test_help_gives_line_everywhere(self):
        """Every Path method of PathList has its "Gives" line."""
        without = [name for name in dir(Path)
                   if not name.startswith("_") and hasattr(PathList, name)
                   and not getattr(PathList, name).__doc__.splitlines()[1].startswith("Gives ")]
        assert without == []

    def test_help_unknown_annotation_raises(self):
        """A new method with a return annotation that _gives() does not know: TypeError, so it is not forgotten."""
        with pytest.raises(TypeError, match="add it to _gives"):
            _pathlist_helpers._gives("new_method", "dict[str, int]")
