"""PathList as a container: a list of Path (creation, conversion, comparison, indexing, groups, display)."""
import shlex
from pathlib import Path

import pytest

from fake_session import Dir, File

# the thing to test
from cenir.path import PathList


def test_pathlist_exists():
    assert isinstance(PathList, type)


# --- the most used: create, index, groups, display ------------------------------------------------

class TestCreate:
    """PathList(...) : the most basic features."""

    def test_empty(self):
        """PathList() is empty, like list()."""
        pl = PathList()
        assert len(pl)  == 0
        assert list(pl) == []

    # Each row: a way to give 1 path  ->  always the same 1 Path item.
    @pytest.mark.parametrize("path", [
        pytest.param("/data/T1w",       id="str" ),
        pytest.param(Path("/data/T1w"), id="Path"),
    ])
    def test_from_one_path(self, path):
        """A single str or Path gives a PathList of ONE path (a str is not split into characters)."""
        pl = PathList(path)
        assert len(pl) == 1
        assert pl[0]   == Path("/data/T1w")  # == Path(...) also proves it IS a Path: Path("/x") != "/x"

    # Each row: a way to give 2 paths  ->  always the same 2 Path items.
    @pytest.mark.parametrize("paths", [
        pytest.param(["/data/T1w", "/data/FLAIR"],             id="list of str"         ),
        pytest.param([Path("/data/T1w"), Path("/data/FLAIR")], id="list of Path"        ),
        pytest.param(["/data/T1w", Path("/data/FLAIR")],       id="mixed str and Path"  ),
        pytest.param(("/data/T1w", "/data/FLAIR"),             id="tuple"               ),
    ])
    def test_from_two_paths(self, paths):
        """Items given as str or Path, in a list or a tuple, are all stored as pathlib.Path."""
        pl = PathList(paths)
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

    def test_from_pathlist_copies_groups(self):
        """The groups are copied too: changing a group of the copy does not change the original."""
        original = PathList([["/data/sub1/e1"], ["/data/sub2/e1"]])
        copy     = PathList(original)
        copy[0].append("/data/sub1/e2")
        assert original == [["/data/sub1/e1"], ["/data/sub2/e1"]]

    def test_keeps_input_order(self):
        """Items come out in the same order they were given (no sorting at creation)."""
        pl = PathList(["/data/FLAIR", "/data/T1w", "/data/3DT2"])
        assert [p.name for p in pl] == ["FLAIR", "T1w", "3DT2"]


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

    def test_flatten(self):
        """flatten() removes the groups."""
        pl = PathList([["/data/T1w", "/data/FLAIR"], ["/data/3DT2"]])
        assert pl.flatten() == ["/data/T1w", "/data/FLAIR", "/data/3DT2"]

    def test_paths(self):
        """paths(): the same paths as flatten(), as a plain list of Path (not a PathList)."""
        pl    = PathList([["/data/T1w", "/data/FLAIR"], ["/data/3DT2"]])
        paths = pl.paths()
        assert paths == [Path("/data/T1w"), Path("/data/FLAIR"), Path("/data/3DT2")]
        assert type(paths) is list
        assert all(isinstance(path, Path) for path in paths)

    def test_paths_empty(self):
        assert PathList().paths() == []


class TestCheckSingle:
    """check_single(): a PathList of exactly 1 path, or a ValueError that shows what was found."""

    def test_one_path(self):
        assert PathList("/data/dir1/mag.nii").check_single() == ["/data/dir1/mag.nii"]

    def test_one_path_in_a_group(self):
        """The groups do not matter: the result has no group."""
        assert PathList([["/data/dir1/mag.nii"]]).check_single() == ["/data/dir1/mag.nii"]

    def test_gives_a_pathlist(self):
        assert isinstance(PathList("/data/dir1/mag.nii").check_single(), PathList)

    def test_no_path_raises(self):
        with pytest.raises(ValueError, match=r"^expected 1 path, got 0 \(nothing found\?\):\nPathList: empty$"):
            PathList().check_single()

    def test_2_paths_raises(self):
        """The message lists the paths found."""
        with pytest.raises(ValueError, match=r"^expected 1 path, got 2 \(search too broad\?\):") as error:
            PathList(["/data/dir1/mag.nii", "/data/dir2/mag.nii"]).check_single()
        assert "dir1" in str(error.value)
        assert "dir2" in str(error.value)

    def test_name_starts_the_message(self):
        with pytest.raises(ValueError, match=r"^target: expected 1 path, got 0"):
            PathList().check_single("target")


class TestUsedAsAPath:
    """A PathList of 1 path works where a path is expected (os.PathLike)."""

    def test_open_and_path(self, tmp_path):
        """Also with a space in the path: no quotes, unlike in an f-string."""
        file = tmp_path / "my file.txt"
        file.write_text("hello")
        with open(PathList(file)) as stream:
            assert stream.read() == "hello"
        assert Path(PathList(file)) == file

    @pytest.mark.parametrize("paths", [[], ["/data/dir1/mag.nii", "/data/dir2/mag.nii"]], ids=["0 path", "2 paths"])
    def test_not_1_path_raises(self, paths):
        with pytest.raises(TypeError, match=f"only with 1 path, got {len(paths)}"):
            open(PathList(paths))

    def test_path_slash_pathlist(self):
        """1 name: Python gives a Path. Several names: a PathList."""
        one_name  = Path("/data") / PathList("dir1")
        two_names = Path("/data") / PathList(["dir1", "dir2"])
        assert isinstance(one_name , Path    )
        assert isinstance(two_names, PathList)
        assert one_name  == Path("/data/dir1")
        assert two_names == ["/data/dir1", "/data/dir2"]


class TestCommonDir:
    """common_dir(): the deepest dir containing all the paths (the `root` of structure() and tree())."""

    def test_files_of_one_dir(self):
        assert PathList(["/data/dir1/mag.nii", "/data/dir1/pha.nii"]).common_dir() == Path("/data/dir1")

    def test_files_of_2_dirs(self):
        assert PathList(["/data/dir1/mag.nii", "/data/dir2/pha.nii"]).common_dir() == Path("/data")

    def test_one_path_gives_its_parent(self):
        """A path is never its own common dir."""
        assert PathList("/data/dir1/mag.nii").common_dir() == Path("/data/dir1")

    def test_a_path_inside_another(self):
        """The common path is one of the paths: its parent."""
        assert PathList(["/data/dir1", "/data/dir1/mag.nii"]).common_dir() == Path("/data")

    def test_groups_do_not_matter(self):
        assert PathList([["/data/dir1/mag.nii"], ["/data/dir2/pha.nii"]]).common_dir() == Path("/data")

    def test_relative_paths(self):
        assert PathList(["dir1/mag.nii", "dir1/pha.nii"]).common_dir() == Path("dir1")

    def test_empty_gives_none(self):
        assert PathList().common_dir() is None

    def test_relative_and_absolute_mixed_gives_none(self):
        assert PathList(["/data/dir1/mag.nii", "dir1/pha.nii"]).common_dir() is None


class TestDisplay:
    """repr(), tree(), structure() and print()."""

    def test_repr(self):
        assert repr(PathList(["/data/T1w", ["/data/FLAIR"]])) == "PathList(['/data/T1w', ['/data/FLAIR']])"

    @pytest.mark.parametrize(("paths", "text"), [
        ("/data/dir1/mag.nii"                                              , "/data/dir1/mag.nii"),
        (["/data/dir1/e1.nii", "/data/dir1/e2.nii"]                        , "/data/dir1/e1.nii /data/dir1/e2.nii"),
        ([["/data/dir1/e1.nii", "/data/dir1/e2.nii"], "/data/dir2/mag.nii"], "/data/dir1/e1.nii /data/dir1/e2.nii /data/dir2/mag.nii"),
        ([]                                                                , ""),
    ], ids=["1 path", "several", "with a group", "empty"])
    def test_str(self, paths, text):
        """The text in an f-string: the paths, with a space between them."""
        assert f"{PathList(paths)}" == text

    def test_str_with_a_space(self):
        """In an f-string command, each path stays in ONE argument, even inside a word."""
        mag    = PathList("/data/my dir/mag.nii")
        target = PathList("/data/dir1/target.nii")
        assert f"{mag}" == "'/data/my dir/mag.nii'"
        assert shlex.split(f"tool --input {mag} --metric MI[{target},{mag},1]") == [
            "tool",
            "--input" , "/data/my dir/mag.nii",
            "--metric", "MI[/data/dir1/target.nii,/data/my dir/mag.nii,1]",
        ]

    def test_tree(self, session, capsys):
        """tree() prints all paths like the `tree` command, from their common parent dir, with its summary line."""
        mtw_file = PathList(session).gdir(Dir.MTW).gfile(File.NII)
        assert self.tree_lines(mtw_file, capsys) == [
            str(session),
            "├── S15_MPM_MTw",
            "│   ├── S15_MPM_MTw_e1.nii",
            "│   ├── S15_MPM_MTw_e2.nii",
            "│   └── S15_MPM_MTw_e3.nii",
            "└── S16_MPM_MTw",
            "    ├── S16_MPM_MTw_e1_ph.nii",
            "    ├── S16_MPM_MTw_e2_ph.nii",
            "    └── S16_MPM_MTw_e3_ph.nii",
            "",
            "2 directories, 6 files",
        ]

    def test_tree_gives_none(self, capsys):
        """tree() prints, like print(): it gives nothing."""
        assert PathList("/data/T1w.nii").tree() is None

    def test_tree_empty(self, capsys):
        assert self.tree_lines(PathList(), capsys) == ["0 directories, 0 files"]

    def test_tree_one_path(self, capsys):
        """With ONE path, the root is its parent dir (not the path itself) ; singular words."""
        assert self.tree_lines(PathList("/data/T1w.nii"), capsys) == [
            "/data",
            "└── T1w.nii",
            "",
            "0 directories, 1 file",
        ]

    def test_tree_counts_dirs(self, session, capsys):
        """A path that is a dir on disk (e.g. from gdir()) is counted as a directory, even without anything below it."""
        bold_dir = PathList(session).gdir(Dir.BOLD)
        assert self.tree_lines(bold_dir, capsys)[-1] == "2 directories, 0 files"

    def test_tree_ignores_groups(self, session, capsys):
        """tree() is the folder view: the groups are not drawn."""
        mtw_file = PathList(session).gdir(Dir.MTW).gfile(File.NII)
        assert self.tree_lines(mtw_file, capsys) == self.tree_lines(mtw_file.flatten(), capsys)

    def test_tree_duplicates(self, capsys):
        """A path given several times is drawn once, with (x2), and counted once."""
        assert self.tree_lines(PathList(["/data/T1w.nii", "/data/T1w.nii", "/data/T2w.nii"]), capsys) == [
            "/data",
            "├── T1w.nii  (x2)",
            "└── T2w.nii",
            "",
            "0 directories, 2 files",
        ]

    def test_tree_mixed_roots(self, capsys):
        """Relative and absolute paths have no common dir: one tree for each kind, absolute first, ONE summary."""
        assert self.tree_lines(PathList(["data/T1w.nii", "/data/T2w.nii"]), capsys) == [
            "/data",
            "└── T2w.nii",
            "",
            "data",
            "└── T1w.nii",
            "",
            "0 directories, 2 files",
        ]

    def test_tree_max_items(self, capsys):
        """max_items: at most N entries per dir, then '... N more' ; the summary counts the hidden ones too."""
        pl = PathList([f"/data/sub{i}/T1w.nii" for i in range(1, 6)])
        assert self.tree_lines(pl, capsys, max_items=2) == [
            "/data",
            "├── sub1",
            "│   └── T1w.nii",
            "├── sub2",
            "│   └── T1w.nii",
            "└── ... 3 more",
            "",
            "5 directories, 5 files",
        ]

    def test_structure_groups(self, session):
        """structure() shows each group: one line per path, with its index pl[i][j], relative to the root."""
        mtw_file = PathList(session).gdir(Dir.MTW).gfile(File.NII)
        assert mtw_file.structure().splitlines() == [
            "PathList: 2 groups, 6 paths",
            f"root: {session}",
            "[0][0]  S15_MPM_MTw/S15_MPM_MTw_e1.nii",
            "[0][1]  S15_MPM_MTw/S15_MPM_MTw_e2.nii",
            "[0][2]  S15_MPM_MTw/S15_MPM_MTw_e3.nii",
            "[1][0]  S16_MPM_MTw/S16_MPM_MTw_e1_ph.nii",
            "[1][1]  S16_MPM_MTw/S16_MPM_MTw_e2_ph.nii",
            "[1][2]  S16_MPM_MTw/S16_MPM_MTw_e3_ph.nii",
        ]

    def test_structure_flat(self):
        """Without groups: one index per path, aligned."""
        pl = PathList([f"/data/sub{i}" for i in range(11)])
        lines = pl.structure().splitlines()
        assert lines[:3] == ["PathList: 11 paths", "root: /data", "[0]   sub0"]
        assert lines[-1] == "[10]  sub10"

    def test_structure_one_path(self):
        """With ONE path, the root is its parent dir (like tree()) ; singular words."""
        assert PathList("/data/T1w.nii").structure().splitlines() == [
            "PathList: 1 path",
            "root: /data",
            "[0]  T1w.nii",
        ]

    def test_structure_empty(self):
        assert PathList().structure() == "PathList: empty"

    def test_structure_empty_group(self):
        """An empty group (e.g. from gfile(missing_ok=True)) gets one line ; paths and groups side by side are counted as items."""
        pl = PathList(["/data/T1w.nii", [], ["/data/T2w.nii"]])
        assert pl.structure().splitlines() == [
            "PathList: 3 items (2 groups), 2 paths",
            "root: /data",
            "[0]     T1w.nii",
            "[1]     (empty group)",
            "[2][0]  T2w.nii",
        ]

    def test_structure_only_empty_groups(self):
        """No path at all: no root line."""
        assert PathList([[], []]).structure().splitlines() == [
            "PathList: 2 groups, 0 paths",
            "[0]  (empty group)",
            "[1]  (empty group)",
        ]

    def test_structure_duplicates(self):
        """A path given several times is marked (x2) on each of its lines."""
        assert PathList(["/data/T1w.nii", "/data/T2w.nii", "/data/T1w.nii"]).structure().splitlines() == [
            "PathList: 3 paths",
            "root: /data",
            "[0]  T1w.nii  (x2)",
            "[1]  T2w.nii",
            "[2]  T1w.nii  (x2)",
        ]

    def test_structure_mixed_roots(self):
        """Relative and absolute paths: no common root, the paths are written as they are."""
        assert PathList(["data/T1w.nii", "/data/T2w.nii"]).structure().splitlines() == [
            "PathList: 2 paths",
            "[0]  data/T1w.nii",
            "[1]  /data/T2w.nii",
        ]

    def test_structure_max_items(self):
        """max_items: at most N items per group, then the slice of the hidden ones."""
        pl = PathList([["/data/e1.nii", "/data/e2.nii", "/data/e3.nii"], ["/data/e4.nii"]])
        assert pl.structure(max_items=1).splitlines() == [
            "PathList: 2 groups, 4 paths",
            "root: /data",
            "[0][0]   e1.nii",
            "[0][1:]  ... 2 more",
            "[1:]     ... 1 more",
        ]

    @pytest.mark.parametrize(("max_items", "error"), [
        pytest.param("3",  TypeError,  id="str"     ),
        pytest.param(True, TypeError,  id="bool"    ),
        pytest.param(-1,   ValueError, id="negative"),
    ])
    def test_max_items_checked(self, max_items, error):
        pl = PathList("/data/T1w.nii")
        with pytest.raises(error):
            pl.structure(max_items=max_items)
        with pytest.raises(error):
            pl.tree(max_items=max_items)

    def test_print(self, session, capsys):
        """print() writes structure() to the terminal."""
        bold_dir = PathList(session).gdir(Dir.BOLD)
        bold_dir.print(max_items=1)
        assert capsys.readouterr().out == bold_dir.structure(max_items=1) + "\n"

    # --- helper ---

    @staticmethod
    def tree_lines(pl, capsys, **kwargs):
        """What pl.tree(**kwargs) prints, as a list of lines."""
        pl.tree(**kwargs)
        return capsys.readouterr().out.splitlines()


# --- list behaviour: comparison, changes, str -> Path conversion ----------------------------------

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

    def test_in_group(self):
        """A group is found with a list of paths, like a list of lists."""
        pl = PathList([["/data/T1w", "/data/FLAIR"], ["/data/3DT2"]])
        assert ["/data/T1w", "/data/FLAIR"] in     pl
        assert "/data/T1w"                  not in pl  # a path of a group is not a top-level item

    def test_index(self):
        pl = PathList(["/data/T1w", "/data/FLAIR"])
        assert pl.index("/data/FLAIR") == 1

    def test_index_start_stop(self):
        """Like list.index: search only between `start` and `stop`."""
        pl = PathList(["/data/T1w", "/data/FLAIR", "/data/T1w"])
        assert pl.index("/data/T1w", 1) == 2  # from index 1: skips the first one
        with pytest.raises(ValueError, match="is not in list"):
            pl.index("/data/T1w", 1, 2)       # only index 1: FLAIR

    def test_remove(self):
        pl = PathList(["/data/T1w", "/data/FLAIR"])
        pl.remove("/data/T1w")
        assert pl == ["/data/FLAIR"]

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

    def test_not_equal_other_type(self):
        """Compared with something that is not a list of paths: not equal, no error."""
        assert PathList("/data/T1w") != 3

    def test_not_equal_str(self):
        """A PathList is never equal to a str, even with ONE path: like `["/data/T1w"] != "/data/T1w"`."""
        assert PathList("/data/T1w") != "/data/T1w"

    def test_unhashable(self):
        """A PathList is mutable, so like list it cannot be hashed (no use as dict key)."""
        with pytest.raises(TypeError):
            hash(PathList("/data/T1w"))


class TestMutate:
    """Changing a PathList in place, like a list."""

    def test_del_item(self):
        pl = PathList(["/data/T1w", "/data/FLAIR", "/data/3DT2"])
        del pl[0]
        assert pl == ["/data/FLAIR", "/data/3DT2"]

    def test_del_slice(self):
        pl = PathList(["/data/T1w", "/data/FLAIR", "/data/3DT2"])
        del pl[1:]
        assert pl == ["/data/T1w"]

    def test_copy(self):
        """copy() gives a new PathList: changing the copy does not change the original."""
        original = PathList(["/data/T1w", "/data/FLAIR"])
        copy     = original.copy()
        copy.append("/data/3DT2")
        assert isinstance(copy, PathList)
        assert original == ["/data/T1w", "/data/FLAIR"]
        assert copy     == ["/data/T1w", "/data/FLAIR", "/data/3DT2"]

    def test_pop(self):
        pl = PathList(["/data/T1w", "/data/FLAIR"])
        assert pl.pop() == Path("/data/FLAIR")
        assert pl       == ["/data/T1w"]

    def test_reverse(self):
        pl = PathList(["/data/T1w", "/data/FLAIR"])
        pl.reverse()
        assert pl == ["/data/FLAIR", "/data/T1w"]
        assert isinstance(pl[0], Path)

    def test_clear(self):
        pl = PathList(["/data/T1w", "/data/FLAIR"])
        pl.clear()
        assert pl == []

    def test_sort(self):
        """sort() sorts in place, like list.sort(): alphabetical (uppercase before lowercase)."""
        pl = PathList(["/data/T1w", "/data/FLAIR", "/data/3DT2"])
        assert pl.sort() is None
        assert pl == ["/data/3DT2", "/data/FLAIR", "/data/T1w"]
        assert isinstance(pl, PathList)

    def test_sort_reverse_key(self):
        """reverse= and key= work like list.sort(): the key gets each Path."""
        pl = PathList(["/data/sub1/T1w", "/data/sub2/FLAIR"])
        pl.sort(reverse=True)
        assert pl == ["/data/sub2/FLAIR", "/data/sub1/T1w"]
        pl.sort()                            # by full path: /data/sub1 before /data/sub2
        assert pl == ["/data/sub1/T1w", "/data/sub2/FLAIR"]
        pl.sort(key=lambda path: path.name)  # by file name only: FLAIR before T1w
        assert pl == ["/data/sub2/FLAIR", "/data/sub1/T1w"]

    def test_sort_groups(self):
        """With groups: the paths inside each group are sorted, the groups keep their order."""
        pl = PathList([["/data/sub2/e2", "/data/sub2/e1"], ["/data/sub1/e2", "/data/sub1/e1"]])
        pl.sort()
        assert pl == [["/data/sub2/e1", "/data/sub2/e2"], ["/data/sub1/e1", "/data/sub1/e2"]]

    def test_sort_paths_and_groups_raises(self):
        """A path and a group side by side cannot be compared, like [1, "a"].sort()."""
        pl = PathList(["/data/T1w", ["/data/FLAIR"]])
        with pytest.raises(TypeError):
            pl.sort()

    def test_sort_copy_keeps_original(self):
        """Sorting a copy does not change the original, even its groups."""
        original = PathList([["/data/sub1/e2", "/data/sub1/e1"]])
        copy     = original.copy()
        copy.sort()
        assert copy     == [["/data/sub1/e1", "/data/sub1/e2"]]
        assert original == [["/data/sub1/e2", "/data/sub1/e1"]]

    def test_reverse_keeps_held_group(self):
        """reverse() moves the groups, it does not copy them: a group taken before is still in pl."""
        pl    = PathList([["/data/sub1/e1"], ["/data/sub2/e1"]])
        group = pl[0]
        pl.reverse()
        assert pl[-1] is group

    def test_sort_held_group_is_sorted(self):
        """sort() sorts the groups in place: a group taken before is sorted too (it is the same group)."""
        pl    = PathList([["/data/sub1/e2", "/data/sub1/e1"]])
        group = pl[0]
        pl.sort()
        assert group == ["/data/sub1/e1", "/data/sub1/e2"]


class TestConvertToPath:
    """Every way of adding an item converts it to Path."""

    def test_append(self):
        pl = PathList("/data/T1w")
        pl.append("/data/FLAIR")
        assert pl[1] == Path("/data/FLAIR")

    def test_append_group_is_copied(self):
        """An appended group is copied: changing it afterwards does not change the PathList."""
        pl    = PathList()
        group = PathList(["/data/sub1/e1"])
        pl.append(group)
        group.append("/data/sub1/e2")
        assert pl == [["/data/sub1/e1"]]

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
        assert pl == ["/data/T1w", "/data/3DT2", "/data/dwi"]

    def test_non_path_raises(self):
        """Only str and PathLike are accepted as items."""
        with pytest.raises(TypeError):
            PathList([1])
        with pytest.raises(TypeError):
            PathList("/data/T1w").append(1)

    def test_slice_assignment_non_path_raises(self):
        pl = PathList(["/data/T1w", "/data/FLAIR"])
        with pytest.raises(TypeError):
            pl[1:] = [1]


class TestStrIsOnePath:
    """A str is never split into characters.
    With a plain list, `["a"] + "bc"` fails and `lst += "bc"` adds 'b' and 'c' as 2 items.
    PathList treats a str as ONE path."""

    def test_pathlist_plus_str(self):
        pl = PathList("/data/T1w") + "/data/FLAIR"
        assert pl == ["/data/T1w", "/data/FLAIR"]

    def test_str_plus_pathlist(self):
        pl = "/data/FLAIR" + PathList("/data/T1w")
        assert pl == ["/data/FLAIR", "/data/T1w"]

    def test_iadd(self):
        pl = PathList("/data/T1w")
        pl += "/data/FLAIR"
        assert pl == ["/data/T1w", "/data/FLAIR"]

    def test_extend(self):
        pl = PathList("/data/T1w")
        pl.extend("/data/FLAIR")
        assert pl == ["/data/T1w", "/data/FLAIR"]
