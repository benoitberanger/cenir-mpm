"""PathList.gdir() and .gfile() : search dirs and files by regex, on the fake MRI session (see fake_session.py).

    gdir("a")                     dirs matching "a"
    gdir("a", "b")                dirs matching "a", then inside them dirs matching "b"
    gdir(["a", "b"])              dirs matching "a" OR "b"
    gdir("a", n=2)                exactly 2 matches expected, else a SearchWarning
    gdir("a", missing_ok=True)    a dir without any match is fine: no SearchWarning
    gdir("a", on_unexpected=...)  "error": raise a SearchWarning instead of warning ; "ignore": no SearchWarning
    gfile(...)                    the same, but the LAST pattern is for files: one group of files per dir
"""
import re
import warnings
from pathlib import Path

import pytest

from fake_session import Dir, File

# the thing to test
from cenir.path import PathList, SearchWarning


class TestGdir:
    """gdir(pattern) on the fake session."""

    # Each row: pattern  ->  names of the dirs gdir must return, sorted.
    @pytest.mark.parametrize(("pattern", "expected_dirs"), [
        pytest.param(Dir.T1W,        ["S02_T1w"],                              id="Dir.T1W"       ),  # the dir itself, not its subdirs
        pytest.param(Dir.BOLD,       ["S04_BOLD_run1_AP", "S07_BOLD_run2_AP"], id="Dir.BOLD"      ),
        pytest.param(Dir.BOLD_REVPE, ["S05_BOLD_run1_PA", "S08_BOLD_run2_PA"], id="Dir.BOLD_REVPE"),
        pytest.param(Dir.PDW,        ["S12_MPM_PDw", "S13_MPM_PDw"],           id="Dir.PDW"       ),  # S10 S11 `_ND` are excluded by `$`
        pytest.param(Dir.MPM,        ["S12_MPM_PDw", "S13_MPM_PDw",
                                      "S15_MPM_MTw", "S16_MPM_MTw"],           id="Dir.MPM"       ),
        pytest.param(Dir.MPM_ND,     ["S10_MPM_PDw_ND", "S11_MPM_PDw_ND"],     id="Dir.MPM_ND"    ),
    ])
    def test_finds_expected_dirs(self, session, pattern, expected_dirs):
        """gdir returns the subdirectories whose name matches `pattern`, sorted by name."""
        assert PathList(session).gdir(pattern).name == expected_dirs

    def test_returns_flat_pathlist(self, session):
        """On 1 dir, gdir returns a flat PathList: Path items, no groups."""
        bold_dir = PathList(session).gdir(Dir.BOLD)
        assert isinstance(bold_dir, PathList)
        assert isinstance(bold_dir[0], Path)
        assert isinstance(bold_dir[1], Path)
        assert len(bold_dir)  == 2
        assert bold_dir.count == 2

    def test_skips_files(self, session):
        """gdir returns only directories: the FILE S99_BOLD_run1_AP matches the pattern but is skipped."""
        assert PathList(session).gdir(Dir.ALL).name == [
            "S02_T1w",
            "S04_BOLD_run1_AP",
            "S05_BOLD_run1_PA",
            "S07_BOLD_run2_AP",
            "S08_BOLD_run2_PA",
            "S10_MPM_PDw_ND",
            "S11_MPM_PDw_ND",
            "S12_MPM_PDw",
            "S13_MPM_PDw",
            "S15_MPM_MTw",
            "S16_MPM_MTw",
            "S17_b1map_3DREAM",
            "S18_b1map_3DREAM_RefVolt",
            "S19_b1map_3DREAM_relB1",
            "S20_b1map_satTFL",
            "S21_b1map_satTFL",
        ]  # no S99_BOLD_run1_AP

    def test_nested_keeps_groups(self, session):
        """On a nested PathList, gdir searches inside each group and keeps the groups.
        Input : 2 groups, each containing the session dir.
        Output: 2 groups, each containing the 2 BOLD AP dirs."""
        nested = PathList([[session], [session]])
        assert nested.gdir(Dir.BOLD).name == [
            ["S04_BOLD_run1_AP", "S07_BOLD_run2_AP"],
            ["S04_BOLD_run1_AP", "S07_BOLD_run2_AP"],
        ]

    def test_compiled_regex(self, session):
        """gdir accepts a re.Pattern as well as a str."""
        assert PathList(session).gdir(re.compile(Dir.BOLD)).name == ["S04_BOLD_run1_AP", "S07_BOLD_run2_AP"]

    def test_no_match_warns(self, session):
        """No matching dir gives a SearchWarning (with the pattern in the message), and an empty PathList."""
        with pytest.warns(SearchWarning, match="nope"):
            nope_dir = PathList(session).gdir("nope")
        assert nope_dir == []

    def test_missing_dir_raises(self, tmp_path):
        """Searching in a dir that does not exist is an error, not a warning."""
        with pytest.raises(FileNotFoundError):
            PathList(tmp_path / "missing").gdir(Dir.BOLD)


class TestGfile:
    """gfile(pattern) on the fake session."""

    def test_one_group_per_dir(self, session):
        """gfile on 2 dirs returns 2 groups: the files of each dir stay together."""
        pdw_file = PathList(session).gdir(Dir.PDW).gfile(File.NII)

        assert len(pdw_file)  == 2   # 2 groups
        assert pdw_file.count == 12  # 12 files in total
        assert isinstance(pdw_file[0], PathList)
        assert isinstance(pdw_file[1], PathList)

        assert pdw_file.name == [
            [   # group 0: magnitude
                "S12_MPM_PDw_e1.nii",
                "S12_MPM_PDw_e2.nii",
                "S12_MPM_PDw_e3.nii",
                "S12_MPM_PDw_e4.nii",
                "S12_MPM_PDw_e5.nii",
                "S12_MPM_PDw_e6.nii",
            ],
            [   # group 1: phase
                "S13_MPM_PDw_e1_ph.nii",
                "S13_MPM_PDw_e2_ph.nii",
                "S13_MPM_PDw_e3_ph.nii",
                "S13_MPM_PDw_e4_ph.nii",
                "S13_MPM_PDw_e5_ph.nii",
                "S13_MPM_PDw_e6_ph.nii",
            ],
        ]

    def test_all_mpm(self, session):
        """Number of .nii files in each distortion-corrected MPM dir."""
        mpm_file = PathList(session).gdir(Dir.MPM).gfile(File.NII)
        assert [len(group) for group in mpm_file] == [
            6,  # S12_MPM_PDw  magnitude
            6,  # S13_MPM_PDw  phase
            3,  # S15_MPM_MTw  magnitude
            3,  # S16_MPM_MTw  phase
        ]
        assert mpm_file.count == 18

    def test_all_series(self, session):
        """Number of nifti files (.nii and .nii.gz) in every dir of the session."""
        all_file = PathList(session).gdir(Dir.ALL).gfile(File.NIFTI)
        assert [len(group) for group in all_file] == [
            1,  # S02_T1w           .nii.gz
            1,  # S04_BOLD_run1_AP
            1,  # S05_BOLD_run1_PA
            1,  # S07_BOLD_run2_AP  .nii.gz
            1,  # S08_BOLD_run2_PA  .nii.gz
            6,  # S10_MPM_PDw_ND    magnitude
            6,  # S11_MPM_PDw_ND    phase
            6,  # S12_MPM_PDw       magnitude
            6,  # S13_MPM_PDw       phase
            3,  # S15_MPM_MTw       magnitude
            3,  # S16_MPM_MTw       phase
            1,  # S17_b1map_3DREAM
            1,  # S18_b1map_3DREAM_RefVolt
            1,  # S19_b1map_3DREAM_relB1
            1,  # S20_b1map_satTFL
            1,  # S21_b1map_satTFL
        ]
        assert all_file.count == 40

    def test_no_match_warns(self, session):
        """A dir without any matching file gives a SearchWarning, and an empty group: still one group per dir."""
        with pytest.warns(SearchWarning, match="dcm"):
            dcm_file = PathList(session).gdir(Dir.BOLD).gfile(r"\.dcm$")
        assert dcm_file == [[], []]


class TestCompressedNifti:
    """Nifti files can be plain `.nii` or compressed `.nii.gz`: the regex decides which are found.
    BOLD run1 (S04, S05) is `.nii`, BOLD run2 (S07, S08) is `.nii.gz`."""

    def test_nii_finds_plain_only(self, session):
        r"""`\.nii$` finds S04 `.nii`, but not S07 `.nii.gz`: S07 has no match, so it warns."""
        assert PathList(session / "S04_BOLD_run1_AP").gfile(File.NII).name == [["S04_BOLD_run1_AP.nii"]]
        with pytest.warns(SearchWarning):
            PathList(session / "S07_BOLD_run2_AP").gfile(File.NII)

    def test_nii_gz_finds_compressed_only(self, session):
        r"""`\.nii\.gz$` finds S07 `.nii.gz`, but not S04 `.nii`: S04 has no match, so it warns."""
        assert PathList(session / "S07_BOLD_run2_AP").gfile(File.NII_GZ).name == [["S07_BOLD_run2_AP.nii.gz"]]
        with pytest.warns(SearchWarning):
            PathList(session / "S04_BOLD_run1_AP").gfile(File.NII_GZ)

    def test_nifti_finds_both(self, session):
        r"""`\.nii(\.gz)?$` finds both: one group per BOLD dir, whatever the compression."""
        bold_file = PathList(session).gdir(Dir.BOLD).gfile(File.NIFTI)
        assert bold_file.name == [["S04_BOLD_run1_AP.nii"], ["S07_BOLD_run2_AP.nii.gz"]]

    def test_without_dollar_matches_both(self, session):
        r"""Pitfall: matching uses re.search, so `\.nii` without `$` also matches `.nii.gz`."""
        bold_file = PathList(session).gdir(Dir.BOLD).gfile(r"\.nii")
        assert bold_file.name == [["S04_BOLD_run1_AP.nii"], ["S07_BOLD_run2_AP.nii.gz"]]

    def test_json_is_never_matched(self, session):
        """The `.json` sidecar of a compressed series is not matched by the nifti regex."""
        assert PathList(session / "S02_T1w").gfile(File.NIFTI).name == [["S02_T1w.nii.gz"]]


class TestSeveralPatterns:
    """Several patterns = several levels of subdirs: gdir("a", "b") == gdir("a").gdir("b").
    For gfile, the LAST pattern is for files, the ones before are for dirs."""

    def test_gdir_same_as_chained(self, session):
        """gdir(Dir.T1W, Dir.MNI) searches "mni" inside the T1w dir."""
        root = PathList(session)
        assert root.gdir(Dir.T1W, Dir.MNI) == root.gdir(Dir.T1W).gdir(Dir.MNI)
        assert root.gdir(Dir.T1W, Dir.MNI) == [session / "S02_T1w" / "mni"]

    def test_gfile_same_as_chained(self, session):
        """gfile(dir pattern, file pattern) == gdir(dir pattern).gfile(file pattern)."""
        root = PathList(session)
        assert root.gfile(Dir.BOLD, File.NIFTI) == root.gdir(Dir.BOLD).gfile(File.NIFTI)
        assert root.gfile(Dir.BOLD, File.NIFTI).name == [["S04_BOLD_run1_AP.nii"], ["S07_BOLD_run2_AP.nii.gz"]]

    def test_gfile_three_levels(self, session):
        """gfile(Dir.T1W, Dir.MNI, File.NII): the T1w dir, then its "mni" subdir, then the .nii files in it."""
        root = PathList(session)
        assert root.gfile(Dir.T1W, Dir.MNI, File.NII) == root.gdir(Dir.T1W).gdir(Dir.MNI).gfile(File.NII)
        assert root.gfile(Dir.T1W, Dir.MNI, File.NII) == [[session / "S02_T1w" / "mni" / "wS02_T1w.nii"]]

    def test_gfile_stays_in_its_dir(self, session):
        """gfile does not look into subdirs: the files of mni/ and native/ are not found from S02_T1w."""
        assert PathList(session).gfile(Dir.T1W, File.NIFTI).name == [["S02_T1w.nii.gz"]]

    def test_no_match_in_a_dir_level(self, session):
        """No dir matching the first pattern: it warns for that pattern, and there is nothing to search further."""
        with pytest.warns(SearchWarning) as warned:
            found = PathList(session).gdir("nope", Dir.MNI)
        assert found == []
        assert len(warned) == 1
        assert "'nope'" in str(warned[0].message)

    def test_no_pattern_gdir_gives_all_dirs(self, session):
        """gdir() without pattern: every subdir (sorted), like gdir("")."""
        assert PathList(session).gdir() == sorted(path for path in session.iterdir() if path.is_dir())

    def test_no_pattern_gfile_gives_all_files(self, session):
        """gfile() without pattern: every file of each dir, one group per dir."""
        t1w_dir = session / "S02_T1w"
        assert PathList(t1w_dir).gfile() == [sorted(path for path in t1w_dir.iterdir() if path.is_file())]

    def test_no_pattern_warning_says_any_name(self, tmp_path):
        """Without pattern, the warning says so, instead of showing an empty ''."""
        with pytest.warns(SearchWarning, match=r"'' \(any name\) : not the expected number of files"):
            PathList(tmp_path).gfile()  # an empty dir: no file

    def test_no_pattern_missing_ok_no_warning(self, tmp_path):
        """gfile(missing_ok=True): a dir without file gives an empty group, and no warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # any warning would fail the test
            assert PathList(tmp_path).gfile(missing_ok=True) == [[]]


class TestOrList:
    """A list of patterns = OR: a name matching ANY of them is found."""

    def test_gdir_or(self, session):
        bold_dir = PathList(session).gdir([Dir.BOLD, Dir.BOLD_REVPE])
        assert bold_dir.name == ["S04_BOLD_run1_AP", "S05_BOLD_run1_PA", "S07_BOLD_run2_AP", "S08_BOLD_run2_PA"]

    def test_gfile_or(self, session):
        """In one dir, `.nii.gz` OR `.json`: both files of the T1w."""
        assert PathList(session / "S02_T1w").gfile([File.NII_GZ, File.JSON]).name == [["S02_T1w.json", "S02_T1w.nii.gz"]]

    def test_compiled_regex_in_list(self, session):
        """str and re.Pattern can be mixed in the list, and a re.Pattern keeps its flags (here: ignore case)."""
        bold_revpe_lowercase = re.compile(r"_bold_run\d_pa$", re.IGNORECASE)
        bold_dir = PathList(session).gdir([Dir.BOLD, bold_revpe_lowercase])
        assert bold_dir.name == ["S04_BOLD_run1_AP", "S05_BOLD_run1_PA", "S07_BOLD_run2_AP", "S08_BOLD_run2_PA"]

    def test_or_then_level(self, session):
        """A list can be one level among several: the 4 BOLD dirs (AP OR PA), then their nifti file."""
        bold_file = PathList(session).gfile([Dir.BOLD, Dir.BOLD_REVPE], File.NIFTI)
        assert bold_file.name == [
            ["S04_BOLD_run1_AP.nii"   ],
            ["S05_BOLD_run1_PA.nii"   ],
            ["S07_BOLD_run2_AP.nii.gz"],
            ["S08_BOLD_run2_PA.nii.gz"],
        ]

    def test_matching_several_patterns_is_found_once(self, session):
        """S04 and S07 match both Dir.BOLD and "_BOLD_": they are returned once, not twice."""
        bold_dir = PathList(session).gdir([Dir.BOLD, "_BOLD_"])
        assert bold_dir.name == ["S04_BOLD_run1_AP", "S05_BOLD_run1_PA", "S07_BOLD_run2_AP", "S08_BOLD_run2_PA"]

    def test_list_is_not_levels(self, session):
        """Pitfall: the brackets change everything.
            gdir( Dir.T1W, Dir.MNI )    2 levels : "mni" INSIDE the T1w dir
            gdir([Dir.T1W, Dir.MNI])    1 level  : T1w dir OR "mni", side by side (there is no "mni" at the top)"""
        root = PathList(session)
        assert root.gdir( Dir.T1W, Dir.MNI ) == [session / "S02_T1w" / "mni"]
        assert root.gdir([Dir.T1W, Dir.MNI]) == [session / "S02_T1w"]

    def test_or_as_last_level(self, session):
        """In the T1w dir, "native" OR "mni": both subdirs, sorted by name."""
        assert PathList(session).gdir(Dir.T1W, [Dir.NATIVE, Dir.MNI]).name == ["mni", "native"]

    def test_empty_list_raises(self, session):
        with pytest.raises(ValueError, match="empty list of patterns"):
            PathList(session).gdir([])


class TestExpectedNumber:
    """n= : the number of matches expected in each searched dir. Not that number -> SearchWarning.
    Without n: at least 1 match expected. The matches found are always returned."""

    def test_gdir_right_n(self, session, recwarn):
        bold_dir = PathList(session).gdir(Dir.BOLD, n=2)
        assert len(bold_dir) == 2
        assert search_warnings(recwarn) == []  # no warning

    def test_gdir_wrong_n_warns(self, session):
        with pytest.warns(SearchWarning, match=r"number of directories \(n=3\)"):
            bold_dir = PathList(session).gdir(Dir.BOLD, n=3)
        assert len(bold_dir) == 2  # returned anyway

    def test_gfile_n_is_per_dir(self, session, recwarn):
        """For gfile, n is checked in each dir: 6 echoes in S12, and 6 in S13.
        n only checks the LAST pattern: Dir.PDW finds 2 dirs, and that is not compared to n=6."""
        pdw_file = PathList(session).gfile(Dir.PDW, File.NII, n=6)
        assert pdw_file.count == 12
        assert search_warnings(recwarn) == []  # no warning

    def test_gfile_wrong_n_lists_the_dirs(self, session):
        """MPM: PDw dirs have 6 echoes, MTw dirs have 3: n=6 gives ONE warning, listing the 2 MTw dirs only."""
        with pytest.warns(SearchWarning) as warned:
            mpm_file = PathList(session).gfile(Dir.MPM, File.NII, n=6)
        assert len(warned) == 1
        assert str(warned[0].message) == "\n".join([
            r"'\.nii$' : not the expected number of files (n=6) in 2 of 4 searched dirs:",
            f"    3 found in {session / 'S15_MPM_MTw'}",
            f"    3 found in {session / 'S16_MPM_MTw'}",
        ])
        assert mpm_file.count == 6 + 6 + 3 + 3  # returned anyway, the MTw files included

    def test_n_zero(self, session, recwarn):
        """n=0: expect no match (no warning when there is none)."""
        assert PathList(session).gdir("nope", n=0) == []
        assert search_warnings(recwarn) == []

    @pytest.mark.parametrize(("n", "error"), [
        pytest.param(-1,   ValueError, id="negative"),
        pytest.param(2.0,  TypeError,  id="float"   ),
        pytest.param("2",  TypeError,  id="str"     ),
        pytest.param(True, TypeError,  id="bool"    ),
    ])
    def test_invalid_n_raises(self, session, n, error):
        with pytest.raises(error):
            PathList(session).gdir(Dir.BOLD, n=n)


class TestMissingOk:
    """missing_ok=True : a searched dir without any match is fine, no SearchWarning.
    Use it when you know some dirs will not match, e.g. `mni/` exists only in S02_T1w."""

    def test_gdir(self, session, recwarn):
        mni_dir = PathList(session).gdir(Dir.ALL, Dir.MNI, missing_ok=True)
        assert mni_dir == [session / "S02_T1w" / "mni"]
        assert search_warnings(recwarn) == []  # no warning

    def test_gfile_gives_empty_groups(self, session, recwarn):
        """A dir without match still gives its group, empty: still one group per dir."""
        dcm_file = PathList(session).gfile(Dir.BOLD, r"\.dcm$", missing_ok=True)
        assert dcm_file == [[], []]
        assert search_warnings(recwarn) == []  # no warning

    def test_applies_to_every_pattern(self, session, recwarn):
        """missing_ok is for all the patterns, the dir patterns and the last one:
          Dir.MNI   : `mni/` is missing in 15 of the 16 series dirs
          File.JSON : `mni/` has no .json file  ->  its group is empty"""
        mni_json = PathList(session).gfile(Dir.ALL, Dir.MNI, File.JSON, missing_ok=True)
        assert mni_json == [[]]
        assert search_warnings(recwarn) == []  # no warning

    def test_with_n_zero_is_fine(self, session, recwarn):
        """With n, 0 OR n matches are fine: each series dir has 0 or 1 `mni/` subdir, and `mni/` has 1 .nii."""
        mni_file = PathList(session).gfile(Dir.ALL, Dir.MNI, File.NII, n=1, missing_ok=True)
        assert mni_file.name == [["wS02_T1w.nii"]]
        assert search_warnings(recwarn) == []  # no warning

    def test_with_n_other_number_warns(self, session):
        """With n, 0 OR n matches are fine: MTw dirs have 3 echoes, not 0 nor 6, so they still warn."""
        with pytest.warns(SearchWarning, match=r"\(n=6, or 0\) in 2 of 4 searched dirs"):
            PathList(session).gfile(Dir.MPM, File.NII, n=6, missing_ok=True)

    def test_pitfall_hides_typos(self, session, recwarn):
        """Pitfall: missing_ok=True also hides a typo, the result is silently empty.
        Use missing_ok only on patterns you trust, and without it while writing a script."""
        typo_dir = PathList(session).gdir("_MPM_PDW$", missing_ok=True)  # PDW instead of PDw
        assert typo_dir == []
        assert search_warnings(recwarn) == []  # no warning: nothing tells you about the typo

    def test_must_be_bool(self, session):
        with pytest.raises(TypeError):
            PathList(session).gdir(Dir.BOLD, missing_ok="yes")


class TestOnUnexpected:
    """on_unexpected= : what to do when a search does not find the expected number of matches.
        "warn"   (default)  a SearchWarning, the paths found are returned
        "error"             raise a SearchWarning, nothing is returned
        "ignore"            nothing, the paths found are returned
    Any case: "Error" works too."""

    def test_default_is_warn(self, session):
        with pytest.warns(SearchWarning, match="nope"):
            PathList(session).gdir("nope")
        with pytest.warns(SearchWarning, match="nope"):
            PathList(session).gdir("nope", on_unexpected="warn")

    def test_error_raises(self, session):
        """The exception has the same message as the warning (see TestWarningMessage.test_one_dir)."""
        with pytest.raises(SearchWarning) as raised:
            PathList(session).gdir("nope", on_unexpected="error")
        assert str(raised.value) == "\n".join([
            "'nope' : not the expected number of directories (at least 1) in 1 of 1 searched dir:",
            f"    0 found in {session}",
        ])

    def test_error_wrong_n(self, session):
        """MPM: PDw dirs have 6 echoes, MTw dirs have 3: n=6 raises, listing the 2 MTw dirs."""
        with pytest.raises(SearchWarning) as raised:
            PathList(session).gfile(Dir.MPM, File.NII, n=6, on_unexpected="error")
        assert str(raised.value) == "\n".join([
            r"'\.nii$' : not the expected number of files (n=6) in 2 of 4 searched dirs:",
            f"    3 found in {session / 'S15_MPM_MTw'}",
            f"    3 found in {session / 'S16_MPM_MTw'}",
        ])

    def test_error_right_number_returns(self, session):
        """The expected number of matches: no exception, the paths are returned."""
        bold_dir = PathList(session).gdir(Dir.BOLD, n=2, on_unexpected="error")
        assert bold_dir.name == ["S04_BOLD_run1_AP", "S07_BOLD_run2_AP"]

    def test_error_first_wrong_pattern(self, session):
        """2 patterns with a problem (`mni/` missing in 10 dirs, no .json in `mni/`): raises for the first one."""
        with pytest.raises(SearchWarning) as raised:
            PathList(session).gfile(Dir.ALL, Dir.MNI, File.JSON, on_unexpected="error")
        assert str(raised.value).startswith("'^mni$' : ")

    def test_error_with_missing_ok(self, session):
        """What missing_ok accepts is not unexpected: no exception."""
        mni_dir = PathList(session).gdir(Dir.ALL, Dir.MNI, missing_ok=True, on_unexpected="error")
        assert mni_dir == [session / "S02_T1w" / "mni"]

    def test_ignore_returns_without_warning(self, session, recwarn):
        bold_dir = PathList(session).gdir(Dir.BOLD, n=3, on_unexpected="ignore")
        assert len(bold_dir) == 2  # returned anyway
        assert search_warnings(recwarn) == []  # no warning

    def test_ignore_gfile_gives_empty_groups(self, session, recwarn):
        """A dir without match still gives its group, empty: still one group per dir."""
        dcm_file = PathList(session).gfile(Dir.BOLD, r"\.dcm$", on_unexpected="ignore")
        assert dcm_file == [[], []]
        assert search_warnings(recwarn) == []  # no warning

    @pytest.mark.parametrize(("on_unexpected", "error"), [
        pytest.param("raise", ValueError, id="unknown str" ),
        pytest.param("",      ValueError, id="empty str"   ),
        pytest.param(True,    TypeError,  id="bool"        ),
        pytest.param(None,    TypeError,  id="None"        ),
    ])
    def test_invalid_raises(self, session, on_unexpected, error):
        with pytest.raises(error):
            PathList(session).gdir(Dir.BOLD, on_unexpected=on_unexpected)

    @pytest.mark.parametrize("on_unexpected", ["ERROR", "Error"])
    def test_case_insensitive_error(self, session, on_unexpected):
        with pytest.raises(SearchWarning):
            PathList(session).gdir("nope", on_unexpected=on_unexpected)

    @pytest.mark.parametrize("on_unexpected", ["IGNORE", "Ignore"])
    def test_case_insensitive_ignore(self, session, recwarn, on_unexpected):
        bold_dir = PathList(session).gdir(Dir.BOLD, n=3, on_unexpected=on_unexpected)
        assert len(bold_dir) == 2  # returned anyway
        assert search_warnings(recwarn) == []  # no warning

    def test_case_insensitive_warn(self, session):
        with pytest.warns(SearchWarning, match="nope"):
            PathList(session).gdir("nope", on_unexpected="WARN")


class TestWarningMessage:
    """ONE SearchWarning per pattern, listing all the searched dirs without the expected number of matches."""

    def test_one_warning_listing_the_dirs(self, session):
        """Only S02_T1w has a `mni/` subdir: the 15 other series dirs are listed in ONE warning."""
        with pytest.warns(SearchWarning) as warned:
            mni_dir = PathList(session).gdir(Dir.ALL, Dir.MNI)
        assert mni_dir == [session / "S02_T1w" / "mni"]  # found anyway
        assert len(warned) == 1
        assert str(warned[0].message) == "\n".join([
            "'^mni$' : not the expected number of directories (at least 1) in 15 of 16 searched dirs:",
            f"    0 found in {session / 'S04_BOLD_run1_AP'}",
            f"    0 found in {session / 'S05_BOLD_run1_PA'}",
            f"    0 found in {session / 'S07_BOLD_run2_AP'}",
            f"    0 found in {session / 'S08_BOLD_run2_PA'}",
            f"    0 found in {session / 'S10_MPM_PDw_ND'}",
            f"    0 found in {session / 'S11_MPM_PDw_ND'}",
            f"    0 found in {session / 'S12_MPM_PDw'}",
            f"    0 found in {session / 'S13_MPM_PDw'}",
            f"    0 found in {session / 'S15_MPM_MTw'}",
            f"    0 found in {session / 'S16_MPM_MTw'}",
            f"    0 found in {session / 'S17_b1map_3DREAM'}",
            f"    0 found in {session / 'S18_b1map_3DREAM_RefVolt'}",
            f"    0 found in {session / 'S19_b1map_3DREAM_relB1'}",
            f"    0 found in {session / 'S20_b1map_satTFL'}",
            f"    0 found in {session / 'S21_b1map_satTFL'}",
        ])  # no S02_T1w: it has a `mni/` subdir

    def test_one_dir(self, session):
        """With one searched dir, the message says "1 searched dir"."""
        with pytest.warns(SearchWarning) as warned:
            PathList(session).gdir("nope")
        assert str(warned[0].message) == "\n".join([
            "'nope' : not the expected number of directories (at least 1) in 1 of 1 searched dir:",
            f"    0 found in {session}",
        ])

    def test_chained_warns_the_same(self, session):
        """gdir(Dir.ALL, Dir.MNI) and gdir(Dir.ALL).gdir(Dir.MNI) give the same warning."""
        with pytest.warns(SearchWarning) as warned_levels:
            PathList(session).gdir(Dir.ALL, Dir.MNI)
        with pytest.warns(SearchWarning) as warned_chained:
            PathList(session).gdir(Dir.ALL).gdir(Dir.MNI)
        assert str(warned_levels[0].message) == str(warned_chained[0].message)

    def test_one_warning_per_wrong_pattern(self, session):
        """2 patterns with a problem -> 2 warnings, in the order of the patterns.
        `mni/` is missing in 10 series dirs ; then, in S02_T1w/mni/, there is no .json file."""
        with pytest.warns(SearchWarning) as warned:
            PathList(session).gfile(Dir.ALL, Dir.MNI, File.JSON)
        assert len(warned) == 2
        assert str(warned[0].message).startswith("'^mni$' : ")
        assert str(warned[1].message).startswith(r"'\.json$' : ")

    def test_counts_dirs_in_every_group(self, session):
        """On a nested PathList, the dirs of all the groups are counted, and listed, in ONE warning."""
        with pytest.warns(SearchWarning) as warned:
            PathList([[session], [session / "S02_T1w"]]).gdir("nope")
        assert len(warned) == 1
        assert "in 2 of 2 searched dirs" in str(warned[0].message)

    def test_or_list(self, session):
        """A list of patterns is shown with OR between them."""
        with pytest.warns(SearchWarning) as warned:
            PathList(session).gdir(["nope", "nada"])
        assert str(warned[0].message).startswith("'nope' OR 'nada' : not the expected number of directories")

    def test_warning_points_to_the_caller(self, session):
        """The warning shows the line of the user's script, not a line inside PathList."""
        with pytest.warns(SearchWarning) as warned:
            PathList(session).gdir("nope")
        assert warned[0].filename == __file__


# --- helpers --------------------------------------------------------------------------------------

def search_warnings(recwarn):
    """Only the SearchWarning caught by `recwarn`, not the other warnings (e.g. a DeprecationWarning from Python).
    So "no SearchWarning" tests do not fail because of an unrelated warning."""
    return [warning for warning in recwarn if issubclass(warning.category, SearchWarning)]
