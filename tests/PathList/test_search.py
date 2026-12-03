"""PathList.gdir() and .gfile() : search dirs and files by regex, on the fake MRI session (see fake_session.py)."""
import re
from pathlib import Path

import pytest

from fake_session import ALL_DIR, BOLD_DIR, BOLD_REVPE_DIR, MPM_DIR, MPM_ND_DIR, NII, NII_GZ, NIFTI

# the thing to test
from cenir.path import PathList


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
        assert PathList(session).gdir(pattern).name == expected_dirs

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
        assert PathList(session).gdir(ALL_DIR).name == [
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
        assert nested.gdir(BOLD_DIR).name == [
            ["S03_BOLD_run1_AP", "S05_BOLD_run2_AP"],
            ["S03_BOLD_run1_AP", "S05_BOLD_run2_AP"],
        ]

    def test_compiled_regex(self, session):
        """gdir accepts a re.Pattern as well as a str."""
        assert PathList(session).gdir(re.compile(BOLD_DIR)).name == ["S03_BOLD_run1_AP", "S05_BOLD_run2_AP"]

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

        assert pdw_file.name == [
            [   # group 0: magnitude
                "S09_MPM_PDw_e1.nii",
                "S09_MPM_PDw_e2.nii",
                "S09_MPM_PDw_e3.nii",
                "S09_MPM_PDw_e4.nii",
                "S09_MPM_PDw_e5.nii",
                "S09_MPM_PDw_e6.nii",
            ],
            [   # group 1: phase
                "S10_MPM_PDw_e1_ph.nii",
                "S10_MPM_PDw_e2_ph.nii",
                "S10_MPM_PDw_e3_ph.nii",
                "S10_MPM_PDw_e4_ph.nii",
                "S10_MPM_PDw_e5_ph.nii",
                "S10_MPM_PDw_e6_ph.nii",
            ],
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
        """Number of nifti files (.nii and .nii.gz) in every dir of the session."""
        all_file = PathList(session).gdir(ALL_DIR).gfile(NIFTI)
        assert [len(group) for group in all_file] == [
            1,  # S02_T1w           .nii.gz
            1,  # S03_BOLD_run1_AP
            1,  # S04_BOLD_run1_PA
            1,  # S05_BOLD_run2_AP  .nii.gz
            1,  # S06_BOLD_run2_PA  .nii.gz
            6,  # S07_MPM_PDw_ND    magnitude
            6,  # S08_MPM_PDw_ND    phase
            6,  # S09_MPM_PDw       magnitude
            6,  # S10_MPM_PDw       phase
            3,  # S11_MPM_MTw       magnitude
            3,  # S12_MPM_MTw       phase
        ]
        assert all_file.count == 35

    def test_no_match_raises(self, session):
        """A dir without any matching file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            PathList(session).gdir(BOLD_DIR).gfile(r"\.dcm$")


class TestCompressedNifti:
    """Nifti files can be plain `.nii` or compressed `.nii.gz`: the regex decides which are found.
    BOLD run1 (S03, S04) is `.nii`, BOLD run2 (S05, S06) is `.nii.gz`."""

    def test_nii_finds_plain_only(self, session):
        """`\\.nii$` finds S03 `.nii`, but not S05 `.nii.gz`: S05 has no match, so it raises."""
        assert PathList(session / "S03_BOLD_run1_AP").gfile(NII).name == [["S03_BOLD_run1_AP.nii"]]
        with pytest.raises(FileNotFoundError):
            PathList(session / "S05_BOLD_run2_AP").gfile(NII)

    def test_nii_gz_finds_compressed_only(self, session):
        """`\\.nii\\.gz$` finds S05 `.nii.gz`, but not S03 `.nii`: S03 has no match, so it raises."""
        assert PathList(session / "S05_BOLD_run2_AP").gfile(NII_GZ).name == [["S05_BOLD_run2_AP.nii.gz"]]
        with pytest.raises(FileNotFoundError):
            PathList(session / "S03_BOLD_run1_AP").gfile(NII_GZ)

    def test_nifti_finds_both(self, session):
        """`\\.nii(\\.gz)?$` finds both: one group per BOLD dir, whatever the compression."""
        bold_file = PathList(session).gdir(BOLD_DIR).gfile(NIFTI)
        assert bold_file.name == [["S03_BOLD_run1_AP.nii"], ["S05_BOLD_run2_AP.nii.gz"]]

    def test_without_dollar_matches_both(self, session):
        """Pitfall: matching uses re.search, so `\\.nii` without `$` also matches `.nii.gz`."""
        bold_file = PathList(session).gdir(BOLD_DIR).gfile(r"\.nii")
        assert bold_file.name == [["S03_BOLD_run1_AP.nii"], ["S05_BOLD_run2_AP.nii.gz"]]

    def test_json_is_never_matched(self, session):
        """The `.json` sidecar of a compressed series is not matched by the nifti regex."""
        assert PathList(session / "S02_T1w").gfile(NIFTI).name == [["S02_T1w.nii.gz"]]
