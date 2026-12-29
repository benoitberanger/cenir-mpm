"""MagPhaseContainer and MultiContrastContainer: magnitude / phase of one sequence, and one MagPhaseContainer per contrast of a protocol."""
import json
from enum import StrEnum
from pathlib import Path

import pytest

from fake_session import Dir, File

# the thing to test
from cenir.mpm import B1mapContainer, ClassicMPMContrast, JSPqMTContrast, MagPhaseContainer, MultiContrastContainer
from cenir.path import PathList


# --- the predefined enums -------------------------------------------------------------------------

class TestContrastEnums:

    @pytest.mark.parametrize("enum", [JSPqMTContrast, ClassicMPMContrast], ids=lambda enum: enum.__name__)
    def test_docstring_lists_the_contrasts(self, enum):
        """The docstring is written in the source (so the IDE shows it): it must list the members, in order.
        Fails when a member is added, removed or moved without updating the docstring."""
        contrasts = ", ".join(con.value for con in enum)
        assert enum.__doc__.endswith(f" with {len(enum)} contrasts: {contrasts}")


# --- MagPhaseContainer ----------------------------------------------------------------------------

class TestMagPhaseContainer:

    def test_aliases(self):
        """.mag and .magnitude are .m ; .pha and .phase are .p (the same objects)."""
        contrast = MagPhaseContainer(m=PathList("/data/e1.nii"), p=PathList("/data/e1_ph.nii"))
        assert contrast.mag       is contrast.m
        assert contrast.magnitude is contrast.m
        assert contrast.pha       is contrast.p
        assert contrast.phase     is contrast.p

    def test_len_is_the_number_of_echoes(self):
        """With any value that has a length, not only files: e.g. loaded images in a list."""
        contrast = MagPhaseContainer(m=["image_e1", "image_e2", "image_e3"], p=["phase_e1", "phase_e2", "phase_e3"])
        assert len(contrast) == 3

    def test_repr(self):
        contrast = MagPhaseContainer(m=PathList(["/data/e1.nii", "/data/e2.nii"]), p=PathList(["/data/e1_ph.nii", "/data/e2_ph.nii"]))
        assert repr(contrast) == "MagPhaseContainer(m: PathList of 2, p: PathList of 2)"


class TestMagPhaseContainerDisplay:
    """structure() and print(): magnitude and phase side by side, one line per echo."""

    def test_structure_dcm2niix(self, session):
        """2 dirs: the dir of each column once, below its label (relative to the session, the common root) ; then the file names."""
        pdw = load_pdw(session)
        assert pdw.structure().splitlines() == [
            "MagPhaseContainer: 6 echoes",
            f"root: {session}",
            "     magnitude            phase",
            "     S12_MPM_PDw/         S13_MPM_PDw/",
            "[0]  S12_MPM_PDw_e1.nii   S13_MPM_PDw_e1_ph.nii",
            "[1]  S12_MPM_PDw_e2.nii   S13_MPM_PDw_e2_ph.nii",
            "[2]  S12_MPM_PDw_e3.nii   S13_MPM_PDw_e3_ph.nii",
            "[3]  S12_MPM_PDw_e4.nii   S13_MPM_PDw_e4_ph.nii",
            "[4]  S12_MPM_PDw_e5.nii   S13_MPM_PDw_e5_ph.nii",
            "[5]  S12_MPM_PDw_e6.nii   S13_MPM_PDw_e6_ph.nii",
        ]

    def test_structure_bids(self, bids_session):
        """1 dir: the root is the anat dir, where both columns are: no dir line, only the file names."""
        pdw = MagPhaseContainer.from_pathlist(PathList(bids_session).gfile("sub-01", "anat", r"acq-PDw_.*\.nii$"))
        assert pdw.structure().splitlines() == [
            "MagPhaseContainer: 6 echoes",
            f"root: {bids_session / 'sub-01' / 'anat'}",
            "     magnitude                                  phase",
            "[0]  sub-01_acq-PDw_echo-1_part-mag_MEGRE.nii   sub-01_acq-PDw_echo-1_part-phase_MEGRE.nii",
            "[1]  sub-01_acq-PDw_echo-2_part-mag_MEGRE.nii   sub-01_acq-PDw_echo-2_part-phase_MEGRE.nii",
            "[2]  sub-01_acq-PDw_echo-3_part-mag_MEGRE.nii   sub-01_acq-PDw_echo-3_part-phase_MEGRE.nii",
            "[3]  sub-01_acq-PDw_echo-4_part-mag_MEGRE.nii   sub-01_acq-PDw_echo-4_part-phase_MEGRE.nii",
            "[4]  sub-01_acq-PDw_echo-5_part-mag_MEGRE.nii   sub-01_acq-PDw_echo-5_part-phase_MEGRE.nii",
            "[5]  sub-01_acq-PDw_echo-6_part-mag_MEGRE.nii   sub-01_acq-PDw_echo-6_part-phase_MEGRE.nii",
        ]

    def test_structure_empty(self):
        assert MagPhaseContainer(m=PathList(), p=PathList()).structure() == "MagPhaseContainer: empty"

    def test_structure_different_lengths(self):
        """Built by hand, with a missing phase file: '-' on the missing side."""
        contrast = MagPhaseContainer(m=PathList(["/data/dir1/e1.nii", "/data/dir1/e2.nii"]), p=PathList(["/data/dir2/e1_ph.nii"]))
        assert contrast.structure().splitlines() == [
            "MagPhaseContainer: 2 echoes",
            "root: /data",
            "     magnitude   phase",
            "     dir1/       dir2/",
            "[0]  e1.nii      e1_ph.nii",
            "[1]  e2.nii      -",
        ]

    def test_structure_files_in_several_dirs(self):
        """The magnitude files are in 2 subdirs: the column dir is their common dir, the files keep their subdir."""
        contrast = MagPhaseContainer(m=PathList(["/data/dir1/run1/e1.nii", "/data/dir1/run2/e2.nii"]),
                                     p=PathList(["/data/dir2/e1_ph.nii",   "/data/dir2/e2_ph.nii"  ]))
        assert contrast.structure().splitlines() == [
            "MagPhaseContainer: 2 echoes",
            "root: /data",
            "     magnitude     phase",
            "     dir1/         dir2/",
            "[0]  run1/e1.nii   e1_ph.nii",
            "[1]  run2/e2.nii   e2_ph.nii",
        ]

    def test_structure_one_column_in_the_root(self):
        """The magnitude dir IS the root: './' in the dir line."""
        contrast = MagPhaseContainer(m=PathList("/data/e1.nii"), p=PathList("/data/dir2/e1_ph.nii"))
        assert contrast.structure().splitlines() == [
            "MagPhaseContainer: 1 echoes",
            "root: /data",
            "     magnitude   phase",
            "     ./          dir2/",
            "[0]  e1.nii      e1_ph.nii",
        ]

    def test_structure_no_phase(self):
        """Only magnitude files, in ONE dir: it is the root, so no dir line ; '-' in the phase column."""
        contrast = MagPhaseContainer(m=PathList(["/data/dir1/e1.nii", "/data/dir1/e2.nii"]), p=PathList())
        assert contrast.structure().splitlines() == [
            "MagPhaseContainer: 2 echoes",
            "root: /data/dir1",
            "     magnitude   phase",
            "[0]  e1.nii      -",
            "[1]  e2.nii      -",
        ]

    def test_structure_relative_and_absolute_mixed(self):
        """No common dir between a relative and an absolute path: no root, no dir line, the paths as they are."""
        contrast = MagPhaseContainer(m=PathList("/data/dir1/e1.nii"), p=PathList("dir2/e1_ph.nii"))
        assert contrast.structure().splitlines() == [
            "MagPhaseContainer: 1 echoes",
            "     magnitude           phase",
            "[0]  /data/dir1/e1.nii   dir2/e1_ph.nii",
        ]

    def test_structure_not_paths(self):
        """Loaded data (here lists): only the type and the length."""
        images = MagPhaseContainer(m=["image_e1", "image_e2", "image_e3"], p=["phase_e1", "phase_e2", "phase_e3"])
        assert images.structure().splitlines() == [
            "MagPhaseContainer: 3 echoes",
            "m: list of 3",
            "p: list of 3",
        ]

    def test_print(self, session, capsys):
        """print() writes structure() to the terminal."""
        pdw = load_pdw(session)
        pdw.print()
        assert capsys.readouterr().out == pdw.structure() + "\n"


class TestFromPathList:
    """MagPhaseContainer.from_pathlist(): from the 2 groups given by gdir().gfile(), using the JSON sidecars."""

    def test_magnitude_and_phase(self, session):
        pdw = MagPhaseContainer.from_pathlist(PathList(session).gdir(Dir.PDW).gfile(File.NII))
        assert pdw.m.name == ["S12_MPM_PDw_e1.nii",    "S12_MPM_PDw_e2.nii",    "S12_MPM_PDw_e3.nii",
                              "S12_MPM_PDw_e4.nii",    "S12_MPM_PDw_e5.nii",    "S12_MPM_PDw_e6.nii"   ]
        assert pdw.p.name == ["S13_MPM_PDw_e1_ph.nii", "S13_MPM_PDw_e2_ph.nii", "S13_MPM_PDw_e3_ph.nii",
                              "S13_MPM_PDw_e4_ph.nii", "S13_MPM_PDw_e5_ph.nii", "S13_MPM_PDw_e6_ph.nii"]
        assert len(pdw) == 6

    def test_groups_in_any_order(self, session):
        """The phase group first: still found by its JSON ImageType, not by its position."""
        pdw_file = PathList(session).gdir(Dir.PDW).gfile(File.NII)
        swapped  = PathList([pdw_file[1], pdw_file[0]])
        pdw      = MagPhaseContainer.from_pathlist(swapped)
        assert pdw.m.parent.name == ["S12_MPM_PDw"] * 6
        assert pdw.p.parent.name == ["S13_MPM_PDw"] * 6

    def test_nii_gz(self, session):
        """The JSON sidecar of a `.nii.gz` is found too (`.nii.gz` is ONE extension)."""
        pdw_file = PathList(session).gdir(Dir.PDW).gfile(File.NII)
        for path in pdw_file.flatten():
            path.rename(path.with_name(path.name + ".gz"))
        pdw = MagPhaseContainer.from_pathlist(PathList(session).gdir(Dir.PDW).gfile(File.NII_GZ))
        assert pdw.m[0].name == "S12_MPM_PDw_e1.nii.gz"
        assert pdw.p[0].name == "S13_MPM_PDw_e1_ph.nii.gz"

    def test_sorted_by_echo_time(self, session):
        """Echoes are sorted by the JSON EchoTime, not by name. Here the magnitude TE are written in reverse order."""
        pdw_file = PathList(session).gdir(Dir.PDW).gfile(File.NII)
        for echo in range(1, 7):
            sidecar = session / "S12_MPM_PDw" / f"S12_MPM_PDw_e{echo}.json"
            sidecar.write_text(json.dumps({"ImageType": ["ORIGINAL", "PRIMARY", "M", "ND"], "EchoTime": 0.0025 * (7 - echo)}))
        pdw = MagPhaseContainer.from_pathlist(pdw_file)
        assert pdw.m.name == ["S12_MPM_PDw_e6.nii", "S12_MPM_PDw_e5.nii", "S12_MPM_PDw_e4.nii",
                              "S12_MPM_PDw_e3.nii", "S12_MPM_PDw_e2.nii", "S12_MPM_PDw_e1.nii"]
        assert pdw.p.name == ["S13_MPM_PDw_e1_ph.nii", "S13_MPM_PDw_e2_ph.nii", "S13_MPM_PDw_e3_ph.nii",
                              "S13_MPM_PDw_e4_ph.nii", "S13_MPM_PDw_e5_ph.nii", "S13_MPM_PDw_e6_ph.nii"]

    def test_input_not_changed(self, session):
        """.m and .p are copies: sorting them does not change the PathList given."""
        pdw_file = PathList(session).gdir(Dir.PDW).gfile(File.NII)
        original = pdw_file.copy()
        pdw      = MagPhaseContainer.from_pathlist(pdw_file)
        pdw.m.reverse()
        assert pdw_file == original

    def test_flat_pathlist(self, session):
        """Without groups (e.g. after flatten()): the same result, each file is read on its own."""
        pdw_file = PathList(session).gdir(Dir.PDW).gfile(File.NII)
        grouped  = MagPhaseContainer.from_pathlist(pdw_file)
        flat     = MagPhaseContainer.from_pathlist(pdw_file.flatten())
        assert flat.m == grouped.m
        assert flat.p == grouped.p

    def test_bids_one_dir(self, bids_session):
        """BIDS: magnitude and phase in the SAME dir, so ONE group that mixes them."""
        pdw_file = PathList(bids_session).gfile("sub-01", "anat", r"acq-PDw_.*\.nii$")
        assert len(pdw_file) == 1  # one group: the anat dir
        pdw = MagPhaseContainer.from_pathlist(pdw_file)
        assert pdw.m.name == ["sub-01_acq-PDw_echo-1_part-mag_MEGRE.nii",   "sub-01_acq-PDw_echo-2_part-mag_MEGRE.nii",
                              "sub-01_acq-PDw_echo-3_part-mag_MEGRE.nii",   "sub-01_acq-PDw_echo-4_part-mag_MEGRE.nii",
                              "sub-01_acq-PDw_echo-5_part-mag_MEGRE.nii",   "sub-01_acq-PDw_echo-6_part-mag_MEGRE.nii"  ]
        assert pdw.p.name == ["sub-01_acq-PDw_echo-1_part-phase_MEGRE.nii", "sub-01_acq-PDw_echo-2_part-phase_MEGRE.nii",
                              "sub-01_acq-PDw_echo-3_part-phase_MEGRE.nii", "sub-01_acq-PDw_echo-4_part-phase_MEGRE.nii",
                              "sub-01_acq-PDw_echo-5_part-phase_MEGRE.nii", "sub-01_acq-PDw_echo-6_part-phase_MEGRE.nii"]

    def test_no_file_raises(self):
        with pytest.raises(ValueError, match="no file given"):
            MagPhaseContainer.from_pathlist(PathList())

    def test_unknown_image_type_raises(self, session):
        """ImageType[2] is neither 'M' nor 'P'."""
        pdw_file = PathList(session).gdir(Dir.PDW).gfile(File.NII)
        sidecar  = session / "S12_MPM_PDw" / "S12_MPM_PDw_e1.json"
        sidecar.write_text(json.dumps({"ImageType": ["ORIGINAL", "PRIMARY", "X", "ND"], "EchoTime": 0.0025}))
        with pytest.raises(ValueError, match=r"ImageType is 'X', expected 'M' \(magnitude\) or 'P' \(phase\)"):
            MagPhaseContainer.from_pathlist(pdw_file)

    def test_no_phase_raises(self, session):
        """Only the magnitude group (the phase group is empty)."""
        pdw_file = PathList(session).gdir(Dir.PDW).gfile(File.NII)
        with pytest.raises(ValueError, match="no phase file"):
            MagPhaseContainer.from_pathlist(PathList([pdw_file[0], []]))

    def test_no_magnitude_raises(self, session):
        pdw_file = PathList(session).gdir(Dir.PDW).gfile(File.NII)
        with pytest.raises(ValueError, match="no magnitude file"):
            MagPhaseContainer.from_pathlist(pdw_file[1:])

    def test_several_sequences_raises(self, session):
        """PDw and MTw in the same search: echoes 1 2 3 are found twice."""
        mpm_file = PathList(session).gdir(Dir.MPM).gfile(File.NII)
        with pytest.raises(ValueError, match="the same EchoTime twice in the magnitude files"):
            MagPhaseContainer.from_pathlist(mpm_file)

    def test_several_sequences_bids_raises(self, bids_session):
        """BIDS: a regex that finds PDw AND MTw in the anat dir."""
        mpm_file = PathList(bids_session).gfile("sub-01", "anat", r"_MEGRE\.nii$")
        with pytest.raises(ValueError, match="several sequences mixed"):
            MagPhaseContainer.from_pathlist(mpm_file)

    def test_echo_times_differ_raises(self, session):
        """PDw magnitude (6 echoes) with MTw phase (3 echoes)."""
        mixed = PathList(session).gdir([r"^S12_", r"^S16_"]).gfile(File.NII)
        with pytest.raises(ValueError, match="the magnitude and the phase do not have the same echo times"):
            MagPhaseContainer.from_pathlist(mixed)


class TestMagPhaseContainerJson:
    """.json.m and .json.p: the content of the JSON sidecars, one dict per file, in the order of .m and .p."""

    def test_same_order_as_the_files(self, tmp_path):
        """The files are sorted by EchoTime, not by name: here e1.nii is the 2nd echo."""
        (tmp_path / "e1.json"   ).write_text('{"ImageType": ["ORIGINAL", "PRIMARY", "M"], "EchoTime": 0.005 , "EchoNumber": 2}')
        (tmp_path / "e2.json"   ).write_text('{"ImageType": ["ORIGINAL", "PRIMARY", "M"], "EchoTime": 0.0025, "EchoNumber": 1}')
        (tmp_path / "e1_ph.json").write_text('{"ImageType": ["ORIGINAL", "PRIMARY", "P"], "EchoTime": 0.005 , "EchoNumber": 2}')
        (tmp_path / "e2_ph.json").write_text('{"ImageType": ["ORIGINAL", "PRIMARY", "P"], "EchoTime": 0.0025, "EchoNumber": 1}')
        files = PathList([tmp_path / "e1.nii", tmp_path / "e2.nii", tmp_path / "e1_ph.nii", tmp_path / "e2_ph.nii"])
        contrast = MagPhaseContainer.from_pathlist(files)
        assert contrast.m.name == ["e2.nii"   , "e1.nii"   ]
        assert contrast.p.name == ["e2_ph.nii", "e1_ph.nii"]
        assert contrast.json.m == [{"ImageType": ["ORIGINAL", "PRIMARY", "M"], "EchoTime": 0.0025, "EchoNumber": 1},
                                   {"ImageType": ["ORIGINAL", "PRIMARY", "M"], "EchoTime": 0.005 , "EchoNumber": 2}]
        assert contrast.json.p == [{"ImageType": ["ORIGINAL", "PRIMARY", "P"], "EchoTime": 0.0025, "EchoNumber": 1},
                                   {"ImageType": ["ORIGINAL", "PRIMARY", "P"], "EchoTime": 0.005 , "EchoNumber": 2}]

    def test_kept_in_memory(self, tmp_path):
        """The JSON files are not read again: they are deleted here."""
        (tmp_path / "e1.json"   ).write_text('{"ImageType": ["ORIGINAL", "PRIMARY", "M"], "EchoTime": 0.0025, "EchoNumber": 1}')
        (tmp_path / "e1_ph.json").write_text('{"ImageType": ["ORIGINAL", "PRIMARY", "P"], "EchoTime": 0.0025, "EchoNumber": 1}')
        contrast = MagPhaseContainer.from_pathlist(PathList([tmp_path / "e1.nii", tmp_path / "e1_ph.nii"]))
        (tmp_path / "e1.json"   ).unlink()
        (tmp_path / "e1_ph.json").unlink()
        assert contrast.json.m[0]["EchoNumber"] == 1
        assert contrast.json.p[0]["EchoNumber"] == 1

    def test_empty_when_made_by_hand(self):
        """MagPhaseContainer(m=, p=) reads nothing: these files do not exist."""
        contrast = MagPhaseContainer(m=PathList("/data/e1.nii"), p=PathList("/data/e1_ph.nii"))
        assert contrast.json.m == []
        assert contrast.json.p == []

    def test_given(self):
        """The JSON of another container, e.g. the raw files, for the denoised files."""
        raw      = MagPhaseContainer(m=PathList("/data/raw.nii"), p=PathList("/data/raw_ph.nii"))
        denoised = MagPhaseContainer(m=PathList("/data/den.nii"), p=PathList("/data/den_ph.nii"), json=raw.json)
        assert denoised.json is raw.json


# --- MultiContrastContainer -----------------------------------------------------------------------

class TestMultiContrastContainer:

    def test_keys_follow_the_enum(self):
        """One MagPhaseContainer per contrast, in the enum order: 4 for JSPqMT, 3 for classic MPM."""
        assert list(MultiContrastContainer(JSPqMTContrast    )) == ["mt0", "mtw", "pdw", "t1w"]
        assert list(MultiContrastContainer(ClassicMPMContrast)) == ["t1w", "pdw", "mtw"]

    def test_empty_pathlist_by_default(self):
        files = MultiContrastContainer(FakeContrast)
        assert isinstance(files[FakeContrast.pdw].m, PathList)
        assert isinstance(files[FakeContrast.pdw].p, PathList)
        assert len(files[FakeContrast.pdw]) == 0

    def test_empty_factory(self):
        """empty=list: an empty list for each .m and .p, and NOT the same list everywhere."""
        images = MultiContrastContainer(FakeContrast, empty=list)
        assert images[FakeContrast.pdw].m == []
        images[FakeContrast.pdw].m.append("image_e1")
        assert images[FakeContrast.pdw].p == []
        assert images[FakeContrast.mtw].m == []

    def test_str_key(self):
        """A str works like the enum member: the same MagPhaseContainer."""
        files = MultiContrastContainer(FakeContrast)
        assert files["pdw"] is files[FakeContrast.pdw]

    def test_set_with_str_key(self):
        files    = MultiContrastContainer(FakeContrast)
        contrast = MagPhaseContainer(m=PathList("/data/e1.nii"), p=PathList("/data/e1_ph.nii"))
        files["pdw"] = contrast
        assert files[FakeContrast.pdw] is contrast
        assert list(files) == [FakeContrast.pdw, FakeContrast.mtw]  # still the enum members, still in order

    def test_unknown_key_raises(self):
        """A key that is not a contrast of the enum (e.g. a typo): KeyError, listing the valid ones."""
        files = MultiContrastContainer(FakeContrast)
        with pytest.raises(KeyError, match=r"'mt1' is not a contrast of FakeContrast: \['pdw', 'mtw'\]"):
            files["mt1"]
        with pytest.raises(KeyError, match="'mt1' is not a contrast of FakeContrast"):
            files["mt1"] = MagPhaseContainer(m=PathList(), p=PathList())

    def test_value_must_be_a_magphasecontainer(self):
        files = MultiContrastContainer(FakeContrast)
        with pytest.raises(TypeError, match="must be a MagPhaseContainer"):
            files["pdw"] = PathList("/data/e1.nii")

    def test_del_raises(self):
        """The contrasts are fixed by the enum."""
        files = MultiContrastContainer(FakeContrast)
        with pytest.raises(TypeError, match="cannot be removed"):
            del files["pdw"]

    def test_contrasts_must_be_a_strenum(self):
        with pytest.raises(TypeError, match="must be a StrEnum class"):
            MultiContrastContainer(["pdw", "mtw"])

    def test_len(self):
        """The number of contrasts."""
        assert len(MultiContrastContainer(FakeContrast)) == 2

    def test_count(self, session):
        """The total number of echoes: 6 PDw + 3 MTw."""
        files = MultiContrastContainer(FakeContrast)
        files["pdw"] = load_pdw(session)
        files["mtw"] = MagPhaseContainer.from_pathlist(PathList(session).gdir(Dir.MTW).gfile(File.NII))
        assert files.count == 9

    def test_m(self):
        """The magnitude files of all contrasts: one group per contrast, in the enum order."""
        files = MultiContrastContainer(FakeContrast)
        files["mtw"] = MagPhaseContainer(m=PathList(["/data/dir3/e1.nii"                     ]), p=PathList(["/data/dir4/e1_ph.nii"                        ]))
        files["pdw"] = MagPhaseContainer(m=PathList(["/data/dir1/e1.nii", "/data/dir1/e2.nii"]), p=PathList(["/data/dir2/e1_ph.nii", "/data/dir2/e2_ph.nii"]))
        assert files.m == PathList([["/data/dir1/e1.nii", "/data/dir1/e2.nii"], ["/data/dir3/e1.nii"]])

    def test_p(self):
        """The phase files of all contrasts: one group per contrast, in the enum order."""
        files = MultiContrastContainer(FakeContrast)
        files["mtw"] = MagPhaseContainer(m=PathList(["/data/dir3/e1.nii"                     ]), p=PathList(["/data/dir4/e1_ph.nii"                        ]))
        files["pdw"] = MagPhaseContainer(m=PathList(["/data/dir1/e1.nii", "/data/dir1/e2.nii"]), p=PathList(["/data/dir2/e1_ph.nii", "/data/dir2/e2_ph.nii"]))
        assert files.p == PathList([["/data/dir2/e1_ph.nii", "/data/dir2/e2_ph.nii"], ["/data/dir4/e1_ph.nii"]])

    def test_repr(self, session):
        files = MultiContrastContainer(FakeContrast)
        files["pdw"] = load_pdw(session)
        assert repr(files).splitlines() == [
            "MultiContrastContainer(FakeContrast): 2 contrasts, 6 echoes",
            "  pdw : MagPhaseContainer(m: PathList of 6, p: PathList of 6)",
            "  mtw : MagPhaseContainer(m: PathList of 0, p: PathList of 0)",
        ]

    def test_structure(self, session):
        """Every contrast in the enum order, '[pdw]' then its MagPhaseContainer.structure()."""
        files = MultiContrastContainer(FakeContrast)
        files["pdw"] = load_pdw(session)
        assert files.structure().splitlines() == [
            "MultiContrastContainer(FakeContrast): 2 contrasts, 6 echoes",
            "",
            "[pdw] MagPhaseContainer: 6 echoes",
            f"root: {session}",
            "     magnitude            phase",
            "     S12_MPM_PDw/         S13_MPM_PDw/",
            "[0]  S12_MPM_PDw_e1.nii   S13_MPM_PDw_e1_ph.nii",
            "[1]  S12_MPM_PDw_e2.nii   S13_MPM_PDw_e2_ph.nii",
            "[2]  S12_MPM_PDw_e3.nii   S13_MPM_PDw_e3_ph.nii",
            "[3]  S12_MPM_PDw_e4.nii   S13_MPM_PDw_e4_ph.nii",
            "[4]  S12_MPM_PDw_e5.nii   S13_MPM_PDw_e5_ph.nii",
            "[5]  S12_MPM_PDw_e6.nii   S13_MPM_PDw_e6_ph.nii",
            "",
            "[mtw] MagPhaseContainer: empty",
        ]

    def test_print(self, session, capsys):
        files = MultiContrastContainer(FakeContrast)
        files["pdw"] = load_pdw(session)
        files.print()
        assert capsys.readouterr().out == files.structure() + "\n"


# --- B1mapContainer -------------------------------------------------------------------------------

class TestB1mapContainer:

    def test_repr(self):
        b1map = B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList("/data/dir2/field.nii"), scale=1/1000)
        assert repr(b1map) == "B1mapContainer(mag: PathList of 1, field: PathList of 1)"


class TestB1mapContainerDisplay:
    """structure() and print(): the root once, then the magnitude and the field relative to it."""

    def test_structure(self):
        b1map = B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList("/data/dir2/field.nii"), scale=1/1000)
        assert b1map.structure().splitlines() == [
            "B1mapContainer",
            "root : /data",
            "mag  : dir1/mag.nii",
            "field: dir2/field.nii",
        ]

    def test_structure_relative_and_absolute_mixed(self):
        """No common dir: full paths, no root line."""
        b1map = B1mapContainer(mag=PathList("dir1/mag.nii"), field=PathList("/data/dir2/field.nii"), scale=1/1000)
        assert b1map.structure().splitlines() == [
            "B1mapContainer",
            "mag  : dir1/mag.nii",
            "field: /data/dir2/field.nii",
        ]

    def test_print(self, capsys):
        b1map = B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList("/data/dir2/field.nii"), scale=1/1000)
        b1map.print()
        assert capsys.readouterr().out == b1map.structure() + "\n"


class TestB1mapScale:
    """.scale: given, or from the unit of the field, in the ImageComments of its JSON sidecar."""

    @pytest.mark.parametrize(("sidecar", "scale"), [
        ({"ImageComments": "Not for diagnostic use, rel. B1 [0.1 %], TraRefAmpl: 274.5V", "FlipAngle": 60}, 1/1000),  # DZNE: 3DREAM, AFI
        ({"ImageComments": "flip angle map"                                             , "FlipAngle": 80}, 1/800 ),  # Siemens tfl_b1map
        ({"ImageComments": "flip angle map"                                             , "FlipAngle": 60}, 1/600 ),
    ])
    def test_from_the_sidecar(self, tmp_path, sidecar, scale):
        (tmp_path / "field.json").write_text(json.dumps(sidecar))
        b1map = B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList(tmp_path / "field.nii"))
        assert b1map.scale == pytest.approx(scale)

    @pytest.mark.parametrize("sidecar", [
        {"ImageComments": "Transmitter Reference Map (Volt)", "FlipAngle": 60},  # the RefVolt map of the 3DREAM: not the field
        {"FlipAngle": 60},                                                       # no ImageComments
    ])
    def test_unknown_unit_raises(self, tmp_path, sidecar):
        (tmp_path / "field.json").write_text(json.dumps(sidecar))
        with pytest.raises(ValueError, match="unknown unit of the B1 map"):
            B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList(tmp_path / "field.nii"))

    def test_given_is_used(self, tmp_path):
        """A given scale is used as it is, whatever the JSON sidecar says (1/800 here)."""
        (tmp_path / "field.json").write_text('{"ImageComments": "flip angle map", "FlipAngle": 80}')
        b1map = B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList(tmp_path / "field.nii"), scale=1/1000)
        assert b1map.scale == pytest.approx(1/1000)

    @pytest.mark.parametrize("scale", [0, -0.001])
    def test_not_positive_raises(self, scale):
        with pytest.raises(ValueError, match="scale must be > 0"):
            B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList("/data/dir2/field.nii"), scale=scale)


class TestB1mapFiles:
    """.mag and .field, from 2 searches: exactly ONE file in each search, 2 different files. The images are not read."""

    def test_3dream(self, session):
        b1map = B1mapContainer(mag  =PathList(session).gdir(Dir.DREAM_MAG  ).gfile(File.NII),
                               field=PathList(session).gdir(Dir.DREAM_FIELD).gfile(File.NII))
        assert b1map.mag   == [session / "S17_b1map_3DREAM"       / "S17_b1map_3DREAM.nii"      ]
        assert b1map.field == [session / "S19_b1map_3DREAM_relB1" / "S19_b1map_3DREAM_relB1.nii"]
        assert b1map.scale == pytest.approx(1/1000)

    def test_input_not_changed(self, session):
        mag    = PathList(session).gdir(Dir.DREAM_MAG).gfile(File.NII)
        before = mag.structure()
        b1map  = B1mapContainer(mag=mag, field=PathList(session).gdir(Dir.DREAM_FIELD).gfile(File.NII))
        assert mag.structure() == before
        assert b1map.mag is not mag

    def test_no_mag_file_raises(self, session):
        with pytest.raises(ValueError, match="mag: expected 1 path, got 0"):
            B1mapContainer(mag  =PathList(),
                           field=PathList(session).gdir(Dir.DREAM_FIELD).gfile(File.NII))

    def test_no_field_file_raises(self, session):
        with pytest.raises(ValueError, match="field: expected 1 path, got 0"):
            B1mapContainer(mag  =PathList(session).gdir(Dir.DREAM_MAG).gfile(File.NII),
                           field=PathList())

    def test_regex_too_broad_raises(self, session):
        """Dir.DREAM has no `$`: S17_b1map_3DREAM, S18_b1map_3DREAM_RefVolt and S19_b1map_3DREAM_relB1."""
        with pytest.raises(ValueError, match="mag: expected 1 path, got 3"):
            B1mapContainer(mag  =PathList(session).gdir(Dir.DREAM      ).gfile(File.NII),
                           field=PathList(session).gdir(Dir.DREAM_FIELD).gfile(File.NII))

    def test_same_file_raises(self, session):
        with pytest.raises(ValueError, match="mag and field are the same file"):
            B1mapContainer(mag  =PathList(session).gdir(Dir.DREAM_MAG).gfile(File.NII),
                           field=PathList(session).gdir(Dir.DREAM_MAG).gfile(File.NII))


class TestB1mapFromPathList:
    """from_pathlist(files): the magnitude and the field from ONE search, told apart by their JSON sidecars."""

    def test_same_dir_name(self, session):
        """satTFL: the 2 dirs have the same series name, only the number differs."""
        b1map = B1mapContainer.from_pathlist(PathList(session).gdir(Dir.TFL).gfile(File.NII))
        assert b1map.mag   == [session / "S20_b1map_satTFL" / "S20_b1map_satTFL.nii"]
        assert b1map.field == [session / "S21_b1map_satTFL" / "S21_b1map_satTFL.nii"]
        assert b1map.scale == pytest.approx(1/800)

    def test_different_dir_names(self, session):
        """3DREAM: the field has its own series name, `_relB1`."""
        b1map = B1mapContainer.from_pathlist(PathList(session).gdir([Dir.DREAM_MAG, Dir.DREAM_FIELD]).gfile(File.NII))
        assert b1map.mag   == [session / "S17_b1map_3DREAM"       / "S17_b1map_3DREAM.nii"      ]
        assert b1map.field == [session / "S19_b1map_3DREAM_relB1" / "S19_b1map_3DREAM_relB1.nii"]
        assert b1map.scale == pytest.approx(1/1000)

    def test_any_order(self, session):
        mag   = session / "S20_b1map_satTFL" / "S20_b1map_satTFL.nii"
        field = session / "S21_b1map_satTFL" / "S21_b1map_satTFL.nii"
        b1map = B1mapContainer.from_pathlist(PathList([field, mag]))
        assert b1map.mag   == [mag]
        assert b1map.field == [field]

    def test_no_file_raises(self):
        with pytest.raises(ValueError, match=r"expected 1 magnitude and 1 B1\+ field, got 0 and 0"):
            B1mapContainer.from_pathlist(PathList())

    def test_no_field_raises(self, session):
        with pytest.raises(ValueError, match=r"expected 1 magnitude and 1 B1\+ field, got 1 and 0"):
            B1mapContainer.from_pathlist(PathList(session).gdir(Dir.DREAM_MAG).gfile(File.NII))

    def test_no_magnitude_raises(self, session):
        with pytest.raises(ValueError, match=r"expected 1 magnitude and 1 B1\+ field, got 0 and 1"):
            B1mapContainer.from_pathlist(PathList(session).gdir(Dir.DREAM_FIELD).gfile(File.NII))

    def test_regex_too_broad_raises(self, session):
        """Dir.DREAM has no `$`: it also finds the reference voltage, S18_b1map_3DREAM_RefVolt."""
        with pytest.raises(ValueError, match=r"expected 1 magnitude and 1 B1\+ field, got 2 and 1"):
            B1mapContainer.from_pathlist(PathList(session).gdir(Dir.DREAM).gfile(File.NII))


class TestB1mapJson:
    """.json.mag and .json.field: the content of the 2 JSON sidecars, read once, when the container is made."""

    def test_from_2_searches(self, tmp_path):
        (tmp_path / "mag.json"  ).write_text('{"FlipAngle": 80}')
        (tmp_path / "field.json").write_text('{"FlipAngle": 80, "ImageComments": "flip angle map"}')
        b1map = B1mapContainer(mag=PathList(tmp_path / "mag.nii"), field=PathList(tmp_path / "field.nii"))
        assert b1map.json.mag   == {"FlipAngle": 80}
        assert b1map.json.field == {"FlipAngle": 80, "ImageComments": "flip angle map"}

    def test_from_pathlist(self, tmp_path):
        (tmp_path / "mag.json"  ).write_text('{"FlipAngle": 80}')
        (tmp_path / "field.json").write_text('{"FlipAngle": 80, "ImageComments": "flip angle map"}')
        b1map = B1mapContainer.from_pathlist(PathList([tmp_path / "field.nii", tmp_path / "mag.nii"]))
        assert b1map.json.mag   == {"FlipAngle": 80}
        assert b1map.json.field == {"FlipAngle": 80, "ImageComments": "flip angle map"}

    def test_kept_in_memory(self, tmp_path):
        """infer_scale() does not read the JSON file again: it is deleted here."""
        (tmp_path / "field.json").write_text('{"FlipAngle": 80, "ImageComments": "flip angle map"}')
        b1map = B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList(tmp_path / "field.nii"))
        (tmp_path / "field.json").unlink()
        assert b1map.infer_scale() == pytest.approx(1/800)

    def test_no_sidecar_with_a_given_scale(self):
        """The JSON files do not exist: accepted, the scale is known."""
        b1map = B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList("/data/dir2/field.nii"), scale=1/1000)
        assert b1map.json.mag   is None
        assert b1map.json.field is None

    def test_no_sidecar_without_scale_raises(self):
        with pytest.raises(FileNotFoundError, match="/data/dir2/field.nii : no JSON sidecar"):
            B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList("/data/dir2/field.nii"))


# --- helpers --------------------------------------------------------------------------------------

def load_pdw(session: Path) -> MagPhaseContainer[PathList]:
    """The PDw of the fake session: S12 (magnitude) and S13 (phase), 6 echoes."""
    return MagPhaseContainer.from_pathlist(PathList(session).gdir(Dir.PDW).gfile(File.NII))


class FakeContrast(StrEnum):
    """The 2 MPM contrasts of the fake session (fake_session.py): not 3 or 4, to show any enum works."""
    pdw = "pdw"  # S12 (magnitude) S13 (phase), 6 echoes
    mtw = "mtw"  # S15 (magnitude) S16 (phase), 3 echoes
