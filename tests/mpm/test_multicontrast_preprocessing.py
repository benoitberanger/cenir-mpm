"""MultiContrastPreprocessing: every echo of every contrast, denoised, registered onto a target contrast.

The engine (what runs again, logs, errors, print) is tested in tests/workflow: here, only what is specific to this workflow.
"""
from pathlib import Path

import pytest

# the thing to test
from cenir.mpm  import JSPqMTContrast, MagPhaseContainer, MultiContrastContainer, MultiContrastPreprocessing
from cenir.path import PathList


# --- inputs --------------------------------------------------------------------------------------

class TestPaths:

    def test_inputs(self, tmp_path):
        files   = make_files()
        preproc = MultiContrastPreprocessing(files=files, target="mt0", work_dir=tmp_path / "work")
        assert preproc.files    is files
        assert preproc.target   is JSPqMTContrast.mt0
        assert preproc.work_dir == [tmp_path / "work"]

    def test_target_as_enum_member(self, tmp_path):
        preproc = MultiContrastPreprocessing(files=make_files(), target=JSPqMTContrast.pdw, work_dir=tmp_path / "work")
        assert preproc.target is JSPqMTContrast.pdw

    def test_nothing_written_by_init(self, tmp_path):
        make_preproc(tmp_path)
        assert not (tmp_path / "work").exists()


class TestValidation:

    def test_target_not_a_contrast_raises(self, tmp_path):
        with pytest.raises(ValueError, match=r"target 'mt1' is not a contrast of JSPqMTContrast: \['mt0', 'mtw', 'pdw', 't1w'\]"):
            make_preproc(tmp_path, target="mt1")


# --- the steps ------------------------------------------------------------------------------------

def test_no_step_yet(tmp_path):
    assert make_preproc(tmp_path).steps() == []


def test_name(tmp_path):
    assert make_preproc(tmp_path                  ).name == "multicontrast"
    assert make_preproc(tmp_path, name="jspqmt_c9").name == "jspqmt_c9"


def test_header(tmp_path):
    """The lines under the title in structure(): the inputs."""
    assert make_preproc(tmp_path).header() == [
        "contrasts: JSPqMTContrast, 4 contrasts, 7 echoes",
        "  mt0: 2 echoes",
        "  mtw: 1 echoes",
        "  pdw: 2 echoes",
        "  t1w: 2 echoes",
        "target   : mt0",
        f"work_dir : {tmp_path / 'work'}",
    ]


# --- helpers --------------------------------------------------------------------------------------

def make_files() -> MultiContrastContainer[PathList]:
    """JSPqMT on generic paths (nothing on disk): 2 echoes, except mtw (1 echo)."""
    files = MultiContrastContainer(JSPqMTContrast)
    files["mt0"] = MagPhaseContainer(m=PathList(["/data/dir1/mag_e1.nii", "/data/dir1/mag_e2.nii"]),
                                     p=PathList(["/data/dir2/pha_e1.nii", "/data/dir2/pha_e2.nii"]))
    files["mtw"] = MagPhaseContainer(m=PathList(["/data/dir3/mag_e1.nii"]),
                                     p=PathList(["/data/dir4/pha_e1.nii"]))
    files["pdw"] = MagPhaseContainer(m=PathList(["/data/dir5/mag_e1.nii", "/data/dir5/mag_e2.nii"]),
                                     p=PathList(["/data/dir6/pha_e1.nii", "/data/dir6/pha_e2.nii"]))
    files["t1w"] = MagPhaseContainer(m=PathList(["/data/dir7/mag_e1.nii", "/data/dir7/mag_e2.nii"]),
                                     p=PathList(["/data/dir8/pha_e1.nii", "/data/dir8/pha_e2.nii"]))
    return files


def make_preproc(tmp_path: Path, **changes) -> MultiContrastPreprocessing:
    """A MultiContrastPreprocessing on make_files(), target mt0, work dir in tmp_path. `changes`: arguments to change."""
    arguments = dict(files    = make_files(),
                     target   = "mt0",
                     work_dir = tmp_path / "work")
    arguments.update(changes)
    return MultiContrastPreprocessing(**arguments)
