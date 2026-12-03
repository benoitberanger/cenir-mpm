"""Fake MRI session used by the tests: its description, the regex to search it, and the code to write it.

The `session` fixture (in conftest.py) writes it in a temp dir, fresh for each test.
"""
from enum import Enum
from pathlib import Path


# --- fake MRI session, written in a temp dir ----------------------------------------------------
#
#   Notation, like in bash:
#     `.{json,nii}`  -> 2 files per echo: `.json` and `.nii`
#     `_e{1..6}`     -> echoes 1 to 6:    `_e1`, `_e2`, ... `_e6`
#   e.g. `S09_MPM_PDw_e{1..6}.{json,nii}` = 6 echoes x 2 files = 12 files
#
#   `.nii.gz` is a compressed nifti (`dcm2niix -z y`). Here S02, S05 and S06 are compressed,
#   so a session mixes `.nii` and `.nii.gz`, and BOLD run1 (.nii) / run2 (.nii.gz) differ.
#
#   <tmp>/session/
#   ├── S02_T1w/                                   single echo: no `_e1` in the file name
#   │   └── S02_T1w.{json,nii.gz}                  compressed
#   ├── S03_BOLD_run1_AP/
#   │   └── S03_BOLD_run1_AP.{json,nii}
#   ├── S04_BOLD_run1_PA/                          reverse phase encoding of run1
#   │   └── S04_BOLD_run1_PA.{json,nii}
#   ├── S05_BOLD_run2_AP/
#   │   └── S05_BOLD_run2_AP.{json,nii.gz}         compressed
#   ├── S06_BOLD_run2_PA/                          reverse phase encoding of run2
#   │   └── S06_BOLD_run2_PA.{json,nii.gz}         compressed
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


class Nifti(Enum):
    """Nifti file extension of a series: plain, or compressed with gzip (`dcm2niix -z y`)."""
    PLAIN = ".nii"
    GZIP  = ".nii.gz"


# (sequence name, number of echoes, image type, nifti extension)
# Series numbers come from the position in this list, starting at S02 (S01 is the localizer).
SERIES = [
    ("T1w",          1, Image.MAGNITUDE, Nifti.GZIP ),  # S02
    ("BOLD_run1_AP", 1, Image.MAGNITUDE, Nifti.PLAIN),  # S03
    ("BOLD_run1_PA", 1, Image.MAGNITUDE, Nifti.PLAIN),  # S04
    ("BOLD_run2_AP", 1, Image.MAGNITUDE, Nifti.GZIP ),  # S05
    ("BOLD_run2_PA", 1, Image.MAGNITUDE, Nifti.GZIP ),  # S06
    ("MPM_PDw_ND",   6, Image.MAGNITUDE, Nifti.PLAIN),  # S07
    ("MPM_PDw_ND",   6, Image.PHASE    , Nifti.PLAIN),  # S08
    ("MPM_PDw",      6, Image.MAGNITUDE, Nifti.PLAIN),  # S09
    ("MPM_PDw",      6, Image.PHASE    , Nifti.PLAIN),  # S10
    ("MPM_MTw",      3, Image.MAGNITUDE, Nifti.PLAIN),  # S11
    ("MPM_MTw",      3, Image.PHASE    , Nifti.PLAIN),  # S12
]
FIRST_SERIES = 2


# --- regex to search the fake session ------------------------------------------------------------

ALL_DIR        = r"^S\d+_"               # S02 .. S12, and the S99 file (skipped by gdir)
BOLD_DIR       = r"_BOLD_run\d_AP$"      # S03, S05
BOLD_REVPE_DIR = r"_BOLD_run\d_PA$"      # S04, S06
MPM_DIR        = r"_MPM_(PDw|MTw)$"      # S09 S10, S11 S12 : distortion corrected
MPM_ND_DIR     = r"_MPM_(PDw|MTw)_ND$"   # S07 S08          : not corrected
NII            = r"\.nii$"               # .nii    only (not .nii.gz, not .json)
NII_GZ         = r"\.nii\.gz$"           # .nii.gz only
NIFTI          = r"\.nii(\.gz)?$"        # .nii and .nii.gz


# --- write it ------------------------------------------------------------------------------------

def make_session(root: Path) -> Path:
    """Write the fake session tree (empty files) in `root`, and return `root`."""
    for num, (seq, n_echo, image, nifti) in enumerate(SERIES, start=FIRST_SERIES):
        d = root / f"S{num:02d}_{seq}"
        d.mkdir(parents=True)
        for echo in range(1, n_echo + 1):
            echo_suffix = f"_e{echo}" if n_echo > 1 else ""  # single echo: no `_e1`
            stem        = f"{d.name}{echo_suffix}{image.value}"
            (d / f"{stem}{nifti.value}").touch()
            (d / f"{stem}.json"       ).touch()
    (root / "S99_BOLD_run1_AP").touch()
    return root
