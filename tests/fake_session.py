"""Fake MRI session used by the tests: its description, the regex to search it, and the code to write it.

The `session` fixture (in conftest.py) writes it in a temp dir, fresh for each test.
The `bids_session` fixture writes a small BIDS subject: magnitude and phase in the SAME dir.
"""
import json
from enum import StrEnum
from pathlib import Path


# --- fake MRI session, written in a temp dir -----------------------------------------------------
#
#   Notation, like in bash:
#     `.{json,nii}`  -> 2 files per echo: `.json` and `.nii`
#     `_e{1..6}`     -> echoes 1 to 6:    `_e1`, `_e2`, ... `_e6`
#   e.g. `S12_MPM_PDw_e{1..6}.{json,nii}` = 6 echoes x 2 files = 12 files
#
#   `.nii.gz` is a compressed nifti (`dcm2niix -z y`). Here S02, S07 and S08 are compressed,
#   so a session mixes `.nii` and `.nii.gz`, and BOLD run1 (.nii) / run2 (.nii.gz) differ.
#
#   Series numbers have gaps (no S01 S03 S06 S09 S14), like in a real session.
#
#   S02_T1w has 2 subdirs, `native/` and `mni/`, to search on 2 levels: gdir(Dir.T1W, Dir.MNI).
#
#   <tmp>/session/
#   ├── S02_T1w/                                   single echo: no `_e1` in the file name
#   │   ├── S02_T1w.{json,nii.gz}                  compressed
#   │   ├── mni/                                   subdir: the T1w normalized to the MNI template
#   │   │   └── wS02_T1w.nii                       SPM prefix `w` : warped (normalized)
#   │   └── native/                                subdir: the T1w segmented in its native space
#   │       └── c1S02_T1w.nii                      SPM prefix `c1`: grey matter
#   ├── S04_BOLD_run1_AP/
#   │   └── S04_BOLD_run1_AP.{json,nii}
#   ├── S05_BOLD_run1_PA/                          reverse phase encoding of run1
#   │   └── S05_BOLD_run1_PA.{json,nii}
#   ├── S07_BOLD_run2_AP/
#   │   └── S07_BOLD_run2_AP.{json,nii.gz}         compressed
#   ├── S08_BOLD_run2_PA/                          reverse phase encoding of run2
#   │   └── S08_BOLD_run2_PA.{json,nii.gz}         compressed
#   ├── S10_MPM_PDw_ND/                            magnitude, 6 echoes, no distortion correction
#   │   └── S10_MPM_PDw_ND_e{1..6}.{json,nii}
#   ├── S11_MPM_PDw_ND/                            phase,     6 echoes, no distortion correction
#   │   └── S11_MPM_PDw_ND_e{1..6}_ph.{json,nii}
#   ├── S12_MPM_PDw/                               magnitude, 6 echoes, distortion corrected
#   │   └── S12_MPM_PDw_e{1..6}.{json,nii}
#   ├── S13_MPM_PDw/                               phase,     6 echoes, distortion corrected
#   │   └── S13_MPM_PDw_e{1..6}_ph.{json,nii}
#   ├── S15_MPM_MTw/                               magnitude, 3 echoes, distortion corrected
#   │   └── S15_MPM_MTw_e{1..3}.{json,nii}
#   ├── S16_MPM_MTw/                               phase,     3 echoes, distortion corrected
#   │   └── S16_MPM_MTw_e{1..3}_ph.{json,nii}
#   ├── S17_b1map_3DREAM/                          B1 map: magnitude
#   │   └── S17_b1map_3DREAM.{json,nii}
#   ├── S18_b1map_3DREAM_RefVolt/                  B1 map: reference voltage (found by a too broad regex)
#   │   └── S18_b1map_3DREAM_RefVolt.{json,nii}
#   ├── S19_b1map_3DREAM_relB1/                    B1 map: B1+ field
#   │   └── S19_b1map_3DREAM_relB1.{json,nii}
#   ├── S20_b1map_satTFL/                          B1 map satTFL: magnitude
#   │   └── S20_b1map_satTFL.{json,nii}
#   ├── S21_b1map_satTFL/                          B1 map satTFL: B1+ field, SAME series name: only the number differs
#   │   └── S21_b1map_satTFL.{json,nii}
#   └── S99_BOLD_run1_AP                           decoy: a FILE (not a dir) whose name matches the BOLD dir regex


class Image(StrEnum):
    """Image type of a series. The value is the suffix added to its file names.
    This follows `dcm2niix` naming. At least for Siemens DICOMs
    """
    MAGNITUDE = ""
    PHASE     = "_ph"


class Nifti(StrEnum):
    """Nifti file extension of a series: plain, or compressed with gzip (`dcm2niix -z y`)."""
    PLAIN = ".nii"
    GZIP  = ".nii.gz"


# (series number, sequence name, number of echoes, image type, nifti extension)
# Series numbers have gaps, like in a real session: S01 is the localizer, and S03 S06 S09 S14 were
# aborted / discarded. Magnitude and phase of the same sequence come in 2 consecutive series.
SERIES: list[tuple] = [
    ( 2, "T1w",                  1, Image.MAGNITUDE, Nifti.GZIP ),
    ( 4, "BOLD_run1_AP",         1, Image.MAGNITUDE, Nifti.PLAIN),
    ( 5, "BOLD_run1_PA",         1, Image.MAGNITUDE, Nifti.PLAIN),
    ( 7, "BOLD_run2_AP",         1, Image.MAGNITUDE, Nifti.GZIP ),
    ( 8, "BOLD_run2_PA",         1, Image.MAGNITUDE, Nifti.GZIP ),
    (10, "MPM_PDw_ND",           6, Image.MAGNITUDE, Nifti.PLAIN),
    (11, "MPM_PDw_ND",           6, Image.PHASE    , Nifti.PLAIN),
    (12, "MPM_PDw",              6, Image.MAGNITUDE, Nifti.PLAIN),
    (13, "MPM_PDw",              6, Image.PHASE    , Nifti.PLAIN),
    (15, "MPM_MTw",              3, Image.MAGNITUDE, Nifti.PLAIN),
    (16, "MPM_MTw",              3, Image.PHASE    , Nifti.PLAIN),
    (17, "b1map_3DREAM",         1, Image.MAGNITUDE, Nifti.PLAIN),  # B1 map: magnitude
    (18, "b1map_3DREAM_RefVolt", 1, Image.MAGNITUDE, Nifti.PLAIN),  # B1 map: reference voltage
    (19, "b1map_3DREAM_relB1",   1, Image.MAGNITUDE, Nifti.PLAIN),  # B1 map: B1+ field
    (20, "b1map_satTFL",         1, Image.MAGNITUDE, Nifti.PLAIN),  # B1 map satTFL: magnitude
    (21, "b1map_satTFL",         1, Image.MAGNITUDE, Nifti.PLAIN),  # B1 map satTFL: B1+ field (same name)
]

# More fields in the JSON sidecar of the B1 maps, as in real ones: the unit of the B1+ field is written in ImageComments.
# series number -> fields
MORE_FIELDS = {
    17: {"ImageComments": "Not for diagnostic use"                                  , "FlipAngle": 60},  # 3DREAM: magnitude
    18: {"ImageComments": "Not for diagnostic use, Transmitter Reference Map (Volt)", "FlipAngle": 60},  # 3DREAM: reference voltage
    19: {"ImageComments": "Not for diagnostic use, rel. B1 [0.1 %]"                 , "FlipAngle": 60},  # 3DREAM: B1+ field, scale 1/1000
    20: {"ImageComments": "anatomical image"                                        , "FlipAngle":  8},  # satTFL: magnitude
    21: {"ImageComments": "flip angle map"                                          , "FlipAngle": 80},  # satTFL: B1+ field, scale 1/800
}

# Subdirs of S02_T1w, for searches on several levels of dirs.
# subdir name -> SPM prefix of the one file inside: <prefix>S02_T1w.nii
T1W_SUBDIRS = {
    "native": "c1",  # grey matter segmentation
    "mni"   : "w",   # warped (normalized) to the MNI template
}


# --- regex to search the fake session: Dir.xxx and File.xxx --------------------------------------

class Dir(StrEnum):
    """Regex of the dirs of the fake session. Members ARE str: gdir(Dir.BOLD) works as is."""
    ALL         = r"^S\d+_"                 # S02 .. S21, and the S99 file (skipped by gdir)
    T1W         = r"_T1w$"                  # S02
    NATIVE      = r"^native$"               # inside S02
    MNI         = r"^mni$"                  # inside S02
    BOLD        = r"_BOLD_run\d_AP$"        # S04, S07
    BOLD_REVPE  = r"_BOLD_run\d_PA$"        # S05, S08
    PDW         = r"_MPM_PDw$"              # S12 S13 (not S10 S11 `_ND`, excluded by `$`)
    MTW         = r"_MPM_MTw$"              # S15 S16
    MPM         = r"_MPM_(PDw|MTw)$"        # S12 S13, S15 S16 : distortion corrected
    MPM_ND      = r"_MPM_(PDw|MTw)_ND$"     # S10 S11          : not corrected
    DREAM_MAG   = r"_b1map_3DREAM$"         # S17              : B1 map 3DREAM magnitude
    DREAM_FIELD = r"_b1map_3DREAM_relB1$"   # S19              : B1 map 3DREAM field
    DREAM       = r"_b1map_3DREAM"          # S17 S18 S19      : too broad (no `$`)
    TFL         = r"_b1map_satTFL$"         # S20 S21          : B1 map satTFL, magnitude and field (same name)


class File(StrEnum):
    """Regex of the files of the fake session. Members ARE str: gfile(File.NII) works as is."""
    NII         = r"\.nii$"                 # .nii    only (not .nii.gz, not .json)
    NII_GZ      = r"\.nii\.gz$"             # .nii.gz only
    NIFTI       = r"\.nii(\.gz)?$"          # .nii and .nii.gz
    JSON        = r"\.json$"                # .json sidecars


# --- fake BIDS subject, written in a temp dir ----------------------------------------------------
#
#   In BIDS, all the files of a subject's anatomy are in ONE dir: magnitude and phase are side by side,
#   told apart by `part-mag` / `part-phase` in the name (and by ImageType in the JSON sidecar).
#
#   <tmp>/bids/
#   └── sub-01/
#       └── anat/
#           ├── sub-01_acq-PDw_echo-{1..6}_part-mag_MEGRE.{json,nii}      magnitude, 6 echoes
#           ├── sub-01_acq-PDw_echo-{1..6}_part-phase_MEGRE.{json,nii}    phase,     6 echoes
#           ├── sub-01_acq-MTw_echo-{1..3}_part-mag_MEGRE.{json,nii}      magnitude, 3 echoes
#           └── sub-01_acq-MTw_echo-{1..3}_part-phase_MEGRE.{json,nii}    phase,     3 echoes

# (acq label, number of echoes)
BIDS_SEQUENCES: list[tuple] = [
    ("PDw", 6),
    ("MTw", 3),
]

# BIDS `part-` label of each image type
BIDS_PART = {
    Image.MAGNITUDE: "mag",
    Image.PHASE    : "phase",
}

# --- write it ------------------------------------------------------------------------------------

def make_session(root: Path) -> Path:
    """Write the fake session tree in `root`, and return `root`.
    The nifti files are empty ; the JSON sidecars have a few fields (see sidecar())."""
    for num, seq, n_echo, image, nifti in SERIES:
        d = root / f"S{num:02d}_{seq}"
        d.mkdir(parents=True)
        for echo in range(1, n_echo + 1):
            echo_suffix = f"_e{echo}" if n_echo > 1 else ""  # single echo: no `_e1`
            stem        = f"{d.name}{echo_suffix}{image.value}"
            (d / f"{stem}{nifti.value}").touch()
            (d / f"{stem}.json"       ).write_text(sidecar(echo, image, more_fields=MORE_FIELDS.get(num, {})))
    for subdir, prefix in T1W_SUBDIRS.items():
        (root / "S02_T1w" / subdir).mkdir()
        (root / "S02_T1w" / subdir / f"{prefix}S02_T1w.nii").touch()
    (root / "S99_BOLD_run1_AP").touch()
    return root


def make_bids_session(root: Path) -> Path:
    """Write the fake BIDS tree in `root`, and return `root`. Same file contents as make_session()."""
    anat = root / "sub-01" / "anat"
    anat.mkdir(parents=True)
    for acq, n_echo in BIDS_SEQUENCES:
        for image in Image:
            for echo in range(1, n_echo + 1):
                stem = f"sub-01_acq-{acq}_echo-{echo}_part-{BIDS_PART[image]}_MEGRE"
                (anat / f"{stem}.nii" ).touch()
                (anat / f"{stem}.json").write_text(sidecar(echo, image, more_fields={}))
    return root


# --- helpers of make_session() and make_bids_session() -------------------------------------------

def echo_time(echo: int) -> float:
    """EchoTime (seconds) of an echo, written in the fake JSON sidecars: 2.5 ms, 5.0 ms, 7.5 ms, ..."""
    return 0.0025 * echo


def sidecar(echo: int, image: Image, more_fields: dict) -> str:
    """Content of a fake JSON sidecar, with the fields used by cenir.mpm, like dcm2niix writes them for Siemens.
    ImageType[2] is 'M' (magnitude) or 'P' (phase). `more_fields`: see MORE_FIELDS."""
    image_type = "M" if image == Image.MAGNITUDE else "P"
    return json.dumps({
        "ImageType" : ["ORIGINAL", "PRIMARY", image_type, "ND"],
        "EchoNumber": echo,
        "EchoTime"  : echo_time(echo),
        **more_fields,
    })

