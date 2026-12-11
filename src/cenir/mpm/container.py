r"""MagPhaseContainer: magnitude and phase of ONE MRI sequence.
MultiContrastContainer: one MagPhaseContainer per contrast of a protocol.
B1mapContainer: magnitude and B1+ field of ONE B1 map sequence.

Typical use:
    from cenir.path import PathList
    from cenir.mpm  import MultiContrastContainer, MagPhaseContainer, JSPqMTContrast as Contrast

    session = PathList("/data/sub1")
    files   = MultiContrastContainer(Contrast)         # one empty MagPhaseContainer per contrast, in the enum order
    files[Contrast.mt0] = MagPhaseContainer.from_pathlist(session.gfile(r"_mt0_.*_c9$", r"\.nii$"))
    ...
    for con in files:                                  # loops over the contrasts, in the enum order
        files[con].m.print()                           # magnitude files, one per echo, sorted by EchoTime
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sized
from enum import StrEnum
from pathlib import Path
from typing import Any, Generic, TypeVar, cast, overload

from cenir.path import PathList

__all__ = ["MagPhaseContainer", "MultiContrastContainer", "B1mapContainer"]  # public API


T = TypeVar("T", bound=Sized)  # what .m and .p hold: PathList (files), list (images), ndarray (data) ...


###############################################################################
# MagPhaseContainer
###############################################################################

class MagPhaseContainer(Generic[T]):
    r"""Magnitude (.m) and phase (.p) of ONE MRI sequence.

    Siemens (and dcm2niix) write them as 2 series, e.g. S12_MPM_PDw (magnitude) and S13_MPM_PDw (phase),
    but for the user it is ONE sequence.

    Usually .m and .p are PathList, one file per echo:
        pdw = MagPhaseContainer.from_pathlist(session.gfile(r"_MPM_PDw$", r"\.nii$"))
        pdw.m           # PathList of the magnitude files, sorted by EchoTime
        pdw.p           # PathList of the phase     files, sorted by EchoTime
        len(pdw)        # number of echoes

    They can also hold loaded data, e.g. one array per sequence:
        data = MagPhaseContainer(m=np.stack(magnitudes, axis=3), p=np.stack(phases, axis=3))
    """

    def __init__(self, m: T, p: T) -> None:
        self.m: T = m  # magnitude
        self.p: T = p  # phase

    @property
    def mag      (self) -> T: return self.m
    @property
    def pha      (self) -> T: return self.p
    @property
    def magnitude(self) -> T: return self.m
    @property
    def phase    (self) -> T: return self.p

    def __len__(self) -> int:
        """Number of echoes (of the magnitude)."""
        return len(self.m)

    def __repr__(self) -> str:
        return f"MagPhaseContainer(m: {type(self.m).__name__} of {len(self.m)}, p: {type(self.p).__name__} of {len(self.p)})"

    def structure(self) -> str:
        """Magnitude and phase side by side, one line per echo ([i] is both .m[i] and .p[i]).
        The dir of each column is shown once, below its label: the echo lines give the file names.
        print() shows it in the terminal.

        A missing file on one side (.m and .p of different lengths) is shown as '-'.
        When .m and .p are not PathList (e.g. loaded images, arrays): only their type and length."""
        if len(self.m) == 0 and len(self.p) == 0:
            return "MagPhaseContainer: empty"
        if isinstance(self.m, PathList) and isinstance(self.p, PathList):
            return _side_by_side(self.m, self.p)
        return "\n".join([
            f"MagPhaseContainer: {len(self)} echoes",
            f"m: {type(self.m).__name__} of {len(self.m)}",
            f"p: {type(self.p).__name__} of {len(self.p)}",
        ])

    def print(self) -> None:
        """Shows structure() in the terminal: magnitude and phase side by side, one line per echo."""
        print(self.structure())

    @classmethod
    def from_pathlist(cls, files: PathList) -> MagPhaseContainer[PathList]:
        r"""MagPhaseContainer from the result of a search: the magnitude and phase files of ONE sequence, in any layout.

            MagPhaseContainer.from_pathlist(session.gfile(r"_MPM_PDw$", r"\.nii$"))      # dcm2niix: 2 dirs, magnitude and phase
            MagPhaseContainer.from_pathlist(subject.gfile("anat", r"acq-PDw_.*\.nii$"))  # BIDS    : 1 dir , magnitude and phase mixed

        The groups do not matter (2 groups, 1 group, or flat): each file is read on its own.
        Magnitude or phase: ImageType[2] in the JSON sidecar of each file, 'M' or 'P'.
        Each one is sorted by EchoTime (JSON sidecar): alphabetical order puts `_e10` before `_e2`.
        `files` is not changed: .m and .p are new PathLists.

        ValueError if:
          - no file
          - a file is neither 'M' nor 'P'
          - no magnitude file, or no phase file
          - the same EchoTime twice in the magnitude (or the phase): several sequences mixed in `files`
          - the magnitude and the phase do not have the same echo times"""

        paths = files.flatten()
        if len(paths) == 0:
            raise ValueError(f"no file given:\n{files.structure()}")

        # magnitude or phase, for each file ; with its EchoTime
        magnitudes: list[tuple[float, Path]] = []
        phases    : list[tuple[float, Path]] = []
        for path in paths:
            assert isinstance(path, Path)
            info       = _read_json_sidecar(path)
            image_type = _get_image_type(info)
            echo_time  = _get_echo_time (info)
            if   image_type == "M": magnitudes.append((echo_time, path))
            elif image_type == "P": phases    .append((echo_time, path))
            else:
                raise ValueError(f"{path} : ImageType is {image_type!r}, expected 'M' (magnitude) or 'P' (phase)")
        if len(magnitudes) == 0: raise ValueError(f"no magnitude file (ImageType 'M') in:\n{files.structure()}")
        if len(phases    ) == 0: raise ValueError(f"no phase file (ImageType 'P') in:\n{files.structure()}")

        # echoes in order
        magnitudes.sort()
        phases    .sort()
        m_echo_times = [echo_time for echo_time, path in magnitudes]
        p_echo_times = [echo_time for echo_time, path in phases    ]

        # ONE sequence: each echo once, the same echoes in magnitude and phase
        for name, echo_times in (("magnitude", m_echo_times), ("phase", p_echo_times)):
            if len(set(echo_times)) != len(echo_times):
                raise ValueError(f"the same EchoTime twice in the {name} files {echo_times} : several sequences mixed?\n{files.structure()}")
        if m_echo_times != p_echo_times:
            raise ValueError(f"the magnitude and the phase do not have the same echo times: {m_echo_times} and {p_echo_times}\n{files.structure()}")

        m = PathList(path for echo_time, path in magnitudes)
        p = PathList(path for echo_time, path in phases    )
        return MagPhaseContainer(m=m, p=p)


###############################################################################
# MultiContrastContainer
###############################################################################

class MultiContrastContainer(dict[StrEnum, MagPhaseContainer[T]]):
    r"""One MagPhaseContainer per contrast of a protocol. The contrasts come from a StrEnum, e.g. JSPqMTContrast (4) or ClassicMPMContrast (3).

        files = MultiContrastContainer(JSPqMTContrast)    # one MagPhaseContainer of empty PathList per contrast
        files[JSPqMTContrast.mt0] = MagPhaseContainer.from_pathlist(...)
        files["mt0"]                                      # a str works too: the same MagPhaseContainer
        files["mt1"]                                      # not a contrast of the enum -> KeyError
        for con in files:                                 # the contrasts, in the enum order
            print(con, len(files[con]))
        len(files)                                        # number of contrasts
        files.count                                       # total number of echoes, all contrasts

    To hold loaded data instead of files, give how to make an empty value:
        images = MultiContrastContainer(JSPqMTContrast, empty=list)
        images["mt0"].m = [nibabel.load(path) for path in files["mt0"].m]

    The contrasts are fixed by the enum: a contrast cannot be added or removed.
    """

    @overload
    def __init__(self: MultiContrastContainer[PathList], contrasts: type[StrEnum]) -> None: ...
    @overload
    def __init__(self, contrasts: type[StrEnum], empty: Callable[[], T]) -> None: ...
    def __init__(self, contrasts: type[StrEnum], empty: Callable[[], Any] | None = None) -> None:
        super().__init__()
        if not (isinstance(contrasts, type) and issubclass(contrasts, StrEnum)):
            raise TypeError(f"contrasts must be a StrEnum class, e.g. JSPqMTContrast, got {contrasts!r}")
        make_empty: Callable[[], Any] = PathList if empty is None else empty
        self.contrasts: type[StrEnum] = contrasts
        for con in contrasts:
            super().__setitem__(con, MagPhaseContainer(m=make_empty(), p=make_empty()))

    def __getitem__(self, key: str) -> MagPhaseContainer[T]:
        return super().__getitem__(self._contrast(key))

    def __setitem__(self, key: str, value: MagPhaseContainer[T]) -> None:
        if not isinstance(value, MagPhaseContainer):
            raise TypeError(f"a value of MultiContrastContainer must be a MagPhaseContainer, got {type(value).__name__}")
        super().__setitem__(self._contrast(key), value)

    def __delitem__(self, key: str) -> None:
        raise TypeError(f"the contrasts of a MultiContrastContainer are fixed by {self.contrasts.__name__}: {key!r} cannot be removed")

    @property
    def count(self) -> int:
        """Total number of echoes, all contrasts (len() gives the number of contrasts)."""
        return sum(len(self[con]) for con in self)

    def __repr__(self) -> str:
        lines = [f"MultiContrastContainer({self.contrasts.__name__}): {len(self)} contrasts, {self.count} echoes"]
        width = max((len(con.value) for con in self), default=0)
        for con in self:
            lines.append(f"  {con.value:<{width}} : {self[con]!r}")
        return "\n".join(lines)

    def structure(self) -> str:
        """Every contrast, in the enum order: '[mt0]' then its MagPhaseContainer.structure(). print() shows it in the terminal."""
        blocks = [f"MultiContrastContainer({self.contrasts.__name__}): "
                  f"{len(self)} contrasts, {self.count} echoes"]
        for con in self:
            blocks.append(f"[{con.value}] {self[con].structure()}")
        return "\n\n".join(blocks)

    def print(self) -> None:
        """Shows structure() in the terminal: every contrast, magnitude and phase side by side."""
        print(self.structure())

    def _contrast(self, key: str) -> StrEnum:
        """The enum member of `key` (a member, or its str value). KeyError if it is not a contrast of the enum."""
        try:
            return self.contrasts(key)
        except ValueError:
            valid = [con.value for con in self.contrasts]
            raise KeyError(f"{key!r} is not a contrast of {self.contrasts.__name__}: {valid}") from None


###############################################################################
# B1mapContainer
###############################################################################

class B1mapContainer:
    r"""Magnitude (.mag) and B1+ field (.field) of ONE B1 map sequence: one file each.

    Siemens (and dcm2niix) write them as 2 series, e.g. S36_b1map_3DREAM (magnitude) and S38_b1map_3DREAM_relB1 (field).
        b1map = B1mapContainer.from_pathlist(mag  =session.gdir(r"b1map_3DREAM$"      ).gfile(r"\.nii$"),
                                             field=session.gdir(r"b1map_3DREAM_relB1$").gfile(r"\.nii$"))
        b1map.mag       # PathList of 1 file: the magnitude, anatomical, to register to the MPM dataset
        b1map.field     # PathList of 1 file: the B1+ field, moved with the transform of the magnitude

    The processing (register .mag, apply it to .field, reslice, scale, smooth) is not done here.
    """

    def __init__(self, mag: PathList, field: PathList) -> None:
        self.mag  : PathList = mag    # magnitude
        self.field: PathList = field  # B1+ field

    def __repr__(self) -> str:
        return f"B1mapContainer(mag: {type(self.mag).__name__} of {len(self.mag)}, field: {type(self.field).__name__} of {len(self.field)})"

    def structure(self) -> str:
        """The root once, then the magnitude and the field, relative to it. print() shows it in the terminal.

        A part without file is shown as '-'.
        When .mag and .field are not PathList: only their type and length."""
        if not (isinstance(self.mag, PathList) and isinstance(self.field, PathList)):
            return "\n".join([
                "B1mapContainer",
                f"mag  : {type(self.mag  ).__name__} of {len(self.mag  )}",
                f"field: {type(self.field).__name__} of {len(self.field)}",
            ])
        return _b1map_lines(self.mag, self.field)

    def print(self) -> None:
        """Shows structure() in the terminal: the magnitude and the field."""
        print(self.structure())

    @classmethod
    def from_pathlist(cls, mag: PathList, field: PathList) -> B1mapContainer:
        r"""B1mapContainer from 2 searches: the magnitude, and the field. Exactly ONE file each.

            B1mapContainer.from_pathlist(mag  =session.gdir(r"b1map_3DREAM$"      ).gfile(r"\.nii$"),
                                         field=session.gdir(r"b1map_3DREAM_relB1$").gfile(r"\.nii$"))

        The container does not read the files: each part is given by its own search.
        The groups do not matter: each search is flattened.
        `mag` and `field` are not changed: .mag and .field are new PathLists.

        ValueError if:
          - no file, or several files, in `mag` or in `field` (several: the regex is too broad,
            e.g. r"b1map_3DREAM" without `$` also finds S37_b1map_3DREAM_RefVolt and S38_b1map_3DREAM_relB1)
          - `mag` and `field` are the same file"""

        # exactly ONE file in each search
        mag_paths   = mag  .flatten()
        field_paths = field.flatten()
        for name, paths, given in (("mag", mag_paths, mag), ("field", field_paths, field)):
            if len(paths) != 1:
                raise ValueError(f"{name}: expected 1 file, got {len(paths)} (regex too broad, or not found?):\n{given.structure()}")
        mag_path   = mag_paths  [0]
        field_path = field_paths[0]
        assert isinstance(mag_path  , Path)
        assert isinstance(field_path, Path)

        # 2 different files
        if mag_path == field_path:
            raise ValueError(f"mag and field are the same file: {mag_path}")

        return B1mapContainer(mag=PathList(mag_path), field=PathList(field_path))


###############################################################################
# JSON sidecar (dcm2niix): internals
###############################################################################

def _read_json_sidecar(nifti: Path) -> dict[str, Any]:
    """The JSON sidecar of a nifti file (.nii or .nii.gz), written by dcm2niix."""
    sidecar = PathList(nifti).with_suffix(".json")[0]  # PathList: `.nii.gz` is ONE extension
    assert isinstance(sidecar, Path)
    with open(sidecar) as fid:
        info: dict[str, Any] = json.load(fid)
    return info


def _get_image_type(info: dict[str, Any]) -> str:
    """'M' for a magnitude image, 'P' for a phase image: 3rd value of ImageType in the JSON sidecar.
    e.g. ImageType = ["ORIGINAL", "PRIMARY", "M", "ND"]"""
    image_type: str = info["ImageType"][2]
    return image_type


def _get_echo_time(info: dict[str, Any]) -> float:
    """EchoTime in the JSON sidecar (seconds)."""
    echo_time: float = info["EchoTime"]
    return echo_time


###############################################################################
# Display: internals
###############################################################################

def _side_by_side(m: PathList, p: PathList) -> str:
    """MagPhaseContainer.structure() when .m and .p are PathList (at least one path in total).

        MagPhaseContainer: 6 echoes
        root: /data/sub1
             magnitude            phase                    <- labels
             S12_MPM_PDw/         S13_MPM_PDw/             <- dir of each column, relative to the root (no line when it IS the root: BIDS)
        [0]  S12_MPM_PDw_e1.nii   S13_MPM_PDw_e1_ph.nii    <- one line per echo: the files, relative to the dir of their column
        ...
    """
    # 1. the files of each column
    m_paths = cast(list[Path], list(m.flatten()))  # flatten(): only paths, no group
    p_paths = cast(list[Path], list(p.flatten()))
    n_echo  = max(len(m_paths), len(p_paths))

    # 2. where they are: the dir of each column, and the root of both
    m_dir: Path | None
    p_dir: Path | None
    root : Path | None
    try:
        m_dir = _common_dir(m_paths)
        p_dir = _common_dir(p_paths)
        root  = Path(os.path.commonpath([column_dir for column_dir in (m_dir, p_dir) if column_dir is not None]))
    except ValueError:  # relative and absolute paths mixed: no common dir -> full paths, no root, no dir line
        m_dir = p_dir = root = None

    # 3. the table: labels, dirs (only when they differ: dcm2niix ; BIDS: one dir, the root), then one row per echo
    table = [["", "magnitude", "phase"]]
    if m_dir is not None and p_dir is not None and root is not None and m_dir != p_dir:
        table.append(["", f"{m_dir.relative_to(root)}/", f"{p_dir.relative_to(root)}/"])  # the root itself -> './'
    for i in range(n_echo):
        table.append([f"[{i}]", _file_cell(m_paths, i, m_dir), _file_cell(p_paths, i, p_dir)])

    # 4. the text: header, root, then the table with aligned columns
    index_width     = max(len(row[0]) for row in table)
    magnitude_width = max(len(row[1]) for row in table)
    lines = [f"MagPhaseContainer: {n_echo} echoes"]
    if root is not None:
        lines.append(f"root: {root}")
    for index, magnitude, phase in table:
        lines.append(f"{index:<{index_width}}  {magnitude:<{magnitude_width}}   {phase}".rstrip())
    return "\n".join(lines)


def _b1map_lines(mag: PathList, field: PathList) -> str:
    """B1mapContainer.structure() when .mag and .field are PathList.

        B1mapContainer
        root : /data/sub1                                   <- common dir of both files
        mag  : S36_b1map_3DREAM/S36_b1map_3DREAM.nii        <- relative to the root ; '-' when there is no file
        field: S38_b1map_3DREAM_relB1/S38_b1map_3DREAM_relB1.nii
    """
    paths = cast(list[Path], list(mag.flatten()) + list(field.flatten()))
    root: Path | None
    try:
        root = _common_dir(paths)
    except ValueError:  # relative and absolute paths mixed: no common dir -> full paths, no root
        root = None
    lines = ["B1mapContainer"]
    if root is not None:
        lines.append(f"root : {root}")
    for name, part in (("mag  ", mag), ("field", field)):
        part_paths = cast(list[Path], list(part.flatten()))
        lines.append(f"{name}: {', '.join(_relative(path, root) for path in part_paths) or '-'}")
    return "\n".join(lines)


def _relative(path: Path, root: Path | None) -> str:
    """The path relative to the root ; the full path when there is no root."""
    if root is None: return str(path)
    return str(path.relative_to(root))


def _common_dir(paths: list[Path]) -> Path | None:
    """The common dir of the files: their dir when they are all in ONE dir ; None for no file.
    ValueError when relative and absolute paths are mixed (os.path.commonpath)."""
    if not paths: return None
    return Path(os.path.commonpath([path.parent for path in paths]))


def _file_cell(paths: list[Path], i: int, column_dir: Path | None) -> str:
    """The i-th file of a column, relative to the dir of the column ; '-' when the column has no i-th file."""
    if i >= len(paths)   : return "-"
    if column_dir is None: return str(paths[i])
    return str(paths[i].relative_to(column_dir))
