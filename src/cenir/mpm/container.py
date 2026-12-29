r"""MagPhaseContainer: magnitude and phase of ONE MRI sequence.
MultiContrastContainer: one MagPhaseContainer per contrast of a protocol.
B1mapContainer: magnitude, B1+ field and scale of ONE B1 map sequence.

Typical use:
    from cenir.path import PathList
    from cenir.mpm  import MultiContrastContainer, MagPhaseContainer, JSPqMTContrast as Contrast

    session = PathList("/data/sub1")
    files   = MultiContrastContainer(Contrast)         # one empty MagPhaseContainer per contrast, in the enum order
    files[Contrast.mt0] = MagPhaseContainer.from_pathlist(session.gfile(r"_mt0_.*_c9$", r"\.nii$"))
    ...
    for con in files:                                  # loops over the contrasts, in the enum order
        files[con].m.print()                           # magnitude files, one per echo, sorted by EchoTime
        files[con].json.m[0]["EchoNumber"]             # any field of the JSON sidecar of the 1st magnitude file

The containers read each JSON sidecar ONCE, when they are made, and keep its content in .json
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sized
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Generic, TypeVar, overload

from cenir.checks import check_positive, check_single_pathlist
from cenir.path   import PathList

__all__ = ["MagPhaseContainer", "MultiContrastContainer", "B1mapContainer"]  # public API


JsonDict = dict[str, Any]  # the content of ONE JSON sidecar: {"EchoNumber": 1, "EchoTime": 0.0025, ...}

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

    from_pathlist() reads the JSON sidecars, and keeps their content: one dict per file, in the same order as the files
        pdw.json.m                   # list of the JSON of the magnitude files
        pdw.json.p                   # list of the JSON of the phase     files
        pdw.json.m[0]["EchoNumber"]  # any field of the JSON of pdw.m[0]

    MagPhaseContainer(m=..., p=...) reads nothing: .json.m and .json.p are empty lists.
    For new files with the same echoes, e.g. denoised, give the .json of the raw files:
        den = MagPhaseContainer(m=..., p=..., json=pdw.json)
        den.json = pdw.json                                   # the same, when the container already exists

    They can also hold loaded data, e.g. one array per sequence:
        data = MagPhaseContainer(m=np.stack(magnitudes, axis=3), p=np.stack(phases, axis=3))
    """

    def __init__(self, m: T, p: T, json: _MagPhaseJson | None = None) -> None:
        self.m   : T             = m                                          # magnitude
        self.p   : T             = p                                          # phase
        self.json: _MagPhaseJson = _MagPhaseJson() if json is None else json  # content of the JSON sidecars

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
        return f"MagPhaseContainer(m: {_type_and_length(self.m)}, p: {_type_and_length(self.p)})"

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
            f"m: {_type_and_length(self.m)}",
            f"p: {_type_and_length(self.p)}",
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
        The content of the JSON sidecars is kept in .json.m and .json.p, sorted like the files.

        ValueError if:
          - no file
          - a file is neither 'M' nor 'P'
          - no magnitude file, or no phase file
          - the same EchoTime twice in the magnitude (or the phase): several sequences mixed in `files`
          - the magnitude and the phase do not have the same echo times"""

        paths = files.paths()
        if len(paths) == 0:
            raise ValueError(f"no file given:\n{files.structure()}")

        # magnitude or phase, for each file
        magnitudes: list[_Image] = []
        phases    : list[_Image] = []
        for path in paths:
            image      = _Image(path=path, json=_read_sidecar(path))
            image_type = image.json["ImageType"][2]  # 'M' magnitude, 'P' phase: ImageType = ["ORIGINAL", "PRIMARY", "M", "ND"]
            if   image_type == "M": magnitudes.append(image)
            elif image_type == "P": phases    .append(image)
            else:
                raise ValueError(f"{path} : ImageType is {image_type!r}, expected 'M' (magnitude) or 'P' (phase)")
        if len(magnitudes) == 0: raise ValueError(f"no magnitude file (ImageType 'M') in:\n{files.structure()}")
        if len(phases    ) == 0: raise ValueError(f"no phase file (ImageType 'P') in:\n{files.structure()}")

        # echoes in order
        magnitudes.sort(key=_echo_time)
        phases    .sort(key=_echo_time)
        m_echo_times = [_echo_time(image) for image in magnitudes]
        p_echo_times = [_echo_time(image) for image in phases    ]

        # ONE sequence: each echo once, the same echoes in magnitude and phase
        for name, echo_times in (("magnitude", m_echo_times), ("phase", p_echo_times)):
            if len(set(echo_times)) != len(echo_times):
                raise ValueError(f"the same EchoTime twice in the {name} files {echo_times} : several sequences mixed?\n{files.structure()}")
        if m_echo_times != p_echo_times:
            raise ValueError(f"the magnitude and the phase do not have the same echo times: {m_echo_times} and {p_echo_times}\n{files.structure()}")

        return MagPhaseContainer(
            m    = PathList(image.path for image in magnitudes),
            p    = PathList(image.path for image in phases    ),
            json = _MagPhaseJson(m=[image.json for image in magnitudes],
                                 p=[image.json for image in phases    ]),
        )


###############################################################################
# MagPhaseContainer: internals
###############################################################################

@dataclass
class _MagPhaseJson:
    """MagPhaseContainer.json: the content of the JSON sidecars, one dict per file, in the order of .m and .p."""
    m: list[JsonDict] = field(default_factory=list)  # magnitude
    p: list[JsonDict] = field(default_factory=list)  # phase


def _echo_time(image: _Image) -> float:
    """To sort the images by EchoTime, in seconds."""
    return float(image.json["EchoTime"])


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
        files.m                                           # PathList of the magnitude files of all contrasts, one group per contrast
        files.p                                           # PathList of the phase     files of all contrasts, one group per contrast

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
    def m(self: MultiContrastContainer[PathList]) -> PathList:
        """The magnitude files of all contrasts: one group per contrast, in the enum order."""
        return PathList(self[con].m for con in self)

    @property
    def p(self: MultiContrastContainer[PathList]) -> PathList:
        """The phase files of all contrasts: one group per contrast, in the enum order."""
        return PathList(self[con].p for con in self)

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
    r"""Magnitude (.mag) and B1+ field (.field) of ONE B1 map sequence: one file each. And the scale (.scale) of the field.

    Siemens (and dcm2niix) write them as 2 series. Two ways to make the container:

    1. The 2 series have different names, e.g. S36_b1map_3DREAM (magnitude) and S38_b1map_3DREAM_relB1 (field):
       one search for each, no ambiguity
        b1map = B1mapContainer(mag  =session.gfile(r"b1map_3DREAM$"      , r"\.nii$"),
                               field=session.gfile(r"b1map_3DREAM_relB1$", r"\.nii$"))

    2. The 2 series have the same name, e.g. S22_b1map_satTFL (magnitude) and S23_b1map_satTFL (field):
       ONE search, the JSON sidecars tell which one is the field, see from_pathlist()
        b1map = B1mapContainer.from_pathlist(session.gfile(r"b1map_satTFL$", r"\.nii$"))

    Then:
        b1map.mag            # PathList of 1 file: the magnitude, anatomical, to register to the MPM dataset
        b1map.field          # PathList of 1 file: the B1+ field, moved with the transform of the magnitude
        b1map.scale          # the factor to apply to the field, so that 1.0 means "no B1 inhomogeneity", e.g. 1/1000

        b1map.json.mag       # the content of the JSON sidecar of the magnitude (a dict) ; None if there is no JSON file
        b1map.json.field     # the content of the JSON sidecar of the field     (a dict) ; None if there is no JSON file

    .scale comes from the JSON sidecar of the field when the container is made (see infer_scale()).
    When its unit is unknown, give it, with the 1st way: B1mapContainer(mag=..., field=..., scale=1/1000)

    The processing (register .mag, apply it to .field, reslice, scale, smooth) is not done here.
    """

    def __init__(self, mag: PathList, field: PathList, scale: float | None = None, json: _B1mapJson | None = None) -> None:
        r"""mag, field: exactly ONE file each, e.g. the result of a search. The images are not read.
        scale     : the factor to apply to the field. None: from its JSON sidecar, see infer_scale().
        json      : the content of the 2 JSON sidecars, when they are already read. None: they are read here.
        The groups do not matter. `mag` and `field` are not changed: .mag and .field are new PathLists.

        ValueError if:
          - no file, or several files, in `mag` or in `field` (several: the regex is too broad,
            e.g. r"b1map_3DREAM" without `$` also finds S37_b1map_3DREAM_RefVolt and S38_b1map_3DREAM_relB1)
          - `mag` and `field` are the same file
          - `scale` is not > 0 ; or it is not given, and the unit of the field is unknown
        FileNotFoundError if `scale` is not given, and the field has no JSON sidecar"""
        self.mag  : PathList   = check_single_pathlist(mag  )  # magnitude
        self.field: PathList   = check_single_pathlist(field)  # B1+ field
        if self.mag == self.field:
            raise ValueError(f"mag and field are the same file: {self.mag}")
        if json is None:
            json = _B1mapJson(mag  =_read_sidecar_if_exists(self.mag  .paths()[0]),
                              field=_read_sidecar_if_exists(self.field.paths()[0]))
        self.json : _B1mapJson = json                          # content of the JSON sidecars
        if scale is None:
            scale = self.infer_scale()
        self.scale: float      = float(check_positive(scale))

    def __repr__(self) -> str:
        return f"B1mapContainer(mag: {_type_and_length(self.mag)}, field: {_type_and_length(self.field)})"

    def structure(self) -> str:
        """The root once, then the magnitude and the field, relative to it. print() shows it in the terminal.

            B1mapContainer
            root : /data/sub1                                   <- common dir of both files
            mag  : S36_b1map_3DREAM/S36_b1map_3DREAM.nii        <- relative to the root
            field: S38_b1map_3DREAM_relB1/S38_b1map_3DREAM_relB1.nii
        """
        root  = (self.mag + self.field).common_dir()  # None: relative and absolute paths mixed -> full paths, no root
        lines = ["B1mapContainer"]
        if root is not None:
            lines.append(f"root : {root}")
        lines.append(f"mag  : {self.mag   if root is None else self.mag  .relative_to(root)}")
        lines.append(f"field: {self.field if root is None else self.field.relative_to(root)}")
        return "\n".join(lines)

    def print(self) -> None:
        """Shows structure() in the terminal: the magnitude and the field."""
        print(self.structure())

    def infer_scale(self) -> float:
        """The factor that makes 1.0 mean "no B1 inhomogeneity" in .field, from the unit written in its JSON sidecar (ImageComments):

            "rel. B1 [0.1 %]"    DZNE sequences (3DREAM, AFI)      : 1000 <-> 1.0    -> 1/1000
            "flip angle map"     Siemens tfl_b1map, unit of 0.1 deg:  800 <-> 1.0    -> 1/800 (when FlipAngle is 80)

        ValueError if the unit is not one of these: it is not guessed from the values of the image.
        FileNotFoundError if the field has no JSON sidecar."""
        info = self.json.field
        if info is None:
            raise FileNotFoundError(f"{self.field} : no JSON sidecar. Give the factor: scale=...")
        scale = _get_b1_scale(info)
        if scale is None:
            raise ValueError(f"{self.field} : unknown unit of the B1 map, ImageComments is {info.get('ImageComments', '')!r}. Give the factor: scale=...")
        return scale

    @classmethod
    def from_pathlist(cls, files: PathList) -> B1mapContainer:
        r"""B1mapContainer from the result of ONE search: the magnitude and the field of ONE B1 map sequence, in any order.

            B1mapContainer.from_pathlist(session.gfile(r"b1map_satTFL$"         , r"\.nii$"))  # 2 dirs with the same name
            B1mapContainer.from_pathlist(session.gfile(r"b1map_3DREAM(_relB1)?$", r"\.nii$"))  # 2 dirs with different names

        The groups do not matter: each file is read on its own (its JSON sidecar).
        The field is the file with a known B1 unit (see infer_scale()), the magnitude is the other one.
        `files` is not changed: .mag and .field are new PathLists.

        ValueError if there is not exactly 1 magnitude and 1 field, e.g. r"b1map_3DREAM" without `$` also finds the RefVolt map."""
        magnitudes: list[_Image] = []
        fields    : list[_Image] = []
        for path in files.paths():
            image = _Image(path=path, json=_read_sidecar(path))
            if _get_b1_scale(image.json) is None: magnitudes.append(image)
            else                                : fields    .append(image)
        if len(magnitudes) != 1 or len(fields) != 1:
            raise ValueError(f"expected 1 magnitude and 1 B1+ field, got {len(magnitudes)} and {len(fields)}:\n{files.structure()}")
        mag   = magnitudes[0]
        field = fields    [0]
        return B1mapContainer(
            mag   = PathList(mag  .path),
            field = PathList(field.path),
            json  = _B1mapJson(mag=mag.json, field=field.json),
        )


###############################################################################
# B1mapContainer: internals
###############################################################################

@dataclass
class _B1mapJson:
    """B1mapContainer.json: the content of the 2 JSON sidecars. None: the file has no JSON sidecar."""
    mag  : JsonDict | None
    field: JsonDict | None


def _get_b1_scale(info: JsonDict) -> float | None:
    """The factor to apply to a B1+ field, from the unit in its JSON sidecar (`info`), see B1mapContainer.infer_scale().
    None: no known unit, the file is not a B1+ field (or it is an unknown one)."""
    comments = info.get("ImageComments", "")
    if "rel. B1 [0.1 %]" in comments: return 1 / 1000
    if "flip angle map"  in comments: return 1 / (10 * float(info["FlipAngle"]))  # FlipAngle in degrees
    return None


###############################################################################
# JSON sidecars: internals
###############################################################################

@dataclass
class _Image:
    """One image file, with the content of its JSON sidecar."""
    path: Path
    json: JsonDict


def _read_sidecar(file: Path) -> JsonDict:
    """The content of the JSON sidecar of an image: all its fields. The only place that opens a JSON file."""
    sidecar = PathList(file).with_suffix(".json")  # e1.nii -> e1.json ; PathList: `.nii.gz` is ONE extension
    with open(sidecar) as stream:
        info: JsonDict = json.load(stream)
    return info


def _read_sidecar_if_exists(file: Path) -> JsonDict | None:
    """The same, but None when the image has no JSON sidecar."""
    try:
        return _read_sidecar(file)
    except FileNotFoundError:
        return None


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
    m_paths = m.paths()
    p_paths = p.paths()
    n_echo  = max(len(m_paths), len(p_paths))

    # 2. where they are: the dir of each column, and the root of both
    m_dir = m.common_dir()
    p_dir = p.common_dir()
    root  = (m + p).common_dir()
    if root is None:  # relative and absolute paths mixed: no common dir -> full paths, no root, no dir line
        m_dir = p_dir = None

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


def _type_and_length(value: Sized) -> str:
    """e.g. 'PathList of 6': what a part of a container holds, without showing it."""
    return f"{type(value).__name__} of {len(value)}"


def _file_cell(paths: list[Path], i: int, column_dir: Path | None) -> str:
    """The i-th file of a column, relative to the dir of the column ; '-' when the column has no i-th file."""
    if i >= len(paths)   : return "-"
    if column_dir is None: return str(paths[i])
    return str(paths[i].relative_to(column_dir))
