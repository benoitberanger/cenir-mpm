r"""B1mapPreprocessing: the B1+ field of a B1 map, registered onto a target image, resliced, scaled and smoothed.

Typical use:
    from cenir.path import PathList
    from cenir.mpm  import B1mapContainer, B1mapPreprocessing

    session = PathList("/data/sub1")
    b1map   = B1mapContainer.from_pathlist(mag  =session.gdir(r"b1map_3DREAM$"      ).gfile(r"\.nii$"),
                                           field=session.gdir(r"b1map_3DREAM_relB1$").gfile(r"\.nii$"))
    b1prep  = B1mapPreprocessing(b1map   =b1map,
                                 target  =session.gdir(r"_mt0_.*_c9$").gfile(r"_e1\.nii$"),  # 1 file
                                 work_dir=session / "work" / "b1map",
                                 scale   =1/1000)
    b1prep.print()    # the inputs, then each step: done or why it runs, its command line, its inputs and outputs
    b1prep.run()      # checks the tools (ANTs), then runs the steps not done yet
    b1prep.result     # PathList of 1 file: the B1 map on the target grid, ready for the fit
"""

from __future__ import annotations

import os
from pathlib import Path

from cenir.path     import PathList
from cenir.workflow import CommandStep, Step, Workflow

from .container import B1mapContainer

__all__ = ["B1mapPreprocessing"]  # public API


class B1mapPreprocessing(Workflow):
    r"""The B1+ field of ONE B1 map, made ready for a quantitative fit: on the grid of a target image, scaled, smoothed.

        b1prep = B1mapPreprocessing(b1map=b1map, target=target, work_dir=work_dir, scale=1/1000)
        b1prep.run()
        b1prep.result     # PathList of 1 file: work_dir/b1map_4_field_smoothed.nii

    The 4 steps (ANTs), each one writes in `work_dir`:
      1. register : the magnitude (.mag, anatomical) onto the target, rigid  -> .transform, .mag_registered (to check the registration)
      2. reslice  : the field (.field) moved with this transform, onto the grid of the target -> .field_resliced
      3. scale    : multiplied by `scale`, so that 1.0 means "no B1 inhomogeneity"            -> .field_scaled
      4. smooth   : gaussian, `sigma` in mm                                                    -> .field_smoothed (= .result)

    The field is not registered itself (no anatomy in it): it moves with the magnitude, acquired at the same time.

    Arguments:
      b1map         B1mapContainer: .mag and .field, 1 file each
      target        PathList of 1 file: the image the B1 map goes onto (e.g. the 1st echo of the target contrast)
      work_dir      where the files are written (created by run())
      scale         factor applied to the field, e.g. 1/1000 for the 3DREAM relB1 (1000 <-> B1 = 1.0)
      sigma         smoothing, gaussian sigma in mm (default 8.0)
      interpolation of the field in step 2, an antsApplyTransforms interpolation (default "Linear":
                    no ringing on a smooth field, unlike LanczosWindowedSinc)

    Nothing is read or written when the object is made: print() shows the plan, run() does it.
    run() runs only what is needed (see Workflow): after changing `sigma`, only the smooth step ; after changing `scale`,
    the scale step and the smooth step (its input changed) ; after a new target, every step.
    """

    NAME  = "b1map"
    TOOLS = {
        "antsRegistration"   : "ANTs",
        "antsApplyTransforms": "ANTs",
        "ImageMath"          : "ANTs",
        "SmoothImage"        : "ANTs",
    }

    def __init__(self,
                 b1map        : B1mapContainer,
                 target       : PathList,
                 work_dir     : str | os.PathLike[str] | PathList,
                 scale        : float,
                 sigma        : float = 8.0,
                 interpolation: str   = "Linear",
                 ) -> None:
        super().__init__(work_dir)
        if scale <= 0: raise ValueError(f"scale must be > 0, got {scale}")
        if sigma <= 0: raise ValueError(f"sigma must be > 0 (mm), got {sigma}")

        # inputs: ONE file each
        self.mag   : PathList = PathList(_one_path("b1map.mag"  , b1map.mag  ))
        self.field : PathList = PathList(_one_path("b1map.field", b1map.field))
        self.target: PathList = PathList(_one_path("target"     , target     ))

        # settings
        self.scale        : float = scale
        self.sigma        : float = sigma
        self.interpolation: str   = interpolation

        # outputs, in work_dir (the numbers give the order of the steps)
        self.transform_prefix: PathList = self.work_dir / "b1map_mag_to_target_"  # antsRegistration adds `0GenericAffine.mat`
        self.transform       : PathList = self.work_dir / "b1map_mag_to_target_0GenericAffine.mat"
        self.mag_registered  : PathList = self.work_dir / "b1map_1_mag_registered.nii"
        self.field_resliced  : PathList = self.work_dir / "b1map_2_field_resliced.nii"
        self.field_scaled    : PathList = self.work_dir / "b1map_3_field_scaled.nii"
        self.field_smoothed  : PathList = self.work_dir / "b1map_4_field_smoothed.nii"

    @property
    def result(self) -> PathList:
        """The final B1 map: .field_smoothed (on the target grid, scaled, smoothed)."""
        return self.field_smoothed

    def steps(self) -> list[Step]:
        """The 4 steps, in order: their command lines, inputs and outputs. Nothing is run."""
        mag      = str(self.mag             [0])
        field    = str(self.field           [0])
        target   = str(self.target          [0])
        prefix   = str(self.transform_prefix[0])
        mag_reg  = str(self.mag_registered  [0])
        resliced = str(self.field_resliced  [0])
        scaled   = str(self.field_scaled    [0])
        smoothed = str(self.field_smoothed  [0])
        return [
            CommandStep(name    = "register",
                        command = ["antsRegistration",
                                   "--dimensionality"              , "3",
                                   "--random-seed"                 , "1",  # reproducible: else the sampling changes at each run (~0.3 mm)
                                   "--output"                      , f"[{prefix},{mag_reg}]",
                                   "--collapse-output-transforms"  , "1",
                                   "--interpolation"               , "Linear",
                                   "--winsorize-image-intensities" , "[0.005,0.995]",
                                   "--use-histogram-matching"      , "0",
                                   "--transform"                   , "Rigid[0.1]",
                                   "--metric"                      , f"MI[{target},{mag},1,32,Regular,0.25]",
                                   "--convergence"                 , "[500x250x100,1e-6,10]",
                                   "--shrink-factors"              , "4x2x1",
                                   "--smoothing-sigmas"            , "2x1x0vox"],
                        inputs  = self.target + self.mag,
                        outputs = self.transform + self.mag_registered),
            CommandStep(name    = "reslice",
                        command = ["antsApplyTransforms",
                                   "--dimensionality"              , "3",
                                   "--input"                       , field,
                                   "--reference-image"             , target,
                                   "--transform"                   , str(self.transform[0]),
                                   "--interpolation"               , self.interpolation,
                                   "--output"                      , resliced],
                        inputs  = self.field + self.target + self.transform,
                        outputs = self.field_resliced.copy()),
            CommandStep(name    = "scale",
                        command = ["ImageMath", "3", scaled, "m", resliced, repr(float(self.scale))],
                        inputs  = self.field_resliced.copy(),
                        outputs = self.field_scaled.copy()),
            CommandStep(name    = "smooth",
                        command = ["SmoothImage", "3", scaled, repr(float(self.sigma)), smoothed, "1"],  # 1: sigma in mm (default 0: in voxels)
                        inputs  = self.field_scaled.copy(),
                        outputs = self.field_smoothed.copy()),
        ]

    def header(self) -> list[str]:
        """The first lines of structure(): the inputs and the settings."""
        return [
            "B1mapPreprocessing",
            f"mag          : {self.mag     [0]}",
            f"field        : {self.field   [0]}",
            f"target       : {self.target  [0]}",
            f"work_dir     : {self.work_dir[0]}",
            f"scale        : {self.scale}",
            f"sigma        : {self.sigma} mm",
            f"interpolation: {self.interpolation}",
        ]


###############################################################################
# internals
###############################################################################

def _one_path(name: str, pathlist: PathList) -> Path:
    """The ONE path of `pathlist` (groups do not matter). ValueError for 0 or several paths."""
    paths = pathlist.flatten()
    if len(paths) != 1:
        raise ValueError(f"{name}: expected 1 file, got {len(paths)}:\n{pathlist.structure()}")
    path = paths[0]
    assert isinstance(path, Path)
    return path
