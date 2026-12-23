r"""B1mapPreprocessing: the B1+ field of a B1 map, registered onto a target image, resliced, scaled and smoothed.
MultiContrastPreprocessing: the magnitude of every echo of every contrast, denoised, then registered onto a target contrast.

Typical use:
    from cenir.path import PathList
    from cenir.mpm  import B1mapContainer, B1mapPreprocessing

    session = PathList("/data/sub1")
    b1map   = B1mapContainer.from_pathlist(mag  =session.gdir(r"b1map_3DREAM$"      ).gfile(r"\.nii$"),
                                           field=session.gdir(r"b1map_3DREAM_relB1$").gfile(r"\.nii$"))
    b1prep  = B1mapPreprocessing(b1map   =b1map,
                                 target  =session.gdir(r"_mt0_.*_c9$").gfile(r"_e1\.nii$"),  # 1 file
                                 work_dir=session / "work" / "b1map")
    b1prep.print()    # the inputs, then each step: done or to do, its command line, its inputs and outputs
    b1prep.run()      # checks the tools (ANTs), then runs the steps not done yet
    b1prep.result     # PathList of 1 file: the B1 map on the target grid, ready for the fit
"""

from __future__ import annotations

import math
import os
from enum import StrEnum

from cenir.path     import PathList
from cenir.workflow import CommandStep, Step, Workflow

from .container import B1mapContainer, MultiContrastContainer

__all__ = ["B1mapPreprocessing", "MultiContrastPreprocessing"]  # public API


class B1mapPreprocessing(Workflow):
    r"""The B1+ field of ONE B1 map, made ready for a quantitative fit: on the grid of a target image, scaled, smoothed.

        b1prep = B1mapPreprocessing(b1map=b1map, target=target, work_dir=work_dir)
        b1prep.run()
        b1prep.result     # PathList of 1 file: work_dir/b1map_4_field_smoothed.nii

    The 4 steps (ANTs), each one writes in `work_dir`:
      1. register : the magnitude (.mag, anatomical) onto the target, rigid  -> .transform, .mag_registered (to check the registration)
      2. reslice  : the field (.field) moved with this transform, onto the grid of the target -> .field_resliced
      3. scale    : multiplied by `scale`, so that 1.0 means "no B1 inhomogeneity"            -> .field_scaled
      4. smooth   : gaussian, `fwhm` in mm                                                     -> .field_smoothed (= .result)

    The field is not registered itself (no anatomy in it): it moves with the magnitude, acquired at the same time.

    Arguments:
      b1map         B1mapContainer: .mag and .field, 1 file each
      target        PathList of 1 file: the image the B1 map goes onto (e.g. the 1st echo of the target contrast)
      work_dir      where the files are written (created by run())
      scale         factor applied to the field, so that 1.0 means "no B1 inhomogeneity"
                    (default: from the JSON sidecar of the field, see B1mapContainer.infer_scale())
      fwhm          smoothing, gaussian FWHM in mm (default 8.0)
      interpolation of the field in step 2, an antsApplyTransforms interpolation (default "Linear")

    Nothing is read or written when the object is made (only the JSON sidecar of the field is read, when `scale` is not given):
    print() shows the plan, run() does it.
    run() skips the steps whose files exist in `work_dir` (see Workflow). After a change, the old files are kept: delete the
    first one to make again, then use run(redo_next_steps=True) to run its step AND the next ones (or use another work_dir):
      new fwhm                   -> delete b1map_4_field_smoothed.nii
      new scale                  -> delete b1map_3_field_scaled.nii
      new interpolation          -> delete b1map_2_field_resliced.nii
      new b1map or target        -> delete b1map_1_mag_registered.nii
    """

    NAME  = "b1map"
    TOOLS = {"ANTs": ["antsRegistration", "antsApplyTransforms", "ImageMath", "SmoothImage"]}

    def __init__(self,
                 b1map        : B1mapContainer,
                 target       : PathList,
                 work_dir     : str | os.PathLike[str],
                 scale        : float | None = None,  # None: from the JSON sidecar of the field
                 fwhm         : float        = 8.0,
                 interpolation: str          = "Linear",
                 name         : str | None   = None,  # None: NAME, "b1map"
                 ) -> None:
        super().__init__(work_dir, name)

        # inputs: ONE file each
        self.mag   : PathList = b1map.mag  .check_single("b1map.mag"  )
        self.field : PathList = b1map.field.check_single("b1map.field")
        self.target: PathList = target     .check_single("target"     )

        # settings
        if scale is None:
            scale        = b1map.infer_scale()
            scale_origin = "from the JSON sidecar"
        else:
            scale_origin = "given"
        if scale <= 0: raise ValueError(f"scale must be > 0, got {scale}")
        if fwhm  <= 0: raise ValueError(f"fwhm must be > 0 (mm), got {fwhm}")
        self.scale        : float = float(scale)
        self.scale_origin : str   = scale_origin  # shown by print()
        self.fwhm         : float = float(fwhm)
        self.interpolation: str   = interpolation

        # outputs, in work_dir (the numbers give the order of the steps)
        self.transform_prefix: PathList = self.work_dir / "b1map_1_mag_to_target_"  # antsRegistration adds `0GenericAffine.mat`
        self.transform       : PathList = self.work_dir / "b1map_1_mag_to_target_0GenericAffine.mat"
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

        # rigid                : same head, same session: it only moved
        # MI                   : the 2 images do not have the same contrast
        # no initial alignment : same session, the images are already almost aligned by their headers
        # random-seed          : for reproducibility
        register = CommandStep(
            name    = "register",
            command = f"""
                antsRegistration
                    --dimensionality              3
                    --random-seed                 42
                    --output                      [{self.transform_prefix},{self.mag_registered}]
                    --collapse-output-transforms  1
                    --interpolation               Linear
                    --winsorize-image-intensities [0.005,0.995]
                    --use-histogram-matching      0
                    --transform                   Rigid[0.1]
                    --metric                      MI[{self.target},{self.mag},1,32,Regular,0.25]
                    --convergence                 [500x250x100,1e-6,10]
                    --shrink-factors              4x2x1
                    --smoothing-sigmas            2x1x0vox
                """,
            inputs  = self.target + self.mag,
            outputs = self.transform + self.mag_registered,
        )

        # interpolation    : "Linear" is enough, the B1+ field varies smoothly and is smoothed after. On a 3DREAM (4 mm -> 1 mm, FWHM 8 mm),
        #                    LanczosWindowedSinc changes the result by 0.15 % on average. Also linear in Kent et al. 2023, doi.org/10.1002/mrm.29497
        # output-data-type : float is enough for the file (default: double, 2 times bigger). The computation stays in double
        reslice = CommandStep(
            name    = "reslice",
            command = f"""
                antsApplyTransforms
                    --dimensionality   3
                    --input            {self.field}
                    --reference-image  {self.target}
                    --transform        {self.transform}
                    --interpolation    {self.interpolation}
                    --output-data-type float
                    --output           {self.field_resliced}
                """,
            inputs  = self.field + self.target + self.transform,
            outputs = self.field_resliced,
        )

        scale = CommandStep(
            name    = "scale",
            command = f"ImageMath 3 {self.field_scaled} m {self.field_resliced} {self.scale}",
            inputs  = self.field_resliced,
            outputs = self.field_scaled,
        )

        # fwhm: 8 mm is the usual value, at 3T (Lutti et al. 2010, hMRI toolbox) and at 7T (Lipp et al. 2023).
        # At 7T the B1+ field varies more: do not use a much larger value.
        # SmoothImage needs a sigma: FWHM = 2.3548 * sigma. The last 1: sigma in mm (default 0: in voxels)
        smooth = CommandStep(
            name    = "smooth",
            command = f"SmoothImage 3 {self.field_scaled} {self.fwhm / _FWHM_PER_SIGMA:.4f} {self.field_smoothed} 1",
            inputs  = self.field_scaled,
            outputs = self.field_smoothed,
        )

        return [register, reslice, scale, smooth]

    def header(self) -> list[str]:
        """The lines under the title in structure(): the inputs and the settings."""
        return [
            f"mag          : {self.mag}",
            f"field        : {self.field}",
            f"target       : {self.target}",
            f"work_dir     : {self.work_dir}",
            f"scale        : {self.scale} ({self.scale_origin})",
            f"fwhm         : {self.fwhm} mm",
            f"interpolation: {self.interpolation}",
        ]


class MultiContrastPreprocessing(Workflow):
    r"""The magnitude of every echo of every contrast, made ready for the fits: denoised, then registered onto a target contrast.

        preproc = MultiContrastPreprocessing(files=files, work_dir=work_dir)
        preproc.run()

    The steps are not written yet: only the inputs.

    Arguments:
      files         MultiContrastContainer of PathList: the magnitude (.m) and phase (.p) files of each contrast
      work_dir      where the files are written (created by run())
    """

    NAME = "multicontrast"
    TOOLS = {}

    def __init__(self,
                 files   : MultiContrastContainer[PathList],
                 work_dir: str | os.PathLike[str],
                 name    : str | None = None,  # None: NAME, "multicontrast"
                 ) -> None:
        super().__init__(work_dir, name)

        self.contrasts: type[StrEnum]                    = files.contrasts
        self.files    : MultiContrastContainer[PathList] = files
        self.target   : StrEnum                          = list(self.contrasts)[0] # first contrast is the target

    @property
    def result(self) -> PathList:
        """No result yet: the last steps are not written."""
        return PathList()

    def steps(self) -> list[Step | Workflow]:
        """"""

        step_list:list[Step | Workflow] = []

        # mask 1st echo of each contrast, refine them, and merge them
        WF_mask_for_denoising = MultiContrastMasking(files   =self.files,
                                                     work_dir=self.get_next_step_workdir(step_list, "Denoising"))
        step_list.append(WF_mask_for_denoising)

        return step_list

    def header(self) -> list[str]:
        """The lines under the title in structure(): the inputs."""
        lines = [f"contrasts: {self.files.contrasts.__name__}, {len(self.files)} contrasts, {self.files.count} echoes"]
        for con in self.files:
            lines.append(f"  {con}: {len(self.files[con])} echoes")
        lines += [
            f"work_dir : {self.work_dir}",
        ]
        return lines


class MultiContrastMasking(Workflow):
    """
    """
    NAME = "multicontrastmasking"
    TOOLS = {"SynthStrip": ["mri_synthstrip"],
             "QSMxT"     : ["qsmxt"]}

    def __init__(self,
                 files   : MultiContrastContainer[PathList],
                 work_dir: str | os.PathLike[str],
                 name    : str | None = None,  # None: NAME, "multicontrastmasking"
                ) -> None:
        super().__init__(work_dir, name)
        self.files: MultiContrastContainer[PathList] = files

        # outputs
        self.individual_mask: MultiContrastContainer[PathList] = MultiContrastContainer(files.contrasts)
        for con in self.files.contrasts:
            self.individual_mask[con].m = self.work_dir / f"mask_{con}.nii"
        self.merged_mask: PathList = self.work_dir / "mask_denoising.nii"

    @property
    def result(self) -> PathList:
        """The final mask: .merged_mask"""
        return self.merged_mask

    def steps(self) -> list[Step]:
        """Mask each contrast 1st echo, then merge them after some refinement"""
        step_list: list[Step] = []

        for con in self.files.contrasts:
            mask_contrast = CommandStep(
                name    = f"Masking_echo1_{con}",
                command = f"""
                    mri_synthstrip
                        --image  {self.files[con].m.item(0)}
                        --mask   {self.individual_mask[con].m}
                        --border 2
                """,
                inputs  = self.files[con].m.item(0),
                outputs = self.individual_mask[con].m,
            )
            step_list.append(mask_contrast)

        merge_masks = CommandStep(
            name    = "Masking_merge",
            command = f"""
                qsmxt mask or
                    --op     dilate:2
                    --op     close:1
                    --op     fill-holes:0
                    --op     erode:2
                    --output {self.merged_mask}
                    {self.individual_mask.m}
                """,
            inputs  = self.individual_mask.m,
            outputs = self.merged_mask,
        )
        step_list.append(merge_masks)

        return step_list

    def header(self) -> list[str]:
        """For display"""
        lines = [f"contrasts: {self.files.contrasts.__name__}, {len(self.files)} contrasts"]
        lines += [
            f"work_dir : {self.work_dir}",
        ]
        return lines


###############################################################################
# internals
###############################################################################

_FWHM_PER_SIGMA = 2 * math.sqrt(2 * math.log(2))  # 2.3548: FWHM of a gaussian = 2.3548 * its sigma

