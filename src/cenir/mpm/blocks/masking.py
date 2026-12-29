"""Masking workflows
MultiContrastMasking: the 1st echo of each contrast is masked, then the masks are merged into one.
MaskFirstEcho: the 1st echo of each contrast is masked, then the masks are refined (dilate, close, fill-holes, erode)
"""

from __future__ import annotations

import os

from cenir.path     import PathList
from cenir.workflow import CommandStep, Step, Workflow

from cenir.mpm.container import MultiContrastContainer

__all__ = ["MultiContrastMasking", "MaskFirstEcho"]  # public API


class MultiContrastMasking(Workflow):
    """MultiContrastMasking: the 1st echo of each contrast is masked, then the masks are merged into one.
    1. Synthstrip on each 1st echo (all contrasts)
    2. QSMxT runs an OR on all masks, with refinement : dilate, close holes, erode
    This mask is used for 4D denoising on the combined multi-contrast data.
    Masking is not mandatory for this step, but it reduces computation time massively.
    And looking at the masks can also be a quick QC.
    """
    NAME = "multicontrastmasking"
    TOOLS = {"SynthStrip": ["mri_synthstrip"],
             "QSMxT"     : ["qsmxt"]}

    def __init__(self,
                 files  : MultiContrastContainer[PathList],
                 workdir: str | os.PathLike[str],
                 name   : str | None = None,  # None: NAME, "multicontrastmasking"
                ) -> None:
        super().__init__(workdir, name)

        # inputs
        self.files: MultiContrastContainer[PathList] = files

        # setttings

        # outputs
        self.individual_mask: MultiContrastContainer[PathList] = MultiContrastContainer(files.contrasts)
        for con in self.files.contrasts:
            self.individual_mask[con].m = self.workdir / f"mask_{con}.nii"
        self.merged_mask: PathList = self.workdir / "mask_denoising.nii"

    @property
    def result(self) -> PathList:
        """The final mask: .merged_mask"""
        return self.merged_mask

    def steps(self) -> list[Step]:
        """Mask each contrast 1st echo, then merge them after some refinement"""
        step_list: list[Step] = []

        for con in self.files.contrasts:
            mask_contrast = CommandStep(
                name    = f"masking_echo1_{con}",
                command = f"""
                    mri_synthstrip
                        --image  {self.files[con].m.item(0)  :in }
                        --mask   {self.individual_mask[con].m:out}
                        --border 2
                """,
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
                    --output {self.merged_mask:out}
                    {self.individual_mask.m:in}
                """,
        )
        step_list.append(merge_masks)

        return step_list

    def header(self) -> list[str]:
        """The lines under workdir in structure(): the contrasts."""
        return [f"contrasts: {self.files.contrasts.__name__}, {len(self.files)} contrasts"]


class MaskFirstEcho(Workflow):
    """MaskFirstEcho
    1. Synthstrip on each 1st echo (all contrasts)
    2. QSMxT runs refinement : dilate, close holes, erode
    """
    NAME = "maskfirstecho"
    TOOLS = {"SynthStrip": ["mri_synthstrip"],
             "QSMxT"     : ["qsmxt"]}

    def __init__(self,
                 files  : MultiContrastContainer[PathList],
                 workdir: str | os.PathLike[str],
                 name   : str | None = None,
                ) -> None:
        super().__init__(workdir, name)

        # inputs
        self.files: MultiContrastContainer[PathList] = files

        # settings
        self.first_echo: MultiContrastContainer[PathList] = MultiContrastContainer(files.contrasts)

        # outputs
        self.mask_raw  : MultiContrastContainer[PathList] = MultiContrastContainer(files.contrasts)
        self.mask_clean: MultiContrastContainer[PathList] = MultiContrastContainer(files.contrasts)
        for con in files.contrasts:
            self.first_echo[con].m = self.files[con].m.item(0)
            self.mask_raw  [con].m = self.workdir / self.first_echo[con].m.add_prefix('mask_').add_to_stem('_raw'  ).name
            self.mask_clean[con].m = self.workdir / self.first_echo[con].m.add_prefix('mask_').add_to_stem('_clean').name

    @property
    def result(self) -> PathList:
        """Cleaned (i.e. refined) masks of the first echo of each contrast"""
        return self.mask_clean.m

    def steps(self) -> list[Step]:
        step_list: list[Step] = []

        for con in self.files.contrasts:

            step_mask_raw = CommandStep(
                name    = f"synthstrip_{con}",
                command = f"""
                    mri_synthstrip
                        --image  {self.first_echo[con].m:in }
                        --mask   {self.mask_raw  [con].m:out}
                        --border 2
                """,
            )
            step_list.append(step_mask_raw)

            step_mask_clean = CommandStep(
                name    = f"qsmxt_maskclean_{con}",
                command = f"""
                    qsmxt mask dilate
                        --iterations 2
                        --op close:1
                        --op fill-holes:0
                        --op erode:2
                        --output {self.mask_clean[con].m:out}
                        {self.mask_raw[con].m:in}
                """,
            )
            step_list.append(step_mask_clean)

        return step_list

    def header(self) -> list[str]:
        return [f"contrasts: {self.files.contrasts.__name__}, {len(self.files)} contrasts"]
