"""MultiContrastMasking: the 1st echo of each contrast is masked, then the masks are merged into one."""

from __future__ import annotations

import os

from cenir.path     import PathList
from cenir.workflow import CommandStep, Step, Workflow

from ..container import MultiContrastContainer

__all__ = ["MultiContrastMasking"]  # public API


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
        """The lines under work_dir in structure(): the contrasts."""
        return [f"contrasts: {self.files.contrasts.__name__}, {len(self.files)} contrasts"]
