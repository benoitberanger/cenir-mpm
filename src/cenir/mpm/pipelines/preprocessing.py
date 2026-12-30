"""MultiContrastPreprocessing: the magnitude of every echo of every contrast, denoised, then registered onto a target contrast."""

from __future__ import annotations

import os
from enum import StrEnum

from cenir.path     import PathList
from cenir.workflow import Step, Workflow

from cenir.mpm.container           import MultiContrastContainer
from cenir.mpm.blocks.masking      import MultiContrastMasking, MaskFirstEcho
from cenir.mpm.blocks.denoising    import tMPPCA
from cenir.mpm.blocks.registration import MultiContrastRegistration

__all__ = ["MultiContrastPreprocessing"]  # public API


class MultiContrastPreprocessing(Workflow):
    r"""The magnitude of every echo of every contrast, made ready for the fits: denoised, then registered onto a target contrast.

        preproc = MultiContrastPreprocessing(files=files, workdir=workdir)
        preproc.run()

    The steps are not written yet: only the inputs.

    Arguments:
      files         MultiContrastContainer of PathList: the magnitude (.m) and phase (.p) files of each contrast
      workdir       where the files are written (created by run())
    """

    NAME = "multicontrast"
    TOOLS = {}

    def __init__(self,
                 files  : MultiContrastContainer[PathList],
                 workdir: str | os.PathLike[str],
                 name   : str | None = None,  # None: NAME, "multicontrast"
                 ) -> None:
        super().__init__(workdir, name)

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

        #######################################################################
        # Denoising
        workdir_denoising = self.workdir / "01_Denoising"

        WF_mask_for_denoising = MultiContrastMasking(
            files   = self.files,
            workdir = workdir_denoising)
        step_list.append(WF_mask_for_denoising)

        WF_tmppca_denoising = tMPPCA(
            files_raw = self.files,
            mask      = WF_mask_for_denoising.merged_mask,
            workdir   = workdir_denoising,
        )
        step_list.append(WF_tmppca_denoising)

        #######################################################################
        # Masking the cleaned first echo of each contrast
        workdir_masking = self.workdir / "02_Masking"

        WF_maskfirstecho = MaskFirstEcho(
            files   = WF_tmppca_denoising.files_den,
            workdir = workdir_masking,
        )
        step_list.append(WF_maskfirstecho)

        #######################################################################
        # Register to 1st echo of target (first) contrast
        workdir_registration = self.workdir / "03_Registration"

        WF_multicontrast_registration = MultiContrastRegistration(
            files   = WF_tmppca_denoising.files_den,
            masks   = WF_maskfirstecho.mask_clean,
            workdir = workdir_registration,
        )
        step_list.append(WF_multicontrast_registration)

        return step_list

    def header(self) -> list[str]:
        """The lines under workdir in structure(): the inputs."""
        lines = [f"contrasts: {self.files.contrasts.__name__}, {len(self.files)} contrasts, {self.files.count} echoes"]
        for con in self.files:
            lines.append(f"  {con}: {len(self.files[con])} echoes")
        return lines
