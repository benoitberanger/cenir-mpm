r"""
"""

from __future__ import annotations

import os
from enum import StrEnum

from cenir.path          import PathList
from cenir.checks        import check_single_pathlist
from cenir.workflow      import CommandStep, Step, Workflow
from cenir.mpm.container import MultiContrastContainer
from cenir.nifti         import step_merge_to_4d, step_split_to_3d

__all__ = ["tMPPCA"]  # public API


class tMPPCA(Workflow):
    r"""
    """

    NAME  = "tmppca"
    TOOLS = {"tMPPCA": ["denoise-tmppca"]}

    def __init__(self,
                 files_raw    : MultiContrastContainer[PathList],
                 workdir      : str | os.PathLike[str],
                 name         : str | None                    = None,
                 mask         : str | os.PathLike[str] | None = None,
                 window       : tuple[int,int,int]            = (5,5,5),
                 phase_scaling: int | float                   = 4096, # Siemens phase is [-4096 4095]
                 ) -> None:
        super().__init__(workdir, name)

        # inputs
        self.files_raw    : MultiContrastContainer[PathList] = files_raw
        self.mask = check_single_pathlist(PathList(mask)) if mask is not None else None
        self.window       : tuple[int,int,int]               = window
        self.phase_scaling: int | float                      = phase_scaling

        # settings
        self.has_mask : bool = self.mask is not None
        self.has_phase: bool = files_raw.p.count > 0
        self.contrasts_mag:list[StrEnum] = list(files_raw.contrasts)
        self.contrasts_pha:list[StrEnum] = list(files_raw.contrasts) if self.has_phase else []
        # no phase -> empty list: the phase loops do nothing

        # outputs
        self.merged_raw: MultiContrastContainer[PathList] = MultiContrastContainer(files_raw.contrasts)
        self.merged_den: MultiContrastContainer[PathList] = MultiContrastContainer(files_raw.contrasts)
        self.files_den : MultiContrastContainer[PathList] = MultiContrastContainer(files_raw.contrasts)
        for con in self.contrasts_mag:
            self.merged_raw[con].m = self.workdir / f"merged_raw_mag_{con}.nii"
            self.merged_den[con].m = self.workdir / f"merged_den_mag_{con}.nii"
            for info in files_raw[con].json.m:
                self.files_den[con].m += self.workdir / f"den_mag_{con}_e{info['EchoNumber']:02d}.nii"
        for con in self.contrasts_pha:
            self.merged_raw[con].p = self.workdir / f"merged_raw_pha_{con}.nii"
            self.merged_den[con].p = self.workdir / f"merged_den_pha_{con}.nii"
            for info in files_raw[con].json.p:
                self.files_den[con].p += self.workdir / f"den_pha_{con}_e{info['EchoNumber']:02d}.nii"

    @property
    def result(self) -> PathList:
        """"""
        return self.merged_den.m + self.merged_den.p

    def steps(self) -> list[Step]:
        """"""
        step_list: list[Step] = []

        #######################################################################
        # 3D -> 4D

        for con in self.contrasts_mag:
            merge_mag_con = step_merge_to_4d(
                step_name = f"merge_mag_{con}",
                images_3D = self.files_raw[con].m,
                image_4D  = self.merged_raw[con].m,
            )
            step_list.append(merge_mag_con)

        for con in self.contrasts_pha:
            merge_pha_con = step_merge_to_4d(
                step_name = f"merge_pha_{con}",
                images_3D = self.files_raw[con].p,
                image_4D  = self.merged_raw[con].p,
            )
            step_list.append(merge_pha_con)

        #######################################################################
        # tMPPCA

        contrasts = self.files_raw.contrasts # shortcut

        # prep mag
        mag_raw = ",".join(f"{self.merged_raw[con].m:in }" for con in contrasts)
        mag_den = ",".join(f"{self.merged_den[con].m:out}" for con in contrasts)

        # mask ?
        mask_option:str = ""
        if self.has_mask:
            mask_option = f"--mask {self.mask:in}"

        # phase ?
        phase_option: str = ""
        if self.has_phase:
            pha_raw = ",".join(f"{self.merged_raw[con].p:in }" for con in contrasts)
            pha_den = ",".join(f"{self.merged_den[con].p:out}" for con in contrasts)
            phase_option = f"""
                --phase_in  {pha_raw}
                --phase_out {pha_den}
                --phase_in_scaling  {self.phase_scaling}
                --phase_out_scaling {self.phase_scaling}
            """

        window:str = ",".join(str(size) for size in self.window)

        denoise_step = CommandStep(
            name    = "denoise-tmppca",
            command = f"""
                denoise-tmppca
                    {mag_raw}
                    {mag_den}
                    --window {window}
                    {mask_option}
                    {phase_option}
            """
        )
        step_list.append(denoise_step)

        #######################################################################
        # 4D -> 3D

        for con in self.contrasts_mag:
            split_mag_con = step_split_to_3d(
                step_name = f"split_mag_{con}",
                image_4D  = self.merged_den[con].m,
                images_3D = self.files_den[con].m,
            )
            step_list.append(split_mag_con)

        for con in self.contrasts_pha:
            split_pha_con = step_split_to_3d(
                step_name = f"split_pha_{con}",
                image_4D  = self.merged_den[con].p,
                images_3D = self.files_den[con].p,
            )
            step_list.append(split_pha_con)

        return step_list

    def header(self) -> list[str]:
        """"""
        return [
            f"contrasts: {self.files_raw.contrasts.__name__}, {len(self.files_raw)} contrasts",
            f'total number of files for the 4D denoising: {self.files_raw.m.count}',
            f'complex denoising: {self.has_phase}',
            f'denoise in mask: {self.has_mask}',
        ]
