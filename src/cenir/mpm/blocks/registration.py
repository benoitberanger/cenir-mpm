"""Registration workflows
MultiContrastRegistration: 1st echo of each contrast and apply same transform to all other echos
"""

from __future__ import annotations

import os
from enum import StrEnum

from cenir.path     import PathList
from cenir.workflow import CommandStep, Step, Workflow

from cenir.mpm.container import MultiContrastContainer

__all__ = ["MultiContrastRegistration"]  # public API

class MultiContrastRegistration(Workflow):
    """MultiContrastRegistration: 1st echo of each contrast and apply same transform to all other echos
    1. antsRegistration 1st
    2.
    """
    NAME = "multicontrastregistration"
    TOOL = {"ANTs" : ["antsRegistration", "antsApplyTransforms"]}

    def __init__(self,
                 files  : MultiContrastContainer[PathList],
                 masks  : MultiContrastContainer[PathList],
                 workdir: str | os.PathLike[str],
                 name   : str | None      = None,
                ) -> None:
        super().__init__(workdir, name)

        # inputs
        self.files: MultiContrastContainer[PathList] = files
        self.masks: MultiContrastContainer[PathList] = masks

        # setttings
        self.target_contrast: StrEnum  = list(files.contrasts)[0]
        self.target_image   : PathList = files[self.target_contrast].m.item(0)
        self.target_mask    : PathList = masks[self.target_contrast].m.item(0)

        # outputs

    @property
    def result(self) -> PathList:
        """No result yet: the last steps are not written"""
        return PathList()

    def steps(self) -> list[Step]:
        """"""
        step_list:list[Step] = []
        return step_list
