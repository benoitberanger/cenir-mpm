"""The contrasts of each MPM protocol, as StrEnum.

The order of the members is the order of the loops (`for con in files:`), and the order of the 4D concatenation.
MultiContrastContainer accepts any StrEnum: a script can also define its own.
"""

from enum import StrEnum

__all__ = ["JSPqMTContrast", "ClassicMPMContrast"]  # public API


class JSPqMTContrast(StrEnum):
    """JSPqMT protocol with 4 contrasts: mt0, mtw, pdw, t1w"""
    mt0 = "mt0"
    mtw = "mtw"
    pdw = "pdw"
    t1w = "t1w"


class ClassicMPMContrast(StrEnum):
    """Classic MPM protocol with 3 contrasts: t1w, pdw, mtw"""
    t1w = "t1w"
    pdw = "pdw"
    mtw = "mtw"
