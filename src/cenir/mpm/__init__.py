"""MPM tools. Import them with `from cenir.mpm import MultiContrastContainer, MagPhaseContainer, ...`

  MagPhaseContainer        magnitude (.m) and phase (.p) of ONE MRI sequence  (help(MagPhaseContainer))
  MultiContrastContainer   one MagPhaseContainer per contrast of a protocol  (help(MultiContrastContainer))
  JSPqMTContrast           contrasts of the JSPqMT protocol: mt0 mtw pdw t1w
  ClassicMPMContrast       contrasts of the classic MPM protocol: t1w pdw mtw
"""

from .container import MagPhaseContainer, MultiContrastContainer
from .contrast  import JSPqMTContrast, ClassicMPMContrast

__all__ = ["MagPhaseContainer", "MultiContrastContainer", "JSPqMTContrast", "ClassicMPMContrast"]  # public API
