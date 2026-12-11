"""MPM tools. Import them with `from cenir.mpm import MultiContrastContainer, MagPhaseContainer, ...`

  MagPhaseContainer        magnitude (.m) and phase (.p) of ONE MRI sequence  (help(MagPhaseContainer))
  MultiContrastContainer   one MagPhaseContainer per contrast of a protocol  (help(MultiContrastContainer))
  B1mapContainer           magnitude (.mag) and B1+ field (.field) of ONE B1 map sequence  (help(B1mapContainer))
  JSPqMTContrast           contrasts of the JSPqMT protocol: mt0 mtw pdw t1w
  ClassicMPMContrast       contrasts of the classic MPM protocol: t1w pdw mtw
"""

from .container import MagPhaseContainer, MultiContrastContainer, B1mapContainer
from .contrast  import JSPqMTContrast, ClassicMPMContrast

__all__ = ["MagPhaseContainer", "MultiContrastContainer", "B1mapContainer", "JSPqMTContrast", "ClassicMPMContrast"]  # public API
