"""MPM tools. Import them with `from cenir.mpm import MultiContrastContainer, MagPhaseContainer, ...`

  MagPhaseContainer        magnitude (.m) and phase (.p) of ONE MRI sequence  (help(MagPhaseContainer))
  MultiContrastContainer   one MagPhaseContainer per contrast of a protocol  (help(MultiContrastContainer))
  B1mapContainer           magnitude (.mag) and B1+ field (.field) of ONE B1 map sequence  (help(B1mapContainer))
  JSPqMTContrast           contrasts of the JSPqMT protocol: mt0 mtw pdw t1w
  ClassicMPMContrast       contrasts of the classic MPM protocol: t1w pdw mtw
  B1mapPreprocessing       B1+ field registered onto a target, resliced, scaled, smoothed (ANTs)  (help(B1mapPreprocessing))
  Step                     one step of a preprocessing: its command line and its outputs
  check_tools              checks that external tools (ANTs, FSL, AFNI ...) are in the PATH
  MissingToolError         error of check_tools
"""

from .container     import MagPhaseContainer, MultiContrastContainer, B1mapContainer
from .contrast      import JSPqMTContrast, ClassicMPMContrast
from .preprocessing import B1mapPreprocessing, Step
from .tools         import check_tools, MissingToolError

__all__ = ["MagPhaseContainer", "MultiContrastContainer", "B1mapContainer", "JSPqMTContrast", "ClassicMPMContrast",
           "B1mapPreprocessing", "Step", "check_tools", "MissingToolError"]  # public API
