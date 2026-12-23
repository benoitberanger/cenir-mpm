"""MPM tools. Import them with `from cenir.mpm import MultiContrastContainer, MagPhaseContainer, ...`

  MagPhaseContainer           magnitude (.m) and phase (.p) of ONE MRI sequence  (help(MagPhaseContainer))
  MultiContrastContainer      one MagPhaseContainer per contrast of a protocol  (help(MultiContrastContainer))
  B1mapContainer              magnitude (.mag), B1+ field (.field) and its .scale, of ONE B1 map sequence  (help(B1mapContainer))
  JSPqMTContrast              contrasts of the JSPqMT protocol: mt0 mtw pdw t1w
  ClassicMPMContrast          contrasts of the classic MPM protocol: t1w pdw mtw
  B1mapPreprocessing          B1+ field registered onto a target, resliced, scaled, smoothed (ANTs)  (help(B1mapPreprocessing))
  MultiContrastPreprocessing  every echo of every contrast, denoised, registered onto a target contrast  (help(MultiContrastPreprocessing))

The workflow engine (Workflow, CommandStep, PythonStep, check_tools) is in cenir.workflow.
"""

from .container     import MagPhaseContainer, MultiContrastContainer, B1mapContainer
from .contrast      import JSPqMTContrast, ClassicMPMContrast
from .preprocessing import B1mapPreprocessing, MultiContrastPreprocessing

__all__ = ["MagPhaseContainer", "MultiContrastContainer", "B1mapContainer", "JSPqMTContrast", "ClassicMPMContrast",
           "B1mapPreprocessing", "MultiContrastPreprocessing"]  # public API
