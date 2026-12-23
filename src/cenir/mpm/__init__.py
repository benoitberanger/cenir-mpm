"""MPM tools. Import them with `from cenir.mpm import MultiContrastContainer, MagPhaseContainer, ...`

  MagPhaseContainer           magnitude (.m) and phase (.p) of ONE MRI sequence  (help(MagPhaseContainer))
  MultiContrastContainer      one MagPhaseContainer per contrast of a protocol  (help(MultiContrastContainer))
  B1mapContainer              magnitude (.mag), B1+ field (.field) and its .scale, of ONE B1 map sequence  (help(B1mapContainer))
  JSPqMTContrast              contrasts of the JSPqMT protocol: mt0 mtw pdw t1w
  ClassicMPMContrast          contrasts of the classic MPM protocol: t1w pdw mtw
  B1mapPreprocessing          B1+ field registered onto a target, resliced, scaled, smoothed (ANTs)  (help(B1mapPreprocessing))
  MultiContrastPreprocessing  every echo of every contrast, denoised, registered onto a target contrast  (help(MultiContrastPreprocessing))

Only what you run yourself is here. The other small workflows are in cenir.mpm.blocks, the big ones in cenir.mpm.pipelines.
The workflow engine (Workflow, CommandStep, PythonStep, check_tools) is in cenir.workflow.


For the developer: how to add a step, a block or a pipeline

  Step      ONE command line or ONE Python function (CommandStep, PythonStep): written in the steps() of its workflow
  Block     a small workflow, ONE task, that plugs in no other workflow
  Pipeline  a big workflow, that combines blocks and steps

  To add a block:
    1. Write it in blocks/<task>.py: start from templates/workflow_template.py. One file per task, it can have several blocks.
    2. Add one line to the list in blocks/__init__.py.
    3. Add its make_...() function and one line to the table in tests/mpm/test_all_workflows.py.

  To add a pipeline: the same, in pipelines/.

  Imports go one way: a pipeline imports blocks, a block never imports a pipeline.
  Something to run yourself, e.g. a pipeline: also add it here (the list above, the import, __all__).
"""

from .container               import MagPhaseContainer, MultiContrastContainer, B1mapContainer
from .contrast                import JSPqMTContrast, ClassicMPMContrast
from .blocks.b1map            import B1mapPreprocessing
from .pipelines.preprocessing import MultiContrastPreprocessing

__all__ = ["MagPhaseContainer", "MultiContrastContainer", "B1mapContainer",
           "JSPqMTContrast", "ClassicMPMContrast",
           "B1mapPreprocessing",
           "MultiContrastPreprocessing"]  # public API
