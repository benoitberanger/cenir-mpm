"""Workflow tools. Import them with `from cenir.workflow import Workflow, CommandStep, ...`

  Workflow           steps run in a work dir, each one only when needed, possibly in parallel  (help(Workflow))
  CommandStep        a step that runs ONE command line                                        (help(CommandStep))
  PythonStep         a step that calls ONE Python function                                    (help(PythonStep))
  Step               what every step has: name, inputs, outputs
  check_tools        checks that external tools (ANTs, FSL, AFNI ...) are in the PATH
  MissingToolError   error of check_tools
"""

from .step     import Step, CommandStep, PythonStep
from .tools    import check_tools, MissingToolError
from .workflow import Workflow

__all__ = ["Workflow", "Step", "CommandStep", "PythonStep", "check_tools", "MissingToolError"]  # public API
