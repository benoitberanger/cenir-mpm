"""Workflow tools. Import them with `from cenir.workflow import Workflow, CommandStep, ...`

  Workflow           steps run in a work dir, one after the other, each one only when needed  (help(Workflow))
  CommandStep        a step that runs ONE command line                                        (help(CommandStep))
  PythonStep         a step that calls ONE Python function                                    (help(PythonStep))
  Step               what every step has: name, inputs, outputs
  RunResult          what a step gives back after running: (exit_code, log)
  log_to, logged     what is printed also written to a .log file: `with log_to(path):`, `@logged`   (help(cenir.log))
  check_tools        checks that external tools (ANTs, FSL, AFNI ...) are in the PATH
  MissingToolError   error of check_tools
"""

from cenir.command import RunResult
from cenir.log     import log_to, logged

from .step     import Step, CommandStep, PythonStep
from .tools    import check_tools, MissingToolError
from .workflow import Workflow

__all__ = ["Workflow", "Step", "CommandStep", "PythonStep", "RunResult", "log_to", "logged", "check_tools", "MissingToolError"]  # public API
