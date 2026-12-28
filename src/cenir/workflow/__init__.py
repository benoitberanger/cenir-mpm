"""Workflow tools. Import them with `from cenir.workflow import Workflow, CommandStep, ...`

  Workflow           steps run in a work dir, one after the other, those done are skipped     (help(Workflow))
  CommandStep        a step that runs ONE command line                                        (help(CommandStep))
  PythonStep         a step that calls ONE Python function                                    (help(PythonStep))
  python_step        decorator of a function: its .step(...) makes a PythonStep               (help(python_step))
  StepFunction       a function decorated with python_step
  Step               what every step has: name, inputs, outputs
  check_tools        checks that external tools (ANTs, FSL, AFNI ...) are in the PATH
  MissingToolError   error of check_tools

Defined elsewhere:
  cenir.command      run_command, and RunResult: what a step gives back after running, (exit_code, log)
  cenir.log          log_to, logged: what is printed also written to a .log file
"""

from .step     import Step, CommandStep, PythonStep, python_step, StepFunction
from .tools    import check_tools, MissingToolError
from .workflow import Workflow

__all__ = ["Step", "CommandStep", "PythonStep", "python_step", "StepFunction",
           "check_tools", "MissingToolError",
           "Workflow"]  # public API
