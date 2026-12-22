"""cenir: MPM (Multi-Parametric Mapping) MRI preprocessing.

  cenir.path       PathList: a list of paths used like ONE path, with regex search
  cenir.mpm        the MPM containers (files of a protocol), and the MPM processings (B1mapPreprocessing)
  cenir.workflow   the workflow engine: Workflow, CommandStep, PythonStep
  cenir.command    run_command: run ONE command line, print its output, give its exit code and log
  cenir.log        log_to, logged: what is printed also written to a .log file
"""

__version__ = "0.0.1"

from . import command, log, path, workflow, mpm

__all__ = ["command", "log", "path", "workflow", "mpm"]  # the sub-modules, available after `import cenir`
