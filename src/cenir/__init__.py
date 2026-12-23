"""cenir: MPM (Multi-Parametric Mapping) MRI preprocessing.

  cenir.path       PathList: a list of paths used like ONE path, with regex search
  cenir.mpm        the MPM containers (files of a protocol), and the MPM processings (B1mapPreprocessing)
  cenir.workflow   the workflow engine: Workflow, CommandStep, PythonStep
  cenir.command    run_command: run ONE command line, print its output, give its exit code and log
  cenir.checks     check_positive, check_between, ...: checks of the settings given by the user
  cenir.log        log_to, logged: what is printed also written to a .log file
"""

__version__ = "0.0.1"

from . import checks, command, log, path, workflow, mpm

__all__ = ["checks", "command", "log", "path", "workflow", "mpm"]  # the sub-modules, available after `import cenir`
