r"""MyWorkflow: a template to start a new workflow. It is a complete, working example: copy it, then change it.

How to use it:
    cp templates/workflow_template.py src/cenir/mpm/blocks/<task>.py  # or pipelines/: see "For the developer" in help(cenir.mpm)
    then:
      - replace `MyWorkflow`, `my_workflow` by your names
      - change each line marked `# <--`
      - remove this "How to use it" part

The rules of the engine (help(Workflow), help(CommandStep), help(PythonStep)):
  - every step writes at least one file (its outputs): the step is done when they all exist, run() skips it
  - 2 steps never write the same file
  - the program of each CommandStep (its first word) is in TOOLS
  - do not override run(): everything is in __init__ (inputs, settings, outputs), result, steps(), header()
  - another Workflow can be one of the steps (plugged): give it its own workdir, and a name= if 2 of them are plugged

Typical use:
    workflow = MyWorkflow(workdir="/data/sub1/work/my_workflow")  # <--
    workflow.print()    # each step: done or to do, its command line, its inputs and outputs
    workflow.run()      # checks the tools, then runs the steps not done yet
    workflow.result     # PathList of 1 dir
"""

from __future__ import annotations

import os

from cenir.path     import PathList
from cenir.workflow import CommandStep, Step, Workflow, python_step

__all__ = ["MyWorkflow"]  # public API


class MyWorkflow(Workflow):
    r"""2 dirs, one inside the other.  # <-- one line: what it gives

        workflow = MyWorkflow(workdir=workdir)
        workflow.run()
        workflow.result     # PathList of 1 dir: workdir/my_1_dir/my_2_dir

    The 2 steps, each one writes in `workdir`:                      # <-- your steps and their outputs
      1. command : a dir, made by a command line (mkdir)  -> .dir_1
      2. python  : a dir inside it, made by Python        -> .dir_2 (= .result)

    Arguments:
      workdir  where the files are written (created by run())       # <-- your inputs and settings

    Nothing is read or written when the object is made: print() shows the plan, run() does it.
    run() skips the steps whose outputs exist in `workdir` (see Workflow).
    """

    NAME  = "my_workflow"                  # <-- the start of the log files, and of the step names when plugged
    TOOLS = {"coreutils": ["mkdir"]}       # <-- the program of each CommandStep, by package: run() checks them first

    def __init__(self,
                 workdir: str | os.PathLike[str],
                 name   : str | None = None,  # None: NAME, "my_workflow"
                 ) -> None:
        super().__init__(workdir, name)

        # inputs: none here, mkdir reads nothing      # <-- yours: only checked here, not read (e.g. check_single_pathlist, see cenir.checks)

        # settings: none here, mkdir has no option    # <-- yours: checked here (e.g. check_positive, see cenir.checks)

        # outputs, in workdir (the numbers give the order of the steps)
        self.dir_1: PathList = self.workdir / "my_1_dir"
        self.dir_2: PathList = self.dir_1    / "my_2_dir"

    @property
    def result(self) -> PathList:
        """The final result: .dir_2"""
        return self.dir_2

    def steps(self) -> list[Step | Workflow]:
        """The 2 steps, in order: their command lines, inputs and outputs. Nothing is run."""

        # mkdir without -p: an error if the dir is already there  # <-- your command: say WHY each option is there
        mkdir_by_command = CommandStep(
            name    = "mkdir_by_command",
            command = f"mkdir {self.dir_1:out}",  # :out the files written, :in the files read (here, none)
        )

        # a Python function, written at the end of this file: here it makes the 2nd dir inside the 1st one
        mkdir_by_python = _step_make_dir(  # <-- your function, or one already prepared, e.g. step_merge_to_4d of cenir.nifti
            step_name = "mkdir_by_python",
            parent    = self.dir_1,        # the arguments of the function. The function is not run now: run() does it
            path      = self.dir_2,
        )

        return [mkdir_by_command, mkdir_by_python]  # a plugged Workflow can be in this list too: its steps run here, named <its name>.<step>

    def header(self) -> list[str]:
        """The lines under workdir in structure(): none here, there is no input and no setting."""
        return []  # <-- e.g. [f"dir 1 created by command: {self.dir_1}"]


###############################################################################
# internals
###############################################################################

# a function used as a step: python_step says which arguments are the files read (inputs), and the files written (outputs)
@python_step(inputs="parent", outputs="path")  # <-- several files: a list of names. The other arguments are settings. See help(PythonStep)
def _step_make_dir(parent: PathList, path: PathList) -> None:
    """Makes the dir `path`, inside `parent`. `parent` is only here as an input: run() checks that it exists, or that a step before makes it."""
    path.mkdir()
