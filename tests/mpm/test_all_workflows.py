"""What every workflow of cenir.mpm must respect. The steps are not really run: commands and Python functions are replaced by a fake.

The engine (what runs again, logs, errors, print) is tested in tests/workflow.
What is specific to one workflow (a calculation, a choice, a validation) is tested in its own file.

The workflows are found automatically: every Workflow written in cenir/mpm/blocks and cenir/mpm/pipelines.
Each one is made with fake inputs, from the type of each argument of its __init__, see make_fake().
For a new workflow, or a new container, there is nothing to write here. Exception: a container that refuses the fake inputs,
e.g. it wants at least 3 files, or something else in the JSON sidecar: add its case in make_fake().
"""
import importlib
import inspect
import pkgutil
from enum import StrEnum
from pathlib import Path
from typing import Any, TypeVar, get_origin

import pytest

# the things to test
import cenir.mpm.blocks
import cenir.mpm.pipelines
from cenir.command  import RunResult
from cenir.mpm      import JSPqMTContrast, MagPhaseContainer, MultiContrastContainer
from cenir.path     import PathList
from cenir.workflow import CommandStep, PythonStep, Step, Workflow


# defined here, above the tests: the list of workflows is needed at import time

def find_workflows() -> list[type[Workflow]]:
    """The Workflow classes written in each file of blocks/ and pipelines/ (not the ones that a file only imports)."""
    workflows = []
    for package in [cenir.mpm.blocks, cenir.mpm.pipelines]:
        for file in pkgutil.iter_modules(package.__path__):
            module = importlib.import_module(f"{package.__name__}.{file.name}")
            for _, cls in inspect.getmembers(module, inspect.isclass):
                if issubclass(cls, Workflow) and cls.__module__ == module.__name__:
                    workflows.append(cls)
    return workflows


@pytest.mark.parametrize("workflow_class", find_workflows(), ids=lambda cls: cls.__name__)
class TestAllWorkflows:

    def test_nothing_written_by_init(self, workflow_class, tmp_path):
        make_workflow(workflow_class, tmp_path)
        assert not (tmp_path / "work").exists()

    def test_structure_shows_every_step(self, workflow_class, tmp_path):
        workflow  = make_workflow(workflow_class, tmp_path)
        structure = workflow.structure()
        for step in workflow.all_steps():
            assert step.name in structure

    def test_run_with_fake_steps(self, workflow_class, tmp_path, monkeypatch):
        """run() goes to the end: it raises if the steps are not well connected, e.g. an input that no step writes,
        2 steps that write the same file, a command not in TOOLS. Then the result is there.
        The fake replaces each command and each Python function: it only writes the outputs of the step (empty files)."""
        steps_run = []

        def fake_execute(step: Step) -> RunResult:
            steps_run.append(step.name)
            step.outputs.touch()
            return RunResult(exit_code=0, log="")

        monkeypatch.setattr(CommandStep, "execute"    , fake_execute)
        monkeypatch.setattr(PythonStep , "execute"    , fake_execute)
        monkeypatch.setattr(Workflow   , "check_tools", lambda workflow: None)

        workflow = make_workflow(workflow_class, tmp_path)
        workflow.run()
        assert steps_run == [step.name for step in workflow.all_steps()]
        assert all(workflow.result.flatten().exists())


# --- helpers --------------------------------------------------------------------------------------

def make_workflow(workflow_class: type[Workflow], tmp_path: Path) -> Workflow:
    """The workflow, with fake inputs. Its work dir is tmp_path/work, not created."""
    return make_fake(workflow_class, tmp_path, name="fake")


def make_fake(cls: Any, tmp_path: Path, name: str) -> Any:
    """A fake object of the type `cls`. For a class: the arguments of its __init__ are made first, the same way, e.g.
        B1mapPreprocessing -> b1map: B1mapContainer -> mag: PathList -> the empty file fake_b1map_mag.nii
    `name` is the start of the names of the files: it is longer at each level, so 2 arguments never share a file."""

    # the simple types
    if cls == PathList         : return make_fake_image(tmp_path / f"{name}.nii")
    if isinstance(cls, TypeVar): return make_fake_image(tmp_path / f"{name}.nii")  # the T of MagPhaseContainer[T]: here, files
    if cls == type[StrEnum]    : return JSPqMTContrast
    if cls is float            : return 1.0
    if cls is int              : return 1

    # a class: its arguments first. Those with a default value are not given
    cls       = get_origin(cls) or cls  # MultiContrastContainer[PathList] -> MultiContrastContainer
    arguments = {}
    for argument in inspect.signature(cls, eval_str=True).parameters.values():  # eval_str: the types, not their text
        if argument.name == "work_dir":
            arguments["work_dir"] = tmp_path / "work"
        elif argument.default is inspect.Parameter.empty:
            arguments[argument.name] = make_fake(argument.annotation, tmp_path, name=f"{name}_{argument.name}")
    fake = cls(**arguments)

    # special case: a new MultiContrastContainer is empty, it is filled after
    if isinstance(fake, MultiContrastContainer):
        for con in fake:
            fake[con] = make_fake(MagPhaseContainer, tmp_path, name=f"{name}_{con}")

    return fake


def make_fake_image(path: Path) -> PathList:
    """An empty file, and its JSON sidecar. In the sidecar: the unit of a B1 map, B1mapContainer needs it."""
    path.touch()
    path.with_suffix(".json").write_text('{"ImageComments": "rel. B1 [0.1 %]"}')
    return PathList(path)
