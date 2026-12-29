"""The workflows of cenir.mpm, found automatically and made with fake inputs. Used by tests/mpm/test_all_workflows.py.

    find_cases()     before the tests: the list of (workflow class, options) to test, e.g. (tMPPCA, {"mask": GIVEN})
    make_workflow()  in each test    : makes the workflow of one case

Everything comes from the __init__ of the workflow, e.g. for tMPPCA:

    files_raw: MultiContrastContainer[PathList]           no default value: make_fake() makes it, with empty files
    mask     : str | os.PathLike[str] | None = None       an option       : other_values() says what to try

Something to add here? Only for:
  - a new kind of option                                                              -> other_values()
  - a container that refuses the fake inputs, e.g. it wants 3 files, or another JSON  -> make_fake()
"""
import importlib
import inspect
import os
import pkgutil
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, TypeVar, get_args, get_origin

import pytest

import cenir.mpm.blocks
import cenir.mpm.pipelines
from cenir.mpm      import JSPqMTContrast, MagPhaseContainer, MultiContrastContainer
from cenir.path     import PathList
from cenir.workflow import Workflow

# --- the list of the cases: which workflows, with which options -----------------------------------

class FakeInput(StrEnum):
    """The options that are files. Only their name in the list of cases: make_workflow() makes the files, in the tmp_path of the test."""
    GIVEN    = "given"     # an optional file: a fake one is given
    NO_PHASE = "no phase"  # images with magnitude and phase: the magnitude only


def find_cases() -> list[Any]:
    """(workflow class, options) of each case, with its name, e.g. "tMPPCA-mask=given"."""
    cases = []
    for workflow_class in find_workflows():
        cases.append(pytest.param(workflow_class, {}, id=workflow_class.__name__))  # {}: the default options
        for argument in arguments_of(workflow_class):
            for value in other_values(argument):
                cases.append(pytest.param(workflow_class, {argument.name: value}, id=f"{workflow_class.__name__}-{argument.name}={value}"))
    return cases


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


def other_values(argument: inspect.Parameter) -> list[Any]:
    """The values to try for ONE argument of __init__, other than its default value."""
    kind    = argument.annotation
    default = argument.default

    # images with magnitude and phase
    if get_origin(kind) in [MagPhaseContainer, MultiContrastContainer]:
        return [FakeInput.NO_PHASE]

    # an optional file:  mask: str | os.PathLike[str] | None = None
    if os.PathLike[str] in get_args(kind) and default is None:
        return [FakeInput.GIVEN]

    # a switch:  fast: bool = False
    if isinstance(default, bool):
        return [not default]

    # a choice:  interpolation: Literal["Linear", "BSpline"] = "Linear"
    if get_origin(kind) is Literal:
        return [choice for choice in get_args(kind) if choice != default]

    # a choice, with a StrEnum:  mode: Mode = Mode.FAST
    if isinstance(default, StrEnum):
        return [choice for choice in type(default) if choice != default]

    # anything else, e.g. a number: nothing to try, it does not change the list of steps
    return []


# --- one case: the workflow, with fake inputs -----------------------------------------------------

def make_workflow(workflow_class: type[Workflow], options: dict[str, Any], tmp_path: Path) -> Workflow:
    """The workflow, with fake inputs and these options. Its work dir is tmp_path/work, not created."""
    arguments = make_fake_arguments(workflow_class, tmp_path, name="fake")
    for name, value in options.items():
        if   value is FakeInput.GIVEN   : arguments[name] = make_fake_image(tmp_path / f"fake_{name}.nii")
        elif value is FakeInput.NO_PHASE: remove_phase(arguments[name])
        else                            : arguments[name] = value
    return workflow_class(**arguments)


def remove_phase(images: MagPhaseContainer | MultiContrastContainer) -> None:
    if isinstance(images, MultiContrastContainer):
        for con in images:
            remove_phase(images[con])
    else:
        images.p      = PathList()
        images.json.p = []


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

    # a class: its arguments first
    cls  = get_origin(cls) or cls  # MultiContrastContainer[PathList] -> MultiContrastContainer
    fake = cls(**make_fake_arguments(cls, tmp_path, name))

    # special case: a MagPhaseContainer made by hand reads no JSON, its content is given after ; one file: one echo
    if isinstance(fake, MagPhaseContainer):
        fake.json.m = [{"EchoNumber": 1, "EchoTime": 0.0025}]
        fake.json.p = [{"EchoNumber": 1, "EchoTime": 0.0025}]

    # special case: a new MultiContrastContainer is empty, it is filled after
    if isinstance(fake, MultiContrastContainer):
        for con in fake:
            fake[con] = make_fake(MagPhaseContainer, tmp_path, name=f"{name}_{con}")

    return fake


def make_fake_arguments(cls: Any, tmp_path: Path, name: str) -> dict[str, Any]:
    """A fake for each argument of the __init__ of `cls`. Those with a default value are not given."""
    arguments = {}
    for argument in arguments_of(cls):
        if argument.name == "workdir":
            arguments["workdir"] = tmp_path / "work"
        elif argument.default is inspect.Parameter.empty:
            arguments[argument.name] = make_fake(argument.annotation, tmp_path, name=f"{name}_{argument.name}")
    return arguments


def make_fake_image(path: Path) -> PathList:
    """An empty file, and its JSON sidecar. In the sidecar: the unit of a B1 map, B1mapContainer needs it."""
    path.touch()
    path.with_suffix(".json").write_text('{"ImageComments": "rel. B1 [0.1 %]"}')
    return PathList(path)


def arguments_of(cls: Any) -> list[inspect.Parameter]:
    """The arguments of the __init__ of `cls`: name, type (.annotation), default value."""
    return list(inspect.signature(cls, eval_str=True).parameters.values())  # eval_str: the types, not their text
