"""Every function made with python_step in the package, found automatically: nothing to write here for a new one.

Only the name is checked: step_merge_to_4d must call merge_to_4d, not another function.

Not checked here:
  - `inputs` and `outputs` swapped, e.g. python_step(merge_to_4d, inputs="image_4D", outputs="images_3D"): only the developer knows
    which files are read, and which ones are written. When a workflow uses the step, tests/mpm/test_all_workflows.py detects it
    (an input that no step writes). For a step that no workflow uses yet, nothing detects it.
  - what the function does: tested in the file of its module, e.g. tests/test_nifti.py.
  - a function without its step: it is allowed.

Checked by python_step itself, as soon as the module is imported: an unknown argument name, a forgotten PathList.
"""
import importlib
import pkgutil

import pytest

# the things to test
import cenir
from cenir.workflow import StepFunction


# defined here, above the test: the list is needed at import time

def find_step_functions():
    """The name and the step function of each one, in all the files of cenir."""
    found = []
    for file in pkgutil.walk_packages(cenir.__path__, prefix="cenir."):
        module = importlib.import_module(file.name)
        for name, value in vars(module).items():
            if isinstance(value, StepFunction):
                found.append(pytest.param(name, value, id=f"{file.name}.{name}"))
    return found


@pytest.mark.parametrize(("name", "step_function"), find_step_functions())
def test_name_is_the_one_of_the_function(name, step_function):
    """merge_to_4d -> step_merge_to_4d. With the decorator, it is the same name: _step_make_dir."""
    function_name = step_function.function.__name__
    assert name in [f"step_{function_name}", function_name]
