"""What every workflow of cenir.mpm must respect. The external tools are not needed: they are replaced by a fake.

The engine (what runs again, logs, errors, print) is tested in tests/workflow.
What is specific to one workflow (a calculation, a choice, a validation) is tested in its own file, e.g. test_b1map_preprocessing.py.

For a new workflow: write its make_...() function, and add it to the table of TestAllWorkflows.
A make_...() function writes empty input files in tmp_path, and gives the workflow. Its work dir is tmp_path/work, not created.
"""
from pathlib import Path

import pytest

# the things to test
from cenir.command           import RunResult
from cenir.mpm               import (B1mapContainer, B1mapPreprocessing, JSPqMTContrast, MagPhaseContainer, MultiContrastContainer,
                                     MultiContrastPreprocessing)
from cenir.mpm.preprocessing import MultiContrastMasking
from cenir.path              import PathList
from cenir.workflow          import CommandStep, Workflow


# the make functions are defined here, above the tests: the table needs them at import time

def make_b1map_preprocessing(tmp_path: Path) -> B1mapPreprocessing:
    mag    = PathList(tmp_path / "mag.nii"   )
    field  = PathList(tmp_path / "field.nii" )
    target = PathList(tmp_path / "target.nii")
    PathList([mag, field, target]).touch()
    return B1mapPreprocessing(b1map    = B1mapContainer(mag=mag, field=field),
                              target   = target,
                              work_dir = tmp_path / "work",
                              scale    = 1/1000)


def make_multicontrast_masking(tmp_path: Path) -> MultiContrastMasking:
    return MultiContrastMasking(files    = make_multicontrast_files(tmp_path),
                                work_dir = tmp_path / "work")


def make_multicontrast_preprocessing(tmp_path: Path) -> MultiContrastPreprocessing:
    return MultiContrastPreprocessing(files    = make_multicontrast_files(tmp_path),
                                      work_dir = tmp_path / "work")


@pytest.mark.parametrize("make_workflow", [
    pytest.param(make_b1map_preprocessing        , id="B1mapPreprocessing"        ),
    pytest.param(make_multicontrast_masking      , id="MultiContrastMasking"      ),
    pytest.param(make_multicontrast_preprocessing, id="MultiContrastPreprocessing"),
])
class TestAllWorkflows:

    def test_nothing_written_by_init(self, make_workflow, tmp_path):
        make_workflow(tmp_path)
        assert not (tmp_path / "work").exists()

    def test_structure_shows_every_step(self, make_workflow, tmp_path):
        workflow  = make_workflow(tmp_path)
        structure = workflow.structure()
        for step in workflow.all_steps():
            assert step.name in structure

    def test_run_with_fake_tools(self, make_workflow, tmp_path, monkeypatch):
        """run() goes to the end: it raises if the steps are not well connected, e.g. an input that no step writes,
        2 steps that write the same file, a command not in TOOLS. Then the result is there.
        The fake replaces each command: it only writes the outputs of the step (empty files)."""
        steps_run = []

        def fake_execute(step: CommandStep) -> RunResult:
            steps_run.append(step.name)
            step.outputs.touch()
            return RunResult(exit_code=0, log="")

        monkeypatch.setattr(CommandStep, "execute"    , fake_execute)
        monkeypatch.setattr(Workflow   , "check_tools", lambda workflow: None)

        workflow = make_workflow(tmp_path)
        workflow.run()
        assert steps_run == [step.name for step in workflow.all_steps()]
        assert all(workflow.result.flatten().exists())


# --- helpers --------------------------------------------------------------------------------------

def make_multicontrast_files(tmp_path: Path) -> MultiContrastContainer[PathList]:
    """JSPqMT, 2 echoes per contrast: empty files in tmp_path."""
    files = MultiContrastContainer(JSPqMTContrast)
    for con in JSPqMTContrast:
        magnitude = PathList([tmp_path / f"{con}_mag_e1.nii", tmp_path / f"{con}_mag_e2.nii"])
        phase     = PathList([tmp_path / f"{con}_pha_e1.nii", tmp_path / f"{con}_pha_e2.nii"])
        magnitude.touch()
        phase    .touch()
        files[con] = MagPhaseContainer(m=magnitude, p=phase)
    return files
