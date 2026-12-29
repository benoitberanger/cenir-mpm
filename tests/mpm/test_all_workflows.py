"""What every workflow of cenir.mpm must respect. For a new workflow, there is nothing to write here: it is found automatically.

Each workflow of cenir/mpm/blocks and cenir/mpm/pipelines is tested with its default options, then again with ONE option changed at
a time. `pytest -v` shows the list, e.g.
    tMPPCA
    tMPPCA-files_raw=no phase
    tMPPCA-mask=given
How they are found, and made with fake inputs: see tests/fake_workflows.py.

The steps are not really run: commands and Python functions are replaced by a fake.

Not checked here:
  - the options of the commands, e.g. a wrong --window: the tools are fake. Look at workflow.print(), then run it on real data.
  - an option written as a `str`: its choices are not known. Use Literal["Linear", "BSpline"], or a StrEnum.
  - 2 options that only fail together: not all the combinations are tried.
  - what is specific to one workflow (a calculation, a validation): tested in its own file.
  - the engine (what runs again, logs, errors, print): tested in tests/workflow.
"""
import pytest

from cenir.command  import RunResult
from cenir.workflow import CommandStep, PythonStep, Step, Workflow
from fake_workflows import find_cases, make_workflow


@pytest.mark.parametrize(("workflow_class", "options"), find_cases())
class TestAllWorkflows:

    def test_nothing_written_by_init(self, workflow_class, options, tmp_path):
        make_workflow(workflow_class, options, tmp_path)
        assert not (tmp_path / "work").exists()

    def test_structure_shows_every_step(self, workflow_class, options, tmp_path):
        workflow  = make_workflow(workflow_class, options, tmp_path)
        structure = workflow.structure()
        for step in workflow.all_steps():
            assert step.name in structure

    def test_run_with_fake_steps(self, workflow_class, options, tmp_path, monkeypatch):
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

        workflow = make_workflow(workflow_class, options, tmp_path)
        workflow.run()
        assert steps_run == [step.name for step in workflow.all_steps()]
        assert all(workflow.result.flatten().exists())
