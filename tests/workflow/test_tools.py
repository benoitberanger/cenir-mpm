"""check_tools: external tools (ANTs, FSL, AFNI ...) in the PATH, ONE error listing every missing one."""
import pytest

# the thing to test
from cenir.workflow import MissingToolError, check_tools

ANTS_TOOLS = ["antsRegistration", "antsApplyTransforms", "ImageMath", "SmoothImage"]


class TestCheckTools:

    def test_all_found(self, fake_tools):
        check_tools({"ANTs": ANTS_TOOLS})

    def test_all_missing(self, tmp_path, monkeypatch):
        """ONE error that lists every missing tool, by package."""
        monkeypatch.setenv("PATH", str(tmp_path))  # an empty dir: no tool
        with pytest.raises(MissingToolError) as error:
            check_tools({"ANTs": ANTS_TOOLS})
        assert str(error.value).splitlines() == [
            "4 tools not found in the PATH: ANTs (antsRegistration, antsApplyTransforms, ImageMath, SmoothImage)",
            "install them, or load their module (e.g. `module load ANTs`), then check with `which antsRegistration`",
        ]

    def test_one_missing(self, fake_tools):
        """Only the missing one is listed: here an FSL tool, the ANTs ones are found."""
        with pytest.raises(MissingToolError, match=r"^1 tool not found in the PATH: FSL \(fslmaths\)\n"):
            check_tools({"ANTs": ["antsRegistration"], "FSL": ["fslmaths"]})

    def test_several_packages_missing(self, tmp_path, monkeypatch):
        """Grouped by package ; the hint names the first package and the first command."""
        monkeypatch.setenv("PATH", str(tmp_path))
        with pytest.raises(MissingToolError) as error:
            check_tools({"ANTs": ["SmoothImage"], "FSL": ["fslmaths", "bet"]})
        assert str(error.value).splitlines() == [
            "3 tools not found in the PATH: ANTs (SmoothImage), FSL (fslmaths, bet)",
            "install them, or load their module (e.g. `module load ANTs`), then check with `which SmoothImage`",
        ]

    def test_commands_as_str_raises(self):
        """A str, not a list: each letter would be checked as a command."""
        with pytest.raises(TypeError, match=r"the commands of FSL must be a list, even for one: \{'FSL': \['fslmaths'\]\}"):
            check_tools({"FSL": "fslmaths"})

    def test_is_a_runtime_error(self):
        assert issubclass(MissingToolError, RuntimeError)


# --- helpers --------------------------------------------------------------------------------------

@pytest.fixture
def fake_tools(tmp_path, monkeypatch):
    """PATH = a dir with the 4 ANTs tools as fake executables (they do nothing): check_tools finds them."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ANTS_TOOLS:
        (bin_dir / tool).write_text("#!/bin/sh\n")
        (bin_dir / tool).chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
