"""check_tools: external tools (ANTs, FSL, AFNI ...) in the PATH, ONE error listing every missing one."""
import pytest

# the thing to test
from cenir.workflow import MissingToolError, check_tools

ANTS_TOOLS = ["antsRegistration", "antsApplyTransforms", "ImageMath", "SmoothImage"]


class TestCheckTools:

    def test_all_found(self, fake_tools):
        check_tools({tool: "ANTs" for tool in ANTS_TOOLS})

    def test_all_missing(self, tmp_path, monkeypatch):
        """ONE error that lists every missing tool, with its package."""
        monkeypatch.setenv("PATH", str(tmp_path))  # an empty dir: no tool
        with pytest.raises(MissingToolError) as error:
            check_tools({tool: "ANTs" for tool in ANTS_TOOLS})
        assert str(error.value).splitlines() == [
            "4 tools not found in the PATH: antsRegistration (ANTs), antsApplyTransforms (ANTs), ImageMath (ANTs), SmoothImage (ANTs)",
            "install them, or load their module (e.g. `module load ANTs`), then check with `which antsRegistration`",
        ]

    def test_one_missing(self, fake_tools):
        """Only the missing one is listed: here an FSL tool, the ANTs ones are found."""
        with pytest.raises(MissingToolError, match=r"^1 tool not found in the PATH: fslmaths \(FSL\)\n"):
            check_tools({"antsRegistration": "ANTs", "fslmaths": "FSL"})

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
