"""B1mapPreprocessing: the B1+ field registered onto a target, resliced, scaled, smoothed (ANTs). And check_tools."""
import shutil
import subprocess
from pathlib import Path

import pytest

# the thing to test
import cenir.mpm.preprocessing
from cenir.mpm  import B1mapContainer, B1mapPreprocessing, MissingToolError, Step, check_tools
from cenir.path import PathList

ANTS_TOOLS = ["antsRegistration", "antsApplyTransforms", "ImageMath", "SmoothImage"]


# --- inputs and outputs ---------------------------------------------------------------------------

class TestPaths:

    def test_inputs(self, tmp_path):
        b1prep = make_b1prep(tmp_path)
        assert b1prep.mag      == ["/data/dir1/mag.nii"   ]
        assert b1prep.field    == ["/data/dir2/field.nii" ]
        assert b1prep.target   == ["/data/dir3/target.nii"]
        assert b1prep.work_dir == [tmp_path / "work"      ]

    def test_outputs(self, tmp_path):
        """Every output is in work_dir, the numbers give the order of the steps."""
        b1prep = make_b1prep(tmp_path)
        work   = tmp_path / "work"
        assert b1prep.transform      == [work / "b1map_mag_to_target_0GenericAffine.mat"]
        assert b1prep.mag_registered == [work / "b1map_1_mag_registered.nii"            ]
        assert b1prep.field_resliced == [work / "b1map_2_field_resliced.nii"            ]
        assert b1prep.field_scaled   == [work / "b1map_3_field_scaled.nii"              ]
        assert b1prep.field_smoothed == [work / "b1map_4_field_smoothed.nii"            ]

    def test_records(self, tmp_path):
        """The command line of each step is recorded in a hidden file of work_dir."""
        work = tmp_path / "work"
        assert [step.record for step in make_b1prep(tmp_path).steps()] == [
            [work / ".b1map_register.cmd"],
            [work / ".b1map_reslice.cmd" ],
            [work / ".b1map_scale.cmd"   ],
            [work / ".b1map_smooth.cmd"  ],
        ]

    def test_result_is_the_smoothed_field(self, tmp_path):
        b1prep = make_b1prep(tmp_path)
        assert b1prep.result is b1prep.field_smoothed

    def test_work_dir_as_pathlist(self, tmp_path):
        """work_dir can be a str, a Path, or a PathList of 1 dir (e.g. `session / "work"`)."""
        b1prep = make_b1prep(tmp_path, work_dir=PathList(tmp_path) / "work")
        assert b1prep.work_dir == [tmp_path / "work"]

    def test_target_in_a_group(self, tmp_path):
        """target from a search, gdir().gfile(): 1 group of 1 file works."""
        b1prep = make_b1prep(tmp_path, target=PathList([["/data/dir3/target.nii"]]))
        assert b1prep.target == ["/data/dir3/target.nii"]

    def test_nothing_written_by_init(self, tmp_path):
        make_b1prep(tmp_path)
        assert not (tmp_path / "work").exists()


class TestValidation:

    def test_no_target_raises(self, tmp_path):
        with pytest.raises(ValueError, match="target: expected 1 file, got 0"):
            make_b1prep(tmp_path, target=PathList())

    def test_2_targets_raises(self, tmp_path):
        """e.g. all the echoes of a contrast, instead of the 1st one."""
        with pytest.raises(ValueError, match="target: expected 1 file, got 2"):
            make_b1prep(tmp_path, target=PathList(["/data/dir3/e1.nii", "/data/dir3/e2.nii"]))

    def test_no_mag_raises(self, tmp_path):
        b1map = B1mapContainer(mag=PathList(), field=PathList("/data/dir2/field.nii"))
        with pytest.raises(ValueError, match="b1map.mag: expected 1 file, got 0"):
            make_b1prep(tmp_path, b1map=b1map)

    def test_no_field_raises(self, tmp_path):
        b1map = B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList())
        with pytest.raises(ValueError, match="b1map.field: expected 1 file, got 0"):
            make_b1prep(tmp_path, b1map=b1map)

    def test_2_work_dirs_raises(self, tmp_path):
        with pytest.raises(ValueError, match="work_dir: expected 1 file, got 2"):
            make_b1prep(tmp_path, work_dir=PathList([tmp_path / "work1", tmp_path / "work2"]))

    @pytest.mark.parametrize("scale", [0, -0.001])
    def test_scale_not_positive_raises(self, tmp_path, scale):
        with pytest.raises(ValueError, match="scale must be > 0"):
            make_b1prep(tmp_path, scale=scale)

    @pytest.mark.parametrize("sigma", [0, -8.0])
    def test_sigma_not_positive_raises(self, tmp_path, sigma):
        with pytest.raises(ValueError, match="sigma must be > 0"):
            make_b1prep(tmp_path, sigma=sigma)


# --- the steps ------------------------------------------------------------------------------------

class TestSteps:
    """steps(): the 4 command lines, written out in full. Nothing is run."""

    def test_names(self, tmp_path):
        assert [step.name for step in make_b1prep(tmp_path).steps()] == ["register", "reslice", "scale", "smooth"]

    def test_register(self, tmp_path):
        """The magnitude onto the target, rigid. The registered magnitude is written, to check the registration."""
        work = tmp_path / "work"
        step = make_b1prep(tmp_path).steps()[0]
        assert step.command == [
            "antsRegistration",
            "--dimensionality"             , "3",
            "--output"                     , f"[{work}/b1map_mag_to_target_,{work}/b1map_1_mag_registered.nii]",
            "--collapse-output-transforms" , "1",
            "--interpolation"              , "Linear",
            "--winsorize-image-intensities", "[0.005,0.995]",
            "--use-histogram-matching"     , "0",
            "--transform"                  , "Rigid[0.1]",
            "--metric"                     , "MI[/data/dir3/target.nii,/data/dir1/mag.nii,1,32,Regular,0.25]",
            "--convergence"                , "[500x250x100,1e-6,10]",
            "--shrink-factors"             , "4x2x1",
            "--smoothing-sigmas"           , "2x1x0vox",
        ]
        assert step.outputs == [work / "b1map_mag_to_target_0GenericAffine.mat", work / "b1map_1_mag_registered.nii"]

    def test_reslice(self, tmp_path):
        """The field, moved with the transform of the magnitude, onto the grid of the target."""
        work = tmp_path / "work"
        step = make_b1prep(tmp_path).steps()[1]
        assert step.command == [
            "antsApplyTransforms",
            "--dimensionality" , "3",
            "--input"          , "/data/dir2/field.nii",
            "--reference-image", "/data/dir3/target.nii",
            "--transform"      , f"{work}/b1map_mag_to_target_0GenericAffine.mat",
            "--interpolation"  , "Linear",
            "--output"         , f"{work}/b1map_2_field_resliced.nii",
        ]
        assert step.outputs == [work / "b1map_2_field_resliced.nii"]

    def test_reslice_interpolation(self, tmp_path):
        step = make_b1prep(tmp_path, interpolation="LanczosWindowedSinc").steps()[1]
        assert step.command[step.command.index("--interpolation") + 1] == "LanczosWindowedSinc"

    def test_scale(self, tmp_path):
        work = tmp_path / "work"
        step = make_b1prep(tmp_path, scale=1/1000).steps()[2]
        assert step.command == ["ImageMath", "3", f"{work}/b1map_3_field_scaled.nii", "m", f"{work}/b1map_2_field_resliced.nii", "0.001"]
        assert step.outputs == [work / "b1map_3_field_scaled.nii"]

    def test_scale_not_rounded(self, tmp_path):
        """1/800 (qMT example): all its digits."""
        step = make_b1prep(tmp_path, scale=1/800).steps()[2]
        assert step.command[-1] == "0.00125"

    def test_smooth(self, tmp_path):
        """The last argument `1`: sigma in mm (SmoothImage's default is in voxels)."""
        work = tmp_path / "work"
        step = make_b1prep(tmp_path, sigma=8).steps()[3]
        assert step.command == ["SmoothImage", "3", f"{work}/b1map_3_field_scaled.nii", "8.0", f"{work}/b1map_4_field_smoothed.nii", "1"]
        assert step.outputs == [work / "b1map_4_field_smoothed.nii"]

    def test_tools_cover_the_steps(self, tmp_path):
        """TOOLS lists exactly the commands of the steps: a new tool cannot be forgotten in the check."""
        commands = [step.command[0] for step in make_b1prep(tmp_path).steps()]
        assert list(B1mapPreprocessing.TOOLS) == commands
        assert set(B1mapPreprocessing.TOOLS.values()) == {"ANTs"}



class TestStepStatus:
    """Step.status(): done when ALL its outputs exist AND its recorded command line is the same."""

    def test_no_output(self, tmp_path):
        step = make_step(tmp_path)
        assert step.status() == "to do"
        assert not step.done()

    def test_one_output_missing(self, tmp_path):
        step = make_step(tmp_path)
        (tmp_path / "out1.nii").touch()
        assert step.status() == "to do"

    def test_outputs_without_record(self, tmp_path):
        """e.g. outputs made by an older version, or by hand: who knows with which settings."""
        step = make_step(tmp_path)
        step.outputs.touch()
        assert step.status() == "to redo: no record of its command line"

    def test_same_command_line(self, tmp_path):
        step = make_step(tmp_path)
        step.outputs.touch()
        (tmp_path / "step.cmd").write_text("SmoothImage 3 in.nii 8.0 out.nii 1\n")
        assert step.status() == "done"
        assert step.done()

    def test_command_line_changed(self, tmp_path):
        step = make_step(tmp_path)
        step.outputs.touch()
        (tmp_path / "step.cmd").write_text("SmoothImage 3 in.nii 6.0 out.nii 1\n")
        assert step.status() == "to redo: command line changed"

    def test_command_line_is_quoted(self, tmp_path):
        """As typed in a terminal: an argument with special characters is quoted."""
        step = Step(name="step", command=["echo", "[a,b]", "hello world"], outputs=PathList(), record=PathList(tmp_path / "step.cmd"))
        assert step.command_line == "echo '[a,b]' 'hello world'"


# --- check_tools ----------------------------------------------------------------------------------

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

    def test_method_uses_tools(self, tmp_path, monkeypatch):
        """B1mapPreprocessing.check_tools() checks its TOOLS."""
        monkeypatch.setenv("PATH", str(tmp_path))
        with pytest.raises(MissingToolError, match="4 tools not found"):
            make_b1prep(tmp_path).check_tools()


# --- run() ----------------------------------------------------------------------------------------

class TestRun:
    """run() with the commands replaced by a fake (fake_run): it records the commands and writes the outputs."""

    def test_all_steps_in_order(self, tmp_path, fake_tools, fake_run):
        b1prep = make_b1prep(tmp_path)
        b1prep.run()
        assert fake_run == [step.command for step in b1prep.steps()]
        assert b1prep.result.exists() == [True]

    def test_creates_work_dir(self, tmp_path, fake_tools, fake_run):
        b1prep = make_b1prep(tmp_path, work_dir=tmp_path / "deep" / "work")
        b1prep.run()
        assert (tmp_path / "deep" / "work").is_dir()

    def test_second_run_does_nothing(self, tmp_path, fake_tools, fake_run, capsys):
        b1prep = make_b1prep(tmp_path)
        b1prep.run()
        fake_run.clear()
        capsys.readouterr()
        b1prep.run()
        assert fake_run == []
        assert capsys.readouterr().out.splitlines() == [
            "B1map register: already done: b1map_mag_to_target_0GenericAffine.mat, b1map_1_mag_registered.nii",
            "B1map reslice: already done: b1map_2_field_resliced.nii",
            "B1map scale: already done: b1map_3_field_scaled.nii",
            "B1map smooth: already done: b1map_4_field_smoothed.nii",
        ]

    def test_records_written(self, tmp_path, fake_tools, fake_run):
        """After each step: its command line, in its record."""
        b1prep = make_b1prep(tmp_path)
        b1prep.run()
        for step in b1prep.steps():
            assert step.record.read_text() == [step.command_line + "\n"]

    def test_sigma_changed(self, tmp_path, fake_tools, fake_run, capsys):
        """A new sigma: only the smooth step runs again (the last one)."""
        make_b1prep(tmp_path, sigma=8).run()
        fake_run.clear()
        capsys.readouterr()
        make_b1prep(tmp_path, sigma=6).run()
        assert [command[0] for command in fake_run] == ["SmoothImage"]
        assert "B1map smooth: to redo: command line changed" in capsys.readouterr().out.splitlines()

    def test_scale_changed(self, tmp_path, fake_tools, fake_run, capsys):
        """A new scale: the scale step, AND the smooth step after it (same command line, but its input changed)."""
        make_b1prep(tmp_path, scale=1/1000).run()
        fake_run.clear()
        capsys.readouterr()
        make_b1prep(tmp_path, scale=1/800).run()
        assert [command[0] for command in fake_run] == ["ImageMath", "SmoothImage"]
        assert capsys.readouterr().out.splitlines()[:3] == [
            "B1map register: already done: b1map_mag_to_target_0GenericAffine.mat, b1map_1_mag_registered.nii",
            "B1map reslice: already done: b1map_2_field_resliced.nii",
            "B1map scale: to redo: command line changed",
        ]

    def test_target_changed(self, tmp_path, fake_tools, fake_run):
        """Another target: every step (the target is in the command lines of register and reslice)."""
        make_b1prep(tmp_path).run()
        fake_run.clear()
        make_b1prep(tmp_path, target=PathList("/data/dir3/other_target.nii")).run()
        assert [command[0] for command in fake_run] == ANTS_TOOLS

    def test_outputs_without_records(self, tmp_path, fake_tools, fake_run, capsys):
        """Outputs made before the records existed (or by hand): run again, once."""
        b1prep = make_b1prep(tmp_path)
        b1prep.run()
        for step in b1prep.steps():
            step.record.unlink()
        fake_run.clear()
        capsys.readouterr()
        b1prep.run()
        assert [command[0] for command in fake_run] == ANTS_TOOLS
        assert "B1map register: to redo: no record of its command line" in capsys.readouterr().out.splitlines()

    def test_failed_step_not_recorded(self, tmp_path, fake_tools, fake_run, monkeypatch):
        """A step that fails: its old record is removed, no new one: it runs again next time."""
        b1prep = make_b1prep(tmp_path, scale=1/1000)
        b1prep.run()

        def fail(command):
            raise subprocess.CalledProcessError(1, command)

        monkeypatch.setattr(cenir.mpm.preprocessing, "_run", fail)
        b1prep = make_b1prep(tmp_path, scale=1/800)
        with pytest.raises(subprocess.CalledProcessError):
            b1prep.run()
        assert not (tmp_path / "work" / ".b1map_scale.cmd").exists()
        assert b1prep.steps()[2].status() == "to redo: no record of its command line"

    def test_only_the_steps_not_done(self, tmp_path, fake_tools, fake_run):
        """e.g. after deleting the smoothed field to change sigma: only the smooth step runs again."""
        b1prep = make_b1prep(tmp_path)
        b1prep.run()
        b1prep.field_smoothed.unlink()
        fake_run.clear()
        b1prep.run()
        assert [command[0] for command in fake_run] == ["SmoothImage"]

    def test_missing_tool_writes_nothing(self, tmp_path, monkeypatch, fake_run):
        monkeypatch.setenv("PATH", str(tmp_path))
        b1prep = make_b1prep(tmp_path)
        with pytest.raises(MissingToolError):
            b1prep.run()
        assert fake_run == []
        assert not (tmp_path / "work").exists()

    def test_output_not_written_raises(self, tmp_path, fake_tools, monkeypatch):
        """A command that ends 'well' but without its output: stop, the next step would fail anyway."""
        monkeypatch.setattr(cenir.mpm.preprocessing, "_run", lambda command: None)
        with pytest.raises(RuntimeError, match="B1map register: the command ended without writing .*b1map_mag_to_target_0GenericAffine.mat"):
            make_b1prep(tmp_path).run()


class TestRunCommand:
    """_run(): the real command runner (no fake)."""

    def test_output_printed(self, capsys):
        cenir.mpm.preprocessing._run(["echo", "hello world"])
        assert capsys.readouterr().out == "$ echo 'hello world'\nhello world\n"

    def test_failure_raises(self):
        """Unlike PathList.run: a failing step must stop the preprocessing."""
        with pytest.raises(subprocess.CalledProcessError):
            cenir.mpm.preprocessing._run(["false"])


# --- display --------------------------------------------------------------------------------------

class TestDisplay:

    def test_structure(self, tmp_path):
        work   = tmp_path / "work"
        b1prep = make_b1prep(tmp_path, scale=1/1000, sigma=8)
        assert b1prep.structure().splitlines() == [
            "B1mapPreprocessing",
            "mag          : /data/dir1/mag.nii",
            "field        : /data/dir2/field.nii",
            "target       : /data/dir3/target.nii",
            f"work_dir     : {work}",
            "scale        : 0.001",
            "sigma        : 8 mm",
            "interpolation: Linear",
            "",
            "[1] register : to do",
            f"    $ antsRegistration --dimensionality 3 --output '[{work}/b1map_mag_to_target_,{work}/b1map_1_mag_registered.nii]' "
            "--collapse-output-transforms 1 --interpolation Linear --winsorize-image-intensities '[0.005,0.995]' "
            "--use-histogram-matching 0 --transform 'Rigid[0.1]' --metric 'MI[/data/dir3/target.nii,/data/dir1/mag.nii,1,32,Regular,0.25]' "
            "--convergence '[500x250x100,1e-6,10]' --shrink-factors 4x2x1 --smoothing-sigmas 2x1x0vox",
            "    -> b1map_mag_to_target_0GenericAffine.mat, b1map_1_mag_registered.nii",
            "",
            "[2] reslice : to do",
            f"    $ antsApplyTransforms --dimensionality 3 --input /data/dir2/field.nii --reference-image /data/dir3/target.nii "
            f"--transform {work}/b1map_mag_to_target_0GenericAffine.mat --interpolation Linear --output {work}/b1map_2_field_resliced.nii",
            "    -> b1map_2_field_resliced.nii",
            "",
            "[3] scale : to do",
            f"    $ ImageMath 3 {work}/b1map_3_field_scaled.nii m {work}/b1map_2_field_resliced.nii 0.001",
            "    -> b1map_3_field_scaled.nii",
            "",
            "[4] smooth : to do",
            f"    $ SmoothImage 3 {work}/b1map_3_field_scaled.nii 8.0 {work}/b1map_4_field_smoothed.nii 1",
            "    -> b1map_4_field_smoothed.nii",
        ]

    def test_structure_done(self, tmp_path, fake_tools, fake_run):
        b1prep = make_b1prep(tmp_path)
        b1prep.run()
        assert [line for line in b1prep.structure().splitlines() if line.startswith("[")] == [
            "[1] register : done",
            "[2] reslice : done",
            "[3] scale : done",
            "[4] smooth : done",
        ]

    def test_structure_scale_changed(self, tmp_path, fake_tools, fake_run):
        """What run() will do: the changed step, and the steps after it."""
        make_b1prep(tmp_path, scale=1/1000).run()
        b1prep = make_b1prep(tmp_path, scale=1/800)
        assert [line for line in b1prep.structure().splitlines() if line.startswith("[")] == [
            "[1] register : done",
            "[2] reslice : done",
            "[3] scale : to redo: command line changed",
            "[4] smooth : to redo: an earlier step runs",
        ]

    def test_repr(self, tmp_path, fake_tools, fake_run):
        b1prep = make_b1prep(tmp_path)
        assert repr(b1prep) == f"B1mapPreprocessing(0/4 steps done, result: {tmp_path / 'work' / 'b1map_4_field_smoothed.nii'})"
        b1prep.run()
        assert repr(b1prep) == f"B1mapPreprocessing(4/4 steps done, result: {tmp_path / 'work' / 'b1map_4_field_smoothed.nii'})"

    def test_print(self, tmp_path, capsys):
        b1prep = make_b1prep(tmp_path)
        b1prep.print()
        assert capsys.readouterr().out == b1prep.structure() + "\n"


# --- real ANTs, on small synthetic images (skipped without ANTs) ----------------------------------

@pytest.mark.skipif(any(shutil.which(tool) is None for tool in ANTS_TOOLS), reason="ANTs not in the PATH")
def test_real_ants(tmp_path):
    """The whole preprocessing with the real tools: the result is on the target grid, and ~1.0 (field 1000, scale 1/1000).
    The B1 map is coarser (4 mm) than the target (2 mm), and shifted by 4 mm: like a real B1 map."""
    nib = pytest.importorskip("nibabel")
    np  = pytest.importorskip("numpy")

    def ellipsoid(shape, voxel_mm, shift_mm):
        """A bright ellipsoid (the 'head') on a dark background, centered at the world origin + shift."""
        affine        = np.diag([voxel_mm, voxel_mm, voxel_mm, 1.0])
        affine[:3, 3] = -voxel_mm * (np.array(shape) - 1) / 2
        grid          = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), axis=-1)
        world         = grid @ affine[:3, :3].T + affine[:3, 3] - shift_mm
        inside        = ((world / [30, 24, 20]) ** 2).sum(axis=-1) <= 1
        image         = np.where(inside, 1000.0, 10.0) + 50 * np.sin(world[..., 0] / 5) * inside  # some texture for MI
        return image.astype(np.float32), affine

    target_data, target_affine = ellipsoid((48, 48, 40), voxel_mm=2.0, shift_mm=0)
    mag_data   , mag_affine    = ellipsoid((24, 24, 20), voxel_mm=4.0, shift_mm=4)
    field_data                 = np.full(mag_data.shape, 1000.0, dtype=np.float32)
    nib.save(nib.Nifti1Image(target_data, target_affine), tmp_path / "target.nii")
    nib.save(nib.Nifti1Image(mag_data   , mag_affine   ), tmp_path / "mag.nii"   )
    nib.save(nib.Nifti1Image(field_data , mag_affine   ), tmp_path / "field.nii" )

    b1map  = B1mapContainer(mag=PathList(tmp_path / "mag.nii"), field=PathList(tmp_path / "field.nii"))
    b1prep = B1mapPreprocessing(b1map=b1map, target=PathList(tmp_path / "target.nii"), work_dir=tmp_path / "work", scale=1/1000, sigma=4)
    b1prep.run()

    result = nib.load(b1prep.result[0])
    assert result.shape == target_data.shape
    np.testing.assert_allclose(result.affine, target_affine)
    center = np.asarray(result.dataobj)[16:32, 16:32, 12:28]
    np.testing.assert_allclose(center, 1.0, atol=0.01)

    # the 4 mm shift is corrected. Only resliced (no registration): correlation ~0.80, head overlap ~0.78 ; registered: ~0.96 and ~0.95
    registered = np.asarray(nib.load(b1prep.mag_registered[0]).dataobj).ravel()
    head       = target_data.ravel() > 500
    assert np.corrcoef(registered, target_data.ravel())[0, 1] > 0.9
    assert np.mean(registered[head] > 500)                    > 0.9  # the head of the magnitude is on the head of the target


# --- helpers --------------------------------------------------------------------------------------

def make_b1prep(tmp_path: Path, **changes) -> B1mapPreprocessing:
    """A B1mapPreprocessing on generic paths (nothing on disk), work dir in tmp_path. `changes`: arguments to change."""
    arguments = dict(b1map    = B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList("/data/dir2/field.nii")),
                     target   = PathList("/data/dir3/target.nii"),
                     work_dir = tmp_path / "work",
                     scale    = 1/1000)
    arguments.update(changes)
    return B1mapPreprocessing(**arguments)


def make_step(tmp_path: Path) -> Step:
    """A Step with 2 outputs and its record in tmp_path (nothing on disk)."""
    return Step(name    = "step",
                command = ["SmoothImage", "3", "in.nii", "8.0", "out.nii", "1"],
                outputs = PathList([tmp_path / "out1.nii", tmp_path / "out2.nii"]),
                record  = PathList(tmp_path / "step.cmd"))


@pytest.fixture
def fake_tools(tmp_path, monkeypatch):
    """PATH = a dir with the 4 ANTs tools as fake executables (they do nothing): check_tools finds them."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ANTS_TOOLS:
        (bin_dir / tool).write_text("#!/bin/sh\n")
        (bin_dir / tool).chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))


@pytest.fixture
def fake_run(monkeypatch):
    """Replaces _run (the real command runner): records each command, and writes the outputs of its step (empty files).
    Gives the list of the commands run."""
    commands: list[list[str]] = []

    def run(command: list[str]) -> None:
        commands.append(command)
        for argument in command:  # every output of the step is an argument (antsRegistration: inside `[prefix,warped]`)
            for path in argument.strip("[]").split(","):
                if Path(path).parent.name == "work" and path.endswith((".nii", "_")):
                    Path(path if path.endswith(".nii") else path + "0GenericAffine.mat").touch()

    monkeypatch.setattr(cenir.mpm.preprocessing, "_run", run)
    return commands
