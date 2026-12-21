"""B1mapPreprocessing: the B1+ field registered onto a target, resliced, scaled, smoothed (ANTs).

The engine (status, logs, errors) is tested in tests/workflow: here, what is specific to the B1 map.
"""
import shlex
import shutil
from pathlib import Path

import pytest

# the thing to test
from cenir.command  import RunResult
from cenir.mpm      import B1mapContainer, B1mapPreprocessing
from cenir.path     import PathList
from cenir.workflow import CommandStep, MissingToolError, Workflow

ANTS_TOOLS = ["antsRegistration", "antsApplyTransforms", "ImageMath", "SmoothImage"]


# --- inputs and outputs ---------------------------------------------------------------------------

class TestPaths:

    def test_is_a_workflow(self, tmp_path):
        assert isinstance(make_b1prep(tmp_path), Workflow)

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
        assert b1prep.transform      == [work / "b1map_1_mag_to_target_0GenericAffine.mat"]
        assert b1prep.mag_registered == [work / "b1map_1_mag_registered.nii"              ]
        assert b1prep.field_resliced == [work / "b1map_2_field_resliced.nii"              ]
        assert b1prep.field_scaled   == [work / "b1map_3_field_scaled.nii"                ]
        assert b1prep.field_smoothed == [work / "b1map_4_field_smoothed.nii"              ]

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
        with pytest.raises(ValueError, match="target: expected 1 path, got 0"):
            make_b1prep(tmp_path, target=PathList())

    def test_2_targets_raises(self, tmp_path):
        """e.g. all the echoes of a contrast, instead of the 1st one."""
        with pytest.raises(ValueError, match="target: expected 1 path, got 2"):
            make_b1prep(tmp_path, target=PathList(["/data/dir3/e1.nii", "/data/dir3/e2.nii"]))

    def test_no_mag_raises(self, tmp_path):
        b1map = B1mapContainer(mag=PathList(), field=PathList("/data/dir2/field.nii"))
        with pytest.raises(ValueError, match="b1map.mag: expected 1 path, got 0"):
            make_b1prep(tmp_path, b1map=b1map)

    @pytest.mark.parametrize("scale", [1/1000, None])  # None: from the JSON sidecar of the field
    def test_no_field_raises(self, tmp_path, scale):
        b1map = B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList())
        with pytest.raises(ValueError, match="b1map.field: expected 1 path, got 0"):
            make_b1prep(tmp_path, b1map=b1map, scale=scale)

    def test_2_work_dirs_raises(self, tmp_path):
        with pytest.raises(ValueError, match="work_dir: expected 1 path, got 2"):
            make_b1prep(tmp_path, work_dir=PathList([tmp_path / "work1", tmp_path / "work2"]))

    @pytest.mark.parametrize("scale", [0, -0.001])
    def test_scale_not_positive_raises(self, tmp_path, scale):
        with pytest.raises(ValueError, match="scale must be > 0"):
            make_b1prep(tmp_path, scale=scale)

    @pytest.mark.parametrize("fwhm", [0, -8.0])
    def test_fwhm_not_positive_raises(self, tmp_path, fwhm):
        with pytest.raises(ValueError, match="fwhm must be > 0"):
            make_b1prep(tmp_path, fwhm=fwhm)


# --- the steps ------------------------------------------------------------------------------------

class TestSteps:
    """steps(): the 4 command lines, written out in full, and the files each one reads and writes. Nothing is run."""

    def test_names(self, tmp_path):
        assert [step.name for step in make_b1prep(tmp_path).steps()] == ["register", "reslice", "scale", "smooth"]

    def test_all_command_steps(self, tmp_path):
        assert all(isinstance(step, CommandStep) for step in make_b1prep(tmp_path).steps())

    def test_register(self, tmp_path):
        """The magnitude onto the target, rigid. The registered magnitude is written, to check the registration.
        A fixed random seed: without it, 2 runs on the same data differ by ~0.3 mm (random sampling of the metric)."""
        work = tmp_path / "work"
        step = make_b1prep(tmp_path).steps()[0]
        assert shlex.split(step.command) == [
            "antsRegistration",
            "--dimensionality"             , "3",
            "--random-seed"                , "42",
            "--output"                     , f"[{work}/b1map_1_mag_to_target_,{work}/b1map_1_mag_registered.nii]",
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
        assert step.inputs               == ["/data/dir3/target.nii", "/data/dir1/mag.nii"]
        assert step.outputs              == [work / "b1map_1_mag_to_target_0GenericAffine.mat", work / "b1map_1_mag_registered.nii"]

    def test_reslice(self, tmp_path):
        """The field, moved with the transform of the magnitude, onto the grid of the target."""
        work = tmp_path / "work"
        step = make_b1prep(tmp_path).steps()[1]
        assert shlex.split(step.command) == [
            "antsApplyTransforms",
            "--dimensionality"  , "3",
            "--input"           , "/data/dir2/field.nii",
            "--reference-image" , "/data/dir3/target.nii",
            "--transform"       , f"{work}/b1map_1_mag_to_target_0GenericAffine.mat",
            "--interpolation"   , "Linear",
            "--output-data-type", "float",
            "--output"          , f"{work}/b1map_2_field_resliced.nii",
        ]
        assert step.inputs               == ["/data/dir2/field.nii", "/data/dir3/target.nii", work / "b1map_1_mag_to_target_0GenericAffine.mat"]
        assert step.outputs              == [work / "b1map_2_field_resliced.nii"]

    def test_reslice_interpolation(self, tmp_path):
        step = make_b1prep(tmp_path, interpolation="LanczosWindowedSinc").steps()[1]
        assert "--interpolation LanczosWindowedSinc" in step.description()

    def test_scale(self, tmp_path):
        work = tmp_path / "work"
        step = make_b1prep(tmp_path, scale=1/1000).steps()[2]
        assert shlex.split(step.command) == ["ImageMath", "3", f"{work}/b1map_3_field_scaled.nii", "m", f"{work}/b1map_2_field_resliced.nii", "0.001"]
        assert step.inputs               == [work / "b1map_2_field_resliced.nii"]
        assert step.outputs              == [work / "b1map_3_field_scaled.nii"]

    def test_scale_not_rounded(self, tmp_path):
        """1/800 (qMT example): all its digits."""
        step = make_b1prep(tmp_path, scale=1/800).steps()[2]
        assert shlex.split(step.command)[-1] == "0.00125"

    def test_scale_from_the_sidecar(self, tmp_path):
        """No `scale`: the factor comes from the JSON sidecar of the field, see B1mapContainer.infer_scale()."""
        (tmp_path / "field.json").write_text('{"ImageComments": "flip angle map", "FlipAngle": 80}')
        b1map  = B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList(tmp_path / "field.nii"))
        b1prep = make_b1prep(tmp_path, b1map=b1map, scale=None)
        assert shlex.split(b1prep.steps()[2].command)[-1] == "0.00125"
        assert "scale        : 0.00125 (from the JSON sidecar)" in b1prep.header()

    def test_scale_given_is_used(self, tmp_path):
        """A given `scale` is used as it is, whatever the JSON sidecar says."""
        (tmp_path / "field.json").write_text('{"ImageComments": "flip angle map", "FlipAngle": 80}')
        b1map = B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList(tmp_path / "field.nii"))
        step  = make_b1prep(tmp_path, b1map=b1map, scale=1/1000).steps()[2]
        assert shlex.split(step.command)[-1] == "0.001"

    def test_smooth(self, tmp_path):
        """SmoothImage needs a sigma: 8 mm / 2.3548 = 3.3973 mm. The last argument `1`: sigma in mm (its default is in voxels)."""
        work = tmp_path / "work"
        step = make_b1prep(tmp_path, fwhm=8).steps()[3]
        assert shlex.split(step.command) == ["SmoothImage", "3", f"{work}/b1map_3_field_scaled.nii", "3.3973", f"{work}/b1map_4_field_smoothed.nii", "1"]
        assert step.inputs               == [work / "b1map_3_field_scaled.nii"]
        assert step.outputs              == [work / "b1map_4_field_smoothed.nii"]

    def test_tools_cover_the_steps(self, tmp_path):
        """TOOLS lists exactly the commands of the steps."""
        commands = [shlex.split(step.command)[0] for step in make_b1prep(tmp_path).steps()]
        assert B1mapPreprocessing.TOOLS == {"ANTs": commands}


# --- run() ----------------------------------------------------------------------------------------

class TestRun:
    """run() with fake ANTs tools on the PATH (fake_tools) and the commands replaced by a fake (fake_run), which records
    the commands and writes the outputs. The input files exist (empty), in tmp_path/data."""

    def test_all_steps_in_order(self, tmp_path, fake_tools, fake_run):
        b1prep = make_b1prep_on_disk(tmp_path)
        b1prep.run()
        assert fake_run == [shlex.split(step.command) for step in b1prep.steps()]
        assert b1prep.result.exists() == [True]

    def test_logs(self, tmp_path, fake_tools, fake_run):
        """One log per step, in work_dir/.workflow/."""
        make_b1prep_on_disk(tmp_path).run()
        assert sorted(path.name for path in (tmp_path / "work" / ".workflow").iterdir()) == [
            "b1map_01_register.log", "b1map_02_reslice.log", "b1map_03_scale.log", "b1map_04_smooth.log"]

    def test_second_run_does_nothing(self, tmp_path, fake_tools, fake_run, capsys):
        make_b1prep_on_disk(tmp_path).run()
        fake_run.clear()
        capsys.readouterr()
        make_b1prep_on_disk(tmp_path).run()
        assert fake_run == []
        assert capsys.readouterr().out.splitlines() == [
            f"b1map: work_dir is {tmp_path / 'work'}",
            "b1map register: already done -> b1map_1_mag_to_target_0GenericAffine.mat, b1map_1_mag_registered.nii",
            "b1map reslice : already done -> b1map_2_field_resliced.nii",
            "b1map scale   : already done -> b1map_3_field_scaled.nii",
            "b1map smooth  : already done -> b1map_4_field_smoothed.nii",
            "b1map: all done",
        ]

    @pytest.mark.parametrize(("deleted", "tools"), [
        ("b1map_4_field_smoothed.nii", ["SmoothImage"]),                                      # e.g. a new fwhm
        ("b1map_3_field_scaled.nii"  , ["ImageMath", "SmoothImage"]),                         # e.g. a new scale
        ("b1map_2_field_resliced.nii", ["antsApplyTransforms", "ImageMath", "SmoothImage"]),  # e.g. a new interpolation
        ("b1map_1_mag_registered.nii", ANTS_TOOLS),                                           # e.g. a new target
    ])
    def test_file_deleted(self, tmp_path, fake_tools, fake_run, deleted, tools):
        """The files to delete after a change (see the class docstring): this step and the next ones run again."""
        make_b1prep_on_disk(tmp_path).run()
        fake_run.clear()
        (tmp_path / "work" / deleted).unlink()
        make_b1prep_on_disk(tmp_path).run(redo_next_steps=True)
        assert [command[0] for command in fake_run] == tools

    def test_file_deleted_by_default(self, tmp_path, fake_tools, fake_run):
        """Without redo_next_steps: only the step of the deleted file."""
        make_b1prep_on_disk(tmp_path).run()
        fake_run.clear()
        (tmp_path / "work" / "b1map_3_field_scaled.nii").unlink()
        make_b1prep_on_disk(tmp_path).run()
        assert [command[0] for command in fake_run] == ["ImageMath"]

    def test_fwhm_changed_is_not_seen(self, tmp_path, fake_tools, fake_run):
        """A new fwhm, without deleting the file: the old result is kept."""
        make_b1prep_on_disk(tmp_path, fwhm=8).run()
        assert statuses(make_b1prep_on_disk(tmp_path, fwhm=6)) == {"register": "done", "reslice": "done", "scale": "done", "smooth": "done"}

    def test_missing_tool_writes_nothing(self, tmp_path, monkeypatch, fake_run):
        monkeypatch.setenv("PATH", str(tmp_path))
        with pytest.raises(MissingToolError, match="4 tools not found"):
            make_b1prep_on_disk(tmp_path).run()
        assert fake_run == []
        assert not (tmp_path / "work").exists()

    def test_missing_input_writes_nothing(self, tmp_path, fake_tools, fake_run):
        """The raw files on /data/... do not exist: nothing runs."""
        with pytest.raises(FileNotFoundError, match=r"register: /data/dir3/target\.nii"):
            make_b1prep(tmp_path).run()
        assert fake_run == []

    def test_failed_step(self, tmp_path, fake_tools, monkeypatch):
        """A command that fails, without its output: RuntimeError, the next steps do not run."""
        monkeypatch.setattr(CommandStep, "execute", lambda step: RunResult(exit_code=1, log="error\n"))
        with pytest.raises(RuntimeError, match="b1map register: ended with exit code 1, without writing"):
            make_b1prep_on_disk(tmp_path).run()
        assert [path.name for path in (tmp_path / "work" / ".workflow").iterdir()] == ["b1map_01_register.log"]

    def test_output_not_written_raises(self, tmp_path, fake_tools, monkeypatch):
        """A command that ends 'well' but without its output: stop, the next step would fail anyway."""
        monkeypatch.setattr(CommandStep, "execute", lambda step: RunResult(exit_code=0, log=""))
        with pytest.raises(RuntimeError, match="b1map register: ended with exit code 0, without writing .*b1map_1_mag_to_target_0GenericAffine.mat"):
            make_b1prep_on_disk(tmp_path).run()


# --- display --------------------------------------------------------------------------------------

class TestDisplay:

    def test_structure(self, tmp_path):
        work   = tmp_path / "work"
        b1prep = make_b1prep(tmp_path, scale=1/1000, fwhm=8)
        assert b1prep.structure().splitlines() == [
            "B1mapPreprocessing",
            "mag          : /data/dir1/mag.nii",
            "field        : /data/dir2/field.nii",
            "target       : /data/dir3/target.nii",
            f"work_dir     : {work}",
            "scale        : 0.001 (given)",
            "fwhm         : 8.0 mm",
            "interpolation: Linear",
            "",
            "[1] register : to do",
            f"    antsRegistration --dimensionality 3 --random-seed 42 --output '[{work}/b1map_1_mag_to_target_,{work}/b1map_1_mag_registered.nii]' "
            "--collapse-output-transforms 1 --interpolation Linear --winsorize-image-intensities '[0.005,0.995]' "
            "--use-histogram-matching 0 --transform 'Rigid[0.1]' --metric 'MI[/data/dir3/target.nii,/data/dir1/mag.nii,1,32,Regular,0.25]' "
            "--convergence '[500x250x100,1e-6,10]' --shrink-factors 4x2x1 --smoothing-sigmas 2x1x0vox",
            "    <- target.nii, mag.nii",
            "    -> b1map_1_mag_to_target_0GenericAffine.mat, b1map_1_mag_registered.nii",
            "",
            "[2] reslice : to do",
            f"    antsApplyTransforms --dimensionality 3 --input /data/dir2/field.nii --reference-image /data/dir3/target.nii "
            f"--transform {work}/b1map_1_mag_to_target_0GenericAffine.mat --interpolation Linear --output-data-type float --output {work}/b1map_2_field_resliced.nii",
            "    <- field.nii, target.nii, b1map_1_mag_to_target_0GenericAffine.mat",
            "    -> b1map_2_field_resliced.nii",
            "",
            "[3] scale : to do",
            f"    ImageMath 3 {work}/b1map_3_field_scaled.nii m {work}/b1map_2_field_resliced.nii 0.001",
            "    <- b1map_2_field_resliced.nii",
            "    -> b1map_3_field_scaled.nii",
            "",
            "[4] smooth : to do",
            f"    SmoothImage 3 {work}/b1map_3_field_scaled.nii 3.3973 {work}/b1map_4_field_smoothed.nii 1",
            "    <- b1map_3_field_scaled.nii",
            "    -> b1map_4_field_smoothed.nii",
        ]

    def test_repr(self, tmp_path):
        assert repr(make_b1prep(tmp_path)) == f"B1mapPreprocessing(work_dir: {tmp_path / 'work'})"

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
    b1prep = B1mapPreprocessing(b1map=b1map, target=PathList(tmp_path / "target.nii"), work_dir=tmp_path / "work", scale=1/1000, fwhm=8)
    b1prep.run()

    result = nib.load(b1prep.result)
    assert result.shape == target_data.shape
    np.testing.assert_allclose(result.affine, target_affine)
    center = np.asarray(result.dataobj)[16:32, 16:32, 12:28]
    np.testing.assert_allclose(center, 1.0, atol=0.01)

    # the 4 mm shift is corrected. Only resliced (no registration): correlation ~0.80, head overlap ~0.78 ; registered: ~0.96 and ~0.95
    registered = np.asarray(nib.load(b1prep.mag_registered).dataobj).ravel()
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


def make_b1prep_on_disk(tmp_path: Path, **changes) -> B1mapPreprocessing:
    """Like make_b1prep, but the inputs exist (empty files, written when missing) in tmp_path/data: for run()."""
    data  = tmp_path / "data"
    files = dict(mag=data / "dir1" / "mag.nii", field=data / "dir2" / "field.nii", target=data / "dir3" / "target.nii")
    for path in files.values():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    arguments = dict(b1map  = B1mapContainer(mag=PathList(files["mag"]), field=PathList(files["field"])),
                     target = PathList(files["target"]))
    arguments.update(changes)
    return make_b1prep(tmp_path, **arguments)


def statuses(workflow: Workflow) -> dict[str, str]:
    """{step name: status}: easy to compare."""
    return {step.name: "done" if step.is_done() else "to do" for step in workflow.steps()}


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
    """Replaces CommandStep.execute (which runs the real command): records each command, and writes the outputs of
    its step (files holding the command line). Gives the list of the commands run."""
    commands: list[list[str]] = []

    def run(step: CommandStep) -> RunResult:
        command = shlex.split(step.command)
        commands.append(command)
        for argument in command:  # every output of the step is an argument (antsRegistration: inside `[prefix,warped]`)
            for path in argument.strip("[]").split(","):
                if Path(path).parent.name == "work" and path.endswith((".nii", "_")):
                    Path(path if path.endswith(".nii") else path + "0GenericAffine.mat").write_text(" ".join(command))
        return RunResult(exit_code=0, log="")

    monkeypatch.setattr(CommandStep, "execute", run)
    return commands
