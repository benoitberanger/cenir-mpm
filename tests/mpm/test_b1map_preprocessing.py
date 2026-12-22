"""B1mapPreprocessing: the B1+ field registered onto a target, resliced, scaled, smoothed (ANTs).

The engine (what runs again, logs, errors, print) is tested in tests/workflow: here, only what is specific to the B1 map.
"""
import shlex
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

# the thing to test
from cenir.command  import RunResult
from cenir.mpm      import B1mapContainer, B1mapPreprocessing
from cenir.path     import PathList
from cenir.workflow import CommandStep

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
        assert b1prep.transform      == [work / "b1map_1_mag_to_target_0GenericAffine.mat"]
        assert b1prep.mag_registered == [work / "b1map_1_mag_registered.nii"              ]
        assert b1prep.field_resliced == [work / "b1map_2_field_resliced.nii"              ]
        assert b1prep.field_scaled   == [work / "b1map_3_field_scaled.nii"                ]
        assert b1prep.field_smoothed == [work / "b1map_4_field_smoothed.nii"              ]
        assert b1prep.result         == [work / "b1map_4_field_smoothed.nii"              ]

    def test_nothing_written_by_init(self, tmp_path):
        make_b1prep(tmp_path)
        assert not (tmp_path / "work").exists()


class TestValidation:

    def test_no_target_raises(self, tmp_path):
        with pytest.raises(ValueError, match="target: expected 1 path, got 0"):
            make_b1prep(tmp_path, target=PathList())

    def test_no_mag_raises(self, tmp_path):
        b1map = B1mapContainer(mag=PathList(), field=PathList("/data/dir2/field.nii"))
        with pytest.raises(ValueError, match="b1map.mag: expected 1 path, got 0"):
            make_b1prep(tmp_path, b1map=b1map)

    @pytest.mark.parametrize("scale", [1/1000, None])  # None: from the JSON sidecar of the field
    def test_no_field_raises(self, tmp_path, scale):
        b1map = B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList())
        with pytest.raises(ValueError, match="b1map.field: expected 1 path, got 0"):
            make_b1prep(tmp_path, b1map=b1map, scale=scale)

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

    def test_scale_from_the_sidecar(self, tmp_path):
        """No `scale`: the factor comes from the JSON sidecar of the field (1/800 here), see B1mapContainer.infer_scale()."""
        b1prep = make_b1prep(tmp_path, b1map=make_b1map_with_sidecar(tmp_path), scale=None)
        assert shlex.split(b1prep.steps()[2].command)[-1] == "0.00125"
        assert "scale        : 0.00125 (from the JSON sidecar)" in b1prep.header()

    def test_scale_given_is_used(self, tmp_path):
        """A given `scale` is used as it is, whatever the JSON sidecar says (1/800 here)."""
        b1prep = make_b1prep(tmp_path, b1map=make_b1map_with_sidecar(tmp_path), scale=1/1000)
        assert shlex.split(b1prep.steps()[2].command)[-1] == "0.001"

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


# --- run() and display ----------------------------------------------------------------------------

def test_run_all_steps_in_order(tmp_path, monkeypatch):
    """run() without ANTs: the commands are replaced by a fake, which only writes the outputs of the step (empty files)."""
    steps_run = []

    def fake_execute(step: CommandStep) -> RunResult:
        steps_run.append(step.name)
        step.outputs.touch()
        return RunResult(exit_code=0, log="")

    monkeypatch.setattr(CommandStep       , "execute"    , fake_execute)
    monkeypatch.setattr(B1mapPreprocessing, "check_tools", lambda b1prep: None)

    mag    = PathList(tmp_path / "mag.nii"   )
    field  = PathList(tmp_path / "field.nii" )
    target = PathList(tmp_path / "target.nii")
    for file in (mag, field, target):
        file.touch()

    b1prep = make_b1prep(tmp_path, b1map=B1mapContainer(mag=mag, field=field), target=target)
    b1prep.run()
    assert steps_run              == ["register", "reslice", "scale", "smooth"]
    assert b1prep.result.exists() == [True]


def test_name(tmp_path):
    """name= : e.g. 2 B1 maps plugged in the same workflow."""
    assert make_b1prep(tmp_path                   ).name == "b1map"
    assert make_b1prep(tmp_path, name="b1map_anat").name == "b1map_anat"


def test_header(tmp_path):
    """The first lines of structure() and print(): the inputs and the settings."""
    assert make_b1prep(tmp_path, scale=1/1000, fwhm=8).header() == [
        "B1mapPreprocessing",
        "mag          : /data/dir1/mag.nii",
        "field        : /data/dir2/field.nii",
        "target       : /data/dir3/target.nii",
        f"work_dir     : {tmp_path / 'work'}",
        "scale        : 0.001 (given)",
        "fwhm         : 8.0 mm",
        "interpolation: Linear",
    ]


# --- real ANTs, on small synthetic images (skipped without ANTs) ----------------------------------

@pytest.mark.skipif(any(shutil.which(tool) is None for tool in ANTS_TOOLS), reason="ANTs not in the PATH")
class TestRealAnts:
    """The whole preprocessing with the real tools, run once (real_ants, below).
    The B1 map is coarser (4 mm) than the target (2 mm), and shifted by 4 mm: like a real B1 map. The field is 1000 everywhere."""

    def test_result_is_on_the_target_grid(self, real_ants):
        assert real_ants.result.shape  == real_ants.target.shape
        assert real_ants.result.affine == pytest.approx(real_ants.target.affine)

    def test_result_is_scaled(self, real_ants):
        """Field 1000, scale 1/1000: 1.0 in the center (the borders are smoothed with the outside of the B1 map)."""
        center = real_ants.result.get_fdata()[16:32, 16:32, 12:28]
        assert center == pytest.approx(1.0, abs=0.01)

    def test_shift_is_corrected(self, real_ants):
        """The head of the magnitude is on the head of the target.
        Only resliced (no registration): correlation ~0.80, head overlap ~0.78 ; registered: ~0.96 and ~0.95."""
        np         = pytest.importorskip("numpy")
        registered = real_ants.mag_registered.get_fdata().ravel()
        target     = real_ants.target        .get_fdata().ravel()
        head       = target > 500
        assert np.corrcoef(registered, target)[0, 1] > 0.9
        assert np.mean(registered[head] > 500)       > 0.9


# --- helpers --------------------------------------------------------------------------------------

def make_b1prep(tmp_path: Path, **changes) -> B1mapPreprocessing:
    """A B1mapPreprocessing on generic paths (nothing on disk), work dir in tmp_path. `changes`: arguments to change."""
    arguments = dict(b1map    = B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList("/data/dir2/field.nii")),
                     target   = PathList("/data/dir3/target.nii"),
                     work_dir = tmp_path / "work",
                     scale    = 1/1000)
    arguments.update(changes)
    return B1mapPreprocessing(**arguments)


def make_b1map_with_sidecar(tmp_path: Path) -> B1mapContainer:
    """A B1mapContainer whose field has a JSON sidecar (a satTFL, 80 degrees): its scale is 1/800."""
    (tmp_path / "field.json").write_text('{"ImageComments": "flip angle map", "FlipAngle": 80}')
    return B1mapContainer(mag=PathList("/data/dir1/mag.nii"), field=PathList(tmp_path / "field.nii"))


@pytest.fixture(scope="module")
def real_ants(tmp_path_factory) -> SimpleNamespace:
    """Runs the preprocessing with the real ANTs, once for all the tests. Gives 3 images: .target, .mag_registered, .result"""
    nib      = pytest.importorskip("nibabel")
    np       = pytest.importorskip("numpy")
    data_dir = tmp_path_factory.mktemp("real_ants")

    def ellipsoid(shape, voxel_mm, shift_mm):
        """A bright ellipsoid (the 'head') on a dark background, centered at the world origin + shift."""
        affine        = np.diag([voxel_mm, voxel_mm, voxel_mm, 1.0])
        affine[:3, 3] = -voxel_mm * (np.array(shape) - 1) / 2
        grid          = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), axis=-1)
        world         = grid @ affine[:3, :3].T + affine[:3, 3] - shift_mm
        inside        = ((world / [30, 24, 20]) ** 2).sum(axis=-1) <= 1
        image         = np.where(inside, 1000.0, 10.0) + 50 * np.sin(world[..., 0] / 5) * inside  # some texture for MI
        return nib.Nifti1Image(image.astype(np.float32), affine)

    target = ellipsoid((48, 48, 40), voxel_mm=2.0, shift_mm=0)
    mag    = ellipsoid((24, 24, 20), voxel_mm=4.0, shift_mm=4)
    field  = nib.Nifti1Image(np.full(mag.shape, 1000.0, dtype=np.float32), mag.affine)
    nib.save(target, data_dir / "target.nii")
    nib.save(mag   , data_dir / "mag.nii"   )
    nib.save(field , data_dir / "field.nii" )

    b1map  = B1mapContainer(mag=PathList(data_dir / "mag.nii"), field=PathList(data_dir / "field.nii"))
    b1prep = B1mapPreprocessing(b1map=b1map, target=PathList(data_dir / "target.nii"), work_dir=data_dir / "work", scale=1/1000, fwhm=8)
    b1prep.run()
    return SimpleNamespace(target=target, mag_registered=nib.load(b1prep.mag_registered), result=nib.load(b1prep.result))
