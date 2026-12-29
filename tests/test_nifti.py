"""cenir.nifti: merge 3D images in a 4D file, and split it. With small real images: 2 x 3 x 4 voxels."""
import nibabel as nib
import numpy   as np
import pytest

# the things to test
from cenir.nifti import merge_to_4d, split_to_3d
from cenir.path  import PathList


class TestMergeTo4d:

    def test_volumes_in_the_order_of_the_files(self, tmp_path):
        write_image(tmp_path / "echo1.nii", value=10)
        write_image(tmp_path / "echo2.nii", value=20)
        write_image(tmp_path / "echo3.nii", value=30)
        merge_to_4d(images_3D = PathList([tmp_path / "echo1.nii", tmp_path / "echo2.nii", tmp_path / "echo3.nii"]),
                    image_4D  = PathList(tmp_path / "merged.nii"))
        merged = nib.load(tmp_path / "merged.nii").get_fdata()
        assert merged.shape          == (2, 3, 4, 3)
        assert list(merged[0, 0, 0]) == pytest.approx([10, 20, 30])

    def test_decimals_are_kept(self, tmp_path):
        """Not rounded, even when the 1st image has integers."""
        write_image(tmp_path / "echo1.nii", value=0   , dtype=np.int16)
        write_image(tmp_path / "echo2.nii", value=0.25)
        write_image(tmp_path / "echo3.nii", value=4000)
        merge_to_4d(images_3D = PathList([tmp_path / "echo1.nii", tmp_path / "echo2.nii", tmp_path / "echo3.nii"]),
                    image_4D  = PathList(tmp_path / "merged.nii"))
        merged = nib.load(tmp_path / "merged.nii").get_fdata()
        assert list(merged[0, 0, 0]) == pytest.approx([0, 0.25, 4000])

    def test_different_grids_raise(self, tmp_path):
        """The same number of voxels, but not the same voxel size."""
        write_image(tmp_path / "echo1.nii", value=10, voxel_size=1)
        write_image(tmp_path / "echo2.nii", value=20, voxel_size=2)
        with pytest.raises(ValueError, match="Affine"):
            merge_to_4d(images_3D = PathList([tmp_path / "echo1.nii", tmp_path / "echo2.nii"]),
                        image_4D  = PathList(tmp_path / "merged.nii"))


class TestSplitTo3d:

    def test_files_in_the_order_of_the_volumes(self, tmp_path):
        write_image(tmp_path / "merged.nii", value=[10, 20])
        split_to_3d(image_4D  = PathList(tmp_path / "merged.nii"),
                    images_3D = PathList([tmp_path / "echo1.nii", tmp_path / "echo2.nii"]))
        echo1 = nib.load(tmp_path / "echo1.nii").get_fdata()
        echo2 = nib.load(tmp_path / "echo2.nii").get_fdata()
        assert echo1.shape    == (2, 3, 4)
        assert echo1[0, 0, 0] == pytest.approx(10)
        assert echo2[0, 0, 0] == pytest.approx(20)

    def test_wrong_number_of_files_raises(self, tmp_path):
        write_image(tmp_path / "merged.nii", value=[10, 20])
        with pytest.raises(ValueError, match=r"merged\.nii has 2 volumes, but images_3D has 1 path"):
            split_to_3d(image_4D  = PathList(tmp_path / "merged.nii"),
                        images_3D = PathList(tmp_path / "echo1.nii"))

    def test_nothing_written_when_the_number_of_files_is_wrong(self, tmp_path):
        write_image(tmp_path / "merged.nii", value=[10, 20])
        with pytest.raises(ValueError):  # noqa: PT011  # the message is tested above
            split_to_3d(image_4D  = PathList(tmp_path / "merged.nii"),
                        images_3D = PathList(tmp_path / "echo1.nii"))
        assert not (tmp_path / "echo1.nii").exists()


# --- helpers --------------------------------------------------------------------------------------

def write_image(path, value, dtype=np.float32, voxel_size=1):
    """An image with the same value in each voxel. A list of values: a 4D image, one value per volume."""
    shape  = (2, 3, 4, *np.shape(value))
    data   = np.full(shape, value, dtype=dtype)
    affine = np.diag([voxel_size, voxel_size, voxel_size, 1])
    nib.save(nib.Nifti1Image(data, affine), path)
