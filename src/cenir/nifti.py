import nibabel as nib
import numpy   as np

from cenir.path          import PathList
from cenir.workflow.step import python_step

def merge_to_4d(images_3D: PathList, image_4D: PathList) -> None:
    """The 3D images stacked in one 4D file, in the same order. ValueError if they are not on the same grid."""
    merged = nib.concat_images([str(path) for path in images_3D.paths()])  # type: ignore[no-untyped-call]
    merged.set_data_dtype(np.float32)  # not the int16 of the 1st image: it would round the others
    nib.save(merged, image_4D)
step_merge_to_4d = python_step(merge_to_4d, inputs="images_3D", outputs="image_4D")

def split_to_3d(image_4D: PathList, images_3D: PathList) -> None:
    """Each volume of the 4D file in its own 3D file, in the same order."""
    volumes = nib.four_to_three(nib.load(image_4D))  # type: ignore[no-untyped-call]
    for volume, path in zip(volumes, images_3D.paths(), strict=True):
        nib.save(volume, path)
step_split_to_3d = python_step(split_to_3d, inputs="image_4D", outputs="images_3D")
