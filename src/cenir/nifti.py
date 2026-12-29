"""Functions that read NIfTI files and write other ones. Each one exists in 2 versions:

    merge_to_4d     , split_to_3d       a simple function: it runs now
    step_merge_to_4d, step_split_to_3d  the same, as a step of a Workflow: it runs later, in Workflow.run()

        merge_to_4d(images_3D=echoes, image_4D=merged)                                   # merged is written now

        merge = step_merge_to_4d(step_name="merge", images_3D=echoes, image_4D=merged)   # a PythonStep, to return in steps()

    echoes, merged: PathList. See help(PythonStep).

Only the images are written, not their JSON sidecars.

For the developer, to add a function: its files are PathList arguments, it writes the outputs itself, and returns nothing.
Then its step is one line below it, always called step_<function>: tests/test_step_functions.py checks the name.
"""

import nibabel as nib
import numpy   as np

from cenir.path          import PathList
from cenir.workflow.step import python_step

def merge_to_4d(images_3D: PathList, image_4D: PathList) -> None:
    """The 3D images stacked in one 4D file, in the same order: the 1st file is the 1st volume.

        images_3D  the files read   : several 3D images, e.g. one per echo
        image_4D   the file  written: 1 path. It is replaced if it exists

    The 4D file is in float32, whatever the type of the 3D images: the decimals are kept.
    ValueError if the images are not on the same grid (number of voxels, voxel size, position)."""
    merged = nib.concat_images([str(path) for path in images_3D.paths()])  # type: ignore[no-untyped-call]
    merged.set_data_dtype(np.float32)  # not the int16 of the 1st image: it would round the others
    nib.save(merged, image_4D)
step_merge_to_4d = python_step(merge_to_4d, inputs="images_3D", outputs="image_4D")

def split_to_3d(image_4D: PathList, images_3D: PathList) -> None:
    """Each volume of the 4D file in its own 3D file, in the same order: the 1st volume is the 1st file.

        image_4D   the file  read   : 1 path
        images_3D  the files written: as many paths as volumes. They are replaced if they exist

    ValueError if there are not as many paths as volumes: nothing is written."""
    volumes = nib.four_to_three(nib.load(image_4D))  # type: ignore[no-untyped-call]
    if len(volumes) != images_3D.count:
        raise ValueError(f"split_to_3d: {image_4D} has {len(volumes)} volumes, but images_3D has {images_3D.count} path(s)")
    for volume, path in zip(volumes, images_3D.paths(), strict=True):
        nib.save(volume, path)
step_split_to_3d = python_step(split_to_3d, inputs="image_4D", outputs="images_3D")
