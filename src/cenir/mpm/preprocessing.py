r"""B1mapPreprocessing: the B1+ field of a B1 map, registered onto a target image, resliced, scaled and smoothed.

Typical use:
    from cenir.path import PathList
    from cenir.mpm  import B1mapContainer, B1mapPreprocessing

    session = PathList("/data/sub1")
    b1map   = B1mapContainer.from_pathlist(mag  =session.gdir(r"b1map_3DREAM$"      ).gfile(r"\.nii$"),
                                           field=session.gdir(r"b1map_3DREAM_relB1$").gfile(r"\.nii$"))
    b1prep  = B1mapPreprocessing(b1map   =b1map,
                                 target  =session.gdir(r"_mt0_.*_c9$").gfile(r"_e1\.nii$"),  # 1 file
                                 work_dir=session / "work" / "b1map",
                                 scale   =1/1000)
    b1prep.print()    # the inputs, then each step: done or to do, its command line, its outputs
    b1prep.run()      # checks the tools (ANTs), then runs the steps not done yet
    b1prep.result     # PathList of 1 file: the B1 map on the target grid, ready for the fit
"""

from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

from cenir.path import PathList

from .container import B1mapContainer
from .tools     import check_tools

__all__ = ["B1mapPreprocessing", "Step"]  # public API


###############################################################################
# Step
###############################################################################

@dataclass
class Step:
    """One step of a preprocessing: ONE command line, the files it writes, and where its command line is recorded.

    The step is done when its outputs exist AND were made by the SAME command line (recorded in `record` after each
    successful run): a new setting (e.g. sigma) or a new input file changes the command line, so the step is run again.
    Not seen: an input file overwritten in place, under the same path (delete the outputs to run the step again)."""
    name   : str        # e.g. "register"
    command: list[str]  # each item is ONE argument (no shell)
    outputs: PathList   # the files written by the command
    record : PathList   # 1 file: the command line of the last successful run

    @property
    def command_line(self) -> str:
        """The command as typed in a terminal (quoted where needed): what is recorded."""
        return shlex.join(self.command)

    def status(self) -> str:
        """'done', or why the step must run: 'to do' (an output is missing), 'to redo: ...' (outputs made by another command).
        Only this step: B1mapPreprocessing.run() also runs again every step after a step that runs."""
        if not all(self.outputs.exists())                         : return "to do"
        if not all(self.record .exists())                         : return "to redo: no record of its command line"
        if self.record.read_text()[0] != self.command_line + "\n": return "to redo: command line changed"
        return "done"

    def done(self) -> bool:
        """True when the outputs exist and were made by this command line."""
        return self.status() == "done"


###############################################################################
# B1mapPreprocessing
###############################################################################

class B1mapPreprocessing:
    r"""The B1+ field of ONE B1 map, made ready for a quantitative fit: on the grid of a target image, scaled, smoothed.

        b1prep = B1mapPreprocessing(b1map=b1map, target=target, work_dir=work_dir, scale=1/1000)
        b1prep.run()
        b1prep.result     # PathList of 1 file: work_dir/b1map_4_field_smoothed.nii

    The 4 steps (ANTs), each one writes in `work_dir`:
      1. register : the magnitude (.mag, anatomical) onto the target, rigid  -> .transform, .mag_registered (to check the registration)
      2. reslice  : the field (.field) moved with this transform, onto the grid of the target -> .field_resliced
      3. scale    : multiplied by `scale`, so that 1.0 means "no B1 inhomogeneity"            -> .field_scaled
      4. smooth   : gaussian, `sigma` in mm                                                    -> .field_smoothed (= .result)

    The field is not registered itself (no anatomy in it): it moves with the magnitude, acquired at the same time.

    Arguments:
      b1map         B1mapContainer: .mag and .field, 1 file each
      target        PathList of 1 file: the image the B1 map goes onto (e.g. the 1st echo of the target contrast)
      work_dir      where the files are written (created by run())
      scale         factor applied to the field, e.g. 1/1000 for the 3DREAM relB1 (1000 <-> B1 = 1.0)
      sigma         smoothing, gaussian sigma in mm (default 8.0)
      interpolation of the field in step 2, an antsApplyTransforms interpolation (default "Linear":
                    no ringing on a smooth field, unlike LanczosWindowedSinc)

    Nothing is read or written when the object is made: print() shows the plan, run() does it.
    run() skips a step when its outputs exist and were made by the same command line (see Step): after changing `sigma`,
    only the smooth step runs again ; after changing `scale`, the scale step AND the steps after it (their input changed).
    """

    # the external tools called by the steps: {command: package}, checked by run() before writing anything
    TOOLS: dict[str, str] = {
        "antsRegistration"   : "ANTs",
        "antsApplyTransforms": "ANTs",
        "ImageMath"          : "ANTs",
        "SmoothImage"        : "ANTs",
    }

    def __init__(self,
                 b1map        : B1mapContainer,
                 target       : PathList,
                 work_dir     : str | os.PathLike[str] | PathList,
                 scale        : float,
                 sigma        : float = 8.0,
                 interpolation: str   = "Linear",
                 ) -> None:
        if scale <= 0: raise ValueError(f"scale must be > 0, got {scale}")
        if sigma <= 0: raise ValueError(f"sigma must be > 0 (mm), got {sigma}")

        # inputs: ONE file each
        self.mag     : PathList = PathList(_one_path("b1map.mag"  , b1map.mag  ))
        self.field   : PathList = PathList(_one_path("b1map.field", b1map.field))
        self.target  : PathList = PathList(_one_path("target"     , target     ))
        self.work_dir: PathList = PathList(_one_path("work_dir"   , work_dir if isinstance(work_dir, PathList) else PathList(work_dir)))

        # settings
        self.scale        : float = scale
        self.sigma        : float = sigma
        self.interpolation: str   = interpolation

        # outputs, in work_dir (the numbers give the order of the steps)
        self.transform_prefix: PathList = self.work_dir / "b1map_mag_to_target_"  # antsRegistration adds `0GenericAffine.mat`
        self.transform       : PathList = self.work_dir / "b1map_mag_to_target_0GenericAffine.mat"
        self.mag_registered  : PathList = self.work_dir / "b1map_1_mag_registered.nii"
        self.field_resliced  : PathList = self.work_dir / "b1map_2_field_resliced.nii"
        self.field_scaled    : PathList = self.work_dir / "b1map_3_field_scaled.nii"
        self.field_smoothed  : PathList = self.work_dir / "b1map_4_field_smoothed.nii"
        # the command line of each step, recorded after it succeeds: .b1map_register.cmd ... (hidden files)

    @property
    def result(self) -> PathList:
        """The final B1 map: .field_smoothed (on the target grid, scaled, smoothed)."""
        return self.field_smoothed

    def steps(self) -> list[Step]:
        """The 4 steps, in order: their command lines and outputs. Nothing is run."""
        mag      = str(self.mag             [0])
        field    = str(self.field           [0])
        target   = str(self.target          [0])
        prefix   = str(self.transform_prefix[0])
        mag_reg  = str(self.mag_registered  [0])
        resliced = str(self.field_resliced  [0])
        scaled   = str(self.field_scaled    [0])
        smoothed = str(self.field_smoothed  [0])
        return [
            Step(name    = "register",
                 command = ["antsRegistration",
                            "--dimensionality"              , "3",
                            "--output"                      , f"[{prefix},{mag_reg}]",
                            "--collapse-output-transforms"  , "1",
                            "--interpolation"               , "Linear",
                            "--winsorize-image-intensities" , "[0.005,0.995]",
                            "--use-histogram-matching"      , "0",
                            "--transform"                   , "Rigid[0.1]",
                            "--metric"                      , f"MI[{target},{mag},1,32,Regular,0.25]",
                            "--convergence"                 , "[500x250x100,1e-6,10]",
                            "--shrink-factors"              , "4x2x1",
                            "--smoothing-sigmas"            , "2x1x0vox"],
                 outputs = self.transform + self.mag_registered,
                 record  = self._record("register")),
            Step(name    = "reslice",
                 command = ["antsApplyTransforms",
                            "--dimensionality"              , "3",
                            "--input"                       , field,
                            "--reference-image"             , target,
                            "--transform"                   , str(self.transform[0]),
                            "--interpolation"               , self.interpolation,
                            "--output"                      , resliced],
                 outputs = self.field_resliced.copy(),
                 record  = self._record("reslice")),
            Step(name    = "scale",
                 command = ["ImageMath", "3", scaled, "m", resliced, repr(float(self.scale))],
                 outputs = self.field_scaled.copy(),
                 record  = self._record("scale")),
            Step(name    = "smooth",
                 command = ["SmoothImage", "3", scaled, repr(float(self.sigma)), smoothed, "1"],  # 1: sigma in mm (default 0: in voxels)
                 outputs = self.field_smoothed.copy(),
                 record  = self._record("smooth")),
        ]

    def check_tools(self) -> None:
        """MissingToolError if a tool of TOOLS is not in the PATH. run() calls it first."""
        check_tools(self.TOOLS)

    def run(self) -> None:
        """Checks the tools, creates work_dir, then runs each step not done yet, in order.

        - a step done (same outputs, same command line, see Step) is skipped ('already done')
        - after a step that runs, every next step runs too: its input changed
        - each command line is printed first, then its output
        - a command that fails (exit code not 0) -> subprocess.CalledProcessError: the next steps are not run
        - a command that ends without writing all its outputs -> RuntimeError
        - the command line of a step is recorded only when it succeeded"""
        self.check_tools()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        for step, status in self._steps_with_status():
            if status == "done":
                print(f"B1map {step.name}: already done: {', '.join(step.outputs.name)}", flush=True)
                continue
            print(f"B1map {step.name}: {status}", flush=True)
            step.record.unlink(missing_ok=True)  # a step that fails must not look done next time
            _run(step.command)
            missing = [path for path, exists in zip(step.outputs, step.outputs.exists(), strict=True) if not exists]  # outputs: flat, 1 bool per path
            if missing:
                raise RuntimeError(f"B1map {step.name}: the command ended without writing {', '.join(map(str, missing))}")
            step.record.write_text(step.command_line + "\n")

    def __repr__(self) -> str:
        n_done = sum(status == "done" for step, status in self._steps_with_status())
        return f"B1mapPreprocessing({n_done}/4 steps done, result: {self.result[0]})"

    def structure(self) -> str:
        """The inputs and settings, then each step: done or to do, its command line, its outputs. print() shows it in the terminal."""
        lines = [
            "B1mapPreprocessing",
            f"mag          : {self.mag     [0]}",
            f"field        : {self.field   [0]}",
            f"target       : {self.target  [0]}",
            f"work_dir     : {self.work_dir[0]}",
            f"scale        : {self.scale}",
            f"sigma        : {self.sigma} mm",
            f"interpolation: {self.interpolation}",
        ]
        for number, (step, status) in enumerate(self._steps_with_status(), start=1):
            lines.append("")
            lines.append(f"[{number}] {step.name} : {status}")
            lines.append(f"    $ {shlex.join(step.command)}")
            lines.append(f"    -> {', '.join(step.outputs.name)}")
        return "\n".join(lines)

    def print(self) -> None:
        """Shows structure() in the terminal: the inputs, then each step."""
        print(self.structure())

    def _record(self, step_name: str) -> PathList:
        """Where the command line of a step is recorded: a hidden file in work_dir."""
        return self.work_dir / f".b1map_{step_name}.cmd"

    def _steps_with_status(self) -> list[tuple[Step, str]]:
        """Each step with what run() does with it: its own status, except after a step that runs:
        then it runs too, its input will change ('to redo: an earlier step runs')."""
        steps_with_status: list[tuple[Step, str]] = []
        earlier_step_runs = False
        for step in self.steps():
            status = step.status()
            if earlier_step_runs and status == "done":
                status = "to redo: an earlier step runs"
            if status != "done":
                earlier_step_runs = True
            steps_with_status.append((step, status))
        return steps_with_status


###############################################################################
# internals
###############################################################################

def _one_path(name: str, pathlist: PathList) -> Path:
    """The ONE path of `pathlist` (groups do not matter). ValueError for 0 or several paths."""
    paths = pathlist.flatten()
    if len(paths) != 1:
        raise ValueError(f"{name}: expected 1 file, got {len(paths)}:\n{pathlist.structure()}")
    path = paths[0]
    assert isinstance(path, Path)
    return path


def _run(command: list[str]) -> None:
    """Runs ONE command (no shell): prints the command line, then its output (stdout and stderr) as it comes.
    The output is printed by Python, so it is shown in the VS Code debug console or Jupyter too (like PathList.run).
    Unlike PathList.run, a failure is NOT ignored: exit code not 0 -> subprocess.CalledProcessError."""
    print(f"$ {shlex.join(command)}", flush=True)
    with subprocess.Popen(command,
                          stdout  = subprocess.PIPE,
                          stderr  = subprocess.STDOUT,   # errors with the normal output
                          text    = True,
                          errors  = "replace",           # bytes that are not text: shown as '?' instead of an error
                          bufsize = 1,                   # line by line
                          ) as process:
        assert process.stdout is not None  # for mypy: stdout=PIPE gives a stream
        for line in process.stdout:
            print(line, end="", flush=True)
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, command)
