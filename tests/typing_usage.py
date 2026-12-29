"""What the IDE / type checker sees on typical PathList usage.

This file is NEVER run: it is only checked by mypy, from tests/test_typing.py.
(pytest never collects it: see collect_ignore in tests/conftest.py.)

    assert_type(x, T)        mypy fails if `x` is not of type T
    # type: ignore[code]     mypy fails if this line does NOT give this error (strict mode warns on unused ignores)
"""
import os
import re
from pathlib import Path
from typing import Any, assert_type

from cenir.mpm      import B1mapContainer, B1mapPreprocessing, JSPqMTContrast, MagPhaseContainer, MultiContrastContainer
from cenir.checks   import check_single_pathlist
from cenir.command  import RunResult, run_command
from cenir.log      import log_to
from cenir.workflow import CommandStep, PythonStep, Step, Workflow, check_tools, python_step
from cenir.path     import Item, PathList

session  = PathList("/data/session")
mpm_dir  = session.gdir(r"_MPM_PDw$")
mpm_file = mpm_dir.gfile(r"\.nii(\.gz)?$")


# --- Methods giving paths -> PathList ---------------------------------------------------------------
assert_type(mpm_dir                       , PathList)
assert_type(mpm_file                      , PathList)
assert_type(mpm_file.with_suffix(".json") , PathList)
assert_type(mpm_file.with_stem("T2w")     , PathList)
assert_type(mpm_file.add_prefix("old_")   , PathList)
assert_type(mpm_file.add_to_stem("_old")  , PathList)
assert_type(mpm_file.parent               , PathList)
assert_type(mpm_file.parents              , PathList)
assert_type(mpm_dir.glob("*.nii")         , PathList)
assert_type(mpm_dir / "anat"              , PathList)
assert_type("/data" / PathList("sub1")    , PathList)
assert_type(Path("/data") / PathList("sub1"), Path)  # 1 name: Python gives a Path, not a PathList
assert_type(mpm_file.flatten()            , PathList)
assert_type(mpm_file.paths()              , list[Path])
assert_type(check_single_pathlist(mpm_file), PathList)
assert_type(mpm_file.common_dir()         , Path | None)
assert_type(mpm_file[0:2]                 , PathList)

# --- Search: several levels, OR list, expected number -----------------------------------------------
assert_type(session.gdir("BOLD", "derivatives")         , PathList)
assert_type(session.gdir(["_AP$", re.compile("_PA$")])  , PathList)
assert_type(session.gfile("T1w", r"\.nii$", n=1)        , PathList)
assert_type(session.gdir("T1w", "mni", missing_ok=True) , PathList)
assert_type(session.gdir("T1w", on_unexpected="error")  , PathList)
assert_type(session.gdir()                              , PathList)  # no pattern: every name
assert_type(session.gfile()                             , PathList)

# --- Methods giving values -> list ------------------------------------------------------------------
assert_type(mpm_file.exists()      , list[bool])
assert_type(mpm_file.is_file()     , list[bool])
assert_type(mpm_file.match("*.nii"), list[bool])
assert_type(mpm_file.name          , list[str])
assert_type(mpm_file.stem          , list[str])
assert_type(mpm_file.suffix        , list[str])
assert_type(mpm_file.suffixes      , list[list[str]])
assert_type(mpm_file.parts         , list[tuple[str, ...]])
assert_type(mpm_file.read_text()   , list[str])
assert_type(mpm_file.stat()        , list[os.stat_result])
assert_type(mpm_file.count         , int)
assert_type(len(mpm_file)          , int)

# --- Actions -> None --------------------------------------------------------------------------------
assert_type(mpm_dir.mkdir(parents=True, exist_ok=True), None)
assert_type(mpm_dir.touch()                           , None)
assert_type(mpm_dir.sort()                            , None)
assert_type(mpm_file.run("gzip -k")                   , None)
assert_type(mpm_file.run(["cp", "{}", "{}.bak"])      , None)
assert_type(mpm_file.run("gzip -k", each=True)        , None)

# --- An item is a Path, or a group (PathList) -------------------------------------------------------
assert_type(mpm_dir[0], Item)
assert_type(mpm_dir[0], Path | PathList)

# --- Arguments: ONE value, or one value per item ----------------------------------------------------
mpm_file.with_suffix(".json")                      # one value for all paths
mpm_file.with_suffix([".json", ".txt"])            # one value per item
mpm_file.with_stem([["a1", "a2"], ["b1"]])         # one value per path, in groups
mpm_dir.mkdir(exist_ok=[True, False])              # keyword argument, one value per item
mpm_file.symlink_to(PathList(["/a", "/b"]))        # one target per path

# --- Errors the IDE must show -----------------------------------------------------------------------
mpm_dir.with_sufix(".json")           # type: ignore[attr-defined]  # typo
mpm_dir.with_suffix(3)                # type: ignore[arg-type]      # not a str
mpm_dir.mkdir(parents="yes")          # type: ignore[arg-type]      # not a bool (a str is ONE value, not a list of bool)
mpm_dir.mkdir(mode="777")             # type: ignore[arg-type]      # not an int
mpm_dir.glob()                        # type: ignore[call-arg]      # missing pattern
mpm_dir.exists(True)                  # type: ignore[call-arg]      # exists() takes no argument
session.gdir("T1w", n="2")            # type: ignore[arg-type]      # n is an int
session.gdir(3)                       # type: ignore[arg-type]      # a pattern is a str or re.Pattern
session.gdir("T1w", missing_ok="yes") # type: ignore[arg-type]      # missing_ok is a bool
session.gdir("T1w", on_unexpected="raise")  # type: ignore[arg-type]  # only "warn", "error", "ignore"
session.gdir("T1w", on_unexpected="Error")  # type: ignore[arg-type]  # runs (any case), but the type is lowercase only


# --- cenir.mpm: MultiContrastContainer, MagPhaseContainer and B1mapContainer ------------------------
files  = MultiContrastContainer(JSPqMTContrast)
images: MultiContrastContainer[list[Any]] = MultiContrastContainer(JSPqMTContrast, empty=list)  # `list` alone does not say list of what
assert_type(files                                   , MultiContrastContainer[PathList])
assert_type(files[JSPqMTContrast.mt0]               , MagPhaseContainer[PathList])
assert_type(files["mt0"].m                          , PathList)
assert_type(files["mt0"].mag                        , PathList)
assert_type(files["mt0"].phase                      , PathList)
assert_type(files.count                             , int)
assert_type(files.m                                 , PathList)
assert_type(files.p                                 , PathList)
assert_type(images["mt0"].m                         , list[Any])
assert_type(MagPhaseContainer.from_pathlist(mpm_file), MagPhaseContainer[PathList])
assert_type(MagPhaseContainer(m=[1, 2], p=[3, 4])   , MagPhaseContainer[list[int]])
assert_type(files.structure()                       , str)
assert_type(files.print()                           , None)
assert_type(files["mt0"].structure()                , str)
assert_type(files["mt0"].print()                    , None)
b1map = B1mapContainer(mag=mpm_file, field=mpm_file)
assert_type(b1map                                   , B1mapContainer)
assert_type(b1map.mag                               , PathList)
assert_type(b1map.field                             , PathList)
assert_type(b1map.scale                             , float)
assert_type(b1map.infer_scale()                     , float)
B1mapContainer(mag=mpm_file, field=mpm_file, scale=1/1000)  # instead of the JSON sidecar
assert_type(B1mapContainer.from_pathlist(mpm_file)  , B1mapContainer)

files["mt0"] = MagPhaseContainer(m=[1], p=[2])      # type: ignore[arg-type]       # holds PathList, not list[int]
MagPhaseContainer(m=1, p=2)                         # type: ignore[type-var]       # an int has no len()
MultiContrastContainer(["mt0", "mtw"])              # type: ignore[call-overload]  # a StrEnum class, not a list
files["mt0"].print(max_items=2)                     # type: ignore[call-arg]       # no max_items: a few echoes only
B1mapContainer(mpm_file)                            # type: ignore[call-arg]       # field is missing


# --- cenir.mpm: B1mapPreprocessing ------------------------------------------------------------------
b1prep = B1mapPreprocessing(b1map=b1map, target=mpm_file[0:1], workdir="/data/work")
B1mapPreprocessing(b1map=b1map, target=mpm_file[0:1], workdir=session / "work", fwhm=6)  # workdir: a PathList too
B1mapPreprocessing(b1map=b1map, target=mpm_file[0:1], workdir="/data/work", name="b1map_anat")  # instead of NAME
assert_type(b1prep.result                           , PathList)
assert_type(b1prep.name                             , str)
assert_type(b1prep.transform                        , PathList)
assert_type(b1prep.steps()                          , list[Step])
assert_type(b1prep.run()                            , None)
assert_type(check_tools({"FSL": ["fslmaths"]})      , None)

B1mapPreprocessing(b1map=b1map, target=mpm_file[0:1])                                  # type: ignore[call-arg]  # workdir is missing
B1mapPreprocessing(b1map=mpm_file, target=mpm_file, workdir="/data/work")             # type: ignore[arg-type]  # a B1mapContainer, not a PathList
check_tools(["fslmaths"])                                                              # type: ignore[arg-type]  # {package: [command, ...]}
check_tools({"FSL": "fslmaths"})                                                       # type: ignore[dict-item] # a list, even for 1 command
assert_type(b1prep.steps()[0].is_done()             , bool)
b1prep.run(n_jobs=4)                                                                   # type: ignore[call-arg]  # no parallel run: one workflow per Slurm job


# --- cenir.workflow: a workflow of its own ----------------------------------------------------------
def write_mean(images: PathList, output: PathList) -> None: ...

class MaskStep(CommandStep):
    def check_result(self, result: RunResult) -> None:
        if "ERROR" in result.log:
            raise RuntimeError(f"{self.name}: ERROR in its log")

class MeanWorkflow(Workflow):
    NAME  = "mean"
    TOOLS = {"FSL": ["fslmaths"]}

    @property
    def result(self) -> PathList:
        return PathList("mean.nii")

    def steps(self) -> list[Step]:
        return [MaskStep   (name="mask", command="fslmaths in.nii -bin mask.nii", inputs=PathList("in.nii"), outputs=PathList("mask.nii")),
                PythonStep (name="mean", function=write_mean, kwargs=dict(images=mpm_file, output=PathList("mean.nii")),
                            inputs=mpm_file, outputs=PathList("mean.nii"))]

class PluggedWorkflow(Workflow):
    NAME = "plugged"

    @property
    def result(self) -> PathList:
        return PathList("mask.nii")

    def steps(self) -> list[Step | Workflow]:  # a Workflow, like a step
        return [b1prep, MaskStep(name="mask", command="fslmaths in.nii -bin mask.nii", inputs=PathList("in.nii"), outputs=PathList("mask.nii"))]

assert_type(PluggedWorkflow("/data/work").all_steps(), list[Step])
check = PythonStep(name="check", function=write_mean, kwargs=dict(images=mpm_file, output=PathList()), inputs=mpm_file, outputs=PathList(),
                   always_run=True)
assert_type(check.always_run, bool)
assert_type(check.status()  , str)
assert_type(MaskStep(name="mask", command="fslmaths in.nii -bin mask.nii", inputs=PathList("in.nii"), outputs=PathList("mask.nii")).program, str)

assert_type(MaskStep(name="mask", command=f"fslmaths {mpm_file:in} -bin {mpm_file:out}").outputs, PathList)  # marked files: no inputs, no outputs

assert_type(PythonStep(name="mean", function=write_mean, kwargs_in={"images": mpm_file}, kwargs_out={"output": mpm_file}).outputs, PathList)

@python_step(inputs="images", outputs=["output"])  # one name, or a list
def step_write_sum(images: PathList, output: PathList, scale: float = 1.0) -> None:
    pass
assert_type(step_write_sum(step_name="sum", images=mpm_file, output=mpm_file, scale=2.0), PythonStep)
assert_type(step_write_sum.function(images=mpm_file, output=mpm_file)                   , None)
step_write_sum(step_name="sum", image=mpm_file, output=mpm_file)                       # type: ignore[call-arg]  # images, not image
step_write_sum(step_name="sum", images=mpm_file)                                       # type: ignore[call-arg]  # output is missing
step_write_sum(step_name="sum", images=mpm_file, output=mpm_file, scale="2")           # type: ignore[arg-type]  # a number, not a str

step_write_mean = python_step(write_mean, inputs="images", outputs="output")           # from an existing function
assert_type(step_write_mean(step_name="mean", images=mpm_file, output=mpm_file), PythonStep)
step_write_mean(step_name="mean", image=mpm_file, output=mpm_file)                     # type: ignore[call-arg]  # images, not image

class OwnRunWorkflow(MeanWorkflow):
    def run(self, log_file: str | os.PathLike[str] | None = None, redo_next_steps: bool = False) -> None:  # type: ignore[misc]  # run() is final
        pass

mean = MeanWorkflow("/data/work")
assert_type(mean.workdir                            , PathList)
assert_type(mean.structure()                        , str)
assert_type(mean.steps()[0].execute()               , RunResult)
assert_type(run_command(["ls"])                     , RunResult)
assert_type(run_command(["ls"]).exit_code           , int)
assert_type(run_command(["ls"]).log                 , str)
assert_type(run_command("ls -l")                    , RunResult)
assert_type(run_command("ls", log_file="/work/a.log") , RunResult)
assert_type(mean.run(log_file="/work/a.log")        , None)
assert_type(mean.run(log_file=session / "a.log")    , None)  # a PathList too
with log_to("/work/a.log"):
    pass
run_command("ls", log_file=3)                                                          # type: ignore[arg-type]  # a path, not an int
assert_type(run_command(f"ls {Path('/data')}")      , RunResult)
CommandStep("mask")                                                                    # type: ignore[call-arg]  # keyword arguments only
Workflow("/data/work")                                                                 # type: ignore[abstract]  # steps() and result are missing
