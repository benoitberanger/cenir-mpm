"""CommandStep and PythonStep: their description (the [command] of the log), if they are done, and their execution."""
from pathlib import Path

import pytest

# the thing to test
from cenir.command  import RunResult
from cenir.path     import PathList
from cenir.workflow import CommandStep, PythonStep, python_step


# --- CommandStep ----------------------------------------------------------------------------------

class TestCommandStep:

    def test_description_is_quoted(self):
        """As typed in a terminal: an argument with special characters is quoted."""
        step = CommandStep(name="step", command="echo [a,b] 'hello world'", inputs=PathList(), outputs=PathList())
        assert step.description() == "echo '[a,b]' 'hello world'"

    def test_f_string_on_several_lines(self):
        """Written on several lines in the code: ONE command line."""
        image    = PathList("/data/dir1/in.nii")
        smoothed = PathList("/data/dir2/out.nii")
        step     = CommandStep(name    = "smooth",
                               command = f"""
                                   SmoothImage 3
                                       {image}
                                       8.0
                                       {smoothed}
                                       1
                                   """,
                               inputs  = image,
                               outputs = smoothed)
        assert step.description() == "SmoothImage 3 /data/dir1/in.nii 8.0 /data/dir2/out.nii 1"

    def test_program(self):
        """The first word of the command, even written on several lines."""
        step = CommandStep(name="smooth", command="""
                               SmoothImage 3
                                   /data/dir1/in.nii
                               """, inputs=PathList(), outputs=PathList())
        assert step.program == "SmoothImage"

    def test_keyword_arguments_only(self):
        with pytest.raises(TypeError):
            CommandStep("smooth", ["true"], PathList(), PathList())

    def test_execute(self, tmp_path, capsys):
        step = CommandStep(name="step", command=f"touch {tmp_path / 'out.txt'}", inputs=PathList(), outputs=PathList(tmp_path / "out.txt"))
        assert step.execute() == RunResult(exit_code=0, log="")
        assert (tmp_path / "out.txt").exists()
        assert capsys.readouterr().out == ""  # the command line is printed by the Workflow, not here

    def test_execute_prints_the_output(self, capsys):
        """The output of the command, without its command line ; it is in the log too."""
        result = make_echo_step("hello world").execute()
        assert capsys.readouterr().out == "hello world\n"
        assert result.log == "hello world\n"

    def test_execute_failure_gives_the_exit_code(self):
        """A failure does not raise here: check_result() decides."""
        step = CommandStep(name="step", command="bash -c 'echo oops; exit 2'", inputs=PathList(), outputs=PathList())
        assert step.execute() == RunResult(exit_code=2, log="oops\n")


# --- CommandStep: the files marked in the command, {files:in} {files:out} --------------------------

class TestMarkedFiles:

    def test_marks_give_the_inputs_and_outputs(self):
        image    = PathList("/data/dir1/in.nii")
        smoothed = PathList("/data/dir2/out.nii")
        step     = CommandStep(name="smooth", command=f"SmoothImage 3 {image:in} 8.0 {smoothed:out} 1")
        assert step.inputs  == PathList("/data/dir1/in.nii")
        assert step.outputs == PathList("/data/dir2/out.nii")

    def test_marks_are_not_in_the_command(self):
        image    = PathList("/data/dir1/in.nii")
        smoothed = PathList("/data/dir2/out.nii")
        step     = CommandStep(name="smooth", command=f"SmoothImage 3 {image:in} 8.0 {smoothed:out} 1")
        assert step.command == "SmoothImage 3 /data/dir1/in.nii 8.0 /data/dir2/out.nii 1"

    def test_inside_an_argument(self):
        """ANTs syntax: the files are between brackets, with commas."""
        target = PathList("/data/dir1/target.nii")
        mag    = PathList("/data/dir1/mag.nii")
        step   = CommandStep(name="register", command=f"antsRegistration --metric MI[{target:in},{mag:in},1,32]")
        assert step.command == "antsRegistration --metric MI[/data/dir1/target.nii,/data/dir1/mag.nii,1,32]"
        assert step.inputs  == PathList(["/data/dir1/target.nii", "/data/dir1/mag.nii"])

    def test_several_files_in_one_mark(self):
        masks = PathList(["/data/dir1/mask1.nii", "/data/dir1/mask2.nii"])
        step  = CommandStep(name="merge", command=f"merge {masks:in}")
        assert step.command == "merge /data/dir1/mask1.nii /data/dir1/mask2.nii"
        assert step.inputs  == PathList(["/data/dir1/mask1.nii", "/data/dir1/mask2.nii"])

    def test_path_with_a_space(self):
        """Quoted in the command, not in the inputs."""
        image = PathList("/data/my dir/in.nii")
        step  = CommandStep(name="show", command=f"ls {image:in}")
        assert step.command == "ls '/data/my dir/in.nii'"
        assert step.inputs  == PathList("/data/my dir/in.nii")

    def test_given_files_are_added_after_the_marked_ones(self):
        """For the files that are not in the command."""
        image     = PathList("/data/dir1/in.nii")
        smoothed  = PathList("/data/dir2/out.nii")
        step      = CommandStep(name    = "smooth",
                                command = f"smooth {image:in} {smoothed:out}",
                                inputs  = PathList("/data/dir1/in.json"),
                                outputs = PathList("/data/dir2/out.json"))
        assert step.inputs  == PathList(["/data/dir1/in.nii" , "/data/dir1/in.json" ])
        assert step.outputs == PathList(["/data/dir2/out.nii", "/data/dir2/out.json"])

    def test_same_file_twice_is_kept_once(self):
        image = PathList("/data/dir1/in.nii")
        step  = CommandStep(name="compare", command=f"compare {image:in} {image:in}", inputs=image)
        assert step.inputs == PathList("/data/dir1/in.nii")

    def test_file_without_mark_is_not_an_input_or_output(self):
        prefix = PathList("/data/dir2/out_")
        step   = CommandStep(name="register", command=f"register {prefix}")
        assert step.inputs  == PathList()
        assert step.outputs == PathList()


# --- is_done --------------------------------------------------------------------------------------

class TestIsDone:

    @pytest.mark.parametrize("grouped", [False, True], ids=["flat", "in a group"])
    def test_all_the_outputs_exist(self, tmp_path, grouped):
        """2 outputs: done when both exist."""
        files = [tmp_path / "out1.txt", tmp_path / "out2.txt"]
        step  = PythonStep(name="step", function=do_nothing, inputs=PathList(), outputs=PathList([files] if grouped else files))
        assert step.is_done() is False
        files[0].touch()
        assert step.is_done() is False
        files[1].touch()
        assert step.is_done() is True

    def test_always_run_is_never_done(self):
        """No outputs: without always_run, it would be done (all of nothing exists)."""
        step = PythonStep(name="check", function=do_nothing, inputs=PathList(), outputs=PathList(), always_run=True)
        assert step.is_done() is False


# --- status ---------------------------------------------------------------------------------------

class TestStatus:

    def test_to_do(self, tmp_path):
        step = PythonStep(name="step", function=do_nothing, inputs=PathList(), outputs=PathList(tmp_path / "out.txt"))
        assert step.status() == "to do"

    def test_done(self, tmp_path):
        (tmp_path / "out.txt").touch()
        step = PythonStep(name="step", function=do_nothing, inputs=PathList(), outputs=PathList(tmp_path / "out.txt"))
        assert step.status() == "done"

    def test_always(self):
        step = PythonStep(name="check", function=do_nothing, inputs=PathList(), outputs=PathList(), always_run=True)
        assert step.status() == "always"


# --- PythonStep -----------------------------------------------------------------------------------

class TestPythonStep:

    def test_description_is_the_call(self):
        """module.function(name=repr(value), ...): a PathList is written with its paths."""
        step = make_python_step(PathList("/data/dir1/out.txt"))
        assert step.description() == (f"{write_text.__module__}.write_text("
                                      "output=PathList(['/data/dir1/out.txt']), text='hello', repeat=2)")

    def test_no_kwargs(self):
        step = PythonStep(name="step", function=do_nothing, inputs=PathList(), outputs=PathList())
        assert step.description() == f"{do_nothing.__module__}.do_nothing()"

    def test_execute(self, tmp_path, capsys):
        """Calls the function: exit code 0, nothing printed -> empty log."""
        step = make_python_step(PathList(tmp_path / "out.txt"))
        assert step.execute() == RunResult(exit_code=0, log="")
        assert (tmp_path / "out.txt").read_text() == "hellohello"
        assert capsys.readouterr().out == ""  # the call is printed by the Workflow, not here

    def test_kwargs_in_are_the_inputs(self):
        step = PythonStep(name="step", function=write_text, kwargs_in={"image": PathList("/data/dir1/in.nii"), "mask": PathList("/data/dir1/mask.nii")})
        assert step.inputs  == PathList(["/data/dir1/in.nii", "/data/dir1/mask.nii"])
        assert step.outputs == PathList()

    def test_kwargs_out_are_the_outputs(self):
        step = PythonStep(name="step", function=write_text, kwargs_out={"output": PathList("/data/dir2/out.nii")})
        assert step.inputs  == PathList()
        assert step.outputs == PathList("/data/dir2/out.nii")

    def test_groups_are_removed_from_the_inputs(self):
        """One group per contrast: the inputs are all the files."""
        images = PathList([["/data/dir1/e1.nii", "/data/dir1/e2.nii"], ["/data/dir2/e1.nii"]])
        step   = PythonStep(name="step", function=write_text, kwargs_in={"images": images})
        assert step.inputs == PathList(["/data/dir1/e1.nii", "/data/dir1/e2.nii", "/data/dir2/e1.nii"])

    def test_given_files_are_added_after_the_kwargs(self):
        """For the files that are not an argument of the function."""
        step = PythonStep(name       = "step",
                          function   = write_text,
                          kwargs_in  = {"image" : PathList("/data/dir1/in.nii" )},
                          kwargs_out = {"output": PathList("/data/dir2/out.nii")},
                          inputs     = PathList("/data/dir1/in.json" ),
                          outputs    = PathList("/data/dir2/out.json"))
        assert step.inputs  == PathList(["/data/dir1/in.nii" , "/data/dir1/in.json" ])
        assert step.outputs == PathList(["/data/dir2/out.nii", "/data/dir2/out.json"])

    def test_the_function_gets_all_the_kwargs(self, tmp_path):
        """kwargs_in, kwargs_out and kwargs."""
        (tmp_path / "in.txt").write_text("hello")
        step = PythonStep(name       = "copy",
                          function   = copy_text,
                          kwargs_in  = {"source": PathList(tmp_path / "in.txt" )},
                          kwargs_out = {"output": PathList(tmp_path / "out.txt")},
                          kwargs     = {"repeat": 2})
        step.execute()
        assert (tmp_path / "out.txt").read_text() == "hellohello"

    def test_description_shows_all_the_kwargs(self):
        step = PythonStep(name       = "copy",
                          function   = copy_text,
                          kwargs_in  = {"source": PathList("/data/dir1/in.txt" )},
                          kwargs_out = {"output": PathList("/data/dir2/out.txt")},
                          kwargs     = {"repeat": 2})
        assert step.description() == (f"{copy_text.__module__}.copy_text("
                                      "source=PathList(['/data/dir1/in.txt']), output=PathList(['/data/dir2/out.txt']), repeat=2)")

    def test_same_argument_in_2_dicts_raises(self):
        with pytest.raises(ValueError, match="copy: arguments given several times in kwargs_in, kwargs_out, kwargs: source"):
            PythonStep(name      = "copy",
                       function  = copy_text,
                       kwargs_in = {"source": PathList("/data/dir1/in.txt")},
                       kwargs    = {"source": "/data/dir1/in.txt"})

    def test_execute_prints_are_shown_and_kept(self, capsys):
        """What the function prints is shown as it comes, AND is the log."""
        step   = PythonStep(name="step", function=say_hello, inputs=PathList(), outputs=PathList())
        result = step.execute()
        assert result == RunResult(exit_code=0, log="hello\nworld\n")
        assert capsys.readouterr().out == "hello\nworld\n"

    def test_execute_exception_is_raised(self):
        """A Python error is raised as usual: it is not a log."""
        step = PythonStep(name="step", function=fail, inputs=PathList(), outputs=PathList())
        with pytest.raises(ValueError, match="a Python error"):
            step.execute()


# --- python_step ----------------------------------------------------------------------------------

@python_step(inputs="source", outputs="output")
def step_repeat_text(source: PathList, output: PathList, repeat: int = 2) -> None:
    """Writes the text of source in output, several times."""
    Path(output).write_text(Path(source).read_text() * repeat)


class TestPythonStepDecorator:

    def test_step_has_the_inputs_and_outputs(self):
        step = step_repeat_text(step_name="repeat", source=PathList("/data/dir1/in.txt"), output=PathList("/data/dir2/out.txt"))
        assert step.name    == "repeat"
        assert step.inputs  == PathList("/data/dir1/in.txt")
        assert step.outputs == PathList("/data/dir2/out.txt")

    def test_name_without_its_keyword(self):
        step = step_repeat_text("repeat", source=PathList("/data/dir1/in.txt"), output=PathList("/data/dir2/out.txt"))
        assert step.name == "repeat"

    def test_step_description(self):
        """The call of the function, with its settings."""
        step = step_repeat_text(step_name="repeat", source=PathList("/data/dir1/in.txt"), output=PathList("/data/dir2/out.txt"), repeat=3)
        assert step.description() == (f"{step_repeat_text.__module__}.step_repeat_text("
                                      "source=PathList(['/data/dir1/in.txt']), output=PathList(['/data/dir2/out.txt']), repeat=3)")

    def test_step_does_not_run_the_function(self, tmp_path):
        (tmp_path / "in.txt").write_text("hello")
        step_repeat_text(step_name="repeat", source=PathList(tmp_path / "in.txt"), output=PathList(tmp_path / "out.txt"))
        assert not (tmp_path / "out.txt").exists()

    def test_execute_runs_the_function(self, tmp_path):
        """A setting that is not given keeps its default value: repeat=2."""
        (tmp_path / "in.txt").write_text("hello")
        step = step_repeat_text(step_name="repeat", source=PathList(tmp_path / "in.txt"), output=PathList(tmp_path / "out.txt"))
        step.execute()
        assert (tmp_path / "out.txt").read_text() == "hellohello"

    def test_function_itself(self, tmp_path):
        """.function: to run it directly, without a step."""
        (tmp_path / "in.txt").write_text("hello")
        step_repeat_text.function(source=PathList(tmp_path / "in.txt"), output=PathList(tmp_path / "out.txt"), repeat=3)
        assert (tmp_path / "out.txt").read_text() == "hellohellohello"

    def test_from_an_existing_function(self):
        """Without @: the function stays as it is, the steps are made with another name."""
        step_copy_text = python_step(copy_text, inputs="source", outputs="output")
        step           = step_copy_text(step_name="copy", source=PathList("/data/dir1/in.txt"), output=PathList("/data/dir2/out.txt"), repeat=1)
        assert step == PythonStep(name       = "copy",
                                  function   = copy_text,
                                  kwargs_in  = {"source": PathList("/data/dir1/in.txt" )},
                                  kwargs_out = {"output": PathList("/data/dir2/out.txt")},
                                  kwargs     = {"repeat": 1})

    def test_docstring_is_the_one_of_the_function(self):
        assert step_repeat_text.__doc__ == "Writes the text of source in output, several times."

    def test_missing_argument_raises(self):
        with pytest.raises(TypeError, match=r"repeat: step_repeat_text\(\): missing a required argument: 'output'"):
            step_repeat_text(step_name="repeat", source=PathList("/data/dir1/in.txt"))

    def test_unknown_argument_raises(self):
        with pytest.raises(TypeError, match=r"repeat: step_repeat_text\(\): got an unexpected keyword argument 'times'"):
            step_repeat_text(step_name="repeat", source=PathList("/data/dir1/in.txt"), output=PathList("/data/dir2/out.txt"), times=3)

    def test_several_names_in_a_list(self):
        def mask_image(image: PathList, mask: PathList, output: PathList, report: PathList) -> None: ...
        step_mask_image = python_step(mask_image, inputs=["image", "mask"], outputs=["output", "report"])
        step            = step_mask_image(step_name = "mask",
                                          image     = PathList("/data/dir1/in.nii"  ),
                                          mask      = PathList("/data/dir1/mask.nii"),
                                          output    = PathList("/data/dir2/out.nii" ),
                                          report    = PathList("/data/dir2/out.txt" ))
        assert step.inputs  == PathList(["/data/dir1/in.nii" , "/data/dir1/mask.nii"])
        assert step.outputs == PathList(["/data/dir2/out.nii", "/data/dir2/out.txt" ])

    def test_wrong_name_raises(self):
        def copy(source: PathList, output: PathList) -> None: ...
        with pytest.raises(TypeError, match=r"copy\(\) has no argument 'image', it has: source, output"):
            python_step(copy, inputs=["image"], outputs=["output"])

    def test_function_with_an_argument_called_step_name_raises(self):
        def write(output: PathList, step_name: str) -> None: ...
        with pytest.raises(TypeError, match=r"write\(\) has an argument 'step_name': rename it"):
            python_step(write, inputs=[], outputs=["output"])

    def test_forgotten_pathlist_raises(self):
        def copy(source: PathList, output: PathList) -> None: ...
        with pytest.raises(TypeError, match=r"copy\(\): 'output' is a PathList, add it to inputs or outputs"):
            python_step(copy, inputs=["source"], outputs=[])

    def test_forgotten_optional_pathlist_raises(self):
        def copy(source: PathList, output: PathList, mask: PathList | None = None) -> None: ...
        with pytest.raises(TypeError, match=r"copy\(\): 'mask' is a PathList, add it to inputs or outputs"):
            python_step(copy, inputs=["source"], outputs=["output"])


# --- helpers --------------------------------------------------------------------------------------


def make_echo_step(text: str) -> CommandStep:
    return CommandStep(name="echo", command=f"echo '{text}'", inputs=PathList(), outputs=PathList())


def make_python_step(output: PathList) -> PythonStep:
    return PythonStep(name     = "write",
                      function = write_text,
                      kwargs   = dict(output=output, text="hello", repeat=2),
                      inputs   = PathList(),
                      outputs  = output)


def write_text(output: PathList, text: str, repeat: int = 1) -> None:
    Path(output).write_text(text * repeat)


def copy_text(source: PathList, output: PathList, repeat: int) -> None:
    Path(output).write_text(Path(source).read_text() * repeat)


def do_nothing() -> None:
    pass


def say_hello() -> None:
    print("hello")
    print("world", flush=True)


def fail() -> None:
    raise ValueError("a Python error")
