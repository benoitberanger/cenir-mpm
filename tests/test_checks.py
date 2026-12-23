"""checks: a wrong value raises a ValueError, with the name of the variable."""
import importlib

import pytest

# the thing to test
from cenir.checks import (check_between, check_choice, check_int_or_none, check_not_negative, check_positive, check_single_pathlist,
                            check_type)
from cenir.path   import PathList


# --- the checks -----------------------------------------------------------------------------------

class TestCheckPositive:

    def test_accepted_value_is_given_back(self):
        assert check_positive(8.0) == 8.0

    @pytest.mark.parametrize("fwhm", [0, -8.0])
    def test_wrong_value_raises(self, fwhm):
        with pytest.raises(ValueError, match=f"^fwhm must be > 0, got {fwhm}$"):
            check_positive(fwhm)


class TestCheckNotNegative:

    @pytest.mark.parametrize("border", [0, 2.0])
    def test_accepted_value_is_given_back(self, border):
        assert check_not_negative(border) == border

    def test_wrong_value_raises(self):
        border = -1
        with pytest.raises(ValueError, match="^border must be >= 0, got -1$"):
            check_not_negative(border)


class TestCheckBetween:

    @pytest.mark.parametrize("percent", [0, 50, 100])
    def test_accepted_value_is_given_back(self, percent):
        assert check_between(percent, 0, 100) == percent

    @pytest.mark.parametrize("percent", [-1, 101])
    def test_wrong_value_raises(self, percent):
        with pytest.raises(ValueError, match=f"^percent must be between 0 and 100, got {percent}$"):
            check_between(percent, 0, 100)


class TestCheckChoice:

    def test_accepted_value_is_given_back(self):
        assert check_choice("linear", ["linear", "nearest"]) == "linear"

    def test_wrong_value_raises(self):
        mode = "cubic"
        with pytest.raises(ValueError, match=r"^mode must be one of \['linear', 'nearest'\], got 'cubic'$"):
            check_choice(mode, ["linear", "nearest"])


class TestCheckIntOrNone:

    @pytest.mark.parametrize("max_items", [None, 0, 3])
    def test_accepted_value_is_given_back(self, max_items):
        assert check_int_or_none(max_items) == max_items

    @pytest.mark.parametrize(("max_items", "type_name"), [
        ("2" , "str"  ),
        (2.0 , "float"),
        (True, "bool" ),
    ])
    def test_wrong_type_raises(self, max_items, type_name):
        with pytest.raises(TypeError, match=f"^max_items must be an int or None, not {type_name}$"):
            check_int_or_none(max_items)

    def test_negative_raises(self):
        max_items = -1
        with pytest.raises(ValueError, match="^max_items must be >= 0, got -1$"):
            check_int_or_none(max_items)


class TestCheckType:

    def test_accepted_value_is_given_back(self):
        assert check_type("linear", str) == "linear"

    def test_wrong_type_raises(self):
        missing_ok = 1
        with pytest.raises(TypeError, match="^missing_ok must be a bool, not int$"):
            check_type(missing_ok, bool)


class TestCheckSinglePathlist:
    """A PathList of exactly 1 path, or a ValueError that shows what was found."""

    def test_one_path(self):
        single = check_single_pathlist(PathList("/data/dir1/mag.nii"))
        assert isinstance(single, PathList)
        assert single == ["/data/dir1/mag.nii"]

    def test_one_path_in_a_group(self):
        """The groups do not matter: the result has no group."""
        assert check_single_pathlist(PathList([["/data/dir1/mag.nii"]])) == ["/data/dir1/mag.nii"]

    def test_no_path_raises(self):
        target = PathList()
        with pytest.raises(ValueError, match=r"^target: expected 1 path, got 0 \(nothing found\?\):\nPathList: empty$"):
            check_single_pathlist(target)

    def test_2_paths_raises(self):
        """The message lists the paths found."""
        target = PathList(["/data/dir1/mag.nii", "/data/dir2/mag.nii"])
        with pytest.raises(ValueError, match=r"^target: expected 1 path, got 2 \(search too broad\?\):") as error:
            check_single_pathlist(target)
        assert "dir1" in str(error.value)
        assert "dir2" in str(error.value)


# --- the name of the variable, in the message -----------------------------------------------------

class TestName:

    def test_attribute(self):
        class Settings:
            sigma = -1
        settings = Settings()
        with pytest.raises(ValueError, match="^settings.sigma must be > 0"):
            check_positive(settings.sigma)

    def test_several_checks_on_one_line(self):
        fwhm  = 8.0
        sigma = -1

        def check_both():
            check_positive(fwhm); check_positive(sigma)  # noqa: E702

        with pytest.raises(ValueError, match="^sigma must be > 0"):
            check_both()

    def test_call_on_several_lines(self):
        percent = 120
        with pytest.raises(ValueError, match="^percent must be between"):
            check_between(
                percent,
                0,
                100,
            )

    def test_no_source_code(self):
        """As typed in the `python` terminal: the name is not known."""
        with pytest.raises(ValueError, match="^value must be > 0, got -1$"):
            exec("fwhm = -1; check_positive(fwhm)")

    def test_file_changed_since_the_start(self, tmp_path, monkeypatch):
        """The script is being edited while it runs: the name is not known, but the error is still the right one."""
        script = tmp_path / "edited_script.py"
        script.write_text("from cenir.checks import check_positive\n"
                          "def run(fwhm):\n"
                          "    check_positive(fwhm)\n")
        monkeypatch.syspath_prepend(tmp_path)
        edited_script = importlib.import_module("edited_script")
        script.write_text("def run(fwhm:  # not finished\n")
        with pytest.raises(ValueError, match="^value must be > 0, got -8.0$"):
            edited_script.run(-8.0)
