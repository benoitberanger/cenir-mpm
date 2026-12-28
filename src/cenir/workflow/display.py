"""What a Workflow shows in the terminal: the titles, and the messages of each step. Used by workflow.py, not part of the API.

    ━━━ b1map (B1mapPreprocessing) ━━━━━━━━━━━━━━        <- print_title()
    [1/4] 14:15:00 register  running                     <- StepMessages
          -> b1map_1_mag_registered.nii
    [1/4] 14:15:45 register  succeeded     45 s

To change how it looks (a color, a width, a symbol): only here.
"""

from __future__ import annotations

import time
from datetime import datetime

from cenir.log  import colored
from cenir.path import PathList

WORKFLOW_INDENT = "    "  # before each line of a plugged workflow: it is shown inside the one that uses it
OUTPUT_PREFIX   = "  │ "  # before each line that a step prints


class StepMessages:
    """The messages of ONE step in the terminal, in this order: already_done() ; or running(), then ended() or failed()."""

    def __init__(self, position: str, name: str) -> None:
        """The start of each message, e.g. "[ 1/11]" and "register  " (with spaces at the end: the messages of all steps are aligned)."""
        self.position  : str   = position
        self.name      : str   = name
        self.start_time: float = time.monotonic()  # of the step: set again by running()

    def already_done(self) -> None:
        self._print_status("already done", "grey")

    def running(self, outputs: PathList) -> None:
        """The step starts now. outputs: the files that it writes."""
        self.start_time = time.monotonic()
        self._print_status("running", "yellow")
        if outputs.paths():
            self._print_below(f"-> {file_names(outputs)}")

    def ended(self, status: str) -> None:
        """status: "succeeded", or e.g. "ended with exit code 2"."""
        color = "green" if status == "succeeded" else "yellow"
        self._print_status(status, color, self._duration())

    def failed(self, advice: list[str]) -> None:
        """advice: what the user can do, one line each."""
        self._print_status("FAILED", "red", self._duration())
        for line in advice:
            self._print_below(line)

    def _print_status(self, status: str, color: str, duration: str = "") -> None:
        """[ 1/11] 14:15:00 register  succeeded     45 s"""
        colored_name   = colored(self.name      , "bold")
        colored_status = colored(f"{status:<12}", color )
        print(f"{self.position} {datetime.now():%H:%M:%S} {colored_name}  {colored_status}  {duration}".rstrip(), flush=True)

    def _print_below(self, text: str) -> None:
        """A line that starts below the time."""
        indent = " " * (len(self.position) + 1)
        print(f"{indent}{text}", flush=True)

    def _duration(self) -> str:
        return format_duration(time.monotonic() - self.start_time)


def title(text: str) -> str:
    """━━━ text ━━━━━━━━━━ (70 characters, more if the text is longer)"""
    return f"━━━ {text} ".ljust(70, "━")


def print_title(text: str, color: str = "bold") -> None:
    print(colored(title(text), color), flush=True)


def file_names(pathlist: PathList) -> str:
    """The file names, groups removed, e.g. 'b1map_3_field_scaled.nii, b1map_4_field_smoothed.nii' ; '' for none."""
    return ", ".join(path.name for path in pathlist.paths())


def format_duration(seconds: float) -> str:
    """e.g. '45 s', '3 min 05 s', '1 h 02 min 05 s'."""
    minutes, seconds = divmod(round(seconds), 60)
    hours  , minutes = divmod(minutes       , 60)
    if hours  : return f"{hours} h {minutes:02} min {seconds:02} s"
    if minutes: return f"{minutes} min {seconds:02} s"
    return f"{seconds} s"
