"""SearchWarning: the warning of PathList.gdir() / gfile(), and OnUnexpected: what to do instead of warning."""

from __future__ import annotations

from typing import Literal, TypeAlias

__all__ = ["SearchWarning", "OnUnexpected"]  # public API


# gdir() / gfile(): what to do when a search does not find the expected number of matches. Any case: "Error" works too.
OnUnexpected: TypeAlias = Literal["warn", "error", "ignore"]


class SearchWarning(UserWarning):
    """Warning from gdir() / gfile(): a search did not find the expected number of matches.

    When:
      - no match in a searched dir                  (default: at least 1 expected)
      - not exactly `n` matches in a searched dir   (with n=...)
      A searched dir without any match is fine with missing_ok=True: no warning.
      A searched dir that does NOT EXIST is an error (FileNotFoundError), not a warning.

    What you get:
      ONE warning per pattern, listing the dirs concerned, pointing to the line that called gdir() / gfile().
      The paths found are returned anyway: the script goes on.

        '^mni$' : not the expected number of directories (at least 1) in 2 of 11 searched dirs:
            0 found in /data/sub1/S04_BOLD_run1_AP
            0 found in /data/sub1/S05_BOLD_run1_PA

    Choose, for ONE search:   on_unexpected="warn" (default) | "error" | "ignore"   (any case)
        sub1.gdir("T1w", on_unexpected="error")     # the script stops, nothing is returned
        sub1.gdir("T1w", on_unexpected="ignore")    # no warning, the paths found are returned

    Choose, for the whole script:
        warnings.simplefilter("error",  SearchWarning)
        warnings.simplefilter("ignore", SearchWarning)
    """
