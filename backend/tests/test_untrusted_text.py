"""Code that runs on text the app does not control (the text of an uploaded PDF) must stay fast on input built to slow
it down.

The bound is far above what the code needs and far below what it took before the fix.
"""
import time

import pytest

from app.pdftext import _PAGE_NUMBER, join_lines

LIMIT_S = 2.0


def fast(fn):
    """Run `fn`, fail if it took longer than LIMIT_S, and return what it returned."""
    start = time.perf_counter()
    result = fn()
    took = time.perf_counter() - start
    assert took < LIMIT_S, f"took {took:.1f}s"
    return result


def test_joining_the_lines_of_a_very_long_block():
    """Each line used to search the whole text joined so far for a hyphen at its end, and the text was rebuilt each
    time: seconds for a block of 2,000 lines, and four times that for twice as many."""
    lines = [f"line {i} of ordinary words that ends in a hy-" if i % 7 == 0 else f"line {i} of ordinary words"
             for i in range(60_000)]
    text = fast(lambda: join_lines(lines))
    assert text.startswith("line 0 of ordinary words that ends in a hyline 1 of")   # the hyphens were still repaired
    assert text.endswith("line 59999 of ordinary words") and text.count("hy-") == 0


@pytest.mark.parametrize("lines, joined", [
    (["retrie-", "val works"], "retrieval works"), (["BM-", "25"], "BM-25"), (["a -", "b"], "a - b"),
    (["x_-", "y"], "x_y"), (["-", "a"], "- a"), (["end.", "Next"], "end. Next"), (["co-", "Op"], "co-Op"),
    (["well-", "-known"], "well- -known"), (["é-", "té"], "été"),
    (["  spaced   out  ", "", "  ", "words"], "spaced out words"), ([], ""), (["", " "], ""),
    (["multi-", "", "line"], "multiline"), (["a-", "b-", "c"], "abc"), (["A-", "1-", "b"], "A-1b"),
])
def test_hyphens_at_line_ends_are_repaired_as_before(lines, joined):
    assert join_lines(lines) == joined


def test_page_numbers_in_lines_padded_with_spaces():
    assert fast(lambda: _PAGE_NUMBER.match("12" + " " * 200_000 + "x")) is None
    assert fast(lambda: _PAGE_NUMBER.match("page" + " " * 200_000 + "12 of" + " " * 200_000 + "40"))
