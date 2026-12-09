import pymupdf
import pytest

from app.pdftext import extract, join_lines, reading_order, title_of

from .conftest import (
    LIGATURE_TEXT,
    TWO_COLUMN_LEFT,
    TWO_COLUMN_RIGHT,
    TWO_COLUMN_TITLE,
    make_ligature_pdf,
    make_pdf,
    make_two_column_pdf,
)


def _one_line_pdf(rotation: int, cropbox: pymupdf.Rect | None = None) -> bytes:
    """A 612 x 792 page with one line of text that starts at (72, 100) in the unrotated page."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 100), "Rotated pages keep their highlights", fontsize=12)
    if cropbox:
        page.set_cropbox(cropbox)
    page.set_rotation(rotation)
    data = doc.tobytes()
    doc.close()
    return data


def _displayed(bbox, rotation: int, w: float = 612, h: float = 792) -> tuple[float, float, float, float]:
    """Where a box in an unrotated w x h page is shown once /Rotate turns the page clockwise."""
    x0, y0, x1, y1 = bbox
    return {0: (x0, y0, x1, y1), 90: (h - y1, x0, h - y0, x1),
            180: (w - x1, h - y1, w - x0, h - y0), 270: (y0, w - x1, y1, w - x0)}[rotation]


def test_page_sizes(sample_pdf):
    _, sizes = extract(sample_pdf)
    assert [(s.width, s.height) for s in sizes] == [(612, 792), (612, 792)]


def test_blocks_are_on_real_pages_and_footer_is_dropped(sample_pdf):
    blocks, _ = extract(sample_pdf)
    assert {b.page for b in blocks} == {1, 2}
    assert all(b.text not in {"1", "2"} for b in blocks)
    assert any("Calvin cycle" in b.text for b in blocks)


def test_line_boxes_lie_inside_their_page(sample_pdf):
    blocks, sizes = extract(sample_pdf)
    for b in blocks:
        for ln in b.lines:
            x0, y0, x1, y1 = ln.bbox
            size = sizes[ln.page - 1]
            assert 0 <= x0 < x1 <= size.width
            assert 0 <= y0 < y1 <= size.height


# The text's start point (72, 100) shows at `start` in the displayed page; a turned line runs down, left or up from it.
@pytest.mark.parametrize("rotation, size, start", [
    (0, (612, 792), (72, 100)),
    (90, (792, 612), (692, 72)),
    (180, (612, 792), (540, 692)),
    (270, (792, 612), (100, 540)),
])
def test_line_box_is_where_a_rotated_page_shows_the_text(rotation, size, start):
    blocks, sizes = extract(_one_line_pdf(rotation))
    assert (sizes[0].width, sizes[0].height) == size
    [line] = blocks[0].lines
    x0, y0, x1, y1 = line.bbox
    assert x0 - 0.5 <= start[0] <= x1 + 0.5 and y0 - 0.5 <= start[1] <= y1 + 0.5
    assert (x1 - x0 > y1 - y0) == (rotation in (0, 180))  # a line is long along the direction it is read
    assert 0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_every_line_box_turns_with_the_page(rotation):
    upright, _ = extract(make_pdf())
    turned, _ = extract(make_pdf(rotation=rotation))
    pairs = [(a, b) for p, q in zip(upright, turned, strict=True) for a, b in zip(p.lines, q.lines, strict=True)]
    assert pairs and all(a.text == b.text for a, b in pairs)
    for a, b in pairs:
        assert b.bbox == pytest.approx(_displayed(a.bbox, rotation), abs=0.11)


def test_line_boxes_are_relative_to_the_cropbox_of_a_rotated_page():
    # cropped to x 50..562 and y 30..742 (top-left origin): the start point is (22, 70) in the 512 x 712 crop
    blocks, sizes = extract(_one_line_pdf(90, cropbox=pymupdf.Rect(50, 30, 562, 742)))
    assert (sizes[0].width, sizes[0].height) == (712, 512)
    x0, y0, x1, _ = blocks[0].lines[0].bbox
    assert x0 <= 712 - 70 <= x1 and y0 == pytest.approx(22, abs=0.5)


def test_join_lines_repairs_hyphenated_words_only():
    assert join_lines(["retrie-", "val works"]) == "retrieval works"
    assert join_lines(["BM-", "25"]) == "BM-25"


def test_title_of_uses_metadata_or_fallback():
    assert title_of(make_pdf(title="Attention Is All You Need"), "fallback") == "Attention Is All You Need"
    for bad in ("", "untitled", "paper.pdf"):
        assert title_of(make_pdf(title=bad), "fallback") == "fallback"


def test_extract_accepts_a_path(tmp_path, sample_pdf):
    path = tmp_path / "a.pdf"
    path.write_bytes(sample_pdf)
    blocks, sizes = extract(str(path))
    assert blocks and len(sizes) == 2


def test_password_protected_pdf_is_rejected():
    import pymupdf
    import pytest

    from app.pdftext import PasswordProtected

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "secret text", fontsize=11)
    data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    doc.close()
    with pytest.raises(PasswordProtected, match="password-protected"):
        extract(data)


# --- reading order ------------------------------------------------------------------------------------------------

# upright; the page turned with its text; a landscape page, whose text runs up the unrotated page
@pytest.mark.parametrize("rotation, sideways", [(0, False), (90, False), (90, True)])
def test_two_column_page_reads_each_column_to_its_end(rotation, sideways):
    blocks, _ = extract(make_two_column_pdf(rotation, sideways))
    # joined, because PyMuPDF makes a block of every line of text that runs up the page
    assert " ".join(b.text for b in blocks) == " ".join([TWO_COLUMN_TITLE, *TWO_COLUMN_LEFT, *TWO_COLUMN_RIGHT])
    if not sideways:
        assert len(blocks) == 7


def test_landscape_page_boxes_are_upright_lines_in_the_displayed_page():
    blocks, sizes = extract(make_two_column_pdf(90, sideways=True))
    assert (sizes[0].width, sizes[0].height) == (792, 612)
    lines = [ln for b in blocks for ln in b.lines if len(ln.text) > 20]
    assert len(lines) > 10
    for x0, y0, x1, y1 in (ln.bbox for ln in lines):
        assert x1 - x0 > y1 - y0 and 0 <= x0 < x1 <= 792 and 0 <= y0 < y1 <= 612


def test_reading_order_of_one_column_is_top_to_bottom():
    boxes = [(72, 300, 540, 380), (72, 100, 540, 180), (72, 200, 300, 280)]
    assert reading_order(boxes) == [1, 2, 0]


def test_reading_order_takes_columns_between_the_blocks_that_span_them():
    boxes = [
        (72, 72, 540, 100),                              # 0 title
        (72, 120, 290, 200), (322, 120, 540, 200),       # 1 left, 2 right
        (72, 210, 290, 300), (322, 210, 540, 300),       # 3 left, 4 right: the gap above lines up across columns
        (72, 320, 540, 350),                             # 5 a caption across both columns
        (72, 370, 290, 700), (322, 370, 540, 500),       # 6 left, 7 right
    ]
    assert reading_order(boxes) == [0, 1, 3, 2, 4, 5, 6, 7]


def test_reading_order_finishes_a_column_that_runs_beside_a_shorter_one():
    boxes = [(322, 100, 540, 400), (72, 100, 290, 180), (72, 200, 290, 280), (72, 300, 290, 700)]
    assert reading_order(boxes) == [1, 2, 3, 0]


def test_reading_order_keeps_list_markers_with_their_items():
    # bullets in their own narrow blocks left of each item: rows, not a column of bullets and a column of items
    boxes = [(72, 100, 78, 112), (90, 100, 540, 130), (72, 140, 78, 152), (90, 140, 540, 170)]
    assert reading_order(boxes) == [0, 1, 2, 3]


def test_reading_order_does_not_pair_blocks_that_are_not_side_by_side():
    # a date at the top right, then a paragraph further down on the left: no column, so the higher one comes first
    assert reading_order([(72, 150, 250, 300), (400, 100, 540, 112)]) == [1, 0]


def test_reading_order_leaves_overlapping_blocks_in_the_order_of_the_file():
    # a caption set into a paragraph, and listed before it: nothing separates them, so their boxes do not order them
    assert reading_order([(373, 473, 504, 515), (108, 392, 505, 643)]) == [0, 1]


def test_reading_order_reads_a_running_header_before_both_columns():
    # the header is short and so is the heading that opens the left column, but the header still crosses the gutter
    boxes = [(236, 48, 361, 56), (55, 69, 157, 80), (307, 70, 407, 79), (55, 87, 291, 700), (307, 90, 543, 700)]
    assert reading_order(boxes) == [0, 1, 3, 2, 4]


def test_reading_order_keeps_a_block_that_juts_into_the_gutter_in_its_column():
    boxes = [(55, 100, 291, 300), (307, 100, 543, 700), (55, 320, 298, 360), (55, 380, 291, 700)]
    assert reading_order(boxes) == [0, 2, 3, 1]


def test_reading_order_puts_a_stamp_up_the_margin_with_the_column_beside_it():
    # the arXiv stamp left of a two-column page is too narrow to be a column, and must not stop the page being cut
    boxes = [(10, 200, 38, 560), (55, 100, 290, 400), (307, 100, 543, 300), (55, 420, 290, 700), (307, 320, 543, 700)]
    assert reading_order(boxes) == [0, 1, 3, 2, 4]


def test_reading_order_of_nothing_and_of_one_block():
    assert reading_order([]) == []
    assert reading_order([(0, 0, 10, 10)]) == [0]


# --- ligatures ----------------------------------------------------------------------------------------------------

def test_ligatures_are_spelled_out_and_the_line_box_is_unchanged():
    data = make_ligature_pdf()
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        stored = doc[0].get_text("dict")["blocks"][0]["lines"][0]
    assert "".join(span["text"] for span in stored["spans"]) == LIGATURE_TEXT  # the file does hold the ligatures
    blocks, _ = extract(data)
    [line] = blocks[0].lines
    assert line.text == "An efficient and specific workflow"
    assert line.bbox == pytest.approx(stored["bbox"], abs=0.06)
