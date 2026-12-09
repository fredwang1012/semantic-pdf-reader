"""Text lines with their page and bounding box, grouped into blocks, from a PDF's text layer (PyMuPDF).

Coordinates are PDF points with a top-left origin, in the page as displayed: relative to the CropBox's top-left corner
and after the page's /Rotate. That is the space of `page.rect` (the page sizes) and of pdf.js's viewport at scale 1
(`page.getViewport({ scale: 1 })`), so the frontend draws a highlight by multiplying by its render scale. PyMuPDF
reports text boxes in the unrotated page, so `display_bbox` turns them with the page's rotation matrix. Converting here
rather than in the viewer keeps the viewer synchronous: it lays out pages and highlights from these numbers alone,
before pdf.js has loaded a page.
"""
import re
from collections import Counter
from dataclasses import dataclass, field

import pymupdf

_PAGE_NUMBER = re.compile(r"^\s*(?:page\s+)?\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?\s*$", re.IGNORECASE)

# PyMuPDF's defaults for this output, except that a ligature comes out as its letters.
_TEXT_FLAGS = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_LIGATURES

Box = tuple[float, float, float, float]    # x0, y0, x1, y1
# Points. A gutter between columns of text is at least this wide...
_GUTTER = 3.0
# ...and a column at least this wide: wider than a list bullet, a line number or the arXiv stamp up the margin, which
# sit beside a column without being one.
_MIN_COLUMN = 36.0


class PasswordProtected(ValueError):
    """The PDF is encrypted and needs a password."""


@dataclass
class Line:
    page: int                                  # 1-based, as pdf.js numbers pages
    bbox: tuple[float, float, float, float]    # x0, y0, x1, y1
    text: str


@dataclass
class Block:
    page: int
    lines: list[Line] = field(default_factory=list)

    @property
    def text(self) -> str:
        return join_lines([ln.text for ln in self.lines])


@dataclass
class PageSize:
    width: float
    height: float


def join_lines(texts: list[str]) -> str:
    """Lines joined with spaces, except that a word hyphenated across a line break is joined back together.

    Only a lowercase continuation is joined ("retrie-" + "val" -> "retrieval"); "BM-" + "25" keeps its hyphen.
    """
    # The text is built from pieces and only its last two characters are looked at, so the work grows with the number
    # of lines and not with its square: a block can hold thousands of them.
    pieces: list[str] = []
    tail = ""   # the last two characters of the text so far
    for t in texts:
        t = " ".join(t.split())
        if not t:
            continue
        hyphen = len(tail) == 2 and tail[1] == "-" and (tail[0].isalnum() or tail[0] == "_")  # a word, then "-"
        if hyphen and t[0].islower():
            pieces[-1] = pieces[-1][:-1]
            tail = tail[:-1]
        elif not (hyphen and t[0].isalnum()) and pieces:
            t = " " + t
        pieces.append(t)
        tail = (tail + t)[-2:]
    return "".join(pieces)


def display_bbox(bbox, rotation_matrix: pymupdf.Matrix) -> tuple[float, float, float, float]:
    """A box in PyMuPDF's unrotated page space, turned into the displayed page (see above) and rounded to 0.1 pt."""
    r = pymupdf.Rect(bbox) * rotation_matrix
    return round(r.x0, 1), round(r.y0, 1), round(r.x1, 1), round(r.y1, 1)


def _shared(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    """The length that two lists of (start, end) intervals both cover; each list is sorted by start."""
    def merged(spans):
        out: list[list[float]] = []
        for lo, hi in spans:
            if out and lo <= out[-1][1]:
                out[-1][1] = max(out[-1][1], hi)
            else:
                out.append([lo, hi])
        return out

    a, b = merged(a), merged(b)
    total, i, j = 0.0, 0, 0
    while i < len(a) and j < len(b):
        total += max(0.0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _gutter(boxes: list[Box], idx: list[int]) -> tuple[float, float] | None:
    """The left and right edge of the gutter between two columns of text among `idx`, or None if there is none.

    A gutter has blocks wholly to its left and wholly to its right that stand beside each other (a date at the top
    right and a paragraph lower down on the left are not two columns). Other blocks may cross it: a title, a caption.
    Of several gutters, the one with the most text side by side wins, so a page's columns are found before a table's.
    """
    wide = sorted((i for i in idx if boxes[i][2] - boxes[i][0] >= _MIN_COLUMN), key=lambda i: boxes[i][1])
    best, gutter = 0.0, None
    for edge in sorted({boxes[i][2] for i in wide}):
        right = [i for i in wide if boxes[i][0] >= edge + _GUTTER]
        if not right:
            break
        left = [boxes[i][1::2] for i in wide if boxes[i][2] <= edge]
        shared = _shared(left, [boxes[i][1::2] for i in right])
        if shared > best:
            best, gutter = shared, (edge, min(boxes[i][0] for i in right))
    return gutter


def _bands(boxes: list[Box], idx: list[int]) -> list[list[int]]:
    """`idx` in horizontal bands, top to bottom: a new band starts wherever the boxes leave empty space between them."""
    bands: list[list[int]] = []
    end = 0.0
    for i in sorted(idx, key=lambda i: boxes[i][1]):
        if bands and boxes[i][1] <= end:
            end = max(end, boxes[i][3])
        else:
            bands.append([])
            end = boxes[i][3]
        bands[-1].append(i)
    return bands


def reading_order(boxes: list[Box]) -> list[int]:
    """The order to read a page's blocks in, as indexes into `boxes` (x0, y0, x1, y1 with the text upright), which
    are given in the order the file lists them.

    Top to bottom, except that columns are read one after the other. Where there is a gutter, the blocks that cross
    it (a title, a caption across the page) are read in turn, and between them the left column, then the right one.
    Where there is none, the blocks are cut into bands. Either is repeated on each part. Blocks that nothing separates
    overlap (the pieces of an equation, a caption set into a paragraph), so the layout does not order them and they
    keep the file's order.
    """
    def order(idx: list[int]) -> list[int]:
        if len(idx) < 2:
            return idx
        gutter = _gutter(boxes, idx)
        if gutter is None:
            bands = _bands(boxes, idx)
            return [i for band in bands for i in order(band)] if len(bands) > 1 else sorted(idx)
        lo, hi = gutter
        # a block crosses the gutter if it reaches into both columns; one that only juts into the gutter does not
        across = sorted((i for i in idx if boxes[i][0] < lo - _GUTTER and boxes[i][2] > hi + _GUTTER),
                        key=lambda i: boxes[i][1])
        crossers = set(across)
        rest = [i for i in idx if i not in crossers]
        out: list[int] = []
        for crossing in [*across, None]:
            above = [i for i in rest if crossing is None or middle(i, 1) < middle(crossing, 1)]
            rest = rest[len(above):] if crossing is None else [i for i in rest if middle(i, 1) >= middle(crossing, 1)]
            out += order([i for i in above if middle(i, 0) < (lo + hi) / 2])
            out += order([i for i in above if middle(i, 0) >= (lo + hi) / 2])
            if crossing is not None:
                out.append(crossing)
        return out

    def middle(i: int, axis: int) -> float:
        return (boxes[i][axis] + boxes[i][axis + 2]) / 2

    return order(list(range(len(boxes))))


def extract(source: bytes | str) -> tuple[list[Block], list[PageSize]]:
    """(text blocks in reading order, page sizes) from a PDF given as bytes or a path.

    Blocks that are only a page number are dropped. A scanned PDF without a text layer gives no blocks. Ligatures are
    spelled out ("ﬁ" becomes "fi"), so a word typeset with one is the same word a query types; a line's box is the
    same either way.
    """
    doc = pymupdf.open(stream=source, filetype="pdf") if isinstance(source, bytes) else pymupdf.open(source)
    blocks: list[Block] = []
    sizes: list[PageSize] = []
    with doc:
        if doc.needs_pass:
            raise PasswordProtected("password-protected PDFs are not supported")
        for pno, page in enumerate(doc, start=1):
            rect, rotation = page.rect, page.rotation_matrix
            sizes.append(PageSize(width=rect.width, height=rect.height))
            found: list[tuple[Box, Block]] = []     # with each block's box in the unrotated page
            directions: Counter[tuple[float, float]] = Counter()
            for b in page.get_text("dict", flags=_TEXT_FLAGS)["blocks"]:
                if b.get("type") != 0:  # 1 = image block
                    continue
                block = Block(page=pno)
                for ln in b["lines"]:
                    text = "".join(span["text"] for span in ln["spans"])
                    if not text.strip():
                        continue
                    block.lines.append(Line(page=pno, bbox=display_bbox(ln["bbox"], rotation), text=text))
                    directions[ln["dir"]] += len(text)
                if block.lines and not _PAGE_NUMBER.match(block.text):
                    found.append((b["bbox"], block))
            if found:
                # Order the blocks with the text upright: turned so that the page's usual writing direction runs left
                # to right. That is the unrotated page for most PDFs, and a quarter turn for a landscape page whose
                # text runs up it. The displayed page would not do: /Rotate can turn a page without turning its text.
                cos, sin = directions.most_common(1)[0][0]
                upright = pymupdf.Matrix(cos, -sin, sin, cos, 0, 0)
                boxes = [tuple(pymupdf.Rect(box) * upright) for box, _ in found]
                blocks.extend(found[i][1] for i in reading_order(boxes))
    return blocks, sizes


def title_of(source: bytes | str, fallback: str) -> str:
    """The PDF's metadata title when it looks like a real one, else `fallback` (the file name)."""
    doc = pymupdf.open(stream=source, filetype="pdf") if isinstance(source, bytes) else pymupdf.open(source)
    with doc:
        title = " ".join((doc.metadata or {}).get("title", "").split())
    lowered = title.lower()
    placeholder = lowered in {"untitled", "microsoft word"} or lowered.endswith((".pdf", ".doc", ".docx", ".dvi"))
    if len(title) < 4 or placeholder:
        return fallback
    return title
