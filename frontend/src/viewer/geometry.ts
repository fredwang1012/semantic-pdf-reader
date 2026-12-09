/** Pure layout maths for the PDF viewer: highlight boxes, scroll target, scales and the page under a line. */
import type { Rect } from "../api";

export interface Box {
  left: number;
  top: number;
  width: number;
  height: number;
}

const PAD = 2; // px of breathing room around each highlight
const MERGE_GAP = 6; // px: neighbouring words on one line fuse into one box
const PAGE_PADDING = 32; // px of horizontal padding reserved around a page

/** The box with x and y swapped. */
function transpose(b: Box): Box {
  return { left: b.top, top: b.left, width: b.height, height: b.width };
}

/**
 * Whether two boxes sit on one text line close enough to merge. A line is longer than it is tall in the direction it
 * is read, so two boxes taller than wide are lines running down a page rotated by 90 or 270 degrees: they are compared
 * with x and y swapped, or neighbouring lines would merge into one block.
 */
function mergeable(a: Box, b: Box): boolean {
  if (a.height > a.width && b.height > b.width) return mergeable(transpose(a), transpose(b));
  const overlap = Math.min(a.top + a.height, b.top + b.height) - Math.max(a.top, b.top);
  if (overlap < 0.5 * Math.min(a.height, b.height)) return false;
  const gap = Math.max(a.left, b.left) - Math.min(a.left + a.width, b.left + b.width);
  return gap <= MERGE_GAP;
}

function union(a: Box, b: Box): Box {
  const left = Math.min(a.left, b.left);
  const top = Math.min(a.top, b.top);
  return {
    left,
    top,
    width: Math.max(a.left + a.width, b.left + b.width) - left,
    height: Math.max(a.top + a.height, b.top + b.height) - top,
  };
}

/**
 * CSS-pixel highlight boxes for one page: scaled, same-line neighbours merged, then padded. The rects are already in
 * the page as displayed, after its /Rotate (see backend/app/pdftext.py), so scaling is the whole mapping.
 */
export function highlightBoxes(rects: Rect[], page: number, scale: number): Box[] {
  let boxes: Box[] = rects
    .filter((r) => r[0] === page)
    .map(([, x0, y0, x1, y1]) => ({
      left: x0 * scale,
      top: y0 * scale,
      width: (x1 - x0) * scale,
      height: (y1 - y0) * scale,
    }));

  for (let merged = true; merged; ) {
    merged = false;
    const next: Box[] = [];
    for (const box of boxes) {
      const i = next.findIndex((other) => mergeable(other, box));
      if (i >= 0) {
        next[i] = union(next[i], box);
        merged = true;
      } else {
        next.push(box);
      }
    }
    boxes = next;
  }

  return boxes.map((b) => {
    const left = Math.max(0, b.left - PAD);
    const top = Math.max(0, b.top - PAD);
    return {
      left,
      top,
      width: b.left + b.width + PAD - left,
      height: b.top + b.height + PAD - top,
    };
  });
}

/** The rect with the lowest page, then the lowest y0: where to scroll to. */
export function firstRect(rects: Rect[]): Rect | null {
  let best: Rect | null = null;
  for (const r of rects) {
    if (!best || r[0] < best[0] || (r[0] === best[0] && r[2] < best[2])) best = r;
  }
  return best;
}

/** Scale that fits a page into the container width minus padding, within [0.25, max]. */
export function fitScale(pageWidthPt: number, containerWidthPx: number, max = 2): number {
  const fit = (containerWidthPx - PAGE_PADDING) / pageWidthPt;
  return Math.min(max, Math.max(0.25, fit));
}

/** Zoom levels on offer, as multiples of fit-to-width. */
export const ZOOM_STEPS = [0.5, 0.75, 1, 1.25, 1.5, 2, 3];

/** The next zoom level up (1) or down (-1) from this one; the same level at either end. */
export function stepZoom(zoom: number, direction: 1 | -1): number {
  const next =
    direction > 0 ? ZOOM_STEPS.find((z) => z > zoom) : [...ZOOM_STEPS].reverse().find((z) => z < zoom);
  return next ?? zoom;
}

const MAX_CANVAS_PIXELS = 2 ** 24; // about 64 MB of bitmap for one page

/**
 * Scale to draw a page's bitmap at: the screen's pixel density, or less when that bitmap would pass the limit. The
 * canvas is stretched to the page frame either way, so a capped page is the right size and a little soft.
 */
export function renderScale(
  size: [number, number],
  scale: number,
  dpr: number,
  maxPixels = MAX_CANVAS_PIXELS,
): number {
  return Math.min(scale * dpr, Math.sqrt(maxPixels / (size[0] * size[1])));
}

/**
 * The last page (counted from 1) that starts at or above the line, or page 1 when the line is above them all.
 * `topOf` must rise with the page number; it is asked about only a few pages, so long documents stay cheap.
 */
export function pageAtLine(count: number, topOf: (page: number) => number, line: number): number {
  let low = 1;
  let high = count;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (topOf(mid) <= line) low = mid;
    else high = mid - 1;
  }
  return low;
}
