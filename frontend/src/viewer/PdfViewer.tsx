/** Scrollable pdf.js viewer: lazy page canvases with selectable text, zoom, page jump and passage highlights. */
import { type CSSProperties, type FormEvent, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { getDocument, GlobalWorkerOptions, TextLayer } from "pdfjs-dist";
import type { PDFDocumentProxy } from "pdfjs-dist";
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import type { Rect } from "../api";
import { firstRect, fitScale, highlightBoxes, pageAtLine, renderScale, stepZoom, ZOOM_STEPS } from "./geometry";

GlobalWorkerOptions.workerSrc = workerUrl;

const JUMP_AIR = 8; // px left above a page that is jumped to

export interface ViewerTarget {
  rects: Rect[];
  key: number;
}

interface Props {
  url: string;
  pageSizes: [number, number][];
  target: ViewerTarget | null;
}

/** The page frames in a scroll area, in page order. */
function frames(scroller: HTMLElement): HTMLElement[] {
  return [...scroller.querySelectorAll<HTMLElement>("[data-page]")];
}

/** How far down the scroll area's view an element starts, in px: negative once it is scrolled past the top edge. */
function topInView(scroller: HTMLElement, el: HTMLElement): number {
  return el.getBoundingClientRect().top - scroller.getBoundingClientRect().top;
}

/** The page under the line this fraction of the way down the view; page 1 before the pages are laid out. */
function pageAt(scroller: HTMLElement, fraction: number): number {
  const pages = frames(scroller);
  if (pages.length === 0) return 1;
  return pageAtLine(pages.length, (n) => topInView(scroller, pages[n - 1]), scroller.clientHeight * fraction);
}

export default function PdfViewer({ url, pageSizes, target }: Props) {
  const [scroller, setScroller] = useState<HTMLDivElement | null>(null);
  const [doc, setDoc] = useState<PDFDocumentProxy | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [width, setWidth] = useState(0);
  const [zoom, setZoom] = useState(1); // 1 is fit-to-width
  const [current, setCurrent] = useState(1);
  const [typed, setTyped] = useState<string | null>(null); // what is in the page box while it is being edited
  const pageBox = useId();

  useEffect(() => {
    if (!scroller) return;
    const observer = new ResizeObserver(() => setWidth(scroller.clientWidth));
    observer.observe(scroller);
    return () => observer.disconnect();
  }, [scroller]);

  useEffect(() => {
    setDoc(null);
    setError(null);
    const task = getDocument({ url });
    let cancelled = false;
    task.promise.then(
      (loaded) => {
        if (!cancelled) setDoc(loaded);
      },
      (e: unknown) => {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      },
    );
    return () => {
      cancelled = true;
      void task.destroy(); // also destroys the document it loaded
    };
  }, [url]);

  const widest = Math.max(1, ...pageSizes.map((s) => s[0]));
  const scale = width > 0 ? fitScale(widest, width) * zoom : 0;

  const latest = useRef({ target, scale });
  latest.current = { target, scale };
  const ready = scale > 0;
  const key = target?.key;

  // Scroll on every new target key, even when the rects are identical to the last one.
  useEffect(() => {
    const { target: t, scale: s } = latest.current;
    const first = t ? firstRect(t.rects) : null;
    if (!scroller || !ready || !first) return;
    const pageEl = scroller.querySelector<HTMLElement>(`[data-page="${first[0]}"]`);
    if (!pageEl) return;
    scroller.scrollTo({
      top: Math.max(0, topInView(scroller, pageEl) + scroller.scrollTop + first[2] * s - scroller.clientHeight / 3),
      behavior: "smooth",
    });
  }, [scroller, ready, key]);

  // Where the view was before a zoom: the page at its top edge, how far into that page (as a fraction of the page's
  // height), and how far across the content its centre was.
  const place = useRef<{ page: number; into: number; across: number } | null>(null);

  function zoomTo(next: number) {
    if (next === zoom) return;
    if (scroller) {
      const page = pageAt(scroller, 0);
      const el = frames(scroller)[page - 1];
      place.current = {
        page,
        into: el ? -topInView(scroller, el) / (pageSizes[page - 1][1] * scale) : 0,
        across: scroller.scrollWidth > 0 ? (scroller.scrollLeft + scroller.clientWidth / 2) / scroller.scrollWidth : 0.5,
      };
    }
    setZoom(next);
  }

  // After a zoom, put the same part of the same page back at the top of the view.
  useLayoutEffect(() => {
    const was = place.current;
    place.current = null;
    if (!scroller || !was) return;
    const el = frames(scroller)[was.page - 1];
    if (!el) return;
    scroller.scrollTop += topInView(scroller, el) + was.into * pageSizes[was.page - 1][1] * scale;
    scroller.scrollLeft = was.across * scroller.scrollWidth - scroller.clientWidth / 2;
  }, [scroller, scale, pageSizes]);

  // The page number follows the middle of the view, also when the pages change size under it.
  useEffect(() => {
    if (scroller && ready) setCurrent(pageAt(scroller, 0.5));
  }, [scroller, ready, scale]);

  function jump(event: FormEvent) {
    event.preventDefault();
    const wanted = Number.parseInt(typed ?? "", 10);
    setTyped(null);
    if (!scroller || Number.isNaN(wanted)) return;
    const el = frames(scroller)[Math.min(pageSizes.length, Math.max(1, wanted)) - 1];
    if (!el) return;
    scroller.scrollTo({
      top: Math.max(0, topInView(scroller, el) + scroller.scrollTop - JUMP_AIR),
      behavior: "auto",
    });
  }

  const control = "px-2 py-0.5 hover:bg-[var(--ground-edge)] disabled:opacity-40 disabled:hover:bg-transparent";

  return (
    <div className="flex h-full w-full flex-col">
      {ready && !error && (
        <div className="flex shrink-0 items-center justify-center gap-4 border-b border-[var(--ground-edge)] px-3 py-1.5 text-xs text-[var(--ink-soft)]">
          <form onSubmit={jump} className="flex items-center gap-1.5">
            <label htmlFor={pageBox}>Page</label>
            <input
              id={pageBox}
              type="text"
              inputMode="numeric"
              autoComplete="off"
              value={typed ?? String(current)}
              onChange={(e) => setTyped(e.target.value)}
              onFocus={(e) => e.target.select()}
              onBlur={() => setTyped(null)}
              className="w-10 rounded border border-[var(--ground-edge)] bg-transparent px-1 py-0.5 text-center text-[var(--ink)]"
            />
            <span>of {pageSizes.length}</span>
          </form>
          <div className="flex items-center overflow-hidden rounded border border-[var(--ground-edge)]">
            <button
              type="button"
              aria-label="Zoom out"
              disabled={zoom <= ZOOM_STEPS[0]}
              onClick={() => zoomTo(stepZoom(zoom, -1))}
              className={control}
            >
              −
            </button>
            <button
              type="button"
              aria-label="Reset zoom"
              title="Fit to width"
              onClick={() => zoomTo(1)}
              className={`min-w-12 tabular-nums ${control}`}
            >
              {Math.round(zoom * 100)}%
            </button>
            <button
              type="button"
              aria-label="Zoom in"
              disabled={zoom >= ZOOM_STEPS[ZOOM_STEPS.length - 1]}
              onClick={() => zoomTo(stepZoom(zoom, 1))}
              className={control}
            >
              +
            </button>
          </div>
        </div>
      )}
      <div
        ref={setScroller}
        onScroll={(e) => setCurrent(pageAt(e.currentTarget, 0.5))}
        className="relative min-h-0 flex-1 overflow-auto"
      >
        {error ? (
          <p role="alert" className="p-6 text-center text-[color:var(--ink-soft)]">
            Could not open the PDF: {error}
          </p>
        ) : (
          <>
            {!doc && <p className="p-6 text-center text-[color:var(--ink-soft)]">Loading PDF...</p>}
            {ready &&
              pageSizes.map((size, i) => (
                <PageView
                  key={`${url}:${i}`}
                  doc={doc}
                  pageNumber={i + 1}
                  size={size}
                  scale={scale}
                  root={scroller}
                  target={target}
                />
              ))}
          </>
        )}
      </div>
    </div>
  );
}

interface PageProps {
  doc: PDFDocumentProxy | null;
  pageNumber: number;
  size: [number, number];
  scale: number;
  root: HTMLElement | null;
  target: ViewerTarget | null;
}

function PageView({ doc, pageNumber, size, scale, root, target }: PageProps) {
  const holder = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const text = useRef<HTMLDivElement>(null);
  const [near, setNear] = useState(false);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [widthPt, heightPt] = size;

  useEffect(() => {
    const el = holder.current;
    if (!el || !root) return;
    const observer = new IntersectionObserver(([entry]) => setNear(entry.isIntersecting), {
      root,
      rootMargin: `${root.clientHeight}px 0px`, // about one screen either side
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, [root]);

  useEffect(() => {
    const el = canvas.current;
    const textEl = text.current;
    if (!el || !textEl) return;
    setFailed(false);
    if (!doc || !near) {
      el.width = 0; // release the bitmap of pages that scrolled far away
      el.height = 0;
      return;
    }
    let cancelled = false;
    let task: { cancel(): void } | null = null;
    let layer: TextLayer | null = null;
    const fail = () => {
      if (!cancelled) setFailed(true); // a drawing this view stopped itself also rejects; that is not a failure
    };
    doc
      .getPage(pageNumber)
      .then((page) => {
        if (cancelled) return;
        const dpr = window.devicePixelRatio || 1;
        const viewport = page.getViewport({ scale: renderScale([widthPt, heightPt], scale, dpr) });
        el.width = Math.floor(viewport.width);
        el.height = Math.floor(viewport.height);
        const render = page.render({ canvas: el, viewport });
        task = render;
        render.promise.catch(fail);
        // The page's words as transparent text over the bitmap, so they can be selected and copied.
        layer = new TextLayer({
          textContentSource: page.streamTextContent(),
          container: textEl,
          viewport: page.getViewport({ scale }),
        });
        layer.render().catch(() => {
          // the page still shows; its text just cannot be selected
        });
      })
      .catch(fail);
    return () => {
      cancelled = true;
      task?.cancel();
      layer?.cancel();
      textEl.replaceChildren();
    };
  }, [doc, near, pageNumber, scale, widthPt, heightPt, attempt]);

  const boxes = useMemo(
    () => (target ? highlightBoxes(target.rects, pageNumber, scale) : []),
    [target, pageNumber, scale],
  );

  // pdf.js sizes the text layer and its text from these variables.
  const frame = {
    width: widthPt * scale,
    height: heightPt * scale,
    background: "var(--paper)",
    "--total-scale-factor": scale,
    "--scale-round-x": "1px",
    "--scale-round-y": "1px",
  } as CSSProperties;

  return (
    <div data-page={pageNumber} className="mx-auto mb-2 mt-4" style={{ width: widthPt * scale }}>
      <div ref={holder} className="relative shadow-md" style={frame}>
        <canvas ref={canvas} className="absolute inset-0 h-full w-full" />
        <div ref={text} className="textLayer" />
        {boxes.map((b, i) => (
          <div
            key={`${target?.key}:${i}`}
            className="pointer-events-none absolute rounded-sm"
            style={{
              ...b,
              background: "var(--highlight)",
              animation: "highlight-in 300ms ease-out",
            }}
          />
        ))}
        {failed && (
          <div
            role="alert"
            className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-sm text-[#6a675f]"
          >
            <p>Could not show this page</p>
            <button
              type="button"
              onClick={() => setAttempt((n) => n + 1)}
              className="rounded border border-[#dcdad4] px-3 py-1 text-[#23221f] hover:bg-[#f3f2ef]"
            >
              Try again
            </button>
          </div>
        )}
      </div>
      <div className="py-1 text-center text-xs text-[color:var(--ink-soft)]">{pageNumber}</div>
    </div>
  );
}
