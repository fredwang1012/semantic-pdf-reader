// @vitest-environment jsdom
import { act, cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { getDocument } from "pdfjs-dist";
import type { Rect } from "../src/api";
import PdfViewer, { type ViewerTarget } from "../src/viewer/PdfViewer";

// pdf.js needs a real browser (canvas, a worker), so the viewer is tested against a stand-in for it.
vi.mock("pdfjs-dist", () => ({ getDocument: vi.fn(), GlobalWorkerOptions: {} }));
vi.mock("pdfjs-dist/build/pdf.worker.min.mjs?url", () => ({ default: "/pdf.worker.min.mjs" }));
const getDocumentMock = vi.mocked(getDocument);

const LETTER: [number, number] = [612, 792];
const SIZES = [LETTER, LETTER, LETTER];
const WIDTH = 644; // of the scroll area: 612pt pages fit at scale 1 once the 32px of padding is taken off
const HEIGHT = 600;
const PAGE_GAP = 1000; // px between the tops of two pages, as the stubbed layout reports it

/** A promise that the test settles by hand. */
function pending<T>() {
  let resolve: (value: T) => void = () => {};
  let reject: (reason: unknown) => void = () => {};
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

/** Stand-in for one pdf.js page: records what it was asked to draw. */
function fakePage() {
  const render = { promise: Promise.resolve(), cancel: vi.fn() };
  return {
    getViewport: vi.fn(({ scale }: { scale: number }) => ({ width: LETTER[0] * scale + 0.6, height: LETTER[1] * scale + 0.6 })),
    render: vi.fn(() => render),
    renderTask: render,
  };
}

/** Stand-in for a pdf.js document. */
function fakeDoc() {
  const pages = new Map<number, ReturnType<typeof fakePage>>();
  const getPage = vi.fn((n: number) => {
    if (!pages.has(n)) pages.set(n, fakePage());
    return Promise.resolve(pages.get(n)!);
  });
  return { getPage, pages };
}

/** Stand-in for pdf.js's loading task; the test decides when (and whether) the document arrives. */
function loading() {
  const request = pending<ReturnType<typeof fakeDoc>>();
  const task = { promise: request.promise, destroy: vi.fn(() => Promise.resolve()) };
  getDocumentMock.mockReturnValueOnce(task as unknown as ReturnType<typeof getDocument>);
  return { task, ...request };
}

// jsdom lays nothing out, so the observers and sizes the viewer reads are stand-ins the test drives.
let resizers: (() => void)[] = [];
interface Watcher {
  owner: object;
  el: Element;
  options?: IntersectionObserverInit;
  notify: (near: boolean) => void;
}
let watchers: Watcher[] = [];
let width = WIDTH;
const scrollTo = vi.fn();

class FakeResizeObserver {
  private readonly callback: () => void;
  constructor(callback: () => void) {
    this.callback = callback;
  }
  observe() {
    resizers.push(this.callback);
  }
  disconnect() {
    resizers = resizers.filter((r) => r !== this.callback);
  }
}

class FakeIntersectionObserver {
  private readonly callback: (entries: { isIntersecting: boolean }[]) => void;
  private readonly options?: IntersectionObserverInit;
  constructor(callback: (entries: { isIntersecting: boolean }[]) => void, options?: IntersectionObserverInit) {
    this.callback = callback;
    this.options = options;
  }
  observe(el: Element) {
    const notify = (near: boolean) => this.callback([{ isIntersecting: near }]);
    watchers.push({ owner: this, el, options: this.options, notify });
  }
  disconnect() {
    watchers = watchers.filter((w) => w.owner !== this);
  }
}

/** Tell the viewer how wide its scroll area is, as the browser does after layout. */
function layOut(px = WIDTH) {
  width = px;
  act(() => resizers.forEach((r) => r()));
}

/** Scroll a page to within a screen of the viewport, or away from it. */
async function bring(pageNumber: number, near: boolean) {
  const holder = page(pageNumber).firstElementChild!;
  await act(async () => watchers.filter((w) => w.el === holder).forEach((w) => w.notify(near)));
}

const scroller = (view: ReturnType<typeof render>) => view.container.firstElementChild as HTMLElement;
const page = (n: number) => document.querySelector<HTMLElement>(`[data-page="${n}"]`)!;
const canvas = (n: number) => page(n).querySelector("canvas")!;
const highlights = (n: number) => [...page(n).querySelectorAll<HTMLElement>("div.pointer-events-none")];
const px = (el: HTMLElement) =>
  (["left", "top", "width", "height"] as const).map((side) => Number.parseFloat(el.style[side]));

function show(target: ViewerTarget | null = null, url = "/api/docs/d1/pdf", sizes = SIZES) {
  return render(<PdfViewer url={url} pageSizes={sizes} target={target} />);
}

beforeEach(() => {
  getDocumentMock.mockReset();
  scrollTo.mockReset();
  resizers = [];
  watchers = [];
  width = WIDTH;
  vi.stubGlobal("ResizeObserver", FakeResizeObserver);
  vi.stubGlobal("IntersectionObserver", FakeIntersectionObserver);
  vi.stubGlobal("devicePixelRatio", 2);
  vi.spyOn(Element.prototype, "clientWidth", "get").mockImplementation(() => width);
  vi.spyOn(Element.prototype, "clientHeight", "get").mockReturnValue(HEIGHT);
  Element.prototype.scrollTo = scrollTo as unknown as Element["scrollTo"];
  // The scroll area starts 100px down the window; page n starts n * PAGE_GAP px down it.
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const n = Number((this as HTMLElement).dataset?.page ?? 0);
    return { top: 100 + n * PAGE_GAP } as DOMRect;
  });
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("loading the PDF", () => {
  it("fetches the given address and says it is loading until the document arrives", async () => {
    const load = loading();
    show();
    expect(getDocumentMock).toHaveBeenCalledTimes(1);
    expect(getDocumentMock).toHaveBeenCalledWith({ url: "/api/docs/d1/pdf" });
    expect(screen.getByText("Loading PDF...")).toBeTruthy();
    await act(async () => load.resolve(fakeDoc()));
    expect(screen.queryByText("Loading PDF...")).toBeNull();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("says why when the PDF cannot be opened, and shows no pages", async () => {
    const load = loading();
    show();
    layOut();
    await act(async () => load.reject(new Error("Missing PDF")));
    expect(screen.getByRole("alert").textContent).toBe("Could not open the PDF: Missing PDF");
    expect(screen.queryByText("Loading PDF...")).toBeNull();
    expect(document.querySelector("[data-page]")).toBeNull();
  });

  it("shows a failure that is not an Error as text", async () => {
    const load = loading();
    show();
    await act(async () => load.reject("offline"));
    expect(screen.getByRole("alert").textContent).toBe("Could not open the PDF: offline");
  });

  it("stops the download when it is closed", () => {
    const load = loading();
    const view = show();
    expect(load.task.destroy).not.toHaveBeenCalled();
    view.unmount();
    expect(load.task.destroy).toHaveBeenCalledTimes(1);
  });

  it("ignores the old download failing or finishing after the address has changed", async () => {
    const first = loading();
    const view = show();
    layOut();
    const second = loading();
    view.rerender(<PdfViewer url="/api/docs/d2/pdf" pageSizes={SIZES} target={null} />);
    await act(async () => first.reject(new Error("Worker was destroyed")));
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByText("Loading PDF...")).toBeTruthy();
    const doc = fakeDoc();
    await act(async () => second.resolve(doc));
    expect(screen.queryByText("Loading PDF...")).toBeNull();
  });

  it("does not show a document that finishes downloading after the address has changed", async () => {
    const first = loading();
    const view = show();
    layOut();
    loading(); // the new one never finishes
    view.rerender(<PdfViewer url="/api/docs/d2/pdf" pageSizes={SIZES} target={null} />);
    const stale = fakeDoc();
    await act(async () => first.resolve(stale));
    expect(screen.getByText("Loading PDF...")).toBeTruthy();
    await bring(1, true);
    expect(stale.getPage).not.toHaveBeenCalled();
  });

  it("drops the old document and loads the new one when the address changes", async () => {
    const first = loading();
    const view = show();
    layOut();
    await act(async () => first.resolve(fakeDoc()));
    const second = loading();
    view.rerender(<PdfViewer url="/api/docs/d2/pdf" pageSizes={SIZES} target={null} />);
    expect(first.task.destroy).toHaveBeenCalledTimes(1);
    expect(getDocumentMock).toHaveBeenLastCalledWith({ url: "/api/docs/d2/pdf" });
    expect(screen.getByText("Loading PDF...")).toBeTruthy();
    const doc = fakeDoc();
    await act(async () => second.resolve(doc));
    await bring(1, true);
    expect(doc.getPage).toHaveBeenCalledWith(1);
    expect(second.task.destroy).not.toHaveBeenCalled();
  });
});

describe("laying out the pages", () => {
  it("shows no pages until it knows how wide it is, then one numbered frame per page at fit-to-width size", () => {
    loading();
    show();
    expect(document.querySelector("[data-page]")).toBeNull();
    layOut();
    expect(document.querySelectorAll("[data-page]")).toHaveLength(3);
    for (const n of [1, 2, 3]) {
      const frame = page(n).firstElementChild as HTMLElement;
      expect(px(frame).slice(2)).toEqual([612, 792]);
      expect(page(n).lastElementChild!.textContent).toBe(String(n));
    }
  });

  it("gives the frames their size before the document has loaded, so the page does not jump", () => {
    loading(); // never finishes
    show();
    layOut();
    expect(screen.getByText("Loading PDF...")).toBeTruthy();
    expect(page(1).style.width).toBe("612px");
  });

  it("fits the widest page to the width, and rescales when the width changes", () => {
    loading();
    show(null, "/api/docs/d1/pdf", [LETTER, [1224, 792]]);
    layOut(644);
    expect(px(page(1).firstElementChild as HTMLElement).slice(2)).toEqual([306, 396]); // scale 0.5
    expect(px(page(2).firstElementChild as HTMLElement).slice(2)).toEqual([612, 396]);
    layOut(1256);
    expect(px(page(1).firstElementChild as HTMLElement).slice(2)).toEqual([612, 792]); // scale 1
  });
});

describe("drawing the pages", () => {
  it("draws only the pages near the viewport, at the screen's pixel density", async () => {
    const load = loading();
    const doc = fakeDoc();
    show();
    layOut();
    await act(async () => load.resolve(doc));
    expect(doc.getPage).not.toHaveBeenCalled();

    await bring(2, true);
    expect(doc.getPage).toHaveBeenCalledTimes(1);
    expect(doc.getPage).toHaveBeenCalledWith(2);
    const drawn = doc.pages.get(2)!;
    expect(drawn.getViewport).toHaveBeenCalledWith({ scale: 2 }); // fit scale 1 times devicePixelRatio 2
    expect(drawn.render).toHaveBeenCalledTimes(1);
    expect(drawn.render.mock.calls[0]).toEqual([{ canvas: canvas(2), viewport: drawn.getViewport.mock.results[0].value }]);
    expect([canvas(2).width, canvas(2).height]).toEqual([1224, 1584]); // whole pixels
    expect(canvas(1).width).toBe(0);
  });

  it("looks about one screen ahead of and behind the viewport", () => {
    loading();
    const view = show();
    layOut();
    expect(watchers).toHaveLength(3);
    expect(watchers.map((w) => w.el)).toEqual([1, 2, 3].map((n) => page(n).firstElementChild));
    expect(watchers[0].options).toEqual({ root: scroller(view), rootMargin: `${HEIGHT}px 0px` });
  });

  it("waits for the document before drawing a page that is already near", async () => {
    const load = loading();
    const doc = fakeDoc();
    show();
    layOut();
    await bring(1, true);
    expect(doc.getPage).not.toHaveBeenCalled();
    await act(async () => load.resolve(doc));
    expect(doc.getPage).toHaveBeenCalledWith(1);
    expect(canvas(1).width).toBe(1224);
  });

  it("frees a page's bitmap and stops drawing it once it is far away", async () => {
    const load = loading();
    const doc = fakeDoc();
    show();
    layOut();
    await act(async () => load.resolve(doc));
    await bring(1, true);
    expect(canvas(1).width).toBe(1224);
    await bring(1, false);
    expect(doc.pages.get(1)!.renderTask.cancel).toHaveBeenCalledTimes(1);
    expect([canvas(1).width, canvas(1).height]).toEqual([0, 0]);
  });

  it("draws a near page again at the new size when the width changes", async () => {
    const load = loading();
    const doc = fakeDoc();
    show();
    layOut();
    await act(async () => load.resolve(doc));
    await bring(1, true);
    await act(async () => layOut(338)); // scale 0.5
    const drawn = doc.pages.get(1)!;
    expect(drawn.renderTask.cancel).toHaveBeenCalledTimes(1);
    expect(drawn.getViewport).toHaveBeenLastCalledWith({ scale: 1 });
    expect(drawn.render).toHaveBeenCalledTimes(2);
    expect(canvas(1).width).toBe(612);
  });

  it("does not draw a page that was fetched for a view that has since closed", async () => {
    const load = loading();
    const doc = fakeDoc();
    const fetched = pending<ReturnType<typeof fakePage>>();
    doc.getPage.mockReturnValue(fetched.promise);
    const view = show();
    layOut();
    await act(async () => load.resolve(doc));
    await bring(1, true);
    view.unmount();
    const late = fakePage();
    await act(async () => fetched.resolve(late));
    expect(late.render).not.toHaveBeenCalled();
  });
});

describe("highlighting a passage", () => {
  const LINE_1: Rect = [2, 72, 100, 300, 112];
  const LINE_2: Rect = [2, 72, 114, 250, 126];
  const NEXT_PAGE: Rect = [3, 72, 72, 300, 84];
  const target = (key: number, ...rects: Rect[]): ViewerTarget => ({ key, rects });

  it("draws no highlight when nothing is targeted", () => {
    loading();
    show();
    layOut();
    expect([1, 2, 3].flatMap(highlights)).toHaveLength(0);
    expect(scrollTo).not.toHaveBeenCalled();
  });

  it("draws each line's box on its own page, scaled to the page", () => {
    loading();
    show(target(1, LINE_1, LINE_2, NEXT_PAGE));
    layOut(338); // scale 0.5
    expect(highlights(1)).toHaveLength(0);
    // each side is half the PDF points, then padded by 2px
    expect(highlights(2).map(px)).toEqual([
      [34, 48, 118, 10],
      [34, 55, 93, 10],
    ]);
    expect(highlights(3).map(px)).toEqual([[34, 34, 118, 10]]);
  });

  it("moves the highlight when the target changes, and removes it when the target is cleared", () => {
    loading();
    const view = show(target(1, LINE_1));
    layOut();
    expect([highlights(2).length, highlights(3).length]).toEqual([1, 0]);
    view.rerender(<PdfViewer url="/api/docs/d1/pdf" pageSizes={SIZES} target={target(2, NEXT_PAGE)} />);
    expect([highlights(2).length, highlights(3).length]).toEqual([0, 1]);
    view.rerender(<PdfViewer url="/api/docs/d1/pdf" pageSizes={SIZES} target={null} />);
    expect([highlights(2).length, highlights(3).length]).toEqual([0, 0]);
  });

  it("scrolls the first highlighted line to a third of the way down the view", () => {
    loading();
    show(target(1, NEXT_PAGE, LINE_2, LINE_1));
    expect(scrollTo).not.toHaveBeenCalled(); // not before the pages are laid out
    layOut();
    // page 2 starts 2000px down the scroll area; its first line is 100pt down the page; a third of 600px is 200
    expect(scrollTo).toHaveBeenCalledTimes(1);
    expect(scrollTo).toHaveBeenCalledWith({ top: 2 * PAGE_GAP + 100 - HEIGHT / 3, behavior: "smooth" });
  });

  it("takes the page scale and how far the view is already scrolled into account", () => {
    loading();
    const view = show(target(1, LINE_1));
    vi.spyOn(scroller(view), "scrollTop", "get").mockReturnValue(450);
    layOut(338); // scale 0.5
    expect(scrollTo).toHaveBeenCalledWith({ top: 2 * PAGE_GAP + 450 + 50 - HEIGHT / 3, behavior: "smooth" });
  });

  it("never scrolls above the top", () => {
    vi.mocked(Element.prototype.getBoundingClientRect).mockReturnValue({ top: 100 } as DOMRect);
    loading();
    show(target(1, [1, 72, 40, 300, 52]));
    layOut();
    expect(scrollTo).toHaveBeenCalledWith({ top: 0, behavior: "smooth" });
  });

  it("scrolls again when the same passage is opened a second time, but not on other redraws", () => {
    loading();
    const view = show(target(1, LINE_1));
    layOut();
    expect(scrollTo).toHaveBeenCalledTimes(1);
    view.rerender(<PdfViewer url="/api/docs/d1/pdf" pageSizes={SIZES} target={target(1, LINE_1)} />);
    layOut(700);
    expect(scrollTo).toHaveBeenCalledTimes(1);
    view.rerender(<PdfViewer url="/api/docs/d1/pdf" pageSizes={SIZES} target={target(2, LINE_1)} />);
    expect(scrollTo).toHaveBeenCalledTimes(2);
  });

  it("does not scroll for a target with no lines, or one on a page the PDF does not have", () => {
    loading();
    const view = show(target(1));
    layOut();
    view.rerender(<PdfViewer url="/api/docs/d1/pdf" pageSizes={SIZES} target={target(2, [9, 72, 100, 300, 112])} />);
    expect(scrollTo).not.toHaveBeenCalled();
  });
});
