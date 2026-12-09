// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { getDocument, TextLayer } from "pdfjs-dist";
import type { Rect } from "../src/api";
import PdfViewer, { type ViewerTarget } from "../src/viewer/PdfViewer";

// pdf.js needs a real browser (canvas, a worker), so the viewer is tested against a stand-in for it.
vi.mock("pdfjs-dist", () => ({ getDocument: vi.fn(), GlobalWorkerOptions: {}, TextLayer: vi.fn() }));
vi.mock("pdfjs-dist/build/pdf.worker.min.mjs?url", () => ({ default: "/pdf.worker.min.mjs" }));
const getDocumentMock = vi.mocked(getDocument);
const TextLayerMock = vi.mocked(TextLayer);

/** Stand-in for one pdf.js text layer: records what it was built from, and puts one run of text in its container. */
interface FakeTextLayer {
  options: { container: HTMLElement; textContentSource: unknown; viewport: unknown };
  render: ReturnType<typeof vi.fn>;
  cancel: ReturnType<typeof vi.fn>;
}
let layers: FakeTextLayer[] = [];
let textFails = false;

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
    streamTextContent: vi.fn(() => ({ text: "of this page" })),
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
let scrolled = 0; // px the view is scrolled down, as the stubbed layout reports it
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

const scroller = (view: ReturnType<typeof render>) => view.container.querySelector<HTMLElement>(".overflow-auto")!;
const page = (n: number) => document.querySelector<HTMLElement>(`[data-page="${n}"]`)!;
const frame = (n: number) => page(n).firstElementChild as HTMLElement;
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
  scrolled = 0;
  layers = [];
  textFails = false;
  TextLayerMock.mockReset();
  TextLayerMock.mockImplementation(function (options: FakeTextLayer["options"]) {
    const layer: FakeTextLayer = {
      options,
      render: vi.fn(() => {
        options.container.append(document.createElement("span"));
        return textFails ? Promise.reject(new Error("no text")) : Promise.resolve();
      }),
      cancel: vi.fn(),
    };
    layers.push(layer);
    return layer;
  } as unknown as () => TextLayer);
  vi.stubGlobal("ResizeObserver", FakeResizeObserver);
  vi.stubGlobal("IntersectionObserver", FakeIntersectionObserver);
  vi.stubGlobal("devicePixelRatio", 2);
  vi.spyOn(Element.prototype, "clientWidth", "get").mockImplementation(() => width);
  vi.spyOn(Element.prototype, "clientHeight", "get").mockReturnValue(HEIGHT);
  Element.prototype.scrollTo = scrollTo as unknown as Element["scrollTo"];
  // The scroll area starts 100px down the window; page n starts n * PAGE_GAP px down it, less what is scrolled.
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const n = Number((this as HTMLElement).dataset?.page ?? 0);
    return { top: 100 + n * PAGE_GAP - (n ? scrolled : 0) } as DOMRect;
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
    expect(drawn.getViewport).toHaveBeenCalledWith({ scale: 0.5 * 2 }); // the bitmap; the text layer asks for 0.5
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

/** Let the promises a drawing goes through settle. */
async function settle() {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
}

/** Scroll the view down by this many px, as the stubbed layout reports it. */
function scrollDown(view: ReturnType<typeof render>, px: number) {
  scrolled = px;
  fireEvent.scroll(scroller(view));
}

const zoomIn = () => fireEvent.click(screen.getByRole("button", { name: "Zoom in" }));
const zoomOut = () => fireEvent.click(screen.getByRole("button", { name: "Zoom out" }));
const zoomLevel = () => screen.getByRole("button", { name: "Reset zoom" });

describe("when a page cannot be drawn", () => {
  /** A page whose drawing fails. */
  function brokenPage() {
    const broken = fakePage();
    const failure = Promise.reject(new Error("bad page"));
    failure.catch(() => {});
    broken.renderTask.promise = failure;
    return broken;
  }

  async function open(doc: ReturnType<typeof fakeDoc>) {
    const load = loading();
    const view = show();
    layOut();
    await act(async () => load.resolve(doc));
    return view;
  }

  it("says so on that page and offers to try again, leaving the other pages alone", async () => {
    const doc = fakeDoc();
    doc.pages.set(2, brokenPage());
    await open(doc);
    await bring(1, true);
    await bring(2, true);
    await settle();
    expect(within(page(2)).getByRole("alert").textContent).toContain("Could not show this page");
    expect(within(page(2)).getByRole("button", { name: "Try again" })).toBeTruthy();
    expect(within(page(1)).queryByRole("alert")).toBeNull();
    expect(within(page(3)).queryByRole("alert")).toBeNull();
  });

  it("says so when the page cannot be read from the PDF at all", async () => {
    const doc = fakeDoc();
    doc.getPage.mockImplementationOnce(() => Promise.reject(new Error("no such page")));
    await open(doc);
    await bring(2, true);
    await settle();
    expect(within(page(2)).getByRole("alert").textContent).toContain("Could not show this page");
  });

  it("draws the page again when asked to, and takes the message away once that works", async () => {
    const doc = fakeDoc();
    const broken = brokenPage();
    doc.pages.set(1, broken);
    await open(doc);
    await bring(1, true);
    await settle();
    expect(broken.render).toHaveBeenCalledTimes(1);
    broken.renderTask.promise = Promise.resolve();
    fireEvent.click(within(page(1)).getByRole("button", { name: "Try again" }));
    await settle();
    expect(broken.render).toHaveBeenCalledTimes(2);
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("does not call a drawing that was stopped a failure", async () => {
    const doc = fakeDoc();
    const drawing = pending<void>();
    const slow = fakePage();
    slow.renderTask.promise = drawing.promise;
    doc.pages.set(1, slow);
    await open(doc);
    await bring(1, true);
    await bring(1, false);
    await act(async () => drawing.reject(new Error("Rendering cancelled, page 1")));
    await settle();
    expect(screen.queryByRole("alert")).toBeNull();
  });
});

describe("zooming", () => {
  it("offers no controls until the pages are laid out, or when the PDF cannot be opened", async () => {
    const load = loading();
    show();
    expect(screen.queryByRole("button", { name: "Zoom in" })).toBeNull();
    layOut();
    expect(screen.getByRole("button", { name: "Zoom in" })).toBeTruthy();
    await act(async () => load.reject(new Error("Missing PDF")));
    expect(screen.queryByRole("button", { name: "Zoom in" })).toBeNull();
  });

  it("starts at fit-to-width and makes the pages a step larger or smaller", () => {
    loading();
    show();
    layOut();
    expect(zoomLevel().textContent).toBe("100%");
    zoomIn();
    expect(zoomLevel().textContent).toBe("125%");
    expect(px(frame(1)).slice(2)).toEqual([765, 990]);
    zoomOut();
    zoomOut();
    expect(zoomLevel().textContent).toBe("75%");
    expect(px(frame(3)).slice(2)).toEqual([459, 594]);
  });

  it("goes back to fit-to-width when the level is clicked", () => {
    loading();
    show();
    layOut();
    zoomIn();
    zoomIn();
    fireEvent.click(zoomLevel());
    expect(zoomLevel().textContent).toBe("100%");
    expect(px(frame(1)).slice(2)).toEqual([612, 792]);
  });

  it("stops at 50% and at 300%", () => {
    loading();
    show();
    layOut();
    for (let i = 0; i < 10; i++) zoomOut();
    expect(zoomLevel().textContent).toBe("50%");
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Zoom out" }).disabled).toBe(true);
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Zoom in" }).disabled).toBe(false);
    for (let i = 0; i < 10; i++) zoomIn();
    expect(zoomLevel().textContent).toBe("300%");
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Zoom in" }).disabled).toBe(true);
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Zoom out" }).disabled).toBe(false);
  });

  it("draws a near page again at the new size and keeps the highlight on its words", async () => {
    const load = loading();
    show({ key: 1, rects: [[1, 72, 100, 300, 112]] });
    layOut();
    const doc = fakeDoc();
    await act(async () => load.resolve(doc));
    await bring(1, true);
    zoomIn();
    await settle();
    expect(doc.pages.get(1)!.getViewport).toHaveBeenCalledWith({ scale: 1.25 * 2 });
    expect(canvas(1).width).toBe(Math.floor(612 * 2.5 + 0.6));
    expect(px(highlights(1)[0])).toEqual([72 * 1.25 - 2, 100 * 1.25 - 2, 228 * 1.25 + 4, 12 * 1.25 + 4]);
  });

  it("draws at a lower density when a page would need more pixels than a canvas should hold", async () => {
    const load = loading();
    show();
    layOut(1256); // fit-to-width is 2
    const doc = fakeDoc();
    await act(async () => load.resolve(doc));
    await bring(1, true);
    for (let i = 0; i < 10; i++) zoomIn(); // 300%: 3672 x 4752 CSS px, 70 million pixels at this screen's density
    await settle();
    expect(px(frame(1)).slice(2)).toEqual([3672, 4752]);
    const pixels = canvas(1).width * canvas(1).height;
    expect(pixels).toBeLessThan(2 ** 24 * 1.01); // the stand-in page rounds up by a fraction of a pixel
    expect(pixels).toBeGreaterThan(2 ** 24 * 0.98);
  });

  it("keeps the place in the document", () => {
    loading();
    const view = show();
    layOut();
    // 1400px down: page 1 starts 400px above the top of the view, so the top of the view is 400px into page 1
    scrollDown(view, 1400);
    scroller(view).scrollTop = 1400;
    zoomIn();
    // the same spot is 500px into the larger page
    expect(scroller(view).scrollTop).toBeCloseTo(1500);
  });
});

describe("showing and changing the page", () => {
  const box = () => screen.getByRole<HTMLInputElement>("textbox", { name: "Page" });
  const enter = (text: string) => {
    fireEvent.change(box(), { target: { value: text } });
    fireEvent.submit(box().form!);
  };

  it("says which page is in the middle of the view, out of how many", () => {
    loading();
    const view = show();
    layOut();
    expect(box().value).toBe("1");
    expect(screen.getByText("of 3")).toBeTruthy();
    scrollDown(view, 1600); // page 2 starts 400px down the 600px view: the middle is still on page 1
    expect(box().value).toBe("1");
    scrollDown(view, 1800); // page 2 starts 200px down the view
    expect(box().value).toBe("2");
    scrollDown(view, 2900);
    expect(box().value).toBe("3");
    scrollDown(view, 0);
    expect(box().value).toBe("1");
  });

  it("jumps to the top of the page that is entered", () => {
    loading();
    show();
    layOut();
    enter("3");
    // page 3 starts 3000px down the scroll area; it lands a little below the top edge
    expect(scrollTo).toHaveBeenCalledTimes(1);
    expect(scrollTo).toHaveBeenCalledWith({ top: 3 * PAGE_GAP - 8, behavior: "auto" });
  });

  it("takes how far the view is already scrolled into account", () => {
    loading();
    const view = show();
    layOut();
    scrollDown(view, 1800);
    vi.spyOn(scroller(view), "scrollTop", "get").mockReturnValue(1800);
    enter("1");
    expect(scrollTo).toHaveBeenCalledWith({ top: PAGE_GAP - 8, behavior: "auto" });
  });

  it("goes to the nearest page when the number is past either end", () => {
    loading();
    show();
    layOut();
    enter("99");
    expect(scrollTo).toHaveBeenLastCalledWith({ top: 3 * PAGE_GAP - 8, behavior: "auto" });
    enter("0");
    expect(scrollTo).toHaveBeenLastCalledWith({ top: PAGE_GAP - 8, behavior: "auto" });
  });

  it("ignores something that is not a page number and shows the current page again", () => {
    loading();
    show();
    layOut();
    enter("abc");
    expect(scrollTo).not.toHaveBeenCalled();
    expect(box().value).toBe("1");
  });

  it("shows what is being typed until it is entered or the box is left", () => {
    loading();
    show();
    layOut();
    fireEvent.change(box(), { target: { value: "2" } });
    expect(box().value).toBe("2");
    fireEvent.blur(box());
    expect(box().value).toBe("1");
    expect(scrollTo).not.toHaveBeenCalled();
  });
});

describe("making the text selectable", () => {
  const textLayer = (n: number) => page(n).querySelector<HTMLElement>(".textLayer")!;

  async function open() {
    const load = loading();
    show();
    layOut();
    const doc = fakeDoc();
    await act(async () => load.resolve(doc));
    return doc;
  }

  it("lays the page's own text over a near page, at the size the page is shown", async () => {
    const doc = await open();
    expect(layers).toHaveLength(0);
    await bring(1, true);
    expect(layers).toHaveLength(1);
    const first = doc.pages.get(1)!;
    const { container, textContentSource, viewport } = layers[0].options;
    expect(container).toBe(textLayer(1));
    expect(textContentSource).toBe(first.streamTextContent.mock.results[0].value);
    expect(viewport).toEqual(first.getViewport({ scale: 1 })); // CSS px: the screen's density is for the bitmap only
    expect(layers[0].render).toHaveBeenCalledTimes(1);
    expect(frame(1).style.getPropertyValue("--total-scale-factor")).toBe("1");
  });

  it("takes the text away again when the page is far", async () => {
    await open();
    await bring(1, true);
    expect(textLayer(1).childElementCount).toBe(1);
    await bring(1, false);
    expect(layers[0].cancel).toHaveBeenCalledTimes(1);
    expect(textLayer(1).childElementCount).toBe(0);
  });

  it("lays the text out again at the new size when the zoom changes", async () => {
    const doc = await open();
    await bring(1, true);
    zoomIn();
    await settle();
    expect(layers).toHaveLength(2);
    expect(layers[0].cancel).toHaveBeenCalledTimes(1);
    expect(layers[1].options.viewport).toEqual(doc.pages.get(1)!.getViewport({ scale: 1.25 }));
    expect(textLayer(1).childElementCount).toBe(1);
    expect(frame(1).style.getPropertyValue("--total-scale-factor")).toBe("1.25");
  });

  it("still shows the page when its text cannot be laid out", async () => {
    textFails = true;
    const doc = await open();
    await bring(1, true);
    await settle();
    expect(doc.pages.get(1)!.render).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("alert")).toBeNull();
  });
});
