// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import SearchPanel, { type Scope } from "../src/SearchPanel";
import {
  ApiError,
  searchDoc,
  searchLibrary,
  type DocMeta,
  type DocSearch,
  type LibrarySearch,
  type Rect,
  type SearchResult,
} from "../src/api";

vi.mock("../src/api", async (original) => ({
  ...(await original<typeof import("../src/api")>()),
  searchDoc: vi.fn(),
  searchLibrary: vi.fn(),
}));
const docMock = vi.mocked(searchDoc);
const libraryMock = vi.mocked(searchLibrary);

const NOTES: DocMeta = {
  id: "d1",
  title: "notes",
  filename: "notes.pdf",
  pages: 2,
  chunks: 4,
  page_sizes: [[612, 792]],
  embedded: false,
  added: 2,
};
const PAPER: DocMeta = { ...NOTES, id: "d2", title: "Adam: A Method", filename: "adam.pdf", embedded: true, added: 1 };

const rect = (page: number): Rect => [page, 72, 100, 300, 112];
const hit = (id: string, page: number, text: string): SearchResult => ({ id, page, text, rects: [rect(page)], score: 1 });

const AVERAGES = hit("c1", 2, "Adam keeps running averages.");
const BIAS = hit("c2", 5, "The bias correction matters early on.");
const RATE = hit("c3", 7, "A step size of 0.001 is the default for Adam.");

const found = (...results: SearchResult[]): DocSearch => ({ mode: "bm25", terms: ["adam"], results });

const BLANK: DocMeta = { ...NOTES, id: "d3", title: "blank form", filename: "form.pdf", added: 0 };

const onOpen = vi.fn();

interface HarnessProps {
  docs?: DocMeta[];
  currentId?: string | null;
  loading?: boolean;
  start?: Scope;
}

/** The panel with the scope kept in state, as App keeps it. */
function Harness({ docs = [NOTES, PAPER, BLANK], currentId = "d1", loading = false, start = "doc" }: HarnessProps) {
  const [scope, setScope] = useState<Scope>(start);
  return (
    <SearchPanel docs={docs} loading={loading} currentId={currentId} scope={scope} onScope={setScope} onOpen={onOpen}>
      <p>the viewer</p>
    </SearchPanel>
  );
}

const box = () => screen.getByLabelText("Search") as HTMLInputElement;
const results = () => screen.getByRole("region", { name: "Results" });
const rows = () => [...results().querySelectorAll("li button")];
const selectedRow = () => rows().findIndex((b) => b.getAttribute("aria-current") === "true");

function type(query: string) {
  fireEvent.change(box(), { target: { value: query } });
}
function press(key: string) {
  return fireEvent.keyDown(box(), { key });
}
async function search(query: string) {
  type(query);
  press("Enter");
  await waitFor(() => expect(results().textContent).not.toContain("Searching…"));
}

/** A promise that the test settles by hand, to control the order in which two requests finish. */
function pending<T>() {
  let resolve: (value: T) => void = () => {};
  const promise = new Promise<T>((r) => (resolve = r));
  return { promise, resolve };
}

beforeEach(() => {
  docMock.mockReset();
  libraryMock.mockReset();
  onOpen.mockReset();
  Element.prototype.scrollIntoView = vi.fn(); // jsdom has none
});
afterEach(cleanup);

describe("before a search", () => {
  it("says what is missing and locks the box until a PDF is open", () => {
    const view = render(<Harness docs={[]} currentId={null} loading />);
    expect(box().disabled).toBe(true);
    expect(box().placeholder).toBe("Loading…");
    expect(results().textContent).toBe("Loading…");

    view.rerender(<Harness docs={[]} currentId={null} />);
    expect(box().disabled).toBe(true);
    expect(box().placeholder).toBe("Upload a PDF to start");
    expect(results().textContent).toBe("Upload a PDF to start");

    view.rerender(<Harness currentId={null} />);
    expect(box().disabled).toBe(true);
    expect(box().placeholder).toBe("Pick a PDF");
    expect(results().textContent).toBe("Pick a PDF");

    view.rerender(<Harness />);
    expect(box().disabled).toBe(false);
    expect(results().textContent).toBe("Type a query and press Enter");
    expect(screen.getByText("the viewer")).toBeTruthy();
  });

  it("can search the whole library with no PDF open", async () => {
    libraryMock.mockResolvedValue({ terms: ["adam"], groups: [] });
    render(<Harness currentId={null} start="library" />);
    expect(box().disabled).toBe(false);
    await search("adam");
    expect(libraryMock).toHaveBeenCalledWith("adam");
  });

  it("does not search for an empty query", () => {
    render(<Harness />);
    type("   ");
    press("Enter");
    expect(docMock).not.toHaveBeenCalled();
  });

  it("shows which scope is on, and asks for the other when its button is clicked", () => {
    render(<Harness />);
    const [one, all] = ["This PDF", "All PDFs"].map((name) => screen.getByRole("button", { name }));
    expect(one.getAttribute("aria-pressed")).toBe("true");
    expect(all.getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(all);
    expect(one.getAttribute("aria-pressed")).toBe("false");
    expect(all.getAttribute("aria-pressed")).toBe("true");
  });
});

describe("searching one PDF", () => {
  it("asks for ten results from the open PDF and lists them with the query words marked", async () => {
    const request = pending<DocSearch>();
    docMock.mockReturnValue(request.promise);
    render(<Harness />);
    type("  adam ");
    press("Enter");
    expect(docMock).toHaveBeenCalledWith("d1", "adam", 10);
    expect(results().textContent).toBe("Searching…");
    request.resolve(found(AVERAGES, RATE));
    await waitFor(() => expect(rows()).toHaveLength(2));
    expect(results().textContent).toContain("2 results · bm25");
    expect(rows()[0].textContent).toBe("Page 2Adam keeps running averages.");
    expect(rows()[1].textContent).toContain("Page 7");
    expect([...results().querySelectorAll("strong")].map((s) => s.textContent)).toEqual(["Adam", "Adam"]);
    expect(results().querySelector("h2")).toBeNull(); // no document heading for a single PDF
  });

  it("counts a single result in the singular and names the search mode", async () => {
    docMock.mockResolvedValue({ ...found(AVERAGES), mode: "hybrid" });
    render(<Harness />);
    await search("adam");
    expect(results().textContent).toContain("1 result · hybrid");
  });

  it("opens the result that is clicked at its lines", async () => {
    docMock.mockResolvedValue(found(AVERAGES, RATE));
    render(<Harness />);
    await search("adam");
    expect(selectedRow()).toBe(0);
    fireEvent.click(rows()[1]);
    expect(onOpen).toHaveBeenCalledTimes(1);
    expect(onOpen).toHaveBeenCalledWith("d1", [rect(7)]);
    expect(selectedRow()).toBe(1);
  });

  it("says so when nothing matches", async () => {
    docMock.mockResolvedValue(found());
    render(<Harness />);
    await search("zebra");
    expect(results().textContent).toBe("No matches");
  });

  it("shows the server's reason when a search fails, in place of the earlier results", async () => {
    docMock.mockResolvedValueOnce(found(AVERAGES));
    render(<Harness />);
    await search("adam");
    docMock.mockRejectedValueOnce(new ApiError(404, "no such document"));
    await search("bias");
    expect(screen.getByRole("alert").textContent).toBe("no such document");
    expect(rows()).toHaveLength(0);

    docMock.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    await search("rate");
    expect(screen.getByRole("alert").textContent).toBe("Search failed");

    docMock.mockResolvedValueOnce(found(AVERAGES));
    await search("adam");
    expect(screen.queryByRole("alert")).toBeNull();
    expect(rows()).toHaveLength(1);
  });

  it("keeps the answer to the latest query when an older one comes back late", async () => {
    const slow = pending<DocSearch>();
    const fast = pending<DocSearch>();
    docMock.mockReturnValueOnce(slow.promise).mockReturnValueOnce(fast.promise);
    render(<Harness />);
    type("adam");
    press("Enter");
    type("bias");
    press("Enter");
    expect(docMock).toHaveBeenCalledTimes(2);
    fast.resolve({ ...found(BIAS), terms: ["bias"] });
    await waitFor(() => expect(rows()).toHaveLength(1));
    await act(async () => slow.resolve(found(AVERAGES, RATE)));
    expect(rows()).toHaveLength(1);
    expect(rows()[0].textContent).toContain("bias correction");
    expect(results().textContent).not.toContain("Searching…");
  });

  it("keeps saying it is searching when an older query finishes before the latest one", async () => {
    const first = pending<DocSearch>();
    const second = pending<DocSearch>();
    docMock.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise);
    render(<Harness />);
    type("adam");
    press("Enter");
    type("bias");
    press("Enter");
    await act(async () => first.resolve(found(AVERAGES, RATE)));
    expect(results().textContent).toBe("Searching…");
    await act(async () => second.resolve({ ...found(BIAS), terms: ["bias"] }));
    expect(rows()).toHaveLength(1);
    expect(results().textContent).not.toContain("Searching…");
  });
});

describe("the keyboard", () => {
  it("opens the selected result on Enter when the query has not changed, and searches again when it has", async () => {
    docMock.mockResolvedValue(found(AVERAGES, RATE));
    render(<Harness />);
    await search("adam");
    expect(docMock).toHaveBeenCalledTimes(1);
    press("Enter");
    expect(docMock).toHaveBeenCalledTimes(1);
    expect(onOpen).toHaveBeenCalledWith("d1", [rect(2)]);

    type("adam optimizer");
    press("Enter");
    expect(docMock).toHaveBeenCalledTimes(2);
    expect(docMock).toHaveBeenLastCalledWith("d1", "adam optimizer", 10);
    expect(onOpen).toHaveBeenCalledTimes(1);
  });

  it("searches again on Enter when the last search found nothing", async () => {
    docMock.mockResolvedValue(found());
    render(<Harness />);
    await search("zebra");
    press("Enter");
    expect(docMock).toHaveBeenCalledTimes(2);
    expect(onOpen).not.toHaveBeenCalled();
  });

  it("moves the selection with the arrow keys, stopping at either end, and Enter opens it", async () => {
    docMock.mockResolvedValue(found(AVERAGES, BIAS, RATE));
    render(<Harness />);
    await search("adam");
    expect(selectedRow()).toBe(0);
    press("ArrowUp");
    expect(selectedRow()).toBe(0);
    expect(press("ArrowDown")).toBe(false); // the caret stays where it is in the box
    expect(selectedRow()).toBe(1);
    press("ArrowDown");
    press("ArrowDown");
    expect(selectedRow()).toBe(2);
    press("ArrowUp");
    expect(selectedRow()).toBe(1);
    press("Enter");
    expect(onOpen).toHaveBeenCalledWith("d1", [rect(5)]);
  });

  it("scrolls the selected result into view", async () => {
    docMock.mockResolvedValue(found(AVERAGES, BIAS));
    render(<Harness />);
    await search("adam");
    const scrolled = vi.mocked(Element.prototype.scrollIntoView);
    scrolled.mockClear();
    press("ArrowDown");
    expect(scrolled).toHaveBeenCalledTimes(1);
    expect(scrolled.mock.contexts[0]).toBe(rows()[1]);
  });

  it("starts a new search with the first result selected", async () => {
    docMock.mockResolvedValue(found(AVERAGES, BIAS));
    render(<Harness />);
    await search("adam");
    press("ArrowDown");
    expect(selectedRow()).toBe(1);
    await search("adam bias");
    expect(selectedRow()).toBe(0);
  });

  it("focuses the box when / is pressed, but not while typing in a field, and Escape leaves it", () => {
    render(
      <>
        <input aria-label="Other" />
        <Harness />
      </>,
    );
    expect(document.activeElement).not.toBe(box());
    expect(fireEvent.keyDown(document.body, { key: "/" })).toBe(false); // the "/" is not typed anywhere
    expect(document.activeElement).toBe(box());
    press("Escape");
    expect(document.activeElement).not.toBe(box());

    const other = screen.getByLabelText("Other");
    other.focus();
    expect(fireEvent.keyDown(other, { key: "/" })).toBe(true);
    expect(document.activeElement).toBe(other);
  });
});

describe("searching the whole library", () => {
  const library = (): LibrarySearch => ({
    terms: ["adam"],
    groups: [
      { doc: PAPER, mode: "hybrid", results: [RATE, BIAS] },
      { doc: BLANK, mode: "hybrid", results: [] },
      { doc: NOTES, mode: "bm25", results: [AVERAGES] },
    ],
  });

  it("groups the results under each PDF's title and leaves out PDFs with none", async () => {
    libraryMock.mockResolvedValue(library());
    render(<Harness start="library" />);
    await search("adam");
    expect(libraryMock).toHaveBeenCalledWith("adam");
    expect(docMock).not.toHaveBeenCalled();
    expect([...results().querySelectorAll("h2")].map((h) => h.textContent)).toEqual(["Adam: A Method", "notes"]);
    expect(rows()).toHaveLength(3);
    expect(results().textContent).toContain("3 results · bm25"); // one PDF has no embeddings
  });

  it("calls the search hybrid only when every PDF was searched that way", async () => {
    const all = library();
    all.groups[2].mode = "hybrid";
    libraryMock.mockResolvedValue(all);
    render(<Harness start="library" />);
    await search("adam");
    expect(results().textContent).toContain("3 results · hybrid");
  });

  it("opens a result in the PDF it came from, and the arrow keys run across the groups", async () => {
    libraryMock.mockResolvedValue(library());
    render(<Harness start="library" />);
    await search("adam");
    fireEvent.click(rows()[1]);
    expect(onOpen).toHaveBeenLastCalledWith("d2", [rect(5)]);
    press("ArrowDown");
    expect(selectedRow()).toBe(2);
    press("Enter");
    expect(onOpen).toHaveBeenLastCalledWith("d1", [rect(2)]);
  });

  it("drops the results of a PDF that has since been deleted", async () => {
    libraryMock.mockResolvedValue(library());
    const view = render(<Harness start="library" />);
    await search("adam");
    view.rerender(<Harness docs={[NOTES]} start="library" />);
    expect([...results().querySelectorAll("h2")].map((h) => h.textContent)).toEqual(["notes"]);
    expect(rows()).toHaveLength(1);
    expect(results().textContent).toContain("1 result");
    fireEvent.click(rows()[0]);
    expect(onOpen).toHaveBeenCalledWith("d1", [rect(2)]);
  });
});

describe("results belong to what was searched", () => {
  it("clears them when the scope changes", async () => {
    docMock.mockResolvedValue(found(AVERAGES));
    render(<Harness />);
    await search("adam");
    fireEvent.click(screen.getByRole("button", { name: "All PDFs" }));
    expect(rows()).toHaveLength(0);
    expect(results().textContent).toBe("Type a query and press Enter");
    expect(box().value).toBe("adam"); // the query stays, ready to run in the new scope
  });

  it("clears them when another PDF is opened", async () => {
    docMock.mockResolvedValue(found(AVERAGES));
    const view = render(<Harness />);
    await search("adam");
    view.rerender(<Harness currentId="d2" />);
    expect(rows()).toHaveLength(0);
    press("Enter");
    expect(docMock).toHaveBeenLastCalledWith("d2", "adam", 10);
  });

  it("keeps library results when another PDF is opened", async () => {
    libraryMock.mockResolvedValue({ terms: ["adam"], groups: [{ doc: PAPER, mode: "hybrid", results: [RATE] }] });
    const view = render(<Harness start="library" />);
    await search("adam");
    view.rerender(<Harness currentId="d2" start="library" />);
    expect(rows()).toHaveLength(1);
  });

  it("drops an answer that arrives after the scope changed", async () => {
    const request = pending<DocSearch>();
    docMock.mockReturnValue(request.promise);
    render(<Harness />);
    type("adam");
    press("Enter");
    fireEvent.click(screen.getByRole("button", { name: "All PDFs" }));
    expect(results().textContent).toBe("Type a query and press Enter"); // no longer "Searching…"
    await act(async () => request.resolve(found(AVERAGES)));
    expect(rows()).toHaveLength(0);
    expect(results().textContent).toBe("Type a query and press Enter");
  });
});
