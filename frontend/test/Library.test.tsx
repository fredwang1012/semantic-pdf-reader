// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import Library from "../src/Library";
import { ApiError, deleteDoc, uploadDoc, type DocMeta } from "../src/api";

vi.mock("../src/api", async (original) => ({
  ...(await original<typeof import("../src/api")>()),
  uploadDoc: vi.fn(),
  deleteDoc: vi.fn(),
}));
const uploadMock = vi.mocked(uploadDoc);
const deleteMock = vi.mocked(deleteDoc);

const paper: DocMeta = {
  id: "d1",
  title: "Neural Programmer-Interpreters",
  filename: "npi.pdf",
  pages: 13,
  chunks: 93,
  page_sizes: [[612, 792]],
  embedded: true,
  added: 2,
};
const note: DocMeta = { ...paper, id: "d2", title: "notes", filename: "notes.pdf", pages: 1, embedded: false, added: 1 };

const handlers = { onSelect: vi.fn(), onUploaded: vi.fn(), onDeleted: vi.fn() };

function show(docs: DocMeta[] = [], loading = false) {
  return render(<Library docs={docs} loading={loading} currentId={null} {...handlers} />);
}

const pdf = (name = "a.pdf") => new File(["%PDF"], name, { type: "application/pdf" });

function pick(view: ReturnType<typeof show>, file: File) {
  fireEvent.change(view.container.querySelector('input[type="file"]')!, { target: { files: [file] } });
}

/** What a drag event carries when files are dragged in from outside the browser. */
const dragged = (...files: File[]) => ({ dataTransfer: { types: ["Files"], files } });

/** A promise that the test settles by hand, to look at the screen while a request is still running. */
function pending<T>() {
  let resolve: (value: T) => void = () => {};
  const promise = new Promise<T>((r) => (resolve = r));
  return { promise, resolve };
}

beforeEach(() => {
  uploadMock.mockReset();
  deleteMock.mockReset();
  Object.values(handlers).forEach((h) => h.mockReset());
});
afterEach(cleanup);

describe("the list", () => {
  it("shows each PDF's title, page count and whether it has semantic search", () => {
    show([paper, note]);
    const items = screen.getAllByRole("listitem");
    expect(items).toHaveLength(2);
    expect(items[0].textContent).toContain("Neural Programmer-Interpreters");
    expect(items[0].textContent).toContain("13 pages · semantic");
    expect(items[1].textContent).toContain("notes");
    expect(items[1].textContent).toContain("1 page · keyword only");
  });

  it("says how to add a PDF when the library is empty, but not while it is still loading", () => {
    const view = show([], true);
    expect(screen.queryByText("Drop a PDF here to add it")).toBeNull();
    view.rerender(<Library docs={[]} loading={false} currentId={null} {...handlers} />);
    expect(screen.getByText("Drop a PDF here to add it")).toBeTruthy();
    view.rerender(<Library docs={[paper]} loading={false} currentId={null} {...handlers} />);
    expect(screen.queryByText("Drop a PDF here to add it")).toBeNull();
  });

  it("selects the PDF that is clicked", () => {
    show([paper, note]);
    fireEvent.click(screen.getByText("notes"));
    expect(handlers.onSelect).toHaveBeenCalledTimes(1);
    expect(handlers.onSelect).toHaveBeenCalledWith("d2");
  });
});

describe("uploading with the button", () => {
  it("says which file is uploading, locks the button, then hands the new document on", async () => {
    const request = pending<DocMeta>();
    uploadMock.mockReturnValue(request.promise);
    const view = show();
    const file = pdf("npi.pdf");
    pick(view, file);
    expect(uploadMock).toHaveBeenCalledWith(file);
    expect(screen.getByText("Uploading npi.pdf…")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Upload PDF" })).toHaveProperty("disabled", true);
    expect(handlers.onUploaded).not.toHaveBeenCalled();
    request.resolve(paper);
    await waitFor(() => expect(handlers.onUploaded).toHaveBeenCalledWith(paper));
    expect(screen.queryByText("Uploading npi.pdf…")).toBeNull();
    expect(screen.getByRole("button", { name: "Upload PDF" })).toHaveProperty("disabled", false);
  });

  it("does nothing when the file picker is closed without a file", () => {
    const view = show();
    fireEvent.change(view.container.querySelector('input[type="file"]')!, { target: { files: [] } });
    expect(uploadMock).not.toHaveBeenCalled();
  });

  it("shows the server's reason when the upload is refused, and clears it on the next try", async () => {
    uploadMock.mockRejectedValueOnce(new ApiError(422, "no text layer found (a scanned PDF?)"));
    const view = show();
    pick(view, pdf("scan.pdf"));
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("no text layer found (a scanned PDF?)"));
    expect(handlers.onUploaded).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Upload PDF" })).toHaveProperty("disabled", false);

    uploadMock.mockResolvedValue(paper);
    pick(view, pdf());
    expect(screen.queryByRole("alert")).toBeNull();
    await waitFor(() => expect(handlers.onUploaded).toHaveBeenCalledWith(paper));
  });

  it("gives a plain message for a failure that is not from the server", async () => {
    uploadMock.mockRejectedValue(new TypeError("Failed to fetch"));
    const view = show();
    pick(view, pdf());
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("Something went wrong"));
  });
});

describe("uploading by dropping a file on the page", () => {
  it("uploads a PDF dropped anywhere, and stops the browser from opening it", async () => {
    uploadMock.mockResolvedValue(paper);
    show();
    const file = pdf("Paper.PDF");
    const notCancelled = fireEvent.drop(window, dragged(new File(["x"], "cover.png"), file));
    expect(notCancelled).toBe(false); // preventDefault was called
    expect(uploadMock).toHaveBeenCalledTimes(1);
    expect(uploadMock).toHaveBeenCalledWith(file);
    await waitFor(() => expect(handlers.onUploaded).toHaveBeenCalledWith(paper));
  });

  it("asks for a PDF when something else is dropped", () => {
    show();
    fireEvent.drop(window, dragged(new File(["x"], "cover.png")));
    expect(uploadMock).not.toHaveBeenCalled();
    expect(screen.getByRole("alert").textContent).toBe("Drop a PDF file");
  });

  it("ignores a drop while another upload is still running", async () => {
    const request = pending<DocMeta>();
    uploadMock.mockReturnValue(request.promise);
    const view = show();
    pick(view, pdf("first.pdf"));
    fireEvent.drop(window, dragged(pdf("second.pdf")));
    expect(uploadMock).toHaveBeenCalledTimes(1);
    expect(screen.getByText("Uploading first.pdf…")).toBeTruthy();
    request.resolve(paper);
    await waitFor(() => expect(handlers.onUploaded).toHaveBeenCalledTimes(1));
  });

  it("marks the sidebar while a file is dragged over the page, counting nested elements", () => {
    show();
    const sidebar = screen.getByRole("complementary");
    const plain = sidebar.className;
    expect(fireEvent.dragEnter(window, dragged())).toBe(false);
    expect(sidebar.className).not.toBe(plain);
    expect(fireEvent.dragOver(window, dragged())).toBe(false); // or the drop would never be delivered
    fireEvent.dragEnter(window, dragged()); // the pointer moves onto a child element
    fireEvent.dragLeave(window, dragged());
    expect(sidebar.className).not.toBe(plain);
    fireEvent.dragLeave(window, dragged()); // and now off the page
    expect(sidebar.className).toBe(plain);
  });

  it("clears the mark when the file is dropped", () => {
    show();
    const sidebar = screen.getByRole("complementary");
    const plain = sidebar.className;
    fireEvent.dragEnter(window, dragged());
    fireEvent.dragEnter(window, dragged());
    fireEvent.drop(window, dragged(new File(["x"], "cover.png")));
    expect(sidebar.className).toBe(plain);
  });

  it("leaves other drags alone, such as selected text", () => {
    show();
    const text = { dataTransfer: { types: ["text/plain"], files: [] } };
    const sidebar = screen.getByRole("complementary");
    const plain = sidebar.className;
    expect(fireEvent.dragEnter(window, text)).toBe(true);
    expect(fireEvent.dragOver(window, text)).toBe(true);
    expect(fireEvent.drop(window, text)).toBe(true);
    expect(sidebar.className).toBe(plain);
    expect(uploadMock).not.toHaveBeenCalled();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("stops listening for drops once it is gone", () => {
    const view = show();
    view.unmount();
    expect(fireEvent.drop(window, dragged(pdf()))).toBe(true);
    expect(uploadMock).not.toHaveBeenCalled();
  });
});

describe("removing a PDF", () => {
  it("asks first, and deletes only after the confirmation", async () => {
    deleteMock.mockResolvedValue(undefined);
    show([paper]);
    expect(screen.queryByRole("button", { name: "Delete" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Remove" }));
    expect(deleteMock).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "Remove" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    expect(deleteMock).toHaveBeenCalledWith("d1");
    await waitFor(() => expect(handlers.onDeleted).toHaveBeenCalledWith("d1"));
  });

  it("asks about one PDF at a time", () => {
    show([paper, note]);
    const [first, second] = screen.getAllByRole("button", { name: "Remove" });
    fireEvent.click(first);
    expect(screen.getAllByRole("button", { name: "Delete" })).toHaveLength(1);
    expect(screen.getAllByRole("listitem")[0].textContent).toContain("Delete");
    fireEvent.click(second);
    expect(screen.getAllByRole("button", { name: "Delete" })).toHaveLength(1);
    expect(screen.getAllByRole("listitem")[1].textContent).toContain("Delete");
  });

  it("keeps the PDF when the confirmation is cancelled", () => {
    show([paper]);
    fireEvent.click(screen.getByRole("button", { name: "Remove" }));
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(deleteMock).not.toHaveBeenCalled();
    expect(handlers.onDeleted).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Remove" })).toBeTruthy();
  });

  it("says why and keeps the PDF when the delete fails", async () => {
    deleteMock.mockRejectedValue(new ApiError(404, "no such document"));
    show([paper]);
    fireEvent.click(screen.getByRole("button", { name: "Remove" }));
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("no such document"));
    expect(handlers.onDeleted).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Remove" })).toBeTruthy();
  });
});
