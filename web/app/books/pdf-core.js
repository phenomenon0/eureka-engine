// pdf-core.js (BOOKS): the reader's PDF text extractor, loaded at runtime by src/app/books/import/pdf.ts with a module
// <script> so pdf.js stays out of the app's one classic bundle. pdf.js is vendored into ./vendor/ by
// scripts/books-vendor.mjs (npm run books:vendor; the build runs it). Returns positioned text items per page and the
// outline (title → page index); src/app/books/import/pdf.ts rebuilds the paragraphs. Nothing leaves the tab.
import * as pdfjs from "./vendor/pdf.min.mjs";

pdfjs.GlobalWorkerOptions.workerSrc = new URL("./vendor/pdf.worker.min.mjs", import.meta.url).href;

async function pageOf(doc, dest) {
  try {
    const d = typeof dest === "string" ? await doc.getDestination(dest) : dest;
    if (!Array.isArray(d) || d[0] == null) return -1;
    return typeof d[0] === "number" ? d[0] : await doc.getPageIndex(d[0]);
  } catch { return -1; }
}

async function outlineOf(doc) {
  const out = [];
  const walk = async (items, depth) => {
    for (const it of items ?? []) {
      const page = await pageOf(doc, it.dest);
      if (page >= 0 && it.title?.trim()) out.push({ title: it.title.trim(), page, depth });
      if (depth < 3) await walk(it.items, depth + 1);
    }
  };
  await walk(await doc.getOutline().catch(() => null), 0);
  return out;
}

/** Page 1 drawn COVER_PX tall as a JPEG (the shelf's cover; the app downsizes it again); null when it can't be drawn here. */
const COVER_PX = 600;
async function coverOf(doc) {
  try {
    const page = await doc.getPage(1);
    const base = page.getViewport({ scale: 1 });
    const viewport = page.getViewport({ scale: COVER_PX / Math.max(1, base.height) });
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(viewport.width)); canvas.height = Math.max(1, Math.round(viewport.height));
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, canvas.width, canvas.height);
    await page.render({ canvasContext: ctx, viewport }).promise;
    const blob = await new Promise(r => canvas.toBlob(r, "image/jpeg", 0.85));
    page.cleanup();
    return blob ? { bytes: new Uint8Array(await blob.arrayBuffer()), mime: "image/jpeg" } : null;
  } catch { return null; }
}

/** bytes (Uint8Array) → { title, author, pages: [{ width, height, items: [{ str, x, y, h, w }] }], outline: [{ title, page, depth }], cover? } */
async function extract(bytes) {
  const doc = await pdfjs.getDocument({ data: bytes, isEvalSupported: false }).promise;
  try {
    const info = (await doc.getMetadata().catch(() => null))?.info ?? {};
    const pages = [];
    for (let i = 1; i <= doc.numPages; i++) {
      const page = await doc.getPage(i);
      const vp = page.getViewport({ scale: 1 });
      const tc = await page.getTextContent();
      const items = [];
      for (const it of tc.items) {
        if (typeof it.str !== "string" || !it.str) continue;
        const [a, b, c, d, e, f] = it.transform;
        items.push({ str: it.str, x: e, y: f, h: it.height || Math.hypot(c, d) || Math.hypot(a, b), w: it.width });
      }
      pages.push({ width: vp.width, height: vp.height, items });
      page.cleanup();
    }
    const cover = await coverOf(doc);
    return { title: String(info.Title ?? "").trim(), author: String(info.Author ?? "").trim(), pages, outline: await outlineOf(doc), ...(cover ? { cover } : {}) };
  } finally {
    void doc.destroy();
  }
}

globalThis.__bendPdfCore = { extract };
