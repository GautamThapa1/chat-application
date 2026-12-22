// The only file that touches pdf.js. Loaded when a PDF is first opened, so the
// rest of the app does not carry it. The "legacy" build also runs on older phones.
import { AnnotationMode, GlobalWorkerOptions, getDocument } from "pdfjs-dist/legacy/build/pdf.min.mjs";
import workerUrl from "pdfjs-dist/legacy/build/pdf.worker.min.mjs?url";

GlobalWorkerOptions.workerSrc = workerUrl;

const ASSETS = new URL(`${import.meta.env.BASE_URL}pdfjs/`, window.location.origin).href; // vite.config.js
const MAX_CANVAS_PIXELS = 12_000_000; // phones refuse larger ones

/** Open a PDF (a Blob). Only its pages are drawn: no links, forms or scripts. */
export async function openPdf(file) {
  const task = getDocument({
    data: new Uint8Array(await file.arrayBuffer()),
    cMapUrl: `${ASSETS}cmaps/`,
    standardFontDataUrl: `${ASSETS}standard_fonts/`,
    wasmUrl: `${ASSETS}wasm/`,
    iccUrl: `${ASSETS}iccs/`,
    enableXfa: false,
  });
  const close = () => void task.destroy();
  try {
    const pdf = await task.promise;
    const loaded = await Promise.all(Array.from({ length: pdf.numPages }, (_, i) => pdf.getPage(i + 1)));
    return {
      pages: loaded.map((page) => {
        const { width, height } = page.getViewport({ scale: 1 });
        return { width, height };
      }),
      /** Draw page `number` (from 1) `width` CSS pixels wide: {done, cancel}. */
      draw(number, canvas, width) {
        const page = loaded[number - 1];
        const base = page.getViewport({ scale: 1 });
        const wanted = (width / base.width) * Math.min(window.devicePixelRatio || 1, 2);
        const most = Math.sqrt(MAX_CANVAS_PIXELS / (base.width * base.height));
        const viewport = page.getViewport({ scale: Math.min(wanted, most) });
        canvas.width = Math.floor(viewport.width);
        canvas.height = Math.floor(viewport.height);
        const drawing = page.render({ canvas, viewport, annotationMode: AnnotationMode.DISABLE });
        return { done: drawing.promise, cancel: () => drawing.cancel() };
      },
      close,
    };
  } catch (error) {
    close();
    throw error;
  }
}
