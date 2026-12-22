import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { fileURLToPath } from "node:url";

// In development the Vite server (port 5173) forwards API and WebSocket
// traffic to FastAPI on port 8000, so cookies stay same-origin.
const backend = process.env.BACKEND_URL || "http://localhost:8000";

// What pdf.js fetches for some PDFs (fonts that are not embedded, Asian text,
// some image kinds), served from our own /pdfjs/, never a CDN.
const PDFJS = fileURLToPath(new URL("./node_modules/pdfjs-dist/", import.meta.url));
const PDFJS_FOLDERS = ["cmaps", "standard_fonts", "wasm", "iccs"];

const pdfjsAssets = {
  name: "pdfjs-assets",
  generateBundle() {
    for (const folder of PDFJS_FOLDERS) {
      for (const name of readdirSync(`${PDFJS}${folder}`)) {
        this.emitFile({ type: "asset", fileName: `pdfjs/${folder}/${name}`,
          source: readFileSync(`${PDFJS}${folder}/${name}`) });
      }
    }
  },
  configureServer(server) {
    server.middlewares.use("/pdfjs", (request, response, next) => {
      const [, folder, name] = /^\/(\w+)\/([\w.-]+)$/.exec(request.url.split("?")[0]) || [];
      const path = `${PDFJS}${folder}/${name}`;
      if (!PDFJS_FOLDERS.includes(folder) || !existsSync(path)) return next();
      if (name.endsWith(".wasm")) response.setHeader("Content-Type", "application/wasm");
      return response.end(readFileSync(path));
    });
  },
};

export default defineConfig({
  plugins: [react(), pdfjsAssets],
  server: {
    proxy: {
      "/api": backend,
      "/ws": { target: backend, ws: true },
    },
  },
  build: { outDir: "dist", emptyOutDir: true },
  test: {
    environment: "jsdom",
    restoreMocks: true,
  },
});
