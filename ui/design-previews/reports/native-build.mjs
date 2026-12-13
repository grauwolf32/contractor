import { resolve } from "node:path";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { build } from "vite";
import react from "@vitejs/plugin-react";
const root = resolve("../.local/reports-study");
const outDir = resolve(root, "od-bundle");
await build({
  configFile: false,
  plugins: [react()],
  logLevel: "error",
  define: { "process.env.NODE_ENV": '"production"' },
  publicDir: false,
  build: {
    outDir,
    emptyOutDir: true,
    lib: {
      entry: resolve("design-previews/reports/native.tsx"),
      name: "ReportsDesign",
      formats: ["iife"],
      fileName: () => "preview.js",
      cssFileName: "preview",
    },
    cssCodeSplit: false,
  },
});
const css = await readFile(resolve(outDir, "preview.css"), "utf8");
const script = await readFile(resolve(outDir, "preview.js"), "utf8");
await mkdir(resolve(root, "native"), { recursive: true });
await writeFile(
  resolve(root, "native/index.html"),
  `<!doctype html>
<html lang="en" data-theme="dark"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reports · Open Design</title>
<style>${css}
.od-toolbar{display:flex;gap:8px;align-items:center;font-size:12px;background:var(--surface);padding:10px 16px;height:52px}.od-toolbar b{margin-right:auto}.od-toolbar select{border:1px solid var(--line);border-radius:8px;padding:5px;color:var(--text);background:var(--background)}:root{--shell-topbar-height:52px}
</style></head>
<body><div id="root"></div><script>${script.replaceAll("</script", "<\\/script")}</script></body></html>`,
);
