import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, resolve } from "node:path";
const root = resolve("../.local/reports-study/site");
const types = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript",
  ".css": "text/css",
  ".woff2": "font/woff2",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".wasm": "application/wasm",
};
export function preview(port = 17590) {
  return createServer(async (req, res) => {
    const path = (req.url ?? "").split("?")[0];
    const file =
      path === "/"
        ? "design-previews/reports/index.html"
        : /^\/assets\/[\w.-]+$/.test(path)
          ? path.slice(1)
          : /^\/(projects|reports|checks|issues|runs)(\/[\w.-]+)*\/?$/.test(
                path,
              )
            ? "index.html"
            : null;
    if (!file || !["GET", "HEAD"].includes(req.method)) {
      res.writeHead(404).end();
      return;
    }
    try {
      const body = await readFile(resolve(root, file));
      res.writeHead(200, {
        "Content-Type": types[extname(file)] ?? "application/octet-stream",
        "Cache-Control": "no-store",
        "Content-Security-Policy":
          "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'none'; form-action 'none'; base-uri 'none'",
      });
      res.end(body);
    } catch {
      res.writeHead(404).end();
    }
  }).listen(port, "127.0.0.1");
}
if (import.meta.main) preview();
