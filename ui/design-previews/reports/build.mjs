import { resolve } from "node:path";
import { build } from "vite";
await build({
  configFile: "vite.config.ts",
  logLevel: "error",
  build: {
    outDir: "../.local/reports-study/site",
    emptyOutDir: true,
    rolldownOptions: {
      input: {
        app: resolve("index.html"),
        review: resolve("design-previews/reports/index.html"),
      },
    },
  },
  plugins: [
    {
      name: "preview-entry",
      transformIndexHtml: {
        order: "pre",
        handler(html) {
          return html.replace(
            "/src/main.tsx",
            "/design-previews/reports/main.tsx",
          );
        },
      },
    },
  ],
});
