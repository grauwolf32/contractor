# Reports overview study

Compare the working Reports route with the original design study in the Contractor
shell. Both variants use the same synthetic reports. The preview makes no
requests to the Contractor API. It does not change application routes or data.

I built the standalone version by hand using the local Open Design Dashboard
template, the Linear app design system and the Contractor theme as references.
No model request was needed.

## Run locally

Use Node 24 and the repository's installed UI dependencies. From the repository
root, build the comparison and the standalone HTML, then run the Chromium
checks and start the local comparison server.

```sh
cd ui
node design-previews/reports/build.mjs
node design-previews/reports/native-build.mjs
corepack pnpm exec tsc --project design-previews/reports/tsconfig.json
node design-previews/reports/check.mjs
node design-previews/reports/server.mjs
```

Open [the comparison](http://127.0.0.1:17591/). Switch between Working UI and
New design, choose a theme and viewport, and try incomplete and empty data.
Select a project and use Executive brief to inspect the scope and sources.
Copied links refer to the preview.

The standalone Open Design document is in
`.local/reports-ui/native/index.html` at the repository root. Screenshots
are in `.local/reports-ui/screens/`.

## Interpreting the numbers

The full sample covers ten reports in six projects. Each example assumes
distinct issues. For production, deduplicate issues within each project by
canonical issue ID before counting them across reports. Keep analyst ratings
separate from pending decisions and mark partial coverage when only some
records are available. The preview does not model historical trends.
