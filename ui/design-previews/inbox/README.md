# Inbox Today study

Compare the working Inbox with the Today prototype on the same sample projects.
Both recommend the highest suggested severity,
then the oldest item in that category. Choose Oldest first to work by age
instead. Waiting time is measured since creation. It implies no deadline.

The comparison uses Contractor’s shell, Inbox data model and item readers.
Its local request adapter holds example decisions in memory. Reloading the
frame resets them. All links and controls are for review of this sample only.
The prototype includes checks and reports but no individual Runs.

The standalone document uses the same overview and compact sample readers.
It was prepared by hand for the local Open Design project using the Linear
app design system and Dashboard example as visual references.

## Try it locally

With the UI dependencies installed, run from the project root.

```sh
cd ui
node design-previews/inbox/build.mjs
node design-previews/inbox/native-build.mjs
corepack pnpm exec tsc --project design-previews/inbox/tsconfig.json
node design-previews/inbox/check.mjs
node design-previews/inbox/server.mjs
```

Open [the comparison](http://127.0.0.1:17592/). The standalone file and
Chromium screenshots are under `.local/inbox-study/` at the project root.
Working UI uses the real Inbox route. New design uses the standalone study layout.
