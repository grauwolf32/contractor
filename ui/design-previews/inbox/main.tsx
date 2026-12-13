import { createRoot } from "react-dom/client";
import {
  createMemoryRouter,
  useSearchParams,
  type RouteObject,
} from "react-router";
import { Application } from "../../src/app/application";
import { applicationRoutes } from "../../src/app/router";
import { PublicAPI } from "../../src/api/client";
import { initializeTheme } from "../../src/app/theme";
import { UI_VERSION } from "../../src/build";
import { useInboxData } from "../../src/routes/inbox/data";
import { InboxDetail } from "../../src/routes/inbox/detail";
import { unavailableReport } from "./sample";
import { items, sampleFetch } from "./fixture";
import "../../src/app/theme.css";
import "../../src/styles.css";
import "../../src/app/ui-primitives.css";
import "../../src/ui/ui.css";
import "../../src/routes/inbox/inbox.css";
import { Study } from "./study";

const initial = new URLSearchParams(location.search);
function Screen() {
  const [query, change] = useSearchParams();
  const data = useInboxData();
  const byKey = new Map(data.model.order.map((row) => [row.key, row]));
  const loading = Object.values(data.pending).some(Boolean);
  return (
    <Study
      items={items.filter((i) => byKey.has(i.key))}
      missingReport={
        data.unavailable.ready ? unavailableReport.project : undefined
      }
      loading={loading}
      query={query}
      change={change}
      reader={(item, scope, open) => {
        const row = byKey.get(item.key)!;
        const order = scope.map((i) => byKey.get(i.key)!);
        const index = scope.indexOf(item);
        const decide = order.filter((i) => i.type === "issue");
        const next = decide[index + 1] ?? decide[index - 1];
        return (
          <InboxDetail
            key={row.key}
            selected={row.ref}
            row={row}
            loading={false}
            context={{
              data: { ...data, model: { ...data.model, decide, order } },
              previous: order[index - 1],
              next: order[index + 1],
              nextDecision: next,
              onSelect: (target) => open(target?.key),
              onDecided: () => open(next?.key),
              recorded: "",
              focusKey: undefined,
              onFocused: () => {},
            }}
          />
        );
      }}
    />
  );
}
function configure(routes: RouteObject[]): boolean {
  for (const route of routes) {
    if (route.index && route.lazy) {
      delete route.lazy;
      route.element = <Screen />;
      return true;
    }
    if (route.children && configure(route.children)) return true;
  }
  return false;
}
initializeTheme();
const routes = applicationRoutes();
if (initial.get("version") !== "production") configure(routes);
const api = new PublicAPI(
  {
    uiVersion: UI_VERSION,
    supportedApiVersions: ["contractor.public.v1"],
    apiBaseUrl: location.origin,
  },
  sampleFetch,
);
const router = createMemoryRouter(routes, { initialEntries: ["/?" + initial] });
router.subscribe(({ location }) => {
  if (window.parent !== window)
    window.parent.postMessage(
      { view: location.pathname, query: location.search },
      window.location.origin,
    );
});
createRoot(document.getElementById("root")!).render(
  <Application api={api} publicAPI={api} router={router} />,
);
