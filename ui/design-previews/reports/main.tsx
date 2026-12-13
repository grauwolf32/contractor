import { createRoot } from "react-dom/client";
import {
  createBrowserRouter,
  useSearchParams,
  type RouteObject,
} from "react-router";
import { Application } from "../../src/app/application";
import { applicationRoutes } from "../../src/app/router";
import { PublicAPI } from "../../src/api/client";
import { initializeTheme } from "../../src/app/theme";
import { UI_VERSION } from "../../src/build";
import { reviewFetch } from "./fixture";
import "../../src/app/theme.css";
import "../../src/styles.css";
import "../../src/app/ui-primitives.css";
import "../../src/ui/ui.css";
import { Study } from "./overview";

const initial = new URLSearchParams(location.search);
function Screen() {
  const [query, change] = useSearchParams();
  return <Study query={query} navigate={change} />;
}
function configure(routes: RouteObject[]) {
  for (const route of routes) {
    if (route.path === "/reports" && initial.get("version") !== "production") {
      delete route.lazy;
      route.element = <Screen />;
    }
    if (route.children) configure(route.children);
  }
}
initializeTheme();
const routes = applicationRoutes();
configure(routes);
const api = new PublicAPI(
  {
    uiVersion: UI_VERSION,
    supportedApiVersions: ["contractor.public.v1"],
    apiBaseUrl: location.origin,
  },
  reviewFetch,
);
const router = createBrowserRouter(routes);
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
