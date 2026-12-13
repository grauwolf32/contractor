import { Link, Outlet, useLocation, useSearchParams } from "react-router";
import type { ReactNode } from "react";
import { Icon, type IconName } from "../../app/icon";
import { ButtonLink } from "../../ui";
import "./hub.css";

const tabs = [
  ["Experiments", "evals", ""],
  ["Leaderboard", "trophy", "/leaderboard"],
  ["Efficiency", "trend", "/efficiency"],
  ["Findings", "issues", "/findings"],
  ["Datasets", "dataset", "/datasets"],
  ["Workspaces", "projects", "/workspaces"],
] as const satisfies readonly [string, IconName, string][];

export function EvalHub({ children }: { children?: ReactNode }) {
  const { pathname } = useLocation();
  const [params] = useSearchParams();
  const experiment = params.get("experiment");
  const project = params.get("project") ?? params.get("projectId");
  const active =
    pathname === "/evals"
      ? ""
      : pathname.startsWith("/evals/leaderboard")
        ? "/leaderboard"
        : pathname.startsWith("/evals/efficiency")
          ? "/efficiency"
          : pathname.startsWith("/evals/datasets")
            ? "/datasets"
            : pathname.startsWith("/evals/workspaces")
              ? "/workspaces"
              : "/findings";
  return (
    <div className="eval-hub">
      <header className="eval-hub-head">
        <div className="eh-row">
          <div>
            <strong>Evals</strong>
            <p>Compare quality, cost and speed on the same cases.</p>
          </div>
          <ButtonLink
            size="sm"
            variant="primary"
            to={
              project
                ? "/evals/new?" + new URLSearchParams({ project })
                : "/evals/new"
            }
          >
            <Icon name="plus" size={14} />
            New experiment
          </ButtonLink>
        </div>
        <nav aria-label="Evaluation collections">
          {tabs.map(([title, icon, path]) => (
            <Link
              aria-current={path === active ? "page" : undefined}
              key={path}
              to={
                "/evals" +
                path +
                ((path === "/leaderboard" || path === "/efficiency") &&
                experiment
                  ? "?experiment=" + encodeURIComponent(experiment)
                  : "")
              }
            >
              <Icon name={icon} size={15} />
              {title}
            </Link>
          ))}
        </nav>
      </header>
      <div className="eval-hub-body">{children ?? <Outlet />}</div>
    </div>
  );
}
