import { createRoot } from "react-dom/client";
import { useState, useEffect } from "react";
import "../../src/app/theme.css";
import "../../src/styles.css";
import "../../src/ui/ui.css";
import { Study } from "./study";
import { sample, projects, unavailableReport } from "./sample";
function Native() {
  const [query, change] = useState(new URLSearchParams());
  const [theme, paint] = useState("dark");
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  const mode = query.get("sample");
  const items = sample(mode).filter(
    (i) => mode !== "partial" || i !== unavailableReport,
  );
  return (
    <>
      <header className="od-toolbar">
        <b>Inbox · Sample</b>
        <select
          aria-label="State"
          value={mode || "normal"}
          onChange={(e) =>
            change(new URLSearchParams({ sample: e.target.value }))
          }
        >
          <option value="normal">Full data</option>
          <option value="clear">Reviews done</option>
          <option value="partial">Partial data</option>
          <option value="empty">Empty</option>
        </select>
        <select
          aria-label="Theme"
          value={theme}
          onChange={(e) => paint(e.target.value)}
        >
          <option value="dark">Dark</option>
          <option value="light">Light</option>
          <option value="black">Black</option>
        </select>
      </header>
      <Study
        query={query}
        change={change}
        items={items}
        missingReport={
          mode === "partial" ? unavailableReport.project : undefined
        }
        reader={(item, scope, open) => {
          const next = scope[scope.indexOf(item) + 1];
          return (
            <div className="td-main">
              <h1>{item.title}</h1>
              <p>{projects[item.project]}</p>
              <p>{item.note}</p>
              {next && (
                <button className="td-control" onClick={() => open(next.key)}>
                  Next item →
                </button>
              )}
            </div>
          );
        }}
      />
    </>
  );
}
createRoot(document.getElementById("root")!).render(<Native />);
