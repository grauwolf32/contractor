import { createRoot } from "react-dom/client";
import { useState, useEffect } from "react";
import "../../src/app/theme.css";
import "../../src/styles.css";
import "../../src/ui/ui.css";
import { Study } from "./overview";
function Native() {
  const [q, set] = useState(
    () => new URLSearchParams({ report: window.location.hash.slice(1) }),
  );
  const [theme, paint] = useState("dark");
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  useEffect(() => {
    const handle = () =>
      set(new URLSearchParams({ report: location.hash.slice(1) }));
    window.addEventListener("hashchange", handle);
    return () => window.removeEventListener("hashchange", handle);
  }, []);
  return (
    <>
      <header className="od-toolbar">
        <b>Reports · Sample data</b>
        <select
          aria-label="State"
          value={q.get("sample") || "normal"}
          onChange={(e) => set(new URLSearchParams({ sample: e.target.value }))}
        >
          <option value="normal">Full data</option>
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
      <Study query={q} navigate={set} />
    </>
  );
}
createRoot(document.getElementById("root")!).render(<Native />);
