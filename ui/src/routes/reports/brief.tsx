import { useEffect, useRef, useState } from "react";
import { Icon } from "../../app/icon";
import { saveBlob } from "../../app/download";
import {
  count,
  dateOf,
  narrative,
  notice,
  plural,
  rank,
  totals,
  type Report,
  type Totals,
} from "./summary";

function sourceURL(row: Report) {
  return new URL(
    "/reports/" + encodeURIComponent(row.id),
    window.location.origin,
  ).href;
}
function rollup(t: Totals) {
  return (
    count(t.pending, t, "pending") +
    " awaiting review · " +
    count(t.confirmed, t) +
    " confirmed · " +
    count(t.gaps, t, "gaps") +
    " coverage " +
    (t.gaps === 1 && !t.gapsUnknown ? "gap" : "gaps")
  );
}
function compose(reports: Report[], scope: string, warning: string) {
  const t = totals(reports);
  const projects = rank(reports);
  const caption = scope + " · " + plural(t.all, "report");
  const summary = narrative(t, projects);
  const message = [warning, notice(t)].filter(Boolean).join(" ");
  const tracked = t.severity
    .filter((s) => s.count)
    .map((s) => s.label + " " + count(s.count, t))
    .join(" · ");
  const limits = reports
    .filter((r) => r.gaps)
    .map(
      (r) => r.projectName + " · " + r.name + " · " + plural(r.gaps!, "gap"),
    );
  if (t.gapsUnknown) limits.push("Coverage data incomplete.");
  else if (!t.gaps) limits.push("No gaps recorded in these reports.");
  const sources = reports.map((r) => ({
    name: r.projectName + " · " + r.name + " · " + dateOf(r, true),
    url: sourceURL(r),
  }));
  const text = [
    "Executive brief · " + caption,
    message,
    summary,
    rollup(t),
    tracked ? "Analyst ratings · " + tracked : "",
    "By project",
    ...projects.map((p) => p.title + " · " + rollup(p.total)),
    "Coverage limits",
    ...limits,
    "Source reports",
    ...sources.map((r) => r.name + "\n" + r.url),
  ]
    .filter(Boolean)
    .join("\n\n");
  return {
    caption,
    summary,
    message,
    tracked,
    limits,
    sources,
    text,
    projects,
    results: rollup(t),
  };
}

export function BriefButton({
  reports,
  scope,
  warning = "",
}: {
  reports: Report[];
  scope: string;
  warning?: string;
}) {
  const [open, show] = useState(false);
  const enabled = reports.length > 0 && !reports.some((r) => r.loading);
  return (
    <>
      <button
        className="rp-btn solid"
        disabled={!enabled}
        onClick={() => show(true)}
      >
        <Icon name="reports" size={16} />
        Executive brief
      </button>
      {open && enabled && (
        <Brief
          key={scope}
          content={compose(reports, scope, warning)}
          close={() => show(false)}
        />
      )}
    </>
  );
}
function Brief({
  content,
  close,
}: {
  content: ReturnType<typeof compose>;
  close: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const [copied, result] = useState("");
  const {
    caption,
    message,
    summary,
    results,
    tracked,
    projects,
    limits,
    sources,
    text,
  } = content;
  useEffect(() => {
    const dialog = ref.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      result("Copied");
    } catch {
      result("Select and copy the brief below.");
    }
  }
  function download() {
    // User-authored titles stay literal even in a Markdown reader.
    const safe = text
      .split("\n")
      .map((line) =>
        line.startsWith(window.location.origin + "/reports/")
          ? line
          : line.replace(/([\\`*_{}[\]()<>#+.!|~-])/g, "\\$1"),
      )
      .join("\n");
    saveBlob(
      new Blob([safe], { type: "text/markdown;charset=utf-8" }),
      "executive-brief.md",
    );
  }
  return (
    <dialog
      ref={ref}
      aria-label="Executive brief"
      className="rp-modal"
      onCancel={close}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
    >
      <div>
        <header className="rp-flex">
          <h2>Executive brief</h2>
          <button className="rp-icon" onClick={close} aria-label="Close brief">
            <Icon name="close" />
          </button>
        </header>
        <article>
          <small>{caption}</small>
          {message && <p className="rp-warn">{message}</p>}
          <p>{summary}</p>
          <p>{results}</p>
          {tracked && <small>Analyst ratings · {tracked}</small>}
          <h3>By project</h3>
          {projects.map((p) => (
            <div className="rp-note" key={p.key}>
              <b>{p.title}</b>
              <span>{rollup(p.total)}</span>
            </div>
          ))}
          <h3>Coverage limits</h3>
          {limits.map((limit, i) => (
            <p key={i}>{limit}</p>
          ))}
          <h3>Source reports · {sources.length}</h3>
          {sources.map((r) => (
            <a
              key={r.url}
              className="rp-cite"
              target="_blank"
              rel="noreferrer"
              href={r.url}
            >
              {r.name}
              <Icon name="open" size={13} />
            </a>
          ))}
          {copied.startsWith("Select") && (
            <textarea
              aria-label="Brief text"
              autoFocus
              ref={(e) => e?.select()}
              value={text}
              readOnly
            />
          )}
        </article>
        <footer>
          <span role="status">{copied}</span>
          <button className="rp-btn" onClick={download}>
            <Icon name="download" size={16} />
            Download
          </button>
          <button className="rp-btn solid" onClick={() => void copy()}>
            <Icon name={copied === "Copied" ? "check" : "copy"} size={16} />
            Copy brief
          </button>
        </footer>
      </div>
    </dialog>
  );
}
