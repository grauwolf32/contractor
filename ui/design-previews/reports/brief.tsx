import { useEffect, useRef, useState } from "react";
import { Icon } from "../../src/app/icon";
import {
  count,
  dateOf,
  label,
  narrative,
  rank,
  totals,
  type Report,
} from "./data";

export function sourceURL(row: Report) {
  const u = new URL(location.href);
  const q = new URLSearchParams(location.search);
  if (location.pathname === "/reports") {
    q.delete("project");
    q.delete("metric");
    q.delete("list");
    q.delete("q");
    q.delete("days");
    q.set("report", row.id);
    if (window.parent !== window) {
      u.pathname = "/";
      q.set("state", q.get("sample") ?? "normal");
      q.delete("sample");
    }
    u.search = q.toString();
  } else u.hash = row.id;
  return u.toString();
}
export function save(text: string, name: string) {
  const url = URL.createObjectURL(
    new Blob([text], { type: "text/markdown;charset=utf-8" }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
export function reportText(row: Report) {
  return [
    "# " + row.name,
    label(row.project) + " · " + dateOf(row) + " 2026",
    row.summary,
    "## Review",
    row.missing
      ? "Review counts unavailable."
      : row.pending +
        " awaiting review · " +
        row.confirmed.length +
        " confirmed",
    "## Coverage",
    row.gaps.join("\n") || "No reported gaps.",
  ].join("\n\n");
}
export function Brief({
  reports,
  scope,
  close,
}: {
  reports: Report[];
  scope: string;
  close: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const [copied, result] = useState("");
  const t = totals(reports);
  const projects = rank(reports);
  const tracked = t.severity
    .filter((s) => s.count)
    .map((s) => s.label + " " + s.count)
    .join(" · ");
  const summary = narrative(reports);
  const rollup = (s: typeof t) =>
    count(s.pending, s) +
    " awaiting review · " +
    count(s.confirmed, s) +
    " confirmed · " +
    count(s.gaps, s) +
    " coverage " +
    (s.gaps === 1 && !s.missing ? "gap" : "gaps");
  const notice = t.missing
    ? "Review data is incomplete for " +
      t.missing +
      " of " +
      t.all +
      " reports. Counts with + are minimums. A dash means unknown."
    : "";
  const title =
    "Executive brief · " +
    scope +
    " · " +
    t.all +
    (t.all === 1 ? " report" : " reports");
  const body = [
    title,
    notice,
    summary,
    rollup(t),
    tracked ? "Analyst ratings · " + tracked : "",
    "By project",
    ...projects.map((p) => p.title + " · " + rollup(p.total)),
    "Coverage limits",
    ...reports.flatMap((r) =>
      r.gaps.map((gap) => label(r.project) + " · " + gap),
    ),
    ...(!t.gaps
      ? [t.missing ? "Coverage data incomplete." : "No reported gaps."]
      : []),
    "Source reports",
    ...reports.map(
      (r) =>
        label(r.project) +
        " · " +
        r.name +
        " · " +
        dateOf(r) +
        " 2026\n" +
        sourceURL(r),
    ),
  ]
    .filter(Boolean)
    .join("\n\n");
  useEffect(() => {
    const dialog = ref.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  async function copy() {
    try {
      await navigator.clipboard.writeText(body);
      result("Copied");
    } catch {
      result("Select and copy the brief below.");
    }
  }
  return (
    <dialog
      data-od-id="executive-brief"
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
          <small>
            {scope} · {t.all} {t.all === 1 ? "report" : "reports"}
          </small>
          {notice && <p className="rp-warn">{notice}</p>}
          <p className="rp-lead">{summary}</p>
          <p>{rollup(t)}</p>
          {tracked && <small>Analyst ratings · {tracked}</small>}
          <h3>By project</h3>
          {projects.map((p) => (
            <div className="rp-note" key={p.key}>
              <b>{p.title}</b>
              <span>{rollup(p.total)}</span>
            </div>
          ))}
          <h3>Coverage limits</h3>
          {reports.flatMap((r) =>
            r.gaps.map((gap) => (
              <p key={gap}>
                <strong>{label(r.project)}</strong> · {gap}
              </p>
            )),
          )}
          {!t.gaps && (
            <p>
              {t.missing ? "Coverage data incomplete." : "No reported gaps."}
            </p>
          )}
          <h3>Source reports · {t.all}</h3>
          {reports.map((r) => (
            <a
              key={r.id}
              className="rp-cite"
              target="_blank"
              rel="noreferrer"
              href={sourceURL(r)}
            >
              {r.name} · {dateOf(r)}
              <Icon name="open" size={13} />
            </a>
          ))}
          {copied.startsWith("Select") && (
            <textarea
              aria-label="Brief text"
              autoFocus
              ref={(e) => e?.select()}
              value={body}
              readOnly
            />
          )}
        </article>
        <footer>
          <span role="status">{copied}</span>
          <button
            className="rp-btn"
            onClick={() => save(body, "executive-brief.md")}
          >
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
