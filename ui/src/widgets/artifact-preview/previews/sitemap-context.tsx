import { formatNumber } from "../../../app/format";
import { Facts } from "../../../ui";
import type { SitemapContextSummary } from "./sitemap-context-document";
import "./sitemap.css";

export default function SitemapContextPreview({
  summary,
}: {
  summary: SitemapContextSummary;
}) {
  return (
    <section
      className="sitemap-preview sm-snapshot"
      aria-label="Saved selection"
    >
      <header className="sm-overview">
        <div>
          <h2>Sitemap snapshot</h2>
          <p className="sm-muted">
            This file contains a saved selection. Use the full map to compare or
            update OpenAPI.
          </p>
        </div>
      </header>
      <Facts
        items={[
          { term: "Route groups", value: formatNumber(summary.groups) },
          { term: "Concrete paths", value: formatNumber(summary.members) },
          { term: "File references", value: formatNumber(summary.inputs) },
        ]}
        technical={[
          {
            term: "Source map revision",
            value: <code>{summary.revision}</code>,
            wide: true,
          },
        ]}
      />
      {summary.inputs > 0 && (
        <p className="sm-muted">
          Copying this snapshot keeps the references. The files stay with the
          original run and may no longer be available.
        </p>
      )}
    </section>
  );
}
