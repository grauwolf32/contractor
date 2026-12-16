import type { ComponentProps } from "react";
import { RunSourceLink } from "./source-link";
import { compactId } from "../../app/format";
import { FilterChips } from "../../ui";

/**
 * A labelled filter of the Runs lists: a short visible word and the chips.
 * The chip group carries the same name for assistive technology.
 */
export function RunsFilter<T extends string>(
  props: ComponentProps<typeof FilterChips<T>>,
) {
  return (
    <div className="runs-filter">
      <span className="runs-filter-label" aria-hidden="true">
        {props.label}
      </span>
      <FilterChips {...props} />
    </div>
  );
}

/** Both links return to the same filtered page. Keep exact IDs available to assistive devices. */
export function RunIdentity({
  runId,
  workflow,
  returnLabel,
}: {
  runId: string;
  workflow: string;
  returnLabel: string;
}) {
  const to = `/runs/${encodeURIComponent(runId)}`;
  return (
    <td className="run-list-id-cell run-list-workflow-cell">
      <span className="runs-cell-label">Workflow</span>
      <RunSourceLink
        returnLabel={returnLabel}
        className="runs-workflow-name"
        to={to}
      >
        {workflow}
      </RunSourceLink>
      <RunSourceLink
        returnLabel={returnLabel}
        className="runs-id-link"
        to={to}
        aria-label={runId}
        title={runId}
      >
        {compactId(runId)}
      </RunSourceLink>
    </td>
  );
}
