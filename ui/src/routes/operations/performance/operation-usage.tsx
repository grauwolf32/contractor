import type { PerformanceSnapshot } from "../../../api/performance";
import {
  formatNumber,
  formatSeconds,
  formatTimestamp,
} from "../../../app/format";
import { ServerOperationLink } from "../../catalog/operation-link";
import { TechnicalDetails } from "../../../ui";

type Row = NonNullable<PerformanceSnapshot["operationUsage"]>["rows"][number];

function calls(row: Row) {
  return (
    row.succeeded + row.failed + row.errors + row.cancelled + row.deadlines
  );
}

export function OperationUsage({
  snapshot,
}: {
  snapshot: PerformanceSnapshot;
}) {
  if (!snapshot.enabled) return null;
  const usage = snapshot.operationUsage;
  const rows = usage?.rows.toSorted(
    (a, b) => b.elapsedSeconds - a.elapsedSeconds || calls(b) - calls(a),
  );
  return (
    <TechnicalDetails
      summary="Server operations"
      description={
        usage
          ? `Since ${formatTimestamp(usage.since)} · Resets on Server restart`
          : "Operation measurements unavailable"
      }
    >
      {rows && (
        <>
          <p className="ops-inventory-note">
            Each completed attempt counts, including replays. Total time
            excludes queueing and can exceed wall time when calls overlap. The
            chart range does not filter these totals.
          </p>
          {!rows.some((row) => calls(row) > 0) && (
            <p role="status">No completed operation attempts yet.</p>
          )}
          <div className="ops-table-wrap">
            <table
              className="ops-table"
              data-stack=""
              aria-label="Server operation attempts"
            >
              <thead>
                <tr>
                  {[
                    "Operation",
                    "Attempts",
                    "Total time",
                    "Succeeded",
                    "Failed results",
                    "Errors",
                    "Cancelled",
                    "Deadlines",
                  ].map((title) => (
                    <th key={title} scope="col">
                      {title}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.ref}>
                    <td data-label="Operation">
                      <ServerOperationLink
                        value={row.ref}
                        returnLabel="Operations performance"
                      />
                    </td>
                    <td data-label="Attempts">{formatNumber(calls(row))}</td>
                    <td data-label="Total time">
                      {formatSeconds(row.elapsedSeconds)}
                    </td>
                    <td data-label="Succeeded">
                      {formatNumber(row.succeeded)}
                    </td>
                    <td data-label="Failed results">
                      {formatNumber(row.failed)}
                    </td>
                    <td data-label="Errors">{formatNumber(row.errors)}</td>
                    <td data-label="Cancelled">
                      {formatNumber(row.cancelled)}
                    </td>
                    <td data-label="Deadlines">
                      {formatNumber(row.deadlines)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </TechnicalDetails>
  );
}
