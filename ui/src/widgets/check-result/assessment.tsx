import type { CheckResultItem } from "../../modules/checks/results";
import { Facts, StatusChip } from "../../ui";

export function ResultVerdict({
  item,
}: {
  item: Pick<CheckResultItem, "verdict"> &
    Partial<Pick<CheckResultItem, "origin">>;
}) {
  const finding = item.origin?.finding;
  switch (item.verdict) {
    case "supported":
      return (
        <StatusChip size="sm" tone="review">
          {finding
            ? finding.source
              ? "Claim supported in inspected sources"
              : "Reproduced under tested conditions"
            : "Supported"}
        </StatusChip>
      );
    case "refuted":
      return (
        <StatusChip size="sm" tone="info">
          {finding
            ? finding.source
              ? "Refuted under inspected source conditions"
              : "Not reproduced under tested conditions"
            : "Refuted"}
        </StatusChip>
      );
    case "inconclusive":
      return (
        <StatusChip size="sm" tone="warning">
          Inconclusive
        </StatusChip>
      );
    default:
      return (
        <StatusChip size="sm" tone="neutral">
          Observations
        </StatusChip>
      );
  }
}

export function ResultConditions({
  conditions,
  limitations,
}: {
  conditions: string[];
  limitations: string[];
}) {
  return (
    <Facts
      layout="list"
      items={[
        {
          term: "Conditions reported by the model",
          value: conditions.length ? (
            <ul>
              {conditions.map((v) => (
                <li key={v}>{v}</li>
              ))}
            </ul>
          ) : (
            "No conditions recorded"
          ),
        },
        {
          term: "Limitations reported by the model",
          value: limitations.length ? (
            <ul>
              {limitations.map((v) => (
                <li key={v}>{v}</li>
              ))}
            </ul>
          ) : (
            "No limitations recorded"
          ),
        },
      ]}
    />
  );
}
